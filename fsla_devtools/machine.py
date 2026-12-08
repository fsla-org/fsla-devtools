"""THE MACHINE'S COMMANDS: the ones that set up, check and describe a machine, once for every FSLA repository.

    bazel --machine init [--force]         # write this machine's dev config, install the pinned tools, wire hooks and the
                                           # action-hook dispatcher, link `fsla_devtools` into each checkout's venv, then check
    bazel --machine check                  # every value, tool, pin, lock and limit this checkout depends on; exit 1 on a red
    bazel --machine show                   # every resolved setting and the file it came from
    bazel --machine get <section.key>      # one value, for a person or a shell
    bazel --machine clock --mhz N          # lock this host's SM clock once, prove the round trip, record it
    bazel run //:dev_env                   # this checkout's venv over the graph's environment (the repository's `tool_run`
                                           # of this module's `dev-env`: it needs the graph's interpreter and `uv`)

The front door runs the first five in the checkout it was run from (`main`), by the code of the fsla-devtools commit that
checkout pins. A repository's part is its declaration (`DECLARATION`, `.github/machine.json`, read by `declared`): the one
path its commit hooks are wired to, the developer's pinned tools, the toolkit its graph fetches, where its build leaves
its output and what its venv must import. A repository with none (or with keys left out) has those steps skipped; the
machine's own steps run in every repository.

The settings are the machine's (`fsla_devtools.config`): `SCHEMA` is the shared sections, the directory is `owns_directory`
here, so a file no section declares is refused by name. `clock` registers the Windows scheduled tasks `gpu-lock` and
`gpu-unlock` that the host agent (`fsla_devtools.agent`) requires on WSL, and writes the clock's section.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

from fsla_devtools import config, pinned
from fsla_devtools.config import MACHINE, OWNERS, SPLIT_DIR
from fsla_devtools.disk.worktrees import repositories
from fsla_devtools.hooks import install as hooks_install

#: where a repository declares its part of the machine's setup, from its root
DECLARATION = ".github/machine.json"
#: the declaration's keys: the git hooks' directory (`core.hooksPath`, relative to the checkout), the developer's pinned
#: tools (`pins/<name>_pin.json`) linked into each venv, the toolkit the graph fetches ({"pin", "label"}: the pin its nvcc
#: is held to, the label `bazel query` locates it by), the directory the build leaves its output in (relative to the
#: checkout), the packages the venv must import from the checkout and those it must import from the environment
KEYS = ("hooks", "tools", "toolkit", "built", "checkout_packages", "env_packages")
#: the machine's sections every command reads: the router's is its owner's alone
SCHEMA = {section: keys for section, keys in MACHINE.items() if section != "router"}
#: the marker of a venv `dev-env` wrote: its `.pth` naming the graph's environment
ENV_PTH = "zz_fsla_env.pth"
#: the one-line `.pth` that makes `fsla_devtools` importable in a checkout's venv, naming `devtools(checkout)`
DEVTOOLS_PTH = "fsla_devtools.pth"
#: where WSL puts the driver's Linux libraries (`front_door.wsl_lib`)
WSL_LIB = "/usr/lib/wsl/lib"


def declared(root: Path) -> dict:
    """The repository's declaration at `root` (`DECLARATION`), or {} where it has none; a key outside `KEYS` is refused."""
    path = Path(root) / DECLARATION
    if not path.is_file():
        return {}
    doc = json.loads(path.read_text())
    unknown = sorted(set(doc) - set(KEYS))
    if unknown:
        raise SystemExit(f"{path}: undeclared key(s) {unknown}; declared: {list(KEYS)}")
    return doc


def load() -> dict[str, dict[str, tuple]]:
    """Every section's every key as (value, source): the file it was read from, or "default"."""
    return config.read(SCHEMA, owns_directory=True)


def get(dotted: str):
    section, name = dotted.split(".", 1)
    return load()[section][name][0]


def siblings(root: Path) -> Path:
    """The directory the repository's checkouts share: a worktree's checkout sits in the worktrees folder, beside the
    others' parent."""
    return (root.parent if root.parent.name == "worktrees" else root).parent


def worktrees_folder(root: Path) -> Path:
    """The one folder every worktree and its venv live in (`workspace.worktrees`; unset: `worktrees/` beside the checkouts)."""
    configured = get("workspace.worktrees")
    if configured is not None:
        return Path(configured)
    return root.parent if root.parent.name == "worktrees" else root.parent / "worktrees"


def _write_section(section: str, values: dict, force: bool) -> None:
    """Merge `values` into the section's file: keys already there are kept unless `force`."""
    #: the machine's own files are one a reader, in `readers/` (fsla-devtools' `config.OWNERS`)
    path = config.directory() / (f"{SPLIT_DIR}/" if section in OWNERS else "") / f"{section}.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    merged.update({k: v for k, v in values.items() if force or k not in merged})
    if not merged:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n")
    config.reload()
    print(f"wrote {path}")


def detect(root: Path) -> dict[str, dict]:
    """This machine's values where they differ from the declared defaults: what `init` writes."""
    found: dict[str, dict] = {"front_door": {}, "store": {}}
    #: the measurements store (`store.root`, which names no default): the data repository's checkout beside the checkouts
    found["store"]["root"] = str(siblings(root) / "fsla-results")
    system32 = Path("/mnt/c/Windows/System32")
    if system32.exists():
        found["front_door"]["windows_system32"] = str(system32)
    wsl_lib = Path(WSL_LIB)
    if (wsl_lib / "libdxcore.so").exists():
        found["front_door"]["wsl_lib"] = str(wsl_lib)
    return {k: v for k, v in found.items() if v}


# -- the checkouts ---------------------------------------------------------------------------------------------------------


def site_packages(venv: Path) -> Path:
    """A venv's own site-packages, as its interpreter reports it: the Python running this tool may be another version."""
    out = subprocess.run([str(venv / "bin" / "python"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                         capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"{venv}: no interpreter answers for its site-packages ({out.stderr.strip()[-200:]})")
    return Path(out.stdout.strip())


def devtools(checkout: Path) -> Path:
    """The fsla-devtools checkout the front door of `checkout` runs (`bazel/front_door.py`'s `devtools`, read from that
    tree's stub): the commit its MODULE.bazel pins, checked out once under the build cache (fetched on its first use) -- or
    the dev config's `workspace.devtools` where one is set, the override for developing fsla-devtools. So a venv imports the
    devtools its checkout's graph runs, never a shared checkout that moves under it."""
    spec = importlib.util.spec_from_file_location("fsla_front_door_stub", Path(checkout) / "bazel" / "front_door.py")
    stub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub)
    return stub.devtools(Path(checkout))


def worktrees(root: Path) -> list[Path]:
    """Every checkout of the repository at `root`: the main one and each linked worktree."""
    listing = subprocess.run(["git", "-C", str(root), "worktree", "list", "--porcelain"], capture_output=True, text=True,
                             check=True).stdout
    return [Path(line.split(" ", 1)[1]) for line in listing.splitlines() if line.startswith("worktree ")]


def dev_venv(checkout: Path) -> Path:
    """The venv `dev-env` writes for a checkout: `venv-<checkout>` beside it."""
    return checkout.parent / f"venv-{checkout.name}"


def checkout_venv(checkout: Path) -> Path | None:
    """A checkout's own venv, which `dev-env` wrote (its `ENV_PTH`), or None until it does."""
    own = dev_venv(Path(checkout))
    return own if list(own.glob(f"lib/python*/site-packages/{ENV_PTH}")) else None


def link_packages(root: Path) -> list[Path]:
    """`fsla_devtools` importable from every interpreter that runs here, by the `DEVTOOLS_PTH` `.pth` file naming each
    checkout's own devtools (`devtools`) in that checkout's own venv (`checkout_venv`). Never the machine's own python:
    nothing here runs from it."""
    sites = []
    for checkout in worktrees(root):
        venv = checkout_venv(checkout)
        if venv is None:
            continue
        site = site_packages(venv)
        site.mkdir(parents=True, exist_ok=True)
        (site / DEVTOOLS_PTH).write_text(f"{devtools(checkout)}\n")
        sites.append(site)
    return sites


def wire_hooks(checkout: Path, hooks: str) -> None:
    """The commit hooks as a property of the checkout: `core.hooksPath` set per worktree to the tracked hooks `hooks` (the
    content checks), and `fsla.venv` naming the checkout's own venv, which the graph's dev runs read, so no tool reaches the
    host's python. Refuses a checkout with no venv of its own."""
    venv = checkout_venv(checkout)
    if venv is None:
        raise SystemExit(f"{checkout} has no venv of its own: bazel run //:dev_env in it")
    subprocess.run(["git", "-C", str(checkout), "config", "extensions.worktreeConfig", "true"], check=True)
    subprocess.run(["git", "-C", str(checkout), "config", "--worktree", "core.hooksPath", hooks], check=True)
    subprocess.run(["git", "-C", str(checkout), "config", "--worktree", "fsla.venv", str(venv)], check=True)


def named_venv(checkout: Path | str) -> str:
    """The venv a checkout's dev runs read (`git config fsla.venv`), or "" when none is named."""
    done = subprocess.run(["git", "-C", str(checkout), "config", "--get", "fsla.venv"], capture_output=True, text=True)
    return done.stdout.strip()


def refuse_unwired(root: Path) -> None:
    """The repository's shared hook refuses: a checkout reaches it only when its own gate is not wired, and a commit must
    never pass unchecked or through a hook that runs the host's python."""
    common = Path(subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                 capture_output=True, text=True, check=True).stdout.strip())
    hook = common / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("#!/usr/bin/env bash\n# Written by fsla-devtools' `bazel --machine init`: a checkout reaches this hook "
                    "only when its own commit hooks\n# (core.hooksPath) are not wired, so it refuses.\n"
                    'echo "pre-commit: refusing -- this checkout\'s commit hooks are not wired: bazel run //:dev_env" >&2\n'
                    "exit 1\n")
    hook.chmod(0o755)


def dispatcher_roots(root: Path) -> list[str]:
    """The folders the dispatcher may run hooks under: `workspace.hook_roots`, else the checkouts and linked worktrees of
    every FSLA repository of the machine (`front_door.repositories`), this repository's own, and the worktrees folder. The
    dispatcher is the user's, one for every repository, so whichever repository runs `init` writes the same roots."""
    configured = get("workspace.hook_roots")
    if configured is not None:
        return sorted({str(Path(r).expanduser()) for r in configured})
    found = [*worktrees(root), worktrees_folder(root)]
    for repository in repositories(root):
        try:
            found += worktrees(repository)
        except (OSError, subprocess.CalledProcessError):
            found.append(repository)
    return sorted({str(c) for c in found})


def slices_needed(root: Path) -> tuple[int, int, str]:
    """How many slices the rules hook's blocks need over this repository and every repository of the machine: (the slices,
    the largest block's size, where: `<repository>: <file>`). The docs are read from each repository's working tree."""
    from fsla_devtools.rules import hook as rules_hook
    from fsla_devtools.rules import load, tracked

    best = (0, "")
    for repository in dict.fromkeys([root, *repositories(root)]):
        try:
            size, path = rules_hook.largest_block(load(repository)[0], tracked(repository))
        except (OSError, subprocess.CalledProcessError):
            continue
        if size > best[0]:
            best = (size, f"{repository.name}: {path}")
    return rules_hook.parts_for(max(best[0], rules_hook.HEADER)), best[0], best[1]


# -- the commands ----------------------------------------------------------------------------------------------------------


def cmd_init(root: Path, force: bool) -> int:
    setup = declared(root)
    for section, values in detect(root).items():
        _write_section(section, values, force)
    for name in setup.get("tools", []):
        pinned.ensure(name)
    for site in link_packages(root):
        print(f"fsla_devtools: linked into {site}")
    hooks = setup.get("hooks")
    for checkout in worktrees(root) if hooks else []:
        if not os.access(checkout / hooks / "pre-commit", os.X_OK):
            continue
        if checkout_venv(checkout) is None:
            print(f"{checkout}: no venv of its own, its gate left as it is -- bazel run //:dev_env in it")
        else:
            wire_hooks(checkout, hooks)
    if hooks:
        refuse_unwired(root)
    hooks_install.install(dispatcher_roots(root), slices_needed(root)[0])
    if get("clock.ghz") is None:
        print("clock: unset -- this host measures UNLOCKED until `bazel --machine clock --mhz <MHz>` runs")
    return cmd_check(root)


def _graph_nvcc(root: Path, label: str) -> str:
    """The graph's nvcc, or why there is none: `FSLA_CUDA_HOME` where a test tier hands the toolkit, else where Bazel says
    the label is."""
    if os.environ.get("FSLA_CUDA_HOME"):
        return str(Path(os.environ["FSLA_CUDA_HOME"]) / "bin" / "nvcc")
    bazel = user_bazel(root)
    if bazel is None:
        return "(`bazel` is not on PATH: the toolkit is the graph's, which bazel fetches)"
    found = subprocess.run([bazel, "query", "--output=location", label], cwd=root, capture_output=True, text=True)
    if found.returncode != 0 or not found.stdout.strip():
        return f"(the graph's toolkit is not there:\n{found.stderr})"
    return found.stdout.split(":", 1)[0]


def user_bazel(root: Path) -> str | None:
    """The `bazel` the user runs: bazelisk puts the front door's directory first on PATH for what it runs, the user's
    `bazel` is the first one past it."""
    front_door = (root / "bazel").resolve()
    return shutil.which("bazel", path=os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep)
                                                      if d and Path(d).resolve() != front_door))


def cmd_check(root: Path) -> int:
    setup = declared(root)
    rows: list[tuple[bool, str, str]] = []

    def row(ok: bool, what: str, fix: str = "") -> None:
        rows.append((ok, what, fix))

    try:
        load()
        row(True, f"config {config.directory()}")
    except SystemExit as ex:
        row(False, f"config: {ex}", "fix the named file")
        return report(rows)
    toolkit = setup.get("toolkit")
    if toolkit:
        want = pinned.read_pin(toolkit["pin"])["version_string"]
        nvcc = _graph_nvcc(root, toolkit["label"])
        row(pinned.version(toolkit["pin"], nvcc) == want, f"toolchain cuda: the graph's toolkit, {nvcc}, is {want}",
            f"bazel build the toolkit's repository ({toolkit['label']})")
    for name in setup.get("tools", []):
        want = pinned.read_pin(name)["version_string"]
        row(pinned.version(name, str(pinned.installed(name))) == want, f"tool {name}: {pinned.installed(name)} is {want}",
            "bazel --machine init")
    bazelisk = pinned.installed("bazelisk")
    pin = pinned.read_pin("bazelisk")["version_string"]
    row(pinned.version("bazelisk", str(bazelisk)) == pin, f"bazelisk: {bazelisk} is {pin}", "python3 bazel/bazel --bootstrap")
    on_path = user_bazel(root)
    row(on_path is not None and Path(on_path).resolve() == bazelisk.resolve(),
        f"`bazel` on PATH is the pinned bazelisk: {on_path}",
        f"python3 bazel/bazel --bootstrap (links front_door.bazel, {get('front_door.bazel')}); its directory on PATH")
    readable = subprocess.run(["git", "-C", str(root), "rev-parse", "--git-dir"], capture_output=True).returncode == 0
    hooks = setup.get("hooks")
    own = checkout_venv(root)
    if hooks:
        wired = subprocess.run(["git", "-C", str(root), "config", "--get", "core.hooksPath"], capture_output=True, text=True)
        row(not readable or (wired.stdout.strip() == hooks and own is not None and named_venv(root) == str(own)),
            (f"commit hooks wired in {root.name} (the content checks), its venv {own}" if own
             else f"{root.name} has no venv of its own for its dev runs") if readable else
            f"{root}: no git repository visible here; commits are made where it is",
            "bazel run //:dev_env" if readable and own is None else "bazel --machine init")
    if (Path.home() / ".claude").is_dir():
        current, wired_in, rooted = hooks_install.state(root)
        with_parts = hooks_install.installed_parts(
            json.loads((Path.home() / ".claude" / "settings.json").read_text())
            if (Path.home() / ".claude" / "settings.json").is_file() else {})
        needed, size, where = slices_needed(root)
        row(wired_in and with_parts == needed,
            f"action-hook dispatcher runs in {with_parts} slices; the rules blocks need {needed} (the largest, {size} "
            f"characters, is {where})", "bazel --machine init")
        row(current and wired_in and rooted,
            "action-hook dispatcher: " + ("installed and current" if current else "missing or stale")
            + ("" if wired_in else ", not in the user's settings")
            + ("" if rooted else f", no listed root holds {root}"),
            f"bazel --machine init (it rewrites ~/.claude/{hooks_install.ROOTS} from workspace.hook_roots; set that key to "
            f"cover {root})")
    else:
        row(True, "action-hook dispatcher: no Claude Code configuration here")
    scratch = Path(get("machine.scratch"))
    scratch.mkdir(parents=True, exist_ok=True)
    row(os.access(scratch, os.W_OK), f"machine.scratch writable: {scratch}")
    #: the host agent (`fsla_devtools.agent`): every lock is its; it answers (started where none does), what it offers, its
    #: installed root copy (README.md#the-host-agent)
    from fsla_devtools import agent

    for ok, what, fix in agent.checks():
        row(ok, what, fix)
    #: the build's limit (`build_limit`, `machine.build_limit`): under "machine" systemd, the user manager, the delegated
    #: controllers, the slice and every live server inside it
    from fsla_devtools.graph import build_limit

    for ok, what, fix in build_limit.checks():
        row(ok, what, fix)
    #: the machine's devices (`devices`, `machine.devices`): the config's are the driver's, or the line to set
    from fsla_devtools.graph import devices

    for ok, what, fix in devices.checks():
        row(ok, what, fix)
    ghz = get("clock.ghz")
    row(True, f"clock: {'locks at ' + str(ghz) + ' GHz' if ghz else 'unlocked (rows carry their measured clock)'}")
    row(worktrees_folder(root).is_dir(), f"workspace.worktrees: {worktrees_folder(root)}")
    #: the checkout's own venv (its hooks) imports the devtools its front door runs: its pin's checkout
    if readable and own is not None:
        python, pinned_root = own / "bin" / "python", devtools(root)
        found = subprocess.run([str(python), "-c", "import fsla_devtools; print(fsla_devtools.__file__)"],
                               capture_output=True, text=True)
        row(found.stdout.split()[:1] == [str(pinned_root / "fsla_devtools" / "__init__.py")],
            f"fsla_devtools imports in {python} from the devtools this checkout's front door runs: {pinned_root}",
            "bazel --machine init")
    return report(rows)


def report(rows: list[tuple[bool, str, str]]) -> int:
    for ok, what, fix in rows:
        print(f"{'ok ' if ok else 'RED'}  {what}" + ("" if ok or not fix else f"  -- {fix}"))
    red = sum(1 for ok, _, _ in rows if not ok)
    print(f"dev check: {'green' if not red else f'{red} red'}")
    return 1 if red else 0


def cmd_show() -> int:
    for section, keys in load().items():
        for name, (value, source) in keys.items():
            print(f"{section}.{name} = {json.dumps(value)}  [{source}]")
    return 0


def cmd_get(key: str) -> int:
    print(json.dumps(get(key)).strip('"'))
    return 0


def _windows(rel: str) -> Path:
    system32 = get("front_door.windows_system32")
    tool = Path(system32) / rel if system32 else None
    if tool is None or not tool.exists():
        raise SystemExit(f"front_door.windows_system32 does not hold {rel}; bazel --machine init detects it under WSL")
    return tool


def _clock_wsl(mhz: int) -> dict:
    """An elevated scheduled task a non-administrator may start: registered once, one administrator prompt. The host
    agent (`fsla_devtools.agent.server`) requires these two tasks, `gpu-lock` and `gpu-unlock`."""
    smi, ps = _windows("nvidia-smi.exe"), _windows("WindowsPowerShell/v1.0/powershell.exe")
    appdata = subprocess.run([str(ps), "-NoProfile", "-Command", "$env:LOCALAPPDATA"],
                             capture_output=True, text=True, check=True).stdout.strip()
    home = Path(f"/mnt/{appdata[0].lower()}{appdata[2:].replace(chr(92), '/')}") / "fsla"
    home.mkdir(parents=True, exist_ok=True)

    def to_windows(path: Path) -> str:
        s = str(path)
        return f"{s[5].upper()}:{s[6:]}".replace("/", "\\")

    lines = ["$ErrorActionPreference = 'Stop'"]
    for name, arg in (("gpu-lock", f"-lgc {mhz},{mhz}"), ("gpu-unlock", "-rgc")):
        vbs = home / f"{name}.vbs"
        #: the launcher exits with nvidia-smi's own code, so the task's last result is the driver's answer
        vbs.write_text(f'WScript.Quit CreateObject("WScript.Shell").Run("C:\\Windows\\System32\\nvidia-smi.exe {arg}", 0, '
                       f'True)\r\n')
        lines.append(
            f"schtasks /create /tn '{name}' /sc once /st 00:00 /rl highest /f /tr 'wscript.exe \"{to_windows(vbs)}\"'"
        )
    script = home / "register-gpu-clock-tasks.ps1"
    script.write_text("\r\n".join(lines) + "\r\n")
    print(f"registering the tasks (one administrator prompt): {to_windows(script)}")
    subprocess.run([str(ps), "-NoProfile", "-Command", f"Start-Process powershell -Verb RunAs -Wait -ArgumentList "
                    f"'-NoProfile -ExecutionPolicy Bypass -File \"{to_windows(script)}\"'"], check=True)
    return {"ghz": mhz / 1000.0, "lock": _task_run(ps, "gpu-lock"), "unlock": _task_run(ps, "gpu-unlock"),
            "read": [str(smi), "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]}


def _task_run(ps: Path, name: str) -> list[str]:
    """Start a scheduled task and return when it has FINISHED, failing with its result: `schtasks /run` returns before the
    task runs, so a lock read at once raced it and one run's unlock could land after the next run's lock."""
    script = (f"$t = '{name}'; Start-ScheduledTask -TaskName $t; $w = [Diagnostics.Stopwatch]::StartNew(); "
              "while ((Get-ScheduledTask -TaskName $t).State -ne 'Running' -and $w.ElapsedMilliseconds -lt 3000) "
              "{ Start-Sleep -Milliseconds 50 }; "
              "while ((Get-ScheduledTask -TaskName $t).State -eq 'Running') { Start-Sleep -Milliseconds 50 }; "
              "$r = (Get-ScheduledTaskInfo -TaskName $t).LastTaskResult; "
              "if ($r -ne 0) { [Console]::Error.WriteLine(\"$t exited $r (nvidia-smi's code)\"); exit 1 }")
    return [str(ps), "-NoProfile", "-NonInteractive", "-Command", script]


def _clock_linux(mhz: int) -> dict:
    """`nvidia-smi -lgc` needs root: the commands run through `sudo -n`, and the sudoers rule is printed."""
    smi = shutil.which("nvidia-smi")
    if smi is None:
        raise SystemExit("no nvidia-smi on PATH")
    print(textwrap.dedent(f"""
        the lock runs through sudo without a password; give it the rule (visudo):
            {os.environ.get("USER", "USER")} ALL=(root) NOPASSWD: {smi} -lgc *, {smi} -rgc
        """))
    return {"ghz": mhz / 1000.0, "lock": ["sudo", "-n", smi, "-lgc", f"{mhz},{mhz}"],
            "unlock": ["sudo", "-n", smi, "-rgc"], "read": [smi, "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]}


def cmd_clock(mhz: int) -> int:
    """Lock the SM clock, read the driver's clock under the lock, unlock: the round trip the harness makes, proven."""
    cfg = _clock_wsl(mhz) if get("front_door.windows_system32") else _clock_linux(mhz)
    subprocess.run(cfg["lock"], check=True, capture_output=True, timeout=60)
    time.sleep(2)
    read = subprocess.run(cfg["read"], capture_output=True, text=True, timeout=60).stdout.strip()
    subprocess.run(cfg["unlock"], check=True, capture_output=True, timeout=60)
    if not read or abs(int(read.split()[0]) - mhz) > 0.01 * mhz:
        raise SystemExit(f"the lock did not hold: the driver reports {read!r} MHz, wanted {mhz}")
    print(f"lock proven: {read} MHz under lock, released")
    _write_section("clock", {k: cfg[k] for k in ("ghz", "lock", "unlock")}, force=True)
    return 0


def pycache_prefix() -> Path:
    """Where a venv's bytecode goes (`machine.build_cache`'s `pycache`): read from the machine's own file alone, so a venv is
    written where a file of the directory that no section declares would refuse `check` and `show`."""
    return Path(config.machine("machine.build_cache")) / "pycache"


def cmd_dev_env(checkout: Path, env: Path, python: str, uv: str) -> int:
    """THIS CHECKOUT'S VENV OVER THE GRAPH'S ENVIRONMENT (`bazel run //:dev_env`): `venv-<checkout>` beside the checkout on
    the environment's interpreter. Its site names the checkout, the built output, the fsla-devtools checkout its front door
    runs (`devtools`) and the environment's packages, in that order, and moves bytecode out of the checkout
    (`sys.pycache_prefix`); the checkout's commit hooks then run from it."""
    checkout = Path(checkout).resolve()
    setup = declared(checkout)
    venv = dev_venv(checkout)
    if venv.exists():
        if not list(venv.glob("lib/python*/site-packages/zz_fsla_*.pth")):
            raise SystemExit(f"refusing: {venv} exists and is not a venv this tool wrote")
        shutil.rmtree(venv)
    subprocess.run([uv, "venv", "--no-config", "--python", python, str(venv)], check=True)
    site = site_packages(venv)
    (site / f"aa_fsla_{checkout.name}.pth").write_text(f"{checkout}\n")
    #: the graph's output beside it, found where the build left it, never copied into the tree
    if setup.get("built"):
        (site / f"ab_fsla_{checkout.name}_built.pth").write_text(f"{checkout / setup['built']}\n")
    (site / DEVTOOLS_PTH).write_text(f"{devtools(checkout)}\n")
    (site / ENV_PTH).write_text(f"{site_packages(Path(env))}\n")
    prefix = pycache_prefix()
    (site / "zz_fsla_pycache.pth").write_text(f"import sys; sys.pycache_prefix = {str(prefix)!r}\n")

    #: the environment's commands (ruff, pytest, ast-grep, ...) on the venv's own bin, run by its interpreter: a Python entry
    #: script copied with this venv's interpreter on its first line, a native one linked; never pip, which would install
    #: into a venv that holds nothing of its own
    for tool in sorted((Path(env) / "bin").iterdir()):
        target = venv / "bin" / tool.name
        if target.exists() or tool.name.startswith("pip") or not tool.is_file():
            continue
        first, _, rest = tool.read_bytes().partition(b"\n")
        if first.startswith(b"#!") and b"python" in first:
            target.write_bytes(f"#!{venv / 'bin' / 'python'}".encode() + b"\n" + rest)
            target.chmod(0o755)
        else:
            target.symlink_to(tool)
    #: and the developer's pinned tools, by their pins' commands
    for name in setup.get("tools", []):
        if not pinned.installed(name).is_file():
            raise SystemExit(f"{venv}: the pinned {name} is not installed at {pinned.installed(name)}: bazel --machine init")
        (venv / "bin" / pinned.read_pin(name)["command"]).symlink_to(pinned.installed(name))

    if setup.get("hooks"):
        wire_hooks(checkout, setup["hooks"])
    own_packages, env_packages = setup.get("checkout_packages", []), setup.get("env_packages", [])
    modules = ["fsla_devtools", *own_packages, *env_packages]
    found = subprocess.run([str(venv / "bin" / "python"), "-c", "import importlib, json; print(json.dumps({m: "
                            f"importlib.import_module(m).__file__ for m in {modules!r}}}))"],
                           capture_output=True, text=True, cwd=venv.parent)
    if found.returncode:
        raise SystemExit(f"{venv}: its interpreter cannot import the tree's packages:\n{found.stderr[-2000:]}")
    origins = json.loads(found.stdout)
    want = {"fsla_devtools": devtools(checkout), **dict.fromkeys(own_packages, checkout),
            **{m: site_packages(Path(env)) for m in env_packages}}
    #: a package of the environment is found under its site-packages (a link into its wheel's repository, unresolved)
    wrong = [
        f"{name} from {origins[name]}, not {root}"
        for name, root in want.items()
        if not Path(origins[name]).is_relative_to(root) and not Path(origins[name]).resolve().is_relative_to(root.resolve())
    ]
    if wrong:
        raise SystemExit(f"{venv}: " + "; ".join(wrong))
    print(f"venv {venv}: from {checkout}, the environment {env}; the commit hooks run from it")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bazel --machine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="write this machine's dev config, install pinned tools, wire hooks, then check")
    p.add_argument("--force", action="store_true", help="overwrite detected values already in the config")
    sub.add_parser("check", help="verify every setting, tool, pin and lock")
    sub.add_parser("show", help="every resolved setting and its source")
    p = sub.add_parser("get", help="print one value: <section.key>")
    p.add_argument("key")
    p = sub.add_parser("clock", help="lock this host's SM clock once and record it")
    p.add_argument("--mhz", type=int, required=True, help="a clock the card holds under the kernel's power")
    p = sub.add_parser("dev-env", help="this checkout's venv over the graph's environment (the repository's `//:dev_env`)")
    p.add_argument("--checkout", required=True, help="the checkout ($BUILD_WORKSPACE_DIRECTORY)")
    p.add_argument("--env", required=True, help="the graph's environment, its directory in the run's runfiles")
    p.add_argument("--python", required=True, help="the environment's interpreter")
    p.add_argument("--uv", required=True, help="the environment's uv")
    return ap


def main(argv: list[str], workspace: Path | None = None) -> int:
    """`bazel --machine ...` for the workspace at `workspace` (the front door's); `dev-env` is a graph run's, by
    `python -m fsla_devtools.machine dev-env`."""
    a = parser().parse_args(argv)
    if a.cmd == "dev-env":
        return cmd_dev_env(Path(a.checkout), Path(a.env), a.python, a.uv)
    if workspace is None:
        raise SystemExit(f"{a.cmd}: run it as `bazel --machine {a.cmd}`")
    root = Path(workspace).resolve()
    if a.cmd == "init":
        return cmd_init(root, a.force)
    if a.cmd == "check":
        return cmd_check(root)
    if a.cmd == "show":
        return cmd_show()
    if a.cmd == "get":
        return cmd_get(a.key)
    return cmd_clock(a.mhz)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
