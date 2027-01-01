"""THE GRAPH'S FRONT DOOR: bazelisk runs a repository's `bazel/bazel` -- the wrapper its `.bazeliskrc` names -- in place
of the Bazel it downloaded (`BAZEL_REAL`), and that stub runs `main` here, so every Bazel command in a checkout goes
through one implementation, typed or run by a tool.

It hands Bazel the machine's settings from the dev config (the shared disk and repository caches under
`front_door.disk_cache`, `front_door.repository_cache` and `front_door.repo_contents_cache` (each where the machine's
config places it) and their bounds `front_door.disk_cache_gc_max_size` and `front_door.repo_contents_cache_gc_max_age`,
build without the bytes, and the router's
endpoint as the remote cache and executor with its jobs and platform (`remote`), as an rc file read after the
workspace's), and, where the workspace depends on the `fsla_devtools` module, the fsla-devtools checkout this
front door runs from as that module's override (a second rc file, the
workspace's own): the stub (`bazel/bazel`) runs the commit the workspace pins,
from its checkout under the build cache, so the graph runs the module its lock was written against and nothing names a
machine path, or the dev config's `workspace.devtools`, so a change made there is the one the graph runs -- except in a
commit the `bundle` tag builds by its own pins (`OWN_PINS`). It links the dev config it ran with into the
checkout's `.bazel/` (`DEV_CONFIG_LINK`), where a test that takes the machine's locks finds it, so no test is keyed by
the machine's config path. It holds the build's limit (`fsla_devtools.graph.build_limit`, `machine.build_limit`): every
command's server is told the machine's budget (`--local_resources`, in the machine's rc file), and under "machine" the
server runs in its scope of the machine's slice (started there, or restarted into it), while under "server" a command is
refused while another server on the machine is building. It takes no lock of the machine's for a command (Blake,
2026-11-29: locks are per machine, and every worker takes, on its own machine, every lock its action needs -- the quiet
lock shared by every action, exclusive under `host_quiet`: fsla_devtools.graph.worker), so nothing locks a machine an
action does not run on.


It writes the machine's EXECUTION PLATFORMS (`fsla_devtools.graph.platforms`) into the workspace's rc, where the workspace
depends on this module or is it: Bazel's host platform first, then this machine's device (`machine.devices`), the remote GPU
platforms (`router.gpu_platforms`, while an executor is set). GPU WORK IS OPT-IN (Blake, 2026-12-10: "why is this something
that this check has to do vs our gate run configuration just detecting and blokcing anythgin that depends on gpu"): the
need sets those platforms serve (`//platforms:served`) are served only to a command that asks (`gpu_work`) -- by the front
door's `--gpu_work`, or by naming its device targets, no wildcard -- so a device test routed by its needs runs on the first
platform that has them, and every other command serves none, as the gate does: a device target, and every target that has
one among its dependencies, is skipped by a pattern and refused by name.

Every action runs on the router's workers (Blake, 2026-11-29: one development path): the desk's own, in the one image's
containers, and the providers' (fsla_devtools.graph.worker); the machine rc's spawn strategy is the remote one, and an
action a target is tagged out of the router for (an allowlist's `opt_outs`, named with why) runs here, unsandboxed.

It holds the machine's disk (`fsla_devtools.disk`): a build, test or run is refused before Bazel starts while a watched
filesystem is under the free-space floor (`disk.floor`), and `bazel --worktree ...` is the worktree tool (`disk.worktrees`:
the cap, the census, a removal that takes the output base with it), which starts no Bazel build; and every Bazel
command first trims the repository cache's downloads unused for `front_door.downloads_max_age_days`, at most once a day
(`disk.downloads`); a build first caps the repo contents cache at `front_door.repo_contents_max_gb` (`disk.contents`, saying
what the live servers keep it over by) and removes the output bases whose workspace is gone and the build-cache entries no code
uses (`disk.stale`).

It runs THE ROUTER (`fsla_devtools.graph.router`), the one build path: before a command that may reach a remote,
NativeLink on this machine, started from the pinned release and configured from `router.router` where it is not running,
is the command's `--remote_cache` and, where it forwards to an executor, its `--remote_executor`; `bazel --router
status|start|stop` reads, starts or stops it. No key reaches Bazel: the router holds every key it sends (its stores'
and its BuildBuddy scheduler's), and Bazel speaks to it on localhost with none.

It runs THE HOST AGENT on every machine that builds, CI included (`fsla_devtools.agent`; Blake, 2026-11-29: one agent
serves every lock): started on demand where none answers, as the user where no sudoers rule offers its root copy, a
connection to it held for the command's whole run (the Bazel it execs inherits it), so it idles out only between
commands; `bazel --agent status|start|stop|rule` reads, starts or retires it, or prints its sudoers rule and install.

It sends THE COMMAND'S PLAN to the router's machine scheduler (`fsla_devtools.graph.plan`): before a build or a test,
its GPU steps by need set, from Bazel's own query, settled as Bazel's Build Event Protocol reports them done and let go
at the command's end, so a box the command uses is not ended while it has GPU steps to come; before a run, its target's
needs, which the terminal never meets (the run is refused).

It runs HEAVY WORK THAT IS NO BAZEL ACTION (`heavy`): `bazel --heavy [-C DIR] -- <command...>` runs a command
-- a cargo build of the NativeLink fork, which builds outside Bazel -- as an action runs: the quiet lock shared,
niced, and under "machine" inside the build's slice, so its memory is the builds' budget's.

It installs THE BUILD'S SLICE (`bazel --slice`: `fsla_devtools.graph.build_limit`), the systemd user slice every server joins
where `machine.build_limit` is "machine".

It runs THE MACHINE'S COMMANDS (`bazel --machine init|check|show|get|clock`: `fsla_devtools.machine`), the machine's setup, its
check and its clock lock, for the checkout it is run in and its `.github/machine.json` declaration.

It reads THE NIGHTLY REPRODUCIBILITY BUILD (`bazel --repro digests EXEC_LOG.json OUT.json`, `bazel --repro compare A.json
B.json`: `fsla_devtools.graph.repro`), which the reusable `repro.yml` workflow runs on a fresh runner.

It records THE WORKSPACE'S PINNED ARCHIVES (`fsla_devtools.graph.warmup.record`): the
archives its locks and pins name, by URL and digest, in the build cache's `warm/` when its locks change, which a
provider's start fetches and unpacks on the provider itself (its warm-up).

It runs THE GPU BOX a router's provider serves (`fsla_devtools.graph.gpu`): `bazel --gpu start|boxes|status|stop|destroy|
image|prepare|ssh` starts, reads, stops and ends the provider's box, its worker on the provider's scheduler through
ssh's tunnel -- by THE ROUTER'S OWNER's code, as `bazel --router status|start|stop` is (`router.as_owner`): the router
and the workspace's fsla-devtools pin are independent (Blake, 2026-12-02, T337), so a front door at any commit runs no
router, placer or box code of its own where the machine config names the owner; it starts the router by the owner's
code and speaks to it by its endpoint, its headers and its placer's socket, refusing only another protocol
(`router.PROTOCOLS`).

It builds a workspace's BUNDLES (`fsla_devtools.graph.bundle`), which no repository rule builds: `bazel --bundle NAME
[PATH]` builds one in its own workspace into the bundle cache (`machine.build_cache`'s `bundles/`, bounded by
`front_door.bundles_max_gb`) and points the workspace at it, and before any command that reads repositories it builds the
checkout's bundle a command names (`--repo_env=<worktree_env>=PATH`) and a commit's bundle on its first miss.

It is the BOOTSTRAP's entry (`fsla_devtools.pinned`): `python3 bazel/bazel --bootstrap`, by the machine's own `python3`
before `bazel` exists, installs the pinned bazelisk and links `bazel` to it.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from fsla_devtools import agent, config, pinned
from fsla_devtools.disk import contents, downloads, floor, stale, worktrees
from fsla_devtools.graph import build_limit, bundle, devices, epochs, placement, plan, platforms, router, routerdb, warmup

#: the commands whose whole run is a build, and those whose build comes before a phase that holds no lock
BUILDS = ("build",)
TESTS = ("test",)
#: the commands that run actions without being a build or a test (their steps carry the command's id too, so a box
#: started for one is named for it, not `hand`)
RUNS = ("run",)
#: the module this checkout is, overriding a workspace's pin of it
MODULE = "fsla_devtools"
CHECKOUT = Path(__file__).resolve().parents[2]
#: THE GATE CONFIG (`--config=gate`), once for every repository: this checkout's `bazel/gate.bazelrc`
GATE_RC = CHECKOUT / "bazel" / "gate.bazelrc"


def _split(argv: list[str]) -> tuple[list[str], str | None, list[str]]:
    """(startup options, the command, its arguments): the command is the first word that is not an option, so a
    startup option is written `--name=value`."""
    for i, word in enumerate(argv):
        if not word.startswith("-"):
            return argv[:i], word, argv[i + 1:]
    return argv, None, []


def _cache() -> Path:
    return Path(config.machine("machine.build_cache")) / "bazel"


def bundles() -> Path:
    """The bundle cache (fsla_devtools.graph.bundle): the bundles by content, and the commits they are built from."""
    return Path(config.machine("machine.build_cache")) / "bundles"


#: the words the Bazel client answers itself (`bazel --help`, `bazel --version`): no server, no scope, no options added
CLIENT_ANSWERS = ("--help", "--version")
#: the commands that read no repository, so no bundle is built before them
NO_BUNDLES = (None, "shutdown", "clean", "version", "help", "info", "license")
#: the commands that reach no remote, so the router is not started for them
ROUTERLESS = (None, "shutdown", "clean", "version", "help", "license", "query")


def _write(path: Path, text: str) -> Path:
    """`text` at `path`, replaced through a rename only when it differs, so a concurrent reader sees a whole file."""
    if not path.is_file() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        with os.fdopen(fd, "w") as out:
            out.write(text)
        os.replace(tmp, path)
    return path


#: BUILD WITHOUT THE BYTES, under the router: a build downloads the
#: outputs of the targets it was asked for and what a local action or test reads, never the intermediates, so an output
#: base holds what the checkout runs; an output the cache evicted mid-build is rebuilt, the build retried. Bazel 9's
#: defaults, written here so a user rc read before this one cannot widen them; without a remote they change nothing
#: THE RETRY THAT OUTLASTS A ROUTER RESTART (T313, 2026-12-02: nine merge-queue gates and twenty-five agent logs failed with
#: `Exit 34: UNAVAILABLE: io exception`, each within seconds of the router's restart -- a devtools landing moves
#: `router.devtools`, the next front door restarts NativeLink under every other workspace's running build, and the start
#: takes 13 to 107 s with the endpoint closed). Bazel's default (5 retries, backoff capped at 5 s) gives up after about 10 s;
#: 25 retries capped at 10 s keep one call retrying for about 3 minutes, past the longest start seen, and an action the
#: restart killed runs again. It covers a transient loss of the router's endpoint; a router that stays down longer, and an
#: action that fails (its exit code is no RPC error), still fail -- and a refusal the router gives at dispatch (no executor
#: covers the step, a tier's budget) takes as long to surface.
REMOTE_RETRIES = ("--remote_retries=25", "--remote_retry_max_delay=10s")
REMOTE_ALWAYS = ("--remote_download_outputs=toplevel", "--experimental_remote_cache_eviction_retries=5",
                 *REMOTE_RETRIES)
#: THE BUILD WITHOUT RUNFILE LINKS: `bazel build` writes each target's runfiles manifest and no tree of links in `bazel-bin`
NO_RUNFILE_LINKS = "--nobuild_runfile_links"
#: THE SPAWN STRATEGIES under the router: its workers, and here only an action tagged `local`, `no-remote` or
#: `no-remote-exec` (an allowlist's `opt_outs`, each named with why: fsla_devtools.hermetic); no plain sandbox
REMOTE_STRATEGY = "--spawn_strategy=remote,local"


def remote() -> list[str]:
    """The machine rc's remote lines: build without the bytes always; the router's endpoint as the cache
    (`fsla_devtools.graph.router`); the executor, its jobs and its platform where it serves one (its desk's worker or
    its executors: `router.executor`, its platform `router.host_properties`). No key: the router holds them."""
    lines = [f"common {flag}" for flag in REMOTE_ALWAYS] + router.rc_lines()
    executor = router.executor()
    if executor:
        lines += [f"build {shlex.quote('--remote_executor=' + executor)}",
                  f"build --jobs={config.machine('router.remote_jobs')}", f"build {REMOTE_STRATEGY}"]
        lines += [f"build {shlex.quote(f'--remote_default_exec_properties={key}={value}')}"
                  for key, value in sorted(router.host_properties().items())]
    return lines


def server_jvm_flags() -> list[str]:
    """The JVM flags that make a Bazel server give back its free heap, from the machine's `front_door.server_gc_interval_secs`,
    `front_door.server_heap_max_free_percent` and `front_door.server_heap_min_free_percent` (a null key adds none)."""
    interval = config.machine("front_door.server_gc_interval_secs")
    high = config.machine("front_door.server_heap_max_free_percent")
    low = config.machine("front_door.server_heap_min_free_percent")
    if low is not None and high is not None:
        low = min(low, high)  # the JVM refuses a minimum above the maximum
    return ([f"-XX:G1PeriodicGCInterval={interval * 1000}"] if interval is not None else []) + (
        [f"-XX:MaxHeapFreeRatio={high}"] if high is not None else []) + (
        [f"-XX:MinHeapFreeRatio={low}"] if low is not None else [])


def machine_rc() -> Path:
    """The machine's settings as an rc file, regenerated from the dev config on every run."""
    cache = _cache()
    text = (
        "# written by fsla_devtools.graph.front_door from the dev config; regenerated every run\n"
        #: Bazel's caches, each where `front_door.json` places it (`front_door.disk_cache`, `front_door.repository_cache`,
        #: `front_door.repo_contents_cache`): honoured as given, no notion of a disk
        f"common --disk_cache={config.machine('front_door.disk_cache')}\n"
        f"common --repository_cache={config.repository_cache()}\n"
        f"common --repo_contents_cache={config.repo_contents_cache()}\n"
        #: the bundle cache the `bundle` tag's repositories read (fsla_devtools.graph.bundle)
        + f"common --repo_env=FSLA_GRAPH_BUNDLES={bundles()}\n"
        #: an idle server exits sooner than Bazel's three hours (`front_door.server_idle_secs`)
        + (f"startup --max_idle_secs={secs}\n" if (secs := config.machine('front_door.server_idle_secs')) is not None else "")
        #: its JVM returns free heap (`front_door.server_gc_interval_secs` and the free-share keys): startup flags, so a server
        #: running without them restarts once at its next command
        + "".join(f"startup --host_jvm_args={flag}\n" for flag in server_jvm_flags())
        #: the caches' bounds: the disk cache's size, the extracted repositories' age
        + (f"common --experimental_disk_cache_gc_max_size={gb}G\n"
           if (gb := config.machine('front_door.disk_cache_gc_max_size')) is not None else "")
        #: Bazel collects the disk cache only once a server has idled `--experimental_disk_cache_gc_idle_delay` (five minutes);
        #: a server that exits after `server_idle_secs` (three minutes) never idles that long, and the cache grew to 14 GiB
        #: against 8: the collection starts after a third of the server's idle life, with the rest left to finish it
        + (f"common --experimental_disk_cache_gc_idle_delay={max(1, secs // 3)}s\n"
           if config.machine('front_door.disk_cache_gc_max_size') is not None
           and (secs := config.machine('front_door.server_idle_secs')) is not None else "")
        + (f"common --repo_contents_cache_gc_max_age={days}d\n"
           if (days := config.machine('front_door.repo_contents_cache_gc_max_age')) is not None else "")
        #: the machine's devices, as the config names them (fsla_devtools.graph.devices): the `host_gpu` repository's input
        + devices.rc_line(devices.configured())
        #: the build's limit: each server's share of the machine (fsla_devtools.graph.build_limit)
        + "".join(f"build {flag}\n" for flag in build_limit.resources(build_limit.budget()))
        + "".join(f"{line}\n" for line in remote())
        #: a build writes the runfiles' manifests and no tree of links (a run or a test creates the tree it runs)
        + f"build {NO_RUNFILE_LINKS}\n"
        #: `router.remote_upload` false, or the router's BuildBuddy tier: a local build reads the remote cache and does not
        #: upload its results
        + ("" if router.uploads() else "build --noremote_upload_local_results\n"))
    # named by its content: checkouts pinned to different versions of this module write different text, and each keeps its own
    # file instead of overwriting the other's mid-run (the write itself is a rename, and skipped when unchanged)
    path = _write(cache / f"machine-{hashlib.sha256(text.encode()).hexdigest()[:12]}.bazelrc", text)
    _use_machine_rc(path)
    return path


#: how long a machine rc may go unused before the front door deletes it: every run through the front door touches the one it
#: uses, so one a day old belongs to no front door that still runs
MACHINE_RC_UNUSED_SECS = 24 * 3600


def _use_machine_rc(current: Path, now: float | None = None) -> list[Path]:
    """Marks `current` used now, and deletes every other `machine-*.bazelrc` beside it unused for `MACHINE_RC_UNUSED_SECS`: a
    machine rc is named by its content, so each change of the machine's config or this module left one behind, and one
    written before a cache key existed (`front_door.repository_cache`) kept naming the old default location to every
    Bazel that read it. Returns the files deleted."""
    now = time.time() if now is None else now
    with contextlib.suppress(OSError):
        os.utime(current, (now, now))
    gone = []
    for old in current.parent.glob("machine-*.bazelrc"):
        try:
            if old != current and now - old.stat().st_mtime > MACHINE_RC_UNUSED_SECS:
                old.unlink()
                gone.append(old)
        except OSError:
            pass
    return gone


#: THE MACHINE'S DEV CONFIG AS A TEST FINDS IT: a link in the checkout's output-link directory (`.bazel/`, ignored) to the
#: directory the front door was run with, which a test that takes the machine's locks (a tier, a check of the commit,
#: bazel/defs.bzl) reads from the checkout it resolves -- never a test environment variable, whose value would key every
#: test by the machine's path
DEV_CONFIG_LINK = Path(".bazel") / "dev-config"


def dev_config_link(workspace: Path) -> Path:
    """`DEV_CONFIG_LINK` in `workspace`, pointing at this run's dev config; replaced through a rename only when it moved."""
    link, target = workspace / DEV_CONFIG_LINK, str(config.directory())
    if not link.is_symlink() or os.readlink(link) != target:
        link.parent.mkdir(parents=True, exist_ok=True)
        tmp = link.with_name(f".{link.name}.{os.getpid()}")
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(target)
        os.replace(tmp, link)
    return link


def _module_text(workspace: Path) -> str:
    return (workspace / "MODULE.bazel").read_text() if (workspace / "MODULE.bazel").is_file() else ""


def module_name(workspace: Path) -> str:
    """The workspace's module name (`module(name = "...")` of its module file), "" where it has none."""
    found = re.search(r'(^|\n)module\(\s*name\s*=\s*"([^"]+)"', _module_text(workspace))
    return found.group(2) if found else ""


def depends_on_module(workspace: Path) -> bool:
    """Whether the workspace's module file depends on this module (`bazel_dep(name = "fsla_devtools", ...)`)."""
    return re.search(rf'bazel_dep\(\s*name\s*=\s*"{MODULE}"', _module_text(workspace)) is not None


def is_module(workspace: Path) -> bool:
    """Whether the workspace is this module itself (`module(name = "fsla_devtools", ...)`)."""
    return re.search(rf'(^|\n)module\(\s*name\s*=\s*"{MODULE}"', _module_text(workspace)) is not None


#: set by the environment extension's `bundle` tag for a commit it builds: the workspace builds by ITS OWN pins, so no
#: module is overridden with the checkout this front door runs from (an old commit would build against today's rules)
OWN_PINS = "FSLA_GRAPH_OWN_PINS"


STATUS = CHECKOUT / "bazel" / "status.sh"


def workspace_rc(workspace: Path) -> Path | None:
    """The workspace's own settings, where it depends on this module: the build's stamp, this checkout's `bazel/status.sh`
    as its `--workspace_status_command` (the one stamp script of every repository), and, where the build is not one by the
    workspace's own pins (`OWN_PINS`), this checkout as the override of its `fsla_devtools` pin and the machine's
    execution platforms (`fsla_devtools.graph.platforms`, whose `//platforms` an older pin lacks) -- which this module's
    own workspace takes too."""
    depends, own_pins = depends_on_module(workspace), os.environ.get(OWN_PINS)
    if not depends and not is_module(workspace):
        return None
    return _write(_cache() / "workspaces" / f"{_workspace_key(workspace)}.bazelrc", (
        f"# written by fsla_devtools.graph.front_door for {workspace.name}: the fsla-devtools checkout it ran from\n"
        + (f"build --workspace_status_command={STATUS}\n" if depends else "")
        + ("" if own_pins or not depends else f"common --override_module={MODULE}={CHECKOUT}\n")
        + ("" if own_pins else "".join(f"{line}\n" for line in platforms.rc_lines(_cache().parent / "platforms")))
        #: the epochs of the sessions a lost box refused (`fsla_devtools.graph.epochs`), the workspace's own
        + epochs.rc_line(epochs.read(epochs_file(workspace)))))


def epochs_file(workspace: Path) -> Path:
    """The workspace's epoch file (`fsla_devtools.graph.epochs`), beside its rc file in the build cache."""
    return _cache() / "workspaces" / f"{_workspace_key(workspace)}.epochs.json"


def _workspace_key(workspace: Path) -> str:
    text = f"{workspace.resolve()}:{os.environ.get(OWN_PINS) or ''}:{config.directory()}"
    return hashlib.sha256(text.encode()).hexdigest()[:16]


#: how much of Bazel's stderr the front door keeps to read for the refusals it explains
SCAN_BYTES = 1 << 20


def _pump(fd: int, out, keep: bytearray) -> None:
    """Pass what Bazel writes on `fd` through to `out` as it comes, keeping the last `SCAN_BYTES` of it."""
    while True:
        try:
            chunk = os.read(fd, 65536)
        except InterruptedError:
            continue
        except OSError:  #: a pty's master reads EIO once its slave is closed
            return
        except KeyboardInterrupt:
            continue
        if not chunk:
            return
        out.write(chunk)
        out.flush()
        keep += chunk
        del keep[:-SCAN_BYTES]


def announcement(record: dict) -> str:
    """The line a step's start of a box on demand is announced by (a "start" of the placer's log)."""
    step = record.get("program") or record.get("step") or "a step"
    return (f"gpu: starting a {record.get('provider')} box on demand for {step} (step {str(record.get('step'))[:12]}): "
            f"it needs {', '.join(record.get('needs') or [])}; named {record.get('box')}\n")


def held(record: dict) -> str:
    """The line a box kept past its idle hold for this command's planned GPU steps is announced by (a "held" box event)."""
    return (f"gpu: the {record.get('provider')} box {record.get('name') or record.get('box')} stays up past its idle hold "
            f"({record.get('hold')} s): this command has GPU steps still to come\n")


class Announcer(threading.Thread):
    """Prints, on the command's own output, each box the router starts on demand for a step of this command: the
    router's journal (fsla_devtools.graph.routerdb: `placements` and `box_events`) read from where it was at the
    command's start, the "start" records naming `command` (the id the front door sent in `placement.COMMAND_HEADER`),
    and, where the command asked an idle hold, the hold in force the box's minder logs for a provider its steps were
    placed on (`placement.hold_in_force`); and a box its minder keeps past its idle hold for this command's planned GPU
    steps still to come (`held`). A router of protocol 1 (`router.PROTOCOLS`) keeps its journal in a file,
    `placements.jsonl`, which is tailed instead (`spoken`)."""

    TABLES = ("placements", "box_events")

    def __init__(self, command: str, out, folder: Path | None = None, spoken: int | None = None):
        super().__init__(daemon=True)
        self.command, self.out = command, out
        self.folder = folder if folder is not None else router.state_dir()
        if spoken is None:
            spoken = (router._state() or {}).get("protocol", router.PROTOCOL) if folder is None else router.PROTOCOL
        #: THE FILE OF A PROTOCOL-1 ROUTER, read from its size at the command's start
        self.file = self.folder / "placements.jsonl" if spoken < 2 else None
        self.offset = self.file.stat().st_size if self.file is not None and self.file.exists() else 0
        try:
            self.at: dict | None = routerdb.last_ids(self.folder, self.TABLES) if self.file is None else {}
        except (OSError, sqlite3.Error):
            self.at = None
        self.stop = threading.Event()
        #: the idle hold this command asked of each provider its steps were placed on (a "place" record's `idle_hold_s`),
        #: and the holds in force already printed
        self.asked: dict[str, int] = {}
        self.said: set[tuple[str, object]] = set()

    def _tail(self) -> list[dict]:
        """A protocol-1 router's file's whole lines written since the last read (a rotated file from its start)."""
        try:
            with open(self.file, "rb") as f:
                if os.fstat(f.fileno()).st_size < self.offset:
                    self.offset = 0
                f.seek(self.offset)
                data = f.read()
        except OSError:
            return []
        whole = data.rfind(b"\n") + 1
        self.offset += whole
        found = []
        for line in data[:whole].splitlines():
            with contextlib.suppress(ValueError):
                found.append(json.loads(line))
        return found

    def poll(self) -> None:
        if self.file is not None:
            found = self._tail()
        else:
            try:
                if self.at is None:
                    #: no database at the command's start (no router yet): every record from its first
                    self.at = {}
                found = routerdb.records(self.folder, self.TABLES, ("place", "start", "box"), self.at, self.command)
            except (OSError, sqlite3.Error):
                return
        for record in found:
            if record.get("op") == "start" and record.get("command") == self.command:
                self.out.write(announcement(record).encode())
                self.out.flush()
            elif record.get("op") == "place" and record.get("command") == self.command:
                if record.get("idle_hold_s") is not None and record.get("box"):
                    self.asked[router.kind_of_name(str(record["box"]))] = int(record["idle_hold_s"])
            elif record.get("op") == "box" and record.get("event") == "held" \
                    and self.command in (record.get("commands") or []) and ("held", record.get("box")) not in self.said:
                self.said.add(("held", record.get("box")))
                self.out.write(held(record).encode())
                self.out.flush()
            elif record.get("op") == "box" and record.get("event") == "hold" and record.get("provider") in self.asked:
                key = (record["provider"], int(record["hold"]))
                if key not in self.said:
                    self.said.add(key)
                    self.out.write(placement.hold_in_force(self.asked[record["provider"]], record).encode())
                    self.out.flush()

    def run(self) -> None:
        while not self.stop.wait(0.5):
            self.poll()

    def finish(self) -> None:
        self.stop.set()
        self.join(5)
        self.poll()


def _wait(argv: list[str], err=None, command: str | None = None) -> int:
    """`_run`'s exit code."""
    return _run(argv, err, command)[0]


def _run(argv: list[str], err=None, command: str | None = None, out=None) -> tuple[int, str]:
    """(the exit code, the last of its stderr and then the last of its stdout) of Bazel's client run to its end:
    an interrupt reaches it too (one process group), and it stops its server's work.
    Its stderr passes through as it is written (a terminal gets a pseudo-terminal, so Bazel's progress is what it was)
    and, where it ends in a refusal of a device test no platform serves, the hint after it
    (`fsla_devtools.graph.platforms.unserved_hint`: the opt-in, where the command did not ask for GPU work). `err` is
    where stderr goes, a binary stream (default the real one).
    ITS STDOUT passes through as well, to `out` (default the real one), and is kept and returned too: Bazel's client
    prints on its stdout the output of the actions it ran (a build action's own printed lines, the store step's
    `stored:` line among them), and on its stderr only the `INFO: From <action>:` header over them."""
    import fcntl
    import termios

    out_err = err if err is not None else sys.stderr.buffer
    keep, kept_out = bytearray(), bytearray()
    announcer = Announcer(command, out_err) if command else None
    if announcer:
        announcer.start()
    tty = err is None and sys.stderr.isatty()
    stdout = out if out is not None else sys.stdout.buffer
    if tty:
        master, slave = os.openpty()
        with contextlib.suppress(OSError):
            fcntl.ioctl(slave, termios.TIOCSWINSZ, fcntl.ioctl(sys.stderr.fileno(), termios.TIOCGWINSZ, b"\0" * 8))
        proc = subprocess.Popen(argv, stderr=slave, stdout=subprocess.PIPE)
        os.close(slave)
        reader = threading.Thread(target=_pump, args=(proc.stdout.fileno(), stdout, kept_out), daemon=True)
        reader.start()
        _pump(master, out_err, keep)
        os.close(master)
    else:
        proc = subprocess.Popen(argv, stderr=subprocess.PIPE, stdout=subprocess.PIPE)
        reader = threading.Thread(target=_pump, args=(proc.stdout.fileno(), stdout, kept_out), daemon=True)
        reader.start()
        _pump(proc.stderr.fileno(), out_err, keep)
    while True:
        try:
            code = proc.wait()
            break
        except KeyboardInterrupt:
            continue
    reader.join()
    proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()
    if announcer:
        announcer.finish()
    if code:
        hint = platforms.unserved_hint(keep.decode(errors="replace"), platforms.serves(argv))
        if hint:
            out_err.write(f"{hint}\n".encode())
            out_err.flush()
    return code, keep.decode(errors="replace") + "\n" + kept_out.decode(errors="replace")


#: THE STORE STEP'S LINE for a sample it stored now (fsla_devtools.results.store_step), its label the first word after it
STORED = re.compile(r"^stored: (@\S+) sample ", re.M)


def stored_labels(text: str) -> list[str]:
    """The labels a build's output says the store step stored now, each once, in order."""
    return list(dict.fromkeys(STORED.findall(text)))


def publish_releases(events: Path, workspace: Path, rest: list[str]) -> list[str]:
    """Use successful BEP completions, including local cache hits, to retry a named publication."""
    from fsla_devtools.results import artifacts, store_step
    from fsla_devtools.results.store import label_path

    targets = {}
    with events.open("rb") as stream:
        for line in stream:
            if b"checkpoint-release" not in line:
                continue
            event = json.loads(line)
            done = event.get("completed", {})
            if done.get("success") and "checkpoint-release" in done.get("tag", []):
                targets[event["id"]["targetCompleted"]["label"]] = None

    stored = []
    for target in targets:
        if not target.startswith("//"):
            raise ValueError("expected a workspace checkpoint target")
        relative = label_path("@local" + target)
        base = workspace / ".bazel/bin" / Path(*relative.parts[1:])
        receipt = json.loads(base.with_name(base.name + ".stored.json").read_bytes())
        if isinstance(receipt, list):  # a failed fit has no checkpoint, the store handled its error
            continue
        label, run = receipt["release"], receipt["run"]
        if label_path(label).parts[1:] != relative.parts[1:]:
            raise ValueError("release receipt differs from the built target")
        if target not in rest and label not in rest and ":" + relative.name not in rest:
            raise ValueError("release assets require an explicitly named publication target")
        mount = platforms.results_mount()
        if not mount:
            raise ValueError("release publication requires a configured results checkout")
        directory = base.with_name(base.name + ".sample.product")
        sample = store_step.read(directory)
        if sample["label"] != label or sample["run"] != run or not sample.get("artifacts"):
            raise ValueError("release request differs from the declared sample")
        # Bazel presents declared sandbox inputs as symlinks. Check the materialized host outputs here.
        if any((directory / name).is_symlink() for name in sample["artifacts"]):
            raise ValueError("expected a regular checkpoint file on the host")
        result = store_step.store(directory, Path(mount[0]), run, publisher=artifacts.publish)
        if result["stored"]:
            print(f"stored: {label} sample {run}", flush=True)
        stored.append(label)
    return stored


def after_store(labels: list[str]) -> int:
    """A STORE LANDS WHAT IT STORES (Blake, 2026-12-05): after a build that stored samples, the machine's landing
    (`front_door.after_store`, handed the labels) runs; the exit code is 0 where it ran and succeeded or nothing was
    stored. A landing that FAILS, or CANNOT RUN (the command missing, not executable), is the command's failure -- a
    store that cannot land fails loudly (Blake, 2026-12-05): the samples stay in the store's checkout and the command
    exits non-zero, saying so. With none configured the samples stay too, and the command says so, exiting 0."""
    if not labels:
        return 0
    command = config.machine("front_door.after_store")
    if not command:
        sys.stderr.write(f"front door: stored {len(labels)} sample(s) and no landing is configured "
                         "(`front_door.after_store`): they stay in the store's checkout\n")
        return 0
    sys.stderr.write(f"front door: landing {len(labels)} stored sample(s): {' '.join(command)}\n")
    try:
        code = subprocess.run([*command, *labels], check=False).returncode
    except OSError as error:
        sys.stderr.write(f"front door: the landing could not run ({error}): the samples stay in the store's checkout, "
                         "unlanded; this command fails\n")
        return 1
    if code:
        sys.stderr.write(f"front door: the landing exited {code}: the samples stay in the store's checkout, unlanded; "
                         "this command fails\n")
    return code


def building(head: list[str], command: str, rest: list[str], announce: str | None = None,
             restart: Callable[[list[str]], list[str]] | None = None, workspace: Path | None = None) -> int:
    """A build or test command, to its end (`_run`: a device test no platform serves is refused with the hint, and a
    box the router starts on demand for one of its steps is announced, by the id `announce`).

    STRICT BOX AFFINITY, AUTOMATIC (T394): a build whose assembly of a session's rounds refused rounds from more than one
    box (a box was lost under the session; `fsla_devtools.timing.rounds`) names the session (`epochs.MARKER`); `restart`
    is given the named keys, bumps their epochs and returns the head of the same command with them, and the build runs
    again with that session's rounds keyed anew -- the whole group together, on the group's one box, no cache serving
    the lost box's rounds -- at most `epochs.RESTARTS` times (`fsla_devtools.graph.epochs`)."""
    for attempt in range(epochs.RESTARTS + 1):
        # Reuse the router's or caller's event stream. Host builds otherwise need a temporary one.
        with contextlib.ExitStack() as stack:
            args, events = rest, None
            if workspace and command == "build":
                events = plan.event_file(rest, workspace)
                if not events:
                    events = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "build.json"
                    args = with_flags(rest, [f"{plan.BEP_FLAG}={events}"])
            code, text = _run([*head, command, *args], command=announce)
            labels = stored_labels(text)
            if not code and events:
                try:
                    labels.extend(publish_releases(events, workspace, rest))
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                    print(f"front door: checkpoint publication failed: {exc}", file=sys.stderr)
                    code = 1
        landing = after_store(labels)
        keys = epochs.stale_keys(text) if code and restart else []
        if not keys or attempt == epochs.RESTARTS:
            return code or landing
        sys.stderr.write(f"front door: {', '.join(keys)} ran on more than one box (one was lost): running it again, its "
                         f"rounds together ({attempt + 1} of {epochs.RESTARTS})\n")
        head = restart(keys)
    return code or landing


def heavy(argv: list[str]) -> int:
    """`bazel --heavy [-C DIR] -- <command...>`: HEAVY WORK THAT IS NO BAZEL ACTION (on 2026-11-30 a cargo build of the
    NativeLink fork beside the machine's Bazel servers filled its memory) run as an action runs, in `DIR`
    (the caller's directory by default: an FSLA checkout, where `bazel` reaches this front door) -- under the quiet lock
    shared, niced, and under "machine" in a scope of the build's slice, whose MemoryHigh throttles it with the builds
    (`fsla_devtools.locks.host`'s runner, `fsla_devtools.graph.build_limit.in_slice`)."""
    from fsla_devtools.locks import host

    where = None
    if argv[:1] == ["-C"] and len(argv) > 1:
        where, argv = Path(argv[1]).expanduser(), argv[2:]
    if argv[:1] != ["--"] or len(argv) < 2:
        raise SystemExit("usage: bazel --heavy [-C DIR] -- <command...>")
    if where is not None:
        if not where.is_dir():
            raise SystemExit(f"bazel --heavy: -C {where}: no such directory")
        os.chdir(where)
    return host._main(["--label", "heavy", *argv])


def with_flags(rest: list[str], flags: list[str]) -> list[str]:
    """A command's arguments with `flags` added before its `--`, after which every word is a target pattern (a flag
    after it is read as a negative pattern: the merge queue's gate, `test --config=gate -- //...`)."""
    if "--" not in rest:
        return [*rest, *flags]
    at = rest.index("--")
    return [*rest[:at], *flags, *rest[at:]]


#: THE COMMANDS A GPU PLATFORM IS SERVED TO WHERE THEY ASK: those that configure targets
ANALYSES = ("build", "test", "run", "cquery", "aquery")
#: the gate's configuration (bazel/gate.bazelrc), which serves no GPU platform whatever the command asks
GATE_CONFIG = "gate"


def gated(rest: list[str]) -> bool:
    """Whether a command's arguments (before its `--`) name the gate's configuration (`--config=gate`, `--config gate`)."""
    words = rest[:rest.index("--")] if "--" in rest else rest
    return any(w == f"--config={GATE_CONFIG}" or (w == "--config" and nxt == GATE_CONFIG)
               for w, nxt in zip(words, [*words[1:], None], strict=True))


def gpu_work(head: list[str], command: str | None, rest: list[str], asked: bool | None,
             workspace: Path) -> tuple[list[str], list[plan.Step] | None]:
    """GPU WORK IS OPT-IN (Blake, 2026-12-10: "so did it fix it by tagging thigns incorreclty? saying they need gpu when
    they dont?"; shown the default of no GPU unless a command asks: "ok"): the flags that serve this machine's GPU platforms
    to the command (`platforms.served_flags`), and the plan's rows where the front door read them, or none. A command asks
    by the front door's `--gpu_work` (`asked`), or by NAMING ITS DEVICE WORK -- a build, test or run whose every pattern
    names a target, no wildcard, one of which has a device target in its closure (`plan.device_work`, the plan's own
    query); `--nogpu_work` asks for none. The gate's configuration serves none (`--gpu_work` beside it is refused), and a
    command that asks for none serves none: a device target is skipped by its pattern and refused by name, the refusal's
    hint naming the flag (`platforms.unserved_hint`). What it serves is said on the command's own output."""
    if asked and command not in ANALYSES:
        raise SystemExit(f"front door: {platforms.GPU_WORK_FLAG} serves GPU platforms to a command that configures "
                         f"targets ({', '.join(ANALYSES)}), not `{command}`")
    if asked and gated(rest):
        raise SystemExit(f"front door: {platforms.GPU_WORK_FLAG} with --config={GATE_CONFIG}: the gate serves no GPU "
                         f"platform; a device target is built by a command of its own with {platforms.GPU_WORK_FLAG}")
    if asked is False or command not in ANALYSES or gated(rest):
        return [], None
    rows = None
    if not asked:
        if command not in (*BUILDS, *TESTS, *RUNS):
            return [], None
        rows = plan.device_work(head, command, rest, workspace)
        if not rows:
            return [], None
        labels = sorted({s.label for s in rows})
        more = f" and {len(labels) - 1} more" if len(labels) > 1 else ""
        print(f"gpu: this command names its device work ({labels[0]}{more}): this machine's GPU platforms are served, "
              f"as {platforms.GPU_WORK_FLAG} serves them", file=sys.stderr, flush=True)
    else:
        print(f"gpu: {platforms.GPU_WORK_FLAG}: this machine's GPU platforms are served to this command",
              file=sys.stderr, flush=True)
    return platforms.served_flags(), rows


def gpu_action(argv: list[str]) -> str | None:
    """The action of `bazel --gpu [--provider KIND] ACTION ...`: its first word that is neither an option nor
    `--provider`'s value."""
    words = iter(argv)
    for word in words:
        if word == "--provider":
            next(words, None)
        elif not word.startswith("-"):
            return word
    return None


def main(argv: list[str], workspace: Path) -> int:
    """The front door for the workspace at `workspace` (the stub's repository); `--worktree ...`, the worktree tool
    (`fsla_devtools.disk.worktrees`); `--router ...`, the router's status, start and stop
    (`fsla_devtools.graph.router`); `--gpu ...`, the GPU box's (`fsla_devtools.graph.gpu`); `--agent ...`, the host
    agent's (`fsla_devtools.agent`); `--heavy ...`, a heavy command that is no Bazel action, in the build's slice
    (`heavy`); `--slice`, the build's slice written from the machine and started (`build_limit.install`); `--machine ...`,
    the machine's setup commands `init`, `check`, `show`, `get` and `clock` (`fsla_devtools.machine`);
    `--repro digests|compare`, the nightly reproducibility build's reading of an execution log (`fsla_devtools.graph.repro`);
    `--tripwire ...`, the hooks' content checks (`fsla_devtools.tripwire`) in the current repository; `--pre-commit`, the
    commit hook (`fsla_devtools.commit_hook`: the tripwire over the staged diff, then the checks tagged `commit`);
    `--bootstrap ...`, the machine's one step before `bazel` exists (`fsla_devtools.pinned`), run by the machine's
    `python3`."""
    if argv[:1] == ["--bootstrap"]:
        return pinned.main(argv[1:])
    if argv[:1] == ["--tripwire"]:
        from fsla_devtools import tripwire

        return tripwire.main(argv[1:])
    if argv[:1] == ["--pre-commit"]:
        from fsla_devtools import commit_hook

        return commit_hook.main(argv[1:], workspace)
    if argv[:1] == ["--worktree"]:
        return worktrees.main(argv[1:], workspace)
    if argv[:1] == ["--router"]:
        #: THE OWNER'S CODE, never this front door's (`router.as_owner`, T337); this one's where it is the owner's
        ran = router.as_owner("fsla_devtools.graph.router", argv[1:])
        return router.main(argv[1:]) if ran is None else ran
    if argv[:1] == ["--gpu"]:
        from fsla_devtools.graph import gpu

        if gpu_action(argv[1:]) in (*gpu.ROUTED, "ssh"):
            #: THE ROUTER RUNS EVERY ACTION ON A BOX and holds each box in its memory (`gpu.ROUTED`), so an action by hand
            #: starts it first, by the owner's code
            router.ensure()
        ran = router.as_owner("fsla_devtools.graph.gpu", argv[1:])
        return gpu.main(argv[1:]) if ran is None else ran
    if argv[:1] == ["--agent"]:
        return agent.main(argv[1:])
    if argv[:1] == ["--heavy"]:
        return heavy(argv[1:])
    if argv[:1] == ["--slice"]:
        return build_limit.install()
    if argv[:1] == ["--repro"]:
        from fsla_devtools.graph import repro

        return repro.main(argv[1:])
    if argv[:1] == ["--machine"]:
        from fsla_devtools import machine

        return machine.main(argv[1:], workspace)
    if argv[:1] == ["--bundle"]:
        floor.hold("build", workspace)
        return bundle.main(argv[1:], workspace, bundles(), config.machine("front_door.bundles_max_gb"))
    real = os.environ.get("BAZEL_REAL")
    if not real:
        raise SystemExit("bazel/bazel is the graph's front door, which bazelisk runs in Bazel's place: run `bazel`, the "
                         "pinned bazelisk (`python3 bazel/bazel --bootstrap` links it)")
    downloads.trim_if_due()
    startup, command, rest = _split(argv)
    if any(word in CLIENT_ANSWERS for word in startup):
        #: the client answers these itself, starting no server: it reads the word as the command, so a startup option
        #: after it (the build limit's, the rcs') is an unrecognized option and one before `--version` an unknown one
        os.execv(real, [real, *argv])
    #: THE COMMAND'S TIME VALUE (`--gpu_urgency_dph`, the front door's own): a header the router's placement reads, no part
    #: of any action's key (fsla_devtools.graph.placement.urgency_flags)
    rest, urgency = placement.urgency_flags(rest)
    #: ITS OWN IDLE HOLD (`--gpu_idle_hold_min=<minutes>`, 0: none): how long a box its steps ran on stays after its last
    rest, hold = placement.idle_hold_flags(rest)
    #: ITS OPT-IN TO GPU WORK (`--gpu_work`, the front door's own: `gpu_work`)
    rest, asked = platforms.gpu_work_flag(rest)
    #: WHAT IT UNDERSTOOD of either, on the command's own output, before the build's
    for line in placement.understood(urgency, hold):
        print(line, file=sys.stderr, flush=True)
    #: THE COMMAND'S ID, process and workspace, with which the router's log names a box it starts for this command's step
    #: and the actions it places for it (`Announcer`, `boxlog`), and its steps' history keys a target by its workspace
    announce = uuid.uuid4().hex[:12] if command in BUILDS or command in TESTS else None
    #: a `run`'s actions carry its id as well, though its output announces nothing (the program's is its own)
    named = announce or (uuid.uuid4().hex[:12] if command in RUNS else None)
    rest = [*urgency, *hold, *(placement.command_flags(named, os.getpid(), module_name(workspace)) if named else []), *rest]
    if command == "coverage":
        raise SystemExit("bazel coverage is refused: its instrumented build differs from the graph's, and the graph has "
                         "no coverage target")
    if command in floor.FLOORED:
        worktrees.sweep(workspace)
        floor.hold(command, workspace)
        contents.trim_if_due()
        stale.trim_if_due()
    dev_config_link(workspace)
    #: THE HOST AGENT before the rc, on every machine: this machine's platforms' lock grants are its offers, every
    #: worker's container mounts its directory, and the connection kept through the command (inherited by the Bazel it
    #: execs) keeps it from idling out under a build whose actions will ask it for their locks
    agent.keep()
    if command not in NO_BUNDLES:
        #: THE BUNDLES FIRST: a checkout's bundle the command names, and a commit's bundle on its first miss, each built
        #: by its own workspace's front door before this command starts its server
        bundle.first(workspace, rest, bundles(), config.machine("front_door.bundles_max_gb"))
    if command not in ROUTERLESS:
        #: THE ROUTER before the server: NativeLink running on this config (started on a first need, then it stays up)
        router.ensure()
        #: THE WORKSPACE'S PINNED ARCHIVES for a provider's warm-up (fsla_devtools.graph.warmup): recorded when its locks
        #: change, touched otherwise; a record that fails fails no command (a start then warms what was recorded)
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            warmup.record(workspace)
    own = workspace_rc(workspace)
    if any(build_limit.CGROUP_PARENT.match(word) for word in startup):
        raise SystemExit("front door: --experimental_cgroup_parent is the build limit's (machine.build_limit), never typed")
    head = [real, *startup, *build_limit.startup(workspace), f"--bazelrc={machine_rc()}", f"--bazelrc={GATE_RC}",
            *([f"--bazelrc={own}"] if own else [])]
    build_limit.hold(workspace, head, command)
    #: THE GPU PLATFORMS SERVED, to a command that asks alone (`gpu_work`)
    served, rows = gpu_work(head, command, rest, asked, workspace)
    if command in RUNS:
        #: THE MACHINE SCHEDULER'S CHECK OF A RUN (`plan.check_run`): its program starts on the terminal, which offers
        #: no capability, so a run target that declares a need is refused before Bazel builds it
        refused = plan.check_run(head, rest, workspace)
        if refused:
            print(f"front door: {refused}", file=sys.stderr, flush=True)
            return 2
    if command in BUILDS or command in TESTS:
        def restart(keys: list[str]) -> list[str]:
            """The head again, the workspace's rc rewritten with the keys' epochs one on."""
            epochs.bump(epochs_file(workspace), keys)
            workspace_rc(workspace)  #: the same file, rewritten: the client reads it again
            return head

        #: THE COMMAND'S PLAN (`plan.begin`), where it asked for GPU work: its GPU steps by need set, sent to the
        #: router's scheduler before Bazel runs it, settled as Bazel reports them done and let go at its end; a plan
        #: the router refuses whole (its money's room), or does not admit, refuses the command before any box starts
        try:
            planned = plan.begin(head, command, rest, announce, os.getpid(), workspace, rows) if announce and served \
                else None
        except plan.Refused as refused:
            print(f"front door: {refused}", file=sys.stderr, flush=True)
            return 2
        with planned or contextlib.nullcontext():
            return building(head, command, with_flags(rest, [*served, *(planned.flags if planned else [])]), announce,
                            restart if own else None, workspace=workspace)
    os.execv(real, [*head, *([command] if command else []), *with_flags(rest, served)])
