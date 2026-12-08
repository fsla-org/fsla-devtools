# The machine's commands: set up, check and describe a machine

One command set sets up a machine for any FSLA repository, checks it and describes it. It is the front door's
(`bazel --machine ...`, `fsla_devtools/machine.py`), run by the fsla-devtools commit the checkout pins, so it needs no
environment and no target. The settings it writes and reads are [the dev config](../specs/machine/config-and-locks.md#the-dev-config-and-the-machines-locks).

    python3 bazel/bazel --bootstrap          # the pinned bazelisk and `bazel` ([the bootstrap](bootstrap.md)), before any target
    bazel --machine init [--force]
    bazel --machine check
    bazel --machine show
    bazel --machine get <section.key>
    bazel --machine clock --mhz 1665
    bazel run //:dev_env                     # dev-env: the repository's `tool_run` of `dev-env` of `fsla_devtools/machine.py`
    bazel --worktree remove                  # this worktree, its output base first (the worktree tool)

A repository's part is its declaration, `machine.json` in its `.github` folder (`DECLARATION`; every key is optional, a step whose key is
left out is skipped, and a key outside the list is refused): `hooks` (the directory of its tracked git hooks, relative to the
checkout: `core.hooksPath`), `tools` (the developer's pinned tools, `pins/<name>_pin.json`), `toolkit` (`{"pin", "label"}`: the
toolkit pin the graph's nvcc is held to and the label `bazel query` locates it by), `built` (where the build leaves its output,
relative to the checkout), `checkout_packages` and `env_packages` (the packages the checkout's venv must import from the
checkout and from the graph's environment).

**`init`** writes this machine's config:
- The detected values: the Windows System32 mount and the driver's libraries under WSL, and `store.root` (the sibling
  `fsla-results`). A key already in a file is kept unless `--force`.
- The developer's pinned tools (`tools`), each where it is missing or does not report its pin's version (`fsla_devtools.pinned.ensure`:
  downloaded from the pin's release URL or its `mirror_urls`, asked again after a server error or a dropped connection, its
  release sha256 verified, and the whole release landed under `machine.tools_dir` in its pin's folder). A pinned tool is
  found by its pin (`pinned.installed`), never recorded in the machine's files.
- `fsla_devtools` linked into each checkout's own venv (a one-line `.pth` file naming the checkout's own pin's devtools).
- Each checkout's commit hooks (`hooks`): `core.hooksPath` per worktree, and `fsla.venv` naming the checkout's own `//:dev_env`
  venv, in every worktree that carries the tracked hook; a checkout with no venv of its own is named and left as it is. The
  repository's shared hook becomes a refusal (a checkout reaches it only unwired).
- The action-hook dispatcher, on a machine that has `~/.claude` ([below](#action-hooks)).
- The clock is not set by `init`, because locking it asks for administrator consent once. `init` ends with `check`.

**`check`** prints one row per dependency and exits 1 on any red: the config parses (an undeclared file is red, naming it);
the graph's nvcc reports the toolkit pin's version; each pinned tool its pin's; bazelisk its pin's and `bazel` on PATH is it; the
commit hooks are wired; the dispatcher is installed, wired and rooted; `machine.scratch` is writable; the host agent's rows
(`fsla_devtools.agent.checks`: it answers, started where none does, what it offers, its installed root copy); the build's limit
(`build_limit.checks`); `machine.devices` names exactly the devices nvidia-smi names (`devices.checks`; red prints the line to set);
the clock is set or the host is marked unlocked; the worktrees folder exists; and `fsla_devtools` imports in the checkout's own
venv from the devtools its front door runs.

<a id="action-hooks"></a>
**The action-hook dispatcher** (`fsla_devtools.hooks.dispatcher`, installed as `~/.claude/hooks/repo_hooks.py`). A rule enforced by
a hook holds only in a session that fires it, and a session may start in any checkout, so `init` installs the one generic
dispatcher at the user level and `check` has a row that it is current, wired and rooted. It runs a checkout's tracked
`.claude/action-hooks.json` entries in two kinds of checkout. A checkout a call WORKS IN (a Bash command's directory, each `cd` and
`git -C` in it, an edited file's path) runs every entry whose `matcher` matches the tool, the refusing hooks among them. A
checkout a call merely REFERENCES -- a path the call uses as a parameter (a Read's path, a Grep's `path` or `glob`, a command's
arguments and redirections; not the program a command runs, a subcommand, the body of a heredoc or an inline script, a message,
a word of prose or a Bazel label) -- runs only the entries that declare `"references": true`, the hooks
that add context (the rules hook, the guidance hook); a referenced checkout's refusing hooks never run for a call that does not
work there. Claude Code saves a hook's added context over 10,000 characters to a file and shows a preview, each hook output measured on its
own: so `init` registers the dispatcher N times in the user's settings (`--part I --parts N`), an entry marked `"parts": true`
delivers its block in N slices (one a run; the other entries run in part 0 only), and N is computed from the docs of every
repository of the machine (the largest block a file gets, in slices of 6,000 characters, plus one); `check` has a row for the
installed N against the needed one. An entry that has no slice prints nothing. A worktree is a checkout: a tool call, a sub-agent's included, that references a file of one gets the rules and the
guidance of that worktree's own tracked hooks, from the fsla-devtools commit the worktree pins.

The roots it may run code under are `workspace.hook_roots` (null: the checkouts and linked worktrees of every FSLA repository of the
machine, `front_door.repositories`, this repository's own, and the worktrees folder, `workspace.worktrees`);
`~/.claude/repo_hooks_roots.json` is derived from it on every `init` and never edited. A checkout outside every root runs nothing, and
`check` names it (`no listed root holds <checkout>`): a worktree created outside the roots needs `init` again, one created in the
worktrees folder does not. `init` does nothing where `~/.claude` is absent.

**`clock --mhz N`** locks the SM clock, reads the driver's clock under the lock, and releases it: the round trip a worker makes for
an action that declares `gpu_clock_lock`. Only after the lock is proven does it write `clock.json`.
- **Under WSL:** it registers the two elevated scheduled tasks the host agent requires, `gpu-lock` and `gpu-unlock`. Each runs a
  hidden `wscript` launcher that calls `nvidia-smi.exe` and exits with its code, and registering them asks for administrator consent
  once. The lock and unlock commands start the task and return when it has finished, failing with its result.
- **On Linux:** it writes `sudo -n nvidia-smi -lgc` commands and prints the sudoers rule they need.

**`dev-env`** writes the checkout's venv, `venv-<checkout>` beside it, on the graph's environment's interpreter; the repository's
`//:dev_env` passes the checkout, the environment (its directory in the run's runfiles) and the environment's interpreter and
uv. Its site holds five `.pth` files, read in name order: the checkout's root (`aa_fsla_<name>.pth`), the build's output (`built`:
`ab_fsla_<name>_built.pth`), the devtools its front door runs, the environment's site-packages
(`zz_fsla_env.pth`, the venv's marker) and the bytecode prefix (`zz_fsla_pycache.pth`: `sys.pycache_prefix` under
`machine.build_cache`). Its bin carries every command a developer uses: the environment's, run by the venv's interpreter, and the
developer's pinned tools, linked from their folders under `machine.tools_dir`. It refuses until `init` has installed them, replaces
only a venv it wrote, wires the checkout's commit hooks, and refuses unless the declared packages each import from where those
files say.

**`show`** prints every resolved setting and the file it came from; **`get`** prints one value, for a person or a shell.
