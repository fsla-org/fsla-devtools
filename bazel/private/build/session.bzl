"""THE SESSIONS OVER ENTRIES, each a DEVICE ACTION (`device_session`; Blake, 2026-11-29: no session runs by hand): an
interleaved timing session (each entry's calls spread over `processes_per_bundle` processes of its bundle and pooled)
or the entries' memory pass, built on the platform its needs route it to, its worker holding what the needs name, and
stored by the store step (store.bzl).
"""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@rules_cc//cc:find_cc_toolchain.bzl", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load(":common.bzl", "VENV_ATTR", "WORKSPACE_ATTR", "environment", "label_owner", "rlocation")
load(":device.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_jit", "device_routing")
load(":store.bzl", "STORE_ATTRS", "STORE_EXEC_GROUPS", "store_action", "store_routing")
load(":timing.bzl", "TimingEntryInfo")

_SESSION = """\
#!/bin/bash
# a timing session's program (fsla_devtools' {rule}), on the environment's store venv, which writes the sample; each
# entry's worker runs on its bundle's interpreter, its bundle its whole import path
set -euo pipefail
runfiles="${{RUNFILES_DIR:-$(realpath -s "$0").runfiles}}"
venv="$(dirname "$runfiles/{venv}")"
exec "$venv/bin/python3" -P -m fsla_devtools.timing.session --runfiles "$runfiles" --manifest {manifest} "$@"
"""

def _session_target(ctx, manifest_fields, members, rule_name):
    manifest = ctx.actions.declare_file(ctx.label.name + ".session.json")
    ctx.actions.write(manifest, json.encode_indent(manifest_fields) + "\n")
    launcher = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = environment(ctx)
    ctx.actions.write(launcher, _SESSION.format(rule = rule_name, venv = env.mark,
                                                manifest = shell.quote(rlocation(ctx, manifest))), is_executable = True)
    runfiles = ctx.runfiles(files = [manifest]).merge_all([env.runfiles] + [m[TimingEntryInfo].runfiles for m in members])
    return [DefaultInfo(executable = launcher, files = depset([manifest]), runfiles = runfiles)]

def _timed_only(ctx, entries):
    for entry in entries:
        if entry[TimingEntryInfo].kind != "timed":
            fail("%s: %s is a %s, not a timed entry" % (ctx.label, entry.label, entry[TimingEntryInfo].kind))
    seen = {}
    for entry in entries:
        owner = entry[TimingEntryInfo].owner
        if owner in seen:
            fail("%s: %s is named twice" % (ctx.label, owner))
        seen[owner] = True

def _session_program_impl(ctx):
    _timed_only(ctx, ctx.attr.entries)
    owner = label_owner(ctx.label)
    session = owner[:owner.rfind(":") + 1] + ctx.attr.stored_as
    label = "@%s//%s:%s" % (ctx.attr.workspace, ctx.label.package, ctx.attr.stored_as)
    if ctx.attr.memory:
        fields = {"session": session, "mode": "memory", "calls": ctx.attr.calls, "label": label,
                  "entries": [rlocation(ctx, e[TimingEntryInfo].description) for e in ctx.attr.entries]}
        return _session_target(ctx, fields, ctx.attr.entries, "device_session")
    if ctx.attr.processes_per_bundle < 1:
        fail("%s: processes_per_bundle is at least 1, got %d" % (session, ctx.attr.processes_per_bundle))
    if ctx.attr.trace not in ([], ["cuda"]):
        fail("%s: trace is [] or [\"cuda\"], got %s" % (session, ctx.attr.trace))
    if ctx.attr.clock and ctx.attr.clock[TimingEntryInfo].kind != "clock":
        fail("%s: %s is not a clock reader" % (session, ctx.attr.clock.label))
    return _session_target(ctx, {
        "session": session,
        "mode": "session",
        "claim": ctx.attr.claim,
        "rounds": ctx.attr.rounds,
        "first_round": ctx.attr.first_round,
        "reps": ctx.attr.reps,
        "stopping": ctx.attr.stopping,
        "warmup": ctx.attr.warmup,
        "processes_per_bundle": ctx.attr.processes_per_bundle,
        "trace": ctx.attr.trace,
        "label": label,
        "entries": [rlocation(ctx, e[TimingEntryInfo].description) for e in ctx.attr.entries],
        "clock": rlocation(ctx, ctx.attr.clock[TimingEntryInfo].description) if ctx.attr.clock else None,
    }, ctx.attr.entries + ([ctx.attr.clock] if ctx.attr.clock else []), "device_session")

#: THE SESSION PROGRAM a device session's action runs, over its entries: never a target of its own to `bazel run` (the
#: front door refuses it: no allowlist's `runs` names it), its manifest stored at the device session's label
_session_program = rule(
    implementation = _session_program_impl,
    executable = True,
    attrs = {
        "entries": attr.label_list(mandatory = True, providers = [TimingEntryInfo], doc = "the timed entries"),
        "clock": attr.label(providers = [TimingEntryInfo], doc = "the clock reader that proves a locked clock"),
        "rounds": attr.int(default = 8),
        "first_round": attr.int(doc = "the index in its session of the first round this action times (`actions` above one)"),
        "reps": attr.int(default = 11, doc = "odd, so a round's median is a sample"),
        "stopping": attr.string(
            default = "stdrel",
            values = ["stdrel", "fixed"],
            doc = "`stdrel`: past `rounds`, rounds until every member's noise settles (NVBench's criterion); `fixed`: " +
                  "`rounds` exactly (a split session's actions)",
        ),
        "warmup": attr.int(default = 10, doc = "calls of each member discarded first; at least the program's floor"),
        "processes_per_bundle": attr.int(default = 1, doc = "the processes of each bundle an entry's calls are spread over"),
        "trace": attr.string_list(
            doc = "what is traced: nothing (the default), or `[\"cuda\"]`, each timed replay's kernels from a separate " +
                  "traced replay outside its window",
        ),
        "memory": attr.bool(),
        "calls": attr.int(default = 5),
        "claim": attr.string(),
        "stored_as": attr.string(mandatory = True, doc = "the device session's name: the label it is stored at"),
        "workspace": WORKSPACE_ATTR,
        "venv": VENV_ATTR,
    },
)

#: THE SESSION'S EPOCH (T394; `fsla_devtools.graph.epochs`): the front door gives a build the epochs of the sessions a lost
#: box refused as `--action_env` (this name), and an action of a split session reads its own session's epoch from the build's
#: configuration -- from 1 on, into its environment (`_ROUND_ENV`) -- so exactly that session's rounds get a new action key
#: and no cache serves the lost box's results. An epoch 0 session adds nothing: its keys are unchanged.
_EPOCHS_ENV = "FSLA_ROUND_EPOCHS"
_ROUND_ENV = "FSLA_ROUND_EPOCH"

def _epoch(ctx):
    """The epoch of the session `ctx.attr.affinity` names (0 where it has none)."""
    return json.decode(ctx.configuration.default_shell_env.get(_EPOCHS_ENV, "{}")).get(ctx.attr.affinity, 0)

#: THE SESSION PROGRAM IS THE TARGET CONFIGURATION'S (`_PROGRAM`), never the device platform's execution one: its runfiles hold
#: the library its entries load, which the device tests and the batches build there, so one build serves them all; the action
#: still runs on the platform its `device` group resolves (docs/specs/measurement/timing.md#timing)
_PROGRAM = "target"

#: A SESSION THAT JITS names the interpreter's headers (`python_headers`) and is handed the graph's compiler and them as a
#: device test is (device.bzl's `device_jit`, one body): the entries' workers (Triton compiles its driver's C when a kernel first
#: runs) see `CC`, `CPATH` and a JIT cache of their own, never a compiler or a header of the machine's
_JIT_ATTRS = {
    "python_headers": attr.label(providers = [CcInfo], doc = "the pinned interpreter's headers (a `cc_library`), which the " +
                                                              "entries' JIT compiles against (`CPATH`), with the graph's C " +
                                                              "compiler (`CC`)"),
    "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
}

def _run_session(ctx, measured, epoch = 0):
    """The session program on the device, writing `measured`: one device action."""
    own = device_backend(ctx)
    jit = device_jit(ctx)
    arguments = ["--action", measured.path]
    if jit:
        arguments += ["--cc", jit.cc.path, "--python-include", jit.include.dirname]
    ctx.actions.run(
        executable = ctx.attr.session[DefaultInfo].files_to_run,
        arguments = arguments,
        inputs = depset(own.inputs, transitive = jit.files if jit else []),
        outputs = [measured],
        exec_group = DEVICE,
        env = own.env | ({_ROUND_ENV: str(epoch)} if epoch else {}),
        mnemonic = "DeviceSession",
        progress_message = "Measuring %{label} on its platform",
    )

def _device_session_impl(ctx):
    measured = ctx.actions.declare_directory(ctx.label.name + ".measured")
    _run_session(ctx, measured)
    return [DefaultInfo(files = depset([store_action(ctx, [measured])]), runfiles = ctx.runfiles(files = [measured]))]

_device_session = rule(
    implementation = _device_session_impl,
    exec_groups = DEVICE_EXEC_GROUPS | STORE_EXEC_GROUPS,
    toolchains = use_cc_toolchain(),
    attrs = STORE_ATTRS | _JIT_ATTRS | {
        "session": attr.label(mandatory = True, executable = True, cfg = _PROGRAM,
                              doc = "the session program the action runs (`_session_program`)"),
        "venv": VENV_ATTR,
    },
)

def _device_action_impl(ctx):
    measured = ctx.actions.declare_directory(ctx.label.name + ".measured")
    _run_session(ctx, measured, _epoch(ctx))
    return [DefaultInfo(files = depset([measured]))]

#: ONE ACTION OF A SPLIT SESSION, a device action of its own (the session program on a manifest of `rounds / actions` rounds
#: from `first_round`): its output is the action's sample directory, cached on its own and declaring the session's affinity
#: key (one box for the session's actions)
_device_action = rule(
    implementation = _device_action_impl,
    exec_groups = DEVICE_EXEC_GROUPS,
    toolchains = use_cc_toolchain(),
    attrs = _JIT_ATTRS | {
        "session": attr.label(mandatory = True, executable = True, cfg = _PROGRAM,
                              doc = "the action's program (`_session_program` of its rounds)"),
        "affinity": attr.string(mandatory = True, doc = "the session's affinity key, whose epoch keys the round"),
        "venv": VENV_ATTR,
    },
)

def _session_rounds_impl(ctx):
    measured = ctx.actions.declare_directory(ctx.label.name + ".measured")
    env = environment(ctx)
    rounds = [d for r in ctx.attr.rounds for d in r[DefaultInfo].files.to_list()]
    args = ctx.actions.args()
    args.add_all(["-I", "-m", "fsla_devtools.timing.rounds", "--action", measured.path])
    args.add_all(rounds, expand_directories = False)
    ctx.actions.run(
        executable = env.tool,
        arguments = [args],
        inputs = depset(rounds + [env.key]),
        outputs = [measured],
        mnemonic = "SessionRounds",
        progress_message = "Assembling %{label}'s rounds",
    )
    return [DefaultInfo(files = depset([store_action(ctx, [measured])]), runfiles = ctx.runfiles(files = [measured]))]

#: THE SESSION OF ITS ACTIONS: their sample directories assembled into the session's one sample (`fsla_devtools.timing
#: .rounds`), which the store step stores at the session's label, once
_session_rounds = rule(
    implementation = _session_rounds_impl,
    exec_groups = STORE_EXEC_GROUPS,
    attrs = STORE_ATTRS | {
        "rounds": attr.label_list(mandatory = True, doc = "the session's actions (`_device_action`), in round order"),
        "venv": VENV_ATTR,
    },
)

def _session_show_impl(ctx):
    measured = ctx.file.measured
    shown = ctx.actions.declare_file(ctx.label.name + ".txt")
    env = environment(ctx)
    ctx.actions.run_shell(
        command = '"$1" -I -m fsla_devtools.timing.show "$2" | tee "$3"',
        arguments = [env.tool.executable.path, measured.path, shown.path],
        tools = [env.tool],
        inputs = [measured, env.key],
        outputs = [shown],
        mnemonic = "SessionShow",
        progress_message = "%{label}'s times",
    )
    return [DefaultInfo(files = depset([shown]))]

#: THE ITERATIVE RUN'S TIMES (`split_store`): the session action's sample directory printed by the build
#: (`fsla_devtools.timing.show`: each member's median, its rounds' spread, the clock and the box) and kept as `<name>.txt`;
#: nothing stored, so a tree with uncommitted changes is measured
_session_show = rule(
    implementation = _session_show_impl,
    attrs = {
        "measured": attr.label(mandatory = True, allow_single_file = True, doc = "the session action (`_device_action`)"),
        "venv": VENV_ATTR,
    },
)

def _session_store_impl(ctx):
    return [DefaultInfo(files = depset([store_action(ctx, [ctx.file.measured])]))]

#: THE ITERATIVE RUN STORED (`split_store`'s `<name>.store`): the same action's sample directory stored at the session's label
#: by the store step, which refuses a tree with uncommitted changes
_session_store = rule(
    implementation = _session_store_impl,
    exec_groups = STORE_EXEC_GROUPS,
    attrs = STORE_ATTRS | {
        "measured": attr.label(mandatory = True, allow_single_file = True, doc = "the session action (`_device_action`)"),
        "venv": VENV_ATTR,
    },
)

def _session_member_impl(ctx):
    #: the session's sample directory: the `.measured` output of its action (a split session's own target's file, or the
    #: runfiles of a session's target, whose store step is no input here)
    held = [f for t in [ctx.attr.measured] for f in t[DefaultInfo].files.to_list() + t[DefaultInfo].default_runfiles.files.to_list()]
    measured = [f for f in held if f.basename.endswith(".measured")]
    if len(measured) != 1:
        fail("%s: %s holds %d session samples, not one" % (ctx.label, ctx.attr.measured.label, len(measured)))
    member = ctx.actions.declare_directory(ctx.label.name)
    env = environment(ctx)
    ctx.actions.run(
        executable = env.tool,
        arguments = ["-I", "-m", "fsla_devtools.timing.member", "--owner", ctx.attr.entry[TimingEntryInfo].owner,
                     "--action", member.path, measured[0].path],
        inputs = [measured[0], env.key],
        outputs = [member],
        mnemonic = "SessionMember",
        progress_message = "%{label}'s times",
    )
    return [DefaultInfo(files = depset([member]))]

#: ONE MEMBER'S RECORD OF A SESSION (`device_session(members = ...)`'s `<name>.<key>`): the session's sample directory cut
#: down to the entry's members by a CPU action (`fsla_devtools.timing.member`), printed as the session is; the device
#: action is the session's one, whatever the members
_session_member = rule(
    implementation = _session_member_impl,
    attrs = {
        "measured": attr.label(mandatory = True, doc = "the session's measured sample (`<name>.measured`), or the session's target"),
        "entry": attr.label(mandatory = True, providers = [TimingEntryInfo], doc = "the member's timing entry"),
        "venv": VENV_ATTR,
    },
)

#: the rule, loadable by the macro that declares it (a macro inherits its rule's attributes, which needs the rule exported by a file the macro loads)
session_program_rule = _session_program
device_session_rule = _device_session
device_action_rule = _device_action
session_rounds_rule = _session_rounds
session_show_rule = _session_show
session_store_rule = _session_store
session_member_rule = _session_member
