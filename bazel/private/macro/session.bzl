"""A TIMING SESSION OR MEMORY PASS (`device_session`), as a symbolic macro: always a device action, stored through the store
step."""

load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load("//bazel/private/build:common.bzl", "VENV_ATTR")
load("//bazel/private/build:device.bzl", "device_routing")
load(
    "//bazel/private/build:session.bzl",
    "device_action_rule",
    "device_session_rule",
    "session_program_rule",
    "session_member_rule",
    "session_rounds_rule",
    "session_show_rule",
    "session_store_rule",
)
load("//bazel/private/build:store.bzl", "store_routing")

def _member_targets(name, visibility, members, measured, venv, compatible):
    """`<name>.<key>` for each member: its entry's record of the session's one sample."""
    for key, label in members.items():
        session_member_rule(name = name + "." + key, visibility = visibility, measured = measured, entry = label, venv = venv,
                            tags = ["manual"], target_compatible_with = compatible)

def _device_session_impl(name, visibility, entries, members, needs, venv, workspace, clock, claim, processes_per_bundle, memory, calls,
                         rounds, reps, warmup, timeout_s, clock_mhz, actions, split_store, trace, requires, tags, python_headers):
    clock_mhz = clock_mhz or None

    if bool(entries) == bool(members):
        fail("%s: a session names its entries (`entries`) or its members by key (`members`), exactly one (%r, %r)" % (name, entries, members))
    if members:
        if memory:
            fail("%s: a memory pass has no per-member record (`members`)" % name)
        for key in members:
            if not key or key in ["measured", "program", "store", "txt"] or key.startswith("action") or key.endswith(".program") or \
               key.startswith(".") or key.endswith(".") or ".." in key or \
               [c for c in key.elems() if not (c.isalnum() or c in "_-.")]:
                fail("%s: member key %r is no target name suffix of its own (letters, digits, `_`, `-` and `.` between them; not `measured`, `program`, `store`, `action<i>`)" % (name, key))
        entries = [native.package_relative_label(label) for label in members.values()]
        if len(entries) != len({str(e): 1 for e in entries}):
            fail("%s: an entry is a member of the session once" % name)
    kwargs = {"tags": tags, "requires": requires}
    jit = {"python_headers": python_headers} if python_headers else {}
    routing = device_routing(name, needs, timeout_s, clock_mhz)
    stored = store_routing(kwargs)
    compatible = routing["target_compatible_with"] + stored["target_compatible_with"]
    program = dict(clock = clock, claim = claim, processes_per_bundle = processes_per_bundle, memory = memory, trace = trace,
                   calls = calls, reps = reps, warmup = warmup, stored_as = name,
                   workspace = workspace or native.module_name(), venv = venv, tags = ["manual"])
    if actions < 1 or rounds < actions or rounds % actions:
        fail("%s: actions (%d) divides rounds (%d), each action at least one round" % (name, actions, rounds))
    if split_store:
        if memory or actions != 1:
            fail("%s: split_store is a timing session of one action" % name)
        key = "@%s//%s:%s" % (workspace or native.module_name(), native.package_name(), name)
        session_program_rule(name = name + ".program", visibility = visibility, entries = entries, rounds = rounds, **program)
        device_action_rule(name = name + ".measured", visibility = visibility, session = ":%s.program" % name, venv = venv, affinity = key,
                       tags = ["manual"], **(device_routing(name, needs, timeout_s, clock_mhz, affinity = key) | jit))
        session_show_rule(name = name, visibility = visibility, measured = ":%s.measured" % name, venv = venv, tags = ["manual"],
                      target_compatible_with = routing["target_compatible_with"])
        session_store_rule(name = name + ".store", visibility = visibility, measured = ":%s.measured" % name, venv = venv, **(stored | {
            "target_compatible_with": compatible,
        }))
        _member_targets(name, visibility, members, ":%s.measured" % name, venv, routing["target_compatible_with"])
        return
    if memory or actions == 1:
        session_program_rule(name = name + ".program", visibility = visibility, entries = entries, rounds = rounds, **program)
        device_session_rule(name = name, visibility = visibility, session = ":%s.program" % name, venv = venv, **(routing | stored | jit | {
            "target_compatible_with": compatible,
        }))
        _member_targets(name, visibility, members, ":" + name, venv, compatible)
        return
    #: THE ACTIONS SHARE A BOX (Blake, 2026-12-03): every action declares the session's label as its affinity key, so the
    #: router places them on one box and, a box lost, restarts the session together on one new box
    key = "@%s//%s:%s" % (workspace or native.module_name(), native.package_name(), name)
    routing = device_routing(name, needs, timeout_s, clock_mhz, affinity = key)
    each = rounds // actions
    parts = []
    for i in range(actions):
        part = "%s.action%d" % (name, i)
        session_program_rule(name = part + ".program", visibility = visibility, entries = entries, rounds = each, first_round = i * each,
                         stopping = "fixed", **program)
        device_action_rule(name = part, visibility = visibility, session = ":%s.program" % part, venv = venv, affinity = key, tags = ["manual"], **(routing | jit))
        parts.append(":" + part)
    session_rounds_rule(name = name, visibility = visibility, rounds = parts, venv = venv, **stored)
    _member_targets(name, visibility, members, ":" + name, venv, compatible)

device_session = macro(
    doc = """A SESSION OR A MEMORY PASS over `entries`, always a DEVICE ACTION (Blake, 2026-11-29: no session
    runs by hand): `bazel build` measures it on the first platform its `needs` route it to (gpu.bzl's `NEEDS`; the
    measurements' rule: timing `[arch, "gpu_exclusive"]`, counters add `gpu_counters`, a locked clock `gpu_clock_lock`,
    at the card's default or `clock_mhz`), its worker holding what the needs name, and stores the sample at the
    session's own label through the store step (store.bzl), once; `timeout_s` its stated timeout (`device.bzl`'s
    `TIMEOUT`), each action's own.

    A session (`entries`, `clock` the reader that proves a locked clock, `rounds`, `reps`, `warmup`, `claim`: `locked`
    runs only on a locked clock, `processes_per_bundle` the processes of each bundle an entry's calls are spread over and
    pooled, its record holding each entry's pooled time and its spread across them -- the bench's 2 and more, its
    verdict refusing a difference under the spread). THE PRIMITIVE IS ONE ACTION OF `rounds` x `reps` (Blake, 2026-12-03:
    the number of setups is not tied to the statistics): one set of processes per bundle times every entry `rounds` times,
    interleaved, each rep a fresh seeded order, a ratio per round, on one box -- the setup (workers started, cells set up,
    warm-up) paid once. `actions = k` (default 1) SPLITS THE SESSION'S ROUNDS OVER k INDEPENDENT ACTIONS
    (`<name>.action<i>`, each `rounds / k` rounds, all the same `reps`; `k` divides `rounds`; a spot box lost under one
    long action loses all of it, Blake, 2026-12-02): each action's sample directory is cached on its own, every one declares the
    session's label as its affinity key (`device.bzl`'s `AFFINITY`: one box for the session's actions, a box lost
    restarts the session together, 2026-12-03), and the session's target assembles them
    (`fsla_devtools.timing.rounds`: what a record then means is that module's) into one session -- the pooled rounds'
    ratios the verdict's median and spread -- and stores it. k = 1 is the one action itself, its record the primitive's,
    with no assembly. Setups a session pays: k (k = 1, one; k = 2, two), whatever `rounds` is.
    Or a MEMORY PASS (`memory`: each member alone, the caching allocator's peak over `calls` and what
    it holds outside it), one action. `workspace` the repository's module name (`native.module_name()` by default): the
    first part of the stored label, `@<workspace>//<package>:<name>`. A machine that serves no platform for the needs,
    or mounts no store, refuses it by name; it is `manual`, so only a build naming it measures.

    `split_store` (one action, a timing session; Blake, 2026-12-05: the iterative run prints, the store is its own target):
    `bazel build --gpu_work :<name>` measures and PRINTS the times (`fsla_devtools.timing.show`), storing nothing, so a tree with
    uncommitted changes is measured; `bazel build --gpu_work :<name>.store` stores that same action's sample at the session's label,
    refusing uncommitted changes as every store does.

    `members = {"<key>": "<entry label>", ...}` (in place of `entries`, one of the two; the keys unique, letters, digits, `_`, `-` and `.` between them)
    names the members by key, in the session's order, and gives each `<name>.<key>`: THAT MEMBER'S RECORD of the one session
    (`fsla_devtools.timing.member`), a sample directory whose `session.json` is the session's own (its run, clock, box,
    rounds, reps) with `members` holding that member alone, printed as the session is. It is a CPU slice of the session's
    measured sample (`<name>.measured` of a `split_store` session, else the session's target): the device action stays one,
    and its inputs, outputs and cache key do not move with the keys. The record and the measured sample take the macro's
    `visibility`.

    `trace` (Blake, 2026-12-15: tracing off by default, the breakdown opt-in): every timed call is one replay of the
    entry's captured call (fsla_devtools/timing/stopwatch.py), its GPU time the record's; `[]`, the default, traces
    nothing; `["cuda"]` adds each member's per-kernel breakdown, from a separate replay under activity tracing after
    each timed one and outside its window, so tracing adds nothing to the time.""",
    implementation = _device_session_impl,
    attrs = {
        "entries": attr.label_list(configurable = False, doc = "the timing entries the session measures (or `members`, one of the two)"),
        "members": attr.string_dict(configurable = False, doc = "the session's members by key, `{\"<key>\": \"<entry label>\"}` in the session's order: " +
                                                                 "each gets `<name>.<key>`, that member's record of the one session"),
        "needs": attr.string_list(mandatory = True, configurable = False, doc = "what the session needs of its platform (gpu.bzl's `NEEDS`)"),
        "venv": VENV_ATTR,
        "workspace": attr.string(configurable = False, doc = "the repository's module name; by default this package's"),
        "clock": attr.label(doc = "the clock reader that proves a locked clock"),
        "claim": attr.string(configurable = False, doc = "`locked` runs the session only on a locked clock"),
        "processes_per_bundle": attr.int(default = 1, configurable = False),
        "memory": attr.bool(configurable = False, doc = "a memory pass, each member alone"),
        "calls": attr.int(default = 5, configurable = False),
        "rounds": attr.int(default = 8, configurable = False),
        "reps": attr.int(default = 11, configurable = False),
        "warmup": attr.int(default = 10, configurable = False),
        "timeout_s": attr.int(default = 1800, configurable = False, doc = "the stated timeout of each action, seconds"),
        "clock_mhz": attr.int(configurable = False, doc = "the clock level its worker locks, MHz; 0 the card's default"),
        "actions": attr.int(default = 1, configurable = False, doc = "the independent actions the rounds are split over"),
        "split_store": attr.bool(configurable = False, doc = "one action that prints, the store its own target"),
        "trace": attr.string_list(configurable = False, doc = "`[\"cuda\"]`: the per-kernel breakdown, from separate " +
                                                              "traced replays; `[]`, the default, nothing"),
        "requires": attr.label_list(allow_files = True, doc = "files the store step requires built"),
        "tags": attr.string_list(configurable = False),
        "python_headers": attr.label(providers = [CcInfo], doc = "the pinned interpreter's headers (a `cc_library`), for a session whose entries JIT " +
                                                                  "(Triton): the actions are handed the graph's compiler (`CC`) and them (`CPATH`), as a device test is"),
    },
)
