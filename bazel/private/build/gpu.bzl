"""THE GPU ROUTING VOCABULARY (`//platforms`): what a device test may need, the backend that turns the execution platform it
resolves into how its action runs, the needs as the test exec group's constraints, and the need sets the machine's
platforms serve, by which a test none serves is incompatible (skipped by a suite, refused by name when asked for). A test
declares what it needs (`needs = ["sm_90a"]`), never where: the machine's execution platforms (the front door's
`@host_platforms`, `fsla_devtools.graph.platforms`) say what each offers, and Bazel resolves the first that satisfies.
Docs: docs/specs/router/gpu-routing.md#gpu-routing.
"""

load("@bazel_skylib//lib:shell.bzl", "shell")

#: THE BACKEND TOOLCHAIN TYPE, resolved in a device test's `test` exec group: the toolchain of the platform's
#: `gpu_backend` value gives the test action its execution requirements
BACKEND = Label("//platforms:backend")

#: THE CARD MODELS, each to its architecture (fsla_devtools.graph.platforms.CARDS; warpline's card slugs: a card's slug
#: starts with its model's word, `h100-80gb-hbm3` is `h100`): the need `card_<model>` is a target that must run on one
#: model, two cards of one architecture (`h100` and `h200`) told apart
CARDS = {
    "rtx_3080_ti": "sm_86",
    "h100": "sm_90a",
    "h200": "sm_90a",
    "b200": "sm_100a",
    "gb200": "sm_100a",
}

#: EVERY NEED a test may declare, each a constraint value of `//platforms`: an architecture, a card model (`card_<model>`,
#: which names its architecture too), a device of any architecture (`gpu_device`: every platform with an architecture has
#: one), or a capability granted
NEEDS = {
    "sm_86": Label("//platforms:sm_86"),
    "sm_90a": Label("//platforms:sm_90a"),
    "sm_100a": Label("//platforms:sm_100a"),
} | {
    "card_" + c: Label("//platforms:card_" + c)
    for c in CARDS
} | {
    "gpu_device": Label("//platforms:gpu_device"),
    "gpu_counters": Label("//platforms:gpu_counters"),
    "gpu_clock_lock": Label("//platforms:gpu_clock_lock"),
    "gpu_exclusive": Label("//platforms:gpu_exclusive"),
    #: a quiet host: no other step beside it on its machine (fsla_devtools.graph.platforms.QUIET), a rented box's grant
    "host_quiet": Label("//platforms:host_quiet"),
}

_ARCHS = [n for n in NEEDS if n.startswith("sm_")]
_CARDS = [n for n in NEEDS if n.startswith("card_")]
#: the architectures `//platforms:analysis_<arch>` and the card models `//platforms:analysis_card_<model>` are written for,
#: one analysis-only platform each
ANALYSIS_ARCHS = _ARCHS
ANALYSIS_CARDS = list(CARDS)

def analysis_platforms():
    """The analysis-only platforms (`//platforms:analysis_<arch>`, `analysis_card_<model>`), as the hermetic check's
    transition appends them."""
    return [Label("//platforms:analysis_" + arch) for arch in _ARCHS] + [Label("//platforms:analysis_card_" + c) for c in CARDS]
#: the needs a device test may declare beside an architecture or a card: `gpu_device` and the grants
_GRANTS = [n for n in NEEDS if not n.startswith("sm_") and not n.startswith("card_")]

#: A NEED THAT NEEDS ANOTHER: a step that locks the clock also needs the device to itself (Blake, 2026-11-29), since a
#: clock it locks is every action's on that device (fsla_devtools.locks.clock)
REQUIRES = {"gpu_clock_lock": "gpu_exclusive"}

def _whole(needs):
    """Whether a need set holds every need its needs need (`REQUIRES`)."""
    return not [n for n in needs if n in REQUIRES and REQUIRES[n] not in needs]

#: THE NEED SETS THE MACHINE SERVES (`//platforms:served`, set by the front door): each set some one of its execution
#: platforms satisfies, by its name (`need_set`)
SERVED = Label("//platforms:served")

def need_set(needs):
    """A need set's name: its needs in `NEEDS`' order, joined by `+` (`sm_90a+gpu_counters`), as the front door writes
    it (fsla_devtools.graph.platforms.need_set)."""
    return "+".join([n for n in NEEDS if n in needs])

def need_sets():
    """Every need set a test may declare: at most one architecture or one card model (which names its architecture) and any
    grants, never none, each whole (`REQUIRES`)."""
    grant_sets = [[g for i, g in enumerate(_GRANTS) if bits & (1 << i)] for bits in range(1 << len(_GRANTS))]
    return [need_set(([head] if head else []) + grants) for head in [None] + _ARCHS + _CARDS for grants in grant_sets
            if (head or grants) and _whole(grants)]

def needs_constraints(name, needs):
    """The test exec group's constraints for `needs` (`exec_group_compatible_with`'s `test` entry); a word that is no need
    is refused, and a need without the need it needs (`REQUIRES`)."""
    unknown = [n for n in needs if n not in NEEDS]
    if unknown:
        fail("%s: %s is no need; a need is one of %s (@fsla_devtools//platforms)" % (name, unknown, sorted(NEEDS)))
    for n in needs:
        if n in REQUIRES and REQUIRES[n] not in needs:
            fail("%s needs %s without %s: a step that locks the clock needs the device to itself, since the clock it " % (
                name, n, REQUIRES[n]) + "locks is every action's on that device; add %s" % REQUIRES[n])
    archs = [n for n in needs if n.startswith("sm_")]
    if len(archs) > 1:
        fail("%s needs %s: one architecture a target (a tier wanted on two is two targets)" % (name, archs))
    cards = [n for n in needs if n.startswith("card_")]
    if len(cards) > 1:
        fail("%s needs %s: one card model a target (a measurement wanted on two is two targets)" % (name, cards))
    if cards and archs:
        fail("%s needs %s and %s: a card model names its architecture (%s); a correctness test names the architecture " % (
            name, cards[0], archs[0], CARDS[cards[0][len("card_"):]]) + "alone, a measurement the card alone")
    return [NEEDS[n] for n in needs]

def needs_compatibility(needs):
    """The test's `target_compatible_with`: compatible while the machine serves its need set (`serves_<set>`), else
    incompatible with a constraint no platform has, `no_platform_serves_<set>` -- the name Bazel's refusal of a test
    asked for by name prints, and a suite skips the test."""
    key = need_set(needs)
    return select({
        Label("//platforms:need_set.serves_" + key): [],
        "//conditions:default": [Label("//platforms:need_set.no_platform_serves_" + key)],
    })

def backend(ctx):
    """The device test's backend, its resolved platform's: its execution requirements, the environment its test runs with
    and the dev config it reads (a file, or None: the defaults)."""
    return ctx.exec_groups["test"].toolchains[BACKEND]

def config_line(config, files):
    """THE DEV CONFIG A TEST READS: the script's line exporting `FSLA_DEV_CONFIG` as the config directory `config` is a
    file of -- the file's own directory, or its parent where that is `readers/` (the per-reader files: the config directory
    holds them in that folder) --, a file of the runfiles (`files` takes it, an input of the test's pass), or none -- an
    empty directory, the defaults."""
    if not config:
        return 'export FSLA_DEV_CONFIG="$TEST_TMPDIR/dev-config"\n'
    path = config.short_path
    where = path[len("../"):] if path.startswith("../") else "_main/" + path
    files.append(config)
    parts = where.split("/")[:-1]
    if parts and parts[-1] == "readers":
        parts = parts[:-1]
    return 'export FSLA_DEV_CONFIG="$TEST_SRCDIR/%s"\n' % "/".join(parts)

def device_environment(ctx, files):
    """A device test's dev config and environment, its backend's: the backend's config file (an input, `files` takes it)
    or none -- the defaults -- and what the backend exports."""
    own = backend(ctx)
    return config_line(own.config, files) + "".join(["export %s=%s\n" % (k, shell.quote(v)) for k, v in sorted(own.env.items())])

def _gpu_backend_impl(ctx):
    return [platform_common.ToolchainInfo(requirements = ctx.attr.requirements, env = ctx.attr.env, config = ctx.file.config)]

gpu_backend = rule(
    implementation = _gpu_backend_impl,
    doc = "A backend kind's toolchain: how a device test resolved onto its platform runs. This machine's is written by " +
          "the front door into `@host_platforms` (fsla_devtools.graph.platforms), an executor's is `//platforms:executor`.",
    attrs = {
        "requirements": attr.string_dict(doc = "the test action's execution requirements (`testing.ExecutionInfo`): " +
                                               "none opts out of the sandbox or the executor (bazel/hermetic.json)"),
        "env": attr.string_dict(doc = "what the test's script exports: on this machine the sandbox's directory of the " +
                                      "driver's libraries (`LD_LIBRARY_PATH`), on an executor the GPU lock held by its " +
                                      "platform"),
        "config": attr.label(allow_single_file = [".json"], doc = "the dev config's file the test reads " +
                                                                  "(`FSLA_DEV_CONFIG` its directory, or its parent where that is `readers/`); none: the defaults"),
    },
)
