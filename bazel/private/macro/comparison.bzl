"""ONE COMPARISON of two things under a workspace's tolerance rules (`comparison`), and its arms (`arm`, `drawn`): a
pair's arms -- each a test target of its own, `<name>.<cell>` (a derived set's `<name>.<set>`), judging the raw outcome
its BATCH recorded, the batches running the arms a group at a time (comparison.bzl in build/; a drawn arm a pytest tier
of its own) -- or two commits' sides as a diff verdict and its gate (diff.bzl). No target groups the arms: a run
selects them by their tags.
"""

load("//bazel/private/build:comparison.bzl", "comparison_arm_test_rule", "comparison_batch_device_rule", "comparison_batch_rule")
load("//bazel/private/build:device.bzl", "device_routing")
load("//bazel/private/build:diff.bzl", "diff_test")
load("//bazel/private/build:gpu.bzl", "needs_compatibility")
load("//bazel/private/build:tier.bzl", "DEVICE_TAG")
load(":common.bzl", "tagged")
load(":diff.bzl", "diff_verdict")
load(":tier.bzl", "pytest_tier")

#: the variable a drawn arm's test reads its arm from (`fsla_devtools.compare.pair.ARM_ENV`)
ARM_ENV = "FSLA_COMPARISON_ARM"

#: the arms of a batch, where the comparison states none (`batch`)
BATCH = 16

#: A BATCH'S OWN TIME beside its arms', seconds: the tree laid out, the environment and the pair loaded, once a batch. Its
#: stated timeout (device.bzl's `TIMEOUT`) is this and its arms' timeouts summed
BATCH_SETUP_S = 300

#: AN ARM'S TIMEOUT IN ITS BATCH, seconds, where neither the comparison (`arm_timeout_s`) nor the arm (`timeout_s`) states
#: one: about three times the slowest arm measured (5 s, 2026-12-09); a cold box's first start is the batch's own
#: allowance (`BATCH_SETUP_S`), never an arm's
ARM_TIMEOUT_S = 30

#: the fields of an arm that say what runs -- the batch's, so changing anything else of an arm reruns no batch
_RUNS = ("pair", "cell", "cells", "params", "paths", "prepare", "relations", "cell_source")

def relation(x, y, rules = None, measure = False, fields = None):
    """One RELATION of a comparison's paths, as the JSON text `comparison`'s `relations` takes: path `y` compared with path `x`
    as the reference. With `rules` (`module:attribute`, a `{slot: Rule}`) it is JUDGED -- its test fails where a slot is off its
    rule -- and with `measure = True` it only reports (the statistics) and fails on a crash, a nonfinite output or a refusal
    not stated; `rules` with `measure` keeps the rules' per-slot numbers in the result and judges nothing. One of them is
    stated. `fields` names the slots it compares (none: every slot the two paths produce, which must be the same); a field named
    that either path lacks fails the relation."""
    if not x or not y or x == y:
        fail("a relation compares two paths, got %r and %r" % (x, y))
    if rules != None and (type(rules) != "string" or ":" not in rules or rules.startswith(":") or rules.endswith(":")):
        fail("relation %s-%s: `rules` is a `module:attribute` reference, got %r" % (x, y, rules))
    if rules == None and not measure:
        fail("relation %s-%s: it is judged (`rules`) or measured (`measure = True`)" % (x, y))
    return json.encode({"x": x, "y": y, "rules": rules, "measure": measure, "fields": fields})

def arm(cell, params = {}, refuses = None, owed = None, failing = None, raises = None, timeout_s = None, paths = None):
    """One arm of a pair, as the JSON text `comparison`'s `arms` takes: a registry cell by name, the call's parameters (how it runs: never an input, which is the
    cell's), its form -- `refuses` (the text the subject's refusal must match), `owed` (why the arm fails today; it
    fails once it passes, and fails when it fails any way but the stated one: `failing`, the slots whose comparison
    fails, or `raises`, a regular expression the failure's "<ExceptionName>: <message>" matches; exactly one) -- and its own timeout in its batch, seconds (`timeout_s`; none: the
    comparison's `arm_timeout_s`). In a comparison of paths, `refuses` is `{path: text}`, the refusal each named path must
    record, and `paths` the paths that take this cell (none: every one; a relation of a path left out is absent from it)."""
    if refuses != None and owed != None:
        fail("arm %s: a refusal arm compares nothing, so it is not owed" % cell)
    if owed != None and ((failing == None) == (raises == None)):
        fail("arm %s: an owed arm states how it fails, `failing` slots or `raises` text, exactly one" % cell)
    if owed == None and (failing != None or raises != None):
        fail("arm %s: `failing` and `raises` say how an owed arm fails, and the arm is not owed" % cell)
    if timeout_s != None and (type(timeout_s) != "int" or timeout_s < 1):
        fail("arm %s: `timeout_s` is the arm's timeout, whole seconds above 0, got %r" % (cell, timeout_s))
    return json.encode({"cell": cell, "params": params, "refuses": refuses, "owed": owed, "failing": failing,
                        "raises": raises} | ({"timeout_s": timeout_s} if timeout_s != None else {}) |
                       ({"paths": paths} if paths != None else {}))

def drawn(examples, search = False):
    """The DRAWN arm of a pair, as the JSON text `comparison`'s `arms` takes: `examples` cells drawn from the pair's space (`Pair.space`) through the same test body.
    Derandomized (`<name>.drawn`: the same cells every run, an ordinary cacheable test) or, with `search`, fresh
    randomness each run (`<name>.drawn_search`: manual, never cached, for hunting). Either is a pytest tier of its own."""
    if type(examples) != "int" or examples < 1:
        fail("a drawn arm draws one or more examples, got %s" % examples)
    return json.encode({"examples": examples, "search": search})

def _arms(name, visibility, pair, test, arms, derived, registry, needs, tags, batch, arm_timeout_s, memory_gb, size, timeout,
          flaky, venv, tree, kwargs, paths = {}, relations = [], prepare = None, cell_source = None):
    """A test target an arm (`<name>.<cell>`) and one a derived set (`<name>.<set>`), each judging what its batch
    (`<name>.batch<i>`) recorded for it; a drawn arm a pytest tier of its own."""
    if bool(pair) == bool(paths):
        fail("%s: a comparison names its pair (`module:attribute`) or its paths, exactly one" % name)
    if paths:
        if not (relations and prepare and cell_source):
            fail("%s: a comparison of paths names its `relations`, its `prepare` and its `cell_source`" % name)
        if derived or test:
            fail("%s: a comparison of paths has no derived sets and no drawn arms" % name)
        wanted = [json.decode(r) for r in relations]
        for one in wanted:
            for path in (one["x"], one["y"]):
                if path not in paths:
                    fail("%s: the relation %s-%s names no path %s" % (name, one["x"], one["y"], path))
    if not registry:
        fail("%s: a pair's comparison names the registry its arms' cells are read from (`cells.bzl`'s CELLS)" % name)
    if type(batch) != "int" or batch < 1:
        fail("%s: `batch` is the arms a batch, a whole number above 0, got %r" % (name, batch))
    if type(arm_timeout_s) != "int" or arm_timeout_s < 1:
        fail("%s: `arm_timeout_s` is an arm's timeout in its batch, whole seconds above 0, got %r" % (name, arm_timeout_s))
    seen = {}
    decoded = [json.decode(one) for one in arms]
    drawn_arms = [one for one in decoded if "examples" in one]
    cell_arms = [one for one in decoded if "examples" not in one]
    if drawn_arms and not test:
        fail("%s: a drawn arm runs the test file that runs an arm (`test`), and the comparison names none" % name)
    if len({one["search"]: True for one in drawn_arms}) != len(drawn_arms):
        fail("%s: a drawn arm has one derandomized form and one search form, each once" % name)
    for one in cell_arms:
        if one["cell"] not in registry:
            fail("%s: no cell %s in the registry" % (name, one["cell"]))
        if one["cell"] in seen:
            fail("%s: the cell %s has two arms" % (name, one["cell"]))
        seen[one["cell"]] = True
    for set_name in derived:
        if set_name in seen:
            fail("%s: the derived set %s is named as a cell" % (name, set_name))

    #: THE BATCHED ARMS, in declared order (the cells', then the derived sets' by name), `batch` to a batch
    judged = []
    for one in cell_arms:
        if paths:
            taking = one.get("paths") or paths.keys()
            for path in taking:
                if path not in paths:
                    fail("%s: the arm %s names no path %s" % (name, one["cell"], path))
            runs_of = {"cell": one["cell"], "params": one["params"], "paths": {p: ref for p, ref in paths.items() if p in taking},
                       "prepare": prepare, "cell_source": cell_source,
                       "relations": [{"x": r["x"], "y": r["y"], "rules": r["rules"], "fields": r["fields"]} for r in wanted if r["x"] in taking and r["y"] in taking]}
            expects = {k: v for k, v in one.items() if k not in ("timeout_s", "paths", "cell", "params")}
            if not runs_of["relations"]:
                fail("%s: no relation of the arm %s has both its paths" % (name, one["cell"]))
            tests = [("%s.%s-%s.%s" % (name, r["x"], r["y"], one["cell"]),
                      runs_of | expects | {"relation": "%s-%s" % (r["x"], r["y"]), "measure": r["measure"]})
                     for r in wanted if r["x"] in taking and r["y"] in taking]
            judged.append((one["cell"], runs_of, one.get("timeout_s"), tests))
        else:
            fields = {"pair": pair} | {k: v for k, v in one.items() if k != "timeout_s"}
            judged.append((one["cell"], fields, one.get("timeout_s"), [("%s.%s" % (name, one["cell"]), fields)]))
    for set_name, cells in sorted(derived.items()):
        fields = {"pair": pair, "cells": cells}
        judged.append((set_name, fields, None, [("%s.%s" % (name, set_name), fields)]))
    batches = [judged[i:i + batch] for i in range(0, len(judged), batch)]
    names = ["%s.batch%d" % (name, i) for i in range(len(batches))]
    taken = [n for n in names + [name + ".results"] if n[len(name) + 1:] in seen or n[len(name) + 1:] in derived]
    if taken:
        fail("%s: %s names an arm and a batch" % (name, taken))
    stated = sorted([k for k, v in kwargs.items() if v != None])
    if judged and stated:
        fail("%s: a batched arm takes no %s: they are a one-process test's" % (name, stated))
    device = bool(needs)
    for batch_name, members in zip(names, batches):
        timeouts = [t if t != None else arm_timeout_s for _key, _fields, t, _tests in members]
        stated_s = BATCH_SETUP_S
        for t in timeouts:
            stated_s += t
        runs = [{"key": key, "arm": {k: fields[k] for k in _RUNS if k in fields}, "timeout_s": t}
                for (key, fields, _t, _tests), t in zip(members, timeouts)]
        #: a batch is no test and may run device work: a wildcard never builds one, an arm's test does
        if device:
            comparison_batch_device_rule(
                name = batch_name,
                visibility = visibility,
                pair = pair or "",
                arms = json.encode(runs),
                needs = needs,
                tags = ["manual"],
                venv = venv,
                **(tree | device_routing(batch_name, needs, stated_s, memory_gb = memory_gb or None))
            )
        else:
            comparison_batch_rule(name = batch_name, visibility = visibility, pair = pair or "", arms = json.encode(runs),
                                  tags = ["manual"], venv = venv, **{k: v for k, v in tree.items() if k != "python_headers"})
        for key, _fields, _t, tests in members:
            for test_name, fields in tests:
                comparison_arm_test_rule(
                    name = test_name,
                    visibility = visibility,
                    batch = ":" + batch_name,
                    key = key,
                    arm = json.encode(fields),
                    venv = venv,
                    tags = tagged(tags, [DEVICE_TAG] if device else []),
                    target_compatible_with = needs_compatibility(needs) if device else None,
                    size = size,
                    timeout = timeout,
                    flaky = flaky,
                )

    #: THE BATCHES' RESULTS AS ONE SET, `<name>.results`: every batch's declared result files (the output group `results`), so a reader of the whole
    #: comparison (a margins report) names one target and a batch added by a new arm is in it. `manual` as the batches are: a
    #: wildcard never builds device work
    if names:
        native.filegroup(name = name + ".results", srcs = [":" + n for n in names], output_group = "results",
                        visibility = visibility, tags = ["manual"])

    #: THE DRAWN ARMS, a pytest tier each: the search form is never cached (`external` reruns it), and is `manual`: a run
    #: names it, and `search` says why
    for one in drawn_arms:
        pytest_tier(
            name = "%s.%s" % (name, "drawn_search" if one["search"] else "drawn"),
            visibility = visibility,
            tests = [test],
            test_env = {ARM_ENV: json.encode({"pair": pair, "drawn": {"examples": one["examples"], "search": one["search"]}})},
            needs = needs,
            tags = (tags or []) + (["manual", "external", "search"] if one["search"] else []),
            memory_gb = memory_gb,
            size = size,
            timeout = timeout,
            flaky = flaky,
            venv = venv,
            **(kwargs | tree)
        )

def _comparison_impl(name, visibility, pair, paths, relations, prepare, cell_source, test, arms, derived, registry, left, right, strategy, params, rules,
                     minimum, on_difference, needs, timeout_s, tags, threads, batch, arm_timeout_s, memory_gb, size, timeout,
                     flaky, venv,
                     data, repos, pythonpath, toolkit, nvcc, python_headers, **kwargs):
    if left or right:
        if pair or paths or test or arms or derived or registry:
            fail("%s: a comparison is a pair's arms or two sides, not both" % name)
        if not (left and right and strategy):
            fail("%s: two sides' comparison names `left`, `right` and its `strategy`" % name)
        diff_verdict(name = name, visibility = visibility, left = left, right = right, strategy = strategy, params = params,
                     rules = rules, minimum = minimum, needs = needs, timeout_s = timeout_s, tags = tags,
                     threads = threads, venv = venv)
        #: the gate is a test of the verdict: its tier is the comparison's own tags
        diff_test(name = name + "_test", visibility = visibility, verdict = ":" + name, on_difference = on_difference, tags = tags,
                  size = size, timeout = timeout, flaky = flaky, venv = venv)
        return
    if strategy or params != "{}" or rules:
        fail("%s: a pair's arms compare under the pair's own rules; `strategy`, `params` and `rules` are two sides'" % name)
    if not arms and not derived:
        fail("%s: a pair's comparison declares at least one arm" % name)
    tree = {"data": data, "repos": repos, "pythonpath": pythonpath, "toolkit": toolkit, "nvcc": nvcc,
            "python_headers": python_headers}
    _arms(name, visibility, pair, test, arms, derived, registry, needs, tags, batch, arm_timeout_s, memory_gb, size,
          timeout, flaky, venv, {k: v for k, v in tree.items() if v}, kwargs, paths, relations, prepare, cell_source)

comparison = macro(
    doc = """ONE COMPARISON under the tolerance rules, in one of two forms.

    A PAIR'S ARMS (`pair`, `arms`, `derived`, `registry`): `pair` is a `fsla_devtools.compare.pair.Pair` by
    `module:attribute`, `arms` its `arm`s, each cell checked against `registry` (the names of the `cells` repository's
    `CELLS`), `derived` a set name to a `module:function` returning its cells. Each arm is a test `<name>.<cell>`, each
    set `<name>.<set>`, which judges on a CPU the raw outcome its BATCH recorded: the arms run `batch` (16) to a batch,
    `<name>.batch<i>`, one action -- on the device where `needs` routes it -- that loads the environment and the pair once
    and runs each arm in a child process of its own under its timeout (the arm's `timeout_s`, else the comparison's
    `arm_timeout_s`, 30 s), reading `data` (and `repos`, `pythonpath`, `toolkit`, `nvcc`,
    `python_headers`, `memory_gb` as a test tier's). A drawn arm (`drawn`) is a pytest tier of its own over `test`, the
    workspace's test file that runs an arm (`check(Arm.from_env())`).

    A COMPARISON OF PATHS (`paths`, `relations`, `prepare`, `cell_source`, `arms`): several things computed from one input and
    compared in pairs. Each of the `paths` runs ONCE a cell, in its arm's batch, and every `relation(x, y, ...)` between them
    is evaluated while the outputs are on the device; the batch writes one result file a cell, and each relation of each arm
    is a test of its own, `<name>.<x>-<y>.<cell>`, over that file: judged under its `rules`, or `measure`d (it reports the
    statistics and fails only on a crash, a nonfinite output or a refusal not stated). A pair is the case of two paths
    and one judged relation. Flipping `measure` runs no batch again.

    TWO SIDES (`left`, `right`, `strategy`, `params`, `rules`, `minimum`, `on_difference`): the diff verdict
    `<name>` (`rules`: per-slot, a quantity's `module:RULE`, which the right side, the reference, evaluates) and its gate
    `<name>_test`; `needs` and `timeout_s` route a verdict over a side on the device.""",
    implementation = _comparison_impl,
    inherit_attrs = pytest_tier,
    attrs = {
        "pair": attr.string(configurable = False),
        "paths": attr.string_dict(configurable = False, doc = "a comparison of paths: each path's name to its `module:function` " +
                                                              "`(call) -> ({slot: tensor}, {slot: Cell})`"),
        "relations": attr.string_list(configurable = False, doc = "a comparison of paths: its `relation`s"),
        "prepare": attr.string(configurable = False, doc = "a comparison of paths: `module:function` `(cell, params) -> call`, run once a cell, whose result every path takes"),
        "cell_source": attr.string(configurable = False, doc = "a comparison of paths: `module:function` returning the cells its arms name"),
        "test": attr.string(configurable = False),
        "arms": attr.string_list(configurable = False, doc = "the pair's arms, each from `arm()` or `drawn()`"),
        "derived": attr.string_dict(configurable = False),
        "registry": attr.string_list(configurable = False, doc = "the cells of the registry (`CELLS.keys()`)"),
        "batch": attr.int(default = BATCH, configurable = False, doc = "the arms a batch, in declared order"),
        "arm_timeout_s": attr.int(default = ARM_TIMEOUT_S, configurable = False, doc = "an arm's timeout in its batch, " +
                                                                                       "seconds, where the arm states none"),
        "left": attr.label(configurable = False),
        "right": attr.label(configurable = False),
        "strategy": attr.string(configurable = False),
        "params": attr.string(default = "{}", configurable = False, doc = "the verdict's parameters, JSON text"),
        "rules": attr.string_dict(configurable = False),
        "minimum": attr.int(default = 1, configurable = False),
        "on_difference": attr.string(default = "fail", configurable = False),
        "timeout_s": attr.int(default = 1800, configurable = False, doc = "two sides' device verdict's stated timeout, seconds"),
        "threads": attr.int(default = 4, configurable = False, doc = "the torch threads each side of a verdict runs on"),
        "tests": None,
        "test_env": None,
    },
)
