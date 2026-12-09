"""ONE COMPARISON of two things under a workspace's tolerance rules (`comparison`), and its arms (`arm`): a pair's arms
in one process each -- a test target a registry cell, one a derived set (`fsla_devtools.compare.pair`) -- or two
commits' sides as a diff verdict and its gate (diff.bzl). No target groups the arms: a run selects them by their tags.
"""

load(":diff.bzl", "diff_test", "diff_verdict")
load(":tier.bzl", "pytest_tier")

#: the variable an arm's test reads its arm from (`fsla_devtools.compare.pair.ARM_ENV`)
ARM_ENV = "FSLA_COMPARISON_ARM"

#: a test's own attributes, which two sides' gate takes and their verdict does not; `venv` and `visibility` are both's
_TEST_ONLY = ("size", "timeout", "flaky")
_BOTH = ("venv", "visibility")

def arm(cell, params = {}, refuses = None, owed = None, teeth = False):
    """One arm of a pair: a registry cell by name, the call's parameters (how it runs: never an input, which is the
    cell's), and its form -- `refuses` (the text the subject's refusal must match), `owed` (why the arm fails today; it
    fails once it passes) or `teeth` (planted errors on the first slot's output)."""
    if refuses != None and (owed != None or teeth):
        fail("arm %s: a refusal arm compares nothing, so it is neither owed nor planted" % cell)
    return struct(cell = cell, params = params, refuses = refuses, owed = owed, teeth = teeth)

def _arms(name, pair, test, arms, derived, registry, needs, tags, kwargs):
    """A test target an arm (`<name>.<cell>`) and one a derived set (`<name>.<set>`), each handed its arm."""
    if not pair or not test:
        fail("%s: a pair's comparison names the pair (`module:attribute`) and the test that runs an arm" % name)
    if registry == None:
        fail("%s: a pair's comparison names the registry its arms' cells are read from (`cells.bzl`'s CELLS)" % name)
    seen = {}
    for one in arms:
        if one.cell not in registry:
            fail("%s: no cell %s in the registry" % (name, one.cell))
        if one.cell in seen:
            fail("%s: the cell %s has two arms" % (name, one.cell))
        seen[one.cell] = True
    for set_name in derived:
        if set_name in seen:
            fail("%s: the derived set %s is named as a cell" % (name, set_name))
    declared = [(one.cell, {"cell": one.cell, "params": one.params, "refuses": one.refuses, "owed": one.owed,
                            "teeth": one.teeth}) for one in arms]
    declared += [(set_name, {"cells": cells}) for set_name, cells in sorted(derived.items())]
    for target, fields in declared:
        pytest_tier(
            name = "%s.%s" % (name, target),
            tests = [test],
            test_env = {ARM_ENV: json.encode({"pair": pair} | fields)},
            needs = needs,
            tags = tags,
            **kwargs
        )

def comparison(
        name,
        pair = None,
        test = None,
        arms = [],
        derived = {},
        registry = None,
        left = None,
        right = None,
        strategy = None,
        params = {},
        rules = {},
        expect = "same",
        minimum = 1,
        on_difference = "fail",
        needs = [],
        timeout_s = 1800,
        tags = [],
        **kwargs):
    """ONE COMPARISON under the tolerance rules, in one of two forms.

    A PAIR'S ARMS (`pair`, `test`, `arms`, `derived`, `registry`): `pair` is a `fsla_devtools.compare.pair.Pair` by
    `module:attribute`, `test` the workspace's test file that runs an arm (`check(Arm.from_env())`), `arms` its `arm`s,
    each cell checked against `registry` (the `cells` repository's `CELLS`), `derived` a set name to a
    `module:function` returning its cells. Each arm is a pytest tier `<name>.<cell>`, each set `<name>.<set>`, its arm
    handed to it as JSON; `needs` routes them to a device and `kwargs` (`venv`, `data`, `timeout`, ...) are each tier's.

    TWO SIDES (`left`, `right`, `strategy`, `params`, `rules`, `expect`, `minimum`, `on_difference`): the diff verdict
    `<name>` (`rules`: per-slot, a quantity's `module:RULE`, which the right side, the reference, evaluates) and its gate
    `<name>_test`; `needs` and `timeout_s` route a verdict over a side on the device, and `kwargs` are the verdict's
    (`threads`), the gate's (`size`, `timeout`, `flaky`) or both's (`venv`, `visibility`)."""
    if left or right:
        if pair or test or arms or derived or registry:
            fail("%s: a comparison is a pair's arms or two sides, not both" % name)
        if not (left and right and strategy):
            fail("%s: two sides' comparison names `left`, `right` and its `strategy`" % name)
        verdict = {key: value for key, value in kwargs.items() if key not in _TEST_ONLY}
        gate = {key: value for key, value in kwargs.items() if key in _TEST_ONLY or key in _BOTH}
        diff_verdict(name = name, left = left, right = right, strategy = strategy, params = params, rules = rules,
                     expect = expect, minimum = minimum, needs = needs, timeout_s = timeout_s, tags = tags, **verdict)
        diff_test(name = name + "_test", verdict = ":" + name, on_difference = on_difference, tags = tags, **gate)
        return
    if strategy or params or rules:
        fail("%s: a pair's arms compare under the pair's own rules; `strategy`, `params` and `rules` are two sides'" % name)
    if not arms and not derived:
        fail("%s: a pair's comparison declares at least one arm" % name)
    _arms(name, pair, test, arms, derived, registry, needs, tags, kwargs)
