"""THE COMPARISON UNDER A TOLERANCE RULE (`fsla_devtools.compare`) on hand tensors -- the rule's form, each slot's
allowance and binding clause, the failure's text, the margins line and the planted errors -- and THE ONE TEST BODY
(`fsla_devtools.compare.pair`) over a fake pair's arms: an ordinary arm, a refusal, an owed arm, teeth and a derived set.
`python -m unittest tests.test_compare`"""
from __future__ import annotations

import json
import math
import os
import shlex
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import compare_arm
import fake_pair
import torch

from fsla_devtools import compare
from fsla_devtools.compare import (
    Cell,
    Clause,
    Rule,
    allowances,
    assert_planted_errors_fail,
    assert_slots_close,
    describe,
)
from fsla_devtools.compare.pair import ARM_ENV, RUNS, Arm, check, judge

#: the pair's arms `tests/rules` declares (`comparison`), whose scripts this test reads
ARMS = Path("tests/rules")

#: a reference with a negative slot and a zero one, and a rule of two clauses: the relative one binds the small slots,
#: the absolute one the largest
REFERENCE = torch.tensor([1.0, -2.0, 0.0, 4.0], dtype=torch.float64)
HAND = Rule("hand", clauses=(Clause(atol=1e-3, rtol=1e-2), Clause(atol=0.03)))


def slots(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


class RuleForm(unittest.TestCase):
    def test_a_cells_upstream_error_joins_every_clause_and_none_leaves_the_clauses_as_they_are(self):
        rule = Rule("r", clauses=(Clause(rtol=0.1), Clause(atol=1.0)))
        self.assertIs(rule(REFERENCE)[0], rule.clauses[0])
        self.assertEqual(rule(REFERENCE, Cell(upstream_atol=0.5)), (Clause(atol=0.5, rtol=0.1), Clause(atol=1.5)))
        up = torch.full_like(REFERENCE, 0.25)
        joined = rule(REFERENCE, Cell(upstream_atol=up))
        self.assertTrue(torch.equal(joined[1].atol, up + 1.0))

    def test_a_derived_clause_reads_the_cell(self):
        rule = Rule("d", clauses=(), derive=lambda ref, cell: (Clause(atol=2.0 * cell.magnitudes),))
        (clause,) = rule(REFERENCE, Cell(magnitudes=REFERENCE.abs()))
        self.assertTrue(torch.equal(clause.atol, 2.0 * REFERENCE.abs()))
        self.assertEqual(describe(clause), "clause (atol per slot, rtol None)")
        self.assertEqual(describe(Clause(atol=0.5, rtol=0.01)), "clause (atol 0.5, rtol 0.01)")


class Slots(unittest.TestCase):
    def test_the_allowance_is_the_smallest_clause_and_names_the_clause_that_sets_it(self):
        allowance, binding = allowances(REFERENCE, HAND)
        self.assertTrue(torch.allclose(allowance, torch.tensor([1e-2, 2e-2, 1e-3, 0.03], dtype=torch.float64)))
        self.assertEqual(binding.tolist(), [0, 0, 0, 1])
        nothing, which = allowances(REFERENCE, Rule("none", clauses=()))
        self.assertTrue(bool(torch.isinf(nothing).all()))
        self.assertEqual(which.tolist(), [0, 0, 0, 0])

    def test_a_slot_off_its_allowance_fails_naming_the_worst_and_the_clause_that_bound_it(self):
        assert_slots_close(REFERENCE + slots([5e-3, 0.0, 0.0, 0.02]), REFERENCE, rule=HAND, what="hand y")
        with self.assertRaises(AssertionError) as raised:
            assert_slots_close(REFERENCE + slots([0.0, 0.5, 0.0, 1e-3]), REFERENCE, rule=HAND, what="hand y")
        self.assertEqual(str(raised.exception),
                         "hand y: 1 of 4 slots are off the oracle (hand); the worst, at (1,), is off by 0.5 against an "
                         "allowance of 0.02 set by clause (atol 0.001, rtol 0.01) (kernel -1.5, oracle -2)")

    def test_two_shapes_are_refused_and_a_slot_not_finite_fails_whatever_its_allowance(self):
        with self.assertRaises(AssertionError) as raised:
            assert_slots_close(REFERENCE[:3], REFERENCE, rule=HAND, what="x")
        self.assertEqual(str(raised.exception), "x: the kernel's shape (3,) is not the oracle's (4,)")
        anything = Rule("anything", clauses=(Clause(atol=1e300),))
        for planted in (math.nan, math.inf):
            moved = REFERENCE.clone()
            moved[0] = planted
            with self.assertRaises(AssertionError):
                assert_slots_close(moved, REFERENCE, rule=anything, what="x")
        both = REFERENCE.clone()
        both[3] = math.inf
        with self.assertRaises(AssertionError):
            assert_slots_close(both, both, rule=anything, what="x")

    def test_a_zero_allowance_holds_a_slot_exact(self):
        exact = Rule("exact", clauses=(Clause(atol=0.0),))
        assert_slots_close(REFERENCE.clone(), REFERENCE, rule=exact, what="x")
        moved = REFERENCE.clone()
        moved[3] += 1e-12
        with self.assertRaises(AssertionError):
            assert_slots_close(moved, REFERENCE, rule=exact, what="x")

    def test_each_comparison_writes_its_margins_where_a_margins_file_is_set(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "margins.jsonl")
            with mock.patch.object(compare, "MARGINS_FILE", path):
                assert_slots_close(REFERENCE + slots([1e-3, 0.0, 0.0, 0.0]), REFERENCE, rule=HAND, what="hand y")
            (line,) = Path(path).read_text().splitlines()
        row = json.loads(line)
        self.assertEqual({k: row[k] for k in ("output", "what", "slots", "failed", "binding")},
                         {"output": "hand", "what": "hand y", "slots": 4, "failed": 0, "binding": [3, 1]})
        self.assertAlmostEqual(row["worst"], 0.1)
        self.assertEqual(list(row["frontier"]), [f"{r:g}" for r in compare.frontier_rtols(HAND)])
        self.assertAlmostEqual(row["frontier"]["0.0001"], 1e-3)
        self.assertEqual(row["frontier"]["0.001"], 0.0)


class PlantedErrors(unittest.TestCase):
    def test_a_rule_with_teeth_fails_every_mutant_and_one_without_is_named(self):
        assert_planted_errors_fail(REFERENCE.clone(), REFERENCE, rule=HAND, what="hand y")
        with self.assertRaises(AssertionError) as raised:
            assert_planted_errors_fail(REFERENCE.clone(), REFERENCE, rule=Rule("loose", clauses=(Clause(atol=10.0),)),
                                       what="hand y")
        self.assertEqual(str(raised.exception), "hand y: the median slot wiped passes the rule, which therefore cannot see it")


def arm(cell=fake_pair.SERVED, pair="fake_pair:PAIR", **fields) -> Arm:
    return Arm(pair=pair, cell=cell, **fields)


class TheOneTest(unittest.TestCase):
    """The body every arm runs, on a pair whose subject and reference compute a few slots from the cell's facts."""

    def test_an_arm_compares_every_slot_once_and_names_the_cell_and_slot_that_fails(self):
        check(arm())
        with self.assertRaises(AssertionError) as raised:
            check(arm(params={"bump": 1e-3}))
        self.assertIn(f"{fake_pair.SERVED} y: 1 of 64 slots are off the oracle (fake y)", str(raised.exception))

    def test_a_slot_one_side_did_not_produce_fails_and_so_does_a_cell_the_pair_does_not_take(self):
        with self.assertRaises(AssertionError) as raised:
            check(arm(params={"drop": ["state"]}))
        self.assertIn("the subject produced ['y'] and the reference ['state', 'y']", str(raised.exception))
        with self.assertRaises(AssertionError) as raised:
            check(arm(cell="carry-dense-64x64-T128-carried-s24883"))
        self.assertIn("takes no cell", str(raised.exception))

    def test_a_refusal_arm_passes_only_by_the_refusal_it_names(self):
        check(arm(cell=fake_pair.REFUSED, refuses="64-token"))
        with self.assertRaises(AssertionError) as raised:
            check(arm(cell=fake_pair.REFUSED, refuses="a ragged value width"))
        self.assertIn("refused, but not by", str(raised.exception))
        with self.assertRaises(AssertionError) as raised:
            check(arm(refuses="64-token"))
        self.assertIn("the pair's contract serves the cell", str(raised.exception))
        with self.assertRaises(AssertionError) as raised:
            check(arm(cell=fake_pair.REFUSED, pair="fake_pair:UNSERVING", refuses="64-token", params={}))
        self.assertIn("the pair's contract serves the cell", str(raised.exception))

    def test_a_cell_the_contract_refuses_is_held_to_its_refusal_without_an_arm_saying_so(self):
        check(arm(cell=fake_pair.REFUSED))

    def test_an_owed_arm_is_an_expected_failure_while_it_fails_and_a_failure_once_it_passes(self):
        class XFailed(Exception):
            pass

        def xfail(reason):
            raise XFailed(reason)

        with mock.patch.dict(sys.modules, {"pytest": types.SimpleNamespace(xfail=xfail)}):
            with self.assertRaises(XFailed) as raised:
                check(arm(params={"bump": 1e-3}, owed="the fold is a stub", failing=("y",)))
            self.assertTrue(str(raised.exception).startswith("owed: the fold is a stub (SlotsFailed: "))
            with self.assertRaises(XFailed):
                check(arm(params={"drop": ("state",)}, owed="a slot is missing", raises="AssertionError: .*produced"))
            with self.assertRaises(AssertionError) as raised:
                check(arm(owed="the fold is a stub", failing=("y",)))
        self.assertIn("owed no more", str(raised.exception))

    def test_an_owed_arm_that_fails_another_way_than_it_states_fails_naming_both(self):
        def xfail(reason):
            raise AssertionError("an owed arm that fails another way must not xfail")

        with mock.patch.dict(sys.modules, {"pytest": types.SimpleNamespace(xfail=xfail)}):
            #: the slot that fails is `y`, not `state`
            with self.assertRaises(AssertionError) as raised:
                check(arm(params={"bump": 1e-3}, owed="the fold is a stub", failing=("state",)))
            self.assertIn("owed (the fold is a stub) for the comparison of slots ['state'] fails, and it fails another way",
                          str(raised.exception))
            #: both slots fail where only one is stated
            with self.assertRaises(AssertionError):
                check(arm(params={"bump": 1e-3}, owed="x", failing=("y", "state")))
            #: another exception than the stated one
            with self.assertRaises(AssertionError) as raised:
                check(arm(params={"drop": ("state",)}, owed="a slot is missing", raises="ValueError: refused"))
            self.assertIn("fails another way: AssertionError", str(raised.exception))
        with self.assertRaises(ValueError):
            arm(owed="no way stated")
        with self.assertRaises(ValueError):
            arm(owed="x", failing=("y",), raises="z")
        with self.assertRaises(ValueError):
            arm(failing=("y",))

    def test_teeth_show_the_first_slots_rule_fails_planted_errors(self):
        check(arm(teeth=True))
        with self.assertRaises(AssertionError) as raised:
            check(arm(pair="fake_pair:TOOTHLESS", teeth=True))
        self.assertIn("passes the rule, which therefore cannot see it", str(raised.exception))

    def test_a_derived_set_runs_each_cell_against_the_contract_and_names_each_that_fails(self):
        check(Arm(pair="fake_pair:PAIR", cells="fake_pair:derived_set"))
        with self.assertRaises(AssertionError) as raised:
            check(Arm(pair="fake_pair:UNSERVING", cells="fake_pair:derived_set"))
        self.assertIn("1 cells of fake_pair:derived_set failed", str(raised.exception))
        self.assertIn(f"{fake_pair.REFUSED}: ValueError", str(raised.exception))

    def test_an_arm_is_read_from_its_target_and_its_form_is_one_of_the_forms(self):
        with mock.patch.dict(os.environ, {ARM_ENV: json.dumps({"pair": "fake_pair:PAIR", "cell": fake_pair.SERVED,
                                                               "params": {}, "refuses": None, "owed": None,
                                                               "failing": None, "raises": None, "teeth": True})}):
            self.assertEqual(Arm.from_env(), arm(teeth=True))
        with mock.patch.dict(os.environ, {ARM_ENV: ""}), self.assertRaises(RuntimeError):
            Arm.from_env()
        for bad in ({"cell": fake_pair.SERVED, "cells": "fake_pair:derived_set"}, {},
                    {"cell": fake_pair.REFUSED, "refuses": "x", "owed": "y"},
                    {"cells": "fake_pair:derived_set", "teeth": True}):
            with self.subTest(bad), self.assertRaises(ValueError):
                Arm(pair="fake_pair:PAIR", **bad)
        with self.assertRaises(ValueError):
            Arm.from_json(json.dumps({"pair": "fake_pair:PAIR", "cell": fake_pair.SERVED, "slots": ["y"]}))


class TheArmTargets(unittest.TestCase):
    """THE DECLARATION'S TARGETS (`tests/rules`' `fake_arms` and `fake_drawn`, `bazel/defs.bzl`'s `comparison`): a test a
    cell and one a derived set, each judging what its batch recorded for it, the batches two arms each in declared order
    and handed what runs alone; a drawn arm a pytest tier of its own, handed its arm; and every arm passing."""

    def specs(self) -> dict:
        return {path.name[len("fake_arms."):-len(".arm.json")]: json.loads(path.read_text())
                for path in sorted(ARMS.glob("fake_arms.*.arm.json"))}

    def test_each_arm_is_a_test_of_its_own_judging_its_batchs_result(self):
        specs = self.specs()
        self.assertEqual(sorted(specs), sorted([fake_pair.SERVED, fake_pair.REFUSED, "carry-deposit-16x16-T16-s5783", "set"]))
        self.assertEqual(specs[fake_pair.SERVED]["arm"], {"pair": "tests.fake_pair:PAIR", "cell": fake_pair.SERVED,
                                                          "params": {}, "refuses": None, "owed": None, "failing": None,
                                                          "raises": None, "teeth": True})
        self.assertEqual(specs[fake_pair.REFUSED]["arm"]["refuses"], "64-token")
        self.assertEqual(specs["set"]["arm"], {"pair": "tests.fake_pair:PAIR", "cells": "tests.fake_pair:derived_set"})
        for key, spec in specs.items():
            self.assertEqual(spec["key"], key)
            self.assertTrue(spec["result"].endswith(f"tests/rules/fake_arms.{key}.result.json"), spec["result"])
            self.assertTrue(spec["log"].endswith(f"tests/rules/fake_arms.{key}.log"), spec["log"])

    def test_the_arms_are_batched_in_declared_order_each_handed_what_runs_and_its_timeout(self):
        manifests = [json.loads((ARMS / f"fake_arms.batch{i}.manifest.json").read_text()) for i in (0, 1)]
        self.assertEqual([[one["key"] for one in m["arms"]] for m in manifests],
                         [[fake_pair.SERVED, fake_pair.REFUSED], ["carry-deposit-16x16-T16-s5783", "set"]])
        runs = {one["key"]: one for m in manifests for one in m["arms"]}
        self.assertEqual(runs[fake_pair.SERVED]["arm"], {"pair": "tests.fake_pair:PAIR", "cell": fake_pair.SERVED,
                                                         "params": {}})
        self.assertEqual(runs["set"]["arm"], {"pair": "tests.fake_pair:PAIR", "cells": "tests.fake_pair:derived_set"})
        for one in runs.values():
            self.assertLessEqual(set(one["arm"]), set(RUNS))
        #: the arm's own timeout, else the comparison's `arm_timeout_s` (its default, 30 s), whatever its test's `size`
        self.assertEqual({k: one["timeout_s"] for k, one in runs.items()},
                         {fake_pair.SERVED: 30, fake_pair.REFUSED: 30, "carry-deposit-16x16-T16-s5783": 120, "set": 30})
        self.assertEqual({m["pair"] for m in manifests}, {"tests.fake_pair:PAIR"})
        self.assertEqual({m["rerun"] for m in manifests}, {""})

    def test_every_batched_arm_recorded_an_outcome_and_passes_judged_from_it(self):
        for key, spec in self.specs().items():
            with self.subTest(key):
                result = json.loads((ARMS / f"fake_arms.{key}.result.json").read_text())
                self.assertIsNone(result["process"])
                self.assertEqual(result["arm"], {k: v for k, v in spec["arm"].items() if k in RUNS})
                verdict = judge(Arm.from_json(json.dumps(spec["arm"])), result["outcome"], result["process"])
                self.assertTrue(verdict.passed, verdict.text)
                self.assertFalse(verdict.owed)
        served = json.loads((ARMS / f"fake_arms.{fake_pair.SERVED}.result.json").read_text())["outcome"]
        self.assertEqual([s["slot"] for s in served["slots"]], ["y", "state"])
        self.assertEqual(served["slots"][0]["slots"], 64)
        self.assertIsNone(served["teeth"]["message"])

    def test_each_drawn_arm_is_a_pytest_tier_handed_its_arm_and_passes_the_one_test(self):
        for search in (False, True):
            text = (ARMS / f"fake_drawn.{'drawn_search' if search else 'drawn'}.sh").read_text()
            (line,) = [row for row in text.splitlines() if row.startswith(f"export {ARM_ENV}=")]
            fields = json.loads(shlex.split(line.partition("=")[2])[0])
            self.assertEqual(fields, {"pair": "tests.fake_pair:PAIR", "drawn": {"examples": 8, "search": search}})
            self.assertIn("-m pytest", text)
            self.assertIn("tests/compare_arm.py", text)
            with self.subTest(search=search), mock.patch.dict(os.environ, {ARM_ENV: json.dumps(fields)}):
                compare_arm.test_the_subject_is_the_reference()


if __name__ == "__main__":
    unittest.main()
