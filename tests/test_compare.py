"""THE COMPARISON UNDER A TOLERANCE RULE (`fsla_devtools.compare`) on hand tensors -- the rule's form, each slot's
allowance and binding clause, the failure's text, the margins line -- and THE ONE TEST BODY
(`fsla_devtools.compare.pair`) over a fake pair's arms: an ordinary arm, a refusal, an owed arm and a derived set.
`python -m unittest tests.test_compare`"""
from __future__ import annotations

import dataclasses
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
    assert_slots_close,
    describe,
)
from fsla_devtools.compare.evidence import Outcomes, complete
from fsla_devtools.compare.pair import ARM_ENV, RUNS, Arm, check, judge, relation_name, run_paths
from fsla_devtools.compare.statistics import Layout, error_statistics

#: the pair's arms `tests/rules` declares (`comparison`), whose scripts this test reads
ARMS = Path("tests/rules")

#: a reference with a negative slot and a zero one, and a rule of two clauses: the relative one binds the small slots,
#: the absolute one the largest
REFERENCE = torch.tensor([1.0, -2.0, 0.0, 4.0], dtype=torch.float64)
HAND = Rule("hand", clauses=(Clause(atol=1e-3, rtol=1e-2), Clause(atol=0.03)))


def slots(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


class Evidence(unittest.TestCase):
    def test_selected_tests_and_case_identities_must_both_be_complete(self):
        outcomes = Outcomes()
        item = types.SimpleNamespace(nodeid="case", name="row", fixturenames=["evidence"],
                                     module=types.SimpleNamespace(NUMERICAL_CASES={"read"}))
        outcomes.pytest_collection_finish(types.SimpleNamespace(items=[item]))
        cases = {"read": {"status": "failed"}, "row": {}}
        self.assertFalse(complete(outcomes.tests, outcomes.expected, cases))
        report = types.SimpleNamespace(nodeid="case", failed=False, skipped=False, when="call", outcome="passed")
        outcomes.pytest_runtest_logreport(report)
        self.assertTrue(complete(outcomes.tests, outcomes.expected, cases))
        self.assertFalse(complete(outcomes.tests, outcomes.expected, {"read": {}, "other": {}}))
        report.wasxfail = "missing implementation"
        outcomes.pytest_runtest_logreport(report)
        self.assertFalse(complete(outcomes.tests, outcomes.expected, cases))
        self.assertTrue(complete({"plan": "passed"}, [], {}))
        self.assertFalse(complete({}, [], {}))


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

    def test_empty_derived_set_and_an_owed_slot_that_never_compared_fail(self):
        derived = Arm(pair="fake_pair:PAIR", cells="fake_pair:derived_set")
        self.assertFalse(judge(derived, {"cells": [], "error": None}).passed)
        arm = Arm(pair="fake_pair:PAIR", cell=fake_pair.SERVED, owed="numerical", failing=["y"])
        outcome = {"cell": arm.cell, "serves": None, "error": None,
                   "slots": [{"slot": "y", "message": "shape mismatch", "failed": None}]}
        self.assertFalse(judge(arm, outcome).passed)

    def test_a_derived_set_runs_each_cell_against_the_contract_and_names_each_that_fails(self):
        check(Arm(pair="fake_pair:PAIR", cells="fake_pair:derived_set"))
        with self.assertRaises(AssertionError) as raised:
            check(Arm(pair="fake_pair:UNSERVING", cells="fake_pair:derived_set"))
        self.assertIn("1 cells of fake_pair:derived_set failed", str(raised.exception))
        self.assertIn(f"{fake_pair.REFUSED}: ValueError", str(raised.exception))

    def test_an_arm_is_read_from_its_target_and_its_form_is_one_of_the_forms(self):
        with mock.patch.dict(os.environ, {ARM_ENV: json.dumps({"pair": "fake_pair:PAIR", "cell": fake_pair.SERVED,
                                                               "params": {}, "refuses": None, "owed": None,
                                                               "failing": None, "raises": None})}):
            self.assertEqual(Arm.from_env(), arm())
        with mock.patch.dict(os.environ, {ARM_ENV: ""}), self.assertRaises(RuntimeError):
            Arm.from_env()
        for bad in ({"cell": fake_pair.SERVED, "cells": "fake_pair:derived_set"}, {},
                    {"cell": fake_pair.REFUSED, "refuses": "x", "owed": "y"},
                    {"cells": "fake_pair:derived_set", "owed": "x", "failing": ("y",)}):
            with self.subTest(bad), self.assertRaises(ValueError):
                Arm(pair="fake_pair:PAIR", **bad)
        with self.assertRaises(ValueError):
            Arm.from_json(json.dumps({"pair": "fake_pair:PAIR", "cell": fake_pair.SERVED, "slots": ["y"]}))


class TheJudgment(unittest.TestCase):
    """`compare.judge`: a slot not finite on either side fails whatever the allowance, however large."""

    def test_an_infinite_or_nan_operand_fails_on_either_side_with_either_sign_even_under_an_infinite_allowance(self):
        one = torch.tensor([1.0], dtype=torch.float64)
        for bad in (math.inf, -math.inf, math.nan):
            other = torch.tensor([bad], dtype=torch.float64)
            for actual, reference in ((one, other), (other, one), (other, other)):
                for allowance in (0.01, math.inf):
                    judged = compare.judge(actual, reference, torch.tensor([allowance], dtype=torch.float64), None)
                    self.assertTrue(bool(judged.bad[0]), (actual, reference, allowance))
        fine = compare.judge(one, one + 0.001, torch.tensor([0.01], dtype=torch.float64), None)
        self.assertFalse(bool(fine.bad[0]))


class TheStatistics(unittest.TestCase):
    """THE STATISTICS of a comparison (fsla_devtools/compare/statistics.py) on hand tensors: the relative L2 and its
    absolute form for a zero reference, the per-token per-head errors and their worst positions, the windows, the
    nonfinite counts and the positive support a score loses."""

    def test_the_relative_l2_is_the_norm_of_the_difference_over_the_references_and_absolute_for_a_zero_reference(self):
        ref = slots([3.0, 4.0])
        got = error_statistics(slots([3.0, 5.0]), ref)
        self.assertAlmostEqual(got["relative_l2"], 1.0 / 5.0)
        self.assertEqual((got["absolute_l2"], got["reference_l2"], got["relative_l2_is_absolute"]), (1.0, 5.0, False))
        zero = error_statistics(slots([0.0, 2.0]), slots([0.0, 0.0]))
        self.assertEqual((zero["relative_l2"], zero["relative_l2_is_absolute"]), (2.0, True))

    def test_extreme_finite_magnitudes_and_nonfinite_failure_records(self):
        for x in (1e200, 1e-200):
            stats = error_statistics(slots([2*x]), slots([x]), Layout(token_axis=0))
            self.assertEqual(stats["relative_l2"], 1)
            self.assertEqual(stats["max_abs"], x)
            self.assertEqual(stats["token_head_l2"]["max"], x)
            json.dumps(stats, allow_nan=False)
        with self.assertRaises(OverflowError):
            error_statistics(slots([-1e308]), slots([1e308]))
        failure = compare.slots_close(slots([math.inf]), slots([1]), rule=HAND, what="finite")
        self.assertEqual(failure["failed"], 1)
        json.dumps(failure, allow_nan=False)

    def test_a_nonfinite_slot_is_counted_on_its_side_and_leaves_the_norms_of_the_rest(self):
        got = error_statistics(slots([1.0, math.nan, 3.0]), slots([1.0, 2.0, math.inf]))
        self.assertEqual(got["nonfinite"], {"subject": 1, "reference": 1})
        self.assertEqual(got["absolute_l2"], 0.0)

    def test_the_token_and_head_errors_their_worst_positions_and_each_window_are_read_off_the_layout(self):
        ref = torch.zeros(6, 2, 3, dtype=torch.float64)
        got = ref.clone()
        got[4, 1, :] = slots([3.0, 4.0, 0.0])
        got[1, 0, 0] = 1.0
        got = error_statistics(got, ref + 1.0, Layout(token_axis=0, head_axis=1, window=3))
        self.assertEqual(got["token_head_l2"]["count"], 12)
        self.assertAlmostEqual(got["token_head_l2"]["max"], math.sqrt(14.0))
        self.assertEqual(got["worst_positions"][0]["token"], 4)
        self.assertEqual(got["worst_positions"][0]["head"], 1)
        self.assertEqual([(w["start"], w["end"]) for w in got["windows"]], [(0, 3), (3, 6)])
        self.assertAlmostEqual(got["windows"][1]["absolute_l2"] ** 2, 29.0)
        self.assertAlmostEqual(got["windows"][0]["absolute_l2"] ** 2, 17.0)
        self.assertEqual(got["windows"][1]["token_head_l2"]["count"], 6)

    def test_the_median_and_p99_of_the_token_errors_are_a_median_and_a_nearest_rank(self):
        ref = torch.zeros(100, dtype=torch.float64)
        got = error_statistics(torch.arange(100, dtype=torch.float64), ref, Layout(token_axis=0))["token_head_l2"]
        self.assertEqual((got["median"], got["p99"], got["max"]), (49.5, 98.0, 99.0))

    def test_a_score_slot_counts_the_queries_positive_in_the_reference_and_zero_in_the_subject_per_head(self):
        ref = slots([[1.0, 0.0], [2.0, 0.0], [3.0, 5.0]])
        got = slots([[1.0, 0.0], [0.0, 0.0], [0.0, 5.0]])
        support = error_statistics(got, ref, Layout(token_axis=0, head_axis=1, score=True))["positive_support"]
        self.assertEqual((support["positive"], support["lost"], support["lost_fraction"]), ([3, 1], [2, 0], [2 / 3, 0.0]))

    def test_a_score_slot_counts_each_batchs_query_before_it_aggregates(self):
        ref = torch.ones(2, 1, 1, dtype=torch.float64)
        got = torch.tensor([0.0, 1.0], dtype=torch.float64).reshape(2, 1, 1)
        support = error_statistics(got, ref, Layout(token_axis=1, head_axis=2, score=True))["positive_support"]
        self.assertEqual((support["positive"], support["lost"]), ([2], [1]))

    def test_a_slot_without_a_layout_has_the_whole_tensor_numbers_alone(self):
        self.assertNotIn("windows", error_statistics(slots([1.0]), slots([1.0])))

    def test_every_judged_comparison_carries_its_statistics_too(self):
        out = compare.slots_close(slots([1.0, 2.0]), slots([1.0, 2.0]), rule=HAND, what="w")
        self.assertEqual(out["statistics"]["relative_l2"], 0.0)
        self.assertIsNone(compare.slots_measured(slots([1.0]), slots([2.0]), what="w")["failed"])


def paths_arm(cell, relation, *, measure=False, refuses=None, owed=None, failing=None, nan=False):
    rules = "tests.fake_paths:RULES" if relation == "A-B" else None
    taking = {"A": "tests.fake_paths:path_a", "B": "tests.fake_paths:path_b", "C": "tests.fake_paths:path_c"}
    return Arm(cell=cell, paths=taking, prepare="tests.fake_pair:prepare", cell_source="tests.fake_pair:cells",
               relations=[{"x": r[0], "y": r[2], "rules": rules if r == "A-B" else None} for r in ("A-B", "A-C", "B-C")],
               relation=relation, measure=measure, refuses=refuses, owed=owed, failing=failing,
               params={"nan": True} if nan else {})


class ThePathsForm(unittest.TestCase):
    """A COMPARISON OF PATHS (`run_paths`, `judge`): each path run once and every relation evaluated, each relation of an arm
    judged on its own from the one outcome -- a judged one under its rules, a measured one passing unless it crashes or
    sees a nonfinite output, a refusal recorded by path name."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).parent))
        self.addCleanup(sys.path.remove, str(Path(__file__).parent))

    def outcome(self, cell, **kwargs):
        return run_paths(paths_arm(cell, "A-B", **kwargs))

    def test_each_path_runs_once_and_every_relation_is_evaluated_with_its_statistics(self):
        out = self.outcome(fake_pair.SERVED)
        self.assertEqual(sorted(out["paths"]), ["A", "B", "C"])
        self.assertEqual(sorted(out["relations"]), ["A-B", "A-C", "B-C"])
        judged = out["relations"]["A-B"]["slots"]
        self.assertEqual([s["failed"] for s in judged], [0, 0])
        self.assertIsNotNone(judged[0]["margins"])
        measured = out["relations"]["A-C"]["slots"]
        self.assertIsNone(measured[0]["failed"])
        self.assertEqual(len(measured[0]["statistics"]["windows"]), 4)

    def test_a_judged_relation_passes_under_its_rules_and_a_measured_one_never_judges(self):
        out = self.outcome(fake_pair.SERVED)
        self.assertTrue(judge(paths_arm(fake_pair.SERVED, "A-B"), out).passed)
        for relation in ("A-C", "B-C"):
            verdict = judge(paths_arm(fake_pair.SERVED, relation, measure=True), out)
            self.assertTrue(verdict.passed, verdict.text)
            self.assertIn("measured", verdict.text)

    def test_a_judged_relation_off_its_rules_fails_and_is_owed_for_the_slots_it_fails(self):
        out = self.outcome(fake_pair.SERVED)
        off = paths_arm(fake_pair.SERVED, "A-B")
        for slot in out["relations"]["A-B"]["slots"]:
            if slot["slot"] == "y":
                slot["message"], slot["failed"] = "y is off", 3
        self.assertFalse(judge(off, out).passed)
        owed = paths_arm(fake_pair.SERVED, "A-B", owed="the producer", failing=["y"])
        self.assertTrue(judge(owed, out).owed)

    def test_a_path_that_refuses_is_recorded_by_name_and_only_its_relations_record_it(self):
        out = self.outcome(fake_pair.REFUSED)
        self.assertEqual(out["paths"]["C"]["error"]["type"], "ValueError")
        self.assertIsNone(out["paths"]["A"]["error"])
        self.assertIsNotNone(out["relations"]["A-B"]["slots"])
        self.assertIsNone(out["relations"]["A-C"]["slots"])
        self.assertTrue(judge(paths_arm(fake_pair.REFUSED, "A-B", refuses={"C": "64-token"}), out).passed)
        held = judge(paths_arm(fake_pair.REFUSED, "A-C", measure=True, refuses={"C": "64-token"}), out)
        self.assertTrue(held.passed)
        self.assertTrue(held.missing)
        self.assertIn("compared nothing", held.text)
        unstated = judge(paths_arm(fake_pair.REFUSED, "A-C", measure=True), out)
        self.assertFalse(unstated.passed)
        self.assertIn("ValueError", unstated.text)
        wrong = judge(paths_arm(fake_pair.REFUSED, "A-C", measure=True, refuses={"C": "something else"}), out)
        self.assertIn("not by 'something else'", wrong.text)

    def test_a_relation_that_names_its_fields_fails_where_a_path_lacks_one_and_compares_only_those(self):
        arm = paths_arm(fake_pair.SERVED, "A-C", measure=True)
        only = dataclasses.replace(arm, relations=[{**r, "fields": ["y"]} for r in arm.relations])
        out = run_paths(only)
        self.assertEqual([s["slot"] for s in out["relations"]["A-C"]["slots"]], ["y"])
        self.assertTrue(judge(only, out).passed)
        asked = dataclasses.replace(arm, relations=[{**r, "fields": ["y", "mass"]} for r in arm.relations])
        out = run_paths(asked)
        self.assertIn("lacks", out["relations"]["A-C"]["error"]["message"])
        for measured in (True, False):
            verdict = judge(dataclasses.replace(asked, measure=measured), out)
            self.assertFalse(verdict.passed)
            self.assertIn("mass", verdict.text)

    def test_a_finite_miss_fails_a_judged_relation_and_is_reported_by_a_measured_one_and_a_shape_fails_both(self):
        out = run_paths(paths_arm(fake_pair.SERVED, "A-C"))
        #: A against C, judged under the rules of A against B: C is off by about 1e-2, past the rule
        judged = dataclasses.replace(paths_arm(fake_pair.SERVED, "A-C"), relations=[
            {"x": "A", "y": "C", "rules": "tests.fake_paths:RULES", "fields": None}])
        judged_out = run_paths(judged)
        self.assertFalse(judge(judged, judged_out).passed)
        self.assertTrue(judge(dataclasses.replace(judged, measure=True), judged_out).passed)
        self.assertGreater(judged_out["relations"]["A-C"]["slots"][0]["statistics"]["relative_l2"], 1e-3)
        for slot in out["relations"]["A-C"]["slots"]:
            slot.update(slots=None, failed=None, worst=None, message="AssertionError: shapes differ")
        for measured in (True, False):
            self.assertFalse(judge(paths_arm(fake_pair.SERVED, "A-C", measure=measured), out).passed)

    def test_owed_slots_require_a_comparison_and_zero_references_keep_their_units(self):
        arm = paths_arm(fake_pair.SERVED, "A-B", owed="numerical", failing=["y"])
        out = run_paths(arm)
        slot = out["relations"]["A-B"]["slots"][0]
        slot.update(failed=None, message="bad shape")
        self.assertFalse(judge(arm, out).passed)
        out = run_paths(arm)
        out["relations"]["A-C"]["slots"][0]["statistics"] = error_statistics(slots([2]), slots([0]))
        verdict = judge(paths_arm(fake_pair.SERVED, "A-C", measure=True), out)
        self.assertIn("absolute (zero reference) L2 2", verdict.text)
        self.assertIn("relative L2", verdict.text)

    def test_a_judged_relation_with_empty_rules_or_rules_that_resolve_to_nothing_is_refused(self):
        arm = paths_arm(fake_pair.SERVED, "A-B")
        for rules in ("", "tests.fake_paths:NO_RULES"):
            empty = dataclasses.replace(arm, relations=[{**r, "rules": rules} for r in arm.relations])
            out = run_paths(empty)
            self.assertIsNotNone(out["relations"]["A-B"]["error"], rules)
            self.assertIsNone(out["relations"]["A-B"]["slots"])
            self.assertFalse(judge(empty, out).passed)

    def test_a_judged_relation_needs_rules_and_a_verdict_for_every_slot(self):
        out = self.outcome(fake_pair.SERVED)
        bare = paths_arm(fake_pair.SERVED, "A-C")
        verdict = judge(bare, out)
        self.assertFalse(verdict.passed)
        self.assertIn("states no rules", verdict.text)
        arm = paths_arm(fake_pair.SERVED, "A-B")
        out["relations"]["A-B"]["slots"][0].update(failed=None, message=None)
        verdict = judge(arm, out)
        self.assertFalse(verdict.passed)
        self.assertIn("no verdict", verdict.text)

    def test_a_refusal_the_path_does_not_make_fails_the_arm(self):
        out = self.outcome(fake_pair.SERVED)
        verdict = judge(paths_arm(fake_pair.SERVED, "A-C", measure=True, refuses={"C": "64-token"}), out)
        self.assertFalse(verdict.passed)
        self.assertIn("must refuse", verdict.text)

    def test_a_measured_relation_fails_on_a_nonfinite_output_and_a_crash(self):
        out = self.outcome(fake_pair.SERVED, nan=True)
        verdict = judge(paths_arm(fake_pair.SERVED, "A-C", measure=True), out)
        self.assertFalse(verdict.passed)
        self.assertIn("NonfiniteOutput", verdict.text)
        out["error"] = {"at": "prepare", "type": "KeyError", "message": "m", "traceback": ""}
        self.assertIn("KeyError", judge(paths_arm(fake_pair.SERVED, "A-C", measure=True), out).text)

    def test_an_arm_names_the_pair_or_the_paths_and_a_refusal_by_path_belongs_to_paths(self):
        with self.assertRaises(ValueError):
            Arm(cell=fake_pair.SERVED)
        with self.assertRaises(ValueError):
            Arm(pair="a:b", cell=fake_pair.SERVED, refuses={"C": "x"})
        self.assertEqual(relation_name({"x": "A", "y": "B"}), "A-B")


class ThePathsTargets(unittest.TestCase):
    """THE DECLARATION OF PATHS (`tests/rules`' `fake_paths`): one batch for every arm, handed what runs -- the paths, the
    `prepare`, the cell source and the relations with their rules, never whether a relation is measured -- and a test of its
    own for each relation of each arm, every one reading its cell's one result file; and every test passing."""

    def test_one_result_a_cell_and_one_test_a_relation_of_each(self):
        manifest = json.loads((ARMS / "fake_paths.batch0.manifest.json").read_text())
        self.assertEqual([one["key"] for one in manifest["arms"]], [fake_pair.SERVED, fake_pair.REFUSED])
        ran = manifest["arms"][0]["arm"]
        self.assertEqual(sorted(ran), sorted({"cell", "params", "paths", "prepare", "cell_source", "relations"}))
        self.assertEqual(ran["relations"], [{"x": "A", "y": "B", "rules": "tests.fake_paths:RULES", "fields": None},
                                            {"x": "A", "y": "C", "rules": None, "fields": None},
                                            {"x": "B", "y": "C", "rules": None, "fields": None}])
        tests = sorted(path.name[len("fake_paths."):-len(".arm.json")] for path in ARMS.glob("fake_paths.*.arm.json"))
        cells = (fake_pair.SERVED, fake_pair.REFUSED)
        self.assertEqual(tests, sorted(f"{r}.{c}" for r in ("A-B", "A-C", "B-C") for c in cells))
        spec = json.loads((ARMS / f"fake_paths.A-C.{fake_pair.REFUSED}.arm.json").read_text())
        self.assertTrue(spec["result"].endswith(f"fake_paths.{fake_pair.REFUSED}.result.json"))
        got = (spec["arm"]["relation"], spec["arm"]["measure"], spec["arm"]["refuses"])
        self.assertEqual(got, ("A-C", True, {"C": "64-token"}))

    def test_every_relation_of_every_arm_passes_judged_from_the_one_result(self):
        for path in sorted(ARMS.glob("fake_paths.*.arm.json")):
            with self.subTest(path.name):
                spec = json.loads(path.read_text())
                result = json.loads((ARMS / f"fake_paths.{spec['key']}.result.json").read_text())
                verdict = judge(Arm.from_json(json.dumps(spec["arm"])), result["outcome"], result["process"])
                self.assertTrue(verdict.passed, verdict.text)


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
                                                          "raises": None})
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
