"""A COMPARISON'S BATCH (`fsla_devtools.compare.batch`) on a fake pair with no device: each arm judged from the outcome its
batch recorded, every arm kind (plain, a refusal, owed by its slots or by what it raises, teeth, a derived set, past its
timeout, dead); the arms isolated -- one that kills its process and one that hangs past its timeout change no other arm's
result, in any order -- and an infrastructure failure failing the batch, with no result kept.
`python -m unittest tests.test_comparison_batch`"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fake_pair

from fsla_devtools.compare import batch
from fsla_devtools.compare.pair import Arm, judge, run

PAIR = "fake_pair:PAIR"


def arm(cell=fake_pair.SERVED, **fields) -> Arm:
    return Arm(pair=PAIR, cell=cell, **fields)


def outcome(one: Arm) -> dict:
    """What a batch records for an arm: what runs of it, run."""
    return run(fake_pair.PAIR, Arm(pair=one.pair, cell=one.cell, cells=one.cells, params=one.params))


class Judged(unittest.TestCase):
    """Each arm kind judged from a recorded outcome, as its test judges it on a CPU."""

    def test_a_plain_arm_passes_where_every_slot_passed_and_names_the_slot_that_failed(self):
        self.assertTrue(judge(arm(), outcome(arm())).passed)
        bumped = arm(params={"bump": 1e-3})
        verdict = judge(bumped, outcome(bumped))
        self.assertFalse(verdict.passed)
        self.assertIn(f"{fake_pair.SERVED} y: 1 of 64 slots are off the oracle (fake y)", verdict.text)

    def test_the_outcome_records_what_the_rule_judged_and_never_the_expectation(self):
        recorded = outcome(arm(params={"bump": 1e-3}))
        y, state = recorded["slots"]
        self.assertEqual((y["slot"], y["slots"], y["failed"]), ("y", 64, 1))
        self.assertEqual(y["worst"]["at"], [1])
        self.assertGreater(y["worst"]["ratio"], 1.0)
        self.assertEqual((state["failed"], state["message"]), (0, None))
        self.assertIsNone(recorded["teeth"])
        #: the same run serves an arm expecting a refusal, an owed arm and a teeth arm alike
        self.assertEqual(json.dumps(outcome(arm(teeth=True))), json.dumps(outcome(arm())))

    def test_a_refusal_is_judged_by_its_text_and_by_the_pairs_contract(self):
        refused = outcome(arm(cell=fake_pair.REFUSED))
        self.assertEqual((refused["error"]["at"], refused["error"]["type"], refused["slots"]), ("subject", "ValueError", None))
        self.assertTrue(judge(arm(cell=fake_pair.REFUSED, refuses="64-token"), refused).passed)
        self.assertTrue(judge(arm(cell=fake_pair.REFUSED), refused).passed)
        verdict = judge(arm(cell=fake_pair.REFUSED, refuses="a ragged value width"), refused)
        self.assertIn("refused, but not by", verdict.text)
        verdict = judge(arm(refuses="64-token"), outcome(arm()))
        self.assertIn("the pair's contract serves the cell", verdict.text)

    def test_an_owed_arm_is_an_expected_failure_for_its_stated_reason_alone(self):
        bumped = arm(params={"bump": 1e-3}, owed="the fold is a stub", failing=("y",))
        verdict = judge(bumped, outcome(bumped))
        self.assertTrue(verdict.passed and verdict.owed)
        self.assertTrue(verdict.text.startswith("owed: the fold is a stub (SlotsFailed: "))
        dropped = arm(params={"drop": ("state",)}, owed="a slot is missing", raises="AssertionError: .*produced")
        self.assertTrue(judge(dropped, outcome(dropped)).owed)
        other = arm(params={"bump": 1e-3}, owed="the fold is a stub", failing=("state",))
        verdict = judge(other, outcome(other))
        self.assertFalse(verdict.passed)
        self.assertIn("for the comparison of slots ['state'] fails, and it fails another way", verdict.text)
        verdict = judge(arm(owed="the fold is a stub", failing=("y",)), outcome(arm()))
        self.assertFalse(verdict.passed)
        self.assertIn("owed no more", verdict.text)

    def test_teeth_are_judged_from_the_planted_errors_the_batch_recorded(self):
        self.assertTrue(judge(arm(teeth=True), outcome(arm())).passed)
        toothless = run(fake_pair.TOOTHLESS, Arm(pair="fake_pair:TOOTHLESS", cell=fake_pair.SERVED))
        self.assertIn("passes the rule, which therefore cannot see it", toothless["teeth"]["message"])
        self.assertTrue(judge(Arm(pair="fake_pair:TOOTHLESS", cell=fake_pair.SERVED), toothless).passed)
        verdict = judge(Arm(pair="fake_pair:TOOTHLESS", cell=fake_pair.SERVED, teeth=True), toothless)
        self.assertIn("passes the rule, which therefore cannot see it", verdict.text)

    def test_a_derived_set_holds_each_cell_to_the_contract(self):
        each = Arm(pair=PAIR, cells="fake_pair:derived_set")
        self.assertTrue(judge(each, run(fake_pair.PAIR, each)).passed)
        unserving = Arm(pair="fake_pair:UNSERVING", cells="fake_pair:derived_set")
        verdict = judge(unserving, run(fake_pair.UNSERVING, unserving))
        self.assertIn("1 cells of fake_pair:derived_set failed", verdict.text)
        self.assertIn(f"{fake_pair.REFUSED}: ValueError", verdict.text)

    def test_an_arm_past_its_timeout_or_dead_fails_owed_or_not(self):
        owed = arm(owed="x", raises=".*")
        for process, said in (({"timeout_s": 5}, "TimeoutError: the arm ran past its timeout of 5 s"),
                              ({"died": "signal 6 (SIGABRT)"}, "ArmDied: the arm's process died (signal 6 (SIGABRT))")):
            for one in (arm(), owed):
                verdict = judge(one, None, process)
                self.assertFalse(verdict.passed)
                self.assertTrue(verdict.text.startswith(said), verdict.text)


def spec(key: str, scratch: Path, timeout_s: float = 60, **params) -> dict:
    return {"key": key, "arm": {"pair": PAIR, "cell": fake_pair.SERVED, "params": params}, "timeout_s": timeout_s,
            "result": str(scratch / f"{key}.result.json"), "log": str(scratch / f"{key}.log")}


def results(scratch: Path, keys) -> dict:
    out = {}
    for key in keys:
        one = json.loads((scratch / f"{key}.result.json").read_text())
        out[key] = {k: v for k, v in one.items() if k != "wall_s"}
    return out


class Isolated(unittest.TestCase):
    """Every arm in a child of its own: one that kills its process, or hangs past its timeout, is that arm's outcome."""

    def run_arms(self, specs: list[dict]) -> None:
        self.assertEqual(batch.run_arms({"pair": PAIR, "arms": specs}, device=False), 0)

    def test_an_arm_that_kills_its_process_or_hangs_changes_no_other_arms_result_in_any_order(self):
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first, second = Path(one), Path(two)
            arms = [spec("ok", first), spec("abort", first, crash="abort"), spec("hang", first, timeout_s=1.5, hang=60),
                    spec("bumped", first, bump=1e-3)]
            self.run_arms(arms)
            self.run_arms([spec(s["key"], second, s["timeout_s"], **s["arm"]["params"]) for s in reversed(arms)])
            keys = [s["key"] for s in arms]
            self.assertEqual(results(first, keys), results(second, keys))
            got = results(first, keys)
            self.assertEqual(got["abort"]["process"], {"died": "signal 6 (SIGABRT)"})
            self.assertEqual(got["hang"]["process"], {"timeout_s": 1.5})
            self.assertIsNone(got["abort"]["outcome"])
            self.assertIsNone(got["ok"]["process"])
            self.assertTrue(judge(arm(), got["ok"]["outcome"]).passed)
            self.assertEqual(got["bumped"]["outcome"]["slots"][0]["failed"], 1)
            self.assertLess(json.loads((first / "hang.result.json").read_text())["wall_s"], 30)

    def test_an_arms_output_is_its_log(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            self.run_arms([spec("bumped", scratch, bump=1e-3), spec("abort", scratch, crash="abort")])
            self.assertTrue((scratch / "bumped.log").is_file())
            self.assertTrue((scratch / "abort.log").is_file())


class Infrastructure(unittest.TestCase):
    """An infrastructure failure fails the batch: nothing of it is kept, so nothing of it is cached."""

    def test_a_pair_that_does_not_import_fails_the_batch(self):
        with tempfile.TemporaryDirectory() as scratch, self.assertRaises(ModuleNotFoundError):
            batch.run_arms({"pair": "no_such_pair:PAIR", "arms": [spec("ok", Path(scratch))]}, device=False)

    def test_a_device_that_is_not_there_fails_the_batch_before_its_first_arm(self):
        with tempfile.TemporaryDirectory() as scratch, mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            with self.assertRaises(SystemExit) as raised:
                batch.run_arms({"pair": PAIR, "arms": [spec("ok", Path(scratch))]}, device=True)
            self.assertIn("before the arm ok: no CUDA device is visible", str(raised.exception))
            self.assertFalse((Path(scratch) / "ok.result.json").exists())

    def test_the_action_lays_out_the_arms_tree_and_fails_where_its_process_fails(self):
        here = Path(fake_pair.__file__)
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            files = [("_main/tests/fake_pair.py", str(here)), ("other+/lib/data.txt", str(here))]
            manifest = {"pair": "tests.fake_pair:PAIR", "pythonpath": ["other+/lib"], "repos": {"FSLA_OTHER": "other+"},
                        "nvcc": None, "rerun": "",
                        "arms": [dict(spec("ok", scratch), arm={"pair": "tests.fake_pair:PAIR", "cell": fake_pair.SERVED,
                                                                "params": {}})]}
            self.assertEqual(batch.run_batch(files, manifest, device=False), 0)
            result = json.loads((scratch / "ok.result.json").read_text())
            self.assertIsNone(result["process"])
            self.assertTrue(judge(arm(), result["outcome"]).passed)
            broken = manifest | {"pair": "tests.no_such_pair:PAIR"}
            with self.assertRaises(SystemExit) as raised:
                batch.run_batch(files, broken, device=False)
            self.assertIn("an infrastructure failure: no arm's result is kept", str(raised.exception))
            self.assertFalse((scratch / "ok.result.json").exists())

    def test_the_arms_environment_is_a_device_tests(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            root = scratch / "runfiles"
            tree = batch.lay_out([("_main/a/b.txt", __file__), ("other+/c.txt", __file__)], root)
            self.assertEqual(tree, root / "_main")
            self.assertFalse((tree / "a/b.txt").is_symlink())
            self.assertTrue((root / "other+/c.txt").is_symlink())
            env = batch.arms_env({"pythonpath": ["other+/lib"], "repos": {"FSLA_OTHER": "other+"}, "nvcc": None}, root,
                                 scratch, device=False, cc=None, python_include=None)
            self.assertEqual(env["PYTHONPATH"].split(os.pathsep), [str(tree), str(root / "other+/lib")])
            self.assertEqual((env["FSLA_OTHER"], env["TEST_SRCDIR"], env["CUDA_VISIBLE_DEVICES"]),
                             (str(root / "other+"), str(root), ""))
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(Path(sys.executable).parent))


class Verdict(unittest.TestCase):
    """An arm's test: its result judged, its exit and what it prints."""

    def test_the_test_passes_an_owed_arm_failing_as_stated_and_fails_a_result_of_another_arm(self):
        with tempfile.TemporaryDirectory() as scratch:
            scratch = Path(scratch)
            ran = {"pair": PAIR, "cell": fake_pair.SERVED, "params": {"bump": 1e-3}}
            result = {"format": batch.FORMAT, "key": "k", "arm": ran, "timeout_s": 60, "wall_s": 0.1,
                      "outcome": run(fake_pair.PAIR, Arm(**ran)), "process": None}
            (scratch / "k.result.json").write_text(json.dumps(result))
            (scratch / "k.log").write_text("a line of the arm's output\n")
            owed = ran | {"owed": "the fold is a stub", "failing": ["y"]}
            with mock.patch("builtins.print") as said:
                self.assertEqual(batch.verdict(scratch, {"key": "k", "arm": owed, "result": "k.result.json",
                                                         "log": "k.log"}), 0)
            self.assertTrue(said.call_args_list[0].args[0].startswith("XFAIL k"))
            with mock.patch("builtins.print") as said:
                self.assertEqual(batch.verdict(scratch, {"key": "k", "arm": ran, "result": "k.result.json",
                                                         "log": "k.log"}), 1)
            printed = "\n".join(str(c.args[0]) for c in said.call_args_list)
            self.assertIn("FAILED k", printed)
            self.assertIn("a line of the arm's output", printed)
            other = ran | {"params": {}}
            with mock.patch("builtins.print") as said:
                self.assertEqual(batch.verdict(scratch, {"key": "k", "arm": other, "result": "k.result.json",
                                                         "log": "k.log"}), 1)
            self.assertIn("the result is not this arm's", said.call_args_list[0].args[0])


if __name__ == "__main__":
    unittest.main()
