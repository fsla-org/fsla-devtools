"""THE COMMAND'S PLAN (fsla_devtools.graph.plan), the front door's half of the machine scheduler: the command's target
patterns read from its arguments, the one loading-phase query of the targets in their closure that declare a need on a
device exec group, the rows the command runs as GPU steps (its test filters), their count by need set, the settles read
from Bazel's Build Event Protocol as it grows, and a run's refusal. No Bazel runs here: the query's output is a fixture
in its own form (`streamed_jsonproto`), and the placer's answers are faked."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fsla_devtools.graph import plan


def row(label: str, group: str = "test", needs: tuple = ("sm_90a",), tags: tuple = ("gpu",), size: str = "medium",
        timeout: str = "", stated: str = "") -> str:
    """One rule of the query's output, as `--output=streamed_jsonproto` with the trimmed attributes writes it (a test's
    `timeout` where it states one; a device action's stated timeout in its `exec_properties`, as the query wrote
    fsla's oracle batches on 2026-12-15)."""
    return json.dumps({"type": "RULE", "rule": {"name": label, "ruleClass": "_device_tier_test", "attribute": [
        {"name": "exec_group_compatible_with", "type": "LABEL_LIST_DICT",
         "stringListDictValue": [{"key": group, "value": [f"@@fsla_devtools+//platforms:{n}" for n in needs]}]},
        *([{"name": "exec_properties", "type": "STRING_DICT",
            "stringDictValue": [{"key": f"{group}.action_timeout_s", "value": stated}]}] if stated else []),
        {"name": "size", "type": "STRING", "stringValue": size},
        *([{"name": "timeout", "type": "STRING", "stringValue": timeout}] if timeout else []),
        {"name": "tags", "type": "STRING_LIST", "stringListValue": list(tags)}]}})


class Patterns(unittest.TestCase):
    def test_the_patterns_are_the_words_that_are_no_option_nor_an_options_value(self):
        rest = ["--remote_exec_header=x-fsla-command=abc", "--config", "gate", "--keep_going", "//...", "-k",
                "//tests:a", "--", "//b/...", "-//b:slow"]
        self.assertEqual(plan.patterns(rest), (["//...", "//tests:a", "//b/..."], ["//b:slow"]))

    def test_a_pattern_file_adds_its_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "targets.txt").write_text("# the device tests\n//csrc/...\n-//csrc/x:y\n")
            self.assertEqual(plan.patterns(["--target_pattern_file=targets.txt"], Path(tmp)),
                             (["//csrc/..."], ["//csrc/x:y"]))

    def test_the_query_drops_a_manual_target_a_wildcard_matched_and_keeps_one_named(self):
        expr = plan.expression(["//...", "//measure:session"], ["//b:slow"])
        self.assertIn('((("//...") - attr(tags, "\\bmanual\\b", "//...")) + "//measure:session") - ("//b:slow")', expr)
        self.assertEqual(plan.expression(["//:run_me"], [], closure=False),
                         'attr(exec_group_compatible_with, "platforms:", "//:run_me")')


class Rows(unittest.TestCase):
    TEXT = "\n".join([
        row("//csrc/carry:oracle.a"),
        row("//csrc/carry:oracle.b", tags=("gpu", "oracle")),
        row("//csrc/carry:clocked", needs=("sm_90a", "gpu_clock_lock", "gpu_exclusive"), size="large"),
        row("//measure:session", group="device", needs=("sm_90a", "gpu_exclusive"), tags=("manual",), stated="780"),
        #: a rule whose constraint is no need (another package's platform) is no GPU step
        json.dumps({"type": "RULE", "rule": {"name": "//x:y", "attribute": [
            {"name": "exec_group_compatible_with", "stringListDictValue": [
                {"key": "test", "value": ["@platforms//os:linux"]}]}]}}),
        "not json"])

    def test_each_row_is_a_target_its_group_and_its_needs(self):
        rows = plan.parse(self.TEXT)
        self.assertEqual([(r.label, r.group, r.needs) for r in rows], [
            ("//csrc/carry:oracle.a", "test", ["sm_90a"]),
            ("//csrc/carry:oracle.b", "test", ["sm_90a"]),
            ("//csrc/carry:clocked", "test", ["sm_90a", "gpu_clock_lock", "gpu_exclusive"]),
            ("//measure:session", "device", ["sm_90a", "gpu_exclusive"])])

    def test_a_test_runs_its_device_tests_its_filters_pass_and_a_build_its_device_actions(self):
        rows = plan.parse(self.TEXT)
        self.assertEqual(plan.counts(plan.select(rows, "test", [])),
                         {"sm_90a": 2, "sm_90a+gpu_clock_lock+gpu_exclusive": 1, "sm_90a+gpu_exclusive": 1})
        self.assertEqual([r.label for r in plan.select(rows, "test", ["--test_tag_filters=oracle,-x",
                                                                      "--build_tests_only"])],
                         ["//csrc/carry:oracle.b"])
        self.assertEqual([r.label for r in plan.select(rows, "test", ["--test_size_filters=-large"])],
                         ["//csrc/carry:oracle.a", "//csrc/carry:oracle.b", "//measure:session"])
        self.assertEqual(plan.counts(plan.select(rows, "build", [])), {"sm_90a+gpu_exclusive": 1})


class Timeouts(unittest.TestCase):
    def test_each_step_s_timeout_is_the_one_the_router_will_read(self):
        """A device action's stated timeout (its group's `action_timeout_s`), else the router's hour; a device test's
        Bazel gives it: its `timeout`, else its size's, under the command's `--test_timeout`."""
        rows = plan.parse("\n".join([
            row("//a:t", size="small"), row("//a:u", size="large", timeout="eternal"), row("//a:v"),
            row("//a:d", group="device", stated="780"), row("//a:e", group="device")]))
        self.assertEqual([plan.step_secs(r, []) for r in rows], [60.0, 3600.0, 300.0, 780.0, 3600.0])
        self.assertEqual([plan.step_secs(r, ["--test_timeout=120"]) for r in rows][:3], [120.0, 120.0, 120.0])
        self.assertEqual([plan.step_secs(r, ["--test_timeout=10,-1,30,40"]) for r in rows][:3], [10.0, 40.0, 300.0])
        self.assertEqual(plan.timeouts(rows, []), {"sm_90a": [60.0, 3600.0, 300.0, 780.0, 3600.0]})


class Settles(unittest.TestCase):
    def test_bazels_reports_settle_the_planned_targets_by_need_set_as_the_file_grows(self):
        rows = plan.select(plan.parse(Rows.TEXT), "test", [])
        asked = []
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(plan, "_ask", lambda r: asked.append(r) or {}):
            bep = Path(tmp) / "bep.json"
            settler = plan.Settler("c1", rows, bep)
            events = [
                #: a test's target completes before it runs: no settle; its summary (a cached run's too) settles it
                {"id": {"targetCompleted": {"label": "//csrc/carry:oracle.a"}}, "completed": {"success": True}},
                {"id": {"testSummary": {"label": "//csrc/carry:oracle.a"}}, "testSummary": {"overallStatus": "PASSED"}},
                {"id": {"testSummary": {"label": "//csrc/carry:clocked"}}, "testSummary": {}},
                {"id": {"testSummary": {"label": "//not:planned"}}, "testSummary": {}}]
            bep.write_text("".join(json.dumps(e) + "\n" for e in events) + '{"id": {"testSummary"')
            settler.poll()
            self.assertEqual(asked, [{"op": "settle", "command": "c1",
                                      "settled": {"sm_90a": 1, "sm_90a+gpu_clock_lock+gpu_exclusive": 1}}])
            #: the line half written is read once it is whole; a device action settles at its target's completion
            with open(bep, "a") as f:
                f.write(': {"label": "//csrc/carry:oracle.a"}}}\n')
                f.write(json.dumps({"id": {"targetCompleted": {"label": "//measure:session"}}}) + "\n")
            settler.poll()
            #: and says it was a device action, which the placer also settles at its end (`Plan.done`)
            self.assertEqual(asked[-1], {"op": "settle", "command": "c1", "settled": {"sm_90a+gpu_exclusive": 1},
                                         "actions": {"sm_90a+gpu_exclusive": 1}})
            self.assertEqual(len(asked), 2)


class Begin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.asked: list[dict] = []
        self.answers = {"probe": {"boxes": True}, "schedule": {"planned": 3, "admitted": True}}

    def ask(self, request):
        self.asked.append(request)
        return self.answers["probe" if request.get("probe") else request["op"]] if request["op"] == "schedule" else {}

    def begin(self, rest, rows=Rows.TEXT):
        with mock.patch.object(plan, "_ask", self.ask), \
                mock.patch.object(plan, "query", lambda head, expr: plan.parse(rows)), \
                mock.patch("fsla_devtools.config.machine", lambda key: self.tmp.name):
            return plan.begin(["bazel"], "test", rest, "c1", 42, Path(self.tmp.name))

    def test_a_test_sends_its_gpu_steps_by_need_set_and_reads_bazels_reports_from_a_file_of_its_own(self):
        planned = self.begin(["//...", "--jobs=4"])
        #: and how many of them are device actions, which the router settles at their end
        #: and each step's timeout, which the router checks the plan whole by
        self.assertEqual(self.asked[-1], {"op": "schedule", "command": "c1", "pid": 42, "jobs": 4, "steps": {
            "sm_90a": 2, "sm_90a+gpu_clock_lock+gpu_exclusive": 1, "sm_90a+gpu_exclusive": 1},
            "actions": {"sm_90a+gpu_exclusive": 1}, "timeouts": {
                "sm_90a": [300.0, 300.0], "sm_90a+gpu_clock_lock+gpu_exclusive": [900.0], "sm_90a+gpu_exclusive": [780.0]}})
        self.assertEqual(planned.flags, [f"{plan.BEP_FLAG}={planned.bep}"])
        self.assertTrue(str(planned.bep).startswith(self.tmp.name))

    def test_a_plan_the_router_refuses_whole_refuses_the_command(self):
        """The router checks the plan whole (`placement.Placer._admit_plan`): where it does not fit, the command runs
        nothing, before any box starts; a refusal of the plan alone (an older placer) leaves the command with none."""
        self.answers["schedule"] = {"refused": "this command's plan of 21 GPU step(s) of sm_100a needs $13.06", "whole": True}
        with self.assertRaises(plan.Refused) as refused:
            self.begin(["//..."])
        self.assertIn("needs $13.06", str(refused.exception))

    def test_a_plan_the_router_does_not_admit_refuses_the_command(self):
        """A COMMAND RUNS ONLY ON ITS PLAN'S ADMISSION. 2026-12-15: the router ran an older commit than the front door
        (the machine config's `machine.devtools`), recorded a command's plan of 21 oracle batches unchecked, started a
        B200 box for its first and refused its 15th for money. Its answer -- `planned` and no `admitted` -- refuses the
        command before Bazel runs it, naming the router's code; so does a placer that does not know the op or does not
        answer."""
        self.answers["schedule"] = {"planned": 21, "served": {"sm_100a": ["NEBIUS-B200_3"]}}
        with mock.patch("fsla_devtools.services.pinned", lambda: "4a2a1076ebea5c5c1c65b966fb5e258c83daf607"), \
                self.assertRaises(plan.Refused) as refused:
            self.begin(["//..."])
        self.assertIn("runs nothing, before any box starts: the router did not check its plan whole (it recorded the "
                      "plan unchecked: its code (fsla-devtools 4a2a1076ebea, the machine config's `machine.devtools`) "
                      "predates the check)", str(refused.exception))
        for answer in ({"refused": "the placer has no op 'schedule'"}, {"refused": "no placer answered: timed out"}):
            self.answers["schedule"] = answer
            with self.assertRaises(plan.Refused) as refused:
                self.begin(["//..."])
            self.assertIn(f"(it answered {answer['refused']})", str(refused.exception))

    def test_a_command_that_names_its_own_protocol_file_has_it_read_and_kept(self):
        planned = self.begin(["//...", f"{plan.BEP_FLAG}=out/bep.json"])
        self.assertEqual((planned.flags, planned.bep), ([], Path(self.tmp.name) / "out/bep.json"))

    def test_no_plan_where_no_box_serves_nor_a_step_needs_one(self):
        self.answers["probe"] = {"boxes": False}
        self.assertIsNone(self.begin(["//..."]))
        self.assertEqual(len(self.asked), 1)
        self.answers["probe"] = {"boxes": True}
        self.assertIsNone(self.begin(["//..."], rows=""))

    def test_a_run_whose_target_needs_a_device_is_refused_by_the_scheduler(self):
        answers = iter([{"refused": "`bazel run` starts //x:y on the terminal, which offers no capability"},
                        {"refused": "the placer has no op 'schedule'"}])
        with mock.patch.object(plan, "_ask", lambda r: next(answers)), \
                mock.patch.object(plan, "query", lambda head, expr: plan.parse(row("//x:y"))):
            self.assertIn("terminal", plan.check_run(["bazel"], ["//x:y", "--", "arg"], Path(self.tmp.name)))
            #: an older router's placer refuses nothing
            self.assertIsNone(plan.check_run(["bazel"], ["//x:y"], Path(self.tmp.name)))

    def test_the_rows_the_front_door_read_are_planned_without_a_second_query(self):
        def refuse(head, expr):
            raise AssertionError("queried again")

        with mock.patch.object(plan, "_ask", self.ask), mock.patch.object(plan, "query", refuse), \
                mock.patch("fsla_devtools.config.machine", lambda key: self.tmp.name):
            planned = plan.begin(["bazel"], "test", ["//x:floor"], "c1", 42, Path(self.tmp.name),
                                 plan.parse(row("//x:floor")))
        self.assertEqual(self.asked[-1]["steps"], {"sm_90a": 1})
        self.assertIsNotNone(planned)


class DeviceWork(unittest.TestCase):
    """GPU WORK IS OPT-IN: a command names its device work where every pattern names a target and one reaches a device
    target; a wildcard names none, and nothing is queried for it."""

    def work(self, command, rest, rows=Rows.TEXT):
        asked = []

        def query(head, expr):
            asked.append(expr)
            return plan.parse(rows)

        with mock.patch.object(plan, "query", query):
            return plan.device_work(["bazel"], command, rest, Path(".")), asked

    def test_a_command_naming_its_targets_reaches_their_device_targets(self):
        found, asked = self.work("test", ["//tests/floor:h100_test", "-k"])
        self.assertTrue(found)
        self.assertEqual(asked, [plan.expression(["//tests/floor:h100_test"], [])])

    def test_hermetic_checks_only_inspect_the_actions_of_their_inputs(self):
        _, [expr] = self.work("test", ["//:checks.hermetic", "//tests:direct"])
        self.assertIn('let roots = "//:checks.hermetic" + "//tests:direct" in', expr)
        self.assertIn('deps($roots - kind("^_hermetic_test rule$", $roots))', expr)

    def test_a_wildcard_names_no_device_work_and_queries_nothing(self):
        for rest in (["//..."], ["//csrc/...", "//tests:a"], ["//tests:all"], ["//tests:*"], ["//a/...:all"],
                     ["--test_tag_filters=unit,-gpu", "--", "//..."], []):
            self.assertEqual(self.work("test", rest), ([], []), rest)

    def test_a_named_cpu_target_reaching_no_device_target_names_none(self):
        self.assertEqual(self.work("build", ["//:library"], rows="")[0], [])

    def test_a_run_names_its_target_alone_and_never_its_program_s_arguments(self):
        found, asked = self.work("run", ["//measure:report", "--", "//...", "-x"])
        self.assertTrue(found)
        self.assertEqual(asked, [plan.expression(["//measure:report"], [])])


if __name__ == "__main__":
    unittest.main()
