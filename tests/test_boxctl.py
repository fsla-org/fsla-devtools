"""The box controller (fsla_devtools.graph.boxctl): the router's boxes are what its providers list labelled with its id;
an unlisted box, or one without the label, never counts; the spare rule keeps the most recently used (a box up in use
now, the placer's memory and the last-used label, a tie to the newer-created) and destroys every other stopped one,
the kept one only past its keep; the poll reconciles the box log with the listings, labels the boxes a state names once,
and a listing that fails is never read as empty. No test reaches a provider: each is a fake."""
from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fsla_devtools.graph import boxctl, boxes, boxlog, gpu, router

IDENT = "router-id"


def box(ident: str, state: str = "STOPPED", instance: str | None = None, used: float | None = None,
        created: float = 0.0, router_id: str | None = IDENT) -> dict:
    labels = {**({boxes.ROUTER_LABEL: router_id} if router_id else {}),
              **({boxes.INSTANCE_LABEL: instance} if instance else {}),
              **({boxes.LAST_USED_LABEL: str(int(used))} if used else {})}
    return {"id": ident, "name": f"n-{ident}", "state": state, "labels": labels, "created": created}


class _Controlled(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(router, "ident", return_value=IDENT)
        patcher.start()
        self.addCleanup(patcher.stop)

    def controller(self, listed: dict, placer=None, keep: int | None = 21600) -> boxctl.Controller:
        c = boxctl.Controller(placer, kinds=list(listed))
        c.listed = listed
        for kind in listed:
            c.cache[kind] = ({"stopped_keep_secs": keep}, None)
        return c


class SpareRule(_Controlled):
    """Blake (2026-12-10): "How can spare rule only count existing boxes, and why do we even need to track and state
    locally"."""

    def test_only_a_listed_box_labelled_with_this_router_s_id_counts(self):
        listed = {"nebius": [box("a", instance="nebius", used=100), box("b", instance="nebius-2", used=900),
                             box("theirs", used=5000, router_id="another"), box("bare", used=5000, router_id=None)]}
        c = self.controller(listed)
        self.assertEqual([i["id"] for i in c.ranked("nebius", now=10_000)], ["b", "a"])
        self.assertEqual((c.extra("nebius"), c.extra("nebius-2")), (True, False))
        #: an instance the listing names no box of this router for is no extra box (its minder stops it, disk kept)
        self.assertIsNone(c.extra("nebius-3"))
        #: a listing that did not answer names none
        self.assertIsNone(self.controller({"nebius": None}).extra("nebius"))

    def test_a_box_up_is_in_use_now_and_a_tie_goes_to_the_newer(self):
        listed = {"nebius": [box("a", instance="nebius", used=900, created=10.0),
                             box("b", instance="nebius-2", used=900, created=50.0)]}
        c = self.controller(listed)
        self.assertEqual((c.extra("nebius"), c.extra("nebius-2")), (True, False))
        listed["nebius"].append(box("c", "RUNNING", instance="nebius-3", created=1.0))
        self.assertEqual([i["id"] for i in c.ranked("nebius", now=10_000)], ["c", "b", "a"])

    def test_the_placer_s_memory_of_a_step_s_end_is_a_box_s_last_use(self):
        placer = mock.Mock(last_end={"nebius": 5000.0})
        c = self.controller({"nebius": [box("a", instance="nebius", used=100), box("b", instance="nebius-2", used=900)]},
                            placer)
        self.assertEqual((c.extra("nebius"), c.extra("nebius-2")), (False, True))

    def test_a_stopped_extra_box_is_due_and_the_kept_one_only_past_its_keep_and_one_up_never(self):
        t = 1000.0
        listed = {"nebius": [box("a", instance="nebius", used=500), box("b", instance="nebius-2", used=100),
                             box("c", "RUNNING", instance="nebius-3"), box("stray", router_id=None)],
                  "modal": None}
        c = self.controller(listed)
        stopped_at = {("nebius", "a"): t + 10}

        def due(now, keep=21600):
            c.cache["nebius"] = ({"stopped_keep_secs": keep}, None)
            return [(k, i["id"]) for k, i, _ in c.expired(now, stopped_at)]
        #: "c" runs (kept: in use now), so both stopped boxes are extra; "stray" carries no label of this router's
        self.assertEqual(due(t + 100), [("nebius", "a"), ("nebius", "b")])
        listed["nebius"] = [i for i in listed["nebius"] if i["id"] != "c"]
        #: "a" is now the kept one: it goes only past its keep, from its stop in the log
        self.assertEqual(due(t + 21610), [("nebius", "b")])
        self.assertEqual(due(t + 21611), [("nebius", "a"), ("nebius", "b")])
        self.assertEqual(due(t + 10 ** 6, keep=None), [("nebius", "b")])
        listed["nebius"] = [box("a", "RUNNING", instance="nebius")]
        due(t + 10 ** 6)
        self.assertEqual(c.stopped_seen, {})

    def test_the_destroys_name_each_box_s_instance_and_a_failing_one_is_tried_again(self):
        c = self.controller({"nebius": [box("a", instance="nebius", used=900), box("b", instance="nebius-2", used=100)]})
        asked = []
        c.destroyer = lambda name, expired=None, found=None: asked.append((name, found["id"])) or (1 if len(asked) == 1
                                                                                                  else 0)
        self.assertEqual(c.destroy_expired(2000.0, {}), [])
        self.assertEqual(c.destroy_expired(2060.0, {}), ["b"])
        self.assertEqual(asked, [("nebius-2", "b"), ("nebius-2", "b")])


class Poll(_Controlled):
    """THE ROUTER'S POLL: the box log reconciled with what each provider lists."""

    T = 1000.0

    def records(self):
        t = self.T
        return [{"t": t, "op": "box", "event": "start", "provider": "modal", "box": "up", "name": "n-up", "minutes": 70},
                {"t": t, "op": "box", "event": "start", "provider": "modal", "box": "lost", "name": "n-lost", "minutes": 70},
                {"t": t, "op": "box", "event": "start", "provider": "modal", "box": "old", "name": "n-old"},
                {"t": t + 5, "op": "box", "event": "end", "provider": "modal", "box": "old", "gone": True}]

    def run_poll(self, listed, strikes=None, gone=True, booked=None, settled=None):
        return boxctl.reconcile(
            self.records(), listed, self.T + 600, confirm_gone=lambda *a: gone,
            booked_by=lambda kind, b: "modal" if booked == b else None,
            settle=lambda kind, b, instance: settled.append((b, instance)) or True if settled is not None else True,
            estimate=lambda kind, b, now: {"minutes": 10.0, "dollars": 0.5}, strikes={} if strikes is None else strikes)

    def test_a_box_the_log_has_up_and_the_provider_no_longer_lists_is_recorded_ended(self):
        events = self.run_poll({"modal": [{"id": "up", "name": ""}, {"id": "old", "name": ""}]})
        self.assertEqual([(e["event"], e["box"], e["by"], e["gone"], e["dollars"]) for e in events],
                         [("end", "lost", "poll", True, 0.5)])

    def test_a_listing_that_did_not_answer_or_a_status_that_does_not_confirm_ends_nothing(self):
        self.assertEqual(self.run_poll({"modal": None}), [])
        self.assertEqual(self.run_poll({"modal": [{"id": "up", "name": ""}]}, gone=False), [])

    def test_the_box_a_state_names_is_booked_by_its_settling_not_by_a_second_end(self):
        settled = []
        self.assertEqual(self.run_poll({"modal": [{"id": "up", "name": ""}]}, booked="lost", settled=settled), [])
        self.assertEqual(settled, [("lost", "modal")])

    def test_a_box_the_log_never_knew_is_recorded_and_flagged_at_its_second_poll_only(self):
        strikes = {}
        listed = {"modal": [{"id": "up", "name": ""}, {"id": "old", "name": ""}, {"id": "stray", "name": "s"}]}
        self.assertEqual([e for e in self.run_poll(listed, strikes) if e["event"] == "start"], [])
        second = [e for e in self.run_poll(listed, strikes) if e["event"] == "start"]
        self.assertEqual([(e["box"], e["found"], e["command"]) for e in second], [("stray", True, None)])

    def test_the_poll_writes_what_it_reconciles_to_the_log_and_a_failing_listing_is_no_empty_one(self):
        class Provider:
            ends_at_cap = True

            def __init__(self, answer):
                self.answer = answer

            def listing(self):
                if isinstance(self.answer, Exception):
                    raise self.answer
                return self.answer

            def status(self, b):
                return boxes.Status("GONE", None, True)

            def cost(self, running, minutes):
                return round(minutes / 60, 3)

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "placements.jsonl"
            lines = [{"t": time.time() - 600, "op": "box", "event": "start", "provider": "modal", "box": "lost",
                      "name": "n", "minutes": 70}]
            log.write_text("".join(json.dumps(r) + "\n" for r in lines))
            c = boxctl.Controller(kinds=["modal"])
            with mock.patch.object(boxlog, "path", return_value=log), \
                    mock.patch.object(gpu, "read_state", return_value=None), \
                    mock.patch.object(boxctl.Controller, "names", return_value=["modal"]), \
                    redirect_out():
                c.cache["modal"] = ({}, Provider(RuntimeError("down")))
                self.assertEqual(c.poll(), [])
                self.assertEqual(c.listed, {"modal": None})
                c.cache["modal"] = ({}, Provider([]))
                events = c.poll()
                self.assertEqual([(e["box"], e["by"], e["estimated"]) for e in events], [("lost", "poll", True)])
                self.assertEqual(boxlog.current(boxlog.read(log), time.time()), [])
                self.assertEqual(c.poll(), [])

    def test_the_poll_asks_each_provider_to_reconcile_its_own_resources_and_a_failure_fails_nothing(self):
        class Provider:
            def __init__(self, fails=False):
                self.asked, self.fails = 0, fails

            def listing(self):
                return []

            def reconcile(self):
                self.asked += 1
                if self.fails:
                    raise RuntimeError("down")
                return ["fsla-t1"]

        class Plain:
            def listing(self):
                return []

        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "placements.jsonl"
            log.write_text("")
            c = boxctl.Controller(kinds=["modal", "nebius", "bad"])
            good, bad = Provider(), Provider(fails=True)
            c.cache.update({"modal": ({}, good), "nebius": ({}, Plain()), "bad": ({}, bad)})
            with mock.patch.object(boxlog, "path", return_value=log), \
                    mock.patch.object(gpu, "read_state", return_value=None), \
                    mock.patch.object(boxctl.Controller, "names", side_effect=lambda kind: [kind]), redirect_out():
                self.assertEqual(c.poll(), [])
                self.assertEqual(c.poll(), [])
        self.assertEqual((good.asked, bad.asked), (2, 2))

    def test_the_labels_are_backfilled_once_on_each_listed_box_a_state_names_that_carries_no_router_label(self):
        class Provider:
            def __init__(self):
                self.labelled = []

            def label(self, b, labels):
                self.labelled.append((b.id, labels))
                return True

        provider = Provider()
        c = boxctl.Controller(kinds=["nebius"])
        c.cache["nebius"] = ({"minutes": 720}, provider)
        states = {"nebius": {"state": "stopped", "box": {"id": "vm-1", "name": "n", "created": 1000.0}, "minutes": 30,
                             "command": "abc", "recipe": "r1", "last_used": 1500.0},
                  "nebius-2": {"state": "running", "box": {"id": "vm-2", "created": 2000.0}}}
        listed = {"nebius": [{"id": "vm-1", "labels": {}}, {"id": "vm-2", "labels": {boxes.ROUTER_LABEL: IDENT}},
                             {"id": "stray", "labels": {}}]}
        with mock.patch.object(gpu, "read_state", side_effect=lambda n=None: states.get(n)), \
                mock.patch.object(boxctl.Controller, "names", return_value=["nebius", "nebius-2"]), redirect_out():
            self.assertEqual(c.backfill(listed), ["vm-1"])
            self.assertEqual(c.backfill(listed), [])
        self.assertEqual(provider.labelled, [("vm-1", boxes.labels("nebius", "abc", end=1000.0 + 30 * 60, recipe="r1",
                                                                     last_used=1500.0))])
        self.assertEqual(boxctl.Controller(kinds=["nebius"]).backfill({"nebius": None}), [])


class Socket(_Controlled):
    def test_the_minder_asks_the_placer_whether_its_box_is_extra(self):
        from fsla_devtools.graph import placement

        placer = placement.Placer.__new__(placement.Placer)
        self.assertEqual(placer.box_extra({"name": "nebius"}), {"extra": None})
        placer.controller = self.controller({"nebius": [box("a", instance="nebius", used=100),
                                                        box("b", instance="nebius-2", used=900)]})
        self.assertEqual(placer.box_extra({"name": "nebius"}), {"extra": True})
        with mock.patch.object(placement, "ask", return_value={"extra": True}) as ask:
            self.assertTrue(gpu.extra("nebius"))
        self.assertEqual(ask.call_args.args[1], {"op": "box_extra", "name": "nebius"})
        #: a placer that does not answer: the box is no extra one (stopped, its disk kept)
        with mock.patch.object(placement, "ask", return_value={"refused": "no placer answered"}):
            self.assertFalse(gpu.extra("nebius"))


def redirect_out():
    from contextlib import ExitStack, redirect_stderr, redirect_stdout

    stack = ExitStack()
    stack.enter_context(redirect_stdout(io.StringIO()))
    stack.enter_context(redirect_stderr(io.StringIO()))
    return stack


if __name__ == "__main__":
    unittest.main()
