"""The box controller (fsla_devtools.graph.boxctl): the router's boxes are what its providers list labelled with its id;
an unlisted box, or one without the label, never counts; the spare rule keeps the most recently used (a box up in use
now, the placer's memory and the last-used label, a tie to the newer-created) and destroys every other stopped one,
the kept one only past its keep; the poll reconciles the box log with the listings, labels the boxes a state names once,
and a listing that fails is never read as empty. No test reaches a provider: each is a fake."""
from __future__ import annotations

import io
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from test_boxes import FakeProvider, _Box

from fsla_devtools import config
from fsla_devtools.graph import box_nebius, boxctl, boxes, boxlog, boxpool, gpu, providers, router, spend


def placed(operation: str, unit: str, at: float, box: str = "", command: str = "", cpu: bool = False,
           idle_hold: int | None = None) -> providers.StepPlaced:
    """The router's event of a step placed on `unit` at `at`."""
    return providers.StepPlaced(operation, unit, box, command, cpu, idle_hold, at)


def told(*events, book: boxlog.PlanBook | None = None) -> boxlog.PlanBook:
    """A box pool's memory (`boxlog.PlanBook`) told `events`, in order, as the router tells it."""
    book = book or boxlog.PlanBook()
    for event in events:
        book.on(event)
    return book


IDENT = "router-id"


def box(ident: str, state: str = "STOPPED", instance: str | None = None, used: float | None = None,
        created: float = 0.0, router_id: str | None = IDENT) -> dict:
    labels = {**({boxes.ROUTER_LABEL: router_id} if router_id else {}),
              **({boxes.INSTANCE_LABEL: instance} if instance else {}),
              **({boxes.LAST_USED_LABEL: str(int(used))} if used else {})}
    return {"id": ident, "name": f"n-{ident}", "state": state, "labels": labels, "created": created}


class _Controlled(unittest.TestCase):
    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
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

    def test_a_box_the_listing_has_stopped_that_the_log_has_up_is_recorded_stopped_by_the_poll(self):
        #: 2026-12-13 18:45: the box's own guard powered it off while the log still had it idle past its hold
        listed = {"modal": [{"id": "up", "name": "", "state": "STOPPED"}, {"id": "lost", "name": "", "state": "RUNNING"}]}
        events = self.run_poll(listed, gone=False)
        self.assertEqual([(e["event"], e["box"], e["by"]) for e in events], [("stop", "up", "poll")])
        #: once the log has it stopped, the poll writes nothing more
        stopped = [*self.records(), {"t": self.T + 1, "op": "box", "event": "stop", "provider": "modal", "box": "up"}]
        with mock.patch.object(self, "records", lambda: stopped):
            self.assertEqual(self.run_poll(listed, gone=False), [])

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
            from fsla_devtools.graph import routerdb

            routerdb.append(Path(tmp), "box", {"event": "start", "provider": "modal", "box": "lost", "name": "n",
                                               "minutes": 70}, time.time() - 600)
            c = boxctl.Controller(kinds=["modal"])
            with mock.patch.object(boxlog, "folder", return_value=Path(tmp)), \
                    mock.patch.object(gpu, "read_state", return_value=None), \
                    mock.patch.object(boxctl.Controller, "names", return_value=["modal"]), \
                    redirect_out():
                c.cache["modal"] = ({}, Provider(RuntimeError("down")))
                self.assertEqual(c.poll(), [])
                self.assertEqual(c.listed, {"modal": None})
                c.cache["modal"] = ({}, Provider([]))
                events = c.poll()
                self.assertEqual([(e["box"], e["by"], e["estimated"]) for e in events], [("lost", "poll", True)])
                self.assertEqual(boxlog.current(boxlog.read(Path(tmp)), time.time()), [])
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
            c = boxctl.Controller(kinds=["modal", "nebius", "bad"])
            good, bad = Provider(), Provider(fails=True)
            c.cache.update({"modal": ({}, good), "nebius": ({}, Plain()), "bad": ({}, bad)})
            with mock.patch.object(boxlog, "folder", return_value=Path(tmp)), \
                    mock.patch.object(gpu, "read_state", return_value=None), \
                    mock.patch.object(boxctl.Controller, "names", side_effect=lambda kind: [kind]), redirect_out():
                self.assertEqual(c.poll(), [])
                self.assertEqual(c.poll(), [])
        self.assertEqual((good.asked, bad.asked), (2, 2))

    def test_the_boot_removes_the_state_files_and_adopts_each_running_box_of_this_router(self):
        """Blake (2026-12-10): "anything that is related to life state is live queried". The boot removes the box states
        an older router kept as files, takes each listed box of this router into memory, and adopts a running one: the
        tunnels an earlier process left are ended and a start reaches it again."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "gpu").mkdir()
            for name in ("nebius.json", "image-nebius.json"):
                (folder / "gpu" / name).write_text("{}")
            (folder / "gpu" / "tunnel-nebius.log").write_text("")
            c = boxctl.Controller(kinds=["nebius"])
            c.cache["nebius"] = ({}, object())
            listed = [box(IDENT, "RUNNING", instance="nebius")]
            states = {"nebius": {"state": "running", "box": {"id": "a"}}}
            with mock.patch.object(c, "read", return_value={"nebius": listed}), \
                    mock.patch.object(gpu, "_served", return_value=("nebius", {}, ["h100"], {})), \
                    mock.patch.object(gpu, "listed_box", lambda p, k, s, name, n, st, listed: states.get(name)), \
                    mock.patch.object(gpu, "stray_tunnels", return_value=[4242]), \
                    mock.patch.object(gpu, "end_process") as ended, \
                    mock.patch.object(boxctl, "run_op") as ran, redirect_out():
                self.assertEqual(c.boot(folder), ["nebius"])
            self.assertEqual(sorted(p.name for p in (folder / "gpu").iterdir()), ["tunnel-nebius.log"])
            ended.assert_called_once_with(4242)
            self.assertEqual(ran.call_args.args[:2], ("nebius", [["--provider", "nebius", "start", "--command", "router"]]))


class Socket(_Controlled):
    def test_the_minder_asks_the_controller_of_its_own_process_whether_its_box_is_extra(self):
        self.assertIsNone(boxctl.controller_of("nebius"))
        self.assertFalse(gpu.extra("nebius"))
        c = self.controller({"nebius": [box("a", instance="nebius", used=100), box("b", instance="nebius-2", used=900)]})
        #: its box pool's controller, one a provider kind
        with mock.patch.dict(boxctl.CONTROLLERS, {"nebius": c}):
            self.assertTrue(gpu.extra("nebius"))
            self.assertFalse(gpu.extra("nebius-2"))

    def test_an_action_by_hand_runs_in_the_router_and_its_command_follows_its_log_to_its_exit(self):
        """`bazel --gpu stop` asks the placer (`box_run`): the router runs it in its own process, its output its
        instance's log, and the command prints that log and exits as the action did (`box_op`)."""
        from fsla_devtools.graph import placement

        with tempfile.TemporaryDirectory() as tmp:
            placer = placement.Placer.__new__(placement.Placer)
            placer.folder = Path(tmp)

            def run(argv):
                print(f"gpu: ran {argv}")
                return 7

            entry = {"name": "nebius-2"}
            with mock.patch.object(gpu, "run", run), \
                    mock.patch.object(gpu, "_served", return_value=("nebius", {}, [], entry)):
                answer = placer.box_run({"argv": ["--provider", "nebius-2", "stop"]})
                boxctl.OPS[answer["id"]].thread.join(10)
                self.assertEqual(placer.box_op({"id": answer["id"]}), {"exit": 7})
                self.assertEqual(placer.box_op({"id": 10**9}), {"unknown": True})
                self.assertIn("refused", placer.box_run({"argv": ["boxes"]}))

                def ask(folder, request, timeout=10.0):
                    return placer.box_run(request) if request["op"] == "box_run" else placer.box_op(request)

                out = io.StringIO()
                with mock.patch.object(placement, "ask", ask), \
                        mock.patch.object(router, "state_dir", return_value=Path(tmp)), \
                        mock.patch.object(gpu.sys, "stdout", out), mock.patch.object(gpu, "FOLLOW_SECS", 0.01):
                    self.assertEqual(gpu.main(["--provider", "nebius-2", "stop"]), 7)
            self.assertIn("gpu: ran ['--provider', 'nebius-2', 'stop']", out.getvalue())
            self.assertEqual(out.getvalue().count("gpu: ran"), 1)
            self.assertIn("exit 7", (Path(tmp) / "box-nebius-2.log").read_text())
            self.assertEqual(placer.box_state({"name": "nebius-2"}), {"state": None})


class Lifecycle(_Box):
    def spent(self, dollars: float) -> None:
        """The provider's report of its spend ever, read now: `dollars`."""
        spend.REPORTS["nebius"] = spend.Report(dollars, time.time(), "a fake report", read_at=time.time())

    def closed(self) -> list[dict]:
        """The sessions the session log closed."""
        return spend.LOG.closed

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        #: the session log of the test's own, and the provider's report: nothing spent of its $10 cap
        logged = mock.patch.object(spend, "LOG", spend.SessionLog(self.root))
        logged.start()
        self.addCleanup(logged.stop)
        self.spent(0.0)
        self.addCleanup(spend.REPORTS.clear)
        self.fake = FakeProvider()
        done = mock.Mock(returncode=0, stdout="", stderr="")
        for target, value in ((boxes, "provider"), (gpu, "reach"), (gpu, "ssh"), (gpu, "open_tunnel"),
                              (gpu, "registered"), (router, "ensure"), (gpu, "_arm_minder")):
            patcher = mock.patch.object(target, value)
            m = patcher.start()
            self.addCleanup(patcher.stop)
            setattr(self, value, m)
        self.provider.return_value = self.fake
        self.reach.return_value = True
        self.ssh.return_value = done
        self.open_tunnel.return_value = [os.getpid()]
        self.registered.return_value = True
        self._arm_minder.return_value = 4343

    def test_a_box_starts_for_a_workspace_whose_devtools_is_not_the_router_s_owner(self):
        """T337 (nebius-session-7, 2026-12-02): every box the placer started refused, "the router's owner (...7ac74d4a)
        is not the code it runs (...a3267c4e)": the start ran the front door's router start under the router, with the
        hand-off's mark the supervisor had inherited. A start on demand is the router's own -- the placer's child, the
        router's code -- whatever commit the workspace pins or the owner is: it starts no router, and its environment
        carries no mark."""

        doc = config.merged(self.root)
        #: the machine config names an owner that is neither this code nor the workspace's (the pin moved on)
        doc["router"]["devtools"] = "7ac74d4aba1a0918f502687bfc2f86c21fc3d237"
        config.write(doc, self.root)
        config.reload()
        stale = {router.OWNER_RUN: "a3267c4ef822772fb00c0cc4344794794192ed5a"}
        #: the placer's start runs in its own process, the router's code: no process, no environment, no mark
        with mock.patch.dict(os.environ, stale), mock.patch.object(gpu, "run", return_value=0) as ran:
            pool = boxpool.BoxPool.__new__(boxpool.BoxPool)
            op = pool.spawn("nebius", boxpool.start_command("nebius", 600, None, "4193c781f633"), self.root / "s.log")
            op.thread.join(10)
        self.assertEqual(op.returncode, 0)
        self.assertEqual(ran.call_args.args[0][:3], ["--provider", "nebius", "start"])
        #: the start itself, under the mark and the moved owner: the box starts, and no router start runs in it
        #: (the owner's checkout is not fetched here: the router's values are read from the file by this code)
        with mock.patch.dict(os.environ, stale), mock.patch.object(config, "_router_facts", return_value=None):
            self.assertEqual(gpu.start(30, "nebius", 600, "4193c781f633"), 0)
        self.ensure.assert_not_called()
        self.assertEqual([c[0] for c in self.fake.calls], ["start"])
        self.assertTrue(gpu.up(gpu.read_state("nebius")))

    def two_boxes(self):
        """The Nebius entry running up to two boxes (`max_boxes`), the provider's starts naming vm-1, vm-2."""
        self.host(executors=[{"nebius": self.settings(max_boxes=2), "platforms": ["h100", "h100_exclusive"]}])
        ids = iter(["vm-1", "vm-2"])
        plain = self.fake.start

        def start(image, minutes, command=None, instance=None, taken=(), labels=None):
            box = plain(image, minutes, command)
            box.id, box.name = next(ids), f"fsla-box-x-{box.id}"
            return box
        self.fake.start = start

    def test_a_provider_entry_runs_up_to_max_boxes_each_with_its_own_state_tunnels_and_minder(self):
        """T401 (Blake: the same total time on two boxes is fine): a second box of the entry is its own VM, state, worker
        API port, tunnels and minder; the first keeps the kind's name and state, so a router with one box is as before."""
        self.two_boxes()
        entries = router.providers(router.settings())
        self.assertEqual([(e["kind"], e["name"], e["scheduler"]) for e in entries],
                         [("nebius", "nebius", "NEBIUS_0"), ("nebius", "nebius-2", "NEBIUS_1")])
        self.assertEqual(len({e["worker_port"] for e in entries}), 2)
        self.assertEqual(len({e["own_port"] for e in entries}), 2)
        self.assertEqual(gpu.start(30, "nebius"), 0)
        self.assertEqual(gpu.start(30, "nebius-2"), 0)
        self.assertEqual([c[0] for c in self.fake.calls], ["start", "start"])
        first, second = gpu.read_state("nebius"), gpu.read_state("nebius-2")
        self.assertEqual((first["box"]["id"], second["box"]["id"]), ("vm-1", "vm-2"))
        self.assertEqual((first["kind"], second["kind"]), ("nebius", "nebius"))
        self.assertEqual(sorted(boxctl.MEMORY.names()), ["nebius", "nebius-2"])
        self.assertTrue(gpu.up(first) and gpu.up(second))
        self.assertEqual([c.args[0] for c in self._arm_minder.call_args_list], ["nebius", "nebius-2"])
        #: each box's tunnels dial its own scheduler's worker port
        self.assertEqual([c.args[2]["worker_port"] for c in self.open_tunnel.call_args_list],
                         [e["worker_port"] for e in entries])
        self.assertEqual([c.args[3] for c in self.open_tunnel.call_args_list], ["nebius", "nebius-2"])
        #: a start of a box that is up again names no new box
        self.assertEqual(gpu.start(30, "nebius-2"), 0)
        self.assertEqual([c[0] for c in self.fake.calls], ["start", "start"])
        #: the router's log lists each, under the one provider
        self.assertEqual(sorted(b["box"] for b in boxlog.current(boxlog.read())), ["vm-1", "vm-2"])

    def test_each_box_is_stopped_by_its_own_minder_at_its_own_idle_hold(self):
        self.two_boxes()
        self.assertEqual(gpu.start(30, "nebius"), 0)
        self.assertEqual(gpu.start(30, "nebius-2"), 0)
        now = int(time.time())
        self.ssh.return_value = mock.Mock(returncode=0, stdout=f"{now - 1000}\n\n{now}\n", stderr="")
        clock = iter(range(now, now + 10**6, 400))
        #: the router's controller reads the listing: the second box is the extra one, the first the kept one
        with mock.patch.object(gpu.time, "sleep"), mock.patch.object(gpu.time, "time", lambda: next(clock)), \
                mock.patch.object(gpu, "close_tunnel"), mock.patch.object(gpu, "extra", lambda n: n == "nebius-2"), \
                mock.patch.object(gpu, "_log_egress"):
            self.assertEqual(gpu.mind("nebius-2"), 0)
        #: THE SCALER'S DOWN (T415): the extra box, its idle hold ended, is destroyed, never stopped; the first is not
        self.assertIn(("destroy", "vm-2"), self.fake.calls)
        self.assertNotIn(("stop", "vm-2"), self.fake.calls)
        self.assertNotIn(("destroy", "vm-1"), self.fake.calls)
        self.assertEqual((gpu.read_state("nebius-2"), gpu.read_state("nebius")["state"]), (None, "running"))
        #: the first box, now the provider's last, is stopped at its hold: its running session closed
        #: the router's controller reads the listing: the second box is the extra one, the first the kept one
        with mock.patch.object(gpu.time, "sleep"), mock.patch.object(gpu.time, "time", lambda: next(clock)), \
                mock.patch.object(gpu, "close_tunnel"), mock.patch.object(gpu, "extra", lambda n: n == "nebius-2"), \
                mock.patch.object(gpu, "_log_egress"):
            self.assertEqual(gpu.mind("nebius"), 0)
        self.assertIn(("stop", "vm-1"), self.fake.calls)
        self.assertNotIn(("destroy", "vm-1"), self.fake.calls)
        self.assertEqual(gpu.read_state("nebius")["state"], "stopped")
        #: the second box's session closed at its destroy, the first's running one at its stop
        self.assertEqual([(c["box"], c["kind"]) for c in self.closed()], [("vm-2", "running"), ("vm-1", "running")])
        self.assertEqual(spend.LOG.open["vm-1"]["kind"], "stopped")

    def test_a_box_lives_in_the_routers_memory_and_the_boot_removes_the_files_an_older_router_kept(self):
        """Blake (2026-12-10): "why do we even need to track and state locally". A start keeps its box in the router's
        memory and writes no file of it; the boot removes the box states an older router kept as files."""
        old = router.state_dir() / "gpu" / "nebius-2.json"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(json.dumps({"kind": "nebius", "state": "running", "box": {"id": "vm-old"}}))
        self.assertEqual(gpu.start(30), 0)
        self.assertEqual(gpu.read_state("nebius")["box"]["id"], "vm-1")
        self.assertEqual(sorted(p.name for p in old.parent.glob("*.json")), ["nebius-2.json"])
        boxctl.Controller(kinds=[]).boot()
        self.assertEqual(list(old.parent.glob("*.json")), [])

    def test_a_box_that_ended_itself_has_its_session_closed_and_a_start_makes_a_new_one(self):
        """GPU session 4: a Modal sandbox that ended itself stayed `running` in its state, and the next start on
        demand failed on it ('GONE, not running'), which faulted the provider for ten minutes. Its two reads agreeing
        it is gone, its session is closed and its state cleared -- by the start, and by the minder of a box that ends
        itself -- and the start makes a new box."""
        self.assertEqual(gpu.start(30), 0)
        self.fake.status = lambda box: boxes.Status("GONE", None, True)
        #: its tunnel closed with it
        with mock.patch.object(gpu, "close_tunnel"), mock.patch.object(gpu, "up", return_value=False):
            self.assertEqual(gpu.start(30), 0)
        self.assertEqual([c[0] for c in self.fake.calls], ["start", "start"])
        session = self.closed()[-1]
        self.assertEqual((session["box"], session["kind"]), ("vm-1", "running"))
        self.assertEqual(gpu.read_state()["state"], "running")
        #: the minder's settle: closed once, the state cleared; one read that does not agree settles nothing
        before = len(self.closed())
        self.fake.status = lambda box: boxes.Status("GONE", None, False)
        self.assertFalse(gpu.settle_gone("nebius", self.fake, gpu._served("nebius")[1], "vm-1"))
        self.fake.status = lambda box: boxes.Status("GONE", None, True)
        with mock.patch.object(gpu, "close_tunnel"):
            self.assertTrue(gpu.settle_gone("nebius", self.fake, gpu._served("nebius")[1], "vm-1"))
        self.assertIsNone(gpu.read_state())
        self.assertEqual(len(self.closed()), before + 1)

    def test_a_stop_is_sent_before_the_buildbuddy_count_ends_and_waits_for_it_only_as_long_as_its_bound(self):
        #: 2026-12-13 18:43: the count scanned the box over ssh for six minutes before the provider's stop was sent
        self.assertEqual(gpu.start(30), 0)
        counted, stopped_first = threading.Event(), []

        def slow_count(*args, **kwargs):
            stopped_first.append(("stop", "vm-1") in self.fake.calls)
            counted.wait(5)

        with mock.patch.object(gpu, "close_tunnel"), mock.patch.object(gpu, "_log_egress", slow_count), \
                mock.patch.object(gpu, "EGRESS_STOP_SECS", 0.2):
            began = time.monotonic()
            self.assertEqual(gpu.stop(), 0)
            self.assertLess(time.monotonic() - began, 3)
        counted.set()
        self.assertIn(("stop", "vm-1"), self.fake.calls)
        self.assertEqual(gpu.read_state()["state"], "stopped")
        #: a box the provider already lists stopped is not counted at all
        self.assertEqual(gpu.start(30), 0)
        with mock.patch.object(gpu, "close_tunnel"), mock.patch.object(gpu, "listed_stopped", lambda kind, box: True), \
                mock.patch.object(gpu, "_log_egress", side_effect=AssertionError("counted")):
            self.assertEqual(gpu.stop(), 0)

    def test_start_stop_resume_destroy_keeps_the_session_log(self):
        self.assertEqual(gpu.start(30), 0)
        state = gpu.read_state()
        self.assertEqual((state["state"], state["box"]["id"], state["tunnel"]), ("running", "vm-1", os.getpid()))
        self.assertEqual(self.fake.calls[0], ("start", "fsla-box", 30))
        self.assertTrue(gpu.up())
        #: the box's own backstop at the cap and its end, which its steps are killed before (boxes.END_FILE: its
        #: creation plus its minutes, the end the placer fits within), its own idle guard's hold (the entry's `idle_secs`,
        #: its provider's default), then its worker's config over ssh
        commands = [c.args[2] for c in self.ssh.call_args_list]
        end = int(state["box"]["created"] + 30 * 60)
        self.assertIn(f"shutdown -h +30 >/dev/null 2>&1 || true; mkdir -p /etc/fsla-box && echo {end} > {boxes.END_FILE}",
                      commands)
        self.assertIn(f"mkdir -p /etc/fsla-box && echo {box_nebius.IDLE_SECS} > {boxes.HOLD_FILE}", commands)
        self.assertTrue(any(gpu.BOX_CONFIG in c for c in commands))
        with mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.stop(), 0)
        self.assertEqual(gpu.read_state()["state"], "stopped")
        self.assertEqual(gpu.start(30), 0)
        self.assertIn(("resume", "vm-1"), self.fake.calls)
        #: a second reach keeps the first one's time, the later one numbered
        self.assertIn("reached 2", gpu.read_state()["box"]["phases"])
        self.assertEqual(gpu.read_state()["box"]["address"], "203.0.113.8")
        with mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.destroy(), 0)
        self.assertIsNone(gpu.read_state())
        #: running, stopped, running again, then closed at the destroy: no session left open
        self.assertEqual([(c["box"], c["kind"]) for c in self.closed()],
                         [("vm-1", "running"), ("vm-1", "stopped"), ("vm-1", "running")])
        self.assertEqual(spend.LOG.open, {})

    def test_a_cold_start_warms_the_box_s_store_before_its_worker_and_a_reused_worker_warms_nothing(self):
        from fsla_devtools.graph import warmup

        folder = warmup.folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ws.json").write_text(json.dumps({"workspace": "/ws", "locks": "x", "archives": [
            {"sha256": "ab" * 32, "urls": ["https://x/a.whl"], "kind": "zip", "name": "a"}]}))
        reply = json.dumps({"archives": 1, "skipped": 0, "fetched": 1, "failed": 0, "fetched_bytes": 5})

        def ssh(settings, address, command, *rest, **kw):
            return mock.Mock(returncode=0, stdout=reply + "\n" if command == "bash -s" else "", stderr="")

        self.ssh.side_effect = ssh
        self.assertEqual(gpu.start(30), 0)
        commands = [c.args[2] for c in self.ssh.call_args_list]
        warmed = commands.index("bash -s")
        worker = next(i for i, c in enumerate(commands) if gpu.BOX_CONFIG in c)
        #: the store loads what is on the box's disk at the worker's start: the warm-up comes first
        self.assertLess(warmed, worker)
        #: NO PAGE-CACHE READ (T404): the box's disk is the ceiling a read of the whole CAS would share with the staging
        self.assertFalse([c for c in commands if "xargs" in c and "cat >/dev/null" in c])
        self.assertIn("warm_store.py", self.ssh.call_args_list[warmed].kwargs["stdin"])
        #: a live worker whose tunnel is reopened is no cold start: nothing is warmed
        state = gpu.read_state()
        state["tunnel"] = None
        gpu.write_state(state)
        before = len(self.ssh.call_args_list)
        self.assertEqual(gpu.start(30), 0)
        self.assertNotIn("bash -s", [c.args[2] for c in self.ssh.call_args_list[before:]])

    def test_the_start_reads_the_box_s_host_agent_s_offer_which_the_placer_reads_for_a_clock_step(self):
        from fsla_devtools import agent

        offered = json.dumps({"ok": True, "protocol": 1, "root": True, "offers": ["gpu_lock", "lock_clock"],
                              "clock": {"backend": "nvidia-smi", "card": "NVIDIA H100 80GB HBM3", "default_mhz": 1980}})

        def ssh(settings, address, command, *rest, **kw):
            return mock.Mock(returncode=0, stdout=offered + "\n" if command.startswith(f"{agent.INSTALLED} offers")
                             else "", stderr="")

        self.ssh.side_effect = ssh
        self.assertEqual(gpu.start(30), 0)
        #: the offer the router's placer reads before it places a step that locks the clock here (test_placement, Clock)
        self.assertEqual(gpu.read_state()["agent"]["offers"], ["gpu_lock", "lock_clock"])
        offered = ""
        with mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.stop(), 0)
        self.assertEqual(gpu.start(30), 0)
        #: no agent answering on the box: no offer, so no clock step is placed on it
        self.assertIsNone(gpu.read_state()["agent"])

    def test_the_minder_stops_the_box_after_its_configured_hold(self):
        self.host(executors=[{"nebius": self.settings(idle_secs=300), "platforms": ["h100", "h100_exclusive"]}])
        self.assertEqual(gpu.start(30), 0)
        self._arm_minder.assert_called_once_with("nebius")
        now = int(time.time())
        #: nothing ran for 1000 s, past the entry's 300 s hold: stopped, and the hold written to the box's own guard
        self.ssh.return_value = mock.Mock(returncode=0, stdout=f"{now - 1000}\n\n{now}\n", stderr="")
        clock = iter(range(now, now + 10**6, 400))
        with mock.patch.object(gpu.time, "sleep"), mock.patch.object(gpu.time, "time", lambda: next(clock)), \
                mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.mind(), 0)
        self.assertIn(("stop", "vm-1"), self.fake.calls)
        self.assertEqual(gpu.read_state()["state"], "stopped")
        self.assertTrue(any(f"echo 300 > {boxes.HOLD_FILE}" in c.args[2] for c in self.ssh.call_args_list))
        #: nothing measured is kept: the state and the session hold no start sample
        with mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.destroy(), 0)
        session = self.closed()[-1]
        self.assertFalse({"cold_starts", "idle_minutes"} & set(session))

    def test_a_reused_worker_is_reached_again_and_its_registration_is_its_newest(self):
        self.assertEqual(gpu.start(30), 0)
        with mock.patch.object(gpu, "close_tunnel"):
            gpu.stop()
        self.assertEqual(gpu.start(30), 0)
        self.assertIn(("resume", "vm-1"), self.fake.calls)
        #: a live box whose tunnel dropped: the same box, reached again, nothing started
        state = gpu.read_state()
        state["tunnel"] = None
        gpu.write_state(state)
        before = gpu.read_state()["registered_at"]
        self.assertEqual(gpu.start(30), 0)
        self.assertGreaterEqual(gpu.read_state()["registered_at"], before)
        self.assertEqual([c[0] for c in self.fake.calls if c[0] != "label"], ["start", "stop", "resume"])

    def test_a_box_is_made_with_its_labels_and_each_stop_of_ours_writes_its_last_use(self):
        """Blake (2026-12-10): "anything that is related to life state is live queried"; a `fsla-last-used` label written
        at each of our stops: "Ok"."""
        self.assertEqual(gpu.start(30, command="Abc123"), 0)
        self.assertEqual(self.fake.labels, boxes.labels("nebius", "Abc123"))
        self.assertEqual(self.fake.labels[boxes.ROUTER_LABEL], router.ident())
        state = gpu.read_state()
        state["last_used"] = 1796947351.6
        gpu.write_state(state)
        with mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.stop(), 0)
        self.assertEqual([c for c in self.fake.calls if c[0] == "label"],
                         [("label", "vm-1", {boxes.LAST_USED_LABEL: "1796947351"})])
        #: a provider that refuses a label fails no stop: it is said
        self.assertEqual(gpu.start(30), 0)
        with mock.patch.object(self.fake, "label", return_value=False), mock.patch.object(gpu, "close_tunnel"), \
                redirect_stderr(io.StringIO()) as said:
            self.assertEqual(gpu.stop(), 0)
        self.assertIn("labels", said.getvalue())

    def test_the_start_finds_its_box_by_its_labels_on_the_provider_s_listing_not_its_state(self):
        """Blake (2026-12-10), after a stale state file made a box count that no longer existed: "anything that is
        related to life state is live queried"."""
        self.assertEqual(gpu.start(30, command="Abc123"), 0)
        with mock.patch.object(gpu, "close_tunnel"):
            gpu.stop()
        #: the provider lists no box the state names, and its status says it is gone: closed, the state dropped, a new box
        self.fake.listing = lambda: []
        with mock.patch.object(self.fake, "status", lambda b: boxes.Status("GONE", None, True)), \
                mock.patch.object(gpu, "close_tunnel"), redirect_stderr(io.StringIO()) as said:
            self.assertEqual(gpu.start(30), 0)
        self.assertIn("no longer lists", said.getvalue())
        self.assertEqual([c[0] for c in self.fake.calls if c[0] != "label"], ["start", "stop", "start"])
        self.assertEqual([c["kind"] for c in self.closed()], ["running", "stopped"])
        #: no state, and the provider lists a stopped box of this router's labelled as this instance: it is resumed
        gpu.write_state(None)
        now = time.time()
        theirs = {boxes.ROUTER_LABEL: "another router", boxes.INSTANCE_LABEL: "nebius"}
        mine = {boxes.ROUTER_LABEL: router.ident(), boxes.INSTANCE_LABEL: "nebius", boxes.END_LABEL: str(int(now + 540))}
        self.fake.listing = lambda: [{"id": "vm-7", "name": "n7", "state": "STOPPED", "labels": mine, "created": now - 60},
                                     {"id": "vm-8", "name": "n8", "state": "STOPPED", "labels": theirs, "created": now}]
        with redirect_stderr(io.StringIO()):
            self.assertEqual(gpu.start(30), 0)
        self.assertIn(("resume", "vm-7"), self.fake.calls)
        self.assertNotIn(("resume", "vm-8"), self.fake.calls)
        self.assertEqual((gpu.read_state()["box"]["id"], gpu.read_state()["minutes"]), ("vm-7", 10))

    def test_a_destroy_the_spare_rule_asks_of_a_listed_box_no_state_names_leaves_the_state(self):
        self.assertEqual(gpu.start(30), 0)
        found = {"id": "vm-9", "name": "n9", "state": "STOPPED", "created": time.time() - 600}
        with mock.patch.object(self.fake, "status", lambda b: boxes.Status("STOPPED", None, True)), \
                mock.patch.object(gpu, "close_tunnel"), redirect_stdout(io.StringIO()):
            self.assertEqual(gpu.destroy("nebius", expired="stopped and extra", found=found), 0)
        self.assertIn(("destroy", "vm-9"), self.fake.calls)
        self.assertEqual(gpu.read_state()["box"]["id"], "vm-1")

    def test_the_minder_leaves_a_busy_box_running_and_ends_with_it(self):
        self.assertEqual(gpu.start(30), 0)
        now = int(time.time())
        busy = mock.Mock(returncode=0, stdout=f"{now - 5000}\nop-1\n{now}\n", stderr="")
        replies = iter([busy, busy])

        def ssh(*a, **k):
            try:
                return next(replies)
            except StopIteration:
                state = gpu.read_state()
                state["state"] = "stopped"
                gpu.write_state(state)
                return busy
        self.ssh.side_effect = ssh
        with mock.patch.object(gpu.time, "sleep"):
            self.assertEqual(gpu.mind(), 0)
        self.assertNotIn(("stop", "vm-1"), self.fake.calls)

    def test_a_box_its_own_guard_powered_off_is_resumed_not_refused(self):
        self.assertEqual(gpu.start(30), 0)
        state = gpu.read_state()
        state["tunnel"] = None
        gpu.write_state(state)
        with mock.patch.object(self.fake, "status", lambda box: boxes.Status("STOPPED", None, True)), \
                redirect_stderr(io.StringIO()) as said:
            self.assertEqual(gpu.start(30), 0)
        self.assertIn(("resume", "vm-1"), self.fake.calls)
        self.assertIn("stopped itself", said.getvalue())

    def test_a_box_preempted_while_it_is_reached_is_stopped_in_the_state_and_nothing_is_destroyed(self):
        """2026-12-02: a spot box was preempted four minutes after its resume; the start's ssh loop ran against the
        stopped box and ended `took no ssh key: destroy ends it`, the state still running."""
        self.reach.return_value = False
        with mock.patch.object(self.fake, "status", lambda box: boxes.Status("STOPPED", None, True)), \
                self.assertRaises(SystemExit) as raised:
            gpu.start(30)
        self.assertIn("preempted", str(raised.exception))
        self.assertNotIn("destroy", str(raised.exception))
        self.assertNotIn(("destroy", "vm-1"), self.fake.calls)
        self.assertEqual(gpu.read_state()["state"], "stopped")
        #: the ssh loop is told to end when the provider says stopped
        ended = self.reach.call_args.kwargs["ended"]
        with mock.patch.object(self.fake, "status", lambda box: boxes.Status("STOPPED", None, True)):
            self.assertTrue(ended())
        self.assertFalse(ended())
        #: a box still running that took no key keeps the old refusal
        with self.assertRaises(SystemExit) as refused:
            gpu.start(30)
        self.assertIn("took no ssh key", str(refused.exception))

    def test_a_preemption_under_a_resume_is_resumed_again_at_once(self):
        """T373: a preemption is no fault: the start retries its resume at once and succeeds"""
        state = {"kind": "nebius", "state": "stopped", "tunnel": None,
                 "box": boxes.Box(kind="nebius", id="vm-1", name="n", created=time.time() - 600).to_json()}
        gpu.write_state(state)
        real, tries = self.fake.resume, []

        def resume(box):
            tries.append(box.id)
            if len(tries) == 1:
                raise boxes.Preempted("box vm-1 did not start: STOPPED (preempted)", box)
            return real(box)

        with mock.patch.object(self.fake, "resume", resume), redirect_stderr(io.StringIO()) as said:
            self.assertEqual(gpu.start(30), 0)
        self.assertEqual(tries, ["vm-1", "vm-1"])
        self.assertIn("resuming it at once", said.getvalue())
        self.assertEqual(gpu.read_state()["state"], "running")

    def test_a_resume_refused_for_capacity_starts_a_new_box_and_ends_the_old(self):
        state = {"kind": "nebius", "state": "stopped", "tunnel": None,
                 "box": boxes.Box(kind="nebius", id="old-1", name="n", created=time.time() - 600).to_json()}
        gpu.write_state(state)

        def resume(box):
            raise boxes.Preempted("not resumed: capacity", box, capacity=True)

        with mock.patch.object(self.fake, "resume", resume), redirect_stderr(io.StringIO()):
            self.assertEqual(gpu.start(30), 0)
        self.assertIn(("start", "fsla-box", 30), self.fake.calls)
        self.assertIn(("destroy", "old-1"), self.fake.calls)
        self.assertEqual(gpu.read_state()["box"]["id"], "vm-1")

    def test_a_stopped_box_past_its_lifetime_is_never_resumed_a_new_box_starts_and_it_is_ended(self):
        # made 13 hours ago under a 12-hour cap: every step on it would be killed at its end
        state = {"kind": "nebius", "state": "stopped", "tunnel": None, "minutes": 720,
                 "box": boxes.Box(kind="nebius", id="old-1", name="n", created=time.time() - 13 * 3600).to_json()}
        gpu.write_state(state)
        with redirect_stderr(io.StringIO()) as said:
            self.assertEqual(gpu.start(30), 0)
        self.assertNotIn(("resume", "old-1"), self.fake.calls)
        self.assertIn(("start", "fsla-box", 30), self.fake.calls)
        self.assertIn(("destroy", "old-1"), self.fake.calls)
        self.assertEqual(gpu.read_state()["box"]["id"], "vm-1")
        self.assertIn("end of its lifetime", said.getvalue())

    def test_a_stopped_box_whose_life_holds_the_step_is_resumed_and_one_it_cannot_hold_is_not(self):
        made = time.time() - 11 * 3600
        state = {"minutes": 720, "box": {"created": made}}
        self.assertFalse(gpu.spent(state, 720, 1800, time.time()), "an hour left holds a half-hour step")
        self.assertTrue(gpu.spent(state, 720, 3600, time.time()), "an hour left, less the margin, holds no hour's step")
        self.assertFalse(gpu.spent({"box": {"created": made}}, 720, None, time.time()), "the start's own minutes")

    def test_a_preemption_past_its_retries_exits_the_preempted_status_not_a_fault(self):
        state = {"kind": "nebius", "state": "stopped", "tunnel": None,
                 "box": boxes.Box(kind="nebius", id="vm-1", name="n", created=time.time() - 600).to_json()}
        gpu.write_state(state)

        def resume(box):
            raise boxes.Preempted("preempted again", box)

        #: the router's action (`boxctl.run_op`) exits with the preempted status, which the placer faults nothing for
        with mock.patch.object(self.fake, "resume", resume):
            op = boxctl.run_op("nebius", [["start", "--minutes", "30"]], self.root / "box-nebius.log")
            op.thread.join(30)
        self.assertEqual(op.returncode, boxes.PREEMPTED_EXIT)
        self.assertIn(f"action {op.id} exit {boxes.PREEMPTED_EXIT}", (self.root / "box-nebius.log").read_text())
        self.assertEqual(gpu.read_state()["state"], "stopped")

    def test_a_start_on_demand_is_bounded_by_its_step_and_hold_never_its_whole_cap(self):
        settings = boxes.filled(boxes.schemas()["nebius"], self.settings(idle_secs=100,
                                                                         start_secs={"create": 200, "resume": 50}))
        #: by hand: the cap and its margin; for one step: the start of its kind (its configured seconds), the step,
        #: the hold and the guard's margin, never past the cap
        self.assertEqual(gpu.worst_minutes(self.fake, settings, 600, None), 605)
        self.assertAlmostEqual(gpu.worst_minutes(self.fake, settings, 600, 300),
                               (200 + 300 + 100 + boxes.IDLE_MARGIN_SECS) / 60)
        self.assertAlmostEqual(gpu.worst_minutes(self.fake, settings, 600, 300, resume=True),
                               (50 + 300 + 100 + boxes.IDLE_MARGIN_SECS) / 60)
        self.assertAlmostEqual(gpu.worst_minutes(self.fake, settings, 600, 300, resume=True, rebuild=True),
                               (box_nebius.START_SECS["rebuild"] + 300 + 100 + boxes.IDLE_MARGIN_SECS) / 60)
        self.assertEqual(gpu.worst_minutes(self.fake, settings, 10, 3600), 15)
        #: a 12-hour lifetime past the $1 left under the cap: a start by hand is refused, one for a short step is not
        self.spent(9.0)
        with self.assertRaises(SystemExit):
            gpu.start(720)
        self.assertEqual(gpu.start(720, for_secs=60), 0)

    def test_the_minder_writes_its_hold_to_the_box_s_own_guard(self):
        self.assertEqual(gpu.start(30), 0)
        now = int(time.time())
        busy = mock.Mock(returncode=0, stdout=f"{now - 5}\nop-1\n{now}\n", stderr="")
        replies = iter([busy])

        def ssh(settings, address, command, *rest, **kw):
            if "fsla-box/last-action" in command:
                try:
                    return next(replies)
                except StopIteration:
                    state = gpu.read_state()
                    state["state"] = "stopped"
                    gpu.write_state(state)
            return busy
        self.ssh.side_effect = ssh
        self.ssh.reset_mock()
        with mock.patch.object(gpu.time, "sleep"):
            self.assertEqual(gpu.mind(), 0)
        commands = [c.args[2] for c in self.ssh.call_args_list]
        self.assertIn(f"mkdir -p /etc/fsla-box && echo {box_nebius.IDLE_SECS} > {boxes.HOLD_FILE}", commands)

    def test_a_start_with_failed_accounting_stops_its_box_before_returning(self):
        with mock.patch.object(spend.LOG, "begin", side_effect=sqlite3.OperationalError("disk I/O error")):
            with self.assertRaisesRegex(sqlite3.OperationalError, "disk I/O error"):
                gpu.start(30, command="Abc123", pid=77)
        self.assertEqual(self.fake.calls[-1], ("stop", "vm-1"))
        self.assertEqual(gpu.read_state()["state"], "stopped")
        self.reach.assert_not_called()

    def test_a_start_names_its_command_not_a_task_and_is_logged_in_the_routers_log(self):
        self.assertEqual(gpu.start(30, command="Abc123", pid=77), 0)
        self.assertEqual((gpu.read_state()["command"], self.fake.command), ("Abc123", "Abc123"))
        self.assertEqual(self.fake.instance, "nebius")
        self.assertEqual(boxes.box_name("nebius", "20261129-101500", "Abc123"), "fsla-box-nebius-20261129-101500-abc123")
        self.assertEqual(boxes.box_name("modal", "20261129-101500"), "fsla-box-modal-20261129-101500-hand")
        found = boxlog.current(boxlog.read(), time.time())
        self.assertEqual([(b["provider"], b["box"], b["command"], b["pid"]) for b in found],
                         [("nebius", "vm-1", "Abc123", 77)])
        self.assertEqual(found[0]["state"], "busy" if found[0]["state"] != "starting" else "starting")

    def test_the_log_folds_to_the_boxes_up_with_their_idle_time_and_a_hold_asked_by_a_command(self):
        t = 1000.0
        records = [
            {"t": t, "op": "box", "event": "start", "provider": "nebius", "box": "a", "name": "n-a", "command": "c1"},
            {"t": t + 5, "op": "box", "event": "ready", "provider": "nebius", "box": "a"},
            {"t": t + 50, "op": "box", "event": "idle", "provider": "nebius", "box": "a", "since": t + 40, "hold": 60},
            {"t": t, "op": "box", "event": "start", "provider": "modal", "box": "b", "name": "n-b"},
            {"t": t + 9, "op": "box", "event": "end", "provider": "modal", "box": "b", "gone": True, "dollars": 0.1},
            {"t": t, "op": "box", "event": "start", "provider": "modal", "box": "c", "name": "n-c"},
            {"t": t + 9, "op": "box", "event": "stop", "provider": "modal", "box": "c", "dollars": 0.2},
        ]
        found = {b["box"]: b for b in boxlog.current(records, t + 100)}
        self.assertEqual(sorted(found), ["a", "c"])
        self.assertEqual((found["a"]["state"], found["a"]["idle_secs"], found["a"]["past_hold"]), ("idle", 60.0, False))
        self.assertTrue(boxlog.current(records, t + 300)[0]["past_hold"])
        self.assertEqual((found["c"]["state"], found["c"]["dollars"]), ("stopped", 0.2))

    def test_a_box_that_ended_itself_is_logged_ended_by_a_minder_whose_tunnel_closed_with_it(self):
        """T241: the sandbox's end closed its tunnel, which ended the minder before it looked for the end."""
        self.assertEqual(gpu.start(30), 0)
        self.fake.ends_idle = True
        self.fake.status = lambda box: boxes.Status("GONE", None, True)
        state = gpu.read_state()
        state["tunnel"] = None
        gpu.write_state(state)
        with mock.patch.object(gpu.time, "sleep"), mock.patch.object(gpu, "close_tunnel"), \
                mock.patch.object(gpu, "_end_session", wraps=gpu._end_session) as ended:
            self.assertEqual(gpu.mind(), 0)
        ended.assert_called_once()
        self.assertEqual(boxlog.current(boxlog.read(), time.time()), [])
        self.assertIsNone(gpu.read_state())

    def test_the_idle_time_a_box_reads_a_second_apart_is_one_idle_not_a_reset(self):
        self.assertEqual(gpu.start(30), 0)
        now = int(time.time())
        reads = iter([now - 300, now - 299, now - 300, now - 299])

        def ssh(*a, **k):
            try:
                return mock.Mock(returncode=0, stdout=f"{next(reads)}\n\n{now}\n", stderr="")
            except StopIteration:
                state = gpu.read_state()
                state["state"] = "stopped"
                gpu.write_state(state)
                return mock.Mock(returncode=0, stdout=f"{now - 300}\n\n{now}\n", stderr="")
        self.ssh.side_effect = ssh
        with mock.patch.object(gpu.time, "sleep"):
            self.assertEqual(gpu.mind(), 0)
        idle = [r for r in boxlog.read() if r["event"] == "idle"]
        self.assertEqual(len(idle), 1)

    def test_a_commands_idle_hold_replaces_the_default_the_longest_of_the_recent_asks(self):
        now = time.time()
        watch = told(placed("a", "NEBIUS_0", now - 99999, box="nebius", idle_hold=9000),
                     placed("b", "NEBIUS_0", now - 10, box="nebius", idle_hold=0),
                     placed("c", "NEBIUS_0", now - 5, box="nebius", idle_hold=600),
                     placed("d", "MODAL_1", now - 5, box="modal", idle_hold=5),
                     placed("e", "NEBIUS_0", now - 1, box="nebius"))
        self.assertEqual(watch.asked("nebius", now)[0], 600)
        self.assertIsNone(watch.asked("buildbuddy", now))
        self.assertEqual(gpu.commanded(320, None), 320)
        self.assertEqual(gpu.commanded(320, (600, now)), 600)
        self.assertEqual(gpu.commanded(320, (600, now), 400), 400)
        self.assertEqual(gpu.commanded(320, (0, now)), boxlog.ZERO_HOLD_SECS)

    def test_a_step_placed_on_the_box_and_not_yet_begun_there_is_in_flight_to_its_minder(self):
        #: T404 run A: the minder stopped the box 25 s after a step was placed on it, before the step reached it
        now = time.time()
        watch = told(placed("b", "NEBIUS_0", now - 40), placed("a", "NEBIUS_0", now - 20),
                     providers.StepEnded("b", "NEBIUS_0", "result"), placed("c", "NEBIUS_1", now - 10),
                     placed("d", "NEBIUS_0", now - boxlog.PLACED_SECS - 5))
        #: a's place is open; b's done closed it; c is another box's; d is past PLACED_SECS (its done never came)
        self.assertEqual(watch.placed("NEBIUS_0", now), 1)
        self.assertEqual(watch.placed("NEBIUS_1", now), 1)
        #: re-placed on another box: the first box's place is the re-place's, not the first's
        told(providers.StepEnded("a", "NEBIUS_0", "fault"), placed("a", "NEBIUS_1", now - 4), book=watch)
        self.assertEqual(watch.placed("NEBIUS_0", now), 0)
        self.assertEqual(watch.placed("NEBIUS_1", now), 2)

    def test_the_minder_keeps_a_box_up_while_a_step_placed_on_it_has_not_begun(self):
        self.assertEqual(gpu.start(30), 0)
        now = int(time.time())
        #: idle far past its hold, no action on the box: a step was placed on it and has not begun there
        self.ssh.return_value = mock.Mock(returncode=0, stdout=f"{now - 5000}\n\n{now}\n", stderr="")
        polls = iter([1, 1, 0])
        clock = iter(range(now, now + 10**6, 400))
        with mock.patch.object(boxlog.PlanBook, "placed", lambda self, scheduler, now=None: next(polls)), \
                mock.patch.object(gpu.time, "sleep"), mock.patch.object(gpu.time, "time", lambda: next(clock)), \
                mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.mind(), 0)
        #: stopped only at the third look, once nothing was placed on it
        self.assertIn(("stop", "vm-1"), self.fake.calls)
        self.assertEqual(next(polls, "spent"), "spent")

    def test_the_minder_keeps_a_box_up_while_a_command_that_used_it_has_planned_gpu_steps_to_come(self):
        #: the measured device run (2026-12-09): the box its steps ran on was ended by its 5-minute hold in a gap between
        #: bursts, with over 150 of the command's GPU steps still to come, and two more boxes were started for them
        self.assertEqual(gpu.start(30), 0)
        now = int(time.time())
        self.ssh.return_value = mock.Mock(returncode=0, stdout=f"{now - 5000}\n\n{now}\n", stderr="")
        looks = iter([["4e2fac59558a"], ["4e2fac59558a"], []])
        clock = iter(range(now, now + 10**6, 400))
        with mock.patch.object(boxlog.PlanBook, "pending", lambda self, scheduler, alive=None, serves=None: next(looks)), \
                mock.patch.object(boxlog.PlanBook, "placed", lambda self, scheduler, now=None: 0), \
                mock.patch.object(gpu, "hold_bound", lambda *a, **k: 10**6), \
                mock.patch.object(gpu.time, "sleep"), mock.patch.object(gpu.time, "time", lambda: next(clock)), \
                mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.mind(), 0)
        #: stopped only at the third look, once no planned step was to come
        self.assertIn(("stop", "vm-1"), self.fake.calls)
        self.assertEqual(next(looks, "spent"), "spent")
        #: the box's own guard held a lease one hold past its idle time while it was kept, then its hold again
        holds = [int(c.args[2].split("echo ")[1].split(" >")[0]) for c in self.ssh.call_args_list
                 if boxes.HOLD_FILE in c.args[2]]
        self.assertGreater(max(holds), holds[-1] + 1000)
        held = [r for r in boxlog.read() if r.get("event") == "held"]
        #: the keep's end is logged too: no command keeps it
        self.assertEqual([r["commands"] for r in held], [["4e2fac59558a"], []])
        #: `bazel --gpu boxes` says why the box is up while it is kept, and no more once it stopped
        records = boxlog.read()
        upto = next(i for i, r in enumerate(records) if r.get("event") == "held") + 1
        self.assertEqual(boxlog.current(records[:upto], time.time())[0]["held_for"], ["4e2fac59558a"])
        self.assertNotIn("held_for", boxlog.current(records, time.time())[0])

    def test_a_box_is_not_kept_for_a_step_it_cannot_serve(self):
        clocked = "sm_90a+gpu_clock_lock+gpu_exclusive"
        watch = told(providers.CommandPlanned("c1", 11, {clocked: 2, "sm_86": 2},
                                              {clocked: ["NEBIUS_0"], "sm_86": ["NEBIUS_0"]}),
                     placed("o1", "NEBIUS_0", 2, command="c1"), placed("o2", "MODAL_1", 2, command="c1"),
                     providers.PlanProgress("c1", {clocked: 2}))
        alive = {11: True}.get
        #: the clock lock its platforms declare, its own agent does not offer: the step runs on no such box
        bare = {"agent": {"offers": ["gpu_lock", "quiet_lock"]}}
        clock = {"agent": {"offers": ["gpu_lock", "quiet_lock", "lock_clock"]}}
        self.assertFalse(boxlog.box_serves(clocked, bare))
        self.assertTrue(boxlog.box_serves(clocked, clock))
        self.assertTrue(boxlog.box_serves("sm_90a", bare))
        self.assertEqual(watch.pending("NEBIUS_0", alive, serves=lambda s: boxlog.box_serves(s, bare)), [])
        self.assertEqual(watch.pending("NEBIUS_0", alive, serves=lambda s: boxlog.box_serves(s, clock)), ["c1"])
        #: a step only another provider serves keeps the box the command also used never
        self.assertEqual(watch.pending("MODAL_1", alive, serves=lambda s: boxlog.box_serves(s, clock)), [])

    def test_bazel_gpu_boxes_never_names_a_command_whose_plan_ended(self):
        #: the live case of 2026-12-10: at 11:58 the sandbox was "kept past its hold for the GPU steps still to come of
        #: command c948b38fbf86", whose plan had ended at 11:49:41 -- the display read the last `held` line alone
        rows = [{"t": 10, "op": "box", "event": "start", "provider": "modal", "box": "sb-1", "name": "n", "command": "c1"},
                {"t": 20, "op": "box", "event": "idle", "provider": "modal", "box": "sb-1", "since": 15, "hold": 600},
                {"t": 21, "op": "box", "event": "held", "provider": "modal", "box": "sb-1", "commands": ["c1", "c2"]}]
        self.assertEqual(boxlog.current(rows, 30)[0]["held_for"], ["c1", "c2"])
        ended = [*rows, {"t": 25, "op": "plan_end", "command": "c1", "released": "ended"}]
        self.assertEqual(boxlog.current(ended, 30)[0]["held_for"], ["c2"])
        gone = [*ended, {"t": 26, "op": "plan_end", "command": "c2", "released": "client_gone"}]
        self.assertNotIn("held_for", boxlog.current(gone, 30)[0])
        #: the minder's own word that the keep ended
        released = [*rows, {"t": 27, "op": "box", "event": "held", "provider": "modal", "box": "sb-1", "commands": []}]
        self.assertNotIn("held_for", boxlog.current(released, 30)[0])
        #: and the journal reads the plans' ends with its box events
        from fsla_devtools.graph import routerdb

        folder = Path(self.tmp.name) / "display"
        for r in [*ended, {"t": 28, "op": "place", "operation": "x"}]:
            r = dict(r)
            routerdb.append(folder, r.pop("op"), r, r.pop("t"))
        self.assertEqual([r["op"] for r in boxlog.read(folder)], ["box", "box", "box", "plan_end"])
        self.assertEqual(boxlog.current(boxlog.read(folder), 30)[0]["held_for"], ["c2"])

    def test_a_commands_end_ends_its_keep_at_once_and_the_box_holds_its_own_hold_from_its_last_step(self):
        #: the plan let go while the box was kept: the lease is no longer renewed, the box's own hold is written back
        #: to its guard and the log says no command keeps it
        self.assertEqual(gpu.start(30), 0)
        now = int(time.time())
        self.ssh.return_value = mock.Mock(returncode=0, stdout=f"{now - 5000}\n\n{now}\n", stderr="")
        state = gpu.read_state()
        scheduler = next(e["scheduler"] for e in router.providers(router.settings()) if e["name"] == "nebius")
        #: what the router told the box's pool -- its memory, which the minder reads; the log holds none of it, so
        #: the keep below is read from no file
        book = told(providers.CommandPlanned("c1", os.getpid(), {"sm_90a": 3}, {"sm_90a": [scheduler]}),
                    placed("o1", scheduler, now, command="c1"), providers.StepEnded("o1", scheduler, "result"))
        looks = iter(range(3))

        def sleep(_):
            #: the command ends after the minder's first look
            if next(looks) == 1:
                book.on(providers.CommandEnded("c1", "ended"))

        clock = iter(range(now, now + 10**6, 400))
        with mock.patch.object(gpu, "hold_bound", lambda *a, **k: 10**6), \
                mock.patch.object(boxpool, "book_of", lambda kind: book), \
                mock.patch.object(gpu.time, "sleep", sleep), mock.patch.object(gpu.time, "time", lambda: next(clock)), \
                mock.patch.object(gpu, "close_tunnel"):
            self.assertEqual(gpu.mind(), 0)
        self.assertTrue(state)
        held = [r["commands"] for r in boxlog.read() if r.get("event") == "held"]
        self.assertEqual(held, [["c1"], []])
        holds = [int(c.args[2].split("echo ")[1].split(" >")[0]) for c in self.ssh.call_args_list
                 if boxes.HOLD_FILE in c.args[2]]
        self.assertGreater(holds[-2], holds[-1] + 1000)
        self.assertIn(("stop", "vm-1"), self.fake.calls)
        self.assertNotIn("held_for", boxlog.current(boxlog.read(), time.time())[0])

    def test_a_command_that_never_used_the_box_or_whose_plan_is_done_keeps_nothing(self):
        watch = told(providers.CommandPlanned("c1", 11, {"sm_90a": 3, "sm_86": 2},
                                              {"sm_90a": ["NEBIUS_0", "MODAL_1"], "sm_86": []}),
                     placed("o1", "NEBIUS_0", 2, command="c1"), placed("o2", "BUILDBUDDY", 2, command="c1", cpu=True),
                     providers.CommandPlanned("c2", 12, {"sm_90a": 1}, {"sm_90a": ["NEBIUS_0"]}))
        alive = {11: True, 12: True}
        #: c2 never placed a GPU step on the box; c1's CPU step went elsewhere
        self.assertEqual(watch.pending("NEBIUS_0", alive.get), ["c1"])
        self.assertEqual(watch.pending("MODAL_1", alive.get), [])
        told(providers.PlanProgress("c1", {"sm_86": 2}), book=watch)
        #: what is left needs no box this executor serves
        self.assertEqual(watch.pending("NEBIUS_0", alive.get), [])
        told(providers.PlanProgress("c1", {"sm_90a": 1}), book=watch)
        self.assertEqual(watch.pending("NEBIUS_0", alive.get), ["c1"])
        alive[11] = False
        self.assertEqual(watch.pending("NEBIUS_0", alive.get), [])
        alive[11] = True
        told(providers.CommandEnded("c1", "ended"), book=watch)
        self.assertEqual(watch.pending("NEBIUS_0", alive.get), [])

    def test_a_start_past_the_cap_rents_nothing(self):
        self.spent(9.0)
        with self.assertRaises(SystemExit) as refused:
            gpu.start(60)
        self.assertIn("raised by hand", str(refused.exception))
        self.assertEqual(self.fake.calls, [])
        #: no report, or none that answered: nothing is rented either
        spend.REPORTS.clear()
        with self.assertRaises(SystemExit) as refused:
            gpu.start(60)
        self.assertIn("not been read", str(refused.exception))
        self.assertEqual(self.fake.calls, [])

    def test_an_unprepared_image_stops_before_the_tunnel(self):
        #: a box of no recipe, or of an earlier one, holds no digest of this one
        self.ssh.side_effect = lambda s, a, command, *rest, **kw: mock.Mock(
            returncode=1 if command.startswith("test \"$(cat /etc/fsla-box/recipe") else 0, stdout="", stderr="")
        self.assertEqual(gpu.start(30), 3)
        self.open_tunnel.assert_not_called()
        #: prepared, the next start takes the same box, never a second one
        self.ssh.side_effect = None
        self.assertEqual(gpu.start(30), 0)
        self.assertEqual([c for c in self.fake.calls if c[0] == "start"], [("start", "fsla-box", 30)])
        self.assertTrue(gpu.up())

    def test_a_start_stopped_at_an_unprepared_image_owes_its_warm_up_to_the_start_after_prepare(self):
        from fsla_devtools.graph import warmup

        folder = warmup.folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ws.json").write_text(json.dumps({"workspace": "/ws", "locks": "x", "archives": [
            {"sha256": "ab" * 32, "urls": ["https://x/a.whl"], "kind": "zip", "name": "a"}]}))
        reply = json.dumps({"archives": 1, "skipped": 0, "fetched": 1, "failed": 0, "fetched_bytes": 5})
        prepared = [False]

        def ssh(settings, address, command, *rest, **kw):
            if command.startswith("test \"$(cat /etc/fsla-box/recipe"):
                return mock.Mock(returncode=0 if prepared[0] else 1, stdout="", stderr="")
            return mock.Mock(returncode=0, stdout=reply + "\n" if command == "bash -s" else "", stderr="")

        self.ssh.side_effect = ssh
        self.assertEqual(gpu.start(30), 3)
        self.assertNotIn("bash -s", [c.args[2] for c in self.ssh.call_args_list])
        prepared[0] = True
        self.assertEqual(gpu.start(30), 0)
        commands = [c.args[2] for c in self.ssh.call_args_list]
        #: the box is the same one (no second start), and its store is warmed before its worker
        self.assertEqual([c for c in self.fake.calls if c[0] == "start"], [("start", "fsla-box", 30)])
        self.assertLess(commands.index("bash -s"), next(i for i, c in enumerate(commands) if gpu.BOX_CONFIG in c))
        self.assertNotIn("warm_owed", gpu.read_state())

    def test_a_failed_worker_start_says_the_exit_code_the_step_and_both_streams(self):
        #: T429: an empty stderr made "the worker did not start on the box: " all it said
        said = gpu._worker_failed(mock.Mock(returncode=1, stdout="", stderr=""))
        self.assertIn("ssh exit 1", said)
        self.assertIn("stderr: (empty); stdout: (empty)", said)
        said = gpu._worker_failed(mock.Mock(returncode=255, stdout="out", stderr="x" * 900))
        self.assertIn("ssh exit 255 at the ssh connection", said)
        self.assertIn("stdout: out", said)
        self.assertLess(len(said), 1100)
        self.assertIn("key place", gpu._worker_failed(mock.Mock(returncode=9, stdout=None, stderr="no tmpfs")))

    def test_a_worker_that_does_not_start_leaves_no_tunnel_so_the_box_is_never_warm(self):
        #: 2026-11-29, live: a start whose worker failed left its tunnel open, and the router counted the box warm
        tunnel = subprocess.Popen(["sleep", "60"])
        self.addCleanup(tunnel.kill)
        self.open_tunnel.return_value = [tunnel.pid]
        with mock.patch.object(gpu, "_worker_up", side_effect=SystemExit("the worker did not start on the box")), \
                self.assertRaises(SystemExit):
            gpu.start(30)
        self.assertEqual(tunnel.wait(timeout=10), -15)
        self.assertIsNone(gpu.read_state()["tunnel"])
        self.assertFalse(gpu.up())


#: what a tunnel's ssh says as it closes, by the cause a fake ssh is given (`Tunnels.opened`); "" says nothing
SAID = {"kex": b"kex_exchange_identification: read: Connection reset by peer\n",
        "closed": b"kex_exchange_identification: Connection closed by remote host\n", "": b""}


class Tunnels(unittest.TestCase):
    """The tunnels a start opens: one sshd closed at once is opened again (sshd's MaxStartups drops connections that
    arrive together: 2026-11-29, 2 of 16 to a Modal sandbox), and a box whose sshd does not answer its key exchange yet
    is waited for within the start's budget (a B200 start, 2026-12-17: every tunnel's key exchange reset)."""

    def opened(self, closes: dict[int, list[str]], budget: float | None = None):
        """`closes`: the box ports whose ssh exits at once, the cause it says each time (`SAID`), in order. Returns the
        pids, each port's opens and the fake clock's time of each open."""
        opens: list[int] = []
        times: list[float] = []
        clock = [1000.0]

        class Ssh:
            count = 0

            def __init__(self, argv, **kw):
                port = int(argv[argv.index("-R") + 1].split(":")[0])
                opens.append(port)
                times.append(clock[0])
                Ssh.count += 1
                self.pid = 10_000 + Ssh.count
                causes = closes.get(port, [])
                n = opens.count(port)
                closing = n <= len(causes)
                self.code = 255 if closing else None
                self.stderr = io.BytesIO(SAID[causes[n - 1]] if closing else b"")

            def poll(self):
                return self.code

            @property
            def returncode(self):
                return self.code

            def terminate(self):
                self.code = -15

        def sleep(secs):
            clock[0] += secs

        entry = {"worker_port": 50961}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gpu, "log_dir", return_value=Path(tmp)), \
                mock.patch.object(gpu.subprocess, "Popen", Ssh), mock.patch.object(gpu.time, "sleep", sleep), \
                mock.patch.object(gpu.time, "monotonic", lambda: clock[0]), redirect_stderr(io.StringIO()):
            pids = gpu.open_tunnel({"ssh_key": "/k"}, "203.0.113.9:2222", entry, "modal", budget=budget)
            self.log = (Path(tmp) / "tunnel-modal.log").read_text() if (Path(tmp) / "tunnel-modal.log").exists() else ""
            return pids, opens, [t - 1000.0 for t in times]

    def test_a_tunnel_closed_at_once_is_opened_again(self):
        pids, opens, _ = self.opened({gpu.TUNNEL_PORT_BASE + 3: [""], gpu.TUNNEL_PORT_BASE + 7: ["", ""]})
        self.assertEqual(len(pids), gpu.TUNNELS)
        self.assertEqual(opens.count(gpu.TUNNEL_PORT_BASE + 3), 2)
        self.assertEqual(opens.count(gpu.TUNNEL_PORT_BASE + 7), 3)
        self.assertEqual(opens.count(50961), 1)

    def test_a_tunnel_that_keeps_closing_for_no_cause_a_wait_cures_fails_the_start(self):
        with self.assertRaises(SystemExit) as raised:
            self.opened({gpu.TUNNEL_PORT_BASE + 1: [""] * gpu.TUNNEL_TRIES})
        self.assertIn(f"1 of the {gpu.TUNNELS} tunnels", str(raised.exception))
        self.assertIn(f"box port {gpu.TUNNEL_PORT_BASE + 1}: its ssh closed", str(raised.exception))

    def test_a_box_whose_sshd_does_not_answer_yet_is_waited_for_within_the_budget(self):
        #: every tunnel's key exchange reset or closed ten times -- far past `TUNNEL_TRIES` -- then answered: the tunnels
        #: open, each try after a growing pause, and the opens never more than a wave at once
        ports = gpu.tunnel_ports({"worker_port": 50961})
        pids, opens, times = self.opened({p: ["kex", "closed"] * 5 for p in ports}, budget=200)
        self.assertEqual(len(pids), gpu.TUNNELS)
        self.assertEqual({opens.count(p) for p in ports}, {11})
        self.assertTrue(all(times.count(t) <= gpu.TUNNEL_WAVE for t in times))
        self.assertEqual(times[:gpu.TUNNEL_WAVE], [0.0] * gpu.TUNNEL_WAVE)
        self.assertGreaterEqual(times[gpu.TUNNEL_WAVE], gpu.TUNNEL_WAVE_SECS)
        #: the pauses between one tunnel's tries double to their cap, so ten closes are under two minutes
        first = [t for p, t in zip(opens, times, strict=True) if p == ports[0]]
        gaps = [b - a for a, b in zip(first, first[1:], strict=False)]
        self.assertGreaterEqual(gaps[1], gaps[0])
        self.assertLessEqual(max(gaps), gpu.TUNNEL_BACKOFF_SECS[1] + gpu.TUNNEL_WAVE_SECS + 0.5)
        self.assertLess(times[-1], 120)
        #: what each ssh said is in the tunnels' log, under its box port
        self.assertIn(f"{ports[0]}: kex_exchange_identification: read: Connection reset by peer", self.log)

    def test_an_sshd_that_never_answers_fails_at_the_budget_and_says_so(self):
        ports = gpu.tunnel_ports({"worker_port": 50961})
        with self.assertRaises(SystemExit) as raised:
            self.opened({ports[2]: ["kex"] * 1000}, budget=60)
        said = str(raised.exception)
        self.assertIn("not open after 60 s", said)
        self.assertIn(f"box port {ports[2]}: the box's sshd did not answer its key exchange", said)
        self.assertIn("Connection reset by peer", said)


#: A FAKE SSH for the tunnels' real processes: a local forward (`-L 127.0.0.1:P:...`) binds P as ssh does, failing with
#: ssh's own words where P is held; the rest sleep, as an open tunnel does
FAKE_SSH = """\
import socket, sys, time
argv = sys.argv[1:]
if "-L" in argv:
    port = int(argv[argv.index("-L") + 1].split(":")[1])
    held = socket.socket()
    try:
        held.bind(("127.0.0.1", port))
        held.listen()
    except OSError:
        sys.stderr.write(f"bind [127.0.0.1]:{port}: Address already in use\\n"
                         f"channel_setup_fwd_listener_tcpip: cannot listen to port: {port}\\n"
                         "Could not request local forwarding.\\n")
        sys.exit(255)
time.sleep(600)
"""


class TunnelPorts(unittest.TestCase):
    """THIS MACHINE'S PORT A TUNNEL BINDS (a B200 start, 2026-12-17: `bind [127.0.0.1]:50084: Address already in use`
    four times, and the start failed): an earlier tunnel of ours holding it is ended, and any other holder is waited out
    within the budget, then named. Real processes: a fake ssh on PATH (`FAKE_SSH`)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "bin").mkdir()
        (root / "bin" / "ssh").write_text(f"#!{sys.executable} -I\n{FAKE_SSH}")
        (root / "bin" / "ssh").chmod(0o755)
        self.fake = str(root / "bin" / "ssh")
        #: an earlier tunnel's ssh as this machine sees it: a process whose program is named ssh (the interpreter by a
        #: link of that name, running the fake)
        (root / "earlier").mkdir()
        (root / "earlier" / "ssh").symlink_to(sys.executable)
        self.earlier = [str(root / "earlier" / "ssh"), "-I", self.fake]
        for name, new in (("TUNNELS", 2), ("TUNNEL_SETTLE_SECS", 0.5), ("TUNNEL_BACKOFF_SECS", (0.2, 0.4)),
                          ("log_dir", lambda: root)):
            patcher = mock.patch.object(gpu, name, new)
            patcher.start()
            self.addCleanup(patcher.stop)
        path = mock.patch.dict(os.environ, {"PATH": f"{root / 'bin'}:{os.environ['PATH']}"})
        path.start()
        self.addCleanup(path.stop)
        with socket_free() as (self.worker_port, self.own_port):
            pass
        self.entry = {"worker_port": self.worker_port, "own_port": self.own_port}

    def open(self, budget: float) -> list[int]:
        with redirect_stderr(io.StringIO()) as said:
            try:
                pids = gpu.open_tunnel({"ssh_key": "/k"}, "203.0.113.9", self.entry, "nebius-b200", budget=budget)
            finally:
                self.said = said.getvalue()
        for pid in pids:
            self.addCleanup(gpu.end_process, pid)
        return pids

    def test_an_earlier_tunnel_of_ours_holding_the_port_is_ended_and_the_tunnel_binds_it(self):
        #: an earlier box's tunnel (another address) left running, holding this machine's end of the box's own disk
        stale = subprocess.Popen([*self.earlier, *gpu.tunnel_argv({"ssh_key": "/k"}, "198.51.100.7", self.worker_port,
                                                                  None, self.own_port)[1:]],
                                 stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(stale.kill)
        deadline = time.time() + 10
        while router.holder(self.own_port)[1] != stale.pid and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(router.holder(self.own_port), (True, stale.pid))
        self.assertEqual(gpu.tunnels_to(self.worker_port, self.own_port), [stale.pid])
        pids = self.open(budget=20)
        self.assertEqual(len(pids), 2)
        self.assertIsNotNone(stale.poll())
        self.assertIn(f"pid {stale.pid}", self.said)
        self.assertEqual(router.holder(self.own_port)[1], pids[0])

    def test_a_port_another_process_holds_is_waited_out_never_ended(self):
        #: a socket of this test's own process -- a connection's own end, or any process not a tunnel -- holds the port,
        #: then lets it go: the tunnel binds it once it is free, and the holder is never signalled
        held = socket.socket()
        held.bind(("127.0.0.1", self.own_port))
        held.listen()
        threading.Timer(1.5, held.close).start()
        pids = self.open(budget=20)
        self.assertEqual(router.holder(self.own_port)[1], pids[0])
        log = (Path(self.tmp.name) / "tunnel-nebius-b200.log").read_text()
        self.assertIn(f"bind [127.0.0.1]:{self.own_port}: Address already in use", log)

    def test_a_port_held_past_the_budget_fails_the_start_naming_its_holder(self):
        held = socket.socket()
        held.bind(("127.0.0.1", self.own_port))
        held.listen()
        self.addCleanup(held.close)
        with self.assertRaises(SystemExit) as raised:
            self.open(budget=2)
        said = str(raised.exception)
        self.assertIn("this machine's port of the box's own disk was held, by pid", said)
        self.assertIn(f"pid {os.getpid()}", said)
        self.assertIn("Could not request local forwarding", said)
        #: the tunnels that did open are closed again: a failed start leaves no tunnel
        deadline = time.time() + 10
        while self.running_fakes() and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(self.running_fakes(), [])

    def running_fakes(self) -> list[int]:
        """The fake ssh processes forwarding this test's worker port, still running (not a zombie)."""
        found = []
        for proc in Path("/proc").glob("[0-9]*"):
            try:
                words = (proc / "cmdline").read_bytes().split(b"\0")
                zombie = (proc / "stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
            except (OSError, IndexError):
                continue
            if self.fake.encode() in words and any(w.endswith(f":127.0.0.1:{self.worker_port}".encode())
                                                   for w in words) and not zombie:
                found.append(int(proc.name))
        return found


class socket_free:
    """Two ports free on 127.0.0.1 now (each bound to port 0 and let go)."""

    def __enter__(self):
        self.held = [socket.socket(), socket.socket()]
        for s in self.held:
            s.bind(("127.0.0.1", 0))
        return tuple(s.getsockname()[1] for s in self.held)

    def __exit__(self, *_):
        for s in self.held:
            s.close()


#: the provider's CLI, faked: its replies read from a script directory's state, every call appended to calls.txt
def redirect_out():
    from contextlib import ExitStack, redirect_stderr, redirect_stdout

    stack = ExitStack()
    stack.enter_context(redirect_stdout(io.StringIO()))
    stack.enter_context(redirect_stderr(io.StringIO()))
    return stack


if __name__ == "__main__":
    unittest.main()


class Spend(unittest.TestCase):
    """THE SPEND (fsla_devtools.graph.spend): the provider's report of its spend ever and the router's session log for
    what the report does not hold yet, held to the cap; the log held to the listing, each fix said."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.now = [1_800_000_000.0]
        self.log = spend.SessionLog(Path(self.tmp.name), now=lambda: self.now[0])
        logged = mock.patch.object(spend, "LOG", self.log)
        logged.start()
        self.addCleanup(logged.stop)
        self.addCleanup(spend.REPORTS.clear)
        self.addCleanup(spend.FAILED.clear)
        self.settings = {"spend_cap_usd": 50.0, "report_lag_secs": 900}

    def report(self, dollars, as_of, read_at):
        spend.REPORTS["modal"] = spend.Report(dollars, as_of, "a report", read_at=read_at)

    def test_transition_retries_busy_once_and_preserves_the_previous_session_on_failure(self):
        args = ("nebius", "nebius", "vm-1", "name")
        self.log.begin(*args, "stopped", 1.0, "rate")
        original = self.log._open
        busy = sqlite3.OperationalError("database is locked")
        with mock.patch.object(self.log, "_open", side_effect=busy) as failed:
            with self.assertRaises(sqlite3.OperationalError):
                self.log.begin(*args, "running", 2.0, "rate")
            self.assertEqual(failed.call_count, 2)
        self.assertEqual(spend.SessionLog(self.log.folder)._db().execute(
            "SELECT kind FROM sessions WHERE ended IS NULL").fetchone()[0], "stopped")
        with mock.patch.object(self.log, "_open", side_effect=[busy, mock.DEFAULT], wraps=original):
            self.assertTrue(self.log.begin(*args, "running", 2.0, "rate"))
        self.assertEqual(len(self.log.closed), 1)
        self.assertEqual(self.log.open["vm-1"]["kind"], "running")

    def test_controller_can_record_the_resume_before_the_starter(self):
        args = ("nebius", "nebius", "vm-1", "name")
        self.log.begin(*args, "stopped", 1.0, "rate")
        peer = spend.SessionLog(self.log.folder, now=lambda: self.now[0])
        self.assertTrue(peer.begin(*args, "running", 2.0, "rate"))
        self.assertFalse(self.log.begin(*args, "running", 2.0, "rate"))
        self.assertEqual(self.log.open["vm-1"], peer.open["vm-1"])

    def test_a_session_is_a_row_closed_once_and_a_box_has_one_open_session(self):
        from fsla_devtools.graph import routerdb

        self.log.begin("modal", "modal", "sb-1", "a", "running", 3.6, "a rate")
        self.now[0] += 60
        self.log.end("sb-1", "destroyed")
        db = routerdb.shared(Path(self.tmp.name))
        row = db.execute("SELECT * FROM sessions").fetchone()
        self.assertEqual((row["box"], row["kind"], row["ended"] - row["start"], row["why"]), ("sb-1", "running", 60.0,
                                                                                            "destroyed"))
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("UPDATE sessions SET ended = ended + 1, why = 'again' WHERE id = ?", (row["id"],))
        self.log.begin("modal", "modal", "sb-2", "b", "running", 3.6, "a rate")
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("INSERT INTO sessions (provider, instance, box, kind, start, dph) "
                       "VALUES ('modal', 'modal', 'sb-2', 'running', 0, 1)")

    def test_the_json_session_log_is_read_once_into_the_table_and_left_as_a_file(self):
        folder = Path(self.tmp.name) / "old"
        folder.mkdir()
        t0 = self.now[0]
        lines = [{"t": t0, "op": "open", "provider": "modal", "instance": "modal", "box": "sb-1", "name": "a",
                  "kind": "running", "start": t0, "dph": 3.6, "dph_source": "a rate"},
                 {"t": t0 + 3600, "op": "close", "box": "sb-1", "kind": "running", "end": t0 + 3600, "why": "gone",
                  "corrected": "its box is no longer listed"},
                 {"t": t0 + 3600, "op": "open", "provider": "modal", "instance": "modal", "box": "sb-2", "name": "b",
                  "kind": "running", "start": t0 + 3600, "dph": 3.6, "dph_source": "a rate"}]
        (folder / "sessions.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
        log = spend.SessionLog(folder, now=lambda: t0 + 7200)
        #: an hour closed and an hour open, $3.60 each
        self.assertAlmostEqual(log.unreported("modal", t0), 7.2, places=3)
        self.assertEqual((list(log.open), [s["box"] for s in log.closed]), (["sb-2"], ["sb-1"]))
        self.assertTrue((folder / "sessions.jsonl.imported").exists() and not (folder / "sessions.jsonl").exists())
        self.assertEqual([f["corrected"] for f in spend.corrections(0.0, folder)], ["its box is no longer listed"])
        again = spend.SessionLog(folder, now=lambda: t0 + 7200)
        self.assertAlmostEqual(again.unreported("modal", t0), 7.2, places=3)

    def test_each_report_read_is_a_row_and_a_process_with_none_counts_the_spend_from_it(self):
        class Provider:
            report_scope = ""

            def reported(self):
                return spend.Report(12.0, self.at, "a report")

        provider = Provider()
        provider.at = self.now[0]
        spend.read("modal", provider, self.now[0])
        spend.REPORTS.clear()
        self.assertIsNone(spend.spent("modal", self.settings, self.now[0])[0])
        self.assertEqual(spend.load_reports(Path(self.tmp.name)), ["modal"])
        self.assertEqual(spend.spent("modal", self.settings, self.now[0])[0], 12.0)

    def test_a_session_opened_with_no_price_read_of_its_own_takes_the_price_the_pool_last_read(self):
        class Provider:
            price_read = None

            def cost(self, running_minutes, minutes):
                return 4.0 * running_minutes / 60 if running_minutes else 0.02 * minutes / 60

        read = boxes.Price(3.335, "Nebius's spot price", 1.0)
        with mock.patch.dict(spend.PRICES, clear=True):
            self.assertEqual(spend.rates(Provider(), "nebius")[0::2], (4.0, "its settings' rates (no price read)"))
            spend.note_price("nebius", boxes.Price(4.02, "estimate: the cap", 2.0))
            self.assertEqual(spend.rates(Provider(), "nebius")[0], 4.0)
            seen = Provider()
            seen.price_read = read
            spend.rates(seen, "nebius")
            running, stopped, source = spend.rates(Provider(), "nebius")
            self.assertEqual((running, stopped), (3.335, 0.02))
            self.assertIn("Nebius's spot price", source)
            self.assertEqual(spend.rates(Provider(), "modal")[0], 4.0)

    def test_the_spend_is_the_report_and_the_sessions_since_its_read_less_its_lag(self):
        t0 = self.now[0]
        self.log.begin("modal", "modal", "sb-1", "a", "running", 3.6, "a rate")
        self.now[0] = t0 + 3600
        self.log.end("sb-1", "destroyed")
        #: read an hour after the session ended, its end the read: the lag's 15 minutes before the read are counted again
        self.report(40.0, t0 + 7200, t0 + 7200)
        self.assertEqual(spend.spent("modal", self.settings, t0 + 7200)[0], 40.0)
        self.report(40.0, t0 + 3000, t0 + 3000)
        total, how = spend.spent("modal", self.settings, t0 + 7200)
        #: since 2100 s: the session's last 1500 s at $3.60 an hour
        self.assertEqual(total, 41.5)
        self.assertIn("$1.50 of sessions since", how)
        self.assertEqual(spend.left("modal", self.settings, t0 + 7200)[0], 8.5)
        with self.assertRaisesRegex(SystemExit, r"this box up to \$9.00, \$8.50 left"):
            spend.refuse("modal", self.settings, 9.0, t0 + 7200)
        spend.refuse("modal", self.settings, 8.0, t0 + 7200)

    def test_an_accounts_spend_is_each_projects_report_once_and_every_pools_sessions(self):
        #: two Nebius pools of one account in two projects, and a third pool of the account in the first project
        self.addCleanup(spend.MEMBERS.clear)
        spend.MEMBERS["nebius"] = {"nebius", "nebius-b200", "nebius-h100b"}
        t0 = self.now[0]
        spend.REPORTS["nebius"] = spend.Report(30.0, t0, "a report", read_at=t0, scope="project 1")
        spend.REPORTS["nebius-h100b"] = spend.Report(30.0, t0, "a report", read_at=t0, scope="project 1")
        b200 = {**self.settings, "account": "nebius"}
        with self.subTest("a pool's report not yet read counts nothing"):
            self.assertIsNone(spend.spent("nebius-b200", b200, t0)[0])
            self.assertIn("the account's pool nebius-b200", spend.spent("nebius", b200, t0)[1])
        spend.REPORTS["nebius-b200"] = spend.Report(12.0, t0, "a report", read_at=t0, scope="project 2")
        self.log.begin("nebius-b200", "nebius-b200", "vm-1", "a", "running", 3.6, "a rate")
        self.now[0] = t0 + 1000
        total, how = spend.spent("nebius-b200", b200, t0 + 1000)
        #: project 1 once ($30), project 2 ($12), and the B200 pool's session since its report: 1000 s at $3.60
        self.assertEqual(total, 43.0)
        self.assertIn("project 2", how)
        self.assertEqual(spend.left("nebius", b200, t0 + 1000)[0], 7.0)

    def test_a_report_that_fails_keeps_the_last_that_answered_and_none_refuses(self):
        class Provider:
            def __init__(self, dollars):
                self.dollars = dollars

            def reported(self):
                return boxes.Reported(self.dollars, 1.0, "a report", "" if self.dollars is not None else "no contract")

        self.assertIsNone(spend.left("modal", self.settings)[0])
        spend.read("modal", Provider(None))
        self.assertIn("did not answer (a report: no contract)", spend.left("modal", self.settings)[1])
        spend.read("modal", Provider(12.0))
        spend.read("modal", Provider(None))
        self.assertEqual(spend.REPORTS["modal"].dollars, 12.0)
        self.assertIn("names no spend_cap_usd", spend.left("modal", {"report_lag_secs": 900})[1])

    def test_the_log_is_held_to_the_listing_and_each_fix_is_said(self):
        gone = {"sb-gone"}
        self.log.begin("modal", "modal", "sb-gone", "a", "running", 2.0, "a rate")
        self.log.begin("nebius", "nebius", "vm-1", "b", "running", 2.5, "a rate")
        hold = {"confirm_gone": lambda box, name: box in gone, "rate": lambda: (2.5, 0.02, "a rate"),
                "instance_of": lambda item: "nebius-2"}
        said = self.log.hold("modal", [], **hold)
        self.assertEqual(len(said), 1)
        self.assertNotIn("sb-gone", self.log.open)
        #: a running session whose box lists STOPPED: closed, a stopped one opened at its disk's rate
        said = self.log.hold("nebius", [{"id": "vm-1", "state": "STOPPED"}, {"id": "vm-2", "state": "RUNNING"},
                                        {"id": "vm-3", "state": "CREATING"}], **hold)
        self.assertEqual(len(said), 2)
        self.assertEqual((self.log.open["vm-1"]["kind"], self.log.open["vm-1"]["dph"]), ("stopped", 0.02))
        #: a box of this router listed with no open session gets one, its instance from its label; a box CREATING none
        self.assertEqual((self.log.open["vm-2"]["kind"], self.log.open["vm-2"]["instance"]), ("running", "nebius-2"))
        self.assertNotIn("vm-3", self.log.open)
        fixes = spend.corrections(0.0, self.log.folder)
        self.assertEqual(len(fixes), 4)
        self.assertTrue(all(f["corrected"] for f in fixes))
        #: held again, nothing more to fix
        self.assertEqual(self.log.hold("nebius", [{"id": "vm-1", "state": "STOPPED"}, {"id": "vm-2", "state": "RUNNING"}],
                                       **hold), [])

    def test_the_log_is_read_back_and_the_boot_compacts_what_ended_long_ago(self):
        t0 = self.now[0]
        self.log.begin("modal", "modal", "old", "a", "running", 1.0, "a rate")
        self.log.end("old", "destroyed")
        self.log.begin("modal", "modal", "open", "b", "running", 1.0, "a rate")
        self.now[0] = t0 + spend.KEEP_SECS + 60
        again = spend.SessionLog(self.log.folder, now=lambda: self.now[0])
        again.unreported("modal", t0)
        self.assertEqual((list(again.open), [s["box"] for s in again.closed]), (["open"], ["old"]))
        self.assertEqual(again.compact(), 1)
        third = spend.SessionLog(self.log.folder, now=lambda: self.now[0])
        #: the open session keeps counting from its start
        self.assertAlmostEqual(third.unreported("modal", t0), (spend.KEEP_SECS + 60) / 3600, places=3)
        self.assertEqual((list(third.open), third.closed), (["open"], []))

    def test_the_controller_reads_each_provider_s_report_when_its_secs_have_passed(self):
        class Provider:
            reads = 0

            def reported(self):
                Provider.reads += 1
                return boxes.Reported(3.0, 1.0, "a report")

        controller = boxctl.Controller(kinds=["modal"], now=lambda: self.now[0])
        controller.cache["modal"] = ({"report_secs": 900}, Provider())
        self.assertEqual(len(controller.report()), 1)
        self.now[0] += 600
        self.assertEqual(controller.report(), [])
        self.now[0] += 400
        self.assertEqual(len(controller.report()), 1)
        self.assertEqual((Provider.reads, spend.REPORTS["modal"].dollars), (2, 3.0))


#: the release function as the module defines it (the class's setup replaces it for the others)
REAL_COLD_RELEASE = boxpool.cold_release


class ColdStarts(unittest.TestCase):
    """THE COLD STARTS (fsla_devtools.graph.boxpool): a row a start, its first step filled from the step's own worker
    start, a start priced by the median of its kind's last five complete rows under the present release, its configured
    seconds under three; a start that reached no first step, or failed, never priced."""

    def setUp(self):
        from fsla_devtools.graph import routerdb

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for patch in (mock.patch.object(router, "state_dir", return_value=Path(self.tmp.name)),
                      mock.patch.object(boxpool, "cold_release", return_value="1.9.0-fsla.12"),
                      mock.patch.dict(boxpool.COLD, clear=True)):
            patch.start()
            self.addCleanup(patch.stop)
        self.db = routerdb.shared(Path(self.tmp.name))
        self.entry = {"kind": "nebius", "settings": {"start_secs": {"create": 300, "resume": 120}}}

    def start(self, at, wait, box="vm", kind="create", instance="nebius", first=True):
        row = boxpool.cold_begin("nebius", instance, kind, at)
        boxpool.cold_mark(row, box=box, billing_began=at + 10)
        boxpool.cold_mark(row, ready=at + wait - 5, outcome="up")
        if first:
            boxpool.cold_first_step(instance, at + wait)
        return row

    def estimate(self, state=None):
        with mock.patch.object(gpu, "rebuild_owed", return_value=False):
            return boxpool.BoxPool.start_estimate(self.entry, state)

    def test_a_kind_with_three_complete_starts_is_priced_by_their_median_and_another_kind_by_its_setting(self):
        self.start(0, 100)
        self.start(1000, 200)
        self.assertEqual(self.estimate(), (300.0, 300.0, "create"))
        self.start(2000, 150)
        self.assertEqual(self.estimate(), (150.0, 140.0, "create"))
        self.assertEqual(self.estimate({"state": "stopped"}), (120.0, 120.0, "resume"))

    def test_the_last_five_complete_starts_of_the_present_release_alone_are_counted(self):
        with mock.patch.object(boxpool, "cold_release", return_value="1.9.0-fsla.11"):
            for i in range(3):
                self.start(i * 1000, 900)
        boxpool.cold_load()
        self.assertEqual(self.estimate()[0], 300.0)
        for i, wait in enumerate((5000, 5000, 100, 110, 120, 130, 140)):
            self.start(10_000 + i * 1000, wait)
        self.assertEqual(self.estimate()[0], 120.0)

    def test_a_new_image_recipe_is_a_new_population_of_starts(self):
        with mock.patch.object(boxpool, "cold_release", return_value="1.9.0-fsla.12+aaaa"):
            for i in range(3):
                self.start(i * 1000, 900)
        boxpool.cold_load()
        self.assertEqual(self.estimate()[0], 300.0)
        with mock.patch.object(boxpool, "_recipe", return_value="bbbb"), \
                mock.patch("fsla_devtools.pinned.read_pin", return_value={"version": "1.9.0-fsla.12"}):
            self.assertEqual(REAL_COLD_RELEASE("nebius"), "1.9.0-fsla.12+bbbb")
        with mock.patch.object(boxpool, "_recipe", return_value=""), \
                mock.patch("fsla_devtools.pinned.read_pin", return_value={"version": "1.9.0-fsla.12"}):
            self.assertEqual(REAL_COLD_RELEASE("nebius"), "1.9.0-fsla.12")

    def test_a_start_that_failed_or_whose_box_ended_before_a_step_is_never_priced(self):
        failed = boxpool.cold_begin("nebius", "nebius", "create", 0)
        boxpool.cold_finish(failed, "failed: no capacity")
        boxpool.cold_first_step("nebius", 50)
        self.start(1000, 100, box="vm-a", first=False)
        boxpool.cold_ended("vm-a")
        #: a step that ends later on another start's box fills that start, never the ended one
        boxpool.cold_first_step("nebius", 1200)
        rows = self.db.execute("SELECT outcome, first_step FROM cold_starts ORDER BY id").fetchall()
        self.assertEqual([tuple(r) for r in rows], [("failed: no capacity", None), ("ended before a step", None)])
        self.assertEqual(boxpool.cold_load(), {})

    def test_the_earliest_worker_start_after_the_worker_was_ready_is_the_first_step(self):
        row = self.start(0, 100, first=False)
        boxpool.cold_first_step("nebius", 90)
        boxpool.cold_first_step("nebius", 130)
        boxpool.cold_first_step("nebius", 99)
        boxpool.cold_first_step("nebius", 120)
        self.assertEqual(self.db.execute("SELECT first_step FROM cold_starts WHERE id = ?", (row,)).fetchone()[0], 99)

    def test_the_poll_s_corrections_write_no_start(self):
        from fsla_devtools.graph import routerdb

        class Provider:
            ends_at_cap = True

            def listing(self):
                return []

            def status(self, box):
                return boxes.Status("GONE", None, True)

            def cost(self, running, minutes):
                return 0.0

        #: a box the log has up and the listing lacks: the poll records its end, and no start's row
        routerdb.append(Path(self.tmp.name), "box", {"event": "start", "provider": "modal", "box": "lost", "name": "n",
                                                     "minutes": 70}, time.time() - 600)
        c = boxctl.Controller(kinds=["modal"])
        with mock.patch.object(boxlog, "folder", return_value=Path(self.tmp.name)), \
                mock.patch.object(gpu, "read_state", return_value=None), \
                mock.patch.object(boxctl.Controller, "names", return_value=["modal"]), redirect_out():
            c.cache["modal"] = ({}, Provider())
            self.assertEqual([e["by"] for e in c.poll()], ["poll"])
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM cold_starts").fetchone()[0], 0)
