"""THE PLACEMENT (fsla_devtools.graph.placement): the router's placer chooses, for each GPU step at dispatch, the provider
of least expected cost -- the time value times the time to the result (the queue's wait, the start's, the expected
run) plus the provider's money (its start's billed part and the run, at the provider's own price) -- among those
that serve it, cover its timeout, have budget and are healthy, ties to the config's order; it refuses naming each
provider's reason, starts a box on demand, faults a queued step whose box failed to start, learns each step's
duration, and holds every box's step to its provider's spend cap; and the providers' prices come from their sources of
truth. Every provider
here is a fake: no test rents, spends or calls a provider."""
from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import fake_agent
from fake_reach import declared

from fsla_devtools import config
from fsla_devtools.graph import (
    box_modal,
    box_nebius,
    boxctl,
    boxes,
    boxpool,
    front_door,
    placement,
    providers,
    queue,
    router,
    routerdb,
    spend,
)


def journal_lines(folder: Path) -> list[str]:
    """The router's journal (fsla_devtools.graph.routerdb) as JSON lines, in time order: what a test reads it by."""
    return [json.dumps(r) for r in routerdb.records(folder)]


H100 = {"name": "h100", "arch": "sm_90a", "backend": "executor", "grants": [], "exec_properties": {"gpu_slots": "1"}}
#: a box's clock-locked platform (Modal withholds the clock lock) and a quiet host's
CLOCKED = {"name": "h100_clock", "arch": "sm_90a", "backend": "executor", "grants": ["gpu_clock_lock", "gpu_exclusive"],
           "exec_properties": {"gpu_slots": "4"}}
QUIETED = {"name": "h100_quiet", "arch": "sm_90a", "backend": "executor", "grants": ["host_quiet"],
           "exec_properties": {"gpu_slots": "4"}}
WHOLE = {"name": "h100_whole", "arch": "sm_90a", "backend": "executor", "grants": ["gpu_exclusive"],
         "exec_properties": {"gpu_slots": "4"}}
#: Modal's sandbox and a Nebius box, as their settings price them: $5.28 and $2.52 a running hour
MODAL_DPH, NEBIUS_DPH = 3.95 + 4 * 0.1419 + 32 * 0.024, 2.52


def ran(placer: placement.Placer, executor: str, digest: str, secs: float, n: int = routerdb.MIN_SAMPLES,
        **row) -> None:
    """`n` finished runs of a step on `executor` in the steps' history, written and its estimates rebuilt."""
    for _ in range(n):
        placer.history.record({"command_digest": digest, "executor": executor, "secs": secs, "outcome": "result",
                               "cut": 0, "cpu": 0, "program": "", **row})
    placer.history.flush()


def ran_done(placer: placement.Placer, executor: str, digest: str, secs: float, n: int = routerdb.MIN_SAMPLES) -> None:
    """`n` finished runs of a step on `executor`, each the fork's `done` (its executor's last end noted too)."""
    for k in range(n):
        placer.handle({"op": "done", "operation": f"ran-{digest}-{k}", "scheduler": executor, "outcome": "result",
                       "command_digest": digest, "duration_s": secs})
    placer.history.flush()


def last_row(placer: placement.Placer, digest: str) -> dict | None:
    """The steps' history's last row of a step, written first."""
    placer.history.flush()
    row = placer.history.db.execute("SELECT * FROM steps WHERE command_digest = ? ORDER BY id DESC LIMIT 1",
                                    (digest,)).fetchone()
    return dict(row) if row else None


class FakeProvider:
    """A provider's interface without a provider: its cost at `dph`."""

    def __init__(self, kind: str, dph: float, stops: bool, price: float | None = None):
        self.kind, self.dph, self.stops = kind, dph, stops
        self._price = price

    def cost(self, running_minutes, minutes):
        return round(self.dph * running_minutes / 60, 4)

    def price(self):
        return boxes.Price(self._price or self.dph, "the fake's source")


class Started:
    """A start on demand, faked: running until its `returncode` is set, which ends it as a real start's thread does
    (`boxctl.Op.ended`: its pool tells the router)."""

    def __init__(self):
        self.ended = []
        self._code = None

    @property
    def returncode(self):
        return self._code

    @returncode.setter
    def returncode(self, code):
        self._code = code
        if code is not None:
            for then in list(self.ended):
                then()

    def poll(self):
        return self.returncode


class _Placement(unittest.TestCase):
    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "tier").mkdir()
        (self.root / "router").mkdir()
        for name in ("modal.toml", "nebius.json"):
            (self.root / name).write_text("")
            (self.root / name).chmod(0o600)
        (self.root / "key").write_text("")
        patcher = mock.patch.dict(os.environ, {config.POINTER: str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(config.reload)
        self.now = 1_800_000_000.0
        #: each provider's spend ever, as its report gave it: nothing spent of its $100 cap
        for kind in ("modal", "nebius"):
            self.spent(kind, 0.0)
        self.addCleanup(spend.REPORTS.clear)
        logged = mock.patch.object(spend, "LOG", spend.SessionLog(self.root))
        logged.start()
        self.addCleanup(logged.stop)
        self.states: dict[str, tuple[dict | None, bool]] = {}
        self.fakes = {
            "modal": FakeProvider("modal", MODAL_DPH, False),
            "nebius": FakeProvider("nebius", NEBIUS_DPH, True),
        }
        self.started: list[tuple[str, list[str]]] = []
        self.configure()

    def spent(self, kind: str, dollars: float) -> None:
        """The provider's report of its spend ever, read now: `dollars`."""
        spend.REPORTS[kind] = spend.Report(dollars, self.now, "a fake report", read_at=self.now)

    def configure(self, modal: dict | None = None, nebius: dict | None = None, **host):
        """The router of a Modal and a Nebius entry, their constants configured: Modal's start and hold 175 s, a Nebius
        box's 320 s."""
        executors = [
            {"modal": {"key_file": str(self.root / "modal.toml"), "spend_cap_usd": 100.0,
                       "log": str(self.root / "modal.log"), "ssh_key": str(self.root / "key"),
                       "start_secs": {"create": 175}, "idle_secs": 175, **(modal or {})},
             "platforms": ["h100", "h100_whole", "h100_quiet"]},
            {"nebius": {"key_file": str(self.root / "nebius.json"), "image": "fsla-box", "policy": "p",
                        "profile": "bench", "project": "project-1", "subnet": "s",
                        "spend_cap_usd": 100.0, "log": str(self.root / "nebius.log"),
                        "ssh_key": str(self.root / "key"), "start_secs": {"create": 320, "resume": 320},
                        "idle_secs": 320, **(nebius or {})},
             "platforms": ["h100", "h100_whole", "h100_clock", "h100_quiet"]},
        ]
        value = {"build_cache": str(self.root / "cache"), "agent_dir": fake_agent.locks_agent(self), "remote": "router",
                 "router": declared({"port": 50351, "cache": [{"path": str(self.root / "tier"), "size_gb": 4}],
                            "executors": executors}), "gpu_platforms": [H100, WHOLE, CLOCKED, QUIETED], **host}
        config.write(value, self.root)
        config.reload()
        with mock.patch.object(boxes, "provider", lambda kind, settings: self.fakes[kind]):
            self.placer = placement.Placer(router.settings(), self.root / "router", now=lambda: self.now,
                                           starter=self.start)
        self.fake_boxes()

    def held(self, held: placement.Reserved) -> None:
        """A step placed and not ended, held by the router and by its unit's provider (its queue, its money)."""
        self.placer.reserved[held.operation] = held
        self.placer.provider_of[held.scheduler].holds[held.operation] = held

    def pool(self, kind: str):
        """The box pool of a provider entry."""
        return next(p for p in self.placer.providers if p.kind == kind)

    def fake_boxes(self) -> None:
        """Every box pool's boxes read from the test's states (`states`, by instance), never from the router's memory;
        a change of them told to the router by its pool as a change of the router's memory is (`BoxPool.box_changed`),
        before the router looks at its view of the unit."""
        told: dict[str, tuple] = {}
        for provider in self.placer.providers:
            if isinstance(provider, boxpool.BoxPool):
                provider.box = lambda name: self.states.get(name, (None, False))
        looks = self.placer.view

        def view(unit):
            provider = self.placer.provider_of.get(unit)
            if isinstance(provider, boxpool.BoxPool):
                name = self.placer.entries[unit]["name"]
                state, warm = self.states.get(name, (None, False))
                ident = ((state or {}).get("box") or {}).get("id")
                if told.get(unit) != (state is None, ident, warm) and (warm or not provider.starting(name)):
                    told[unit] = (state is None, ident, warm)
                    provider.said(name, state, warm)
            return looks(unit)

        self.placer.view = view

    def start(self, kind, argv, log):
        self.started.append((kind, argv))
        proc = Started()
        self.procs = getattr(self, "procs", {})
        self.procs[kind] = proc
        return proc

    def warm(self, kind: str, minutes: int = 150, age: float = 60.0):
        self.states[kind] = ({"box": {"created": self.now - age, "running_since": self.now - age, "running_secs": 0.0},
                              "minutes": minutes}, True)

    def place(self, timeout: float = 30.0, operation: str = "op-1", slots: str = "1", **more) -> dict:
        request = {"op": "place", "operation": operation, "candidates": ["MODAL_0", "NEBIUS_1"],
                   "timeout_s": timeout, "properties": {"gpu_arch": "sm_90a", "gpu_slots": slots},
                   "command_digest": f"step-{operation}", "attempt": 0, "tried": [], **more}
        return self.placer.handle(request)


class FaultingStep(_Placement):
    """GPU session 4: each faulted action placed ~18 times in ~10 s -- the fork's retries held for each operation, and
    Bazel sent the action again as a new operation. The cap is the step's, across its operations."""

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        self.configure()
        self.warm("nebius")

    def fault(self, operation: str, attempt: int) -> None:
        self.placer.handle({"op": "done", "operation": operation, "scheduler": "NEBIUS_1", "outcome": "fault",
                            "attempt": attempt, "command_digest": "step-x", "error": "action input missing from CAS"})

    def test_a_step_whose_last_attempts_all_faulted_is_refused_whatever_operation_asks(self):
        for attempt in range(placement.MAX_RETRIES + 1):
            self.assertIn("scheduler", self.place(operation="a", command_digest="step-x"))
            self.fault("a", attempt)
        refused = self.place(operation="b", command_digest="step-x")["refused"]
        self.assertIn(f"last {placement.MAX_RETRIES + 1} attempts ended without a result", refused)
        self.assertIn("action input missing from CAS", refused)
        #: another step is placed as before, and this one again once the window passes since its last fault
        self.assertIn("scheduler", self.place(operation="c", command_digest="step-y"))
        self.now += placement.STEP_FAULT_SECS + 1
        self.assertIn("scheduler", self.place(operation="d", command_digest="step-x"))

    def test_a_faulted_attempt_holds_nothing_of_its_executor_s_queue(self):
        """GPU session 4: Nebius's queue grew by each faulted attempt's expected run (to 41,987 s)."""
        for i in range(4):
            chosen = self.place(operation=f"o{i}", command_digest=f"s{i}")["scheduler"]
            self.placer.handle({"op": "done", "operation": f"o{i}", "scheduler": chosen, "outcome": "fault",
                                "attempt": 0, "command_digest": f"s{i}", "error": "x"})
            self.assertEqual(self.placer.reserved, {})
        #: the fork's own retries of one operation, as GPU session 4's log has them: each attempt placed, then ended
        for i in range(3):
            for attempt in range(placement.MAX_RETRIES + 1):
                r = self.place(operation=f"r{i}", command_digest=f"t{i}", attempt=attempt,
                               tried=["NEBIUS_1"] if attempt else [])
                logged = [json.loads(line) for line in journal_lines(self.root / "router")]
                nebius = next(o for o in logged[-1]["options"] if o["scheduler"] == "NEBIUS_1")
                self.assertEqual(nebius["queue_wait"], 0.0, (i, attempt, r))
                self.placer.handle({"op": "done", "operation": f"r{i}", "scheduler": r["scheduler"],
                                    "outcome": "fault", "attempt": attempt, "command_digest": f"t{i}",
                                    "retried": attempt < placement.MAX_RETRIES, "error": "x"})

    def test_the_presence_rule_s_refusal_never_counts_toward_the_cap(self):
        """The BuildBuddy blip: inputs in no store that is up is the client's FAILED_PRECONDITION (it uploads them
        again and retries), not a fault of the step: however often it comes, the step is placed."""
        for attempt in range(3 * (placement.MAX_RETRIES + 1)):
            self.assertIn("scheduler", self.place(operation=f"a{attempt}", command_digest="step-x"))
            self.placer.handle({"op": "done", "operation": f"a{attempt}", "scheduler": "NEBIUS_1",
                                "outcome": "fault", "attempt": 0, "command_digest": "step-x",
                                "error": "2 inputs of action 3f/140 are in no store that is up, so 'NEBIUS_1' cannot "
                                         "read them: ab/3000, cd/700 : In PlatformRouterScheduler::add_action"})
        self.assertNotIn("step-x", self.placer.step_faults)
        self.assertIn("scheduler", self.place(operation="b", command_digest="step-x"))

    def test_a_result_clears_the_step_s_faults(self):
        for attempt in range(placement.MAX_RETRIES):
            self.place(operation="a", command_digest="step-x")
            self.fault("a", attempt)
        self.placer.handle({"op": "done", "operation": "a", "scheduler": "NEBIUS_1", "outcome": "result",
                            "command_digest": "step-x", "duration_s": 3.0, "exit_code": 1})
        self.place(operation="b", command_digest="step-x")
        self.fault("b", 0)
        self.assertIn("scheduler", self.place(operation="c", command_digest="step-x"))


class Affinity(_Placement):
    """T391 (Blake, 2026-12-03: actions may declare a box affinity): every action stating one key is placed on the box
    the first was; a box lost invalidates the group, which restarts together on one new box."""

    KEY = "@fsla//measure:session_x"

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        self.configure()
        self.warm("nebius")
        self.warm("modal")
        self.name_box("nebius", "n-1")
        self.name_box("modal", "m-1")

    def name_box(self, kind: str, ident: str | None) -> None:
        state, warm = self.states[kind]
        self.states[kind] = (({**state, "box": {**state["box"], "id": ident}} if ident else None), warm and bool(ident))

    def keyed(self, operation: str, key: str | None = None, **more) -> dict:
        key = key or self.KEY
        return self.place(operation=operation, properties={"gpu_arch": "sm_90a", "gpu_slots": "1", "box_affinity": key},
                          **more)

    def test_the_journal_is_rows_of_the_router_s_database_pruned_past_its_retention(self):
        """T485: `placements.jsonl` grew to 0.34 GB with no bound: the journal's rows past `JOURNAL_KEEP_SECS` are
        deleted, each record whole until then."""
        folder = self.root / "router"
        for i in range(30):
            self.placer._log("probe", {"i": i})
        db = routerdb.shared(folder)
        #: the first ten aged past the retention
        db.execute("UPDATE placements SET t = t - ? WHERE id IN (SELECT id FROM placements WHERE op = 'probe' "
                   "ORDER BY id LIMIT 10)", (routerdb.JOURNAL_KEEP_SECS + 60,))
        self.assertEqual(routerdb.prune(db, self.now), 10)
        kept = [r["i"] for r in routerdb.records(folder, ops=("probe",))]
        self.assertEqual(kept, list(range(10, 30)))
        self.assertEqual(kept[-1], 29)

    def lost_log(self) -> list[dict]:
        lines = journal_lines(self.root / "router")
        return [r for r in map(json.loads, lines) if r["op"] == "affinity_lost"]

    def test_every_action_of_a_key_is_placed_on_the_box_the_first_was_though_another_is_cheaper(self):
        first = self.keyed("r0")["scheduler"]
        other = ({"MODAL_0", "NEBIUS_1"} - {first}).pop()
        #: the same steps without a key go to both providers once the first one's queue is long
        free = {self.place(operation=f"f{i}", properties={"gpu_arch": "sm_90a", "gpu_slots": "1"})["scheduler"]
                for i in range(8)}
        self.assertEqual(free, {"MODAL_0", "NEBIUS_1"}, "an unkeyed step goes where it is cheapest")
        again = {self.keyed(f"r{i}")["scheduler"] for i in range(1, 9)}
        self.assertEqual(again, {first}, f"the group stays on {first}, never {other}")

    def test_two_keys_are_two_groups_each_free_to_pick_its_own_box(self):
        self.keyed("a0", key="k1")
        for i in range(8):
            self.place(operation=f"f{i}", properties={"gpu_arch": "sm_90a", "gpu_slots": "1"})
        chosen = {self.keyed(f"b{i}", key="k2")["scheduler"] for i in range(3)}
        self.assertEqual(len(chosen), 1)

    def test_a_box_stopped_and_resumed_is_the_same_box_of_the_group(self):
        first = self.keyed("r0")["scheduler"]
        kind = self.placer.entries[first]["kind"]
        self.states[kind] = (None, False)  # stopped: no tunnel, no worker; its state keeps its id
        self.name_box(kind, None)
        stopped = {"box": {"created": self.now - 600, "id": "n-1" if kind == "nebius" else "m-1"}, "minutes": 150}
        self.states[kind] = (stopped, False)
        self.assertEqual(self.keyed("r1")["scheduler"], first)
        self.assertEqual(self.lost_log(), [])

    def test_a_lost_box_invalidates_the_group_which_restarts_together_on_one_new_box(self):
        first = self.keyed("r0")["scheduler"]
        self.placer.handle({"op": "done", "operation": "r0", "scheduler": first, "outcome": "result", "duration_s": 5.0})
        self.assertEqual(self.keyed("r1")["scheduler"], first)
        kind = self.placer.entries[first]["kind"]
        #: the box is destroyed and another comes up under the same provider: another id
        self.warm(kind)
        self.name_box(kind, "replacement")
        again = self.keyed("r1", attempt=1, tried=[first])["scheduler"]
        (lost,) = self.lost_log()
        old = "n-1" if kind == "nebius" else "m-1"
        self.assertEqual((lost["key"], lost["box"], lost["scheduler"]), (self.KEY, old, first))
        self.assertEqual(lost["discarded"], ["r0"], "the round that finished on the old box is discarded")
        self.assertEqual(lost["in_flight"], ["r1"])
        group = self.placer.groups[self.KEY]
        self.assertEqual((group.epoch, group.scheduler, group.box), (1, again, "replacement" if again == first else group.box))
        #: and the whole group follows the one new choice
        rest = {self.keyed(f"r{i}")["scheduler"] for i in range(2, 8)}
        self.assertEqual(rest, {again})
        self.assertEqual(len(self.lost_log()), 1)

    def test_a_box_gone_with_no_replacement_restarts_the_group_where_a_box_can_come(self):
        first = self.keyed("r0")["scheduler"]
        kind = self.placer.entries[first]["kind"]
        self.states[kind] = (None, False)
        chosen = self.keyed("r1")["scheduler"]
        self.assertEqual(len(self.lost_log()), 1)
        self.assertEqual(self.placer.groups[self.KEY].scheduler, chosen)

    def test_a_box_that_cannot_take_the_step_loses_the_group_to_one_that_can(self):
        first = self.keyed("r0", timeout=30.0)["scheduler"]
        kind = self.placer.entries[first]["kind"]
        #: its end comes before this step's expected run could end, and a step is placed on it: refused there
        self.states[kind][0]["minutes"] = 1
        self.states[kind][0]["box"]["created"] = self.now - 59
        chosen = self.keyed("r1", timeout=30.0)
        self.assertIn("scheduler", chosen)
        self.assertEqual(len(self.lost_log()), 1)

    def test_a_burst_of_a_group_whose_timeouts_sum_past_its_boxs_cap_stays_on_one_box(self):
        """T402 (T386 session 2, 2026-12-02 22:12): eight rounds of 30 minutes' timeout placed in one burst: the third
        passed the box's run cap summed, the group moved to another box with two rounds already running on the first."""
        first = self.keyed("r0", timeout=1800.0)["scheduler"]
        worst = self.placer.reserved["r0"].worst
        self.assertGreater(worst, 0)
        #: what is left under each provider's cap: one and a half of the first member's worst case
        for kind in ("modal", "nebius"):
            self.spent(kind, 100.0 - 1.5 * worst)
        chosen = {self.keyed(f"r{i}", timeout=1800.0)["scheduler"] for i in range(1, 8)}
        self.assertEqual(chosen, {first})
        self.assertEqual(self.lost_log(), [])

    def test_places_of_one_group_at_the_same_moment_all_go_to_one_box(self):
        results, errors = {}, []

        def put(i: int) -> None:
            try:
                results[i] = self.keyed(f"c{i}", timeout=1800.0)
            except Exception as failed:  # noqa: BLE001 -- the test reports it
                errors.append(failed)

        threads = [threading.Thread(target=put, args=(i,)) for i in range(16)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len({r["scheduler"] for r in results.values()}), 1, results)
        self.assertEqual(self.lost_log(), [])

    def test_a_waiting_member_of_a_group_that_moved_is_faulted_to_be_placed_again(self):
        first = self.keyed("r0")["scheduler"]
        self.keyed("r1")
        kind = self.placer.entries[first]["kind"]
        self.warm(kind)
        self.name_box(kind, "replacement")
        self.keyed("r2")  # the lost box is seen: the group's epoch is 1
        asked = {"op": "check", "operation": "r1", "scheduler": first}
        self.assertIn("moved to another box", self.placer.handle(asked).get("fault", ""))
        self.assertEqual(self.placer.handle({**asked, "operation": "r2"}), {})

    def test_a_group_is_logged_with_its_key_and_epoch(self):
        self.keyed("r0")
        lines = journal_lines(self.root / "router")
        placed = [r for r in map(json.loads, lines) if r["op"] == "place"][-1]
        self.assertEqual((placed["affinity"], placed["affinity_epoch"]), (self.KEY, 0))


class SecondBox(_Placement):
    """T401 (Blake: "the same total time just on two boxes that's fine"): a provider entry runs up to `max_boxes` boxes at
    once, each its own executor to the placer. GPU steps that must queue for a busy card go to another box where its
    start is shorter than the wait, which starts on demand; each box's own state, start, hold and affinity."""

    CLOCK = {"gpu_arch": "sm_90a", "gpu_slots": "4", "gpu_clock_lock": "granted", "gpu_exclusive": "granted"}

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        self.configure(nebius={"max_boxes": 2})
        self.warm("nebius")

    def warm(self, kind: str, minutes: int = 150, age: float = 60.0):
        super().warm(kind, minutes, age)
        #: a box's host agent offers the clock lock these steps ask
        self.states[kind][0]["agent"] = {"offers": ["lock_clock"]}

    def clocked(self, operation: str, timeout: float = 1800.0, **more) -> dict:
        return self.place(timeout=timeout, operation=operation, slots="4", candidates=["NEBIUS_1", "NEBIUS_2"],
                          properties=self.CLOCK, **more)

    def test_a_provider_entry_is_one_executor_a_box_up_to_max_boxes(self):
        self.assertEqual([(k, e["name"]) for k, e in self.placer.entries.items() if e["kind"] == "nebius"],
                         [("NEBIUS_1", "nebius"), ("NEBIUS_2", "nebius-2")])
        self.configure()
        self.assertEqual([e["name"] for e in self.placer.entries.values() if e["kind"] == "nebius"], ["nebius"])
        self.assertRaises(SystemExit, self.configure, nebius={"max_boxes": 0})

    def test_two_queued_exclusive_steps_start_a_second_box(self):
        """The first runs on the warm box; the second would wait its 1,800 s, longer than a box's start (320 s): the
        placer starts the second box, detached, under its own name."""
        self.assertEqual(self.clocked("a")["scheduler"], "NEBIUS_1")
        self.assertEqual(self.started, [])
        self.assertEqual(self.clocked("b")["scheduler"], "NEBIUS_2")
        (name, argv), = self.started
        self.assertEqual(name, "nebius-2")
        self.assertEqual(argv[argv.index("--provider") + 1], "nebius-2")
        self.assertIn("start", argv)
        placed = [json.loads(line) for line in journal_lines(self.root / "router")]
        self.assertEqual([r["box"] for r in placed if r["op"] == "place"], ["nebius", "nebius-2"])
        self.assertEqual([r["instance"] for r in placed if r["op"] == "start"], ["nebius-2"])

    def starting_first(self):
        """The first box is not up but its start is under way (ready in 320 s); the second is cold."""
        self.states["nebius"] = (None, False)
        self.pool("nebius").starts["nebius"] = Started()
        self.pool("nebius").ready["nebius"] = self.now + 320.0

    def test_no_second_box_for_a_queue_no_longer_than_a_start_behind_a_starting_box(self):
        """Blake (2026-12-10): "Your your fixes seem fine". Two cold boxes started together save no start: a 14.9 s queue
        behind a starting box started a second one, to save 14.9 s."""
        self.starting_first()
        self.assertEqual(self.clocked("a", timeout=60.0)["scheduler"], "NEBIUS_1")
        self.assertEqual(self.clocked("b", timeout=60.0)["scheduler"], "NEBIUS_1")
        self.assertEqual(self.started, [])
        refused = self.placer.assess("NEBIUS_2", 60.0, "step-c", 30.0, need=4, clock=True)
        self.assertIn("still starting", refused.why)

    def test_a_queue_past_a_start_behind_a_starting_box_starts_a_second_box(self):
        self.starting_first()
        self.assertEqual(self.clocked("a", timeout=1800.0)["scheduler"], "NEBIUS_1")
        self.assertEqual(self.clocked("b", timeout=1800.0)["scheduler"], "NEBIUS_2")
        self.assertEqual([n for n, _ in self.started], ["nebius-2"])

    def test_a_step_retried_after_a_fault_on_a_warm_box_stays_there_rather_than_start_a_box(self):
        """The measured device run (2026-12-09, 20:33:37): three steps ended `fault` on the warm box ("attempted to
        execute too many times 2 > 1") and their retries, preferring an executor not yet tried, started the second box
        cold at $1.76 a step's cost against the warm box's $0.30. A warm box that is healthy is no lost one: the
        retries stay on it, and no box starts."""
        for n in range(3):
            self.assertEqual(self.place(operation=f"f{n}", candidates=["NEBIUS_1", "NEBIUS_2"]), {"scheduler": "NEBIUS_1"})
            self.placer.handle({"op": "done", "operation": f"f{n}", "scheduler": "NEBIUS_1", "outcome": "fault",
                                "error": "Job cancelled because it attempted to execute too many times 2 > 1 times"})
            self.assertEqual(self.place(operation=f"f{n}", attempt=1, tried=["NEBIUS_1"],
                                        candidates=["NEBIUS_1", "NEBIUS_2"]), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.started, [])

    def test_a_queue_shorter_than_a_start_waits_for_the_busy_box(self):
        self.clocked("a", timeout=60.0)
        self.assertEqual(self.clocked("b", timeout=60.0)["scheduler"], "NEBIUS_1")
        self.assertEqual(self.started, [])

    def test_the_box_count_caps_the_starts_and_a_box_starting_is_never_started_again(self):
        self.clocked("a")
        self.clocked("b")
        for i in range(6):
            self.assertIn(self.clocked(f"c{i}")["scheduler"], {"NEBIUS_1", "NEBIUS_2"})
        self.assertEqual([n for n, _ in self.started], ["nebius-2"], "one start, and no third box")
        self.assertEqual(set(self.pool("nebius").starts), {"nebius-2"})

    def test_a_box_that_cannot_start_faults_only_its_own_steps(self):
        self.clocked("a")
        self.clocked("b")
        self.procs["nebius-2"].returncode = 1
        self.assertIn("fault", self.placer.handle({"op": "check", "scheduler": "NEBIUS_2", "operation": "b"}))
        self.assertEqual(self.placer.handle({"op": "check", "scheduler": "NEBIUS_1", "operation": "a"}), {})

    def test_every_box_s_steps_are_held_against_the_one_cap(self):
        """The provider's spend cap is the entry's: the steps held on both boxes count against it."""
        self.spent("nebius", 98.0)
        self.assertEqual(self.clocked("a")["scheduler"], "NEBIUS_1")
        refused = self.clocked("b")
        self.assertIn("left under its spend cap", refused.get("refused", ""), refused)
        self.assertEqual(self.started, [])

    def test_an_affinity_group_stays_on_its_box_the_second_included(self):
        key = "@fsla//measure:session_t401"
        keyed = {**self.CLOCK, "box_affinity": key}
        self.clocked("fill")
        first = self.place(timeout=1800.0, operation="g0", slots="4", candidates=["NEBIUS_1", "NEBIUS_2"], properties=keyed)
        self.assertEqual(first["scheduler"], "NEBIUS_2", "the group began where the start is shorter than the queue")
        self.warm("nebius-2")
        self.states["nebius-2"][0]["box"]["id"] = "n-2"
        for i in range(1, 5):
            again = self.place(timeout=60.0, operation=f"g{i}", slots="4", candidates=["NEBIUS_1", "NEBIUS_2"],
                               properties=keyed)
            self.assertEqual(again["scheduler"], "NEBIUS_2", "the group stays though the first box is free")
        #: the first box's own replacement is no loss of the group's: only its own box id counts
        self.states["nebius"] = ({**self.states["nebius"][0], "box": {"created": self.now, "id": "replaced"}}, True)
        self.assertEqual(self.place(timeout=60.0, operation="g9", slots="4", candidates=["NEBIUS_1", "NEBIUS_2"],
                                    properties=keyed)["scheduler"], "NEBIUS_2")
        lines = journal_lines(self.root / "router")
        self.assertEqual([r for r in map(json.loads, lines) if r["op"] == "affinity_lost"], [])

    def test_each_box_holds_its_entry_s_configured_idle_hold(self):
        self.warm("nebius-2", age=10.0)
        self.assertEqual([self.pool("nebius").hold(self.placer.entries[s]) for s in ("NEBIUS_1", "NEBIUS_2")], [320.0, 320.0])


class Objective(_Placement):
    """Blake, 2026-11-29: "we are always billing for my time rate, and then sometimes billing the providers rate, and
    just pick the smallest"."""

    def test_a_short_step_with_a_cold_box_goes_to_modal(self):
        #: Modal's 175 s start at $30 an hour of waiting and its list price; the box's 320 s and its money
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})
        self.assertEqual(self.started[0][0], "modal")
        self.assertEqual(self.started[0][1][-6:], ["modal", "start", "--for-secs", "30", "--command", "router"])

    def test_a_short_step_with_a_warm_box_stays_on_the_box(self):
        self.warm("nebius")
        self.assertEqual(self.place(), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.started, [])

    def test_a_long_chunk_goes_to_the_box(self):
        #: four hours: past Modal's sandbox cap (15 minutes here), within the box's lifetime (6 hours)
        self.configure(modal={"minutes": 15}, nebius={"minutes": 360})
        self.assertEqual(self.place(timeout=4 * 3600), {"scheduler": "NEBIUS_1"})

    def test_batch_picks_the_cheapest_money(self):
        #: at list price Modal's start and run cost more than the box's; at $30 an hour of waiting its shorter start
        #: still wins, at the batch's 0 the box does
        self.configure()
        self.assertEqual(self.place(headers={placement.TIME_VALUE_HEADER: "0"}), {"scheduler": "NEBIUS_1"})
        self.configure()
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})

    def test_a_box_running_a_long_chunk_loses_a_short_step_to_modal(self):
        self.warm("nebius", minutes=720)
        self.held(placement.Reserved("chunk", "NEBIUS_1", "nebius", 1.0, self.now + 40000, 0,
                                                           slots=4, begin=self.now - 60, end=self.now + 36000))
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})

    def test_a_box_freeing_its_slot_in_twenty_seconds_keeps_the_step(self):
        self.warm("nebius", minutes=720)
        self.held(placement.Reserved("almost", "NEBIUS_1", "nebius", 0.1, self.now + 600, 0,
                                                            slots=4, begin=self.now - 100, end=self.now + 20))
        self.assertEqual(self.place(), {"scheduler": "NEBIUS_1"})
        [option] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "NEBIUS_1"]
        self.assertEqual(option["queue_wait"], 20.0)

    def test_a_step_past_its_expected_end_is_queued_again_for_its_run(self):
        #: within their runs: as placed
        self.assertEqual(queue.overdue_ends(2, [(90.0, 110.0, 1), (95.0, 130.0, 1)], 100.0),
                         [(110.0, 1), (130.0, 1)])
        #: past their ends: each its run again, on the first slot free, in the order placed
        self.assertEqual(queue.overdue_ends(2, [(10.0, 20.0, 1), (11.0, 21.0, 1), (12.0, 22.0, 1)], 100.0),
                         [(110.0, 1), (110.0, 1), (120.0, 1)])
        self.assertEqual(queue.overdue_ends(2, [(90.0, 150.0, 1), (10.0, 30.0, 1)], 100.0),
                         [(120.0, 1), (150.0, 1)])
        held = queue.overdue_ends(2, [(10.0, 20.0, 1), (11.0, 21.0, 1), (12.0, 22.0, 1)], 100.0)
        self.assertEqual(queue.queue_wait(2, 1, held, 100.0), 10.0)
        #: a step holding none of the kind is none of its queue
        self.assertEqual(queue.overdue_ends(2, [(10.0, 20.0, 0)], 100.0), [])

    def test_the_queue_waits_only_for_a_slot_that_fits(self):
        self.assertEqual(queue.queue_wait(4, 1, [(110.0, 1), (200.0, 2)], 100.0), 0.0)
        self.assertEqual(queue.queue_wait(4, 4, [(110.0, 1), (200.0, 2)], 100.0), 100.0)
        self.assertEqual(queue.queue_wait(4, 2, [(110.0, 1), (200.0, 2)], 100.0), 10.0)
        self.assertEqual(queue.queue_wait(4, 3, [(110.0, 1), (200.0, 2)], 100.0), 100.0)
        #: a step past the box's capacity waits for the whole box
        self.assertEqual(queue.queue_wait(4, 9, [(110.0, 1)], 100.0), 10.0)

    def test_ties_go_to_the_config_s_order(self):
        self.fakes["nebius"] = FakeProvider("nebius", MODAL_DPH, True)
        self.configure(nebius={"start_secs": {"create": 175, "resume": 175}, "idle_secs": 175})
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})

    def test_a_step_s_recorded_runs_are_its_expected_run(self):
        for n in range(routerdb.MIN_SAMPLES):
            self.placer.handle({"op": "done", "operation": f"op-{n}", "scheduler": "NEBIUS_1", "outcome": "result",
                                "command_digest": "step-op-1", "duration_s": 12.5, "exit_code": 0})
        self.placer.history.flush()
        self.assertEqual(self.placer.assess("NEBIUS_1", 600, "step-op-1", 30.0).expected, 12.5)
        self.place(timeout=600)
        #: the executor with no runs of it takes the one with them's (no level of its own to set against it)
        self.assertTrue(all(o["expected"] == 12.5 for o in self.log()[-1]["options"] if o["ok"]))
        #: a fault teaches nothing of the step's run
        self.placer.handle({"op": "done", "operation": "op-9", "scheduler": "NEBIUS_1", "outcome": "fault",
                            "command_digest": "step-x", "duration_s": 1})
        self.assertIsNone(last_row(self.placer, "step-x"))

    def log(self) -> list[dict]:
        return [json.loads(line) for line in journal_lines(self.root / "router")]


class Filter(_Placement):
    def test_nothing_serving_the_step_refuses_it_naming_each_provider_s_reason(self):
        (self.root / "modal.toml").unlink()
        self.spent("nebius", 99.99)
        refused = self.place()["refused"]
        self.assertIn("no provider takes this step (gpu_arch=sm_90a, gpu_slots=1; timeout 30 s)", refused)
        self.assertIn("modal: modal's key file", refused)
        self.assertIn("nebius: its provider has $0.01 left under its spend cap", refused)
        self.assertEqual(self.started, [])

    def test_a_provider_whose_box_ends_too_soon_is_replaced_when_idle_and_skipped_when_busy(self):
        self.configure(nebius={"minutes": 150})
        #: the box ends in 100 s, short of a 300 s step: idle, a fresh one replaces it
        self.warm("nebius", minutes=150, age=150 * 60 - 100)
        self.place(timeout=300, headers={placement.TIME_VALUE_HEADER: "0"})
        [option] = [o for o in Objective.log(self)[-1]["options"] if o["scheduler"] == "NEBIUS_1"]
        self.assertTrue(option["replace"])
        #: destroyed, never stopped: a stopped box resumes with its own creation and minutes, the same short life
        self.assertEqual(self.started[-1][1][:4], ["--provider", "nebius", "destroy", "&&"])
        self.assertNotIn("stop", self.started[-1][1])
        #: with a step on it, it is skipped, naming why
        option = self.placer.assess("NEBIUS_1", 300, "s", 30.0)
        self.assertFalse(option.ok)
        self.assertIn("its box ends in 100 s", option.why)

    def test_a_fresh_box_must_cover_its_start_and_the_step(self):
        self.configure(modal={"minutes": 5})
        option = self.placer.assess("MODAL_0", 200, "s", 30.0)
        self.assertFalse(option.ok)
        self.assertIn("a fresh box lives 300 s (minutes 5), short of its start 175 s", option.why)

    def test_a_provider_with_no_cap_or_no_report_takes_no_step(self):
        """Blake, 2026-12-10: a box is rented against the provider's spend ever, under a cap raised by hand."""
        capped = self.placer.entries["MODAL_0"]["settings"].pop("spend_cap_usd")
        self.assertIn("names no spend_cap_usd", self.placer.assess("MODAL_0", 600, "s", 30.0).why)
        self.placer.entries["MODAL_0"]["settings"]["spend_cap_usd"] = capped
        del spend.REPORTS["modal"]
        self.assertIn("has not been read yet", self.placer.assess("MODAL_0", 600, "s", 30.0).why)
        spend.FAILED["modal"] = spend.Report(None, None, "Modal's report", "it did not answer")
        self.addCleanup(spend.FAILED.clear)
        self.assertIn("did not answer", self.placer.assess("MODAL_0", 600, "s", 30.0).why)

    def test_the_session_log_s_spend_since_the_report_counts_against_the_cap(self):
        """The report lags: a session the log holds since its read, less its lag, is counted at its rate."""
        self.spent("modal", 99.0)
        self.assertTrue(self.placer.assess("MODAL_0", 60, "s", 30.0).ok)
        spend.LOG.begin("modal", "modal", "sb-1", "fsla-box-modal", "running", 3600.0, "a rate")
        later = self.now + 1.0
        self.now = later
        option = self.placer.assess("MODAL_0", 60, "s", 30.0)
        self.assertFalse(option.ok)
        self.assertIn("of sessions since", option.why)

    def test_steps_placed_and_not_ended_hold_their_worst_case(self):
        self.spent("nebius", 99.0)
        self.warm("nebius")
        #: each 600 s step asking the box's four slots runs alone, its worst case $0.42: two fit the dollar, the third
        #: does not
        for n in range(2):
            self.assertEqual(self.place(timeout=600, operation=f"op-{n}", slots="4",
                                        headers={placement.TIME_VALUE_HEADER: "0"}), {"scheduler": "NEBIUS_1"})
        option = self.placer.assess("NEBIUS_1", 600, "s", 0.0, need=4)
        self.assertIn("$0.84 held by placed steps", option.why)
        self.placer.handle({"op": "done", "operation": "op-0", "scheduler": "NEBIUS_1", "outcome": "result"})
        self.assertTrue(self.placer.assess("NEBIUS_1", 600, "s", 0.0, need=4).ok)

    def test_a_failed_start_faults_its_queued_step_and_its_provider_is_unhealthy(self):
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})
        self.assertEqual(self.placer.handle({"op": "check", "operation": "op-1", "scheduler": "MODAL_0"}), {})
        (self.root / "router" / "box-modal.log").write_text("gpu: the sandbox was not created\n")
        self.procs["modal"].returncode = 3
        fault = self.placer.handle({"op": "check", "operation": "op-1", "scheduler": "MODAL_0"})["fault"]
        self.assertIn("modal: its start failed (exit 3): gpu: the sandbox was not created", fault)
        #: its retry goes elsewhere
        self.assertEqual(self.place(operation="op-1", attempt=1, tried=["MODAL_0"], why=fault),
                         {"scheduler": "NEBIUS_1"})
        self.assertIn("unhealthy", self.placer.assess("MODAL_0", 30, "s", 30.0).why)

    def test_a_preempted_start_holds_its_provider_healthy_and_its_step_retries(self):
        """T373: a start that ended preempted (`boxes.PREEMPTED_EXIT`, past its retries) is no fault: the step's retry is
        told, the provider is not held unhealthy"""
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})
        self.procs["modal"].returncode = boxes.PREEMPTED_EXIT
        (self.root / "router" / "box-modal.log").write_text("gpu: preempted\n")
        fault = self.placer.handle({"op": "check", "operation": "op-1", "scheduler": "MODAL_0"}).get("fault", "")
        self.assertIn("exit 75", fault)
        self.assertTrue(self.placer.assess("MODAL_0", 30, "s", 30.0).ok)
        self.assertNotIn("modal", self.pool("modal").faults)

    def test_a_box_warm_after_its_failed_start_is_healthy_again(self):
        #: an on-demand start stops at an image this recipe has not prepared (exit 3): the provider is faulted
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})
        (self.root / "router" / "box-modal.log").write_text("gpu: the box's image is not prepared by this recipe\n")
        self.procs["modal"].returncode = 3
        self.assertIn("unhealthy", self.placer.assess("MODAL_0", 30, "s", 30.0).why)
        #: `bazel --gpu prepare` and a start by hand bring its worker up within the fault's hold: the warm box takes steps
        self.warm("modal")
        option = self.placer.assess("MODAL_0", 30, "s", 30.0)
        self.assertTrue(option.ok, option.why)

    def test_a_step_whose_box_is_lost_is_faulted_and_placed_again(self):
        self.warm("nebius")
        self.assertEqual(self.place(), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.placer.handle({"op": "check", "operation": "op-1", "scheduler": "NEBIUS_1"}), {})
        #: its worker lost with the box (a spot preemption, a killed worker): re-queued where no worker will come
        self.states["nebius"] = (self.states["nebius"][0], False)
        fault = self.placer.handle({"op": "check", "operation": "op-1", "scheduler": "NEBIUS_1"})["fault"]
        self.assertIn("nebius: its box is gone", fault)
        self.assertEqual(self.place(operation="op-1", attempt=1, tried=["NEBIUS_1"], why=fault), {"scheduler": "MODAL_0"})

    def test_a_retry_leaves_a_tried_provider_only_where_it_is_gone_or_faulted(self):
        #: Blake, 2026-12-09: a warm, healthy box it was tried on is the cheapest still, and takes the retry
        self.warm("nebius")
        self.assertEqual(self.place(operation="op-7", attempt=1, tried=["NEBIUS_1"]), {"scheduler": "NEBIUS_1"})
        #: its box gone (no worker up, no start under way): the retry prefers the one not yet tried
        self.states["nebius"] = (self.states["nebius"][0], False)
        self.assertEqual(self.place(operation="op-8", attempt=1, tried=["NEBIUS_1"]), {"scheduler": "MODAL_0"})
        #: faulted (unhealthy) and gone are each left; a tried one is taken where no other is left
        (self.root / "modal.toml").unlink()
        self.now += providers.KEY_SECS + 1
        self.assertEqual(self.place(operation="op-9", attempt=2, tried=["NEBIUS_1", "MODAL_0"]),
                         {"scheduler": "NEBIUS_1"})

    def test_one_start_serves_the_steps_placed_while_it_runs(self):
        self.assertEqual(self.place(operation="a"), {"scheduler": "MODAL_0"})
        self.now += 50
        self.assertEqual(self.place(operation="b"), {"scheduler": "MODAL_0"})
        self.assertEqual(len(self.started), 1)
        option = self.placer.assess("MODAL_0", 30, "s", 30.0)
        self.assertEqual((option.start_wait, option.start_billed), (125.0, 0.0))


class ExpectedRun(_Placement):
    """T140: a box fits a step's EXPECTED run -- its recorded runs' median, its timeout only with none -- for its queue
    and its life; its timeout stays the kill bound and the money's worst case. A step whose timeout runs past the box's
    end is placed there and killed at it (the entrypoint's boxes.DEADLINE), and the placer records that it was."""

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        self.configure(nebius={"minutes": 150})
        #: the box ends in 600 s; its steps' timeouts are 1800 s
        self.warm("nebius", minutes=150, age=150 * 60 - 600)

    def learn(self, digest: str, secs: float, **row) -> None:
        for n in range(routerdb.MIN_SAMPLES):
            self.placer.handle({"op": "done", "operation": f"learn-{digest}-{n}", "scheduler": "NEBIUS_1",
                                "outcome": "result", "command_digest": digest, "duration_s": secs, "exit_code": 0})
        self.placer.history.flush()

    def expect(self, digest: str, most: float, program: str = "") -> float | None:
        return self.placer.history.expected(placement.Step(timeout=most, digest=digest, value=30.0, program=program),
                                            "NEBIUS_1")

    def done(self, operation: str, digest: str, outcome: str, secs: float | None) -> dict:
        self.placer.handle({"op": "done", "operation": operation, "scheduler": "NEBIUS_1", "outcome": outcome,
                            "command_digest": digest, "duration_s": secs})
        self.placer.history.flush()
        lines = journal_lines(self.root / "router")
        return [r for r in map(json.loads, lines) if r["op"] == "done" and r["operation"] == operation][-1]

    def test_a_warm_box_takes_a_step_whose_expected_run_fits_its_life_though_its_timeout_does_not(self):
        #: no run recorded: its expected run is its timeout, which the box cannot hold (idle: a fresh one replaces it)
        self.assertTrue(self.placer.assess("NEBIUS_1", 1800, "long", 30.0).replace)
        self.learn("long", 120.0)
        option = self.placer.assess("NEBIUS_1", 1800, "long", 30.0)
        self.assertTrue(option.ok and option.warm and not option.replace, option.why)
        self.assertEqual(option.expected, 120.0)
        #: its timeout runs past the box's end: killed there, the margin before it
        self.assertAlmostEqual(option.cut_at, self.now + 600 - boxes.END_MARGIN_SECS)
        #: the money's worst case is its timeout as far as the box's end, where it is killed and the box bills no more
        self.assertAlmostEqual(option.worst, self.fakes["nebius"].cost(10, 10))
        #: a step that fits by its timeout too is not cut
        self.assertEqual(self.placer.assess("NEBIUS_1", 300, "long", 30.0).cut_at, 0.0)

    def test_a_warm_box_with_an_unseen_step_queued_wins_over_a_start(self):
        """A warm box with one unseen step placed (a 1200 s timeout) is the next step's choice over a box's start: an
        unseen test's expected run is its program's median there (`test-setup.sh`), so the box's queue is what such
        steps take, never their timeouts."""
        self.configure(nebius={"minutes": 150})
        self.warm("nebius", minutes=150, age=60)
        test = "external/bazel_tools/tools/test/test-setup.sh"
        for n in range(3):
            ran(self.placer, "NEBIUS_1", f"seen{n}", 40.0, n=1, program="test-setup.sh")
        self.assertEqual(self.expect("never-run", 3600, test), 40.0)
        #: a level coarser than the step's own digest never passes the step's own timeout
        self.assertEqual(self.expect("never-run", 30.0, test), 30.0)
        self.assertEqual(self.place(timeout=1200, operation="first", slots="8", command_digest="unseen-a",
                                    program=test), {"scheduler": "NEBIUS_1"})
        self.assertAlmostEqual(self.placer.reserved["first"].end - self.placer.reserved["first"].begin, 40.0)
        chosen = self.place(timeout=1800, operation="second", slots="8", command_digest="unseen-b", program=test)
        logged = [json.loads(line) for line in journal_lines(self.root / "router")]
        self.assertEqual(chosen, {"scheduler": "NEBIUS_1"}, logged[-1]["options"])
        nebius = next(o for o in logged[-1]["options"] if o["scheduler"] == "NEBIUS_1")
        self.assertAlmostEqual(nebius["queue_wait"], 40.0)

    def test_the_queue_and_the_life_are_the_placed_steps_expected_runs(self):
        self.configure(nebius={"minutes": 150})
        for n in range(3):
            self.learn(f"q{n}", 200.0)
        #: two 200 s runs of the whole box (its 4 slots) fit the 510 s left one after the other, each with an 1800 s
        #: timeout
        for n in range(2):
            self.assertEqual(self.place(timeout=1800, operation=f"op-{n}", slots="4", command_digest=f"q{n}"),
                             {"scheduler": "NEBIUS_1"})
        self.assertAlmostEqual(self.placer.reserved["op-1"].begin, self.now + 200)
        #: a third would begin at 400 s and end past it: refused there, naming the expected run
        option = self.placer.assess("NEBIUS_1", 1800, "q2", 30.0, need=4)
        self.assertFalse(option.ok)
        self.assertIn("before this step's expected run could end (400 s to begin, its expected run 200 s", option.why)
        self.assertIn("and 2 step(s) are placed on it", option.why)

    def test_a_fresh_box_fits_the_expected_run_and_cuts_the_timeout_at_its_end(self):
        self.configure(modal={"minutes": 15})
        option = self.placer.assess("MODAL_0", 1800, "fresh", 30.0)
        self.assertIn("a fresh box lives 900 s (minutes 15), short of its start 175 s, its queue 0 s, this step's "
                      "expected run 1800 s", option.why)
        ran(self.placer, "MODAL_0", "fresh", 300.0)
        option = self.placer.assess("MODAL_0", 1800, "fresh", 30.0)
        self.assertTrue(option.ok, option.why)
        self.assertAlmostEqual(option.cut_at, self.now + 900 - boxes.END_MARGIN_SECS)

    def test_a_step_killed_at_its_box_s_end_is_recorded_so_and_its_run_is_a_bound(self):
        self.learn("long", 120.0)
        self.assertEqual(self.place(timeout=1800, operation="op-1", command_digest="long"), {"scheduler": "NEBIUS_1"})
        held = self.placer.reserved["op-1"]
        self.assertAlmostEqual(held.cut_at, self.now + 510)
        #: let go once the box has ended, never held to its timeout
        self.assertAlmostEqual(held.until, self.now + 600 + placement.RESERVE_GRACE_SECS)
        self.now += 512
        #: a timeout before its own: the box's end killed it
        done = self.done("op-1", "long", "timeout", 512.0)
        self.assertEqual((done["cut_at_box_end"], done["timeout_s"]), (True, 1800))
        row = last_row(self.placer, "long")
        self.assertEqual((row["secs"], row["executor"], row["cut"], row["outcome"]), (512.0, "NEBIUS_1", 1, "timeout"))
        #: a bound, not a sample: at least twice the run it was allowed, never past its timeout
        self.assertEqual(self.expect("long", 1800), 1024.0)
        self.assertEqual(self.expect("long", 900), 900.0)
        #: whole runs longer than it move the median (120 s and 1500 s: 810 s), still under the bound
        self.learn("long", 1500.0)
        self.assertEqual(self.expect("long", 1800), 1024.0)

    def test_no_result_once_the_box_s_end_came_is_a_cut_too_and_a_timeout_of_its_own_is_not(self):
        self.learn("a", 120.0)
        self.learn("b", 120.0)
        self.place(timeout=1800, operation="op-a", command_digest="a")
        self.place(timeout=1800, operation="op-b", command_digest="b")
        self.now += 600
        done = self.done("op-a", "a", "fault", None)
        self.assertTrue(done["cut_at_box_end"])
        self.assertEqual(last_row(self.placer, "a")["cut"], 1)
        #: a step that ran to its own timeout ran its timeout: a run, not a cut
        done = self.done("op-b", "b", "timeout", 1800.0)
        self.assertNotIn("cut_at_box_end", done)
        self.assertEqual(last_row(self.placer, "b")["cut"], 0)


class BoxState(_Placement):
    def test_a_provider_with_no_box_is_cold_whatever_another_provider_s_box_is(self):
        from fsla_devtools.graph import gpu

        for kind in ("modal", "nebius"):
            del self.pool(kind).box
        gpu.write_state({"kind": "modal", "state": "running", "tunnel": os.getpid(), "box": {"id": "sb"}}, "modal")
        self.assertEqual(self.pool("nebius").box("nebius"), (None, False))
        self.assertTrue(self.pool("modal").box("modal")[1])


class UnitEvents(_Placement):
    """The router's view of a box unit is its pool's `UnitEvent`s alone: each change of the box in the router's memory,
    and its pool's starts. Here the pools read the router's real memory, not the test's states."""

    def setUp(self):
        super().setUp()
        for kind in ("modal", "nebius"):
            del self.pool(kind).box
        del self.placer.view

    def write(self, state: str | None, ident: str = "n-1", tunnel: int | None = None) -> None:
        from fsla_devtools.graph import gpu

        gpu.write_state(None if state is None else {"kind": "nebius", "state": state, "tunnel": tunnel,
                                                    "box": {"id": ident}}, "nebius")

    def group(self) -> placement.Group:
        group = placement.Group("k", scheduler="NEBIUS_1")
        self.placer.group_at["k"] = self.now
        return group

    def test_a_group_binds_at_up_is_kept_at_a_stop_and_lost_with_its_box_or_its_replacement(self):
        group = self.group()
        self.assertIsNone(self.placer._lost(group))
        self.assertIsNone(group.box)
        self.write("running", tunnel=os.getpid())
        self.assertEqual(self.placer.view("NEBIUS_1"), providers.UnitView("up", "n-1"))
        self.assertIsNone(self.placer._lost(group))
        self.assertEqual(group.box, "n-1")
        self.write("stopped")
        self.assertEqual(self.placer.view("NEBIUS_1").state, "stopped")
        self.assertIsNone(self.placer._lost(group), "a stopped box resumes: the same box")
        self.write("running", "n-2", tunnel=os.getpid())
        self.assertIn("replaced by n-2", self.placer._lost(group))
        group.box = "n-2"
        self.write(None, "n-2")
        self.assertEqual(self.placer.view("NEBIUS_1"), providers.UnitView("lost", None))
        self.assertIn("gone (no box)", self.placer._lost(group))

    def test_a_start_under_way_stays_starting_through_a_preemption_and_its_failure_faults_its_step_and_group(self):
        group = self.group()
        self.assertEqual(self.place(), {"scheduler": "MODAL_0"})
        pool = self.pool("nebius")
        self.now += 1
        proc = self.start("nebius", [], None)
        pool.starts["nebius"] = proc
        proc.ended.append(lambda: pool.start_failed("nebius"))
        pool.unit_event("nebius", "starting")
        self.write("stopped")
        self.assertEqual(self.placer.view("NEBIUS_1").state, "starting", "a box stopped by a preemption it retries")
        self.placer.reserved["op-1"].scheduler = "NEBIUS_1"
        self.placer.reserved["op-1"].at = self.now - 1
        self.assertEqual(self.placer.check({"operation": "op-1", "scheduler": "NEBIUS_1"}), {})
        proc.returncode = 3
        view = self.placer.view("NEBIUS_1")
        self.assertEqual((view.state, view.box), ("stopped", "n-1"))
        self.assertIn("its start failed (exit 3)", view.fault_why)
        self.assertIn("its start failed", self.placer.check({"operation": "op-1", "scheduler": "NEBIUS_1"})["fault"])
        group.box = None
        self.write(None)
        self.assertIn("start for it failed", self.placer._lost(group))

    def test_the_pools_of_one_account_hold_its_one_cap(self):
        nebius = self.pool("nebius")
        other = boxpool.BoxPool(list(nebius.entries.values()), 1.0, account=nebius.account)
        self.assertIs(other.account, nebius.account)
        other.quotes["q"] = (self.now, 7.5, "op-q", "c-1")
        nebius.quotes["r"] = (self.now, 2.5, "op-r", "c-2")
        self.assertEqual(nebius.account.holding(), 10.0)
        #: never the asking step's own quote
        self.assertEqual(nebius.account.holding("op-q"), 2.5)
        self.assertIs(self.placer.accounts["nebius"], nebius.account)


class Clock(_Placement):
    def test_a_clock_lock_step_goes_only_to_a_box_whose_agent_offers_the_clock_lock(self):
        self.warm("nebius")
        props = {"gpu_arch": "sm_90a", "gpu_clock_lock": "granted", "gpu_exclusive": "granted", "gpu_slots": "4"}
        option = self.placer.assess("NEBIUS_1", 30, "s", 30.0, 4, clock=True)
        self.assertIn("offers no clock lock", option.why)
        self.states["nebius"][0]["agent"] = {"ok": True, "offers": ["lock_gpu", "lock_clock"]}
        self.assertEqual(self.place(properties=props, candidates=["NEBIUS_1"]), {"scheduler": "NEBIUS_1"})


class Command(_Placement):
    def test_a_start_on_demand_names_the_command_and_no_task(self):
        self.assertEqual(self.place(headers={placement.COMMAND_HEADER: "abc123", placement.PID_HEADER: "4242"}),
                         {"scheduler": "MODAL_0"})
        self.assertEqual(self.started[0][1][-4:], ["--command", "abc123", "--pid", "4242"])
        self.assertNotIn("--task", self.started[0][1])
        #: a command with no header is still placed: no task owns a start
        self.configure()
        self.assertEqual(self.place(operation="op-2"), {"scheduler": "MODAL_0"})

    def test_each_place_is_logged_with_its_command_pid_needs_and_hold(self):
        self.place(headers={placement.COMMAND_HEADER: "abc123", placement.PID_HEADER: "4242",
                            placement.IDLE_HOLD_HEADER: "0"},
                   properties={"gpu_arch": "sm_90a", "gpu_slots": "1", "gpu_exclusive": "granted"})
        rows = [json.loads(x) for x in journal_lines(self.root / "router")]
        placed = next(r for r in rows if r["op"] == "place")
        self.assertEqual((placed["command"], placed["pid"], placed["needs"], placed["box"], placed["idle_hold_s"]),
                         ("abc123", "4242", ["gpu_exclusive"], "modal", 0))

    def test_the_idle_hold_flag_is_a_header_in_seconds_and_refused_out_of_range(self):
        self.assertEqual(placement.idle_hold_flags(["//a", "--gpu_idle_hold_min=2.5", "--x"]),
                         (["//a", "--x"], ["--remote_exec_header=x-fsla-idle-hold=150"]))
        self.assertEqual(placement.idle_hold_flags(["--", "--gpu_idle_hold_min=1"]),
                         (["--", "--gpu_idle_hold_min=1"], []))
        for bad in ("-1", "x", "99999", "300s"):
            with self.assertRaises(SystemExit) as refused:
                placement.idle_hold_flags([f"--gpu_idle_hold_min={bad}"])
            self.assertIn("minutes", str(refused.exception))

    def test_the_old_spellings_are_refused_naming_the_new_one(self):
        for old, new, call in (("--gpu_idle_hold=5", "--gpu_idle_hold_min", placement.idle_hold_flags),
                               ("--gpu_idle_hold", "--gpu_idle_hold_min", placement.idle_hold_flags),
                               ("--gpu_urgency=batch", "--gpu_urgency_dph", placement.urgency_flags),
                               ("--gpu_urgency=30", "--gpu_urgency_dph", placement.urgency_flags)):
            with self.assertRaises(SystemExit) as refused:
                call(["//a", old])
            self.assertIn(new, str(refused.exception))
            self.assertIn(old.split("=")[0], str(refused.exception))
        with self.assertRaises(SystemExit):
            placement.idle_hold_flags(["--gpu_idle_hold_min"])

    def test_the_front_door_says_what_it_understood(self):
        _, urgency = placement.urgency_flags(["--gpu_urgency_dph=30"])
        _, hold = placement.idle_hold_flags(["--gpu_idle_hold_min=5"])
        self.assertEqual(placement.understood(urgency, hold),
                         ["gpu: this command's time is valued at $30.00 an hour",
                          "gpu: a box this command's steps run on is held 5 min (300 s) after its last step"])
        _, batch = placement.urgency_flags(["--gpu_urgency_dph=batch"])
        self.assertEqual(placement.understood(batch, []), ["gpu: batch -- the cheapest money alone"])
        _, long = placement.idle_hold_flags(["--gpu_idle_hold_min=20"])
        self.assertEqual(placement.understood([], long),
                         ["gpu: a box this command's steps run on is held 20 min (1200 s) after its last step"])
        self.assertEqual(placement.understood([], []), [])

    def test_the_hold_in_force_says_why_it_differs_from_the_ask(self):
        event = {"provider": "nebius", "hold": 300, "asked": 300}
        self.assertEqual(placement.hold_in_force(300, event),
                         "gpu: the nebius box this command's steps run on is held 5 min (300 s) after its last step\n")
        cut = placement.hold_in_force(1200, {"provider": "nebius", "hold": 240, "asked": 1200})
        self.assertIn("held 4 min (240 s)", cut)
        self.assertIn("cut from the asked 20 min (1200 s) by the box's lifetime or the money left", cut)
        longer = placement.hold_in_force(60, {"provider": "modal", "hold": 600, "asked": 600})
        self.assertIn("the longer hold another command asked within the last hour", longer)
        self.assertIn("held 10 min (600 s)", longer)
        self.assertIn("settle", placement.hold_in_force(0, {"provider": "modal", "hold": 30, "asked": 0}))

    def test_a_start_carries_its_commands_idle_hold(self):
        self.place(headers={placement.COMMAND_HEADER: "abc123", placement.IDLE_HOLD_HEADER: "0"})
        self.assertEqual(self.started[0][1][-2:], ["--idle-hold", "0"])

    def test_a_start_on_demand_is_logged_for_its_command_with_its_need(self):
        self.place(headers={placement.COMMAND_HEADER: "abc123"},
                   properties={"gpu_arch": "sm_90a", "gpu_slots": "1", "gpu_exclusive": "granted"})
        rows = [json.loads(x) for x in journal_lines(self.root / "router")]
        start = next(r for r in rows if r["op"] == "start")
        self.assertEqual((start["command"], start["needs"], start["box"]),
                         ("abc123", ["gpu_exclusive"], "fsla-box-modal-<time>-abc123"))
        self.assertIn("gpu_exclusive", front_door.announcement(start))
        self.assertIn(start["provider"], front_door.announcement(start))


class Money(_Placement):
    def test_modal_is_priced_at_its_own_price_like_every_provider(self):
        #: Blake, 2026-12-10: its monthly credits are spend like any other, so no step of it is priced at 0
        listed = self.placer.assess("MODAL_0", 600, "s", 30.0)
        self.assertGreater(listed.money, 0.5)
        self.assertAlmostEqual(listed.money, MODAL_DPH / 3600.0 * (listed.start_billed + listed.expected))
        self.assertNotIn("credits", listed.price_source)

    def test_the_price_is_the_provider_s_cached_a_day_and_the_config_s_replaces_it(self):
        self.fakes["nebius"]._price = 2.0
        said = self.placer.refresh()
        self.assertTrue(any("nebius: price" in line and "2.0" in line for line in said))
        dph, source = self.pool("nebius").account.prices.get("nebius", self.placer.entries["NEBIUS_1"]["settings"],
                                             self.fakes["nebius"], self.now)
        self.assertEqual((dph, source.split(",")[0]), (2.0, "the fake's source"))
        self.configure(nebius={"price_dph": 1.25})
        self.assertEqual(self.placer.assess("NEBIUS_1", 30, "s", 30.0).price_dph, 1.25)

    def modal(self, **settings) -> box_modal.Modal:
        return box_modal.Modal(boxes.filled(boxes.schemas()["modal"], {"key_file": "/k", "log": str(self.root / "m.log"),
                                                                       "ssh_key": "/key", **settings}))

    def test_modal_s_rates_are_read_by_their_keys_in_the_shape_its_client_returns(self):
        #: T117/T128's live replies (tests/modal_rates.json): a Function's and a Sandbox's cpu and memory rates side by
        #: side, which a match by word read as "no single key" -- the price fell back to the estimate
        real = json.loads((Path(__file__).parent / "modal_rates.json").read_text())["rates"]
        provider = self.modal(gpu="L40S")
        self.assertEqual(provider.rate_keys(), {"gpu": "gpu_hour_cost_l40s", "cpu": "cpu_hour_cost_sandbox",
                                                "mem": "mem_gib_hour_cost_sandbox"})
        with mock.patch.object(provider, "call", return_value=(0, {"rates": real}, "")):
            found = provider.price()
        #: the sandbox's rates, dollars an hour by their names: the GPU's 1.95, four cores at 0.1419, 32 GiB at 0.024
        self.assertAlmostEqual(found.dph, 1.95 + 4 * 0.1419 + 32 * 0.024, places=4)
        self.assertEqual(found.source, "Modal's rates (Workspace.billing.rates)")
        #: the cost counts actual dollars at those rates once read (the settings' rates before)
        self.assertAlmostEqual(provider.cost(60, 60), found.dph, places=4)
        self.assertEqual(provider.price_read, found)
        self.assertEqual(self.modal(gpu="A100-80GB").rate_keys()["gpu"], "gpu_hour_cost_a100_80gb")
        self.assertIsNone(self.modal(gpu="none").rate_keys()["gpu"])

    def test_a_rate_modal_s_reply_lacks_is_the_settings_and_no_reply_is_the_estimate(self):
        real = json.loads((Path(__file__).parent / "modal_rates.json").read_text())["rates"]
        provider = self.modal(gpu="H100!", gpu_dph=3.95)
        #: the logged tails hold no H100 key: its rate the settings', the cores' and memory's Modal's own
        lacking = {k: v for k, v in real.items() if k != "gpu_hour_cost_h100"}
        with mock.patch.object(provider, "call", return_value=(0, {"rates": lacking}, "")):
            found = provider.price()
        self.assertAlmostEqual(found.dph, 3.95 + 4 * 0.1419 + 32 * 0.024, places=4)
        self.assertIn("absent from them: gpu_hour_cost_h100 (the settings' gpu_dph)", found.source)
        with mock.patch.object(provider, "call", return_value=(0, {"rates": {**lacking, "gpu_hour_cost_h100": "4.10"}}, "")):
            self.assertAlmostEqual(provider.price().dph, 4.10 + 4 * 0.1419 + 32 * 0.024, places=4)
        with mock.patch.object(provider, "call", return_value=(1, {}, "no token")):
            self.assertIn("estimate", provider.price().source)

    def test_nebius_s_spot_price_under_its_policy_s_cap_is_its_price(self):
        items = [{"compute_instance": {"platform": "gpu-h100-sxm"}, "price": {"value": "1.85"}, "region": "a"},
                 {"compute_instance": {"platform": "gpu-h100-sxm"}, "price": {"value": "2.10"}, "region": "b"},
                 {"compute_instance": {"platform": "gpu-h200-sxm"}, "price": {"value": "3.50"}}]
        self.assertEqual(box_nebius.spot_price(items, "gpu-h100-sxm"), 2.10)
        self.assertIsNone(box_nebius.spot_price(items, "gpu-b200"))
        provider = box_nebius.Nebius(boxes.filled(boxes.schemas()["nebius"], {
            "key_file": "/k", "image": "i", "policy": "p", "profile": "x", "project": "project-1", "subnet": "s",
            "log": str(self.root / "n.log"), "ssh_key": "/key"}))
        with mock.patch.object(provider, "cli", return_value=(0, json.dumps({"items": items}), "")):
            self.assertEqual(provider.price().dph, round(2.10 + 0.02, 4))
        with mock.patch.object(provider, "cli", return_value=(0, json.dumps({"items": [
                {"compute_instance": {"platform": "gpu-h100-sxm"}, "price": {"value": "9"}}]}), "")):
            self.assertEqual(provider.price().dph, round(2.50 + 0.02, 4))
        #: no billing contract named: nothing is reported, and it says why (every start is refused)
        self.assertIn("no billing_contract", provider.reported().why)
        #: THE EXPORT'S REPLY AS THE CLI PRINTS IT (recorded 2026-11-29, its URL a stand-in): the create's `--format`
        #: is the export's, so its reply is YAML; the export succeeded, its download a tar.gz of the FOCUS CSVs
        reply = ("metadata:\n  id: billingonetimeexport-e00dkr5y82n7x2fjkm\n  parent_id: contract-1\n"
                 '  created_at: "2026-11-29T22:22:33.490099Z"\nspec:\n  format: EXPORT_FORMAT_FOCUS_1_2_CSV\n'
                 "  start_period: 2026-11\n  end_period: 2026-11\nstatus:\n  state: ONE_TIME_EXPORT_STATE_SUCCESS\n"
                 "  download_url: https://storage.example/export.tar.gz?X-Amz-Expires=900&x-id=GetObject\n"
                 '  expires_at: "2026-12-06T22:22:33.490099Z"\n\n')
        self.assertEqual(box_nebius.export_reply(reply), ("billingonetimeexport-e00dkr5y82n7x2fjkm",
                                                          "https://storage.example/export.tar.gz?X-Amz-Expires=900&x-id=GetObject"))
        self.assertEqual(box_nebius.export_reply(reply.split("status:")[0]), ("billingonetimeexport-e00dkr5y82n7x2fjkm",
                                                                              None))
        csv = ("BilledCost,SubAccountId,ResourceId,ChargePeriodStart,ChargePeriodEnd\n"
               "1.25,project-1,computeinstance-a,2026-11-29 10:00:00,2026-11-29 11:00:00\n"
               "9.00,project-2,computeinstance-b,2026-11-29 10:00:00,2026-11-29 11:00:00\n")
        import io
        import tarfile

        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode="w:gz") as tar:
            for name in ("part-0.csv", "part-1.csv"):
                body = csv.encode()
                info = tarfile.TarInfo(name)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))

        class Reply(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        contracted = box_nebius.Nebius({**provider.s, "billing_contract": "contract-1"})
        with mock.patch.object(contracted, "cli", return_value=(0, reply, "waiting for operation ...\n")) as cli, \
                mock.patch("urllib.request.urlopen", return_value=Reply(packed.getvalue())):
            reported = contracted.reported()
        #: the project's rows of every CSV, before tax (the tax is no row of the project), as of the latest end
        self.assertEqual((reported.dollars, reported.as_of), (2.5, 1_795_950_000.0))
        #: its spend ever: the export runs from the contract's first month
        create = cli.call_args_list[0].args
        self.assertEqual(create[create.index("--start-period") + 1], box_nebius.BILLING_FROM)


class Timeout(unittest.TestCase):
    def test_a_test_s_timeout_is_reapi_s_a_device_action_s_its_property_else_the_default(self):
        self.assertEqual(placement.step_timeout({"timeout_s": 300}), 300)
        self.assertEqual(placement.step_timeout({"timeout_s": 0, "properties": {router.TIMEOUT: "1800"}}), 1800)
        self.assertEqual(placement.step_timeout({"timeout_s": 0, "properties": {}}), placement.DEFAULT_STEP_SECS)
        self.assertEqual(placement.step_timeout({"timeout_s": 2.0**64}), placement.DEFAULT_STEP_SECS)

    def test_the_front_door_s_urgency_is_a_header_never_an_action_s_key(self):
        rest, flags = placement.urgency_flags(["--gpu_urgency_dph=batch", "//x:y"])
        self.assertEqual((rest, flags), (["//x:y"], ["--remote_exec_header=x-fsla-time-value=0"]))
        rest, flags = placement.urgency_flags(["--gpu_urgency_dph=120", "//x", "--", "--gpu_urgency_dph=batch"])
        self.assertEqual((rest, flags), (["//x", "--", "--gpu_urgency_dph=batch"],
                                         ["--remote_exec_header=x-fsla-time-value=120"]))
        with self.assertRaises(SystemExit) as refused:
            placement.urgency_flags(["--gpu_urgency_dph=soon"])
        self.assertIn("dollars an hour", str(refused.exception))
        self.assertEqual(placement.time_value({"headers": {"x-fsla-time-value": "0"}}), 0.0)


class Holds(_Placement):
    """T320: a placed step's worst case holds its provider's budget (2026-12-02: session 6 was refused on every GPU step
    with $35 held by 34 steps whose Bazel clients were long gone). Each way a step can end releases it."""

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        self.configure()
        self.warm("nebius")
        self.gone: set[int] = set()
        self.placer.alive = lambda pid: pid not in self.gone

    def hold(self, operation: str, pid: int = 4242, timeout: float = 1800.0, slots: str = "1") -> dict:
        return self.place(timeout=timeout, operation=operation, slots=slots, headers={placement.PID_HEADER: str(pid)})

    def forty(self) -> None:
        """The warm Nebius box at $160 an hour: a 900 s step asking its four slots holds $40, alone on it."""
        self.fakes["nebius"].dph = 160.0

    def holding(self) -> float:
        return sum(r.worst for r in self.placer.reserved.values())

    def released(self) -> list[dict]:
        lines = journal_lines(self.root / "router")
        return [r for r in map(json.loads, lines) if r["op"] == "done" and r.get("outcome") == "released"]

    def test_a_step_that_ended_releases_its_hold(self):
        self.assertEqual(self.hold("a"), {"scheduler": "NEBIUS_1"})
        self.assertGreater(self.holding(), 0)
        self.placer.handle({"op": "done", "operation": "a", "scheduler": "NEBIUS_1", "outcome": "result",
                            "duration_s": 3.0})
        self.assertEqual(self.holding(), 0)

    def test_a_step_bazel_cancelled_releases_its_hold(self):
        """The Execute stream closed: the fork tells the placer `cancelled`, or `fault` for an attempt that failed."""
        for outcome in ("cancelled", "fault", "timeout"):
            self.hold(f"op-{outcome}")
            self.placer.handle({"op": "done", "operation": f"op-{outcome}", "scheduler": "NEBIUS_1",
                                "outcome": outcome, "error": "stream closed"})
        self.assertEqual(self.holding(), 0)
        self.assertEqual(self.placer.reserved, {})

    def test_a_hold_whose_client_is_gone_is_released_though_nothing_told_the_placer(self):
        """The fork's report was lost (its connect refused, EAGAIN): the Bazel client's process is gone."""
        self.hold("dead-1", pid=111)
        self.hold("dead-2", pid=111)
        self.hold("live", pid=222)
        self.gone.add(111)
        #: looked at again after CLIENT_LOOK_SECS, never on every place
        self.now += 1
        self.placer._expire()
        self.assertEqual(sorted(self.placer.reserved), ["dead-1", "dead-2", "live"])
        self.now += placement.CLIENT_LOOK_SECS
        self.placer._expire()
        self.assertEqual(sorted(self.placer.reserved), ["live"])
        why = self.released()
        self.assertEqual({r["operation"] for r in why}, {"dead-1", "dead-2"})
        self.assertEqual({r["released"] for r in why}, {"client_gone"})

    def test_a_refused_step_is_let_in_once_a_dead_clients_holds_are_released(self):
        self.forty()
        self.assertEqual(self.hold("a", pid=111, timeout=900.0, slots="4"), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.hold("b", pid=111, timeout=900.0, slots="4"), {"scheduler": "NEBIUS_1"})
        refused = self.hold("c", pid=222, timeout=900.0, slots="4")
        self.assertIn("refused", refused)
        self.assertIn("$80.00 held by placed steps", refused["refused"])
        self.gone.add(111)
        self.now += placement.CLIENT_LOOK_SECS + 1
        self.assertEqual(self.hold("c", pid=222, timeout=900.0, slots="4"), {"scheduler": "NEBIUS_1"})

    def test_a_hold_past_its_steps_timeout_is_released(self):
        self.hold("slow", timeout=100.0)
        self.now += 100 + placement.RESERVE_GRACE_SECS - 1
        self.placer._expire(force=True)
        self.assertIn("slow", self.placer.reserved)
        self.now += 2
        self.assertEqual(self.placer._expire(force=True), ["slow"])
        self.assertEqual(self.released()[-1]["released"], "expired")

    def test_a_restart_carries_no_hold_over_only_the_live_steps_hold(self):
        """The placer is rebuilt empty: the holds are the steps placed since, never the ones the old placer held."""
        for n in range(3):
            self.hold(f"old-{n}")
        self.assertEqual(len(self.placer.reserved), 3)
        with mock.patch.object(boxes, "provider", lambda kind, settings: self.fakes[kind]):
            fresh = placement.Placer(router.settings(), self.root / "router", now=lambda: self.now, starter=self.start)
        fresh._box = lambda kind: self.states.get(kind, (None, False))
        self.assertEqual(fresh.reserved, {})
        self.assertEqual(fresh.reap({})["in_flight"], 0)
        fresh.handle({"op": "place", "operation": "live", "candidates": ["NEBIUS_1"], "timeout_s": 30.0,
                      "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1"}, "command_digest": "s", "attempt": 0})
        #: the old placer's step ending is told to the new one: nothing held for it, nothing broken
        fresh.handle({"op": "done", "operation": "old-0", "scheduler": "NEBIUS_1", "outcome": "result"})
        self.assertEqual(sorted(fresh.reserved), ["live"])

    def test_the_reconcile_op_lets_go_the_stale_holds_and_counts_what_remains(self):
        self.hold("dead", pid=111)
        self.hold("live", pid=222)
        self.gone.add(111)
        answer = self.placer.handle({"op": "reap"})
        self.assertEqual((answer["released"], answer["in_flight"], answer["operations"]), (1, 1, ["dead"]))
        self.assertEqual(list(answer["holding"]), ["NEBIUS_1"])
        self.assertEqual(self.placer.handle({"op": "reap"})["released"], 0)

    def command_step(self, operation: str, command: str = "c-1", pid: int = 111, attempt: int = 0) -> dict:
        """A step of `command` (its front door `pid`), attempt `attempt`, asking the warm Nebius box's four slots: alone
        on it, its worst case $40 (`forty`)."""
        return self.place(timeout=900.0, operation=operation, attempt=attempt, slots="4",
                          headers={placement.PID_HEADER: str(pid), placement.COMMAND_HEADER: command})

    def account_holding(self) -> float:
        return self.pool("nebius").account.holding()

    def test_a_commands_own_placed_steps_hold_what_refuses_its_next_and_their_end_lets_it_go(self):
        """2026-12-15: a command's batch of 21 B200 steps was placed one by one on the box it started; the 17th was
        refused with $0.20 left, its 16 siblings placed 0.2 s before holding $9.58 -- read as other commands' stale
        holds. The refusal names what of the held money the step's own command holds; Bazel's cancel of the placed
        steps, or their client gone, ends every hold, in the router's and the account's count alike."""
        self.forty()
        self.assertEqual(self.command_step("a"), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.command_step("b"), {"scheduler": "NEBIUS_1"})
        refused = self.command_step("c")["refused"]
        self.assertIn("nebius: its provider has $20.00 left under its spend cap, this step's worst case $40.00", refused)
        self.assertIn("$80.00 held by placed steps, $80.00 of it by 2 step(s) of this step's own command", refused)
        self.assertEqual(self.account_holding(), self.holding())
        #: another command's step is told none of it is its own
        other = self.command_step("d", command="c-2", pid=222)["refused"]
        self.assertIn("$80.00 held by placed steps: ", other)
        #: Bazel cancels the placed steps (the build failed): every hold ends, in both counts
        for operation in ("a", "b"):
            self.placer.handle({"op": "done", "operation": operation, "scheduler": "NEBIUS_1", "outcome": "cancelled",
                                "error": "the operation's last watcher went before the attempt ended"})
        self.assertEqual((self.holding(), self.account_holding()), (0, 0))
        #: and a client gone with its steps placed: its holds end at the next look, in both counts
        self.assertEqual(self.command_step("e"), {"scheduler": "NEBIUS_1"})
        self.gone.add(111)
        self.now += placement.CLIENT_LOOK_SECS + 1
        self.placer._expire()
        self.assertEqual((self.holding(), self.account_holding()), (0, 0))

    def test_an_operation_placed_again_is_never_refused_for_its_own_earlier_hold(self):
        """A placed action is never refused for money its own placement holds: its next attempt, placed while its
        last attempt's hold stands (the fork's report of that attempt's end retried in the background), replaces that
        hold and is not held to it."""
        self.fakes["nebius"].dph = 240.0
        self.assertEqual(self.command_step("a"), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.command_step("a", attempt=1), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.account_holding(), 60.0)
        self.assertIn("refused", self.command_step("b"))

    def test_a_step_is_never_held_to_its_own_quote_at_another_pool_of_its_account(self):
        """The placer quotes a step at every pool owning a candidate, under its lock: a live quote of another pool of the
        account is the same step's, which is placed on one pool alone, so it holds nothing against its own price."""
        self.fakes["nebius"].dph = 240.0
        nebius = self.pool("nebius")
        other = boxpool.BoxPool(list(nebius.entries.values()), 1.0, account=nebius.account)
        self.addCleanup(nebius.account.pools.remove, other)
        other.quotes["q"] = (self.now, 60.0, "a", "c-1")
        self.assertEqual(self.command_step("a"), {"scheduler": "NEBIUS_1"})
        other.quotes["q"] = (self.now, 60.0, "x", "c-1")
        self.assertIn("$120.00 held by placed steps", self.command_step("b")["refused"])

    def test_status_and_the_placer_say_the_same_money(self):
        """`bazel --gpu status` (run in the router's process) says the money the placer refuses a step by: one
        computation (`spend.room`), the placed steps' holds counted -- it said $9.68 left where the placer refused
        with $0.20 left and $9.58 held."""
        from fsla_devtools.graph import gpu

        self.forty()
        self.command_step("a")
        self.command_step("b")
        refused = self.command_step("c", command="c-2", pid=222)["refused"]
        said = gpu._money("nebius", self.placer.entries["NEBIUS_1"]["settings"])
        self.assertTrue(said.startswith("nebius: $20.00 left under its spend cap ($0.00 spent of its $100.00 cap, "
                                        "$80.00 held by placed steps: "), said)
        self.assertIn(said.split("(", 1)[1].rstrip(")"), refused)

    def test_the_drain_counts_only_steps_whose_client_lives(self):
        self.hold("dead", pid=111)
        self.hold("live", pid=222)
        self.gone.add(111)
        self.assertEqual(self.placer.handle({"op": "drain", "on": True})["operations"], ["live"])

    def test_the_socket_takes_a_burst_of_connections(self):
        """The stream server's backlog of 5 refused the fork's connection at once under a burst (EAGAIN), losing its
        report of a cancelled step."""
        self.assertGreaterEqual(placement._Server.request_queue_size, 1024)


def run_in_order(capacities: dict, steps: list[tuple], order: list[int], behind: bool) -> float:
    """ONE WAY A UNIT RUNS ITS STEPS, each (`queue.shape_of`) run to its full timeout from 0, all ready then: at each end,
    the waiting steps looked at in `order`, each started where its slots are free -- every slot of a kind for one asking
    them all, every slot for a quiet one, which runs alone -- and, `behind`, one that does not fit holding back every
    later step asking a kind it asks (a queue in order, its drain), else passed by the ones that fit. The last end."""
    kinds = [k for k in ("gpu", "cpu") if capacities.get(k)]

    def asks(step: tuple) -> dict:
        secs, gpu, cpu, quiet = step
        return {k: capacities[k] for k in kinds} if quiet else \
            {k: v for k, v in (("gpu", min(gpu, capacities.get("gpu", 0))), ("cpu", min(cpu, capacities.get("cpu", 0))))
             if v > 0}

    free = {k: capacities[k] for k in kinds}
    waiting, running, now, last, alone = list(order), [], 0.0, 0.0, False
    while waiting or running:
        held: set = set()
        for i in list(waiting):
            need = asks(steps[i])
            if behind and (steps[i][3] and held or held & set(need)):
                held |= set(kinds) if steps[i][3] else set(need)
                continue
            fits = not alone and all(free[k] >= v for k, v in need.items()) and \
                (not steps[i][3] or all(free[k] == capacities[k] for k in kinds))
            if fits:
                for k, v in need.items():
                    free[k] -= v
                alone = alone or steps[i][3]
                running.append((now + steps[i][0], i))
                waiting.remove(i)
            elif behind:
                held |= set(kinds) if steps[i][3] else set(need)
        running.sort()
        now, i = running.pop(0)
        last = max(last, now)
        for k, v in asks(steps[i]).items():
            free[k] += v
        alone = alone and not steps[i][3]
    return last


class Reservation(_Placement):
    """A BOX'S RESERVATION (Blake, 2026-12-15: "Per box reservation is fine ... how does it account for like locks";
    then "Ok"): what its provider's spend cap holds for a box is the worst case of every step on it -- each run to its
    full timeout, laid on its slots as its queue runs them (a step asking every slot alone, the rest side by side) --
    at its price, plus a start where none is warm; a step's worst case is the increase it makes to that."""

    def setUp(self):
        super().setUp()
        self.warm("nebius")

    def holding(self) -> float:
        return round(self.pool("nebius").account.holding(), 4)

    def test_steps_asking_every_slot_run_one_after_another_in_the_reservation(self):
        for n in range(3):
            self.assertEqual(self.place(timeout=600, operation=f"x{n}", slots="4", candidates=["NEBIUS_1"]),
                             {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.holding(), self.fakes["nebius"].cost(30, 30))

    def test_shared_steps_run_side_by_side_up_to_the_box_s_slots(self):
        for n in range(4):
            self.place(timeout=600, operation=f"s{n}", candidates=["NEBIUS_1"])
        #: four steps of one slot on the box's four: one timeout's money, and the second to fourth added none
        self.assertEqual(self.holding(), self.fakes["nebius"].cost(10, 10))
        self.assertEqual([self.placer.reserved[f"s{n}"].worst for n in range(4)],
                         [self.fakes["nebius"].cost(10, 10), 0.0, 0.0, 0.0])
        #: the fifth waits for a slot: two timeouts, the latest any order can end
        self.place(timeout=600, operation="s4", candidates=["NEBIUS_1"])
        self.assertEqual(self.holding(), self.fakes["nebius"].cost(20, 20))

    def test_a_cold_box_holds_its_start_once_and_a_warm_one_no_more_than_its_end(self):
        self.states.pop("nebius")
        for n in range(4):
            self.place(timeout=600, operation=f"c{n}", candidates=["NEBIUS_1"])
        #: the start on demand under way, the box's configured 320 s billed once
        self.assertEqual(self.holding(), self.fakes["nebius"].cost((600 + 320) / 60, (600 + 320) / 60))
        self.assertEqual(len(self.started), 1)
        #: a warm box ending in 300 s bills no more than that, whatever its steps' timeouts
        self.warm("nebius", minutes=10, age=300)
        self.assertEqual(self.holding(), self.fakes["nebius"].cost(5, 5))

    def test_the_reservation_is_never_below_the_latest_end_of_any_order(self):
        """The property: for random sets of steps -- shared, asking every slot of a kind, quiet, CPU beside GPU -- the
        worst case is never below the last end of any order the unit may run them in, passed or queued behind."""
        import itertools
        import random
        from collections import Counter

        rng = random.Random(818)
        tight = 0
        for _ in range(1500):
            gpu, cpu = rng.randint(1, 5), rng.choice([0, 0, rng.randint(1, 4)])
            caps = {"gpu": gpu, "cpu": cpu}
            steps = []
            for _ in range(rng.randint(1, 6)):
                secs, pick = float(rng.choice([rng.randint(1, 20), 10 * rng.randint(1, 5)])), rng.random()
                steps.append((secs, 0, rng.randint(1, cpu), False) if cpu and pick < 0.15 else
                             (secs, gpu, 0, False) if pick < 0.25 else (secs, gpu, cpu, True) if pick < 0.3 else
                             (secs, rng.randint(1, gpu), 0, False))
            bound = queue.worst_span(caps, Counter(steps))
            orders = (itertools.permutations(range(len(steps))) if len(steps) <= 5 else
                      [rng.sample(range(len(steps)), len(steps)) for _ in range(120)])
            for order in orders:
                for behind in (False, True):
                    latest = run_in_order(caps, steps, list(order), behind)
                    self.assertLessEqual(latest, bound + 1e-9, (caps, steps, order, behind))
                    tight += latest == bound
        #: and it is reached: the bound is the latest end of some order for many of the sets
        self.assertGreater(tight, 100)

    def test_a_step_never_counts_its_own_hold_and_holds_end_with_their_steps(self):
        self.fakes["nebius"].dph = 240.0
        self.place(timeout=900, operation="a", slots="4", candidates=["NEBIUS_1"])
        self.assertEqual(self.holding(), 60.0)
        #: its next attempt replaces its hold: the same reservation, never two
        self.place(timeout=900, operation="a", slots="4", candidates=["NEBIUS_1"], attempt=1)
        self.assertEqual(self.holding(), 60.0)
        self.assertEqual(self.placer.reap({})["holding"], {"NEBIUS_1": 60.0})
        self.placer.handle({"op": "done", "operation": "a", "scheduler": "NEBIUS_1", "outcome": "result"})
        self.assertEqual((self.holding(), self.placer.reap({})["holding"]), (0.0, {}))


class WholePlan(_Placement):
    """A COMMAND'S PLAN CHECKED WHOLE (Blake, 2026-12-15: "Ok to check whole batch"; then "Ok"): its GPU steps' timeouts,
    sent with its plan, laid on the box the placer would use and held to the account's room before any box starts;
    refused, the command runs nothing; admitted, its steps place as they arrive and are never refused for money its own
    plan holds. 2026-12-15: a command's 21 oracle batches on a B200 box of four slots were placed one by one, each held
    to its whole timeout -- $13 against $9.78 of room -- the box started for the first and the 17th refused."""

    COMMAND = "c-plan"
    #: the 21 batches' stated timeouts (`action_timeout_s`), seconds
    BATCHES = [780.0] * 15 + [390.0] * 3 + [330.0, 360.0, 690.0]

    def setUp(self):
        super().setUp()
        #: the B200 box's price
        self.fakes["nebius"].dph = 3.281

    def schedule(self, timeouts: list[float] | None, need_set: str = "sm_90a") -> dict:
        request = {"op": "schedule", "command": self.COMMAND, "pid": os.getpid(), "steps": {need_set: 21},
                   "actions": {need_set: 21}}
        if timeouts is not None:
            request["timeouts"] = {need_set: timeouts}
        answer = self.placer.handle(request)
        #: its CPU work done: its batch goes at its first GPU step (`Placer._batch`)
        self.now += placement.CPU_SETTLE_SECS
        return answer

    def batch(self, n: int, timeout: float, command: str | None = None) -> dict:
        return self.place(timeout=timeout, operation=f"b{n}", candidates=["NEBIUS_1"],
                          headers={placement.COMMAND_HEADER: command or self.COMMAND,
                                   placement.PID_HEADER: str(os.getpid())})

    def room(self, dollars: float) -> None:
        for kind in ("modal", "nebius"):
            self.spent(kind, 100.0 - dollars)

    def cost(self, secs: float) -> float:
        return self.fakes["nebius"].cost(secs / 60, secs / 60)

    def test_the_measured_batch_fits_whole_where_its_steps_one_by_one_did_not(self):
        self.room(9.78)
        start = 320.0
        #: each step held to its whole timeout, the start once: what refused the 17th
        self.assertGreater(sum(self.cost(t) for t in self.BATCHES) + self.cost(start), 9.78)
        answer = self.schedule(self.BATCHES)
        #: admitted: its front door runs the command on nothing less (`plan.begin`)
        self.assertEqual((answer["planned"], answer["admitted"]), (21, True))
        #: laid on the box's four slots: at most (the slot-seconds less the longest)/4 + the longest, and its start
        laid = self.pool("nebius").account.planned[self.COMMAND]
        self.assertEqual(len(laid), 21)
        self.assertAlmostEqual(self.pool("nebius").account.holding(),
                               self.cost((sum(self.BATCHES) - 780) / 4 + 780 + start), places=3)
        record = [r for r in Scheduler.log(self) if r["op"] == "schedule"][-1]
        self.assertEqual((record["laid"]["sm_90a"]["unit"], record["admitted"]), ("NEBIUS_1", True))
        self.assertEqual(self.started, [])
        #: every step places as it arrives, none refused, the first starting the box
        for n, timeout in enumerate(self.BATCHES):
            self.assertEqual(self.batch(n, timeout), {"scheduler": "NEBIUS_1"}, n)
        self.assertEqual(len(self.started), 1)
        self.assertEqual(self.pool("nebius").account.planned[self.COMMAND], [])
        #: another command's step is held to what the batch holds: two hours alone on the box, past the $5.71 left
        other = self.place(timeout=7200, operation="o", candidates=["NEBIUS_1"], slots="4",
                           headers={placement.COMMAND_HEADER: "c-other"})
        self.assertIn("left under its spend cap", other.get("refused", ""))

    def test_a_plan_past_the_room_refuses_the_command_before_any_box_starts(self):
        self.room(2.0)
        answer = self.schedule(self.BATCHES)
        self.assertTrue(answer["whole"])
        self.assertIn("this command's plan of 21 GPU step(s) of sm_90a needs $", answer["refused"])
        self.assertIn("and its provider has $2.00 left under its spend cap", answer["refused"])
        self.assertNotIn(self.COMMAND, self.placer.plans)
        self.assertEqual((self.started, self.pool("nebius").account.planned), ([], {}))
        record = [r for r in Scheduler.log(self) if r["op"] == "schedule"][-1]
        self.assertEqual(record["refused"], answer["refused"])

    def test_a_plan_with_no_timeouts_is_checked_step_by_step_as_before(self):
        self.room(2.0)
        answer = self.schedule(None)
        #: recorded unchecked: never `admitted`, in its answer nor in its record
        self.assertEqual(answer["planned"], 21)
        self.assertNotIn("admitted", answer)
        self.assertNotIn("admitted", [r for r in Scheduler.log(self) if r["op"] == "schedule"][-1])
        self.assertEqual(self.pool("nebius").account.planned, {})
        placed = [self.batch(n, t) for n, t in enumerate(self.BATCHES)]
        #: each step's own increase held to the room: the first ones place, a later one is refused
        self.assertEqual(placed[0], {"scheduler": "NEBIUS_1"})
        self.assertIn("left under its spend cap", placed[-1].get("refused", ""))

    def test_a_plan_s_steps_laid_out_go_with_its_progress_and_its_end(self):
        self.room(50.0)
        self.schedule(self.BATCHES)
        account = self.pool("nebius").account
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 20}})
        #: one left: the longest kept
        self.assertEqual([one.secs for one in account.planned[self.COMMAND]], [780.0])
        self.placer.handle({"op": "unschedule", "command": self.COMMAND})
        self.assertEqual((account.planned, account.holding()), ({}, 0.0))


class Socket(_Placement):
    def test_the_router_s_requests_are_answered_on_the_socket_one_line_each_way(self):
        path = self.root / "router" / placement.SOCKET
        server = placement._Server(str(path), placement._Handler)
        server.placer = self.placer
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def ask(request: dict) -> dict:
            with socket.socket(socket.AF_UNIX) as s:
                s.connect(str(path))
                s.sendall((json.dumps(request) + "\n").encode())
                return json.loads(s.makefile().readline())

        self.warm("nebius")
        self.assertEqual(ask({"op": "place", "operation": "o", "candidates": ["MODAL_0", "NEBIUS_1"], "timeout_s": 30,
                              "properties": {}}), {"scheduler": "NEBIUS_1"})
        self.assertIn("no op", ask({"op": "nope"})["refused"])
        #: a placer that fails answers a refusal, never a hang
        with mock.patch.object(self.placer, "place", side_effect=ZeroDivisionError("x")):
            self.assertIn("the placer failed: ZeroDivisionError", ask({"op": "place"})["refused"])

    def test_a_socket_path_past_a_unix_socket_s_length_is_refused(self):
        with self.assertRaises(SystemExit):
            placement.socket_path(Path("/" + "x" * 120))


class Burst(_Placement):
    """T342 (2026-12-02: "router placer did not answer within 10 s" rejected four gates, and 2,190 BrokenPipeError
    tracebacks filled placer.log): a request is answered from memory. What reached the provider's API or the disk under
    the placer's lock -- the 2.5 MB history's write (90 ms every `HISTORY_WRITE_SECS`) -- is written by the upkeep
    thread. The deadline is the client's (`ask`'s 10 s)."""

    DEADLINE = 10.0

    def serve(self):
        path = self.root / "router" / placement.SOCKET
        server = placement._Server(str(path), placement._Handler)
        server.placer = self.placer
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return self.root / "router"

    def burst(self, folder: Path, steps: int, threads: int = 32) -> list[float]:
        """`steps` places over the socket by `threads` clients at once, every one still in flight (the live burst: 2,900
        placed in two seconds, their dones minutes after), then each one's done; each place's seconds."""
        waited: list[float] = []
        failed: list[str] = []
        self.phase: dict[str, float] = {}
        placed: dict[int, str | None] = {}

        def ask(first: int, op: str) -> None:
            for n in range(first, steps, threads):
                began = time.perf_counter()
                if op == "place":
                    answer = placement.ask(folder, {
                        "op": "place", "operation": f"b{n}", "candidates": ["MODAL_0", "NEBIUS_1"], "timeout_s": 30,
                        "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1"}, "command_digest": f"step-b{n}",
                        "attempt": 0, "tried": []}, timeout=self.DEADLINE)
                    waited.append(time.perf_counter() - began)
                    if "scheduler" not in answer:
                        failed.append(str(answer))
                    placed[n] = answer.get("scheduler")
                else:
                    placement.ask(folder, {"op": "done", "operation": f"b{n}", "scheduler": placed[n],
                                           "outcome": "result", "duration_s": 3.0, "command_digest": f"step-b{n}"},
                                  timeout=self.DEADLINE)

        for op in ("place", "done"):
            began = time.perf_counter()
            clients = [threading.Thread(target=ask, args=(i, op)) for i in range(threads)]
            for t in clients:
                t.start()
            for t in clients:
                t.join()
            self.phase[op] = time.perf_counter() - began
        self.assertEqual(failed, [])
        self.assertEqual(len(self.placer.reserved), 0)
        return sorted(waited)

    def test_places_plans_and_a_box_start_on_demand_at_once_never_wait_on_each_other(self):
        """The router of 2026-12-13 19:05 stopped placing while a box pool owned the starts: every request kind at once --
        places and dones from 32 clients, a command's plan, its settles and its end, the fork's checks -- while a box
        starts on demand in this process (the start holding its instance's lock, reading the router's memory of its box
        and asking the placer over the socket, as `gpu.start` does) and a minder reads its pool's memory. Each answers
        inside the client's deadline and no thread is left waiting."""
        from fsla_devtools.graph import gpu

        folder = self.serve()
        self.fake_boxes()
        started: list[threading.Thread] = []

        def start(kind, argv, log):
            proc = Started()

            def run() -> None:
                with boxctl.MEMORY.lock(kind):
                    gpu.write_state({"state": "starting", "box": {"id": "vm-1", "name": "b"}}, kind)
                    for _ in range(20):
                        placement.ask(folder, {"op": "box_state", "name": kind}, timeout=self.DEADLINE)
                        placement.ask(folder, {"op": "reap"}, timeout=self.DEADLINE)
                        time.sleep(0.01)
                    self.warm(kind, minutes=100000)
                proc.returncode = 0

            started.append(threading.Thread(target=run, daemon=True))
            started[-1].start()
            return proc

        for pool in self.placer.providers:
            if isinstance(pool, boxpool.BoxPool):
                pool.starter = start
        headers = {placement.COMMAND_HEADER: "c1", placement.PID_HEADER: str(os.getpid())}
        failed: list[str] = []
        stop = threading.Event()

        def planner() -> None:
            placement.ask(folder, {"op": "schedule", "command": "c1", "pid": os.getpid(), "steps": {"sm_90a": 400}},
                          timeout=self.DEADLINE)
            while not stop.is_set():
                placement.ask(folder, {"op": "settle", "command": "c1", "settled": {"sm_90a": 1}},
                              timeout=self.DEADLINE)
                placement.ask(folder, {"op": "check", "operation": "g0", "scheduler": "NEBIUS_1"},
                              timeout=self.DEADLINE)
                boxpool.book_of("nebius").pending("NEBIUS_1")
                boxpool.book_of("nebius").placed("NEBIUS_1")
            placement.ask(folder, {"op": "unschedule", "command": "c1"}, timeout=self.DEADLINE)

        def client(first: int) -> None:
            for n in range(first, 400, 32):
                try:
                    answer = placement.ask(folder, {
                        "op": "place", "operation": f"g{n}", "candidates": ["MODAL_0", "NEBIUS_1"], "timeout_s": 30,
                        "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1"}, "command_digest": f"step-g{n}",
                        "attempt": 1, "tried": [], "headers": headers}, timeout=self.DEADLINE)
                    if "scheduler" not in answer:
                        failed.append(str(answer))
                        continue
                    placement.ask(folder, {"op": "done", "operation": f"g{n}", "scheduler": answer["scheduler"],
                                           "outcome": "result", "duration_s": 3.0, "command_digest": f"step-g{n}"},
                                  timeout=self.DEADLINE)
                except Exception as error:  # noqa: BLE001 -- a request that did not answer is the failure counted
                    failed.append(f"{type(error).__name__}: {error}")

        plans = threading.Thread(target=planner, daemon=True)
        plans.start()
        clients = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(32)]
        for t in clients:
            t.start()
        for t in clients:
            t.join(60)
        stop.set()
        plans.join(60)
        for t in started:
            t.join(60)
        self.assertFalse([t for t in [*clients, plans, *started] if t.is_alive()], "a thread is still waiting")
        self.assertEqual(failed, [])
        self.assertTrue(started, "no box was started on demand")
        self.assertEqual(len(self.placer.reserved), 0)

    def test_a_burst_of_places_answers_every_one_inside_the_clients_deadline(self):
        folder = self.serve()
        self.warm("nebius", minutes=100000)
        #: a full window's history: 40,000 steps
        routerdb.insert_steps(self.placer.history.db, [
            {"at": self.now, "command_digest": f"old-{n}", "executor": "NEBIUS_1", "secs": 3.0, "outcome": "result",
             "cut": 0, "cpu": 0, "program": "python3", "mnemonic": f"M{n % 50}"} for n in range(40000)])
        self.placer.history.flush()
        began = time.perf_counter()
        #: 2,900 placed in two seconds was the live 12-02 burst
        waited = self.burst(folder, 2900)
        took = time.perf_counter() - began
        print(f"\nburst: {len(waited)} places in {self.phase['place']:.1f} s ({took:.1f} s with their dones); "
              f"place p50 {waited[len(waited) // 2] * 1e3:.1f} ms, p99 "
              f"{waited[int(len(waited) * .99)] * 1e3:.1f} ms, max {waited[-1] * 1e3:.1f} ms")
        #: the property is the client's deadline, not a millisecond bound (T369: one place of 2,900 waited 3.7 s on a shared
        #: CI runner, 32 client threads and the server on its few cores, where this box's worst is 50-150 ms): every place
        #: answered inside it (`ask` raises past it, `failed` is empty), and the burst's median is not the stall of a
        #: lock held across it -- the tests below gate the price read and the history write for that
        self.assertEqual(len(waited), 2900)
        self.assertLess(waited[-1], self.DEADLINE)
        self.assertLess(waited[len(waited) // 2], self.DEADLINE / 10)

    def test_a_place_costs_the_same_with_thousands_of_steps_in_flight(self):
        self.warm("nebius")
        costs = []
        for n in range(3000):
            self.now += 0.05
            began = time.perf_counter()
            self.place(operation=f"f{n}")
            costs.append(time.perf_counter() - began)
        early, late = sum(costs[100:600]) / 500, sum(costs[-500:]) / 500
        print(f"\nplace: {early * 1e3:.2f} ms at 100-600 in flight, {late * 1e3:.2f} ms at 2,500-3,000")
        self.assertLess(late, max(3 * early, 0.002))

    def test_the_queue_read_from_the_holders_in_order_is_the_queue_read_by_a_pass_over_them(self):
        import random

        rng = random.Random(3)
        for _ in range(3000):
            capacity, ready = rng.randint(1, 8), 100.0
            held = []
            for _ in range(rng.randint(0, 15)):
                begin = rng.uniform(50, 150)
                held.append((begin, begin + rng.choice([0, 1, 5, 20, 60]), rng.randint(0, min(3, capacity + 1))))
            need = rng.randint(1, capacity + 1)
            want = queue.queue_wait(capacity, need, queue.overdue_ends(capacity, held, ready), ready)
            ends = sorted((end, slots, str(i)) for i, (_, end, slots) in enumerate(held) if slots)
            begins = {str(i): begin for i, (begin, _, _) in enumerate(held)}
            got = queue.queue_wait_held(capacity, need, ends, begins.__getitem__, ready) if ends else 0.0
            self.assertAlmostEqual(got, want, msg=f"{capacity=} {need=} {held=}")

    def test_a_price_read_that_hangs_delays_no_place(self):
        folder = self.serve()
        self.warm("nebius")
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.fakes["nebius"].price = lambda: (gate.wait(60), boxes.Price(1.0, "the fake"))[1]
        slow = threading.Thread(target=self.placer.refresh, daemon=True)
        slow.start()
        began = time.perf_counter()
        for n in range(20):
            self.assertIn("scheduler", placement.ask(folder, {
                "op": "place", "operation": f"p{n}", "candidates": ["MODAL_0", "NEBIUS_1"], "timeout_s": 30,
                "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1"}}, timeout=self.DEADLINE))
        self.assertLess(time.perf_counter() - began, 2.0)
        self.assertTrue(slow.is_alive())

    def test_history_can_refresh_while_another_connection_owns_the_writer(self):
        history = self.placer.history
        history.record({"command_digest": "observed", "executor": "NEBIUS_1", "secs": 3.0, "outcome": "result"})
        history.flush()
        with contextlib.closing(routerdb.connect(history.folder)) as other:
            other.execute("BEGIN IMMEDIATE")
            history.estimates.clear()
            history.flush()
            self.assertEqual(history.estimates[routerdb.DIGEST, "observed"]["NEBIUS_1"], (3.0, 1))
            self.assertFalse(routerdb.estimates(history.db, history.now() + routerdb.WINDOW_SECS + 1))

    def test_a_history_write_holds_no_place(self):
        """The property, not a runner's milliseconds: a place is answered while the write is held mid-serialize."""
        self.warm("nebius")
        #: the served placer's journal has its thread (a record never waits on the writer a flush holds)
        self.placer.journal.start()
        self.placer.history.record({"command_digest": "old", "executor": "NEBIUS_1", "secs": 3.0, "outcome": "result"})
        inside, gate = threading.Event(), threading.Event()
        self.addCleanup(gate.set)
        real = routerdb.insert_steps

        def held(db, rows):
            if threading.current_thread().name == "router writer":
                inside.set()
                gate.wait(30)
            return real(db, rows)

        write = threading.Thread(target=self.placer.history.flush)
        with mock.patch.object(routerdb, "insert_steps", held):
            write.start()
            self.assertTrue(inside.wait(10))
            self.assertIn("scheduler", self.place(operation="during"))
            self.assertTrue(write.is_alive())
            gate.set()
            write.join()

    def test_a_client_gone_before_its_answer_is_said_once_and_leaves_no_traceback(self):
        folder = self.serve()
        self.warm("nebius")
        request = (json.dumps({"op": "place", "operation": "gone", "candidates": ["NEBIUS_1"], "timeout_s": 30,
                               "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1"}}) + "\n").encode()
        with redirect_stderr(io.StringIO()) as said:
            for _ in range(5):
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.connect(str(folder / placement.SOCKET))
                    sock.sendall(request)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
                with socket.socket(socket.AF_UNIX) as sock:
                    sock.connect(str(folder / placement.SOCKET))
            deadline = time.time() + 5
            while self.placer.left < 5 and time.time() < deadline:
                time.sleep(0.05)
        self.assertGreaterEqual(self.placer.left, 5)
        self.assertEqual(said.getvalue().count("a client left"), 1)
        self.assertNotIn("Traceback", said.getvalue())


class Drain(_Placement):
    """T315: a needed router restart waits for the steps in flight, bounded, and admits no new one meanwhile."""

    def serve(self):
        path = self.root / "router" / placement.SOCKET
        path.parent.mkdir(parents=True, exist_ok=True)
        server = placement._Server(str(path), placement._Handler)
        server.placer = self.placer
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return self.root / "router"

    def test_a_drain_counts_the_steps_in_flight_and_holds_a_new_one_until_it_ends(self):
        folder = self.serve()
        self.warm("nebius")
        self.assertEqual(self.place(operation="inflight")["scheduler"], "NEBIUS_1")
        self.assertEqual(placement.ask(folder, {"op": "drain", "on": True})["in_flight"], 1)
        answers = []
        held = threading.Thread(target=lambda: answers.append(self.place(operation="new")), daemon=True)
        held.start()
        held.join(0.5)
        self.assertTrue(held.is_alive(), "a new step is admitted while the router drains")
        #: the step in flight ends; a later attempt of work in flight is never held
        self.placer.handle({"op": "done", "operation": "inflight", "scheduler": "NEBIUS_1", "outcome": "result",
                            "seconds": 3.0})
        self.assertEqual(placement.ask(folder, {"op": "drain", "on": True})["in_flight"], 0)
        self.assertTrue(held.is_alive())
        placement.ask(folder, {"op": "drain", "on": False})
        held.join(5)
        self.assertEqual(answers[0]["scheduler"], "NEBIUS_1")

    def test_the_router_s_deadline_for_the_placer_outlasts_a_drain_s_hold(self):
        """T371: a `place` held while the router drains is answered when the drain ends, at most its bound and slack
        on; the fork's client gave up at its default 10 s (four runs of gate rejections, each inside a drain)."""
        self.assertGreater(placement.PLACE_ANSWER_SECS, placement.DRAIN_SECS + placement.DRAIN_SLACK_SECS)

    def test_the_restart_waits_for_the_step_in_flight_and_logs_it(self):
        folder = self.serve()
        self.warm("nebius")
        self.place(operation="inflight")
        threading.Timer(1.0, lambda: self.placer.handle({"op": "done", "operation": "inflight",
                                                         "scheduler": "NEBIUS_1", "outcome": "result"})).start()
        began = time.time()
        with redirect_stderr(io.StringIO()) as said:
            left = router.drain(folder, bound=30, poll=0.1)
        self.assertEqual(left, 0)
        self.assertGreaterEqual(time.time() - began, 0.9)
        self.assertIn("1 in flight", said.getvalue())
        self.assertIn("drained after", (folder / "drain.log").read_text())

    def test_the_drain_is_bounded_and_restarts_with_a_step_still_in_flight(self):
        folder = self.serve()
        self.warm("nebius")
        self.place(operation="stuck")
        with redirect_stderr(io.StringIO()):
            left = router.drain(folder, bound=0.5, poll=0.1)
        self.assertEqual(left, 1)
        self.assertIn("bound reached", (folder / "drain.log").read_text())

    def test_no_placer_to_drain_restarts_at_once(self):
        with redirect_stderr(io.StringIO()) as said:
            self.assertEqual(router.drain(self.root / "router", bound=30), 0)
        self.assertIn("no placer drains", said.getvalue())

    def test_a_placer_left_draining_admits_again_past_the_bound(self):
        self.warm("nebius")
        self.placer.handle({"op": "drain", "on": True})
        self.placer.drain_until = time.time() + 0.3
        began = time.time()
        self.assertEqual(self.place()["scheduler"], "NEBIUS_1")
        self.assertGreaterEqual(time.time() - began, 0.25)


#: the desk's card, as `machine.devices` names it, and a need set the stand-in box serves on the same architecture
CARD = {"name": "NVIDIA GeForce RTX 3080 Ti", "uuid": "GPU-2c48d680-1492-9fcd-4161-d9ef15b0f7bc", "driver": "610.88",
        "compute_cap": "8.6", "memory_mib": 12288}
SM86 = {"name": "sm86", "arch": "sm_86", "backend": "executor", "grants": ["gpu_exclusive"],
        "exec_properties": {"gpu_slots": "1"}}


class _Desk(_Placement):
    """A router whose desk runs steps on its one worker and its card (`router.desk_gpus`), beside a Nebius box."""

    def configure_desk(self, devices: list[dict] | None = None, **host):
        executors = [
            {"nebius": {"key_file": str(self.root / "nebius.json"), "image": "fsla-box", "policy": "p",
                        "profile": "bench", "project": "project-1", "subnet": "s",
                        "spend_cap_usd": 100.0, "log": str(self.root / "nebius.log"),
                        "ssh_key": str(self.root / "key"), "start_secs": {"create": 320, "resume": 320},
                        "idle_secs": 320},
             "platforms": ["h100", "sm86"]},
        ]
        value = declared({"port": 50351, "cache": [{"path": str(self.root / "tier"), "size_gb": 4}],
                          "executors": executors})
        value["desk"] = {**value["desk"], "platforms": ["host"], "slots": 2}
        doc = {"build_cache": str(self.root / "cache"), "agent_dir": fake_agent.locks_agent(self), "remote": "router",
               "router": value, "gpu_platforms": [H100, SM86], "devices": [CARD] if devices is None else devices,
               "remote_exec_properties": {"OSFamily": "Linux", "container-image": f"docker://{router.box_image()}"},
               **host}
        config.write(doc, self.root)
        config.reload()
        with mock.patch.object(boxes, "provider", lambda kind, settings: self.fakes[kind]):
            self.placer = placement.Placer(router.settings(), self.root / "router", now=lambda: self.now,
                                           starter=self.start, watch=config.file("router"))
        self.fake_boxes()

    def gpu(self, operation: str = "g-1", arch: str = "sm_86", grants: tuple = ("gpu_exclusive",),
            timeout: float = 60.0) -> dict:
        props = {"gpu_arch": arch, "gpu_image": router.box_image(), "gpu_slots": "1",
                 **dict.fromkeys(grants, "granted")}
        return self.placer.handle({"op": "place", "operation": operation, "candidates": ["DESK", "NEBIUS_0"],
                                   "timeout_s": timeout, "properties": props, "command_digest": f"step-{operation}",
                                   "attempt": 0, "tried": []})

    def option(self, scheduler: str) -> dict:
        return next(o for o in self.log()[-1]["options"] if o["scheduler"] == scheduler)

    def log(self) -> list[dict]:
        return [json.loads(line) for line in journal_lines(self.root / "router")
                if json.loads(line)["op"] == "place"]


class DeskCards(_Desk):
    """Blake, 2026-11-29: under the router the desk is one more provider, offering each listed card's architecture and
    capabilities, placed by cost like any provider (no money, warm); the busy desk priced by its queue's wait; and
    2026-12-02: the desk runs ONE worker -- all its cores, one memory part, every card offered -- GPU steps serialized
    per card by the GPU lock, CPU steps sharing by the per-action memory accounting."""

    def test_a_plan_s_need_set_a_desk_card_serves_is_laid_on_no_box(self):
        """A step the desk's card serves may run there at no money: its plan's check lays it on no box; a set only a box
        serves is laid there and held to its room."""
        self.configure_desk()
        self.spent("nebius", 99.0)
        answer = self.placer.handle({"op": "schedule", "command": "c-desk", "pid": os.getpid(),
                                     "steps": {"sm_86+gpu_exclusive": 3, "sm_90a": 1},
                                     "timeouts": {"sm_86+gpu_exclusive": [3600.0] * 3, "sm_90a": [600.0]}})
        self.assertEqual(answer["planned"], 4)
        self.assertEqual([one.need_set for one in self.pool("nebius").account.planned["c-desk"]], ["sm_90a"])

    def test_a_step_its_card_serves_goes_to_the_desk_at_no_money_over_a_warm_box(self):
        self.configure_desk()
        self.warm("nebius")
        self.assertEqual(self.gpu(), {"scheduler": "DESK"})
        desk = self.option("DESK")
        self.assertEqual((desk["money"], desk["start_wait"], desk["queue_wait"], desk["card"]), (0.0, 0.0, 0.0, 0))
        self.assertIn("RTX 3080 Ti", desk["price_source"])
        self.assertEqual(self.placer.reserved["g-1"].card, 0)
        #: a desk without a card runs no GPU work
        self.configure_desk(devices=[])
        self.gpu("g-2")
        self.assertIn("it has no GPU", self.option("DESK")["why"])

    def test_no_step_is_placed_where_one_of_its_needs_cannot_be_served(self):
        """THE ROUTER IS THE FIRST LAYER (Blake, 2026-11-29: "ideally the router should guarantee this doesn't happen,
        but it's good to have multiple layers of trust"; the worker refuses the rest): for every need set, the
        executors the route sends it to and the placer takes are only those that offer every need -- the desk a card
        of its architecture and grants, a box a platform granting them (its clock lock only where its host agent
        offers it), never BuildBuddy GPU work."""
        import itertools

        from fsla_devtools import needs
        from fsla_devtools.graph import platforms

        self.configure_desk()
        routes = router.routes(router.settings())
        for agent in ([], ["lock_clock"]):
            self.warm("nebius")
            self.states["nebius"][0]["agent"] = {"ok": True, "offers": ["gpu_lock", "quiet_lock", *agent]}
            for arch, picked in itertools.product(("sm_86", "sm_90a"), itertools.product((0, 1), repeat=4)):
                grants = [g for g, on in zip(platforms.GRANTS, picked, strict=True) if on]
                if "gpu_clock_lock" in grants and "gpu_exclusive" not in grants:
                    continue
                props = {"gpu_arch": arch, "gpu_image": router.box_image(), "gpu_slots": "1",
                         **dict.fromkeys(grants, router.GRANTED)}
                route = next((r for r in routes if r["match"].items() <= props.items()), None)
                if route is None:
                    continue
                step = self.placer.step({"properties": props, "timeout_s": 60, "command_digest": "x"})
                for scheduler in route["place"]:
                    option = self.placer._assess(scheduler, step)
                    if not option.ok:
                        continue
                    entry = self.placer.entries[scheduler]
                    if entry["kind"] == placement.DESK:
                        card = entry["cards"][option.card]
                        offers = [card["arch"], *card["grants"]]
                    elif entry["kind"] == placement.BUILDBUDDY:
                        offers = []
                    else:
                        offers = [w for p in entry["platforms"] if p["properties"].items() <= props.items()
                                  for w in (p["properties"][router.ARCH_PROPERTY],
                                            *(k for k, v in p["properties"].items() if v == router.GRANTED))]
                        offers = [w for w in offers if w != "gpu_clock_lock" or "lock_clock" in agent]
                    self.assertEqual(needs.unmet([arch, *grants], offers), [],
                                     (scheduler, arch, grants, agent, route["match"]))

    def test_a_step_its_card_cannot_serve_is_refused_there_naming_why(self):
        self.configure_desk()
        self.warm("nebius")
        self.assertEqual(self.gpu(arch="sm_90a", grants=()), {"scheduler": "NEBIUS_0"})
        self.assertIn("its card (NVIDIA GeForce RTX 3080 Ti) is sm_86, the step needs sm_90a",
                      self.option("DESK")["why"])
        #: a grant the card lacks (no agent here offers the clock lock) is refused too; a quiet host the card serves
        #: (the machine's agent offers its quiet lock), the whole desk drained for it
        refused = self.gpu(operation="g-2", grants=("gpu_exclusive", "gpu_clock_lock"))["refused"]
        self.assertIn("desk: its card offers no gpu_clock_lock (it grants gpu_exclusive, host_quiet)", refused)
        #: a CPU step placed on the desk, held by the router and by the desk's own queue
        busy = placement.Reserved("cpu", "DESK", "desk", 0.0, self.now + 4000, 0, slots=0, begin=self.now - 60,
                                  end=self.now + 300, cpu=1)
        self.held(busy)
        self.gpu(operation="g-3", grants=("gpu_exclusive", "host_quiet"))
        desk = self.option("DESK")
        self.assertTrue(desk["ok"], desk["why"])
        self.assertAlmostEqual(desk["queue_wait"], 300.0)
        #: while it runs it holds the desk whole: a CPU step waits for it
        held = self.placer.reserved["g-3"]
        self.assertTrue(held.quiet)
        cpu = self.placer.step({"properties": {"OSFamily": "Linux"}, "timeout_s": 60, "command_digest": "c"})
        self.assertGreaterEqual(self.placer._assess("DESK", cpu).queue_wait, held.end - self.now - 1e-6)
        self.placer.reserved.pop("g-3", None)
        del self.placer.reserved["cpu"]
        #: and with nothing else to take it, the refusal names the card's reason
        refused = self.placer.handle({"op": "place", "operation": "g-4", "candidates": ["DESK"],
                                      "timeout_s": 60, "properties": {"gpu_arch": "sm_90a"}, "attempt": 0})
        self.assertIn("desk: its card (NVIDIA GeForce RTX 3080 Ti) is sm_86", refused["refused"])

    def test_two_exclusive_steps_queue_on_the_one_card_and_the_second_is_priced_by_its_wait(self):
        self.configure_desk()
        ran(self.placer, "DESK", "step-g-1", 300.0)
        ran(self.placer, "DESK", "step-g-2", 300.0)
        self.assertEqual(self.gpu("g-1"), {"scheduler": "DESK"})
        #: an exclusive step asks every slot of the card (the GPU lock's shared holders): the second waits the first's
        #: expected run, priced at the time value, and still costs less than a cold box's start
        self.assertEqual(self.gpu("g-2"), {"scheduler": "DESK"})
        self.assertAlmostEqual(self.option("DESK")["queue_wait"], 300.0)
        #: a shared step asks one slot, free only once both have run: 600 s of waiting, so a cold box takes it
        self.assertEqual(self.gpu("s-1", grants=()), {"scheduler": "NEBIUS_0"})
        self.assertAlmostEqual(self.option("DESK")["queue_wait"], 600.0)

    def test_cpu_steps_beside_a_gpu_step_wait_for_its_slots_never_and_share_its_memory(self):
        """THE ONE WORKER (Blake, 2026-12-02): a GPU step holds its card's slots alone, so CPU steps take the CPU slots
        beside it at once; its memory is the one part's, so a CPU step that does not fit beside it waits."""
        self.configure_desk()
        ran(self.placer, "DESK", "step-g-1", 300.0)
        self.assertEqual(self.gpu("g-1"), {"scheduler": "DESK"})
        cpu = self.placer.step({"properties": {"OSFamily": "Linux"}, "timeout_s": 60, "command_digest": "c"})
        option = self.placer._assess("DESK", cpu)
        self.assertEqual((option.ok, option.queue_wait, option.card), (True, 0.0, -1))
        #: the GPU step held a slot's share of the one part: the part over the worker's actions at once (2 CPU slots
        #: and the card's 2)
        entry = self.placer.entries["DESK"]
        self.assertEqual(entry["inflight"], 4)
        self.assertEqual(self.placer.reserved["g-1"].memory, entry["capacities"]["memory"] // 4)
        whole = entry["capacities"]["memory"] * placement.MEMORY_UNIT_MB
        big = self.placer.step({"properties": {"OSFamily": "Linux", "EstimatedMemory": f"{whole - 256}MB"},
                                "timeout_s": 60, "command_digest": "big"})
        self.assertAlmostEqual(self.placer._assess("DESK", big).queue_wait, 300.0)

    def test_a_step_queues_on_the_serving_card_that_frees_first(self):
        """Two cards of one kind in the one worker: an exclusive step on card 0 leaves card 1 free, so the next is
        queued on card 1 at once; a step naming the card (`gpu_card`) only on a card of that model."""
        twin = {**CARD, "uuid": "GPU-twin"}
        self.configure_desk(devices=[CARD, twin])
        self.assertEqual([c["uuid"] for c in self.placer.entries["DESK"]["cards"]], [CARD["uuid"], "GPU-twin"])
        ran(self.placer, "DESK", "step-g-1", 300.0)
        self.gpu("g-1")
        self.assertEqual((self.option("DESK")["card"], self.placer.reserved["g-1"].card), (0, 0))
        self.gpu("g-2")
        self.assertEqual((self.option("DESK")["card"], self.option("DESK")["queue_wait"]), (1, 0.0))
        #: the third waits for the card that frees first: card 1's step, its expected run its 60 s timeout
        self.gpu("g-3")
        self.assertEqual(self.option("DESK")["card"], 1)
        self.assertAlmostEqual(self.option("DESK")["queue_wait"], 60.0)
        named = self.placer.step({"properties": {"gpu_arch": "sm_86", "gpu_card": "h100"}, "timeout_s": 60,
                                  "command_digest": "n"})
        self.assertIn("no card of it serves the step: card 0: the step names the card h100",
                      self.placer._assess("DESK", named).why)

    def test_the_one_worker_counts_a_large_need_and_refuses_one_past_its_part(self):
        """The sanitizer's large need (fsla's `//tests:sanitizer`) on the desk's one worker of 6 GiB: it holds 4 GiB
        of it, so a second step stating 3 GiB waits for it on the card; one stating 8 GiB is no candidate there."""
        self.configure_desk()
        router_ = config.merged(self.root)
        router_["router"]["desk"]["memory_gb"] = 6
        config.write(router_, self.root)
        config.reload()
        with mock.patch.object(boxes, "provider", lambda kind, settings: self.fakes[kind]):
            self.placer = placement.Placer(router.settings(), self.root / "router", now=lambda: self.now,
                                           starter=self.start)
        self.fake_boxes()
        self.assertEqual(self.placer.entries["DESK"]["capacities"]["memory"], 24)

        def step(operation, memory):
            props = {"gpu_arch": "sm_86", "gpu_image": router.box_image(), "gpu_slots": "1",
                     "EstimatedMemory": memory}
            return self.placer.handle({"op": "place", "operation": operation, "candidates": ["DESK"],
                                       "timeout_s": 600, "properties": props, "command_digest": f"step-{operation}",
                                       "attempt": 0, "tried": []})

        self.assertEqual(step("sanitizer", "4GB"), {"scheduler": "DESK"})
        self.assertEqual(self.placer.reserved["sanitizer"].memory, 16)
        self.assertEqual(step("beside", "3GB"), {"scheduler": "DESK"})
        self.assertAlmostEqual(self.option("DESK")["queue_wait"], 600.0)
        refused = step("past", "8GB")
        self.assertIn("needs 8192 MB of memory (EstimatedMemory), more than this worker's whole part of the machine's "
                      "memory budget, 6144 MB", refused["refused"])

    def test_the_desk_s_cards_need_no_device_of_one_kind(self):
        #: a machine may list GPUs of different kinds: every card the one worker's
        other = {**CARD, "name": "NVIDIA H100 80GB HBM3", "uuid": "GPU-1", "compute_cap": "9.0"}
        self.configure_desk(devices=[CARD, other])
        cards = router.desk_gpus(router.settings(), offered=[])
        self.assertEqual([(c["index"], c["arch"], c["card"]) for c in cards],
                         [(0, "sm_86", "rtx_3080_ti"), (1, "sm_90a", "h100")])
        self.gpu(arch="sm_90a", grants=())
        self.assertEqual(self.option("DESK")["card"], 1)


class MarginalMoney(_Placement):
    def test_a_step_inside_a_box_s_idle_window_pays_the_extension_of_its_idle_end(self):
        #: T118's finding: a step inside the idle window was free, though the minder restarts the hold after it -- a
        #: box kept up by a stream of steps was never charged its holds. Now: (new idle end - old idle end) x price
        self.configure(nebius={"idle_secs": 300})
        self.warm("nebius", minutes=720, age=30)
        ran_done(self.placer, "NEBIUS_1", "step-op-1", 100.0)
        option = self.placer.assess("NEBIUS_1", 600, "step-op-1", 30.0)
        #: its idle end was now + 300 s; after the step it is now + 100 s + 300 s
        self.assertAlmostEqual(option.extends, 100.0)
        self.assertAlmostEqual(option.money, option.price_dph / 3600 * 100.0)
        #: a box whose idle end has passed ends now: the step extends it by its run and the hold after it
        self.pool("nebius").last_end["nebius"] = self.now - 1000
        self.assertAlmostEqual(self.placer.assess("NEBIUS_1", 600, "step-op-1", 30.0).extends, 400.0)


class Reload(_Desk):
    def test_a_settings_change_reaches_a_running_placer(self):
        self.configure_desk()
        self.warm("nebius")
        self.gpu("g-1", arch="sm_90a", grants=())
        self.assertAlmostEqual(self.option("NEBIUS_0")["price_dph"], NEBIUS_DPH)
        #: the machine config's price changes, the placer not restarted: the next step sees it
        doc = config.merged(self.root)
        doc["router"]["executors"][0]["nebius"]["price_dph"] = 9.5
        config.write(doc, self.root)
        self.placer.watched = (0.0, self.placer.watched[1])
        with mock.patch.object(boxes, "provider", lambda kind, settings: self.fakes[kind]):
            self.gpu("g-2", arch="sm_90a", grants=())
        self.assertEqual(self.option("NEBIUS_0")["price_dph"], 9.5)
        self.assertIn("the machine config (price_dph)", self.option("NEBIUS_0")["price_source"])
        reloads = [json.loads(line) for line in journal_lines(self.root / "router")
                   if json.loads(line)["op"] == "reload"]
        self.assertEqual(len(reloads), 1)
        #: a config the placer refuses leaves the settings as they were
        config.file("router").write_text("{not json")
        self.placer.watched = (0.0, self.placer.watched[1])
        self.gpu("g-3", arch="sm_90a", grants=())
        self.assertEqual(self.option("NEBIUS_0")["price_dph"], 9.5)


if __name__ == "__main__":
    unittest.main()


class CpuWork(_Placement):
    """Blake, 2026-11-29: every executor is a provider offering the platforms it runs -- the desk CPU at 0, BuildBuddy
    CPU at its plan's price, a box CPU at its price, marginal -- and the router places every step, CPU and GPU, by the
    same total cost, with a data-movement term from the reach table (the fork's survey, `absent`)."""

    def configure_cpu(self, desk: dict | None = None, bb: dict | None = None, nebius_host: bool = True):
        (self.root / "bb.key").write_text("")
        (self.root / "bb.key").chmod(0o600)
        executors = [
            {"buildbuddy": {"key_file": str(self.root / "bb.key"), **(bb or {})}, "platforms": ["host"]},
            {"nebius": {"key_file": str(self.root / "nebius.json"), "image": "fsla-box", "policy": "p",
                        "profile": "bench", "project": "project-1", "subnet": "s",
                        "spend_cap_usd": 100.0, "log": str(self.root / "nebius.log"),
                        "ssh_key": str(self.root / "key")},
             "platforms": ["host", "h100"] if nebius_host else ["h100"]},
        ]
        value = declared({"port": 50351, "cache": [{"path": str(self.root / "tier"), "size_gb": 4},
                                                   {"buildbuddy": {"key_file": str(self.root / "bb.key"),
                                                                   "providers_key_file": str(self.root / "bb.key")}}],
                          "executors": executors})
        value["desk"] = {**value["desk"], "platforms": ["host"], "slots": 2, **(desk or {})}
        host = {"build_cache": str(self.root / "cache"), "agent_dir": fake_agent.locks_agent(self), "remote": "router",
                "router": value, "gpu_platforms": [H100],
                "remote_exec_properties": {"OSFamily": "Linux", "container-image": f"docker://{router.box_image()}"}}
        config.write(host, self.root)
        config.reload()
        with mock.patch.object(boxes, "provider", lambda kind, settings: self.fakes[kind]):
            self.placer = placement.Placer(router.settings(), self.root / "router", now=lambda: self.now,
                                           starter=self.start)
        self.fake_boxes()

    def cpu(self, operation: str = "c-1", absent: dict | None = None, timeout: float = 0.0, **more) -> dict:
        return self.placer.handle({"op": "place", "operation": operation, "candidates": ["DESK", "BUILDBUDDY",
                                                                                          "NEBIUS_0"],
                                   "timeout_s": timeout, "command_digest": f"cpu-{operation}", "attempt": 0,
                                   "tried": [], "properties": {"OSFamily": "Linux"}, "absent": absent or {}, **more})

    def lacking(self, bb_bytes: int, others: int = 0, **up) -> dict:
        def one(n):
            return {"blobs": 3 if n else 0, "bytes": n, "reads_up": up.get("reads_up", True),
                    "copy_to_up": up.get("copy_to_up", True)}
        return {"BUILDBUDDY": one(bb_bytes), "DESK": one(others), "NEBIUS_0": one(others)}

    def test_the_router_places_cpu_work_among_the_desk_buildbuddy_and_a_box_that_runs_it(self):
        self.configure_cpu()
        [cpu] = [r for r in router.routes(router.settings()) if "OSFamily" in r["match"]]
        self.assertEqual(cpu, {"match": {"OSFamily": "Linux", "container-image": f"docker://{router.box_image()}"},
                               "place": ["DESK", "BUILDBUDDY", "NEBIUS_0"]})
        [gpu] = [r for r in router.routes(router.settings()) if "gpu_arch" in r["match"]]
        #: the desk is every GPU route's first candidate: its cards' GPU work, and CPU work (a test's XML spawn)
        self.assertEqual(gpu["place"], ["DESK", "NEBIUS_0"])

    def test_an_idle_desk_takes_cpu_work_at_zero_and_a_full_one_hands_it_to_buildbuddy(self):
        self.configure_cpu()
        self.assertEqual(self.cpu("a", self.lacking(0)), {"scheduler": "DESK"})
        self.assertEqual(self.cpu("b", self.lacking(0)), {"scheduler": "DESK"})
        #: the desk's two slots are held (the steps' expected run: their timeout, the default hour, none recorded)
        self.assertEqual(self.cpu("c", self.lacking(0)), {"scheduler": "BUILDBUDDY"})
        self.placer.handle({"op": "done", "operation": "a", "scheduler": "DESK", "outcome": "result",
                            "command_digest": "cpu-a", "duration_s": 2.0})
        self.assertEqual(self.cpu("d", self.lacking(0)), {"scheduler": "DESK"})

    def test_a_box_up_and_idle_soaks_up_cpu_work_whose_inputs_buildbuddy_lacks(self):
        self.configure_cpu(desk={"slots": 1})
        self.cpu("hold-the-desk")
        self.warm("nebius", minutes=720, age=30)
        #: 200 MB BuildBuddy lacks: 20 s of the home link at $30 an hour; the box's next 10 s are inside its idle hold,
        #: and still move its idle end by their 10 s (the minder restarts the hold after the step): that is its money
        ran_done(self.placer, "NEBIUS_0", "cpu-c-1", 10.0)
        self.assertEqual(self.cpu(absent=self.lacking(200_000_000)), {"scheduler": "NEBIUS_0"})
        [option] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "NEBIUS_0"]
        self.assertAlmostEqual(option["extends"], 10.0)
        self.assertAlmostEqual(option["money"], option["price_dph"] / 3600 * 10.0)
        [bb] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "BUILDBUDDY"]
        self.assertAlmostEqual(bb["transfer"], 20.0)

    def test_cpu_work_stays_on_buildbuddy_when_the_box_would_cost_money(self):
        self.configure_cpu(desk={"slots": 1})
        self.cpu("hold-the-desk")
        #: the box up for an hour with nothing run since its worker started: its idle hold long passed, so a step
        #: there extends its life by the whole step; BuildBuddy holds every input
        self.warm("nebius", minutes=720, age=3600)
        self.assertEqual(self.cpu(absent=self.lacking(0), timeout=600), {"scheduler": "BUILDBUDDY"})
        [option] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "NEBIUS_0"]
        self.assertGreater(option["extends"], 0)
        self.assertGreater(option["money"], 0)

    def test_cpu_work_never_starts_a_box(self):
        self.configure_cpu(desk={"slots": 1})
        self.cpu("hold-the-desk")
        self.assertEqual(self.cpu(absent=self.lacking(10**9)), {"scheduler": "BUILDBUDDY"})
        [option] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "NEBIUS_0"]
        self.assertIn("CPU work goes to a box already up", option["why"])
        self.assertEqual(self.started, [])

    def test_buildbuddy_s_plan_prices_its_run_and_the_copy_s_transfer(self):
        self.configure_cpu(bb={"price_dph": 0.0, "transfer_usd_per_gb": 0.5})
        option = self.placer.assess("BUILDBUDDY", 60, "s", 30.0, cpu=True, absent={"blobs": 1, "bytes": 2 * 10**9})
        self.assertAlmostEqual(option.transfer_money, 1.0)
        self.assertAlmostEqual(option.money, 1.0)
        self.assertAlmostEqual(option.transfer, 200.0)

    def test_an_executor_whose_tiers_are_down_is_absent_from_placement(self):
        self.configure_cpu()
        down = {"blobs": 3, "bytes": 10, "reads_up": False, "copy_to_up": False}
        self.assertEqual(self.cpu(absent={**self.lacking(0), "DESK": down}), {"scheduler": "BUILDBUDDY"})
        [option] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK"]
        self.assertEqual(option["why"], "none of the tiers it reads is up")

    def test_a_cpu_step_with_no_runs_of_its_own_expects_its_mnemonic_s_runs(self):
        """What Bazel names the step (the fork's place request, from its `RequestMetadata`): a step with no runs of
        its own expects its mnemonic's median, and an executor with none of the mnemonic takes the one with them's."""
        self.configure_cpu()
        for n, secs in enumerate((2.0, 4.0, 30.0)):
            self.cpu(f"r{n}", mnemonic="CppCompile")
            self.placer.handle({"op": "done", "operation": f"r{n}", "scheduler": "DESK", "outcome": "result",
                                "command_digest": f"cpu-r{n}", "duration_s": secs})
        self.placer.history.flush()
        self.cpu("new", mnemonic="CppCompile")
        self.assertTrue(all(o["expected"] == 4.0 and o["expected_from"].startswith("mnemonic")
                            for o in self.log()[-1]["options"] if o["ok"]))
        self.assertEqual(self.log()[-1]["mnemonic"], "CppCompile")
        #: the row carries what the step is
        row = last_row(self.placer, "cpu-r2")
        self.assertEqual((row["mnemonic"], row["executor"], row["secs"], row["cpu"]), ("CppCompile", "DESK", 30.0, 1))

    def test_two_workspaces_same_label_are_kept_apart_at_the_target_level(self):
        """`//:checks.ruff` is every repository's: the target level is keyed `@<workspace>//<label> <mnemonic>`, so a
        light check of one workspace never prices a heavy one of another; the mnemonic level stays workspace-free."""
        self.configure_cpu()
        header = placement.WORKSPACE_HEADER
        for workspace, secs in (("fsla", 8.0), ("warpline", 0.5)):
            for n in range(3):
                operation = f"{workspace}-{n}"
                self.cpu(operation, mnemonic="TestRunner", target="//:checks.ruff", headers={header: workspace})
                self.placer.handle({"op": "done", "operation": operation, "scheduler": "DESK", "outcome": "result",
                                    "command_digest": f"cpu-{operation}", "duration_s": secs})
        self.placer.history.flush()
        self.assertEqual(last_row(self.placer, "cpu-fsla-2")["workspace"], "fsla")
        for workspace, secs in (("fsla", 8.0), ("warpline", 0.5)):
            self.cpu(f"new-{workspace}", mnemonic="TestRunner", target="//:checks.ruff", headers={header: workspace})
            desk = next(o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK")
            self.assertEqual((desk["expected"], desk["expected_from"].split()[0]), (secs, "target"))
            self.assertEqual(self.log()[-1]["workspace"], workspace)
        #: a third workspace has no runs of its label: the mnemonic's median (all six runs), never another's
        self.cpu("new-devtools", mnemonic="TestRunner", target="//:checks.ruff", headers={header: "devtools"})
        desk = next(o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK")
        self.assertTrue(desk["expected_from"].startswith("mnemonic"))
        #: a step whose front door named no workspace has no target level
        self.cpu("new-none", mnemonic="TestRunner", target="//:checks.ruff")
        desk = next(o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK")
        self.assertTrue(desk["expected_from"].startswith("mnemonic"))
        self.assertEqual(placement.History.keys(placement.Step(0, "d", 0, mnemonic="M", target="//:t")),
                         [("digest", "d"), ("mnemonic", "M")])
        self.assertEqual(routerdb.target_key("w", "//p:t", "M"), "@w//p:t M")

    def test_rows_before_the_workspace_column_never_key_a_target(self):
        self.configure_cpu()
        ran(self.placer, "DESK", "old", 99.0, mnemonic="TestRunner", target="//:checks.ruff")
        keys = [k for level, k in self.placer.history.estimates if level == routerdb.TARGET]
        self.assertEqual(keys, [])
        db = routerdb.connect(self.root / "legacy")
        db.execute("DROP TABLE steps")
        db.execute("CREATE TABLE steps (id INTEGER PRIMARY KEY, at REAL NOT NULL, mnemonic TEXT, target TEXT, "
                   "configuration TEXT, command_digest TEXT NOT NULL, program TEXT NOT NULL DEFAULT '', "
                   "executor TEXT NOT NULL, cpu INTEGER NOT NULL DEFAULT 0, secs REAL NOT NULL, command_s REAL, "
                   "staging_s REAL, memory_mb INTEGER, outcome TEXT NOT NULL, cut INTEGER NOT NULL DEFAULT 0)")
        db.close()
        db = routerdb.connect(self.root / "legacy")
        self.assertIn("workspace", [r["name"] for r in db.execute("PRAGMA table_info(steps)")])

    def test_the_front_door_names_its_workspace_s_module_to_the_router(self):
        self.assertEqual(placement.command_flags("c", 7, "fsla"),
                         ["--remote_exec_header=x-fsla-command=c", "--remote_exec_header=x-fsla-pid=7",
                          "--remote_exec_header=x-fsla-workspace=fsla"])
        self.assertEqual(placement.command_flags("c", 7), ["--remote_exec_header=x-fsla-command=c",
                                                           "--remote_exec_header=x-fsla-pid=7"])
        from fsla_devtools.graph import front_door

        folder = self.root / "ws"
        folder.mkdir()
        (folder / "MODULE.bazel").write_text('module(name = "warpline", version = "0")\n')
        self.assertEqual(front_door.module_name(folder), "warpline")
        self.assertEqual(front_door.module_name(self.root), "")

    def test_a_cpu_step_with_no_runs_of_its_own_expects_its_program_s_runs_on_that_executor(self):
        """T258: the desk's tests (`test-setup.sh`, staging a 6 GB environment) ran 72 s where its CPU steps' median was
        1.7 s, so a gate's new tests were each costed at 1.7 s there and went to its 8 slots, BuildBuddy idle."""
        self.configure_cpu()
        test = "external/bazel_tools/tools/test/test-setup.sh"
        runs = [("DESK", "gcc", 1.0), ("DESK", "gcc", 2.0), ("DESK", "gcc", 1.5)] + [("DESK", test, 80.0)] * 3 \
            + [("BUILDBUDDY", test, 5.0)] * 3
        for n, (scheduler, program, secs) in enumerate(runs):
            self.cpu(f"r{n}", program=program, candidates=[scheduler])
            self.placer.handle({"op": "done", "operation": f"r{n}", "scheduler": scheduler, "outcome": "result",
                                "command_digest": f"cpu-r{n}", "duration_s": secs})
        self.placer.history.flush()
        self.assertEqual(self.cpu("new", self.lacking(0), program=test), {"scheduler": "BUILDBUDDY"})
        options = {o["scheduler"]: o for o in self.log()[-1]["options"]}
        self.assertEqual((options["DESK"]["expected"], options["BUILDBUDDY"]["expected"]), (80.0, 5.0))
        #: a compile there expects the compiles' runs; a program never run anywhere, its timeout
        self.cpu("cc", self.lacking(0), program="external/x/bin/gcc")
        self.assertEqual(next(o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK")["expected"], 1.5)
        self.cpu("other", self.lacking(0), program="bin/ar", timeout=60)
        desk = next(o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK")
        self.assertEqual((desk["expected"], desk["expected_from"]), (60.0, "its timeout"))
        #: and the log names no device need for CPU work
        self.assertEqual(self.log()[-1]["needs"], [])

    def test_steps_past_their_expected_ends_still_hold_the_desk(self):
        """T258: 150 steps placed on the desk's worker and queued there, their 1.7 s expected runs long passed, read as
        a free desk (queue 0 s) while each waited 326 s; held until their ends come back, they queue the next step."""
        self.configure_cpu()
        ran(self.placer, "DESK", "cpu-seed", 60.0, cpu=1, mnemonic="Genrule")
        for n in range(6):
            self.cpu(f"q{n}", self.lacking(0), candidates=["DESK"], mnemonic="Genrule")
        self.assertEqual([r.scheduler for r in self.placer.reserved.values()].count("DESK"), 6)
        self.now += 600
        self.cpu("next", self.lacking(0), mnemonic="Genrule")
        desk = next(o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK")
        #: two slots, six steps of 60 s outstanding: three rounds before a slot frees for this one
        self.assertAlmostEqual(desk["queue_wait"], 180.0)

    def test_the_placer_writes_nothing_a_step(self):
        self.configure_cpu()
        db = routerdb.connect(self.root / "router")
        for n in range(20):
            self.cpu(f"s{n}")
            self.placer.handle({"op": "done", "operation": f"s{n}", "scheduler": "DESK", "outcome": "result",
                                "command_digest": f"cpu-s{n}", "duration_s": 1.0})
        self.assertEqual(db.execute("SELECT COUNT(*) FROM steps").fetchone()[0], 0)
        #: written by the placer's upkeep thread (`serve`), never by a request (T342)
        self.placer.history.flush()
        self.assertEqual(db.execute("SELECT COUNT(*) FROM steps").fetchone()[0], 20)
        self.assertEqual(db.execute("SELECT executor FROM steps WHERE command_digest = 'cpu-s19'").fetchone()[0],
                         "DESK")

    def test_a_test_s_xml_spawn_is_cpu_work_placed_on_the_desk_never_a_box_without_a_timeout(self):
        self.configure_cpu()
        self.warm("nebius", minutes=720)
        xml = {"op": "place", "operation": "xml", "candidates": ["NEBIUS_0", "DESK"], "timeout_s": 2.0 ** 64,
               "command_digest": "xml", "attempt": 0, "tried": [], "properties": {"gpu_arch": "sm_90a",
                                                                                   "gpu_slots": "1"},
               "program": "external/bazel_tools/tools/test/generate-xml.sh"}
        self.assertEqual(self.placer.handle(xml), {"scheduler": "DESK"})
        entry = self.log()[-1]
        self.assertEqual((entry["cpu"], entry["timeout_s"]), (True, float(boxes.XML_SECS)))
        #: on a box it runs under the entrypoint's timeout
        self.assertIn(boxes.XML_PROGRAM, boxes.STEP_TIMEOUT)
        self.assertIn(f"FSLA_STEP_TIMEOUT_S={boxes.XML_SECS}", boxes.STEP_TIMEOUT)
        #: a GPU step never goes to the desk
        gpu = {**xml, "operation": "g", "program": "bazel-out/k8-fastbuild/bin/tests/test_gpu", "timeout_s": 60}
        self.assertEqual(self.placer.handle(gpu), {"scheduler": "NEBIUS_0"})
        [desk] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK"]
        self.assertIn("it has no GPU", desk["why"])

    def test_the_desk_counts_each_step_s_memory_against_its_worker_s_part_like_its_slots(self):
        """Blake, 2026-12-02: actions declare a memory need (`EstimatedMemory`) that the router places on and the
        worker enforces. The desk's CPU worker of 2 GiB and two slots: a step stating none holds a slot's share (1 GiB);
        one stating 1500 MB holds six 256 MiB units, so a 1 GiB step beside it waits for it though a slot is free; one
        larger than the whole part is no candidate there."""
        self.configure_cpu(desk={"memory_gb": 2})
        self.assertEqual(self.placer.entries["DESK"]["capacities"]["memory"], 8)
        mem = {"OSFamily": "Linux", "EstimatedMemory": "1500MB"}
        self.assertEqual(self.cpu("big", self.lacking(0), properties=mem), {"scheduler": "DESK"})
        self.assertEqual((self.placer.reserved["big"].memory, self.log()[-1]["memory_mb"]), (6, 1500))
        self.assertEqual(self.cpu("next", self.lacking(0), properties={**mem, "EstimatedMemory": "1GB"}),
                         {"scheduler": "BUILDBUDDY"})
        [desk] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK"]
        self.assertTrue(desk["ok"])
        self.assertAlmostEqual(desk["queue_wait"], self.placer.reserved["big"].end - self.now)
        #: a step stating none asks a slot's share, 4 units: it waits as well, and BuildBuddy, whose memory is its own,
        #: counts none
        self.assertEqual(queue.memory_units(self.placer.entries["DESK"], self.placer.step({"properties": {}})), 4)
        self.assertEqual(self.cpu("share", self.lacking(0)), {"scheduler": "BUILDBUDDY"})
        [desk] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK"]
        self.assertAlmostEqual(desk["queue_wait"], self.placer.reserved["big"].end - self.now)
        self.assertEqual(self.placer.reserved["share"].memory, 0)
        #: larger than the worker's whole part: refused there, naming it
        self.assertEqual(self.cpu("huge", self.lacking(0), properties={**mem, "EstimatedMemory": "3GB"}),
                         {"scheduler": "BUILDBUDDY"})
        [desk] = [o for o in self.log()[-1]["options"] if o["scheduler"] == "DESK"]
        self.assertIn("needs 3072 MB of memory (EstimatedMemory), more than this worker's whole part of the machine's "
                      "memory budget, 2048 MB", desk["why"])
        #: its end frees the memory
        self.placer.handle({"op": "done", "operation": "big", "scheduler": "DESK", "outcome": "result",
                            "command_digest": "cpu-big", "duration_s": 2.0})
        self.assertEqual(self.cpu("after", self.lacking(0), properties={**mem, "EstimatedMemory": "1GB"}),
                         {"scheduler": "DESK"})
        #: BuildBuddy's memory is its own: never counted
        self.assertEqual(self.placer.entries["BUILDBUDDY"]["capacities"]["memory"], 0)

    def test_a_test_s_xml_spawn_holds_a_slot_s_share_never_its_test_s_memory(self):
        self.configure_cpu(desk={"memory_gb": 2})
        xml = {"op": "place", "operation": "xml", "candidates": ["DESK"], "timeout_s": 60, "command_digest": "xml",
               "attempt": 0, "tried": [], "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1",
                                                          "EstimatedMemory": "12GB"},
               "program": "external/bazel_tools/tools/test/generate-xml.sh"}
        self.assertEqual(self.placer.handle(xml), {"scheduler": "DESK"})
        self.assertEqual((self.placer.reserved["xml"].memory, self.log()[-1]["memory_mb"]), (4, None))

    def log(self) -> list[dict]:
        return [json.loads(line) for line in journal_lines(self.root / "router")]


class QuietHost(_Placement):
    """Blake, 2026-11-29: a quiet host is a declared need; the router models it for cost -- the provider's drain time
    joins the step's time until its result, and while it runs the provider counts as full."""

    def quiet(self, operation: str = "q", **more) -> dict:
        return self.place(operation=operation, slots="4",
                          properties={"gpu_arch": "sm_90a", "gpu_slots": "4", "host_quiet": "granted"}, **more)

    def test_a_quiet_step_chooses_the_idle_provider_and_holds_it_full(self):
        self.warm("nebius", minutes=720)
        self.warm("modal", minutes=720)
        #: the box runs a step for ten more minutes, using one of its four slots: a quiet step there waits its drain
        self.held(placement.Reserved("busy", "NEBIUS_1", "nebius", 0.1, self.now + 4000, 0,
                                                          slots=1, begin=self.now - 60, end=self.now + 600))
        self.assertEqual(self.quiet(), {"scheduler": "MODAL_0"})
        [nebius] = [o for o in Objective.log(self)[-1]["options"] if o["scheduler"] == "NEBIUS_1"]
        self.assertEqual(nebius["queue_wait"], 600.0)
        #: while it runs Modal is full: a one-slot step waits for it there, so goes to the box's free slots
        self.assertEqual(self.place(operation="next"), {"scheduler": "NEBIUS_1"})
        [modal] = [o for o in Objective.log(self)[-1]["options"] if o["scheduler"] == "MODAL_0"]
        self.assertGreater(modal["queue_wait"], 0)

    def test_a_quiet_host_is_never_declared_and_is_in_the_need_vocabulary(self):
        """The desk's cards grant it exactly when its host agent offers the quiet lock (`router.desk_gpus`)."""
        from fsla_devtools.graph import platforms

        self.assertIn("host_quiet", platforms.GRANTS)
        self.assertIn("host_quiet is never declared", platforms.grants_invalid(["host_quiet"]))
        #: it is a grant, so its platform's exec property: every action on it carries it, its cache key
        self.assertEqual(router.routing_properties({"arch": "sm_90a", "grants": ["host_quiet"]}),
                         {"gpu_arch": "sm_90a", "host_quiet": "granted"})
        self.assertIn("sm_90a+host_quiet", platforms.served([{"arch": "sm_90a", "grants": ["host_quiet"]}]))


class StartKinds(unittest.TestCase):
    """Blake (2026-12-10): "any constants of the provider is part of its configuration we need to tune properly"; "why
    measure things". The start the placer would make is priced at its entry's configured seconds of its kind."""

    def placer(self, kind, state, rebuild, start_secs=None):
        settings = boxes.filled(boxes.schemas()[kind], {"start_secs": start_secs} if start_secs else {})
        with mock.patch("fsla_devtools.graph.gpu.rebuild_owed", return_value=rebuild):
            return boxpool.BoxPool.start_estimate({"kind": kind, "settings": settings}, state)

    def test_the_resume_the_create_and_the_rebuild_are_priced_apart_and_the_rebuild_where_it_would_be_triggered(self):
        kinds = {"create": 200, "resume": 100, "rebuild": 500}
        stopped = {"state": "stopped"}
        self.assertEqual(self.placer("nebius", stopped, False, kinds), (100, 100, "resume"))
        self.assertEqual(self.placer("nebius", None, False, kinds), (200, 200, "create"))
        self.assertEqual(self.placer("nebius", None, True, kinds), (500, 500, "rebuild"))
        self.assertEqual(self.placer("nebius", stopped, True, kinds), (500, 500, "rebuild"))
        #: a kind the entry names none of is its provider's default
        self.assertEqual(self.placer("nebius", None, True, {"create": 200})[0], box_nebius.START_SECS["rebuild"])

    def test_each_provider_s_start_is_its_own_kinds(self):
        #: a sandbox is never resumed and saves no image: its one start, whatever the state or a rebuild
        self.assertEqual(self.placer("modal", None, False), (130, 130, "create"))
        self.assertEqual(self.placer("modal", {"state": "stopped"}, True), (130, 130, "create"))
        self.assertEqual(set(box_modal.START_SECS), {"create"})
        self.assertEqual(set(box_nebius.START_SECS), set(boxes.START_KINDS))

    def test_an_image_is_owed_a_rebuild_only_where_a_recorded_recipe_differs_from_the_recipe_now(self):
        from fsla_devtools.graph import gpu
        entry = {"kind": "nebius", "platforms": [{"name": "h100"}]}
        with mock.patch.object(gpu, "grants_of", return_value={"gpu"}):
            now = gpu.recipe_digest_of({"gpu"})
            self.assertFalse(gpu.rebuild_owed(entry, None))
            gpu.note_image("nebius", "old")
            self.assertTrue(gpu.rebuild_owed(entry, None))
            self.assertTrue(gpu.rebuild_owed(entry, {"state": "stopped"}))
            self.assertFalse(gpu.rebuild_owed(entry, {"state": "stopped", "recipe": now}))
            gpu.note_image("nebius", now)
            self.assertFalse(gpu.rebuild_owed(entry, None))


class Scheduler(_Placement):
    """THE MACHINE SCHEDULER (Blake, 2026-11-29): a command's plan -- its GPU steps by need set, sent by its front door
    before Bazel runs it -- recorded with the boxes serving each set, settled as Bazel reports them done, let go at the
    command's end or with its front door; a run's needs refused, since the terminal offers none. The replay is the
    measured device run of 2026-12-09 (command 4e2fac59558a, 274 device tests, the GPU steps arriving in bursts while
    their inputs built): between bursts the box its steps ran on reads as still wanted by a living command
    (`boxlog.PlanBook.pending`, its box pool's memory, what its minder reads), and only by the box that command used."""

    COMMAND = "4e2fac59558a"

    def log(self) -> list[dict]:
        return [json.loads(line) for line in journal_lines(self.root / "router")]

    def schedule(self, steps: dict, pid: int | None = None) -> dict:
        return self.placer.handle({"op": "schedule", "command": self.COMMAND, "pid": pid or os.getpid(), "steps": steps})

    def test_a_box_s_minder_reads_the_memory_of_the_pool_the_router_tells_kept_across_a_reload(self):
        pool = self.pool("nebius")
        self.assertIs(boxpool.book_of("nebius"), pool.book)
        self.schedule({"sm_90a": 3})
        self.assertEqual(pool.book.plans[self.COMMAND]["remaining"], {"sm_90a": 3})
        #: a reload rebuilds the providers and keeps the ones it held: the minder's pool is still the one told
        self.placer._derived(self.placer.routing)
        self.assertIs(boxpool.book_of("nebius"), self.pool("nebius").book)
        self.assertIs(self.pool("nebius"), pool)
        self.placer.handle({"op": "unschedule", "command": self.COMMAND})
        self.assertNotIn(self.COMMAND, pool.book.plans)

    def test_a_plan_is_recorded_with_the_boxes_serving_each_need_set(self):
        self.assertEqual(self.placer.handle({"op": "schedule", "probe": True}), {"boxes": True})
        answer = self.schedule({"sm_90a": 274, "sm_90a+gpu_clock_lock+gpu_exclusive": 2, "sm_86": 3})
        self.assertEqual(answer["planned"], 279)
        #: Modal withholds the clock lock; no box offers sm_86 (the desk's card is no box)
        self.assertEqual(answer["served"], {"sm_90a": ["MODAL_0", "NEBIUS_1"],
                                            "sm_90a+gpu_clock_lock+gpu_exclusive": ["NEBIUS_1"], "sm_86": []})
        record = [r for r in self.log() if r["op"] == "schedule"][-1]
        self.assertEqual(record["gpu"]["sm_90a"], {"count": 274, "served_by": ["MODAL_0", "NEBIUS_1"]})

    def test_a_run_whose_target_needs_a_device_is_refused_and_one_that_needs_none_is_not(self):
        refused = self.placer.handle({"op": "schedule", "destination": "terminal",
                                      "steps": [{"label": "//x:y", "needs": ["sm_90a", "gpu_exclusive"]}]})
        self.assertIn("needs sm_90a, gpu_exclusive", refused["refused"])
        self.assertEqual(self.placer.handle({"op": "schedule", "destination": "terminal",
                                             "steps": [{"label": "//x:z", "needs": []}]}), {"planned": 0})

    def test_the_measured_burst_keeps_the_box_its_steps_ran_on_wanted_until_its_last_step_is_done(self):
        self.warm("nebius")
        self.schedule({"sm_90a": 274})
        watch = self.pool("nebius").book
        headers = {placement.COMMAND_HEADER: self.COMMAND, placement.PID_HEADER: str(os.getpid())}
        #: the first burst: 128 steps placed on the warm box and done (5 s tests)
        for n in range(128):
            self.assertEqual(self.place(operation=f"a{n}", candidates=["NEBIUS_1"], headers=headers),
                             {"scheduler": "NEBIUS_1"})
            self.now += 5
            self.placer.handle({"op": "done", "operation": f"a{n}", "scheduler": "NEBIUS_1", "outcome": "result",
                                "duration_s": 5.0, "command_digest": f"step-a{n}"})
            if n % 16 == 15:
                self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 16}})
        #: the gap while the inputs of the rest build: the box is still wanted, past any idle hold, by this command alone
        self.now += 900
        self.assertEqual(watch.pending("NEBIUS_1"), [self.COMMAND])
        self.assertEqual(watch.pending("MODAL_0"), [])
        #: 140 more done, some cached (reported done without arriving): 6 left, still wanted
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 140}})
        self.assertEqual(watch.pending("NEBIUS_1"), [self.COMMAND])
        #: the last of them done: the box's own hold after its last step stands again, as the command asked
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 6}})
        self.assertEqual(watch.pending("NEBIUS_1"), [])
        self.placer.handle({"op": "unschedule", "command": self.COMMAND})
        self.assertEqual([r["released"] for r in self.log() if r["op"] == "plan_end"], ["ended"])
        self.assertEqual(self.placer.plans, {})

    def run_on(self, operation: str, program: str, outcome: str = "result", digest: str | None = None, **done) -> None:
        """A GPU step of the command placed on the warm Nebius box and ended there as the router sees it."""
        headers = {placement.COMMAND_HEADER: self.COMMAND, placement.PID_HEADER: str(os.getpid())}
        self.assertEqual(self.place(operation=operation, candidates=["NEBIUS_1"], headers=headers, program=program,
                                    command_digest=digest or f"step-{operation}"), {"scheduler": "NEBIUS_1"})
        self.now += 5
        self.placer.handle({"op": "done", "operation": operation, "scheduler": "NEBIUS_1", "outcome": outcome,
                            "duration_s": 5.0, "command_digest": digest or f"step-{operation}", **done})

    TEST = "external/bazel_tools/" + placement.TEST_PROGRAM
    ACTION = "bazel-out/k8-fastbuild/bin/external/fsla_devtools++environment+fsla_env/venv"

    def test_a_planned_device_action_settles_when_the_router_sees_it_end(self):
        #: the live case of 2026-12-10 (command c948b38fbf86): 3 device tests and 4 comparison batches, device actions
        #: that are no requested target; every step had run, yet Bazel had reported only the tests, and the box was kept
        #: for "the GPU steps still to come" until the command's end
        self.warm("nebius")
        self.placer.handle({"op": "schedule", "command": self.COMMAND, "pid": os.getpid(), "steps": {"sm_90a": 7},
                            "actions": {"sm_90a": 4}})
        watch = self.pool("nebius").book
        for n in range(3):
            self.run_on(f"t{n}", self.TEST)
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 3}})
        self.assertEqual(self.placer.plans[self.COMMAND].remaining(), {"sm_90a": 4})
        #: an attempt placed again is no end: the step runs again
        self.run_on("b0", self.ACTION, outcome="fault", retried=True)
        self.assertEqual(self.placer.plans[self.COMMAND].remaining(), {"sm_90a": 4})
        self.assertEqual(watch.pending("NEBIUS_1"), [self.COMMAND])
        #: each batch's end settles it, whatever its outcome; the same step ended twice is one step
        self.run_on("b0-again", self.ACTION, digest="step-b0")
        self.run_on("b1", self.ACTION, outcome="timeout")
        self.run_on("b1-rerun", self.ACTION, digest="step-b1")
        self.assertEqual(self.placer.plans[self.COMMAND].remaining(), {"sm_90a": 2})
        self.run_on("b2", self.ACTION)
        self.run_on("b3", self.ACTION, outcome="fault", retried=False)
        self.assertEqual(self.placer.plans[self.COMMAND].remaining(), {})
        #: no step left to run: the box is no longer kept, though the command still runs
        self.assertEqual(watch.pending("NEBIUS_1"), [])
        ran = [r for r in self.log() if r["op"] == "settle" and r.get("ran")]
        self.assertEqual([r["operation"] for r in ran], ["b0-again", "b1", "b2", "b3"])
        self.assertEqual(ran[-1]["remaining"], {})

    def test_a_device_action_bazel_and_the_router_both_saw_end_is_one_step(self):
        self.warm("nebius")
        self.placer.handle({"op": "schedule", "command": self.COMMAND, "pid": os.getpid(), "steps": {"sm_90a": 3},
                            "actions": {"sm_90a": 2}})
        plan = self.placer.plans[self.COMMAND]
        #: a requested device action: its end, then its target's completion in Bazel's report
        self.run_on("a0", self.ACTION)
        self.assertEqual(plan.remaining(), {"sm_90a": 2})
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 1}, "actions": {"sm_90a": 1}})
        self.assertEqual(plan.remaining(), {"sm_90a": 2})
        #: a cached one Bazel reported and the router never saw, then the test
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 1}, "actions": {"sm_90a": 1}})
        self.assertEqual(plan.remaining(), {"sm_90a": 1})
        self.run_on("t0", self.TEST)
        #: a test's end is Bazel's to report (its runs and shards are many steps of one target)
        self.assertEqual(plan.remaining(), {"sm_90a": 1})
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 1}})
        self.assertEqual(plan.remaining(), {})

    def test_a_plan_from_a_front_door_that_counts_no_device_actions_is_settled_by_bazel_alone(self):
        self.warm("nebius")
        self.schedule({"sm_90a": 2})
        self.run_on("b0", self.ACTION)
        self.run_on("b1", self.ACTION)
        self.assertEqual(self.placer.plans[self.COMMAND].remaining(), {"sm_90a": 2})

    def test_a_device_action_whose_platform_serves_several_planned_sets_is_left_to_bazel(self):
        self.warm("nebius")
        self.placer.handle({"op": "schedule", "command": self.COMMAND, "pid": os.getpid(),
                            "steps": {"sm_90a": 1, "gpu_device": 1}, "actions": {"sm_90a": 1, "gpu_device": 1}})
        self.run_on("b0", self.ACTION)
        self.assertEqual(self.placer.plans[self.COMMAND].remaining(), {"sm_90a": 1, "gpu_device": 1})

    def test_a_plan_goes_with_its_front_door_and_a_box_is_no_longer_wanted_by_it(self):
        self.warm("nebius")
        self.placer.alive = lambda pid: True
        self.schedule({"sm_90a": 274}, pid=4242)
        headers = {placement.COMMAND_HEADER: self.COMMAND, placement.PID_HEADER: "4242"}
        self.place(operation="a0", candidates=["NEBIUS_1"], headers=headers)
        watch = self.pool("nebius").book
        self.assertEqual(watch.pending("NEBIUS_1", alive=lambda pid: True), [self.COMMAND])
        #: its front door killed: the minder's own look at the process lets the box go at once; the placer's at its next
        self.assertEqual(watch.pending("NEBIUS_1", alive=lambda pid: False), [])
        self.placer.alive = lambda pid: False
        self.now += placement.CLIENT_LOOK_SECS + 1
        self.placer.handle({"op": "reap"})
        self.assertEqual([r["released"] for r in self.log() if r["op"] == "plan_end"], ["client_gone"])
        self.assertEqual(watch.pending("NEBIUS_1", alive=lambda pid: True), [])


class Batch(_Placement):
    """THE BATCH (Blake, 2026-12-09: "we hold gpu work until all possible cpu work is done, bsically batching as much gpu
    work as possible"): a planned command's GPU step that would start a box is held before the placer's lock until the
    command's CPU work is done (none in flight, none placed or ended for `CPU_SETTLE_SECS`), all its GPU steps still to
    come are held, or it holds half its job slots; then they are placed together and one start serves them. Each held step
    is a thread of the placer's server, as over the socket; the clock is the test's, moved by each look's wait."""

    COMMAND = "c1"

    def setUp(self):
        boxctl.MEMORY.clear()
        #: a box pool of an earlier test's placer is no pool of this one's (`boxpool.book_of`)
        boxpool.POOLS.clear()
        super().setUp()
        self.placer.alive = lambda pid: True
        self.placer.sleep = lambda secs: self.tick(secs)
        self.answers: dict[str, dict] = {}
        self.threads: list[threading.Thread] = []
        self.clock_lock = threading.Lock()

    def tick(self, secs):
        with self.clock_lock:
            self.now += secs / 8
        time.sleep(0.001)

    def headers(self):
        return {placement.COMMAND_HEADER: self.COMMAND, placement.PID_HEADER: str(os.getpid())}

    def schedule(self, gpu: int, jobs: int = 80):
        self.placer.handle({"op": "schedule", "command": self.COMMAND, "pid": os.getpid(), "steps": {"sm_90a": gpu},
                            "jobs": jobs})

    def gpu(self, operation):
        def ask():
            self.answers[operation] = self.place(operation=operation, candidates=["NEBIUS_1"], headers=self.headers())
        thread = threading.Thread(target=ask, daemon=True)
        thread.start()
        self.threads.append(thread)
        return thread

    def cpu(self, operation, done=False):
        request = {"op": "place", "operation": operation, "candidates": ["MODAL_0"], "timeout_s": 30,
                   "properties": {}, "command_digest": f"cpu-{operation}", "attempt": 0, "tried": [],
                   "headers": self.headers()}
        #: CPU work on a Modal box already up (the fixture's one executor of CPU work)
        self.placer.entries["MODAL_0"]["cpu"] = True
        self.warm("modal")
        answer = self.placer.handle(request)
        self.assertEqual(answer, {"scheduler": "MODAL_0"})
        if done:
            self.placer.handle({"op": "done", "operation": operation, "scheduler": answer.get("scheduler"),
                                "outcome": "result", "duration_s": 1.0, "command_digest": f"cpu-{operation}"})
        return answer

    def wait_held(self, n):
        for _ in range(2000):
            if len(self.placer.plans[self.COMMAND].held) >= n:
                return
            time.sleep(0.001)
        self.fail(f"{n} steps never held")

    def join(self):
        for thread in self.threads:
            thread.join(10)
            self.assertFalse(thread.is_alive(), "a held step was never released")

    def released(self):
        return [r for r in (json.loads(line) for line in journal_lines(self.root / "router")) if r["op"] == "release"]

    def test_the_gpu_steps_wait_for_the_cpu_work_and_go_together_with_one_start(self):
        self.schedule(274)
        self.cpu("c0")
        for n in range(5):
            self.gpu(f"g{n}")
        self.wait_held(5)
        #: a CPU step of the command in flight keeps them held however long it runs
        self.now += 10 * placement.CPU_SETTLE_SECS
        time.sleep(0.05)
        self.assertEqual(len(self.placer.plans[self.COMMAND].held), 5)
        self.assertEqual(self.started, [])
        #: it ends; none comes for the settle: the batch goes, and one start serves the five
        self.placer.handle({"op": "done", "operation": "c0", "scheduler": "MODAL_0", "outcome": "result",
                            "duration_s": 1.0, "command_digest": "cpu-c0"})
        self.join()
        self.assertEqual({a["scheduler"] for a in self.answers.values()}, {"NEBIUS_1"})
        self.assertEqual(len(self.started), 1)
        self.assertEqual([(r["why"], r["held"]) for r in self.released()], [("cpu_done", 5)])
        #: a step after the release is placed at once
        self.gpu("g9")
        self.join()

    def test_a_batch_never_takes_more_than_half_the_commands_job_slots(self):
        #: Bazel puts a held step in one of its --jobs; holding them all would leave the CPU work none (STEP 0's r2: 100
        #: held at --jobs=80 took all 80 slots and stopped 5 CPU steps): the batch goes at half
        self.schedule(274, jobs=4)
        self.cpu("c0")
        self.gpu("g0")
        self.wait_held(1)
        self.gpu("g1")
        self.join()
        self.assertEqual([(r["why"], r["held"]) for r in self.released()], [("jobs", 2)])

    def test_a_batch_goes_once_every_gpu_step_still_to_come_is_held(self):
        self.schedule(3)
        self.cpu("c0")
        self.placer.handle({"op": "settle", "command": self.COMMAND, "settled": {"sm_90a": 1}})
        self.gpu("g0")
        self.wait_held(1)
        self.gpu("g1")
        self.join()
        self.assertEqual([r["why"] for r in self.released()], ["all_held"])

    def test_a_gpu_step_whose_result_the_cpu_work_needs_is_released_when_that_work_stops(self):
        #: the command's remaining CPU work waits on the held step's output: it sends nothing, so the settle passes and
        #: the batch goes -- the wait is the settle, never the hold's bound
        self.schedule(274)
        self.cpu("c0", done=True)
        self.gpu("g0")
        self.join()
        (release,) = self.released()
        self.assertEqual(release["why"], "cpu_done")

    def test_no_step_is_held_where_a_box_is_up_nor_for_a_command_with_no_plan(self):
        self.warm("nebius")
        self.schedule(274)
        self.cpu("c0")
        self.assertEqual(self.place(operation="g0", candidates=["NEBIUS_1"], headers=self.headers()),
                         {"scheduler": "NEBIUS_1"})
        self.states.clear()
        self.assertEqual(self.place(operation="g1", candidates=["NEBIUS_1"],
                                    headers={placement.COMMAND_HEADER: "unplanned"}), {"scheduler": "NEBIUS_1"})
        self.assertEqual(self.released(), [])

    def test_a_planned_step_every_provider_refuses_is_refused_at_once_never_held(self):
        #: the ruled difference (Blake, 2026-12-13): the batch asks the providers a dry quote; where none takes the step
        #: (here its provider's spend cap is spent) it is not held for the batch but refused at once, with the reasons
        self.spent("nebius", 100.0)
        self.schedule(274)
        self.cpu("c0")
        answer = self.place(operation="g0", candidates=["NEBIUS_1"], headers=self.headers())
        self.assertIn("refused", answer)
        logged = journal_lines(self.root / "router")
        self.assertNotIn("hold", [json.loads(line)["op"] for line in logged])
        #: a dry quote holds nothing of the provider's money
        self.assertEqual(self.pool("nebius").quotes, {})

    def test_a_held_step_goes_with_its_command_and_at_the_holds_bound(self):
        self.schedule(274)
        self.cpu("c0")
        self.gpu("g0")
        self.wait_held(1)
        self.placer.handle({"op": "unschedule", "command": self.COMMAND})
        self.join()
        #: (the start its placement made is over, and no box is up: the next would start one)
        self.procs["nebius"].returncode = 0
        self.schedule(274)
        self.cpu("c1")
        self.gpu("g1")
        self.wait_held(1)
        self.now += placement.HOLD_MAX_SECS
        self.join()
        self.assertEqual([r["why"] for r in self.released()], ["hold_max"])
        self.assertGreater(placement.PLACE_ANSWER_SECS, placement.HOLD_MAX_SECS)
