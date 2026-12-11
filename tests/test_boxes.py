"""The GPU box (fsla_devtools.graph.boxes, box_nebius, gpu): a provider's settings are refused where malformed (the
router reads them through the provider's schema); the spend book refuses a start past its ceiling; the box's worker
config is the router's contract (`router.providers`, `router.worker_properties`): it dials the provider's server
through the tunnel for its worker API, CAS and AC, and offers each platform's properties with the routing ones; a box's
platforms register only while it is up, and under a router of boxes alone Bazel's host platform keeps its actions
here; the lifecycle through a fake provider starts, stops, resumes and destroys a box and books it; the Nebius
implementation counts a box gone only when its record and a listing agree, and the prepared image's recipe carries the
pins and what its platforms grant (the counters at boot, the host agent for the clock lock, never a clock locked at
boot); the idle hold and a start's seconds by its kind are the provider entry's configured constants, its provider's
defaults where it names none; the minder stops an idle box at its hold. No test rents, downloads or reaches a host: the
provider's CLI is a fake script."""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import fake_agent
from fake_reach import declared

from fsla_devtools import config, pinned
from fsla_devtools.graph import box_nebius, box_sandbox, boxctl, boxes, boxlog, gpu, platforms, router

IDENT = "NVIDIA H100 80GB HBM3 / 580"
SHARED = {"name": "h100", "arch": "sm_90a", "backend": "executor", "grants": [],
          "exec_properties": {"gpu-identity": IDENT, "gpu_slots": "1"}}
EXCLUSIVE = {"name": "h100_exclusive", "arch": "sm_90a", "backend": "executor",
             "grants": ["gpu_counters", "gpu_clock_lock", "gpu_exclusive"],
             "exec_properties": {"gpu-identity": IDENT, "gpu_slots": "4"}}


class _Box(unittest.TestCase):
    """A dev config of its own whose router serves a Nebius box for the two H100 platforms."""

    def setUp(self):
        boxctl.MEMORY.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "tier").mkdir()
        (self.root / "nebius.json").write_text("{}")
        (self.root / "nebius.json").chmod(0o600)
        (self.root / "key").write_text("")
        (self.root / "key.pub").write_text("ssh-ed25519 AAAA test\n")
        self.book = self.root / "book.json"
        self.book.write_text(json.dumps({"ceiling": 10.0, "sessions": []}))
        patcher = mock.patch.dict(os.environ, {config.POINTER: str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(config.reload)
        self.addCleanup(self.tmp.cleanup)
        self.host()

    def settings(self, **more) -> dict:
        return {"key_file": str(self.root / "nebius.json"), "image": "fsla-box", "policy": "policy-1",
                "profile": "bench", "project": "project-1", "subnet": "subnet-1", "book": str(self.book),
                "log": str(self.root / "api.log"), "ssh_key": str(self.root / "key"), **more}

    def host(self, executors: list | None = None, cache: list | None = None, **keys):
        executors = executors if executors is not None else [
            {"nebius": self.settings(), "platforms": ["h100", "h100_exclusive"]}]
        value = {"build_cache": str(self.root / "cache"), "agent_dir": fake_agent.locks_agent(self), "remote": "router",
                 "router": declared({"port": 50151, "cache": cache or [{"path": str(self.root / "tier"), "size_gb": 4}],
                            "executors": executors}),
                 "gpu_platforms": [SHARED, EXCLUSIVE], **keys}
        config.write(value, self.root)
        config.reload()


class Settings(_Box):
    def test_a_provider_s_settings_hold_every_required_key_of_its_kind(self):
        schema = box_nebius.SETTINGS
        self.assertIsNone(boxes.invalid_settings(schema, self.settings()))
        missing = {k: v for k, v in self.settings().items() if k != "subnet"}
        self.assertIn("missing ['subnet']", boxes.invalid_settings(schema, missing))
        self.assertIn("unknown ['zone']", boxes.invalid_settings(schema, self.settings(zone="x")))
        self.assertIn("positive int", boxes.invalid_settings(schema, self.settings(disk_gib="100")))
        filled = boxes.filled(schema, self.settings())
        self.assertEqual((filled["platform"], filled["disk_gib"], filled["max_dph"]), ("gpu-h100-sxm", 100, 2.5))

    def test_the_router_reads_a_provider_s_settings_by_its_schema(self):
        value = declared({"cache": [{"path": str(self.root / "tier"), "size_gb": 4}],
                 "executors": [{"nebius": self.settings(), "platforms": ["h100"]}]})
        self.assertIsNone(router.invalid(value))
        value["executors"][0]["nebius"] = {"key_file": "k", "image": "i", "policy": "p"}
        self.assertIn("missing", router.invalid(value))

    def test_the_router_serves_the_box_and_names_its_platforms(self):
        self.assertEqual(router.executor(), "grpc://localhost:50151")
        entry = gpu.provider_entry(router.settings())
        self.assertEqual((entry["kind"], [p["name"] for p in entry["platforms"]]), ("nebius", ["h100", "h100_exclusive"]))
        self.assertEqual(entry["worker_port"], 50151 + router.WORKER_PORT_OFFSET)
        rows = router.checks()
        self.assertTrue(all(ok for ok, what, _ in rows if "executor" in what), rows)


class Book(_Box):
    def test_the_book_refuses_a_start_whose_worst_case_passes_the_ceiling(self):
        b = boxes.Book(self.book)
        b.record({"vm": "a", "dollars": 4.0})
        self.assertEqual(b.spent(), 4.0)
        b.refuse(5.9)
        with self.assertRaises(SystemExit) as refused:
            b.refuse(6.1)
        self.assertIn("refused, nothing rented", str(refused.exception))

    def test_a_reconciled_book_counts_the_billed_total_and_the_sessions_since(self):
        self.book.write_text(json.dumps({"ceiling": 10.0, "billed": {"dollars": 3.0, "as_of": "2026-11-28T00:00Z"},
                                         "sessions": [{"date": "2026-11-27T00:00Z", "dollars": 2.0},
                                                      {"date": "2026-11-29T00:00Z", "dollars": 0.5}]}))
        self.assertEqual(boxes.Book(self.book).spent(), 3.5)
        self.assertEqual(boxes.Book(self.book).left(), 6.5)
        #: the book's line reads what is booked and what is spent of its ceiling from the book, and how the spent is made
        line = boxes.Book(self.book).summary()
        self.assertIn("$2.50 in its sessions; $3.50 spent of its $10.00 ceiling", line)
        self.assertIn("billed $3.00 as of 2026-11-28T00:00Z + $0.50 of sessions since; 1 sessions still at cap prices", line)
        self.book.write_text(json.dumps({"ceiling": 10.0, "sessions": [{"date": "2026-11-27T00:00Z", "dollars": 2.0}]}))
        self.assertIn("$2.00 in its sessions; $2.00 spent of its $10.00 ceiling (nothing billed yet",
                      boxes.Book(self.book).summary())

    def test_the_bill_reprices_the_sessions_it_names_and_gives_the_month_in_actual_dollars(self):
        """T366 (Blake, 2026-12-02: the budget is actual dollars): a session the bill's parts name counts its billed
        dollars with its cap-price figure kept beside it, the month is the bill's month, the ceiling is checked against
        the actual spend, and a session no part names stays at its cap prices (said)."""
        sessions = [{"date": "2026-11-30T10:00Z", "vm": "vm-a", "minutes": 59.0, "dollars": 3.0},
                    {"date": "2026-12-01T10:00Z", "vm": "vm-b", "minutes": 59.0, "dollars": 3.0},
                    {"date": "2026-12-01T20:00Z", "vm": "vm-c", "minutes": 59.0, "dollars": 3.0}]
        self.book.write_text(json.dumps({"ceiling": 10.0, "sessions": sessions}))
        items = ({"start": "2026-11-30T09:00:00Z", "end": "2026-11-30T10:00:00Z", "dollars": 1.0, "resource": "vm-a"},
                 {"start": "2026-12-01T09:00:00Z", "end": "2026-12-01T10:00:00Z", "dollars": 1.2, "resource": "vm-b"})
        b = boxes.Book(self.book)
        record = b.reconcile(boxes.Billed(2.2, "2026-12-01T12:00Z", "test", items=items))
        self.assertEqual(record["repriced"], 2)
        self.assertEqual(record["by_month"], {"2026-11": 1.0, "2026-12": 1.2})
        data = b.read()["sessions"]
        self.assertEqual([(s["dollars"], s.get("capped"), s.get("priced")) for s in data],
                         [(1.0, 3.0, "billed"), (1.2, 3.0, "billed"), (3.0, None, None)])
        #: spent is the bill plus the session since, at the cap prices (none priced), against a ceiling it no longer passes
        self.assertEqual(b.spent(), 5.2)
        self.assertEqual(b.month(dt.datetime(2026, 12, 15, tzinfo=dt.timezone.utc)), 4.2)
        self.assertEqual(b.month(dt.datetime(2026, 11, 15, tzinfo=dt.timezone.utc)), 1.0)
        b.refuse(4.7)
        with self.assertRaises(SystemExit):
            b.refuse(4.9)
        self.assertEqual(len(b.at_cap()), 1)
        self.assertIn("1 sessions still at cap prices ($3.00)", b.summary())

    def test_a_session_that_began_before_the_bill_s_date_is_in_the_bill_and_not_counted_again(self):
        """A box's session is booked when it ends, after a bill's date it began before: its part of the bill is its price,
        and spent counts it once, by the bill."""
        self.book.write_text(json.dumps({"ceiling": 50.0, "sessions": [
            {"date": "2026-12-02T18:25Z", "vm": "vm-l", "name": "box-l", "minutes": 727.0, "dollars": 16.0}]}))
        items = ({"start": "2026-12-02T06:00:00Z", "end": "2026-12-02T18:00:00Z", "dollars": 6.0,
                  "resource": "disk-9 box-l-boot"},)
        b = boxes.Book(self.book)
        b.reconcile(boxes.Billed(6.0, "2026-12-02T18:22Z", "test", items=items))
        self.assertEqual((b.spent(), b.month(dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc))), (6.0, 6.0))
        self.assertEqual(b.read()["sessions"][0]["capped"], 16.0)

    def test_a_session_is_booked_at_its_real_price_with_its_cap_figure_beside_it(self):
        class Priced:
            price_read = boxes.Price(1.27, "the spot price")

            def cost(self, running, minutes):
                return round(1.27 * running / 60, 3)

            def capped(self, running, minutes):
                return round(2.52 * running / 60, 3)

        self.assertEqual(gpu.session_price(Priced(), 60, 60),
                         {"capped": 2.52, "price_dph": 1.27, "price_source": "the spot price", "priced": "price"})
        Priced.price_read = None
        self.assertEqual(gpu.session_price(Priced(), 60, 60), {"capped": 2.52})

    def test_a_missing_book_refuses(self):
        with self.assertRaises(SystemExit):
            boxes.Book(self.root / "absent.json").spent()


class Hold(_Box):
    def filled(self, kind: str = "nebius", **more) -> dict:
        return boxes.filled(boxes.schemas()[kind], {**self.settings(), **more} if kind == "nebius" else more)

    def test_the_hold_is_the_entry_s_configured_idle_secs_its_provider_s_default_where_it_names_none(self):
        self.assertEqual(boxes.hold(self.filled()), box_nebius.IDLE_SECS)
        self.assertEqual(boxes.hold(self.filled(idle_secs=45)), 45)
        from fsla_devtools.graph import box_modal

        self.assertEqual(boxes.hold(boxes.filled(box_modal.SETTINGS, {})), box_modal.IDLE_SECS)

    def test_the_money_and_lifetime_bound_every_hold(self):
        self.assertEqual(boxes.hold(self.filled(idle_secs=900), bound=42.4), 42)
        self.assertEqual(boxes.hold(self.filled(idle_secs=900), bound=0.0), 0)

    def test_a_start_s_seconds_are_its_kind_s_from_the_entry_its_provider_s_default_for_each_kind_it_names_none(self):
        settings = self.filled(start_secs={"resume": 90})
        self.assertEqual(settings["start_secs"], {**box_nebius.START_SECS, "resume": 90})
        self.assertEqual(boxes.start_secs(settings), (float(box_nebius.START_SECS["create"]), "create"))
        self.assertEqual(boxes.start_secs(settings, resume=True), (90.0, "resume"))
        self.assertEqual(boxes.start_secs(settings, resume=True, rebuild=True),
                         (float(box_nebius.START_SECS["rebuild"]), "rebuild"))
        #: Modal's one start: a sandbox is never resumed and saves no image
        from fsla_devtools.graph import box_modal

        modal = boxes.filled(box_modal.SETTINGS, {})
        self.assertEqual(boxes.start_secs(modal, resume=True, rebuild=True), (130.0, "create"))

    def test_a_start_kind_its_provider_has_not_or_a_number_that_is_no_positive_one_is_refused(self):
        schema = boxes.schemas()["nebius"]
        self.assertIsNone(boxes.invalid_settings(schema, self.settings(start_secs={"create": 100, "rebuild": 300.5})))
        self.assertIn("start_secs is an object of positive seconds",
                      boxes.invalid_settings(schema, self.settings(start_secs={"sandbox": 100})))
        self.assertIn("start_secs is an object", boxes.invalid_settings(schema, self.settings(start_secs={"create": 0})))
        self.assertIn("start_secs is an object", boxes.invalid_settings(schema, self.settings(start_secs=120)))
        self.assertIn("start_secs is an object", boxes.invalid_settings(
            boxes.schemas()["modal"], {"key_file": "k", "log": "l", "ssh_key": "s", "start_secs": {"resume": 60}}))
        #: nothing is measured: the clamp of a measured hold is no setting
        self.assertIn("unknown ['idle_max_secs']", boxes.invalid_settings(schema, self.settings(idle_max_secs=600)))

    def test_the_budget_left_and_the_box_s_lifetime_bound_the_hold(self):
        fake, now = FakeProvider(), time.time()
        box = {"created": now - 600, "running_since": now - 600, "running_secs": 0.0}
        #: $10 ceiling, nothing spent: the lifetime's 20 minutes left bind
        self.assertAlmostEqual(gpu.hold_bound(fake, {}, boxes.Book(self.book), box, 30, now), 1200, delta=1)
        #: $9.50 spent: 50 cents less this box's ten minutes (42 cents) buy about 114 s at $2.52 an hour
        boxes.Book(self.book).record({"vm": "a", "dollars": 9.50})
        left = 10.0 - 9.50 - fake.cost(10, 10)
        self.assertAlmostEqual(gpu.hold_bound(fake, {}, boxes.Book(self.book), box, 30, now),
                               left / (fake.cost(1, 1) / 60), delta=1)
        boxes.Book(self.book).record({"vm": "b", "dollars": 0.4})
        self.assertEqual(gpu.hold_bound(fake, {}, boxes.Book(self.book), box, 30, now), 0.0)

    def test_the_minder_reads_the_box_s_last_action_whether_one_is_in_flight_and_its_clock(self):
        now = time.time()
        marks = gpu.read_marks(f"{int(now) - 10}\n\n{int(now)}\n")
        self.assertAlmostEqual(marks["last"], now - 10, delta=2)
        self.assertFalse(marks["busy"])
        none = gpu.read_marks(f"\nop-1\n{int(now)}\n")
        self.assertIsNone(none["last"])
        self.assertTrue(none["busy"])


class SpendBook(_Box):
    def test_two_writers_at_once_lose_no_session(self):
        import subprocess
        import sys

        root = Path(__file__).resolve().parents[1]
        code = ("import sys\nfrom fsla_devtools.graph import boxes\nb = boxes.Book(sys.argv[1])\n"
                "for i in range(40):\n    b.record({'vm': sys.argv[2] + str(i), 'dollars': 0.01})\n")
        writers = [subprocess.Popen([sys.executable, "-c", code, str(self.book), w], env={**os.environ,
                                    "PYTHONPATH": str(root)}) for w in ("a", "b")]
        self.assertEqual([w.wait(timeout=60) for w in writers], [0, 0])
        vms = sorted(s["vm"] for s in json.loads(self.book.read_text())["sessions"])
        self.assertEqual(vms, sorted(f"{w}{i}" for w in ("a", "b") for i in range(40)))

    def test_the_new_book_is_synced_before_it_replaces_the_old_and_the_directory_after(self):
        calls = []
        real_fsync, real_replace = os.fsync, Path.replace

        def fsync(fd):
            calls.append(("fsync", os.path.realpath(f"/proc/self/fd/{fd}")))
            real_fsync(fd)

        def replace(path, target):
            calls.append(("rename", str(target)))
            return real_replace(path, target)
        with mock.patch.object(boxes.os, "fsync", fsync), mock.patch.object(Path, "replace", replace):
            boxes.Book(self.book).record({"vm": "a", "dollars": 1.0})
        self.assertEqual([c[0] for c in calls], ["fsync", "rename", "fsync"])
        self.assertTrue(calls[0][1].endswith(".tmp"))
        self.assertEqual(calls[2][1], os.path.realpath(self.root))
        self.assertEqual(json.loads(self.book.read_text())["sessions"][0]["vm"], "a")
        self.assertEqual([p.name for p in self.root.glob(".book.json.*.tmp")], [])

    def test_a_provider_with_no_book_has_one_in_the_dev_config_made_with_its_ceiling(self):
        made = boxes.book("nebius", {"ceiling": 12.5})
        self.assertEqual(made.path, self.root / "books" / "nebius.json")
        self.assertEqual(made.read(), {"ceiling": 12.5, "sessions": []})
        made.record({"vm": "a", "dollars": 1.0})
        #: an existing book keeps its own ceiling
        self.assertEqual(boxes.book("nebius", {"ceiling": 99.0}).read()["ceiling"], 12.5)
        with self.assertRaisesRegex(SystemExit, "ceiling"):
            boxes.book("modal", {}).spent()
        self.assertEqual(boxes.book("nebius", {"book": str(self.book)}).path, self.book)

    def test_a_closed_session_s_book_is_committed_and_pushed_where_it_is_in_a_checkout(self):
        import subprocess

        self.assertEqual(boxes.Book(self.book).publish("a session"), "not in a git checkout")
        repo, remote = self.root / "scratch", self.root / "remote.git"

        def git(*args, where=repo):
            subprocess.run(["git", "-C", str(where), *args], check=True, capture_output=True)
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
        git("config", "user.email", "test@example.invalid")
        git("config", "user.name", "test")
        (repo / "other.txt").write_text("another's change, never committed by the book\n")
        book = boxes.Book(repo / "book.json")
        (repo / "book.json").write_text(json.dumps({"ceiling": 5.0, "sessions": []}))
        self.assertEqual(book.publish("a session"), "committed; not pushed (no upstream)")
        git("remote", "add", "origin", str(remote))
        git("push", "-q", "-u", "origin", "main")
        book.record({"vm": "a", "dollars": 1.0})
        self.assertEqual(book.publish("a session"), "committed and pushed")
        shown = subprocess.run(["git", "-C", str(remote), "show", "main:book.json"], capture_output=True, text=True)
        self.assertEqual(json.loads(shown.stdout)["sessions"][0]["vm"], "a")
        status = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True)
        self.assertIn("?? other.txt", status.stdout)

    def test_a_booking_from_another_repository_s_worktree_commits_only_in_the_book_s_repository(self):
        import subprocess

        def init(where):
            subprocess.run(["git", "init", "-q", "-b", "main", str(where)], check=True)
            for k, v in (("user.email", "t@example.invalid"), ("user.name", "t")):
                subprocess.run(["git", "-C", str(where), "config", k, v], check=True)
            (where / "f.txt").write_text("x\n")
            subprocess.run(["git", "-C", str(where), "add", "."], check=True)
            subprocess.run(["git", "-C", str(where), "commit", "-q", "-m", "init"], check=True)

        def count(where):
            return subprocess.run(["git", "-C", str(where), "rev-list", "--count", "HEAD"], capture_output=True,
                                  text=True).stdout.strip()
        theirs, caller = self.root / "bookrepo", self.root / "callerrepo"
        for r in (theirs, caller):
            r.mkdir()
            init(r)
        (theirs / "b.json").write_text(json.dumps({"ceiling": 5.0, "sessions": []}))
        (caller / "b.json").write_text("{}\n")
        before = os.getcwd()
        old = {k: os.environ.get(k) for k in ("GIT_DIR", "GIT_WORK_TREE")}
        try:
            os.chdir(caller)
            os.environ["GIT_DIR"], os.environ["GIT_WORK_TREE"] = str(caller / ".git"), str(caller)
            self.assertEqual(boxes.Book(theirs / "b.json").publish("a session"), "committed; not pushed (no upstream)")
            #: a relative book path is made absolute where the book is made, not followed into the cwd later
            self.assertEqual(boxes.Book("b.json").path, caller / "b.json")
        finally:
            os.chdir(before)
            for k, v in old.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.assertEqual(count(theirs), "2")
        self.assertEqual(count(caller), "1")

    def test_the_entrypoint_marks_every_action_s_start(self):
        import subprocess

        marks = self.root / "marks"
        op = self.root / "box" / "work" / "op-1" / "exec"
        op.mkdir(parents=True)
        text = boxes.ACTION_MARKS.replace(boxes.MARKS, str(marks))
        for _ in range(2):
            subprocess.run(["bash", "-euo", "pipefail", "-c", text], cwd=op, check=True)
        self.assertLessEqual(abs((marks / "last-action").stat().st_mtime - time.time()), 5)
        self.assertEqual(sorted(p.name for p in marks.iterdir()), ["last-action"])
        #: a mark that cannot be written never fails the action
        (self.root / "ro").write_text("")
        bad = boxes.ACTION_MARKS.replace(boxes.MARKS, str(self.root / "ro" / "marks")).replace("@ROOT@", "/x")
        done = subprocess.run(["bash", "-euo", "pipefail", "-c", bad + "echo ran"], cwd=op, check=True,
                              capture_output=True, text=True)
        self.assertEqual(done.stdout, "ran\n")


class Configs(_Box):
    def test_the_box_s_worker_reads_the_router_through_the_tunnel_and_offers_each_platform(self):
        entry = gpu.provider_entry(router.settings())
        out = gpu.worker_config(entry)
        #: no directory cache: each input hard-linked from the box's store (docs/specs/router/worker.md#the-input-staging)
        local = out["workers"][0]["local"]
        self.assertNotIn("directory_cache", local)
        port = entry["worker_port"]
        #: the router serves exactly that port: the worker API and its own CAS and AC
        served = {s["listener"]["http"]["socket_address"]: s["services"]
                  for s in router.nativelink_config(router.settings())["servers"]}
        self.assertIn("worker_api", served[f"127.0.0.1:{port}"])
        stores = {s["name"]: s for s in out["stores"]}
        #: one endpoint a tunnel, the worker API's port first
        #: the worker's own ping (T393) on every endpoint
        self.assertEqual(stores["ROUTER_CAS"]["grpc"]["endpoints"][0], {
            "address": f"grpc://127.0.0.1:{port}", "http2_keepalive_interval_s": gpu.WORKER_PING_SECS,
            "http2_keepalive_timeout_s": gpu.WORKER_PING_TIMEOUT_SECS})
        self.assertEqual(len(stores["ROUTER_CAS"]["grpc"]["endpoints"]), gpu.TUNNELS)
        #: its reach: its disk (the working store, filled and written), then this machine's tier through the router,
        #: written, never filled
        box = stores["BOX_CAS"]["fast_slow_union"]
        self.assertEqual((box["slow"], box["fast_direction"], box["slow_direction"]),
                         ({"ref_store": {"name": "ROUTER_CAS"}}, "both", "both"))
        self.assertEqual(box["fast"], {"ref_store": {"name": "BOX_DISK"}})
        self.assertTrue(stores["BOX_DISK"]["filesystem"]["content_path"].startswith(gpu.BOX_ROOT))
        #: THE BOX'S OWN DISK served on its loopback, read by the router through the first tunnel (`own_port`)
        [own] = [s for s in out["servers"] if s["name"] == "own"]
        self.assertEqual(own["listener"]["http"]["socket_address"], f"127.0.0.1:{gpu.BOX_OWN}")
        self.assertEqual(own["services"]["cas"], [{"instance_name": "", "cas_store": "BOX_DISK"}])
        worker = out["workers"][0]["local"]
        self.assertEqual(worker["worker_api_endpoint"]["uri"], f"grpc://127.0.0.1:{port}")
        self.assertEqual(worker["upload_action_result"], {"ac_store": "ROUTER_AC"})
        self.assertEqual(worker["entrypoint"], "/opt/fsla-worker/bin/fsla-action")
        #: the exclusive platform asks the whole capacity, so it runs alone; the shared one a quarter; the routing
        #: properties (architecture, grants) are the router's
        props = worker["platform_properties"]
        self.assertEqual(props["gpu_slots"], {"values": ["4"]})
        self.assertEqual(props["gpu-identity"], {"values": [IDENT]})
        self.assertEqual(props["gpu_arch"], {"values": ["sm_90a"]})
        self.assertEqual(props["gpu_exclusive"], {"values": ["granted"]})

    def test_the_worker_reads_buildbuddy_last_read_only_and_never_copies_it_to_the_router(self):
        key = self.root / "providers.key"
        key.write_text("dummy-providers-key-777")
        key.chmod(0o600)
        bb = {"buildbuddy": {"key_file": str(key), "providers_key_file": str(key)}}
        self.host(executors=[{"buildbuddy": {"key_file": str(key)}, "platforms": ["host"]},
                             {"nebius": self.settings(), "platforms": ["h100", "h100_exclusive"]}],
                  cache=[{"path": str(self.root / "tier"), "size_gb": 4}, bb])
        entry = gpu.provider_entry(router.settings())
        stores = {s["name"]: s for s in gpu.worker_config(entry)["stores"]}
        last = stores["BOX_CAS"]["fast_slow_union"]["slow"]["fast_slow_union"]
        #: the router's tiers first, then BuildBuddy behind its health state; what is read there streams past the
        #: router (update-only), and no output is written to BuildBuddy (read-only)
        self.assertEqual({k: v for k, v in last.items() if k != "slow"},
                         {"fast": {"ref_store": {"name": "ROUTER_CAS"}}, "fast_direction": "update",
                          "slow_direction": "read_only"})
        self.assertEqual(last["slow"]["health"]["name"], "buildbuddy")
        direct = last["slow"]["health"]["backend"]["grpc"]
        self.assertEqual(direct["endpoints"], [{"address": router.BUILDBUDDY, "tls_config": {"use_native_roots": True}}])
        #: the key's place holds its file's path, never the key
        self.assertEqual(direct["headers"], {router.HEADER: f"@@KEY:{key}@@"})
        self.assertNotIn("dummy-providers-key", json.dumps(stores))
        #: a router of no BuildBuddy tier: the worker reads the router alone
        self.host()
        plain = {s["name"]: s for s in gpu.worker_config(gpu.provider_entry(router.settings()))["stores"]}
        self.assertNotIn("grpcs://", json.dumps(plain["BOX_CAS"]))
        #: a box whose entry does not read BuildBuddy reads the router alone, beside a BuildBuddy tier
        self.host(executors=[{"buildbuddy": {"key_file": str(key)}, "platforms": ["host"]},
                             {"nebius": self.settings(), "platforms": ["h100", "h100_exclusive"],
                              "reads": ["disk", "tier"], "writes": ["disk", "tier"]}],
                  cache=[{"path": str(self.root / "tier"), "size_gb": 4}, bb])
        unread = {s["name"]: s for s in gpu.worker_config(gpu.provider_entry(router.settings()))["stores"]}
        self.assertNotIn("grpcs://", json.dumps(unread["BOX_CAS"]))

    def test_the_providers_key_reaches_the_box_s_memory_alone(self):
        key = self.root / "providers.key"
        key.write_text("dummy-providers-key-777\n")
        key.chmod(0o600)
        bb = {"buildbuddy": {"key_file": str(key), "providers_key_file": str(key)}}
        self.host(executors=[{"buildbuddy": {"key_file": str(key)}, "platforms": ["host"]},
                             {"nebius": self.settings(), "platforms": ["h100", "h100_exclusive"]}],
                  cache=[{"path": str(self.root / "tier"), "size_gb": 4}, bb])
        entry = gpu.provider_entry(router.settings())
        seen = []
        done = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch.object(gpu, "ssh", side_effect=lambda *a, **k: seen.append((a[2], k["stdin"])) or done):
            gpu._worker_up({"ssh_key": "/k"}, "203.0.113.7", entry)
            gpu._worker_up({"ssh_key": "/k"}, "203.0.113.7", entry, mock.Mock(key_env="KEY_VAR", volume=None,
                                                                                 worker=boxes.WORKER))
        (command, stdin), (theirs, their_stdin) = seen
        #: filled here, written only into the box's tmpfs (refused without one), the worker's path a link to it
        self.assertIn('"dummy-providers-key-777"', stdin)
        self.assertIn("stat -f -c %T /run/fsla-box", command)
        self.assertIn(f"cat > {gpu.BOX_MEMORY_CONFIG}", command)
        self.assertIn(f"ln -sfn {gpu.BOX_MEMORY_CONFIG} {gpu.BOX_CONFIG}", command)
        self.assertNotIn(f"cat > {gpu.BOX_CONFIG}", command)
        self.assertNotIn("dummy-providers-key", command)
        #: a box holding the key itself (Modal's secret) gets the config with the place for it alone
        self.assertNotIn("dummy-providers-key", their_stdin)
        self.assertIn(json.dumps(gpu.KEY_PLACE), their_stdin)
        self.assertNotIn(str(key), their_stdin)

    def test_each_tunnel_is_an_ssh_of_its_own(self):
        entry = gpu.provider_entry(router.settings())
        ports = gpu.tunnel_ports(entry)
        self.assertEqual((ports[0], len(ports), len(set(ports))), (entry["worker_port"], gpu.TUNNELS, gpu.TUNNELS))
        argv = gpu.tunnel_argv({"ssh_key": "/k"}, "203.0.113.7", entry["worker_port"], ports[1])
        self.assertIn(f"{ports[1]}:127.0.0.1:{entry['worker_port']}", argv)
        stores = {s["name"]: s for s in gpu.worker_config(entry)["stores"]}
        self.assertEqual([e["address"] for e in stores["ROUTER_CAS"]["grpc"]["endpoints"]],
                         [f"grpc://127.0.0.1:{p}" for p in ports])

    def test_the_buildbuddy_count_is_what_neither_the_router_nor_a_volume_held(self):
        root, vol, started = self.root / "box", self.root / "vol", self.root / "started"
        for d in (root / "cas" / "d2", vol / "cas" / "d2", self.root / "tier" / "cas" / "d2"):
            d.mkdir(parents=True)
        started.touch()
        then = started.stat().st_mtime
        old = then - 3600
        #: on the box since the worker started: A (the router has it), B (the Volume had it), C (BuildBuddy's alone);
        #: D on the box from before
        for name, size in (("aaaa-10-3", 10), ("bbbb-20-3", 20), ("cccc-30-3", 30), ("dddd-40-3", 40)):
            (root / "cas" / "d2" / name).write_bytes(b"x" * size)
        os.utime(root / "cas" / "d2" / "dddd-40-3", (old, old))
        (vol / "cas" / "d2" / "bbbb-20-1").write_bytes(b"x" * 20)
        os.utime(vol / "cas" / "d2" / "bbbb-20-1", (old, old))
        (self.root / "tier" / "cas" / "d2" / "aaaa-10-9").write_bytes(b"x" * 10)
        here = subprocess.run([sys.executable, "-I", "-", str(root), str(vol), str(started)], input=gpu._EGRESS,
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(json.loads(here.stdout), {"aaaa-10": 10, "cccc-30": 30})
        with mock.patch.object(gpu, "ssh", return_value=mock.Mock(returncode=0, stdout=here.stdout, stderr="")):
            self.assertEqual(gpu.buildbuddy_egress({}, "203.0.113.7"), {"blobs": 1, "bytes": 30})

    def test_the_tunnel_forwards_the_provider_s_server_to_the_box_s_loopback(self):
        argv = gpu.tunnel_argv({"ssh_key": "/k"}, "203.0.113.7", 50161)
        self.assertEqual(argv[-1], "root@203.0.113.7")
        self.assertEqual([a for a in argv if "127.0.0.1" in a], ["50161:127.0.0.1:50161"])
        self.assertIn("ExitOnForwardFailure=yes", argv)

    def test_the_box_sends_with_bbr_and_large_buffers_and_the_limits_are_not_the_relays(self):
        # T396: a flow at 175 ms with ~60 KB in flight moves 0.3 MB/s; the relays (unwaited 256 KiB copies) and ssh's
        # 2 MiB channel window allow far more, so the box's TCP is the limit and the recipe sets it
        from fsla_devtools.graph import worker_program

        rtt = 0.175
        self.assertAlmostEqual(60e3 / rtt / 1e6, 0.34, places=2)
        self.assertGreater(2 * 1024 * 1024 / rtt / 1e6, 10)
        self.assertGreaterEqual(worker_program.CHUNK, 256 * 1024)
        script = gpu.prepare_script(set())
        step = script.split("step net\n")[1].split("step ")[0]
        self.assertIn("modprobe tcp_bbr", step)
        self.assertIn(gpu.BOX_NET_CONF, step)
        conf = step.split("<<'FSLA_EOF'\n")[1].split("\nFSLA_EOF")[0]
        self.assertIn("net.ipv4.tcp_congestion_control = bbr", conf)
        self.assertIn("net.core.default_qdisc = fq", conf)
        wmax = int(conf.split("net.ipv4.tcp_wmem = ")[1].split()[2])
        self.assertGreaterEqual(wmax, 100e6 * rtt)

    def test_the_recipe_carries_the_pins_and_the_guards_its_platforms_grant(self):
        base, nl = pinned.read_pin("devbox_base"), pinned.read_pin("nativelink")
        script = gpu.prepare_script({"gpu_clock_lock", "gpu_counters"})
        self.assertIn(f"docker pull -q {base['image']}@{base['digest']}", script)
        self.assertIn(nl["asset_sha256"], script)
        self.assertIn("NVreg_RestrictProfilingToAdminUsers=0", script)
        self.assertIn("--network none", script)
        # no capability is added: the profiles' JSON names CAP_SYS_ADMIN only as the default's own condition
        self.assertNotIn("--cap-add", script)
        self.assertNotIn("--privileged", script)
        wunit = script.split("cat > /etc/systemd/system/fsla-box-worker.service <<'FSLA_EOF'\n")[1].split("FSLA_EOF")[0]
        self.assertNotIn("SYS_ADMIN", wunit)
        #: THE BOX'S WORKER is a long-lived container of the one image (the base and the worker layer), its root
        #: read-only, no network but its relays to the tunnels, every GPU, the box's security options
        from fsla_devtools.graph import worker as one

        self.assertIn(f"echo {one.image_tag()} > {gpu.WORKER_IMAGE_FILE}", script)
        for part in ("docker run --rm --name fsla-worker --init --read-only", "--network none",
                     "--device nvidia.com/gpu=all", f"$(cat {gpu.WORKER_IMAGE_FILE})",
                     "$(cat /etc/fsla-box/security-opts)",
                     "/opt/fsla-worker/bin/fsla-worker run --nativelink /opt/fsla-worker/bin/nativelink"):
            self.assertIn(part, wunit)
        #: GPU session 4: the NVIDIA runtime's hook mounts a populated tmpfs over /proc/driver/nvidia, and linux-sandbox's
        #: proc mount is refused under it -- the box's GPUs come through CDI, its spec written before each start, and the
        #: prepare checks the sandbox in the worker's own container shape, failing with the proc mounts where it cannot
        self.assertNotIn("--gpus", wunit)
        #: A2 (on the box): the toolkit's own spec (/var/run/cdi, its refresh service's) carries a hook that mounts a
        #: params file over /proc/driver/nvidia/params, under which the sandbox's proc mount is refused: the spec is
        #: written there without it, after that service
        self.assertIn("ExecStartPre=/bin/bash -c 'nvidia-ctk cdi generate --disable-hook disable-device-node-modification "
                      "--output=/var/run/cdi/nvidia.yaml >/dev/null && rm -f /etc/cdi/nvidia.yaml'", wunit)
        self.assertIn("After=docker.service nvidia-cdi-refresh.service", wunit)
        check = script[script.index("step sandbox-check"):script.index("step units")]
        for part in ("docker run --rm --name fsla-sandbox-check", "--device nvidia.com/gpu=all",
                     "$(cat /etc/fsla-box/security-opts)", f"$(cat {gpu.WORKER_IMAGE_FILE})",
                     "/opt/fsla-worker/bin/linux-sandbox -h /tmp/r -W /tmp/r/w", "-N -H -R -- /bin/true",
                     "grep ' /proc' /proc/self/mountinfo"):
            self.assertIn(part.replace("'", "'\"'\"'") if "grep" in part else part, check)
        self.assertLess(script.index("step gpu-cdi"), script.index("step sandbox-check"))
        self.assertIn(one.layer_shell(gpu.LAYER_DIR), script)
        self.assertIn("ExecStart=/usr/bin/python3 -I /var/lib/fsla-box-layer/bin/fsla-worker host "
                      "/etc/fsla-box/host-relays.json", script)
        #: the clock lock is the host agent as a system service, never a lock at boot and never a sudoers rule: an
        #: earlier recipe's boot guard and its rule are removed and the clock reset
        from fsla_devtools import agent

        self.assertIn(f"cat > {agent.INSTALLED} <<'FSLA_EOF'\n{agent.SERVER.read_text().rstrip()}\nFSLA_EOF\n", script)
        unit = script.split(f"cat > {gpu.AGENT_UNIT} <<'FSLA_EOF'\n")[1].split("FSLA_EOF")[0]
        self.assertIn(f"ExecStart={agent.INSTALLED} serve --idle-secs 0 --gpu-slots 2 ", unit)
        self.assertIn('"--level=NVIDIA H100 80GB HBM3=1980"', unit)
        self.assertIn("systemctl enable fsla-host-agent.service; systemctl restart fsla-host-agent.service", script)
        self.assertIn(f"{agent.INSTALLED} offers\n", script)
        self.assertIn("rm -f /etc/sudoers.d/fsla-box-clock\n", script)
        self.assertNotIn("NOPASSWD", script)
        self.assertIn("systemctl disable --now fsla-box-clock.service", script)
        self.assertNotIn("enable --now fsla-box-clock", script)
        self.assertNotIn("-lgc", script.replace(agent.SERVER.read_text().rstrip(), ""))
        #: the actions on the box reach the agent: its directory mounted at its own path, read-only; no lock directory
        self.assertIn("-v /var/tmp/fsla-agent:/var/tmp/fsla-agent:ro", wunit)
        self.assertNotIn("/tmp/fsla-locks", script)
        bare = gpu.prepare_script(set())
        self.assertNotIn("NOPASSWD", bare)
        self.assertIn("rm -f /etc/sudoers.d/fsla-box-clock\n", bare)
        #: the agent runs on every box, its quiet lock held by every action (exclusive for a quiet host's step); with
        #: no clock grant its clock backend is none, so it offers no clock lock
        bare_unit = bare.split(f"cat > {gpu.AGENT_UNIT} <<'FSLA_EOF'\n")[1].split("FSLA_EOF")[0]
        self.assertIn(f"ExecStart={agent.INSTALLED} serve --idle-secs 0 --gpu-slots 2 ", bare_unit)
        self.assertIn(" --clock none", bare_unit)
        self.assertNotIn("--clock none", unit)
        #: every action's entrypoint is the worker layer's (tests/test_worker.py): the quiet lock, and the card's
        action = one._action()
        self.assertIn('if [ "${FSLA_HOST_QUIET:-}" = granted ]; then quiet_mode=exclusive; fi', action)
        self.assertIn('lock+=(--gpu "$gpu_mode")', action)
        self.assertNotIn("NVreg_RestrictProfilingToAdminUsers", bare)
        #: a box holds the digest of the recipe that prepared it; another recipe's is prepared again
        self.assertTrue(script.endswith(f"echo {gpu.recipe_digest_of({'gpu_clock_lock', 'gpu_counters'})} > "
                                        f"{gpu.RECIPE_MARK}\n"))
        self.assertNotEqual(gpu.recipe_digest_of(set()), gpu.recipe_digest_of({"gpu_clock_lock", "gpu_counters"}))

    def test_the_pinned_nativelink_is_installed_by_its_release_s_digest_not_its_version_line(self):
        #: 2026-11-29, live: every fork release says `nativelink 1.9.0`, so a box holding fsla.1 kept it under fsla.5
        from fsla_devtools import pinned

        nl = pinned.read_pin("nativelink")
        script = gpu.prepare_script(set())
        self.assertIn(f"if [ \"$(cat {gpu.NATIVELINK_MARK} 2>/dev/null)\" != {nl['asset_sha256']} ]; then", script)
        self.assertIn(f"  echo {nl['asset_sha256']} > {gpu.NATIVELINK_MARK}\nfi\n", script)
        self.assertNotIn("--version 2>/dev/null | grep -qx", script)

    def test_the_action_container_gets_its_user_namespaces_from_two_profiles_and_no_capability(self):
        script = gpu.prepare_script(set())
        self.assertIn("cat > /etc/fsla-box/seccomp.json", script)
        self.assertIn("apparmor_parser -r /etc/apparmor.d/fsla-box-action", script)
        # the host's options: on AppArmor, both profiles and docker's masks in the profile; without it, seccomp alone
        with_aa = ("echo '--security-opt seccomp=/etc/fsla-box/seccomp.json --security-opt apparmor=fsla-box-action "
                   "--security-opt systempaths=unconfined' > /etc/fsla-box/security-opts")
        without = "echo '--security-opt seccomp=/etc/fsla-box/seccomp.json' > /etc/fsla-box/security-opts"
        self.assertIn(with_aa, script)
        self.assertIn(without, script)
        self.assertLess(script.index("apparmor_parser -r"), script.index(with_aa))
        self.assertLess(script.index(with_aa), script.index("else\n  " + without))
        # the worker container's run reads them
        self.assertIn("$(cat /etc/fsla-box/security-opts) ", script)
        for word in ("seccomp=unconfined", "apparmor=unconfined", "--privileged", "--cap-add"):
            self.assertNotIn(word, script)


class SandboxProfiles(unittest.TestCase):
    def test_the_seccomp_profile_is_docker_s_default_with_exactly_the_namespace_syscalls_allowed(self):
        default = json.loads((box_sandbox.HERE / "box_seccomp_default.json").read_text())
        mine = box_sandbox.seccomp_profile()
        rest = {"defaultAction", "defaultErrnoRet", "archMap"}
        self.assertEqual({k: default[k] for k in rest}, {k: mine[k] for k in rest})
        self.assertEqual(set(mine), set(default))

        def allowed(profile, caps):
            names = set()
            for g in profile["syscalls"]:
                inc = g.get("includes") or {}
                if g["action"] == "SCMP_ACT_ALLOW" and not g.get("args") and set(inc.get("caps", [])) <= caps \
                        and not inc.get("arches") and not inc.get("minKernel") and not g.get("excludes"):
                    names |= set(g["names"])
            return names
        # without a capability the profile allows the default's set and the namespace syscalls, nothing else
        self.assertEqual(allowed(mine, set()) - allowed(default, set()), set(box_sandbox.USERNS_SYSCALLS))
        self.assertEqual(allowed(default, set()) - allowed(mine, set()), set())
        # the rest of the CAP_SYS_ADMIN group stays behind the capability (setns, fsopen, bpf, ...)
        for name in ("setns", "fsopen", "bpf", "perf_event_open", "clone3", "umount"):
            self.assertNotIn(name, allowed(mine, set()))
            self.assertIn(name, allowed(mine, {"CAP_SYS_ADMIN"}) | {"clone3"})
        self.assertEqual(mine["defaultAction"], "SCMP_ACT_ERRNO")

    def test_the_apparmor_profile_lifts_only_the_namespace_for_its_own_container(self):
        text = box_sandbox.apparmor_profile()
        self.assertIn("profile fsla-box-action ", text)
        self.assertIn("  userns,\n", text)
        self.assertIn("  mount,\n", text)
        self.assertNotIn("deny mount", text)
        self.assertNotIn("unconfined,", text.replace("peer=unconfined", ""))
        self.assertIn("deny @{PROC}/kcore rwklx,", text)
        old = box_sandbox.apparmor_profile(False)
        self.assertNotIn("abi <abi/4.0>", old)
        self.assertNotIn("userns", old)
        self.assertIn("deny @{PROC}/keys rwklx,", old)

    def test_docker_s_masks_are_denials_in_the_profile_wherever_systempaths_lifts_them(self):
        """`systempaths=unconfined` (so the kernel mounts a fresh proc in linux-sandbox's user namespace) unmounts
        docker's masked and read-only paths; the AppArmor profile closes each instead, and is named with it."""
        text = box_sandbox.apparmor_profile()
        self.assertEqual(text.count("{"), text.count("}"))
        for path in box_sandbox.MASKED_PATHS:
            glob = path.replace("/proc/", "@{PROC}/", 1)
            rule = f"  deny {glob[:-1]}{{,/**}} rwklx,\n" if path.endswith("/") else f"  deny {glob} rwklx,\n"
            self.assertIn(rule, text)
        for path in box_sandbox.READONLY_PATHS:
            if path == "/proc/sys/":
                continue
            glob = path.replace("/proc/", "@{PROC}/", 1)
            rule = f"  deny {glob[:-1]}{{,/**}} wklx,\n" if path.endswith("/") else f"  deny {glob} wklx,\n"
            self.assertIn(rule, text)
        # docker's lists (moby daemon/pkg/oci/defaults.go): every masked and read-only path it sets
        docker_masked = {"/proc/acpi", "/proc/asound", "/proc/interrupts", "/proc/kcore", "/proc/keys",
                         "/proc/latency_stats", "/proc/sched_debug", "/proc/scsi", "/proc/timer_list",
                         "/proc/timer_stats", "/sys/devices/virtual/powercap", "/sys/firmware"}
        self.assertLessEqual(docker_masked, {p.rstrip("/") for p in box_sandbox.MASKED_PATHS})
        self.assertIn("/sys/devices/system/cpu/cpu[0-9]*/thermal_throttle/", box_sandbox.MASKED_PATHS)
        self.assertEqual({p.rstrip("/") for p in box_sandbox.READONLY_PATHS},
                         {"/proc/bus", "/proc/fs", "/proc/irq", "/proc/sys", "/proc/sysrq-trigger"})
        # the rules sit inside the profile's block, before its close
        self.assertLess(text.index("deny @{PROC}/sys{,/**} klx,"), text.rindex("}\n"))

    def test_every_write_under_proc_sys_is_denied_but_the_sandbox_s_own_network_namespace_s_ping_range(self):
        """A2 (on the box): linux-sandbox's `-N` writes its new namespace's net/ipv4/ping_group_range; docker's template
        rule's negated classes matched "/" and so reached all of /proc/sys. AppArmor's matching as modelled here: `*` and
        `?` never match "/", `**` does, and a negated class matches "/" unless it names it."""
        import re

        def regex(glob: str) -> str:
            out, i = "", 0
            while i < len(glob):
                if glob.startswith("**", i):
                    out, i = out + ".*", i + 2
                elif glob[i] == "{":
                    depth, j, parts, begun = 0, i, [], i + 1
                    while True:
                        depth += {"{": 1, "}": -1}.get(glob[j], 0)
                        if glob[j] == "," and depth == 1:
                            parts.append(glob[begun:j])
                            begun = j + 1
                        if depth == 0:
                            break
                        j += 1
                    parts.append(glob[begun:j])
                    out, i = out + "(?:" + "|".join(regex(part) for part in parts) + ")", j + 1
                elif glob[i] == "[":
                    j = glob.index("]", i)
                    out, i = out + glob[i:j + 1], j + 1
                else:
                    out, i = out + {"*": "[^/]*", "?": "[^/]"}.get(glob[i], re.escape(glob[i])), i + 1
            return out

        text = box_sandbox.apparmor_profile()
        writes = [m.group(1).replace("@{PROC}", "/proc")
                  for m in re.finditer(r"^  deny (\S+) [rwklx]*w[rwklx]*,$", text, re.M)]

        def denied(path: str) -> list[str]:
            return [g for g in writes if re.fullmatch(regex(g), path)]

        self.assertEqual(denied("/proc/sys/net/ipv4/ping_group_range"), [])
        for path in ("/proc/sys/net/ipv4/ip_forward", "/proc/sys/kernel/sysrq", "/proc/sys/vm/swappiness",
                     "/proc/sys/net/ipv4/ping_group_rangex", "/proc/sys/net/ipv6/conf/all/forwarding",
                     "/proc/sysrq-trigger", "/proc/kcore", "/proc/bus/pci/x", "/proc/driver/x", "/proc/acpi/x"):
            self.assertTrue(denied(path), path)
        #: docker's own rule, unmended, reached the ping range (its classes match "/")
        self.assertTrue(re.fullmatch(regex("/proc/{[^1-9],[^1-9][^0-9],[^1-9s][^0-9y][^0-9s],[^1-9][^0-9][^0-9][^0-9]*}/**"),
                                     "/proc/sys/net/ipv4/ping_group_range"))
        # systempaths=unconfined only with the profile that holds the masks; never a capability
        self.assertEqual(box_sandbox.security_opts(), ["--security-opt", "seccomp=/etc/fsla-box/seccomp.json",
                                                       "--security-opt", "apparmor=fsla-box-action",
                                                       "--security-opt", "systempaths=unconfined"])
        self.assertEqual(box_sandbox.security_opts(False), ["--security-opt", "seccomp=/etc/fsla-box/seccomp.json"])


class IdleGuard(unittest.TestCase):
    """THE BOX-SIDE IDLE GUARD (boxes.IDLE_GUARD), run here in a directory of its own: the box ends itself once no
    action is in flight and none began for its hold plus the margin, whatever the desk does."""

    def setUp(self):
        boxctl.MEMORY.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.marks, self.work, self.hold = root / "marks", root / "box" / "work", root / "hold"
        self.marks.mkdir()
        self.work.mkdir(parents=True)
        self.script = root / "fsla-box-idle"
        self.script.write_text(boxes.idle_guard(str(root / "box"), f"echo ended > {root / 'ended'}", poll=1,
                                                marks=str(self.marks), hold_file=str(self.hold)))
        self.script.chmod(0o755)
        self.ended = root / "ended"

    def once(self) -> bool:
        import subprocess

        return subprocess.run(["bash", str(self.script), "once"]).returncode == 0

    def aged(self, path: Path, secs: int) -> None:
        path.touch()
        os.utime(path, (time.time() - secs, time.time() - secs))

    def test_it_ends_the_box_once_no_action_began_for_the_hold_and_its_margin(self):
        self.hold.write_text("300\n")
        self.aged(self.marks / "last-action", 300 + boxes.IDLE_MARGIN_SECS + 5)
        self.assertTrue(self.once())
        self.aged(self.marks / "last-action", 300 + boxes.IDLE_MARGIN_SECS - 30)
        self.assertFalse(self.once())

    def test_an_action_in_flight_holds_the_box_however_old_the_last_start(self):
        self.hold.write_text("60\n")
        self.aged(self.marks / "last-action", 10_000)
        (self.work / "op-1").mkdir()
        self.assertFalse(self.once())

    def test_before_any_action_the_guard_counts_from_its_arming(self):
        self.hold.write_text("60\n")
        self.aged(self.marks / "armed", 60 + boxes.IDLE_MARGIN_SECS + 5)
        self.assertTrue(self.once())
        self.aged(self.marks / "armed", 10)
        self.assertFalse(self.once())

    def test_no_hold_or_a_hold_that_is_no_number_ends_nothing(self):
        self.aged(self.marks / "last-action", 10_000)
        self.assertFalse(self.once())
        self.hold.write_text("soon\n")
        self.assertFalse(self.once())

    def test_its_loop_runs_the_box_s_end_and_exits(self):
        import subprocess

        self.hold.write_text("0\n")
        self.aged(self.marks / "last-action", boxes.IDLE_MARGIN_SECS + 5)
        done = subprocess.run(["bash", str(self.script)], capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(self.ended.read_text(), "ended\n")
        self.assertIn("the box ends", done.stdout)

    def test_the_recipe_installs_it_as_a_unit_from_every_boot_and_the_box_powers_off(self):
        script = gpu.prepare_script(set())
        self.assertIn("/usr/local/bin/fsla-box-idle", script)
        self.assertIn("/etc/systemd/system/fsla-box-idle.service", script)
        self.assertIn("systemctl poweroff", script)
        self.assertIn("enable fsla-box-relay.service fsla-box-worker.service fsla-box-idle.service", script)


class StepTimeout(unittest.TestCase):
    """A STEP'S OWN TIMEOUT on a box (boxes.STEP_TIMEOUT, step_run): a device action's stated timeout bounds its run,
    and its end past it is the worker's timeout (its side channel), never a fault."""

    def run_step(self, command: str | list[str], timeout: str | None, left: float | None = None) -> tuple[int, str]:
        """The step under a box's entrypoint (`STEP_TIMEOUT`, `box_end`, `step_run`): its exit code and its side
        channel; with `left`, the box ends that many seconds from now (its end file, `boxes.END_FILE`), else none
        written."""
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            channel, end, deadline = Path(tmp) / "side", Path(tmp) / "end", Path(tmp) / "deadline"
            deadline.write_text(boxes.deadline_script(str(end)))
            deadline.chmod(0o755)
            if left is not None:
                end.write_text(f"{int(time.time() + boxes.END_MARGIN_SECS + left)}\n")
            env = {**os.environ, "FSLA_SIDE_CHANNEL": str(channel)}
            env.pop("FSLA_STEP_TIMEOUT_S", None)
            if timeout:
                env["FSLA_STEP_TIMEOUT_S"] = timeout
            script = ("set -euo pipefail\n" + boxes.STEP_TIMEOUT + boxes.box_end(str(deadline), str(end))
                      + boxes.step_run('"$@"'))
            argv = command.split() if isinstance(command, str) else command
            done = subprocess.run(["bash", "-c", script, "step", *argv], env=env, timeout=90,
                                  capture_output=True, text=True)
            self.said = done.stderr
            return done.returncode, channel.read_text() if channel.exists() else ""

    def test_a_step_past_its_stated_timeout_ends_as_a_timeout(self):
        rc, said = self.run_step("sleep 5", "1")
        self.assertEqual(rc, 124)
        self.assertEqual(json.loads(said), {"failure": "timeout"})

    def test_a_step_within_it_or_with_none_keeps_its_own_exit(self):
        self.assertEqual(self.run_step("true", "30"), (0, ""))
        self.assertEqual(self.run_step("false", None), (1, ""))
        #: and under a box's end far off
        self.assertEqual(self.run_step("false", "30", left=600), (1, ""))
        self.assertEqual(self.run_step("true", None, left=600), (0, ""))

    def test_a_step_still_running_at_its_box_s_end_is_killed_there_as_a_timeout_and_says_so(self):
        #: T140: placed by its expected run, a step whose timeout (or, a test's, the worker's) runs past the box's end
        #: no wall-clock bound: the step sleeps 120 s and `run_step` gives up at 90, so a step that ran on to its own end
        #: (exit 0, or the run's timeout) fails here, while a loaded runner's slow start (15 s seen on CI, T270) cannot
        for timeout in ("600", None):
            rc, said = self.run_step("sleep 120", timeout, left=1)
            self.assertEqual((rc, json.loads(said)), (124, {"failure": "timeout"}))
            self.assertIn("fsla-box: the step was killed at the box's end, 1 s after it began", self.said)
            self.assertIn(f"its own timeout {timeout or 'none'}", self.said)
        #: a step that ignores the TERM is killed after the 30 s grace, its `timeout` with it (exit 137, the desk lab's
        #: first run, T140): a timeout all the same
        rc, said = self.run_step(["bash", "-c", "trap '' TERM; sleep 60"], None, left=1)
        self.assertEqual((rc, json.loads(said)), (124, {"failure": "timeout"}), self.said)
        self.assertIn("killed at the box's end", self.said)
        #: its own timeout first: killed by that, saying nothing of the box
        rc, said = self.run_step("sleep 30", "1", left=600)
        self.assertEqual((rc, json.loads(said)), (124, {"failure": "timeout"}))
        self.assertNotIn("box's end", self.said)

    def test_every_box_s_entrypoint_runs_its_step_under_its_deadline(self):
        from fsla_devtools.graph import worker as one

        script = gpu.prepare_script(set())
        self.assertIn(f"cat > {boxes.DEADLINE_BIN} <<'FSLA_EOF'", script)
        self.assertIn(f"$(cat {boxes.END_FILE} 2>/dev/null || true)", script)
        #: the one entrypoint, in the layer the recipe writes, runs its step under the box's end
        action = one._action()
        end = boxes.box_end(f"{one.LAYER}/bin/fsla-deadline")
        self.assertIn(end, action)
        self.assertLess(action.index(boxes.STEP_TIMEOUT), action.index(end))
        self.assertIn(f"cat > {gpu.LAYER_DIR}/bin/fsla-deadline <<'FSLA_LAYER_EOF'", script)

    def test_the_worker_takes_its_longest_step_from_the_box_s_lifetime_and_hands_the_stated_timeout_on(self):
        from fsla_devtools.graph import router as routes

        provider = {"kind": "nebius", "settings": {"minutes": 150}, "worker_port": 50161,
                    "platforms": [{"name": "h100", "properties": {"gpu_arch": "sm_90a", "gpu_slots": "1"}}],
                    "reach": {"reads": ["disk", "tier"], "writes": ["disk", "tier"], "kinds": {"tier": "local"}}}
        worker = gpu.worker_config(provider)["workers"][0]["local"]
        self.assertEqual(worker["max_action_timeout_s"], 150 * 60)
        self.assertEqual(worker["additional_environment"]["FSLA_STEP_TIMEOUT_S"], {"property": routes.TIMEOUT})
        self.assertEqual(worker["additional_environment"]["FSLA_SIDE_CHANNEL"], "side_channel_file")


class Registration(_Box):
    def test_a_provider_s_platforms_register_whatever_box_is_up(self):
        #: the router places each step and starts a box on demand: Bazel sees the need sets, never a box's state
        self.assertIsNone(gpu.read_state("nebius"))
        up = platforms.remote()
        self.assertEqual([p["name"] for p in up], ["h100", "h100_exclusive"])
        self.assertEqual(up[0]["exec_properties"]["gpu_arch"], "sm_90a")
        self.assertEqual(up[0]["exec_properties"]["gpu_image"], router.box_image())

    def test_under_a_router_of_boxes_alone_bazel_s_host_platform_keeps_its_actions_here(self):
        line = (f"build --allowed_strategies_by_exec_platform={platforms.HOST_RESOLVED}="
                f"{platforms.HOST_STRATEGIES}")
        #: the host agent's directory, the sandbox's one lock input, the test's own
        (self.root / "agent").mkdir()
        self.host(agent_dir=str(self.root / "agent"))
        lines = platforms.rc_lines(self.root / "platforms", mounts={f"host:{self.root}/agent": "test"})
        self.assertIn(line, lines)
        #: the repository's canonical name in every workspace (Bazel 9.3.1); this machine's own platform's line is the
        #: local sandbox's alone, by its canonical name (a test's spawn follows its test exec group's platform)
        self.assertEqual(platforms.HOST_RESOLVED, "@@platforms//host:host")
        self.assertEqual([x for x in lines if ":local=" in x],
                         [f"build --allowed_strategies_by_exec_platform={platforms.LOCAL_RESOLVED}=linux-sandbox"])
        #: beside BuildBuddy, the default route takes them
        key = self.root / "bb.key"
        key.write_text("dummy")
        key.chmod(0o600)
        bb = {"buildbuddy": {"key_file": str(key)}}
        self.host(executors=[{**bb, "platforms": ["host"]}, {"nebius": self.settings(), "platforms": ["h100"]}],
                  cache=[{"path": str(self.root / "tier"), "size_gb": 4},
                         {"buildbuddy": {"key_file": str(key), "providers_key_file": str(key)}}],
                  agent_dir=str(self.root / "agent"))
        self.assertNotIn(line, platforms.rc_lines(self.root / "platforms", mounts={f"host:{self.root}/agent": "test"}))

    def test_up_needs_the_state_running_and_the_tunnel_open(self):
        self.assertFalse(gpu.up({"state": "running", "tunnel": None}))
        self.assertTrue(gpu.up({"state": "running", "tunnel": os.getpid()}))
        self.assertFalse(gpu.up({"state": "stopped", "tunnel": os.getpid()}))
        #: a state read as None is no box, never the router's first provider's (a second provider's start once took
        #: the first's box for its own)
        gpu.write_state({"kind": "nebius", "state": "running", "tunnel": os.getpid(), "box": {"id": "vm"}}, "nebius")
        self.assertTrue(gpu.up())
        self.assertFalse(gpu.up(None))


class FakeProvider:
    kind, stops = "nebius", True

    def __init__(self):
        self.calls = []

    def start(self, image, minutes, command=None, instance=None, taken=(), labels=None):
        self.calls.append(("start", image, minutes))
        self.command, self.instance, self.taken, self.labels = command, instance, taken, labels
        now = time.time()
        return boxes.Box(kind="nebius", id="vm-1", name="fsla-box-x", address="203.0.113.7", created=now - 60,
                         running_since=now - 30, phases={})

    def status(self, box):
        return boxes.Status("RUNNING", box.address, True)

    def stop(self, box):
        self.calls.append(("stop", box.id))
        box.running_secs += 600
        box.running_since, box.address = None, None
        return boxes.Status("STOPPED", None, True)

    def resume(self, box):
        self.calls.append(("resume", box.id))
        box.address, box.running_since = "203.0.113.8", time.time()
        return box

    def destroy(self, box):
        self.calls.append(("destroy", box.id))
        box.running_since = None
        return True

    def save_image(self, box, family):
        return "image-1"

    def label(self, box, labels):
        self.calls.append(("label", box.id, dict(labels)))
        return True

    def cost(self, running, minutes):
        return round((2.5 * running + 0.02 * minutes) / 60, 3)


FAKE_CLI = r'''#!/usr/bin/env python3
import json, sys
from contextlib import redirect_stderr
from pathlib import Path
here = Path(__file__).parent
state = json.loads((here / "state.json").read_text())
args = sys.argv[3:]
with open(here / "calls.txt", "a") as f:
    f.write(" ".join(args) + "\n")
kind, verb = args[1], args[2]
items = state.setdefault(kind, {})
def rid():
    return args[args.index("--id") + 1]
if verb == "get":
    if rid() not in items:
        print("rpc error: code = NotFound", file=sys.stderr); sys.exit(1)
    print(json.dumps(items[rid()]))
elif verb == "list":
    if state.get("listing_fails"):
        sys.exit(1)
    print(json.dumps({"items": list(items.values())}))
elif verb == "delete":
    state["deletes"] = state.get("deletes", 0) + 1
    if state["deletes"] > state.get("deletes_before_gone", 0):
        items.pop(rid(), None)
elif verb == "create" and kind == "image":
    name = args[args.index("--name") + 1]
    n = len(state.get("image", {})) + state.get("images_made", 0) + 1
    state["images_made"] = state.get("images_made", 0) + 1
    ident = f"img-{n}"
    items[ident] = {"metadata": {"id": ident, "name": name, "created_at": f"2026-11-29T12:00:{n:02d}Z"},
                    "spec": {"image_family": args[args.index("--image-family") + 1]}}
    print(json.dumps(items[ident]))
elif verb == "stop":
    items[rid()]["status"]["state"] = "STOPPED"
elif verb == "start":
    if state.get("start_exit"):
        print("Error: operation failed [code=10]: operation was aborted due to vm preemption caused by service error: "
              "Resource conflict ResourceConflict: instance was preempted" if state["start_exit"] == 62 else
              "Error: internal", file=sys.stderr)
        (here / "state.json").write_text(json.dumps(state))
        sys.exit(state["start_exit"])
    items[rid()]["status"]["state"] = "RUNNING"
elif verb == "update":
    for pair in args[args.index("--labels-add") + 1].split(","):
        key, _, value = pair.partition("=")
        items[rid()]["metadata"].setdefault("labels", {})[key] = value
elif verb == "create":
    name = args[args.index("--name") + 1]
    labels = dict(p.partition("=")[::2] for p in args[args.index("--labels") + 1].split(",")) if "--labels" in args else {}
    items["vm-9"] = {"metadata": {"id": "vm-9", "name": name, "labels": labels, "created_at": "2026-12-10T23:30:17.25Z"},
                     "status": {"state": state.get("created_state", "RUNNING"),
                                "network_interfaces": [{"public_ip_address": {"address": "198.51.100.4/32"}}]}}
    state.setdefault("disk", {})["disk-9"] = {"metadata": {"id": "disk-9", "name": name + "-boot"}}
    print(json.dumps(items["vm-9"]))
(here / "state.json").write_text(json.dumps(state))
'''


class NebiusCli(_Box):
    def setUp(self):
        boxctl.MEMORY.clear()
        super().setUp()
        self.dir = self.root / "cli"
        self.dir.mkdir()
        (self.dir / "nebius").write_text(FAKE_CLI)
        (self.dir / "nebius").chmod(0o755)
        self.state({})
        self.nebius = box_nebius.Nebius(boxes.filled(box_nebius.SETTINGS, self.settings(cli=str(self.dir / "nebius"))))
        patcher = mock.patch.object(box_nebius.time, "sleep")
        patcher.start()
        self.addCleanup(patcher.stop)

    def state(self, value: dict) -> None:
        (self.dir / "state.json").write_text(json.dumps(value))

    def test_gone_needs_not_found_and_a_listing_that_lacks_it(self):
        self.state({"instance": {}, "listing_fails": True})
        self.assertFalse(self.nebius.absent("instance", "vm-1"))
        self.state({"instance": {}})
        self.assertTrue(self.nebius.absent("instance", "vm-1"))
        self.state({"instance": {"vm-1": {"metadata": {"id": "vm-1"}}}})
        self.assertFalse(self.nebius.absent("instance", "vm-1"))

    def test_start_arms_the_watchdog_and_destroy_repeats_until_both_reads_agree(self):
        with mock.patch.object(box_nebius, "arm_watchdog", return_value=4242) as dog:
            box = self.nebius.start("fsla-box", 20)
        self.assertEqual((box.id, box.address), ("vm-9", "198.51.100.4"))
        self.assertEqual(dog.call_args.args[1], 25 * 60)
        self.assertIn("compute instance delete --id vm-9", dog.call_args.args[0])
        calls = (self.dir / "calls.txt").read_text()
        self.assertIn("--spot-pricing-policy-id policy-1", calls)
        self.assertIn("--recovery-policy FAIL", calls)
        state = json.loads((self.dir / "state.json").read_text())
        state["deletes_before_gone"] = 1
        self.state(state)
        self.assertTrue(self.nebius.destroy(box))
        final = json.loads((self.dir / "state.json").read_text())
        self.assertEqual((final["instance"], final["disk"]), ({}, {}))
        log = [json.loads(line) for line in (self.root / "api.log").read_text().splitlines()]
        self.assertTrue(all("args" in e and "exit" in e for e in log))

    def test_two_starts_of_one_command_in_one_second_are_two_names_and_a_create_never_adopts_another_state_s_vm(self):
        """Blake (2026-12-10), on the fix: "Your your fixes seem fine". Nebius and nebius-2 started at 19:39:41Z by one
        command got one name, and the second's find-by-name adopted the first's VM."""
        stamp = "20261210-193941"
        self.assertEqual(boxes.box_name("nebius", stamp, "c948b38fbf86"), "fsla-box-nebius-20261210-193941-c948b38fbf86")
        self.assertEqual(boxes.box_name("nebius", stamp, "c948b38fbf86", "nebius"),
                         boxes.box_name("nebius", stamp, "c948b38fbf86"))
        self.assertEqual(boxes.box_name("nebius", stamp, "c948b38fbf86", "nebius-2"),
                         "fsla-box-nebius-20261210-193941-c948b38fbf86-2")
        names = {boxes.box_name("nebius", stamp, "c948b38fbf86", i) for i in ("nebius", "nebius-2", "nebius-3")}
        self.assertEqual(len(names), 3)
        with mock.patch.object(box_nebius, "arm_watchdog", return_value=4242), \
                mock.patch.object(box_nebius.time, "strftime", return_value=stamp):
            self.nebius.start("fsla-box", 20, command="c948b38fbf86", instance="nebius-2")
        self.assertIn("--name fsla-box-nebius-20261210-193941-c948b38fbf86-2 ", (self.dir / "calls.txt").read_text())
        #: a create whose reply names no VM finds it by its name, and a VM another state names is never taken
        listed = {"items": [{"metadata": {"id": "vm-first", "name": "fsla-box-nebius-20261210-193941-c948b38fbf86-2"}}]}

        def cli(*args, **more):
            return (0, json.dumps({}), "") if args[1:3] == ("instance", "create") else (0, json.dumps(listed), "")

        with mock.patch.object(self.nebius, "cli", side_effect=cli), \
                mock.patch.object(box_nebius.time, "strftime", return_value=stamp), \
                self.assertRaisesRegex(SystemExit, "the create gave no VM"):
            self.nebius.start("fsla-box", 20, command="c948b38fbf86", instance="nebius-2", taken={"vm-first"})

    def test_a_vm_carries_its_labels_its_end_among_them_and_its_listing_returns_them_with_its_creation(self):
        """Blake (2026-12-10): "anything that is related to life state is live queried": whose box a VM is, its
        instance, its command, its end and its recipe are the VM's own labels, which the listing returns."""
        made = boxes.labels("nebius-2", "c948b38fbf86", recipe="86f181ab13b9749d")
        with mock.patch.object(box_nebius, "arm_watchdog", return_value=4242), \
                mock.patch.object(box_nebius.time, "time", return_value=1796945416.0):
            box = self.nebius.start("fsla-box", 20, command="c948b38fbf86", instance="nebius-2", labels=made)
        calls = (self.dir / "calls.txt").read_text()
        self.assertIn(f"--labels {box_nebius.label_arg({**made, boxes.END_LABEL: str(1796945416 + 20 * 60)})} ", calls)
        self.assertTrue(self.nebius.label(box, {boxes.LAST_USED_LABEL: "1796947351"}))
        self.assertIn(f"compute instance update --id {box.id} --labels-add fsla-last-used=1796947351",
                      (self.dir / "calls.txt").read_text())
        (listed,) = self.nebius.listing()
        self.assertEqual(listed["labels"], {**made, boxes.END_LABEL: str(1796945416 + 20 * 60),
                                            boxes.LAST_USED_LABEL: "1796947351"})
        self.assertEqual(listed["labels"][boxes.ROUTER_LABEL], router.ident())
        self.assertAlmostEqual(listed["created"], 1796945417.25)
        self.assertIsNone(box_nebius.created_at("no time"))

    def test_a_new_vm_that_never_runs_is_ended_by_the_start_that_made_it(self):
        """2026-12-04: a create left its VM STOPPED, the start failed, and the VM sat for days, named by no state."""
        self.state({"created_state": "STOPPED"})
        clock = iter(range(0, 100000, 30))
        with mock.patch.object(box_nebius, "arm_watchdog", return_value=4242), \
                mock.patch.object(box_nebius.time, "time", lambda: float(next(clock))), \
                self.assertRaisesRegex(SystemExit, "did not start: STOPPED.*the new VM was ended"):
            self.nebius.start("fsla-box", 20)
        final = json.loads((self.dir / "state.json").read_text())
        self.assertEqual((final["instance"], final["disk"]), ({}, {}))

    def test_a_resume_preempted_during_its_start_says_so(self):
        """2026-12-02: the start CLI exited 62 (`operation was aborted due to vm preemption`) and the router said only
        `did not start: STOPPED`."""
        with mock.patch.object(box_nebius, "arm_watchdog", return_value=4242):
            box = self.nebius.start("fsla-box", 20)
        self.nebius.stop(box)
        state = json.loads((self.dir / "state.json").read_text())
        state["start_exit"] = 62
        self.state(state)
        with self.assertRaises(SystemExit) as raised:
            self.nebius.resume(box)
        said = str(raised.exception)
        self.assertIn("did not start: STOPPED", said)
        self.assertIsInstance(raised.exception, boxes.Preempted)
        self.assertIn("Nebius preempted it during the start, exit 62", said)
        self.assertIn("a later start resumes it", said)
        state["start_exit"] = 1
        self.state(state)
        with self.assertRaises(SystemExit) as other:
            self.nebius.resume(box)
        self.assertIn("the start's CLI call failed, exit 1", str(other.exception))
        state.pop("start_exit")
        self.state(state)
        self.assertEqual(self.nebius.resume(box).address, "198.51.100.4")

    def test_a_resume_refused_for_capacity_is_told_from_a_preemption_and_a_fault(self):
        refused = box_nebius.Nebius.refused_for_capacity
        self.assertTrue(refused(1, "", "ResourceExhausted: no capacity for the preset"))
        self.assertFalse(refused(62, "", "operation was aborted due to vm preemption: capacity"))
        self.assertFalse(refused(1, "", "permission denied"))
        self.assertFalse(refused(0, "", "capacity"))

    def test_a_saved_image_is_labelled_by_its_recipe_and_its_family_keeps_the_last_two(self):
        #: amendment 8: the box image is a cached build output, labelled by the recipe's digest, its last two kept
        self.state({"instance": {}, "image": {
            "img-a": {"metadata": {"id": "img-a", "name": "fsla-box-old", "created_at": "2026-11-28T00:00:00Z"},
                      "spec": {"image_family": "fsla-box"}},
            "img-b": {"metadata": {"id": "img-b", "name": "fsla-box-older", "created_at": "2026-11-27T00:00:00Z"},
                      "spec": {"image_family": "fsla-box"}},
            "img-x": {"metadata": {"id": "img-x", "name": "other-1", "created_at": "2026-11-01T00:00:00Z"},
                      "spec": {"image_family": "other"}}}})
        with mock.patch.object(box_nebius, "arm_watchdog", return_value=4242):
            box = self.nebius.start("fsla-box", 20)
        made = self.nebius.save_image(box, "fsla-box", "ab12" * 16)
        calls = (self.dir / "calls.txt").read_text()
        self.assertIn(f"--name fsla-box-rab12ab12ab12-{box.name} --image-family fsla-box", calls)
        self.assertIn("compute instance stop --id vm-9", calls)
        self.assertEqual(self.nebius.prune_images("fsla-box"), ["img-b"])
        left = json.loads((self.dir / "state.json").read_text())["image"]
        self.assertEqual(sorted(left), sorted([made, "img-a", "img-x"]))

    def test_the_cost_counts_running_minutes_at_the_spot_price_read_and_every_minute_s_disk(self):
        #: no price read: the cap stands in; once `price` has read the spot price, the cost is actual dollars
        self.assertEqual(self.nebius.cost(60, 120), round((2.5 * 60 + 0.02 * 120) / 60, 3))
        self.nebius.spot = 1.25
        self.assertEqual(self.nebius.cost(60, 120), round((1.25 * 60 + 0.02 * 120) / 60, 3))
        self.assertEqual(self.nebius.capped(60, 120), round((2.5 * 60 + 0.02 * 120) / 60, 3))

    def test_the_price_read_is_the_spot_price_under_the_cap_and_prices_the_cost(self):
        reply = {"items": [{"compute_instance": {"platform": "gpu-h100-sxm"}, "price": {"value": "1.25"}},
                           {"compute_instance": {"platform": "gpu-h100-sxm"}, "price": {"value": "3.10"}}]}
        with mock.patch.object(self.nebius, "cli", return_value=(0, json.dumps(reply), "")):
            found = self.nebius.price()
        #: the highest of its regions' spot prices, capped at the policy's cap
        self.assertEqual((found.dph, self.nebius.spot, self.nebius.price_read), (2.52, 2.5, found))
        self.assertEqual(self.nebius.cost(60, 60), round(2.5 + 0.02, 3))


if __name__ == "__main__":
    unittest.main()


class Marks(unittest.TestCase):
    """What the minder reads on a box: one line a mark, whatever newline each file or command ends in (2026-11-29,
    live: a mark's file ended in a newline, the lines shifted, and a box read busy for ever)."""

    def test_the_marks_of_an_idle_box_read_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            marks, work = Path(tmp) / "marks", Path(tmp) / "work"
            marks.mkdir()
            work.mkdir()
            (marks / "last-action").write_text("")
            command = gpu.marks_command().replace(boxes.MARKS, str(marks)).replace(gpu.BOX_ROOT, tmp)
            idle = gpu.read_marks(subprocess.run(["bash", "-c", command], capture_output=True, text=True).stdout)
            self.assertFalse(idle["busy"])
            self.assertIsNotNone(idle["last"])
            (work / "action-1").mkdir()
            busy = gpu.read_marks(subprocess.run(["bash", "-c", command], capture_output=True, text=True).stdout)
            self.assertTrue(busy["busy"])
            #: a box that ran nothing yet: no marks at all
            for f in marks.iterdir():
                f.unlink()
            (work / "action-1").rmdir()
            empty = gpu.read_marks(subprocess.run(["bash", "-c", command], capture_output=True, text=True).stdout)
            self.assertEqual((empty["last"], empty["busy"]), (None, False))

    def test_prepare_starts_the_box_s_own_guard_now(self):
        script = gpu.prepare_script(set())
        self.assertIn("systemctl restart fsla-box-idle.service", script)


class Poll(unittest.TestCase):
    """The box log's reading and a destroy the router's spare rule asks (fsla_devtools.graph.boxctl)."""

    T = 1000.0

    def test_a_found_box_is_up_in_the_log_and_flagged_in_its_report(self):
        records = [{"t": self.T, "op": "box", "event": "start", "provider": "modal", "box": "stray", "name": "s",
                    "command": None, "pid": None, "found": True}]
        found = boxlog.current(records, self.T + 10)
        self.assertTrue(found[0]["found"])
        out = io.StringIO()
        with mock.patch.object(boxlog, "read", return_value=records), mock.patch("sys.stdout", out):
            boxlog.report()
        self.assertIn("FOUND BY THE POLL", out.getvalue())

    def test_a_rotated_log_s_box_events_are_read_from_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "placements.jsonl"
            (Path(tmp) / "placements.jsonl.1").write_text(json.dumps({"op": "box", "event": "start", "box": "old"}) + "\n")
            log.write_text(json.dumps({"op": "box", "event": "start", "box": "new"}) + "\n")
            self.assertEqual([r["box"] for r in boxlog.read(log)], ["old", "new"])

    def test_destroying_an_expired_box_books_it_with_its_reason_and_spares_one_resumed_meanwhile(self):
        class Prov:
            stops = True
            ends_at_cap = False

            def __init__(self, state):
                self.state, self.destroyed = state, 0

            def status(self, box):
                return boxes.Status(self.state, None, True)

            def destroy(self, box):
                self.destroyed += 1
                return True

            def cost(self, running, minutes):
                return 1.0

        box = boxes.Box(kind="nebius", id="a", name="n-a", created=time.time() - 7200).to_json()
        state = {"state": "stopped", "box": box}
        events = []
        for seen, calls, code in (("RUNNING", 0, 1), ("STOPPED", 1, 0)):
            prov = Prov(seen)
            with mock.patch.object(gpu, "_served", return_value=("nebius", {}, [], {"name": "nebius"})), \
                    mock.patch.object(gpu, "priced_provider", return_value=prov), \
                    mock.patch.object(gpu, "read_state", return_value=dict(state)), \
                    mock.patch.object(gpu, "write_state"), mock.patch.object(gpu, "close_tunnel"), \
                    mock.patch.object(gpu, "_log_egress"), mock.patch.object(gpu, "_end"), \
                    mock.patch.object(gpu.boxes, "book") as book, \
                    mock.patch.object(boxlog, "event", side_effect=lambda *a, **k: events.append((a, k))):
                self.assertEqual(gpu.destroy("nebius", expired="stopped 99 s"), code)
                self.assertEqual(prov.destroyed, calls)
        ended = [k for a, k in events if a[0] == "end"]
        self.assertEqual([(k["by"], k["reason"]) for k in ended], [("stopped_expiry", "stopped 99 s")])
        self.assertEqual(book.return_value.record.call_args.args[0]["destroyed_for"], "stopped 99 s")

    def test_the_last_boxs_stopped_keep_defaults_to_six_hours(self):
        schema = boxes.schemas()["nebius"]
        filled = boxes.filled(schema, {k: "x" for k, v in schema.items() if v.default is None and not v.kind.endswith("?")})
        self.assertEqual(filled["stopped_keep_secs"], 21600)

    def test_a_box_started_for_a_step_with_no_command_is_named_for_the_router_not_a_hand(self):
        from fsla_devtools.graph import placement

        argv = placement._start_command("modal", 60, None)
        self.assertEqual(argv[argv.index("--command") + 1], placement.ROUTER_COMMAND)
        self.assertIn("abc", placement._start_command("modal", 60, None, "abc"))
        self.assertEqual(boxes.box_name("modal", "s", placement.ROUTER_COMMAND), "fsla-box-modal-s-router")

    def test_a_run_carries_its_command_id_as_a_build_and_a_test_do(self):
        from fsla_devtools.graph import front_door

        self.assertEqual(front_door.RUNS, ("run",))
        self.assertNotIn("run", front_door.BUILDS + front_door.TESTS)
