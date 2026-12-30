"""The dashboard reads one run's timing sessions and memory rows from the index: every member's median, its paired ratio
to the reference label named when reading, a member that could not run or failed partway shown by its failure and never
by a median, and the peak its entry reached alone. `python -m unittest tests.test_results_dashboard`"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from test_results_index import isolate_cache
from test_verdict import plant

from fsla_devtools.results import Store, index
from fsla_devtools.results.dashboard import render


class Dashboard(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        isolate_cache(self, Path(self.tmp.name) / "cache")
        self.root = Path(self.tmp.name) / "records"

    def test_call_peak_estimates_keep_their_accounting_convention(self):
        run = "20260101T000000Z-estimates"
        rows = [{"owner": "tip/layer", "cell": cell, "status": "ok",
                 "built": {"working_memory_bytes": size, **model}}
                for cell, size, model in [("current", 200, {"working_memory_model": "call-peak/v1"}),
                                          ("unversioned", 100, {})]]
        Store("@fsla//measure:memory", self.root).put({"executor": "memory"}, output={"run": run, "rows": rows},
                                                      provenance={"run": run}, run=run)
        _, data = index.query("SELECT working_memory_model, working_memory_bytes, legacy_working_memory_bytes "
                              "FROM memory_rows ORDER BY cell", (), root=self.root)
        self.assertEqual([tuple(r) for r in data], [("call-peak/v1", 200, None), (None, None, 100)])

    def test_a_session_and_its_memory_rows_are_one_table(self):
        plant(self.root, tip_ms=1.5)
        rows = [{"owner": "tip/carry_forward", "cell": "dense", "status": "ok", "calls": 5,
                 "peak_allocated_bytes": 17_600_000, "peak_reserved_bytes": 52_400_000, "allocated_after_bytes": 1,
                 "allocated_before_build_bytes": 1, "outside_allocator_bytes": 2_100_000,
                 "incremental_peak_bytes": 1234, "graph_status": "ok", "capture": {"live": {"reserved": 7000}},
                 "built": {"device": "gpu"}}]
        run = Store("@fsla//measure:session", self.root).samples()[0]["run"]
        Store("@fsla//measure:memory", self.root).put({"executor": "memory"}, output={"run": run, "rows": rows},
                                                      provenance={"run": run, "checkouts": {"tip": {"git_sha": "a"}}},
                                                      run=run)
        _, measured = index.query("SELECT incremental_peak_bytes, graph_status, capture_live_reserved_bytes "
                                  "FROM memory_rows", (), root=self.root)
        self.assertEqual([tuple(row) for row in measured], [(1234, "ok", 7000)])
        page = render(self.root, reference="master")
        self.assertIn("<h2>session/G/carry_forward+flash</h2>", page)
        self.assertIn(">1.500<", page)
        self.assertIn("failed", page)
        self.assertIn("19.7", page)
        self.assertIn("54.5", page)
        self.assertNotIn(">1.500<", render(self.root))

    def test_a_member_that_failed_partway_shows_its_failure_and_no_median(self):
        """A member that kept samples from before it failed is not a measurement: its row is the failure (audit B10)."""
        plant(self.root, tip_ms=1.5)
        sessions = Store("@fsla//measure:session", self.root)
        output = sessions.output(sessions.samples()[0])
        session = json.loads(output.read_text())
        tip = next(m for m in session["members"] if m["id"] == "m0")
        tip.update(status="failed", error="the call raised in round 5")
        output.write_text(json.dumps(session))
        page = render(self.root, reference="master")
        self.assertNotIn(">1.500<", page)
        self.assertIn("the call raised in round 5", page)


if __name__ == "__main__":
    unittest.main()
