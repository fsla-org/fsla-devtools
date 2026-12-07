"""THE RATCHET (fsla_devtools.ratchet): a lint gates on what a commit adds, a fixed finding must leave the baseline, a
baseline never gains an entry over HEAD's, and the stated rename (re-key) and move (follow) carry an entry without growing
it."""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from fsla_devtools import ratchet

A, B = ("a.py", "unused function 'f'", "0" * 16), ("b.py", "names the work code 'P1'", "1" * 16)
OLD, NEW = "'_ARMS' is a literal arm table outside tools/gen_shards.py", "'_ARMS' is a literal arm table outside an `arms.bzl`"
OLD_ENTRY, NEW_ENTRY = ("t.py", OLD, "2" * 16), ("t.py", NEW, "2" * 16)


class Verdict(unittest.TestCase):
    def test_the_tree_at_its_baseline_passes(self) -> None:
        self.assertEqual(ratchet.verdict(Counter({A: 2}), Counter({A: 2}), Counter({A: 2})), (Counter(), Counter(), Counter()))

    def test_a_new_finding_and_a_second_copy_of_an_old_one_are_new(self) -> None:
        new, fixed, grown = ratchet.verdict(Counter({A: 3, B: 1}), Counter({A: 2}), Counter({A: 2}))
        self.assertEqual(new, Counter({A: 1, B: 1}))
        self.assertFalse(fixed or grown)

    def test_a_fixed_finding_must_leave_the_baseline(self) -> None:
        new, fixed, grown = ratchet.verdict(Counter({A: 1}), Counter({A: 2}), Counter({A: 2}))
        self.assertEqual(fixed, Counter({A: 1}))
        self.assertFalse(new or grown)

    def test_a_baseline_that_gains_over_head_fails_even_when_it_matches_the_tree(self) -> None:
        new, fixed, grown = ratchet.verdict(Counter({A: 1, B: 1}), Counter({A: 1, B: 1}), Counter({A: 1}))
        self.assertEqual(grown, Counter({B: 1}))
        self.assertFalse(new or fixed)

    def test_a_renamed_path_moves_a_finding_and_does_not_grow_the_backlog(self) -> None:
        head = Counter({("old/a.py", "knob x", "d1"): 1, ("old/a.py", "knob y", "d2"): 1})
        moved = Counter({("new/a.py", "knob x", "d1"): 1, ("new/a.py", "knob y", "d2"): 1})
        self.assertEqual(ratchet.verdict(moved, moved, head)[2], Counter())
        grown = moved + Counter({("new/a.py", "knob z", "d3"): 1})
        self.assertEqual(ratchet.verdict(grown, grown, head)[2], Counter({("new/a.py", "knob z", "d3"): 1}))

    def test_the_baseline_round_trips(self) -> None:
        entries = Counter({A: 2, B: 1})
        self.assertEqual(ratchet._decode(ratchet._encode("x", entries)), entries)

    def test_a_rekey_renames_the_entries_counts_unchanged_and_records_itself(self) -> None:
        renamed, record = ratchet.rekey(Counter({OLD_ENTRY: 2, A: 1}), OLD, NEW)
        self.assertEqual(renamed, Counter({NEW_ENTRY: 2, A: 1}))
        self.assertEqual(record, {"from": OLD, "to": NEW, "count": 2})
        self.assertEqual(ratchet._rekeys(ratchet._encode("x", renamed, [record])), [record])
        self.assertEqual(ratchet._rekeys(ratchet._encode("x", renamed)), [])

    def test_a_rekey_of_a_message_no_entry_has_is_refused(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no baseline entry has the message"):
            ratchet.rekey(Counter({A: 1}), OLD, NEW)

    def test_head_is_read_through_the_rekeys_so_a_rename_is_not_growth_and_an_added_count_is(self) -> None:
        rekeys = [{"from": OLD, "to": NEW, "count": 1}]
        head = ratchet.rekeyed(Counter({OLD_ENTRY: 1}), rekeys)
        self.assertEqual(ratchet.verdict(Counter(), Counter({NEW_ENTRY: 1}), head)[2], Counter())
        self.assertEqual(ratchet.verdict(Counter(), Counter({NEW_ENTRY: 2}), head)[2], Counter({NEW_ENTRY: 1}))
        self.assertEqual(ratchet.verdict(Counter(), Counter({NEW_ENTRY: 1}), Counter({OLD_ENTRY: 1}))[2],
                         Counter({NEW_ENTRY: 1}))

    def test_a_follow_carries_an_entry_to_its_new_digest_and_head_is_read_through_it(self) -> None:
        old, new = ("a.py", "m", "1" * 16), ("b.py", "m", "2" * 16)
        follows = [{"path": "a.py", "from_sha256": "1" * 16, "to_sha256": "2" * 16, "count": 2}]
        head = ratchet.followed(Counter({old: 2}), follows)
        self.assertEqual(head, Counter({("a.py", "m", "2" * 16): 2}))
        self.assertEqual(ratchet.verdict(Counter(), Counter({new: 2}), head)[2], Counter())
        self.assertEqual(ratchet.verdict(Counter(), Counter({new: 3}), head)[2], Counter({new: 1}))


class Gate(unittest.TestCase):
    """The command line over a planted repository whose lint prints one finding a `TODO` line."""

    LINT = ["python3", "-c", "import re, pathlib\n"
            "for n, l in enumerate(pathlib.Path('a.py').read_text().splitlines(), 1):\n"
            "    print(f'a.py:{n}: a todo remains.') if 'TODO' in l else None"]

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        for args in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"]):
            subprocess.run(["git", *args], cwd=self.root, check=True)
        (self.root / "a.py").write_text("x = 1  # TODO one\ny = 2\n")

    def run_ratchet(self, *argv: str) -> tuple[int, str]:
        out, before = io.StringIO(), os.getcwd()
        os.chdir(self.root)
        try:
            with contextlib.redirect_stdout(out):
                code = ratchet.main(["--baseline", "baselines/todo.json", "--lint", json.dumps(self.LINT), "--target", "//:t",
                                     *argv])
        finally:
            os.chdir(before)
        return code, out.getvalue()

    def test_a_baseline_is_recorded_once_then_held(self) -> None:
        self.assertEqual(self.run_ratchet("--init")[0], 0)
        with self.assertRaisesRegex(SystemExit, "exists"):
            self.run_ratchet("--init")
        self.assertEqual(self.run_ratchet()[0], 0)
        (self.root / "a.py").write_text("x = 1  # TODO one\ny = 2  # TODO two\n")
        code, said = self.run_ratchet()
        self.assertEqual(code, 1)
        self.assertIn("1 NEW finding", said)

    def test_a_fixed_finding_fails_until_the_baseline_shrinks(self) -> None:
        self.run_ratchet("--init")
        (self.root / "a.py").write_text("x = 1\n")
        code, said = self.run_ratchet()
        self.assertEqual(code, 1)
        self.assertIn("bazel run //:t -- --shrink", said)
        self.assertEqual(self.run_ratchet("--shrink")[0], 0)
        self.assertEqual(self.run_ratchet()[0], 0)

    def test_a_lint_that_cannot_run_fails_and_never_reads_as_zero_findings(self) -> None:
        self.LINT = ["python3", "-c", "raise SystemExit(3)"]
        with self.assertRaisesRegex(SystemExit, "the lint did not run"):
            self.run_ratchet("--init")

    def test_a_backlog_that_grew_over_head_is_refused(self) -> None:
        self.run_ratchet("--init")
        subprocess.run(["git", "add", "-A"], cwd=self.root, check=True)
        subprocess.run(["git", "commit", "-qm", "base"], cwd=self.root, check=True)
        out, before = io.StringIO(), os.getcwd()
        os.chdir(self.root)
        try:
            with contextlib.redirect_stdout(out):
                self.assertEqual(ratchet.baselines_grown("baselines"), 0)
                blob = json.loads((self.root / "baselines/todo.json").read_text())
                blob["findings"][0]["count"] += 1
                (self.root / "baselines/todo.json").write_text(json.dumps(blob))
                self.assertEqual(ratchet.baselines_grown("baselines"), 1)
        finally:
            os.chdir(before)
        self.assertIn("GREW", out.getvalue())


if __name__ == "__main__":
    unittest.main()
