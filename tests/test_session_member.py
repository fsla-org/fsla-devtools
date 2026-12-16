"""One member's record of a session (`fsla_devtools.timing.member`, `device_session(members = ...)`'s `<name>.<key>`):
the slice of a recorded two-member session holds that member's own fields and samples and the session's own (run,
clock, box, rounds, reps), is read as a one-member session is (`fsla_devtools.timing.show`), and refuses an entry the
session lacks. `python -m unittest tests.test_session_member`"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fsla_devtools.results.store_step import read, write_sample
from fsla_devtools.timing import member, show

FIRST, SECOND = "@fsla_devtools//tests/rules:fixed", "@fsla_devtools//tests/rules:fixed2"


def recorded(directory: Path) -> dict:
    """A session sample of two members over two rounds, as the session program writes it."""
    members = [{"id": f"m{i}", "owner": owner, "cell": "c", "executor": "x:y", "status": "ok", "built": {}, "instrument": "i",
                "pooled": {"gpu_ms": ms}, "by_round": [{"gpu_ms": ms}, {"gpu_ms": ms}]}
               for i, (owner, ms) in enumerate([(FIRST, 1.0), (SECOND, 2.0)])]
    samples = [{"member": m["id"], "round": r, "rep": 0, "position": 0, "process": 0, "gpu_ms": m["pooled"]["gpu_ms"] / 1000}
               for m in members for r in range(2)]
    session = {"session": "s", "run": "20261210T000000Z-abcd1234", "rounds": 2, "reps": 1, "warmup": 10, "box": "box-a",
               "clock": {"before": 1.5, "after": 1.5, "locked": False}, "members": members, "samples": samples,
               "split": {}, "machine": {}, "bundles": []}
    directory.mkdir(parents=True)
    (directory / "session.json").write_text(json.dumps(session))
    write_sample(directory, label="@fsla_devtools//tests/rules:session", semantics={"rounds": 2}, provenance={"host": "h"},
                 run=session["run"], output="session.json", timing=True,
                 extra={"summary": {"members": [{k: m[k] for k in ("id", "owner", "cell", "status")} for m in members],
                                    "samples": len(samples)}})
    return session


class SessionMember(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = recorded(self.root / "session")

    def test_the_slice_holds_that_member_s_own_fields_and_the_session_s_own(self) -> None:
        got = member.slice_member(self.root / "session", SECOND, self.root / "second")
        written = json.loads((self.root / "second" / "session.json").read_text())
        self.assertEqual(got, written)
        self.assertEqual(written["members"], [self.session["members"][1]])
        self.assertEqual([s["member"] for s in written["samples"]], ["m1", "m1"])
        for key in ("run", "clock", "box", "rounds", "reps", "warmup", "session"):
            self.assertEqual(written[key], self.session[key], key)
        sample = read(self.root / "second")
        self.assertEqual(sample["label"], "@fsla_devtools//tests/rules:session")
        self.assertEqual([m["id"] for m in sample["extra"]["summary"]["members"]], ["m1"])
        self.assertEqual(sample["extra"]["summary"]["samples"], 2)

    def test_a_reader_of_one_member_sees_one_member(self) -> None:
        member.slice_member(self.root / "session", FIRST, self.root / "first")
        record = json.loads((self.root / "first" / "session.json").read_text())
        self.assertEqual(len(record["members"]), 1)
        text = "\n".join(show.lines(record))
        self.assertIn(f"{FIRST} on c: GPU 1.00 us median of 2 replays", text)
        self.assertNotIn(SECOND, text)

    def test_the_main_prints_the_member_and_an_entry_the_session_lacks_is_refused(self) -> None:
        self.assertEqual(member.main(["--owner", FIRST, "--action", str(self.root / "out"), str(self.root / "session")]), 0)
        with self.assertRaisesRegex(SystemExit, "is no member of the session"):
            member.slice_member(self.root / "session", "//other:entry", self.root / "none")


if __name__ == "__main__":
    unittest.main()
