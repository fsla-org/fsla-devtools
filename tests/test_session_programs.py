"""A device session's program is read by its caller without running the session: a filegroup of the package over each
`<name>.program` (and each `<name>.action<i>.program` of a split session) analyses, and its manifests hold what each
session would run. `python -m unittest tests.test_session_programs`"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

PROGRAMS = {
    "session": ("session", 8),
    "pooled": ("session", 8),
    "memory": ("memory", None),
    "session_split.action0": ("session", 4),
    "session_split.action1": ("session", 4),
}


class SessionPrograms(unittest.TestCase):
    def test_a_caller_reads_each_program_s_manifest(self) -> None:
        for name, (mode, rounds) in PROGRAMS.items():
            with self.subTest(program=name):
                manifest = json.loads(Path(f"tests/rules/{name}.program.session.json").read_text())
                self.assertEqual(manifest["mode"], mode)
                self.assertTrue(manifest["label"].endswith("//tests/rules:" + name.split(".")[0]), manifest["label"])
                if rounds is not None:
                    self.assertEqual(manifest["rounds"], rounds)
                    self.assertEqual(manifest["processes_per_member"], 2 if name == "pooled" else 1)
                else:
                    self.assertNotIn("processes_per_member", manifest)


if __name__ == "__main__":
    unittest.main()
