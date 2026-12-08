"""A store's required inputs, read from the graph (no GPU, nothing stored): the store step lists each file its `requires` names
as an input, so Bazel runs it only where each was built -- a required file whose producer fails fails the store first --
and a store with no `requires` lists what it always listed. `python -m unittest tests.test_store_requires`"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

INPUTS = Path("tests/rules/store_inputs.json")
PROBE = "//tests/rules:store_probe"
HELD = "//tests/rules:store_requires_held"
REFUSED = "//tests/rules:store_requires_refused"


class StoreRequires(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = {label.removeprefix("@@"): paths for label, paths in json.loads(INPUTS.read_text()).items()}

    def inputs(self, label: str) -> list[str]:
        found = [paths for key, paths in self.rows.items() if key.endswith(label)]
        self.assertEqual(len(found), 1, f"{label} has no store step in {sorted(self.rows)}")
        return found[0]

    def test_a_required_file_is_an_input_of_the_store_step(self) -> None:
        self.assertIn("tests/rules/required_held.txt", self.inputs(HELD))
        self.assertIn("tests/rules/required_refused.txt", self.inputs(REFUSED))

    def test_a_store_requiring_nothing_lists_no_required_file(self) -> None:
        self.assertEqual([p for p in self.inputs(PROBE) if "required_" in p], [])

    def test_a_requirement_is_listed_beside_what_the_step_always_reads(self) -> None:
        def always(label: str) -> set[str]:
            """what the step reads whatever it requires: its sample directory is the target's own, so it is left out"""
            return {p for p in self.inputs(label) if not p.endswith(".samples") and "required_" not in p}

        for label in (HELD, REFUSED):
            self.assertEqual(always(label), always(PROBE), label)
            self.assertTrue(any(p.endswith(".samples") for p in self.inputs(label)), label)


if __name__ == "__main__":
    unittest.main()
