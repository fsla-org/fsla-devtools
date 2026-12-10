"""The device tags check (`fsla_devtools.device_tags`): over the fixtures (`tests/device_tags`), the query finds the test
with no tag that reads a device-routed target and leaves the one tagged `gpu` and the manual device action; an allowance is
honoured, and a stale one, one with no reason, and a finding nobody allowed are refused."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from fsla_devtools.device_tags import findings, main

FOUND = Path("tests/device_tags/found")
MISTAGGED = "//tests/device_tags:mistagged_test"


class DeviceTags(unittest.TestCase):
    def labels(self) -> list[str]:
        return [line for line in FOUND.read_text().splitlines() if line]

    def test_the_query_finds_the_mistagged_test_alone(self):
        self.assertEqual(self.labels(), [MISTAGGED])

    def test_a_finding_is_refused_and_names_how_to_fix_it(self):
        out = findings(self.labels(), {})
        self.assertEqual(len(out), 1, out)
        self.assertIn(MISTAGGED, out[0])
        self.assertIn("`gpu`", out[0])
        self.assertIn("`manual`", out[0])

    def test_the_fixed_form_passes_and_so_does_an_allowed_one(self):
        self.assertEqual(findings([], {}), [])
        self.assertEqual(findings(self.labels(), {MISTAGGED: "planted for this check's own test"}), [])

    def test_a_stale_allowance_and_one_with_no_reason_are_refused(self):
        stale = findings([], {MISTAGGED: "planted"})
        self.assertEqual(len(stale), 1, stale)
        self.assertIn("drop it", stale[0])
        blank = findings(self.labels(), {MISTAGGED: " "})
        self.assertEqual(len(blank), 1, blank)
        self.assertIn("no reason", blank[0])

    def test_the_command_exits_one_on_a_finding_and_zero_on_none(self):
        self.assertEqual(main(["--found", str(FOUND)]), 1)
        self.assertEqual(main(["--found", str(FOUND), "--allow", json.dumps({MISTAGGED: "planted"})]), 0)


if __name__ == "__main__":
    unittest.main()
