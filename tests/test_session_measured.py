"""A caller reads a device session's measured samples without running the session: a target of another package over a
split session's `.measured` and a session's `.action<i>` analyses (their visibility is the macro's), listing where each
sample is, with no device run. `python -m unittest tests.test_session_measured`"""
from __future__ import annotations

import unittest
from pathlib import Path


class SessionMeasured(unittest.TestCase):
    def test_a_caller_lists_the_measured_samples_of_the_split_session_and_its_actions(self) -> None:
        listed = Path("tests/session_measured.txt").read_text().split()
        self.assertEqual(listed, [
            "tests/rules/session_iterative.measured.measured",
            "tests/rules/session_split.action0.measured",
            "tests/rules/session_split.action1.measured",
        ])

    def test_a_caller_lists_each_member_s_record_of_each_form_of_session(self) -> None:
        listed = Path("tests/session_members.txt").read_text().split()
        self.assertEqual(listed, [
            "tests/rules/session_members.first",
            "tests/rules/session_members.second",
            "tests/rules/session_members_actions.only",
            "tests/rules/session_members_split.first",
            "tests/rules/session_members_split.second.entmax1.5",
        ])


if __name__ == "__main__":
    unittest.main()
