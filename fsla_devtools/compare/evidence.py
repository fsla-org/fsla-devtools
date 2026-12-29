"""Collect a device suite's declared observations independently of its numerical verdicts."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch


class Outcomes:
    """Record selected tests, including skipped, unbuilt and interrupted calls."""

    def __init__(self):
        self.tests = {}
        self.expected = set()

    def pytest_collection_finish(self, session):
        for item in session.items:
            self.tests[item.nodeid] = "missing"
            self.expected.update(getattr(item.module, "NUMERICAL_CASES", ()))
            if "evidence" in item.fixturenames:
                self.expected.add(item.name)

    def pytest_runtest_logreport(self, report):
        if report.failed or report.skipped or hasattr(report, "wasxfail"):
            self.tests[report.nodeid] = "unbuilt" if hasattr(report, "wasxfail") else report.outcome
        elif report.when == "call" and self.tests.get(report.nodeid) == "missing":
            self.tests[report.nodeid] = report.outcome


def complete(tests, expected, cases):
    """A fully observed diagnostic may report numerical failures. Test-only suites need no JSON cases."""
    return bool(tests) and all(t == "passed" for t in tests.values()) and set(cases) == set(expected)


def collect(arguments):
    """Run one pytest selection and retain its case records even on test failures."""
    import pytest

    outcomes = Outcomes()
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, TEST_UNDECLARED_OUTPUTS_DIR=directory):
        result = pytest.main(["-q", "-p", "no:cacheprovider", *arguments], plugins=[outcomes])
        if result not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED):
            raise SystemExit(result)
        cases = {p.stem: json.loads(p.read_text()) for p in sorted(Path(directory).glob("*.json"))}
    return {"cases": cases, "tests": outcomes.tests, "expected_cases": sorted(outcomes.expected),
            "complete": result == 0 and complete(outcomes.tests, outcomes.expected, cases)}
