"""The aggregates check (`fsla_devtools.aggregates`): a planted `test_suite` and filegroup of tests refused, a selector and
an allowed one kept, a stale allowance refused; and the commit hook's reading of a failed run (`fsla_devtools.commit_hook`)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fsla_devtools.aggregates import findings
from fsla_devtools.commit_hook import environment, failures

BUILD = '''
load("//bazel:defs.bzl", "tree_test")
tree_test(name = "a_test", cmd = ["true"])
tree_test(name = "lint", cmd = ["true"])
py_library(name = "lib", srcs = ["lib.py"])
test_suite(name = "all", tests = [":a_test"])
filegroup(name = "tests", srcs = [":a_test", "//pkg:lint"])
filegroup(name = "libs", srcs = [":lib", "data.json"])
filegroup(name = "manifest", srcs = [":a_test"], output_group = "manifest")
'''
MACRO = '''
def checks(name):
    native.test_suite(name = name + "_all", tests = [":" + name])
'''


class Aggregates(unittest.TestCase):
    def tree(self, files: dict[str, str]) -> Path:
        root = Path(tempfile.mkdtemp())
        for path, text in files.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)
        return root

    def test_a_suite_and_a_filegroup_of_tests_are_refused(self):
        root = self.tree({"pkg/BUILD.bazel": BUILD})
        found = findings(root, ["pkg/BUILD.bazel"], {})
        self.assertEqual(len(found), 2, found)
        self.assertIn("`//pkg:all`, a `test_suite`", found[0])
        self.assertIn("`//pkg:tests`, a `filegroup` of tests (:a_test, //pkg:lint)", found[1])

    def test_a_selector_and_a_group_of_no_test_are_kept(self):
        root = self.tree({"pkg/BUILD.bazel": BUILD})
        found = "\n".join(findings(root, ["pkg/BUILD.bazel"], {}))
        self.assertNotIn("//pkg:libs", found)
        self.assertNotIn("//pkg:manifest", found)

    def test_a_macro_suite_is_keyed_by_its_file_and_function(self):
        root = self.tree({"bazel/checks.bzl": MACRO})
        found = findings(root, ["bazel/checks.bzl"], {})
        self.assertEqual(len(found), 1)
        self.assertIn("allow `bazel/checks.bzl:checks`", found[0])
        self.assertEqual(findings(root, ["bazel/checks.bzl"], {"bazel/checks.bzl:checks": "a run names it"}), [])

    def test_an_allowance_needs_a_reason_and_an_aggregate(self):
        root = self.tree({"pkg/BUILD.bazel": BUILD})
        allow = {"//pkg:all": "", "//pkg:tests": "why", "//pkg:gone": "why"}
        found = findings(root, ["pkg/BUILD.bazel"], allow)
        self.assertTrue(any("`//pkg:gone`, which is no aggregate" in f for f in found), found)
        self.assertTrue(any("`//pkg:all` gives no reason" in f for f in found), found)

    def test_a_file_ast_cannot_read_is_refused(self):
        root = self.tree({"pkg/BUILD": "def (:\n"})
        self.assertIn("cannot read", findings(root, ["pkg/BUILD"], {})[0])


class CommitHook(unittest.TestCase):
    def test_the_failed_checks_are_read_from_the_event_stream(self):
        events = Path(tempfile.mkdtemp()) / "bep.json"
        rows = [
            {"id": {"testSummary": {"label": "//:checks.ruff"}}, "testSummary": {"overallStatus": "FAILED"}},
            {"id": {"testSummary": {"label": "//:checks.rules"}}, "testSummary": {"overallStatus": "PASSED"}},
            {"id": {"targetCompleted": {"label": "//:checks.stub"}}, "completed": {"success": False}},
            {"id": {"targetCompleted": {"label": "//:checks.declarations"}}, "aborted": {"reason": "SKIPPED"}},
        ]
        events.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
        self.assertEqual(failures(events), ["//:checks.declarations", "//:checks.ruff", "//:checks.stub"])
        self.assertEqual(failures(events.with_name("none.json")), [])

    def test_an_ordinary_commits_index_is_not_handed_on(self):
        import os
        import subprocess
        root = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        own = root / ".git" / "index"
        before = os.environ.get("GIT_INDEX_FILE")
        try:
            os.environ["GIT_INDEX_FILE"] = str(own)
            self.assertNotIn("GIT_INDEX_FILE", environment(root))
            os.environ["GIT_INDEX_FILE"] = ".git/next-index-123.lock"
            self.assertEqual(environment(root)["GIT_INDEX_FILE"], str((root / ".git/next-index-123.lock").resolve()))
        finally:
            if before is None:
                os.environ.pop("GIT_INDEX_FILE", None)
            else:
                os.environ["GIT_INDEX_FILE"] = before


if __name__ == "__main__":
    unittest.main()
