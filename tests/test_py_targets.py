"""THE PYTHON'S TARGETS (fsla_devtools.py_targets): a BUILD file a directory, a filegroup a module naming its direct imports'
targets, a cycle through the package's `__init__` one `core`, and a check that fails on a BUILD file that differs."""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from fsla_devtools import py_targets

FILES = {"pkg/__init__.py": "", "pkg/a.py": "from pkg import b\n", "pkg/b.py": "import pkg.sub.c\n", "pkg/sub/__init__.py": "",
         "pkg/sub/c.py": "x = 1\n"}
ARGS = ["--package", "pkg", "--data", '{"pkg/sub/c.py": ["c.json"]}', "--load", "//bazel:defs.bzl",
        "--doc", "docs/x.md#python"]


class Targets(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        for name, text in FILES.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)

    def run_tool(self, *extra: str) -> int:
        before = os.getcwd()
        os.chdir(self.root)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return py_targets.main([*ARGS, *extra])
        finally:
            os.chdir(before)

    def test_each_directory_gets_a_build_file_naming_the_imports_and_the_data(self) -> None:
        self.assertEqual(self.run_tool(), 0)
        top = (self.root / "pkg" / "BUILD.bazel").read_text()
        self.assertIn('load("//bazel:defs.bzl", "tree_part")', top)
        self.assertIn("docs/x.md#python", top)
        self.assertIn('name = "a",\n    srcs = [\n        "a.py",\n        ":b",\n        ":init",\n', top)
        self.assertIn('name = "package"', top)
        sub = (self.root / "pkg" / "sub" / "BUILD.bazel").read_text()
        self.assertIn('"c.py",\n        "c.json",', sub)

    def test_the_check_passes_on_what_the_tool_wrote_and_fails_on_a_stale_file(self) -> None:
        self.run_tool()
        self.assertEqual(self.run_tool("--check"), 0)
        (self.root / "pkg" / "b.py").write_text("import pkg.sub.c\nfrom pkg import a\n")
        with self.assertRaisesRegex(SystemExit, "stale python targets"):
            self.run_tool("--check")

    def test_a_cycle_of_modules_is_one_core_target(self) -> None:
        (self.root / "pkg" / "b.py").write_text("import pkg.a\n")
        self.run_tool()
        self.assertEqual((self.root / "pkg" / "BUILD.bazel").read_text().count('name = "core"'), 1)


if __name__ == "__main__":
    unittest.main()
