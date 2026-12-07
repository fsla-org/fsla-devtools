"""The stray-file check (fsla_devtools.stray_files), on planted trees: a file a target names or an exemption lists passes,
a stray file, a placeholder, a stale exemption and an exemption without a reason are found, and nothing else is."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from fsla_devtools import stray_files

BUILD = 'filegroup(name = "app", srcs = ["a.py", ":b.sh", "data/**"])\n'


def plant(root: Path, files: dict[str, str]) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)


class StrayFiles(unittest.TestCase):
    def check(self, files: dict[str, str], exempt: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            plant(Path(tmp), files)
            return stray_files.check(Path(tmp), exempt)

    def test_clean_tree_passes(self) -> None:
        files = {"app/BUILD.bazel": BUILD, "app/a.py": "", "app/b.sh": "", "app/data/x.json": "{}", "docs/page.md": ""}
        self.assertEqual(self.check(files, {"docs/**": "the docs"}), [])

    def test_offending_tree_is_found(self) -> None:
        files = {"app/BUILD.bazel": BUILD, "app/a.py": "", "app/stray_script.sh": "", "app/data/.gitkeep": ""}
        found = self.check(files, {"gone/*": "a directory this tree does not have", "app/a.py": ""})
        self.assertEqual(len(found), 4, found)
        self.assertTrue(any(line.startswith("app/stray_script.sh:") for line in found))
        self.assertTrue(any(line.startswith("app/data/.gitkeep:") and "placeholder" in line for line in found))
        self.assertTrue(any("`gone/*`" in line and "matches no tracked file" in line for line in found))
        self.assertTrue(any("`app/a.py`" in line and "names no reason" in line for line in found))

    def test_exclude_is_not_read(self) -> None:
        files = {"p/BUILD.bazel": 'filegroup(name = "f", srcs = glob(["*.py"], exclude = ["skip.py"]))\n', "p/skip.py": ""}
        self.assertEqual(self.check(files, {}), [])

    def test_main_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            plant(Path(tmp), {"BUILD.bazel": "", "stray.txt": ""})
            self.assertEqual(stray_files.main(["--root", tmp, "--exempt", "{}"]), 1)
            self.assertEqual(stray_files.main(["--root", tmp, "--exempt", '{"stray.txt": "kept"}']), 0)


if __name__ == "__main__":
    unittest.main()
