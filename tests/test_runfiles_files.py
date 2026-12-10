"""`runfiles_files` carries a library's imports: a rule that lays out `data` by label lays out a `py_library`'s own sources
alone, so this test's data names the library through `runfiles_files` and finds the module the library imports beside it.
`python -m unittest tests.test_runfiles_files`"""
from __future__ import annotations

import unittest
from pathlib import Path


class RunfilesFiles(unittest.TestCase):
    def test_the_library_and_the_module_it_imports_are_both_laid_out(self) -> None:
        for name in ("closure_lib.py", "closure_dep.py"):
            with self.subTest(file=name):
                self.assertTrue(Path("tests", name).is_file())


if __name__ == "__main__":
    unittest.main()
