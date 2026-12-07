"""THE HOST TOOLCHAIN HELD TO ITS PIN (fsla_devtools.checks.host_toolchain_check): the probe's compiler, C library and string
ABI against the pin's `gcc_version` and `glibc`; and the pin the check reads holds both."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from fsla_devtools.checks import host_toolchain_check

PIN = json.loads((Path(__file__).resolve().parents[1] / "pins" / "host_toolchain_pin.json").read_text())
FACTS = {"compiler": f"{PIN['gcc_version']} 20240101 (Red Hat)", "glibc": PIN["glibc"], "libstdc++": "13", "cxx11_abi": "1"}


class Red(unittest.TestCase):
    def test_the_pinned_compiler_and_c_library_with_the_new_string_abi_are_green(self) -> None:
        self.assertEqual(host_toolchain_check.red(FACTS, PIN), [])

    def test_another_compiler_another_c_library_and_the_old_string_abi_are_each_red(self) -> None:
        self.assertIn("not the pinned GCC", host_toolchain_check.red({**FACTS, "compiler": "12.1.0"}, PIN)[0])
        self.assertIn("not the pinned", host_toolchain_check.red({**FACTS, "glibc": "2.17"}, PIN)[0])
        self.assertIn("old std::string", host_toolchain_check.red({**FACTS, "cxx11_abi": "0"}, PIN)[0])

    def test_the_pin_names_both_releases_the_check_reads(self) -> None:
        self.assertTrue(PIN["gcc_version"] and PIN["glibc"])


if __name__ == "__main__":
    unittest.main()
