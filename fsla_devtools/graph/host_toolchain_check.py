"""THE HOST TOOLCHAIN HELD TO ITS PIN (`host_toolchain_test`): the probe the repository's one C++ toolchain compiled
(`host_toolchain_probe.cpp`) prints the compiler's version and the C and C++ libraries its headers are; the compiler is the
pin's GCC release (`pins/host_toolchain_pin.json`'s `gcc_version`), the sysroot's C library the pin's (`glibc`), and the C++
ABI torch's (the new `std::string`). The standard library only.

    host_toolchain_check.py --probe BIN --pin host_toolchain_pin.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys


def red(facts: dict[str, str], pin: dict) -> list[str]:
    """What the probe's facts hold against the pin's compiler and C library and torch's string ABI."""
    out = []
    if facts["compiler"].split(" ", 1)[0] != pin["gcc_version"]:
        out.append(f"the compiler is {facts['compiler']!r}, not the pinned GCC {pin['gcc_version']}")
    if facts["glibc"] != pin["glibc"]:
        out.append(f"the sysroot's C library is glibc {facts['glibc']}, not the pinned {pin['glibc']}")
    if facts["cxx11_abi"] != "1":
        out.append("the C++ library's ABI is the old std::string: torch's extensions take the new one")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", required=True, help="the probe the toolchain compiled")
    ap.add_argument("--pin", required=True, help="the host toolchain's pin")
    a = ap.parse_args(argv)
    facts = dict(line.split(" ", 1) for line in subprocess.run([a.probe], capture_output=True, text=True,
                                                                check=True).stdout.splitlines())
    print("the probe:", ", ".join(f"{k} {v}" for k, v in facts.items()))
    with open(a.pin) as handle:
        problems = red(facts, json.load(handle))
    for line in problems:
        print("RED ", line, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
