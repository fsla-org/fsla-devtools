"""A DEPENDENT WORKSPACE, LOADED: a workspace of a few lines that depends on this checkout as a module
(`local_path_override`) and declares one comparison -- two batched arms, a derived set and a drawn arm, on the device --
then a plain Bazel of the machine loads every target of it and everything they depend on, implicit attributes included
(`bazel query 'deps(//...)'`). It is what the gate cannot run, since no worker holds a Bazel or reaches the module
registry: `tests/test_dependent_loads.py` is the gate's static half of it, and this the real one, run by name before a
release (`bazel run //tests:dependent_workspace`); a package a dependent cannot load fails it, naming the package.

    python tests/dependent_workspace.py --checkout DIR [--bazel PATH]
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

#: the dependent's BUILD file: every form a comparison declares, so every implicit dependency of each is loaded
BUILD = '''load("@fsla_devtools//bazel:defs.bzl", "arm", "comparison", "drawn")

comparison(
    name = "fake",
    arms = [
        arm("a"),
        arm("b", refuses = "64-token", timeout_s = 5),
        drawn(examples = 2),
    ],
    batch = 1,
    derived = {"set": "pair:cells"},
    needs = ["sm_90a"],
    pair = "pair:PAIR",
    registry = ["a", "b"],
    size = "small",
    tags = ["unit"],
    test = "test.py",
    venv = ":BUILD.bazel",
)
'''


def module(checkout: Path) -> str:
    return (f'module(name = "dependent")\nbazel_dep(name = "fsla_devtools", version = "0.1.0")\n'
            f'local_path_override(module_name = "fsla_devtools", path = "{checkout}")\n')


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python tests/dependent_workspace.py")
    ap.add_argument("--checkout", type=Path, required=True, help="this repository's checkout, the module depended on")
    ap.add_argument("--bazel", default=shutil.which("bazel"), help="the Bazel the dependent runs (default: on PATH)")
    a = ap.parse_args(argv)
    if not a.bazel:
        raise SystemExit("dependent workspace: no Bazel on PATH; name one with --bazel")
    checkout = a.checkout.resolve()
    with tempfile.TemporaryDirectory(prefix="dependent-") as scratch:
        root = Path(scratch) / "workspace"
        root.mkdir()
        (root / "MODULE.bazel").write_text(module(checkout))
        (root / "BUILD.bazel").write_text(BUILD)
        shutil.copyfile(checkout / ".bazelversion", root / ".bazelversion")
        started = time.monotonic()
        done = subprocess.run([a.bazel, f"--output_base={scratch}/output", "query", "--keep_going=false", "deps(//...)"],
                              cwd=root, capture_output=True, text=True, check=False)
        subprocess.run([a.bazel, f"--output_base={scratch}/output", "shutdown"], cwd=root, capture_output=True, check=False)
    wall = time.monotonic() - started
    if done.returncode:
        print(done.stderr[-4000:], file=sys.stderr)
        print(f"dependent workspace: FAILED in {wall:.1f} s -- a workspace depending on {checkout} cannot load what a "
              "comparison names (above)")
        return 1
    targets = done.stdout.split()
    devtools = sorted({t.partition(":")[0] for t in targets if t.startswith("@fsla_devtools//")})
    print(f"dependent workspace: loaded {len(targets)} targets in {wall:.1f} s, of this module's packages {devtools}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
