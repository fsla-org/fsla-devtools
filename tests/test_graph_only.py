"""THE GRAPH-ONLY LINT (fsla_devtools.graph_only), on planted files: each tool run outside the graph is found, a tool named as
text is not, an allowlisted site passes and a stale entry fails; and the declaration's form (fsla_devtools.graph_policy)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fsla_devtools import graph_only, graph_policy

BAD_PY = r'''"""Fixture of tools/lint/graph_only.py: each function runs a tool outside the graph, and each must be found."""
import os
import subprocess
import tempfile


def tool(name):
    return name


def compile(source):
    subprocess.run(["nvcc", "-O3", "-c", source], check=True)


def shell_form(source):
    os.system(f"ptxas -arch=sm_90a {source}")


def install():
    subprocess.check_call(["uv", "pip", "install", "numpy"])


def child(path):
    subprocess.run([os.sys.executable, "-m", "pytest", path])


def getter(binary):
    return subprocess.run([tool("cuobjdump"), "-sass", binary], capture_output=True).stdout


def scratch():
    return tempfile.mkdtemp(prefix="fsla_nvcc_")


def via_bash():
    subprocess.run(["bash", "-c", "cd build && ninja -C out"])


def cargo_test(crate):
    subprocess.run(["cargo", "test", "-p", crate])


def cargo_toolchain():
    subprocess.run("cargo +nightly --config x=y build --release", shell=True)
'''
BAD_SH = r'''#!/bin/bash
# nvdisasm named in a comment is text
nvdisasm -cfg "$1" > out.dot
make -j4
d=$(mktemp -d)
cargo build --release
'''
BUILD = r'''genrule(
    name = "compiled",
    outs = ["x.o"],
    cmd = "nvcc -c x.cu -o $@",
)
'''
OK_PY = r'''"""Fixture of tools/lint/graph_only.py: the same tools named as text, never run -- every line must pass.

nvcc, ptxas and `pip install` named in a docstring.
"""
import subprocess

# subprocess.run(["nvcc", "-c", "x.cu"]) in a comment
TOOLS = ["nvcc", "ptxas", "cuobjdump"]


def named():
    assert "nvcc" in "nvcc is a compiler"
    print("run nvcc by hand: no")
    subprocess.run(["git", "status"], check=True)
    subprocess.run(["bazel", "run", "//tools:kernels", "--", "nvcc"], check=True)
    subprocess.run("echo nvcc ptxas | cat", shell=True, check=True)
    subprocess.run(["bazel", "--heavy", "--", "cargo", "build"], check=True)
    subprocess.run(["cargo", "fmt"], check=True)
    subprocess.run("echo cargo build", shell=True, check=True)
'''
OK_SH = r'''#!/bin/bash
# nvcc, ptxas and make named in a comment
echo "nvcc ptxas make"
bazel run //tools:kernels -- nvcc
grep nvcc docs.md
bazel --heavy -- cargo build
cargo fmt
echo "cargo test"
'''
REDIRECTS = dict.fromkeys((*graph_policy.HOOK_TOOLS, *graph_policy.EXTRA_REDIRECTS), "x")


class Scan(unittest.TestCase):
    def scan(self, name: str, text: str) -> set[tuple[str, str]]:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / name).write_text(text)
            return {(s.tool, s.where) for s in graph_only.scan_file(Path(tmp) / name, name)}

    def test_each_tool_run_outside_the_graph_is_found(self) -> None:
        self.assertEqual(self.scan("bad.py", BAD_PY), {
            ("nvcc", "compile"), ("ptxas", "shell_form"), ("uv install", "install"), ("pytest", "child"),
            ("cuobjdump", "getter"), ("temporary directory", "scratch"), ("ninja", "via_bash"), ("cargo", "cargo_test"),
            ("cargo", "cargo_toolchain")})
        self.assertEqual(self.scan("bad.sh", BAD_SH),
                         {("nvdisasm", "<script>"), ("make", "<script>"), ("mktemp -d", "<script>"), ("cargo", "<script>")})
        self.assertEqual(self.scan("BUILD.bazel", BUILD), {("nvcc", "<build>")})

    def test_a_tool_named_as_text_is_not_a_step(self) -> None:
        self.assertEqual(self.scan("ok.py", OK_PY), set())
        self.assertEqual(self.scan("ok.sh", OK_SH), set())


class Judge(unittest.TestCase):
    def declaration(self, allowlist: list[dict]) -> graph_policy.Declaration:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.json"
            path.write_text(json.dumps({"doc": "docs/graph-only.md", "skip": ["fixtures/"], "redirects": REDIRECTS,
                                        "allowlist": allowlist}))
            return graph_policy.load(path, "tools/graph_only.json")

    ENTRY = {"path": "bad.py", "where": "compile", "tool": "nvcc", "kind": "rule", "label": "//:library",
             "quote": "the compile"}
    SITE = graph_only.Site("bad.py", "compile", "nvcc", 1)

    def test_an_unlisted_site_fails_and_a_listed_one_passes(self) -> None:
        self.assertTrue(graph_only.judge([self.SITE], self.declaration([])))
        self.assertEqual(graph_only.judge([self.SITE], self.declaration([self.ENTRY])), [])

    def test_a_stale_entry_fails(self) -> None:
        self.assertTrue(graph_only.judge([], self.declaration([self.ENTRY])))

    def test_a_declaration_missing_a_redirect_or_a_field_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "d.json"
            path.write_text(json.dumps({"doc": "d", "redirects": {"nvcc": "x"}}))
            with self.assertRaisesRegex(SystemExit, "lacks"):
                graph_policy.load(path)
            path.write_text(json.dumps({"doc": "d", "redirects": REDIRECTS, "allowlist": [{"path": "a"}]}))
            with self.assertRaisesRegex(SystemExit, "allowlist entry needs"):
                graph_policy.load(path)

    def test_the_lint_and_the_hook_refuse_the_same_toolkit(self) -> None:
        self.assertEqual(set(graph_policy.HOOK_TOOLS) | set(graph_policy.LINT_ONLY), set(graph_policy.TOOLS))


if __name__ == "__main__":
    unittest.main()
