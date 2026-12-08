"""THE AGGREGATES CHECK, every FSLA repository's (`repo_checks`' `aggregates`, or `aggregates_test` in a workspace with no
environment of this module's): no target groups tests. A target says what it is by its tags (docs/guides/gate.md#the-tags)
and a run selects the whole graph by them (`bazel test //... --test_tag_filters=lint`), so a list of tests kept by hand
beside the tests is never needed and never goes stale.

    python -m fsla_devtools.aggregates [--allow JSON]

Run from the repository's root (a tree with a git index): standard library only, so a workspace with no environment of this
module's runs it on its own interpreter. Every tracked `BUILD`, `BUILD.bazel` and `.bzl` file is read with Python's `ast`,
which parses Starlark's syntax, and it refuses:
- a `test_suite` (`native.test_suite` in a macro): a run names its tests by a tag or a pattern instead;
- a `filegroup` (`native.filegroup`) without an `output_group` whose `srcs` names a test of the tree: a label that resolves
  to a target a BUILD file makes with a test rule or a test macro (a call whose name ends in `_test`, `pytest_tier`,
  `device_lane`) or whose own name ends in `_test`. A filegroup with an `output_group` selects outputs of the targets it
  names, and is no grouping.

What it reads is the source: a target made under a loop or a computed name in a BUILD file, and a filegroup a macro makes, are
not resolved, so a filegroup of such tests is not seen. An exception is an `--allow` entry with its reason, keyed by the
target's label (`//pkg:name`), or, for a call in a macro, by `<file>:<the macro's function>`.
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

#: the calls that make an aggregate
SUITES = ("test_suite",)
GROUPS = ("filegroup",)
#: the macros that make a test though their name does not end in `_test`
TEST_MACROS = ("pytest_tier", "device_lane")


def callee(node: ast.Call) -> str:
    """A call's name: `name(...)` or `native.name(...)`, else ""."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "native":
        return node.func.attr
    return ""


def keyword(node: ast.Call, name: str) -> ast.expr | None:
    return next((k.value for k in node.keywords if k.arg == name), None)


def literal(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def is_test(kind: str, name: str) -> bool:
    """A target a test rule or a test macro makes (Bazel requires a test rule's name to end in `_test`)."""
    return kind.endswith("_test") or kind in TEST_MACROS or name.endswith("_test")


def package_of(path: str) -> str:
    return path.rpartition("/")[0]


def resolve(label: str, package: str) -> tuple[str, str] | None:
    """A label of the main repository in a BUILD file of `package`: (its package, its name); None for another repository's
    or a file's (a name with an extension a BUILD file would not give a rule)."""
    if label.startswith("@"):
        return None
    if label.startswith("//"):
        pkg, _, name = label[2:].partition(":")
        return pkg, name or pkg.rpartition("/")[2]
    name = label[1:] if label.startswith(":") else label
    if "/" in name:
        return None
    return package, name


def read(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(), filename=str(path))
    except (SyntaxError, UnicodeDecodeError):
        return None


def enclosing(tree: ast.Module) -> dict[int, str]:
    """Each call's id to the name of the top-level function it is in (a macro), for a `.bzl` file."""
    owner = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    owner[id(inner)] = node.name
    return owner


def findings(root: Path, files: list[str], allow: dict[str, str]) -> list[str]:
    builds = [f for f in files if f.rpartition("/")[2] in ("BUILD", "BUILD.bazel")]
    macros = [f for f in files if f.endswith(".bzl")]
    trees = {f: read(root / f) for f in builds + macros}
    #: every target a BUILD file makes by a call with a literal name: (package, name) -> the call's name
    made: dict[tuple[str, str], str] = {}
    for f in builds:
        tree = trees[f]
        for node in ast.walk(tree) if tree else []:
            if isinstance(node, ast.Call) and literal(keyword(node, "name")):
                made[(package_of(f), literal(keyword(node, "name")))] = callee(node)
    found, used = [], set()
    for f in builds + macros:
        tree = trees[f]
        if tree is None:
            found.append(f"AGGREGATE REFUSED: {f}: Python's ast cannot read it, so its targets are not checked")
            continue
        owner = enclosing(tree) if f.endswith(".bzl") else {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            kind = callee(node)
            if kind not in SUITES + GROUPS:
                continue
            name = literal(keyword(node, "name"))
            if f.endswith(".bzl"):
                if kind not in SUITES:
                    continue
                key = f"{f}:{owner.get(id(node), '<top>')}"
                what = f"{f}:{node.lineno}: a `test_suite` made by `{owner.get(id(node), '<top>')}`"
            else:
                key = f"//{package_of(f)}:{name}"
                what = f"{f}:{node.lineno}: `{key}`, a `{kind}`"
                if kind in GROUPS:
                    if keyword(node, "output_group") is not None:
                        continue
                    srcs = keyword(node, "srcs")
                    names = [literal(e) for e in srcs.elts] if isinstance(srcs, ast.List) else []
                    tests = [label for label in names if label and (target := resolve(label, package_of(f)))
                             and is_test(made.get(target, ""), target[1]) and target in made]
                    if not tests:
                        continue
                    what += f" of tests ({', '.join(tests[:3])}{', ...' if len(tests) > 3 else ''})"
            if key in allow:
                used.add(key)
                continue
            found.append(f"AGGREGATE REFUSED: {what}: give each test its tag (docs/guides/gate.md#the-tags) and run "
                         f"`bazel test //... --test_tag_filters=<tag>`, or allow `{key}` with why")
    for key in sorted(set(allow) - used):
        found.append(f"AGGREGATE REFUSED: the allowlist names `{key}`, which is no aggregate of the tree: drop it")
    for key, why in sorted(allow.items()):
        if not str(why).strip():
            found.append(f"AGGREGATE REFUSED: the allowlist's `{key}` gives no reason")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow", default="{}", help="the aggregates the repository keeps: a JSON object, key -> why")
    args = ap.parse_args(argv)
    root = Path.cwd()
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=True).stdout
    files = sorted(f for f in listed.split("\0") if f)
    found = findings(root, files, json.loads(args.allow))
    for line in found:
        print(line)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
