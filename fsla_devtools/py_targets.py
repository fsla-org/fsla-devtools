"""THE PYTHON'S TARGETS, generated from its imports, for any repository that declares them (`py_targets_test`): a BUILD.bazel
per directory of a package, a filegroup a module (a cycle of modules through their package's `__init__` is one, `core`), its
srcs the module's file and its direct imports' targets.

    python -m fsla_devtools.py_targets --package fsla --load //bazel:defs.bzl --doc docs/guides/build-graph.md#python
    python -m fsla_devtools.py_targets ... --check     # fails when a BUILD file differs (a new import is unnamed)

A directory named `tests` under the package is left alone: its files belong to its own hand-written BUILD file.

Run from the repository's root: `bazel run` of the declaration's write target in the checkout, its `py_targets_test` in a tree.
`--data` is a JSON object, a module's file to the files it reads beside its imports; `--load` the label the BUILD files
load `tree_part` from; `--doc` the anchor the generated docstring cites; `--tree` the label they load `TRACKED` from (the
workspace's own tree repository, `@devtools_tree//:tree.bzl` by default); `--exports` a JSON list of the directories (from
the root) that are the package's declared exports, whose targets are public and whose docstring opens with `Exports:`.
Every other directory's targets are visible to the repository's own subpackages alone, and its part of the tree is the
symbolic `tree_part(name = "tracked", files = TRACKED[package_name()], ...)`.
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import sys
from pathlib import Path

from fsla_devtools import mirror


def module_of(path: str) -> str:
    """`fsla/ops/carry.py` is `fsla.ops.carry`; a package's `__init__.py` is the package."""
    name = path[:-3].replace("/", ".")
    return name[:-9] if name.endswith(".__init__") else name


def imports(root: Path, files: list[str], by_name: dict[str, str]) -> dict[str, set[str]]:
    """Each file's direct imports among the package's files: `import`, `from ... import` (a name that is a module counts as
    one), relative forms included, imports inside functions too."""
    found: dict[str, set[str]] = collections.defaultdict(set)
    for path in files:
        for node in ast.walk(ast.parse((root / path).read_text())):
            wanted: list[str] = []
            if isinstance(node, ast.Import):
                wanted = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = module_of(path).split(".")
                    if not path.endswith("__init__.py"):
                        parts = parts[:-1]
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([base] if base else []))
                wanted = [base] + [f"{base}.{alias.name}" for alias in node.names]
            for name in wanted:
                if name in by_name and by_name[name] != path:
                    found[path].add(by_name[name])
    return found


def components(graph: dict[str, set[str]]) -> dict[str, tuple[str, ...]]:
    """The strongly connected components of the graph (Tarjan): each node's, as a sorted tuple of its members."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    result: dict[str, tuple[str, ...]] = {}
    counter = [0]

    def visit(node: str) -> None:
        index[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for other in sorted(graph[node]):
            if other not in index:
                visit(other)
                low[node] = min(low[node], low[other])
            elif other in on_stack:
                low[node] = min(low[node], index[other])
        if low[node] == index[node]:
            members = []
            while True:
                member = stack.pop()
                on_stack.discard(member)
                members.append(member)
                if member == node:
                    break
            for member in members:
                result[member] = tuple(sorted(members))

    for node in sorted(graph):
        if node not in index:
            visit(node)
    return result


def target_name(group: tuple[str, ...]) -> str:
    """A module's target is its file's name (`init` for `__init__.py`); a cycle's is `core`."""
    if len(group) > 1:
        return "core"
    stem = os.path.basename(group[0])[:-3]
    return "init" if stem == "__init__" else stem


def label(group: tuple[str, ...], here: str) -> str:
    directory = os.path.dirname(group[0])
    return f":{target_name(group)}" if directory == here else f"//{directory}:{target_name(group)}"


#: where the tree repository's tracked files are loaded from, and who sees a package's targets unless it exports them
#: a package's own tests (`<package>/**/tests/`, the shared rule `build/package-tests`) are that folder's own BUILD file's: no
#: module of the package's targets, none of its files named, and the folder's BUILD file is never written nor checked
TESTS = "tests"
TREE = "@devtools_tree//:tree.bzl"  # the default of `--tree`: the one fsla-devtools itself loads `TRACKED` from
OWN = "//:__subpackages__"


def build_files(root: Path, package: str, data: dict[str, list[str]], load: str, doc: str,
                exports: tuple[str, ...] = (), tree: str = TREE) -> dict[str, str]:
    """Each directory's BUILD.bazel text."""
    files = sorted(str(p.relative_to(root)) for p in (root / package).rglob("*.py")
                   if "__pycache__" not in p.parts and TESTS not in p.relative_to(root / package).parts[:-1])
    by_name = {module_of(path): path for path in files}

    explicit = imports(root, files, by_name)
    #: the root's `__init__` loads no module: its table names modules, each imported when its name is first asked for
    explicit[f"{package}/__init__.py"] = set()
    graph = {}
    for path in files:
        #: python runs the module's own package's `__init__` first (that one's parents' ran before it)
        parts = module_of(path).split(".")[:-1]
        owner = by_name.get(".".join(parts))
        graph[path] = set(explicit.get(path, ())) | ({owner} if owner and owner != path else set())

    comp = components(graph)
    groups = sorted(set(comp.values()))
    every = sorted(f"//{os.path.dirname(g[0])}:{target_name(g)}" for g in groups)

    by_directory = collections.defaultdict(list)
    for group in groups:
        by_directory[os.path.dirname(group[0])].append(group)

    texts = {}
    for directory, directory_groups in sorted(by_directory.items()):
        exported = directory in exports
        visibility = "//visibility:public" if exported else OWN
        out = [
            f'"""THE `{directory}` MODULES, a target each (a cycle of them through the package\'s `__init__` is `core`): '
            "a target holds the module's file and its direct imports' targets (its own package's `__init__` counted: python "
            f'runs it first; {doc}).'
            + ("\n\nExports: the modules' targets, which other repositories load." if exported else "")
            + '"""',
            "",
            f'load("{load}", "tree_part")',
            f'load("{tree}", "TRACKED")',
            "",
            f'package(default_visibility = ["{visibility}"])',
            "",
        ]
        for group in directory_groups:
            deps = {comp[other] for path in group for other in graph[path] if comp[other] != group}
            srcs = sorted(os.path.basename(p) for p in group) + sorted(x for p in group for x in data.get(p, []))
            names = srcs + sorted(label(d, directory) for d in deps)
            body = "".join(f'        "{name}",\n' for name in names)
            out.append(f'filegroup(\n    name = "{target_name(group)}",\n    srcs = [\n{body}    ],\n)\n')
        if directory == package:
            body = "".join(f'        "{name}",\n' for name in every)
            out.append(
                "#: EVERY MODULE of the package, for what carries or reads the whole of it (a timing entry's bundle, "
                f'a check that walks the source)\nfilegroup(\n    name = "package",\n    srcs = [\n{body}    ],\n)\n'
            )
        out += ["#: this package's part of the tree the checks read",
                'tree_part(\n    name = "tracked",\n    files = TRACKED[package_name()],\n)', ""]
        texts[f"{directory}/BUILD.bazel"] = "\n".join(out)
    return texts


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True, help="the Python package's directory, from the root")
    ap.add_argument("--data", default="{}", help="JSON: a module's file -> the files it reads beside its imports")
    ap.add_argument("--load", required=True, help="the label the BUILD files load `tree_part` from")
    ap.add_argument("--doc", required=True, help="the doc anchor the generated docstring cites")
    ap.add_argument("--tree", default=TREE, help="the label the BUILD files load `TRACKED` from")
    ap.add_argument("--exports", default="[]", help="JSON: the directories whose targets are declared exports (public)")
    ap.add_argument("--check", action="store_true", help="fail when a BUILD file differs, writing nothing")
    a = ap.parse_args(argv)
    root = mirror.root()
    texts = build_files(root, a.package, json.loads(a.data), a.load, a.doc, tuple(json.loads(a.exports)), a.tree)
    stale = [path for path, text in texts.items() if not (root / path).exists() or (root / path).read_text() != text]
    if a.check:
        if stale:
            sys.exit("stale python targets (the declaration's write target writes them): " + ", ".join(stale))
        return 0
    for path in stale:
        (root / path).write_text(texts[path])
    print(f"{len(texts)} BUILD files, {len(stale)} written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
