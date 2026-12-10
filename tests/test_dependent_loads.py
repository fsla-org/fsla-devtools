"""WHAT A DEPENDENT WORKSPACE LOADS of this module: every package a build rule or a macro names by label (an attribute's
default, a `Label(...)`, a target a macro declares beside its own) and every `.bzl` file `bazel/defs.bzl` loads, through
every file each of those loads, loads only what a workspace depending on the module can load -- never this repository's own
graph (`//bazel:workspace.bzl`, which loads the root workspace's repositories) and no repository but the module's own
dependencies'. A package that broke it (a batch's `rerun` setting, whose package loaded the root workspace's file) made
every batched comparison unloadable in every workspace but this one, while this one's gate passed.
`python -m unittest tests.test_dependent_loads`"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

#: the files whose labels a dependent's targets reach: the build rules and the macros
RULES = sorted([*Path("bazel/private/build").glob("*.bzl"), *Path("bazel/private/macro").glob("*.bzl")])
#: the file a dependent loads, and through it everything it loads
PUBLIC = Path("bazel/defs.bzl")
#: this repository's own graph: the root workspace's macros, which load its dev dependencies' repositories
ROOT_ONLY = "//bazel:workspace.bzl"
#: the repositories a dependent's graph holds for this module: its non-dev `bazel_dep`s and Bazel's own
DEPENDENCIES = {name for name in re.findall(r'^bazel_dep\(name = "([^"]+)"', Path("MODULE.bazel").read_text(), re.M)
                if "dev_dependency = True" not in name} | {"bazel_tools", "fsla_devtools"}

LOAD = re.compile(r'^load\(\s*"([^"]+)"', re.M)
#: a label a rule or a macro hands Bazel: `Label("//...")`, or an attribute's `default = "//..."`
LABEL = re.compile(r'(?:Label\(|default\s*=\s*)"(?:@fsla_devtools)?//([A-Za-z0-9_/.\-]*):[^"]*"')


def loads(path: Path) -> list[str]:
    return LOAD.findall(path.read_text())


def resolve(label: str, beside: Path) -> Path | None:
    """A load's file in this repository, or None for another repository's."""
    if label.startswith(":"):
        return beside.parent / label[1:]
    if label.startswith("@fsla_devtools//"):
        label = label[len("@fsla_devtools"):]
    if not label.startswith("//"):
        return None
    package, _, name = label[2:].partition(":")
    return Path(package) / name


def unloadable(path: Path, seen: set | None = None) -> list[str]:
    """What `path` loads, itself or through a file of this repository it loads, that a dependent cannot load."""
    seen = set() if seen is None else seen
    if path in seen:
        return []
    seen.add(path)
    found = []
    for label in loads(path):
        if label == ROOT_ONLY or resolve(label, path) == Path("bazel/workspace.bzl"):
            found.append(f"{path} loads {label}, this repository's own graph")
            continue
        target = resolve(label, path)
        if target is None:
            repo = label[1:].lstrip("@").partition("//")[0]
            if repo not in DEPENDENCIES:
                found.append(f"{path} loads {label}, of a repository no dependent holds ({repo})")
            continue
        found += unloadable(target, seen)
    return found


def named_packages() -> dict[str, list[Path]]:
    """Every package of this repository a rule or a macro names by label, outside its loads: the files naming each."""
    out: dict[str, list[Path]] = {}
    for path in RULES:
        for package in LABEL.findall(path.read_text()):
            if package and package not in ("conditions", "command_line_option"):
                out.setdefault(package, []).append(path)
    return out


class DependentLoads(unittest.TestCase):
    def test_every_package_a_rule_or_macro_names_loads_only_what_a_dependent_can(self):
        packages = named_packages()
        self.assertIn("fsla_devtools/compare", packages)  # the comparison's batch: its `rerun` setting
        findings = []
        for package, naming in sorted(packages.items()):
            build = Path(package) / "BUILD.bazel"
            self.assertTrue(build.is_file(), f"{sorted(set(map(str, naming)))} name {package}, which has no BUILD.bazel")
            findings += [f"{f} (named by {sorted(set(map(str, naming)))})" for f in unloadable(build)]
        self.assertEqual(findings, [])

    def test_the_public_file_loads_only_what_a_dependent_can(self):
        self.assertEqual(unloadable(PUBLIC), [])

    def test_the_check_sees_a_package_that_loads_the_root_workspaces_file(self):
        self.assertTrue(unloadable(Path("BUILD.bazel")), "the root package loads //bazel:workspace.bzl, and is found")


if __name__ == "__main__":
    unittest.main()
