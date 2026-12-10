"""fsla-devtools' own graph (when it is the root workspace): the module's generic macros handed this workspace's
environment and tree. Never loaded by a workspace depending on the module, which wraps the macros with its own."""

load("@devtools_env//:flags.bzl", "VENV")
load("@devtools_tree//:tree.bzl", "TRACKED")
load(":defs.bzl", _repo_checks = "repo_checks", _rules_test = "rules_test", _tree_part = "tree_part", _tree_test = "tree_test")
load("//bazel/private/macro:common.bzl", "tagged")

def _tree_part_impl(name, visibility, parts, **kwargs):
    _tree_part(name = name, visibility = visibility, files = TRACKED[native.package_name()], parts = parts)

tree_part = macro(
    doc = "This package's part of the tree, from the tree repository's `TRACKED`: `<name>`, `<name>.python` and each of `parts`.",
    implementation = _tree_part_impl,
    inherit_attrs = _tree_part,
    attrs = {"files": None},
)

def _unit_test_impl(name, visibility, tags, **kwargs):
    _tree_test(name = name, visibility = visibility, tags = tagged(tags, ["unit"]), **kwargs)

unit_test = macro(
    doc = "A unit test of `//tests`: a check over the tree (`tree_test`) on this workspace's environment, tagged `unit` (docs/guides/gate.md#the-tags).",
    implementation = _unit_test_impl,
    inherit_attrs = _tree_test,
    attrs = {"venv": attr.label(default = Label(VENV))},
)

def _rules_test_impl(name, visibility, **kwargs):
    _rules_test(name = name, visibility = visibility, **kwargs)

rules_test = macro(
    doc = "The rules and specifications' check, in this checkout, on the environment's interpreter and the `rules` repository's code.",
    implementation = _rules_test_impl,
    inherit_attrs = _rules_test,
    attrs = {
        "python": attr.label(default = Label("@devtools_env//:python"), allow_files = True),
        "code": attr.label(default = Label("@devtools_rules//:check")),
        "init": attr.label(default = Label("@devtools_rules//:fsla_devtools/__init__.py"), allow_single_file = True),
        "anchor": attr.label(default = Label("//:MODULE.bazel"), allow_single_file = True),
    },
)

def _repo_checks_impl(name, visibility, **kwargs):
    _repo_checks(name = name, visibility = visibility, **kwargs)

repo_checks = macro(
    doc = "The standard checks (`bazel/private/macro/checks.bzl`) on this workspace's environment, its doc references on the interpreter, tool and anchor of its own.",
    implementation = _repo_checks_impl,
    inherit_attrs = _repo_checks,
    attrs = {
        "venv": attr.label(default = Label(VENV), allow_files = True),
        "docrefs_python": attr.label(default = Label("@devtools_env//:python"), allow_files = True),
        "docrefs_tool": attr.label(default = Label("//fsla_devtools:docrefs.py"), allow_single_file = True),
        "docrefs_anchor": attr.label(default = Label("//:MODULE.bazel"), allow_single_file = True),
    },
)
