"""THE STANDARD CHECKS OF A REPOSITORY (`repo_checks`), declared once: the Bazel release, the front door stub, the ruff run, the
declarations, the rules, the doc references, the Starlark layout, the stray files, the hermetic check over them and the
repository's own `targets`, and `//:results`, the store's command line.

    repo_checks(
        venv = VENV,
        docrefs = {"python": ..., "tool": ..., "anchor": ..., "packages": {"fsla_bench": "", "tests": ""}},
        ruff = ["fsla_bench", "tests"],
        exempt = {".gitignore": "the root's configuration"},
        hermetic = {"allowlist": "hermetic.json", "sandbox": True},
        targets = [":mqar_cells"],
    )

A repository's wrapper (its `bazel/defs.bzl`) hands the macro what the repository is: its environment, the doc references'
interpreter, tool and anchor.
"""

load(":bazel_version.bzl", "bazel_version_test")
load(":checkout.bzl", "docrefs_test")
load(":hermetic.bzl", "hermetic_test")
load(":layout.bzl", "starlark_layout_test")
load(":stub.bzl", "stub_test")
load(":tool.bzl", "tool_run")
load(":tree.bzl", "stray_files_test", "tree_test")

#: every check the macro declares, by target name
CHECKS = ["bazelversion", "stub", "ruff", "declarations", "rules", "docrefs", "starlark_layout", "stray_files", "results"]

def repo_checks(
        venv = None,
        docrefs = {},
        ruff = None,
        ruff_data = None,
        exempt = {},
        hermetic = {},
        starlark = {},
        targets = [],
        tree = ":tree",
        version = ".bazelversion",
        skip = []):
    """The repository's standard checks, each a target of the calling package under the name `CHECKS` gives.

    Args:
      venv: the environment the checks run on, by label (its `flags.bzl`'s `VENV`).
      docrefs: the doc references' `docrefs_test` arguments (`python`, `tool`, `anchor`, `packages`, `data`...).
      ruff: the paths one `ruff check` runs over, configured in `pyproject.toml`; none declares no ruff target.
      ruff_data: what ruff reads, where not the tree.
      exempt: the stray-file check's exemptions, each path pattern with its reason.
      hermetic: the hermetic check's own arguments (`allowlist`, `sandbox`, `cc`, `tree`, and `venv` or `python` with `check`:
        a workspace with no environment of this module's runs it on its own interpreter, `venv = None`).
      starlark: the Starlark layout lint's own arguments (`srcs`, and `venv` or `python` with `check`).
      targets: the repository's own targets the hermetic check reads beside the checks declared here.
      tree: the repository's tracked tree.
      version: the file the Bazel release check reads.
      skip: names of `CHECKS` the repository does not declare through this macro.
    """
    declared = [name for name in CHECKS if name not in skip and (name != "ruff" or ruff != None)]
    if "bazelversion" in declared:
        bazel_version_test(name = "bazelversion", size = "small", version = version)
    if "stub" in declared:
        stub_test(name = "stub", size = "small", stub = "//bazel:bazel")
    if "ruff" in declared:
        tree_test(name = "ruff", size = "small", cmd = ["ruff", "check"] + ruff, data = ruff_data or [tree], venv = venv)
    if "declarations" in declared:
        tree_test(name = "declarations", size = "small", cmd = ["python3", "-m", "fsla_devtools.mirror", "--check"],
                  data = [tree], git = True, venv = venv)
    if "rules" in declared:
        tree_test(name = "rules", size = "small", cmd = ["python3", "-m", "fsla_devtools.rules", "check"],
                  data = [tree], git = True, venv = venv)
    if "docrefs" in declared:
        docrefs_test(name = "docrefs", size = "small", **docrefs)
    if "starlark_layout" in declared:
        starlark_layout_test(name = "starlark_layout", size = "small", **({"venv": venv, "srcs": [tree]} | starlark))
    if "stray_files" in declared:
        stray_files_test(name = "stray_files", size = "small", data = [tree], exempt = exempt, venv = venv)
    if "results" in declared:
        tool_run(name = "results", module = "fsla_devtools.results", venv = venv)
    if "hermetic" not in skip:
        hermetic_test(name = "hermetic", size = "small", targets = [":" + name for name in declared] + targets,
                      **({"venv": venv, "tree": tree} | hermetic))
