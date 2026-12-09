"""THE STANDARD CHECKS OF A REPOSITORY (`repo_checks`), declared once: the Bazel release, the front door stub, the ruff run, the
declarations, the rules, the doc references, the Starlark layout, the stray files, the aggregates check, the hermetic check
over them and the repository's own `targets`, and `//:results`, the store's command line. Each check carries its tags
(docs/guides/gate.md#the-tags): every one `lint`, and those cheap enough for every commit `commit` (`COMMIT`), which the
commit hook runs.

    repo_checks(
        venv = VENV,
        docrefs = {"python": ..., "tool": ..., "anchor": ..., "packages": {"fsla_bench": "", "tests": ""}},
        ruff = ["fsla_bench", "tests"],
        exempt = {".gitignore": "the root's configuration"},
        hermetic = {"allowlist": "hermetic.json", "sandbox": True},
        targets = [":mqar_cells"],
        aggregates = {},
    )

A repository's wrapper (its `bazel/defs.bzl`) hands the macro what the repository is: its environment, the doc references'
interpreter, tool and anchor.
"""

load(":bazel_version.bzl", "bazel_version_test")
load(":checkout.bzl", "checkout_test", "docrefs_test")
load(":hermetic.bzl", "hermetic_test")
load(":layout.bzl", "starlark_layout_test")
load(":stub.bzl", "copy_test", "stub_test")
load(":tool.bzl", "tool_run")
load(":tree.bzl", "stray_files_test", "tree_test")

#: every check the macro declares, by target name
CHECKS = ["bazelversion", "stub", "hook_pre_commit", "hook_pre_push", "hook_rules", "ruff", "declarations", "rules", "docrefs", "starlark_layout", "stray_files", "aggregates",
          "results"]

#: THE CHECKS THE COMMIT HOOK RUNS (the `commit` tag): source-level lints that read the tree alone, cheap and never red
#: mid-work; not ruff (a file half written) nor the stray files (a file before its target), nor the doc references (an edit
#: near a cited section trips them mid-work), nor the hermetic check (it analyses the whole graph): those stay the gate's
COMMIT = ["bazelversion", "stub", "hook_pre_commit", "hook_pre_push", "hook_rules", "declarations", "rules", "starlark_layout", "aggregates"]

def _tags(name):
    """A standard check's tags: `lint`, and `commit` for one the commit hook runs."""
    return ["lint"] + (["commit"] if name in COMMIT else [])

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
        aggregates = None,
        hooks = None,
        rules_hook = None,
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
      aggregates: the aggregates the repository keeps, each key (`//pkg:name`, or `<file>:<macro>` for a macro's) with why
        (fsla_devtools.aggregates); none declares no aggregates check.
      hooks: the label of the folder `core.hooksPath` names (`"//:.githooks"`, its files exported by the root package): its
        `pre-commit` and `pre-push` are this module's `bazel/pre-commit` and `bazel/pre-push`, byte for byte; none declares no
        hook checks.
      rules_hook: the label of the script the rules hook runs (`"//:.claude/hooks/rules.py"`), this module's
        `bazel/rules_hook.py` byte for byte; none declares no check.
      skip: names of `CHECKS` the repository does not declare through this macro.
    """
    declared = [name for name in CHECKS if name not in skip and (name != "ruff" or ruff != None) and
                (name != "aggregates" or aggregates != None) and (name != "hook_rules" or rules_hook) and
                (name not in ["hook_pre_commit", "hook_pre_push"] or hooks)]
    if "bazelversion" in declared:
        bazel_version_test(name = "bazelversion", size = "small", version = version, tags = _tags("bazelversion"))
    if "stub" in declared:
        stub_test(name = "stub", size = "small", stub = "//bazel:bazel", tags = _tags("stub"))
    for name, label, canonical in [("hook_pre_commit", hooks and hooks + "/pre-commit", "//bazel:pre-commit"),
                                   ("hook_pre_push", hooks and hooks + "/pre-push", "//bazel:pre-push"),
                                   ("hook_rules", rules_hook, "//bazel:rules_hook.py")]:
        if name in declared:
            copy_test(name = name, size = "small", copy = label, canonical = Label(canonical), tags = _tags(name))
    if "ruff" in declared:
        tree_test(name = "ruff", size = "small", cmd = ["ruff", "check"] + ruff, data = ruff_data or [tree], venv = venv,
                  tags = _tags("ruff"))
    #: the checks of what git tracks run in the checkout (`checkout_test`: local, never cached, a second each), so the
    #: commit hook waits on no worker for them
    if "declarations" in declared:
        checkout_test(name = "declarations", size = "small", cmd = ["python3", "-m", "fsla_devtools.mirror", "--check"],
                      anchor = "//:MODULE.bazel", venv = venv, tags = _tags("declarations"))
    if "rules" in declared:
        checkout_test(name = "rules", size = "small", cmd = ["python3", "-m", "fsla_devtools.rules", "check"],
                      anchor = "//:MODULE.bazel", venv = venv, tags = _tags("rules"))
    if "docrefs" in declared:
        docrefs_test(name = "docrefs", size = "small", tags = _tags("docrefs"), **docrefs)
    if "starlark_layout" in declared:
        starlark_layout_test(name = "starlark_layout", size = "small", tags = _tags("starlark_layout"),
                             **({"venv": venv, "srcs": [tree]} | starlark))
    if "stray_files" in declared:
        stray_files_test(name = "stray_files", size = "small", data = [tree], exempt = exempt, venv = venv,
                         tags = _tags("stray_files"))
    if "aggregates" in declared:
        checkout_test(name = "aggregates", size = "small", anchor = "//:MODULE.bazel", venv = venv, tags = _tags("aggregates"),
                      cmd = ["python3", "-m", "fsla_devtools.aggregates", "--allow", json.encode(aggregates)])
    if "results" in declared:
        tool_run(name = "results", module = "fsla_devtools.results", venv = venv)
    if "hermetic" not in skip:
        hermetic_test(name = "hermetic", size = "small", targets = [":" + name for name in declared] + targets,
                      tags = ["lint"], **({"venv": venv, "tree": tree} | hermetic))
