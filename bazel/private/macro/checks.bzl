"""THE STANDARD CHECKS OF A REPOSITORY (`repo_checks`, a symbolic macro), declared once: the Bazel release, the front door stub, the ruff run, the
declarations, the rules, the doc references, the Starlark layout, the stray files, the aggregates check, the device tags check, the hermetic check
over them and the repository's own `targets`, and `//:checks.results`, the store's command line. Each check carries its tags
(docs/guides/gate.md#the-tags): every one `lint`, and those cheap enough for every commit `commit` (`COMMIT`), which the
commit hook runs.

    repo_checks(
        name = "checks",
        venv = VENV,
        docrefs_python = "@env//:python",
        docrefs_tool = "@docrefs//:docrefs.py",
        docrefs_anchor = "//:MODULE.bazel",
        docrefs_packages = {"fsla_bench": "", "tests": ""},
        ruff = ["fsla_bench", "tests"],
        exempt = {".gitignore": "the root's configuration"},
        hermetic_allowlist = "hermetic.json",
        hermetic_sandbox = True,
        targets = [":mqar_cells"],
        with_aggregates = True,
    )

Every check is a target `<name>.<check>` (`checks.docrefs`, `checks.results`, `checks.hermetic`): a macro names its targets under its own name.

A repository's wrapper (its `bazel/defs.bzl`) hands the macro what the repository is: its environment, the doc references'
interpreter, tool and anchor.
"""

load("//bazel/private/build:bazel_version.bzl", "bazel_version_test")
load("//bazel/private/build:common.bzl", "VENV_ATTR")
load("//bazel/private/build:stub.bzl", "copy_test")
load("//bazel/private/build:tool.bzl", "tool_run")
load(":checkout.bzl", "checkout_test", "docrefs_test")
load(":device_tags.bzl", "device_tags_expression")
load(":hermetic.bzl", "hermetic_test")
load(":layout.bzl", "starlark_layout_test")
load(":stub.bzl", "stub_test")
load(":tree.bzl", "stray_files_test", "tree_test")

#: every check the macro declares, by its suffix
CHECKS = ["bazelversion", "stub", "hook_pre_commit", "hook_pre_push", "hook_rules", "ruff", "declarations", "rules", "docrefs", "starlark_layout", "stray_files", "aggregates",
          "device_tags", "results"]

#: THE CHECKS THE COMMIT HOOK RUNS (the `commit` tag): source-level lints that read the tree alone, cheap and never red
#: mid-work; not ruff (a file half written) nor the stray files (a file before its target), nor the doc references (an edit
#: near a cited section trips them mid-work), nor the hermetic check (it analyses the whole graph): those stay the gate's
COMMIT = ["bazelversion", "stub", "hook_pre_commit", "hook_pre_push", "hook_rules", "declarations", "rules", "starlark_layout", "aggregates"]

def _tags(check):
    """A standard check's tags: `lint`, and `commit` for one the commit hook runs."""
    return ["lint"] + (["commit"] if check in COMMIT else [])

def _repo_checks_impl(
        name,
        visibility,
        venv,
        docrefs_python,
        docrefs_tool,
        docrefs_anchor,
        docrefs_packages,
        docrefs_mirrors,
        docrefs_complete,
        docrefs_exclude,
        docrefs_data,
        ruff,
        ruff_data,
        exempt,
        hermetic_allowlist,
        hermetic_sandbox,
        hermetic_cc,
        hermetic_python,
        hermetic_check,
        starlark_srcs,
        starlark_python,
        starlark_check,
        targets,
        tree,
        version,
        aggregates,
        with_aggregates,
        device_tags,
        hooks,
        rules_hook,
        skip):
    tree = tree or ":tree"
    declared = [check for check in CHECKS if check not in skip and (check != "ruff" or ruff) and
                (check != "aggregates" or with_aggregates) and (check != "hook_rules" or rules_hook) and
                (check not in ["hook_pre_commit", "hook_pre_push"] or hooks)]
    here = lambda check: "%s.%s" % (name, check)
    if "bazelversion" in declared:
        bazel_version_test(name = here("bazelversion"), size = "small", version = version or ".bazelversion", tags = _tags("bazelversion"))
    if "stub" in declared:
        stub_test(name = here("stub"), size = "small", stub = "//bazel:bazel", tags = _tags("stub"))
    for check, label, canonical in [("hook_pre_commit", hooks and hooks + "/pre-commit", "//bazel:pre-commit"),
                                    ("hook_pre_push", hooks and hooks + "/pre-push", "//bazel:pre-push"),
                                    ("hook_rules", rules_hook, "//bazel:rules_hook.py")]:
        if check in declared:
            copy_test(name = here(check), size = "small", copy = label, canonical = Label(canonical), tags = _tags(check))
    if "ruff" in declared:
        tree_test(name = here("ruff"), size = "small", cmd = ["ruff", "check"] + ruff, data = ruff_data or [tree], venv = venv,
                  tags = _tags("ruff"))
    #: the checks of what git tracks run in the checkout (`checkout_test`: local, never cached, a second each), so the
    #: commit hook waits on no worker for them
    if "declarations" in declared:
        checkout_test(name = here("declarations"), size = "small", cmd = ["python3", "-m", "fsla_devtools.mirror", "--check"],
                      anchor = "//:MODULE.bazel", venv = venv, tags = _tags("declarations"))
    if "rules" in declared:
        checkout_test(name = here("rules"), size = "small", cmd = ["python3", "-m", "fsla_devtools.rules", "check"],
                      anchor = "//:MODULE.bazel", venv = venv, tags = _tags("rules"))
    if "docrefs" in declared:
        docrefs_test(name = here("docrefs"), size = "small", tags = _tags("docrefs"), python = docrefs_python, tool = docrefs_tool,
                     anchor = docrefs_anchor, packages = docrefs_packages, mirrors = docrefs_mirrors,
                     complete = docrefs_complete, exclude = docrefs_exclude, data = docrefs_data)
    if "starlark_layout" in declared:
        starlark_layout_test(name = here("starlark_layout"), size = "small", tags = _tags("starlark_layout"),
                             srcs = starlark_srcs or [tree], venv = None if starlark_python else venv,
                             python = starlark_python, check = starlark_check)
    if "stray_files" in declared:
        stray_files_test(name = here("stray_files"), size = "small", data = [tree], exempt = exempt, venv = venv,
                         tags = _tags("stray_files"))
    if "aggregates" in declared:
        checkout_test(name = here("aggregates"), size = "small", anchor = "//:MODULE.bazel", venv = venv, tags = _tags("aggregates"),
                      cmd = ["python3", "-m", "fsla_devtools.aggregates", "--allow", json.encode(aggregates)])
    if "device_tags" in declared:
        tool_run(name = here("device_tags"), module = "fsla_devtools.device_tags", venv = venv,
                 args_ = ["--expression", device_tags_expression("//..."), "--allow", json.encode(device_tags)])
    if "results" in declared:
        tool_run(name = here("results"), module = "fsla_devtools.results", venv = venv)
    if "hermetic" not in skip:
        hermetic_test(name = here("hermetic"), size = "small", targets = [":" + here(check) for check in declared] + targets,
                      tags = ["lint"], tree = tree, venv = None if hermetic_python else venv, allowlist = hermetic_allowlist,
                      sandbox = hermetic_sandbox, cc = hermetic_cc, python = hermetic_python, check = hermetic_check)

repo_checks = macro(
    doc = """The repository's standard checks, each a target `<name>.<check>`, the checks `CHECKS` names.""",
    implementation = _repo_checks_impl,
    attrs = {
        "venv": VENV_ATTR,
        "docrefs_python": attr.label(allow_files = True, doc = "the doc references' interpreter: an environment's `:python`, or an executable that runs one"),
        "docrefs_tool": attr.label(allow_single_file = True, doc = "the doc references' tool, the environment extension's `docrefs` repository's `:docrefs.py`"),
        "docrefs_anchor": attr.label(allow_single_file = True, doc = "the workspace's MODULE.bazel"),
        "docrefs_packages": attr.string_dict(configurable = False, doc = "the package roots a dotted name resolves under, each to the directory it imports from"),
        "docrefs_mirrors": attr.string_dict(configurable = False, doc = "the doc references' mirror rules"),
        "docrefs_complete": attr.string_list(configurable = False, doc = "the mirror rules that are exhaustive"),
        "docrefs_exclude": attr.string_list(configurable = False, doc = "docs never read"),
        "docrefs_data": attr.label(allow_single_file = True, doc = "the pinned data's root file"),
        "ruff": attr.string_list(configurable = False, doc = "the paths one `ruff check` runs over, configured in `pyproject.toml`; none declares no ruff target"),
        "ruff_data": attr.label_list(allow_files = True, configurable = False, doc = "what ruff reads, where not the tree"),
        "exempt": attr.string_dict(configurable = False, doc = "the stray-file check's exemptions, each path pattern with its reason"),
        "hermetic_allowlist": attr.label(allow_single_file = [".json"], doc = "the workspace's own hermetic allowlist"),
        "hermetic_sandbox": attr.bool(configurable = False, doc = "the workspace's actions run on the router's workers"),
        "hermetic_cc": attr.bool(configurable = False, doc = "the workspace compiles C++"),
        "hermetic_python": attr.label(doc = "a standard-library interpreter the hermetic check runs on, in a workspace with no environment of this module's (with `hermetic_check`)"),
        "hermetic_check": attr.label(allow_files = True, doc = "the hermetic check's code for `hermetic_python`"),
        "starlark_srcs": attr.label_list(allow_files = True, configurable = False, doc = "the Starlark layout lint's sources; none: the tree"),
        "starlark_python": attr.label(doc = "a standard-library interpreter the layout lint runs on (with `starlark_check`)"),
        "starlark_check": attr.label(allow_files = True, doc = "the layout lint's code for `starlark_python`"),
        "targets": attr.label_list(configurable = False, doc = "the repository's own targets the hermetic check reads beside the checks declared here"),
        "tree": attr.label(allow_files = True, configurable = False, doc = "the repository's tracked tree; none: `:tree`"),
        "version": attr.label(allow_single_file = True, doc = "the file the Bazel release check reads; none: `.bazelversion`"),
        "aggregates": attr.string_dict(configurable = False, doc = "the aggregates the repository keeps, each key (`//pkg:name`, or `<file>:<macro>`) with why (fsla_devtools.aggregates)"),
        "with_aggregates": attr.bool(configurable = False, doc = "declare the aggregates check"),
        "device_tags": attr.string_dict(configurable = False, doc = "the targets the device tags check lets reach a device though neither `manual` nor `gpu`, each label with why (fsla_devtools.device_tags)"),
        "hooks": attr.string(configurable = False, doc = "the label of the folder `core.hooksPath` names (`\"//:.githooks\"`); none declares no hook checks"),
        "rules_hook": attr.label(allow_single_file = True, doc = "the script the rules hook runs; none declares no check"),
        "skip": attr.string_list(configurable = False, doc = "suffixes of `CHECKS` the repository does not declare through this macro"),
    },
)
