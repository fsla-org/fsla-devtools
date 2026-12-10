"""THE LINT CHECKS A REPOSITORY DECLARES, as symbolic macros: a lint held to its baseline (`ratchet_test`), the graph-only
gate over its declaration (`graph_only_test`) and the Python's targets held to its imports (`py_targets_test`)."""

load("//bazel/private/build:tool.bzl", "tool_run")
load(":tree.bzl", "tree_test")

def _ratchet_test_impl(name, visibility, lint, baseline, data, venv, **kwargs):
    args = ["--baseline", baseline, "--lint", json.encode(lint), "--target", "//%s:%s_baseline" % (native.package_name(), name)]
    tree_test(
        name = name,
        visibility = visibility,
        cmd = ["python3", "-m", "fsla_devtools.ratchet"] + args,
        data = data,
        git = True,
        venv = venv,
        **kwargs
    )
    tool_run(name = name + "_baseline", visibility = visibility, module = "fsla_devtools.ratchet", args_ = args, venv = venv)

ratchet_test = macro(
    doc = """A LINT HELD TO ITS BASELINE (fsla_devtools.ratchet): `<name>` fails on a finding the baseline does not hold and on a
    baseline entry the lint no longer finds, and `bazel run :<name>_baseline -- --shrink|--init|--rekey OLD NEW|--follow`
    edits the baseline. `lint` is the lint's command (its words, run from the repository's root; a leading `python3` is the
    environment's interpreter), whose findings are `path:line: message` lines; `baseline` is the baseline's path from the
    root; `data` the tree the lint reads.""",
    implementation = _ratchet_test_impl,
    inherit_attrs = tree_test,
    attrs = {
        "lint": attr.string_list(mandatory = True, configurable = False),
        "baseline": attr.string(mandatory = True, configurable = False),
        "data": attr.label_list(mandatory = True, allow_files = True),
        "cmd": None,
        "git": None,
    },
)

def _graph_only_test_impl(name, visibility, declaration, **kwargs):
    tree_test(
        name = name,
        visibility = visibility,
        cmd = ["python3", "-m", "fsla_devtools.graph_only", "--declaration", declaration],
        git = True,
        **kwargs
    )

graph_only_test = macro(
    doc = """THE GRAPH-ONLY GATE (fsla_devtools.graph_only): no tracked code runs a toolchain, an install, a pytest or a
    hand-made temporary directory, but the sites the repository's `declaration` (a path from the root, fsla_devtools.graph_policy's
    form) lists, which the editor hook reads for its redirects.""",
    implementation = _graph_only_test_impl,
    inherit_attrs = tree_test,
    attrs = {
        "declaration": attr.string(mandatory = True, configurable = False),
        "data": attr.label_list(mandatory = True, allow_files = True),
        "cmd": None,
        "git": None,
    },
)

def _py_targets_test_impl(name, visibility, package, load_from, doc, files, exports, tree, write, venv, **kwargs):
    args = ["--package", package, "--data", json.encode(files), "--load", load_from, "--doc", doc, "--exports", json.encode(exports), "--tree", tree]
    tree_test(
        name = name,
        visibility = visibility,
        cmd = ["python3", "-m", "fsla_devtools.py_targets"] + args + ["--check"],
        git = True,
        venv = venv,
        **kwargs
    )
    if write:
        tool_run(name = name + "." + write, visibility = visibility, module = "fsla_devtools.py_targets", args_ = args, venv = venv)

py_targets_test = macro(
    doc = """THE PYTHON'S TARGETS FOLLOW ITS IMPORTS (fsla_devtools.py_targets): each BUILD file of `package` is what the generator
    writes from the modules' imports. `load_from` is the label the BUILD files load `tree_part` from, `doc` the anchor their
    docstring cites, `files` a module's file to the files it reads beside its imports, `tree` the label they load `TRACKED` from (the workspace's own tree repository), `exports` the directories whose targets
    are the package's declared exports (public; every other directory's are visible to the repository's own subpackages
    alone), `data` the package's tracked files; the BUILD files take their part of the tree from `TRACKED`; with `write`, `bazel run :<name>.<write>` writes the BUILD files.""",
    implementation = _py_targets_test_impl,
    inherit_attrs = tree_test,
    attrs = {
        "package": attr.string(mandatory = True, configurable = False),
        "load_from": attr.string(mandatory = True, configurable = False),
        "doc": attr.string(mandatory = True, configurable = False),
        "files": attr.string_list_dict(configurable = False),
        "tree": attr.string(default = "@devtools_tree//:tree.bzl", configurable = False, doc = "the label the BUILD files load `TRACKED` from: the workspace's own tree repository's `tree.bzl`"),
        "exports": attr.string_list(configurable = False, doc = "the directories (from the root) whose targets are declared exports"),
        "write": attr.string(configurable = False, doc = "the name (a suffix of `<name>.`) of the run target that writes the BUILD files"),
        "data": attr.label_list(mandatory = True, allow_files = True),
        "cmd": None,
        "git": None,
    },
)
