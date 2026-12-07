"""THE LINT CHECKS A REPOSITORY DECLARES: a lint held to its baseline (`ratchet_test`), the graph-only gate over its
declaration (`graph_only_test`) and the Python's targets held to its imports (`py_targets_test`).
"""

load(":tool.bzl", "tool_run")
load(":tree.bzl", "tree_test")

def ratchet_test(name, lint, baseline, data, **kwargs):
    """A LINT HELD TO ITS BASELINE (fsla_devtools.ratchet): `:<name>` fails on a finding the baseline does not hold and on a
    baseline entry the lint no longer finds, and `bazel run :<name>_baseline -- --shrink|--init|--rekey OLD NEW|--follow`
    edits the baseline. `lint` is the lint's command (its words, run from the repository's root; a leading `python3` is the
    environment's interpreter), whose findings are `path:line: message` lines; `baseline` is the baseline's path from the
    root; `data` the tree the lint reads."""
    args = ["--baseline", baseline, "--lint", json.encode(lint), "--target", "//%s:%s_baseline" % (native.package_name(), name)]
    tree_test(
        name = name,
        cmd = ["python3", "-m", "fsla_devtools.ratchet"] + args,
        data = data,
        git = True,
        **kwargs
    )
    tool_run(
        name = name + "_baseline",
        module = "fsla_devtools.ratchet",
        args = args,
        venv = kwargs.get("venv"),
    )

def graph_only_test(name, declaration, data, **kwargs):
    """THE GRAPH-ONLY GATE (fsla_devtools.graph_only): no tracked code runs a toolchain, an install, a pytest or a
    hand-made temporary directory, but the sites the repository's `declaration` (a path from the root, fsla_devtools.graph_policy's
    form) lists, which the editor hook reads for its redirects."""
    tree_test(
        name = name,
        cmd = ["python3", "-m", "fsla_devtools.graph_only", "--declaration", declaration],
        data = data,
        git = True,
        **kwargs
    )

def py_targets_test(name, package, load_from, doc, data, files = {}, write = None, **kwargs):
    """THE PYTHON'S TARGETS FOLLOW ITS IMPORTS (fsla_devtools.py_targets): each BUILD file of `package` is what the generator
    writes from the modules' imports. `load_from` is the label the BUILD files load `tree_part` from, `doc` the anchor their
    docstring cites, `files` a module's file to the files it reads beside its imports, `data` the package's tracked files; with
    `write`, `bazel run :<write>` writes the BUILD files."""
    args = ["--package", package, "--data", json.encode(files), "--load", load_from, "--doc", doc]
    tree_test(
        name = name,
        cmd = ["python3", "-m", "fsla_devtools.py_targets"] + args + ["--check"],
        data = data,
        git = True,
        **kwargs
    )
    if write:
        tool_run(name = write, module = "fsla_devtools.py_targets", args = args, venv = kwargs.get("venv"))
