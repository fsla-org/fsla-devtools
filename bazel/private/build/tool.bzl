"""A TREE TOOL as a test (`tool_test`, on the environment's interpreter, standard library only) or as a run target
(`tool_run`).
"""

load("//bazel/private/python:interpreter.bzl", "PythonStdlibInfo")
load("@bazel_skylib//lib:shell.bzl", "shell")
load(":common.bzl", "VENV_ATTR", "environment", "venv_line")

_TOOL_TEST = """\
#!/bin/bash
# a tree tool as a test (fsla_devtools' tool_test): run on the environment's base interpreter, standard library only,
# with its arguments' paths in the runfiles
set -euo pipefail
exec {python} {tool} {args}
"""

def _tool_test_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    args = [ctx.expand_location(a, ctx.attr.data) for a in ctx.attr.args_]
    ctx.actions.write(script, _TOOL_TEST.format(
        python = shell.quote(ctx.file.python.short_path),
        tool = shell.quote(ctx.file.tool.short_path),
        args = " ".join(args),
    ), is_executable = True)
    #: the interpreter's files beside its binary (`interpreter`'s), so the test has them wherever it runs
    runfiles = ctx.runfiles(files = ctx.files.data + [ctx.file.tool, ctx.file.python],
                            transitive_files = ctx.attr.python[PythonStdlibInfo].files)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

tool_test = rule(
    implementation = _tool_test_impl,
    test = True,
    attrs = {
        "tool": attr.label(mandatory = True, allow_single_file = [".py"], doc = "the tree's tool, standard library only"),
        "args_": attr.string_list(doc = "its arguments, `$(rootpath ...)` and `$(rootpaths ...)` of `data` expanded"),
        "data": attr.label_list(allow_files = True, doc = "what its arguments name"),
        "python": attr.label(mandatory = True, allow_single_file = True, cfg = "exec", providers = [PythonStdlibInfo],
                             doc = "the environment's interpreter (its `:python`, an `interpreter`)"),
    },
    doc = "A check that is one run of a tree tool over files the graph names.",
)

_TOOL_RUN = """\
#!/bin/bash
# a tree tool as a run target (fsla_devtools' tool_run): in the checkout, on the graph's environment's interpreter{note}
set -euo pipefail
checkout="${{BUILD_WORKSPACE_DIRECTORY:?run through bazel run}}"
{venv}{resolve}{path}cd "$checkout"
exec "$venv/bin/python" {what} {args}"$@"
"""

def _tool_run_impl(ctx):
    if ctx.attr.tool and ctx.attr.module:
        fail("%s: a tool run names its script (`tool`) or its module (`module`), not both; neither runs the interpreter on the run's arguments" % ctx.label)
    what = shell.quote(ctx.attr.tool) if ctx.attr.tool else "-m " + shell.quote(ctx.attr.module) if ctx.attr.module else ""
    words = [shell.quote(w) for w in ctx.attr.args_]
    if ctx.attr.checkout:
        words += ["--checkout", '"$checkout"']
    if ctx.attr.env:
        words += ["--env", '"$venv"']
    resolve, files = [], []
    for i, (target, flag) in enumerate(ctx.attr.tools.items()):
        found = target[DefaultInfo].files.to_list()
        if len(found) != 1:
            fail("%s: %s names %d files, not one" % (ctx.label, target.label, len(found)))
        files += found
        #: the tool by its resolved path: the runfiles' links do not outlive the run
        resolve.append('tool%d="$(readlink -f %s)"\n' % (i, shell.quote(found[0].short_path)))
        words += [flag, '"$tool%d"' % i]
    path = ""
    if ctx.attr.path or ctx.attr.pythonpath:
        #: the checkout importable, then each other repository's tree: its runfiles directory joined with the path named
        extra = "".join([":$(cd ../%s && pwd)/%s" % (shell.quote(t.label.repo_name), p) for t, p in sorted(
            ctx.attr.pythonpath.items(), key = lambda item: str(item[0].label))])
        path = 'export PYTHONPATH="$checkout%s"\n' % extra
        files += [f for t in ctx.attr.pythonpath for f in t.files.to_list()]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = environment(ctx)
    ctx.actions.write(script, _TOOL_RUN.format(note = "", venv = venv_line(env), resolve = "".join(resolve), path = path,
                                               what = what, args = "".join([w + " " for w in words])), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = files).merge(env.runfiles))]

tool_run = rule(
    implementation = _tool_run_impl,
    executable = True,
    attrs = {
        "tool": attr.string(doc = "the tool's script, from the checkout's root (`tools/lab.py`)"),
        "module": attr.string(doc = "or the module it runs (`fsla_devtools.results`); neither runs the interpreter itself"),
        "args_": attr.string_list(doc = "the tool's fixed arguments, before the run's own"),
        "checkout": attr.bool(doc = "hand the tool the checkout (`--checkout`, `$BUILD_WORKSPACE_DIRECTORY`)"),
        "env": attr.bool(doc = "hand the tool the graph's environment, its directory in the runfiles (`--env`)"),
        "tools": attr.label_keyed_string_dict(allow_files = True, doc = "each tool of the graph and the flag that names its resolved path"),
        "path": attr.bool(doc = "the checkout on `PYTHONPATH`, for a script that imports the tree"),
        "pythonpath": attr.label_keyed_string_dict(allow_files = True, doc = "other repositories' trees the run imports from: " +
                                                                           "each label's files, and its repository's runfiles directory joined with the path it names, on " +
                                                                           "`PYTHONPATH` after the checkout"),
        "venv": VENV_ATTR,
    },
    doc = "A tree tool run by `bazel run` in the checkout on the graph's environment's interpreter: its arguments " +
          "follow `--`.",
)
