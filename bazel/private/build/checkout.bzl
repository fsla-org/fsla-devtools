"""THE CHECKS OF THE COMMIT, run in the checkout, never cached: a command (`checkout_test`), the doc references
(`docrefs_test`), the declarations (`declarations_test`), the rules (`rules_test`) and the aggregates (`aggregates_test`).
"""

load("@bazel_skylib//lib:shell.bzl", "shell")
load(":common.bzl", "VENV_ATTR", "environment", "venv_line")

#: a check of the checkout runs here and is a lint (docs/guides/gate.md#the-tags); the cheap ones run at every commit
_LINT = ["external", "local", "lint"]
_COMMIT = _LINT + ["commit"]

def _tags(fixed, kwargs):
    """`fixed` and the call's own tags, once each."""
    return fixed + [t for t in kwargs.pop("tags", []) if t not in fixed]

_CHECKOUT_TEST = """\
#!/bin/bash
# a check of the commit, run in the checkout it is made from (fsla_devtools' checkout_test): never cached; the
# machine's dev config is the one the front door linked into the checkout (its `.bazel/dev-config`)
set -euo pipefail
{venv}{resolve}cd "$(dirname "$(readlink -f "$TEST_SRCDIR/_main/MODULE.bazel")")"
export PATH="$venv/bin:/usr/bin:/bin" RUFF_NO_CACHE=true FSLA_DEV_CONFIG="$PWD/.bazel/dev-config"
exec {cmd} "$@"
"""

def _checkout_test_impl(ctx):
    resolve, words = [], [shell.quote(w) for w in ctx.attr.cmd]
    tools = []
    for i, (target, flag) in enumerate(ctx.attr.tools.items()):
        found = target[DefaultInfo].files.to_list()
        if len(found) != 1:
            fail("%s: %s names %d files, not one" % (ctx.label, target.label, len(found)))
        tools += found
        resolve.append('tool%d="$(readlink -f "$TEST_SRCDIR/_main/%s")"\n' % (i, found[0].short_path))
        words += [flag, '"$tool%d"' % i]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = environment(ctx)
    ctx.actions.write(script, _CHECKOUT_TEST.format(resolve = "".join(resolve), venv = venv_line(env),
                                                    cmd = " ".join(words)), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = [ctx.file.anchor] + tools).merge(env.runfiles))]

_checkout_test = rule(
    implementation = _checkout_test_impl,
    test = True,
    attrs = {
        "cmd": attr.string_list(mandatory = True, doc = "the check's command, run from the checkout's root"),
        "tools": attr.label_keyed_string_dict(allow_files = True, doc = "graph outputs it reads, each by the flag that names its path"),
        "anchor": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's MODULE.bazel"),
        "venv": VENV_ATTR,
    },
)

_DOCREFS_TEST = """\
#!/bin/bash
# the doc references (fsla_devtools' docrefs_test): fsla_devtools.docrefs on the repository's interpreter, in the
# checkout it is made from, under the repository's configuration; never cached. `bazel run` of it takes a command after
# `--` (pending, accept, prune, init, move)
set -euo pipefail
python="$TEST_SRCDIR/_main/{python}"
tool="$(readlink -f "$TEST_SRCDIR/_main/{tool}")"
{data}cd "$(dirname "$(readlink -f "$TEST_SRCDIR/_main/{anchor}")")"
exec "$python" -B "$tool" {flags} "$@"
"""

def _docrefs_test_impl(ctx):
    runtime = ctx.attr.python[DefaultInfo]
    python = runtime.files_to_run.executable
    if python == None:
        found = runtime.files.to_list()
        if len(found) != 1:
            fail("%s: python names %d files, not one interpreter" % (ctx.label, len(found)))
        python = found[0]
    flags = ["--label", "//%s:%s" % (ctx.label.package, ctx.label.name)]
    for name, directory in ctx.attr.packages.items():
        flags += ["--package", "%s=%s" % (name, directory)]
    for docs, sources in ctx.attr.mirrors.items():
        flags += ["--mirror", "%s=%s" % (docs, sources)]
    for docs in ctx.attr.complete:
        flags += ["--complete", docs]
    for doc in ctx.attr.exclude:
        flags += ["--exclude", doc]
    words = [shell.quote(f) for f in flags]
    data = ""
    if ctx.attr.data:
        data = 'data="$(readlink -f "$TEST_SRCDIR/_main/%s")"\n' % ctx.file.data.short_path
        words += ["--data", '"$data"']
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _DOCREFS_TEST.format(python = python.short_path, tool = ctx.file.tool.short_path,
                                                   anchor = ctx.file.anchor.short_path, data = data,
                                                   flags = " ".join(words)), is_executable = True)
    files = [ctx.file.anchor, ctx.file.tool, python] + ctx.files.data
    runfiles = ctx.runfiles(files = files).merge(runtime.default_runfiles)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_docrefs_test = rule(
    implementation = _docrefs_test_impl,
    test = True,
    attrs = {
        "packages": attr.string_dict(doc = "the package roots a dotted name in code font resolves under: each name -> " +
                                           "the directory it imports from (\"\" for the root)"),
        "mirrors": attr.string_dict(doc = "the mirror rules, in order: a doc under the key's prefix mirrors the source " +
                                          "at the value's prefix and the doc's stem"),
        "complete": attr.string_list(doc = "mirror rules (their doc prefixes) whose C++ sources each have a page, and whose pages " +
                                           "name only identifiers the tree carries"),
        "exclude": attr.string_list(doc = "docs never read: a ledger whose rows describe the tree at their commit"),
        "data": attr.label(allow_single_file = True, doc = "the pinned data's root file (a data repository's " +
                                                           "`:root`): `data:` citations resolve in its directory"),
        "python": attr.label(mandatory = True, allow_files = True, doc = "the interpreter: an environment's " +
                                                                         "`:python`, or an executable that runs one"),
        "anchor": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's MODULE.bazel"),
        "tool": attr.label(mandatory = True, allow_single_file = True, doc = "the tool: the environment extension's " +
                                                                           "`docrefs` repository's `:docrefs.py`"),
    },
)

_DECLARATIONS_TEST = """\
#!/bin/bash
# the declarations (fsla_devtools' declarations_test): fsla_devtools.mirror --check on the repository's interpreter, in
# the checkout it is made from: every tracked path is under a `ships` entry of `.github/declarations.json`; never cached
set -euo pipefail
python="$TEST_SRCDIR/_main/{python}"
tool="$(readlink -f "$TEST_SRCDIR/_main/{tool}")"
cd "$(dirname "$(readlink -f "$TEST_SRCDIR/_main/{anchor}")")"
exec "$python" -B "$tool" --check "$@"
"""

def _declarations_test_impl(ctx):
    runtime = ctx.attr.python[DefaultInfo]
    python = runtime.files_to_run.executable
    if python == None:
        found = runtime.files.to_list()
        if len(found) != 1:
            fail("%s: python names %d files, not one interpreter" % (ctx.label, len(found)))
        python = found[0]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _DECLARATIONS_TEST.format(python = python.short_path, tool = ctx.file.tool.short_path,
                                                        anchor = ctx.file.anchor.short_path), is_executable = True)
    runfiles = ctx.runfiles(files = [ctx.file.anchor, ctx.file.tool, python]).merge(runtime.default_runfiles)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_declarations_test = rule(
    implementation = _declarations_test_impl,
    test = True,
    attrs = {
        "python": attr.label(mandatory = True, allow_files = True, doc = "the interpreter: an environment's " +
                                                                         "`:python`, or an executable that runs one"),
        "anchor": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's MODULE.bazel"),
        "tool": attr.label(mandatory = True, allow_single_file = True, doc = "the tool: the environment extension's " +
                                                                           "`declarations` repository's `:mirror.py`"),
    },
)

_RULES_TEST = """\
#!/bin/bash
# a check of the checkout's tracked files on the repository's interpreter, in the checkout it is made from, the `rules`
# repository's copy of the code (fsla_devtools' rules_test: every rule and spec in form, in its folder, its id its own, its
# guide held and each of its globs matching a tracked file; aggregates_test: no target groups tests); never cached
set -euo pipefail
python="$TEST_SRCDIR/_main/{python}"
code="$(dirname "$(dirname "$(readlink -f "$TEST_SRCDIR/_main/{init}")")")"
cd "$(dirname "$(readlink -f "$TEST_SRCDIR/_main/{anchor}")")"
PYTHONPATH="$code" exec "$python" -B -m {module} {args} "$@"
"""

def _rules_test_impl(ctx):
    runtime = ctx.attr.python[DefaultInfo]
    python = runtime.files_to_run.executable
    if python == None:
        found = runtime.files.to_list()
        if len(found) != 1:
            fail("%s: python names %d files, not one interpreter" % (ctx.label, len(found)))
        python = found[0]
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _RULES_TEST.format(python = python.short_path, init = ctx.file.init.short_path,
                                                 anchor = ctx.file.anchor.short_path, module = ctx.attr.module,
                                                 args = " ".join([shell.quote(a) for a in ctx.attr.args_])),
                      is_executable = True)
    runfiles = ctx.runfiles(files = [ctx.file.anchor, python] + ctx.files.code).merge(runtime.default_runfiles)
    return [DefaultInfo(executable = script, runfiles = runfiles)]

_rules_test = rule(
    implementation = _rules_test_impl,
    test = True,
    attrs = {
        "python": attr.label(mandatory = True, allow_files = True, doc = "the interpreter: an environment's " +
                                                                         "`:python`, or an executable that runs one"),
        "anchor": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's MODULE.bazel"),
        "code": attr.label(mandatory = True, doc = "the code: the environment extension's `rules` repository's `:check`"),
        "init": attr.label(mandatory = True, allow_single_file = True, doc = "the package's root file: the `rules` " +
                                                                              "repository's `fsla_devtools/__init__.py`"),
        "module": attr.string(default = "fsla_devtools.rules", doc = "the module run"),
        "args_": attr.string_list(default = ["check"], doc = "its arguments"),
    },
)

#: the rule, loadable by the macro that declares it (a macro inherits its rule's attributes, which needs the rule exported by a file the macro loads)
checkout_test_rule = _checkout_test
docrefs_test_rule = _docrefs_test
declarations_test_rule = _declarations_test
rules_test_rule = _rules_test
