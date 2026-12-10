"""A CHECK OVER THE TREE'S TRACKED FILES (`tree_test`), the stray-file check (`stray_files_test`) and a package's part of
the tree (`tree_part`).
"""

load("@bazel_skylib//lib:shell.bzl", "shell")
load(":common.bzl", "REPOS_DOC", "VENV_ATTR", "environment", "repo_exports", "venv_line")
load(":gpu.bzl", "BACKEND", "backend", "device_environment", "needs_compatibility", "needs_constraints")
load(":tier.bzl", "DEVICE_TAG", "GPU")

_TREE_TEST = """\
#!/bin/bash
# a check over the tree's tracked files (fsla_devtools' tree_test): the runfiles copied into a real tree first, so a
# tool that resolves a path -- the runfiles are links into the checkout -- reads the check's inputs and nothing else
set -euo pipefail
{venv}tree="$TEST_TMPDIR/tree"
cp -rL "$TEST_SRCDIR/_main" "$tree"
rm -f "$tree/$TEST_BINARY"
cd "$tree"
#: no machine reaches a check over files: no test is handed a dev config, so its reads are the defaults; a device check's
#: is its platform's backend's (a file of the runfiles) and its environment
export PATH="$venv/bin:/usr/bin:/bin" RUFF_NO_CACHE=true
{device}{repos}{git}exec {cmd}
"""

#: the copy as a git index of exactly its files: a check that asks git for the tracked files gets the check's inputs. The
#: variables that name a repository (git's own list) are dropped first: a commit hook hands the checks the index of the commit
#: (`GIT_INDEX_FILE`, the commit hook's partial commits), and `git add -A` under it would lock and write THAT index, not the
#: copy's (`<gitdir>/index.lock.lock`, which the check cannot create)
_TREE_GIT = "unset $(git rev-parse --local-env-vars)\ngit init -q && git add -A\n"

def _tree_test_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    repos, files = repo_exports(ctx)
    env = environment(ctx)
    device = hasattr(ctx.attr, "needs")
    own = []
    body = _TREE_TEST.format(venv = venv_line(env), git = _TREE_GIT if ctx.attr.git else "", repos = repos,
                             device = device_environment(ctx, own) if device else "",
                             cmd = " ".join([shell.quote(w) for w in ctx.attr.cmd]))
    ctx.actions.write(script, body, is_executable = True)
    out = [DefaultInfo(executable = script, runfiles = ctx.runfiles(transitive_files = depset(ctx.files.data + own, transitive = files)).merge(env.runfiles))]
    if device:
        out.append(testing.ExecutionInfo(backend(ctx).requirements, exec_group = "test"))
    return out

_TREE_ATTRS = {
    "cmd": attr.string_list(mandatory = True, doc = "the check's command, run from the copy's root"),
    "data": attr.label_list(allow_files = True, doc = "the files it reads: the tree, or the part of it the check reads"),
    "git": attr.bool(default = False, doc = "the copy a git index of its files, for a check that asks git what is tracked"),
    "repos": attr.label_keyed_string_dict(allow_files = True, doc = REPOS_DOC),
    "venv": VENV_ATTR,
}

_tree_test = rule(
    implementation = _tree_test_impl,
    test = True,
    attrs = _TREE_ATTRS,
    doc = "A check over the tree's tracked files, the environment's tools on PATH: one test, cached on what it reads.",
)

#: A CHECK ON A DEVICE: routed by its needs as a device tier is, its action run in its `test` exec group as its platform's
#: backend says, reading that backend's dev config and environment (an input, the driver's libraries here)
_device_tree_test = rule(
    implementation = _tree_test_impl,
    test = True,
    attrs = _TREE_ATTRS | {"needs": attr.string_list(doc = "what the check needs of its platform (gpu.bzl's `NEEDS`)")},
    exec_groups = {"test": exec_group(toolchains = [BACKEND])},
    doc = "A check over the tree's tracked files that runs on a device: routed by its needs, in the sandbox on this " +
          "machine's platform or on an executor's.",
)

#: the rule, loadable by the macro that declares it (a macro inherits its rule's attributes, which needs the rule exported by a file the macro loads)
tree_test_rule = _tree_test
device_tree_test_rule = _device_tree_test
