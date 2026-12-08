"""THE `rules` TAG'S REPOSITORY: the rules and specifications' code (`fsla_devtools.rules`: the form, the check, the hook
and the shared rules' files), the dispatcher module the hook reads a call's paths with (`fsla_devtools.hooks.dispatcher`)
and the aggregates check (`fsla_devtools.aggregates`), standard library only, copied as the packages they are, for a
workspace with no environment of this module's.
"""

#: every file under `directory` that is part of the package: Python and the shared rules' Markdown, never a cache
def _files(directory, prefix):
    found, pending = [], [(directory, prefix)]
    for _ in range(4):
        later = []
        for folder, name in pending:
            for entry in folder.readdir():
                if entry.basename == "__pycache__":
                    continue
                if entry.is_dir:
                    later.append((entry, name + "/" + entry.basename))
                elif entry.basename.endswith((".py", ".md")):
                    found.append((entry, name + "/" + entry.basename))
        pending = later
    return found

def _rules_impl(rctx):
    source = rctx.path(Label("//fsla_devtools/rules:__init__.py")).dirname
    rctx.watch_tree(source)
    rctx.file("fsla_devtools/__init__.py", "")
    for entry, name in _files(source, "fsla_devtools/rules"):
        rctx.file(name, rctx.read(entry))
    rctx.file("fsla_devtools/hooks/__init__.py", rctx.read(rctx.attr._hooks_init))
    rctx.file("fsla_devtools/hooks/dispatcher.py", rctx.read(rctx.attr._dispatcher))
    rctx.file("fsla_devtools/aggregates.py", rctx.read(rctx.attr._aggregates))
    rctx.file("BUILD.bazel", 'filegroup(name = "check", srcs = glob(["fsla_devtools/**"]), visibility = ["//visibility:public"])\n' +
                             'exports_files(["fsla_devtools/__init__.py"], visibility = ["//visibility:public"])\n')

rules_repo = repository_rule(
    implementation = _rules_impl,
    attrs = {
        "_hooks_init": attr.label(default = "//fsla_devtools/hooks:__init__.py"),
        "_dispatcher": attr.label(default = "//fsla_devtools/hooks:dispatcher.py"),
        "_aggregates": attr.label(default = "//fsla_devtools:aggregates.py"),
    },
    doc = "The rules check's code (`@<name>//:check`, `fsla_devtools.rules`), the shared rules and the aggregates check, " +
          "which a `rules_test` and an `aggregates_test` run.",
)
