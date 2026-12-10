"""THE HERMETIC CHECK, as symbolic macros: a workspace's (`hermetic_test`) and a package's tests' (`package_hermetic_test`, a
finalizer)."""

load("//bazel/private/build:hermetic.bzl", "hermetic_test_rule")
load(":common.bzl", "tagged")

def _hermetic_test_impl(name, visibility, tree, **kwargs):
    hermetic_test_rule(
        name = name,
        visibility = visibility,
        lock = "//:MODULE.bazel.lock",
        bazelrc = "//:.bazelrc",
        sources = [tree or "//:tree", Label("//bazel:starlark")],
        **kwargs
    )

hermetic_test = macro(
    doc = """THE HERMETIC CHECK of a workspace: its gate's `targets` read whole, its lockfile, `.bazelrc`, `tree` (its tracked
    files, `//:tree` by default: their `.bzl` are scanned) and this module's own repository rules, against the default
    allowlist and the workspace's `allowlist`; `cc` for a workspace that compiles C++. It runs on `venv` (an environment
    carrying this module's package), or on `python` with `check` (a workspace with no environment of this module's).""",
    implementation = _hermetic_test_impl,
    inherit_attrs = hermetic_test_rule,
    attrs = {
        "tree": attr.label(allow_files = True, configurable = False, doc = "the workspace's tracked tree, whose `.bzl` files are read"),
        "lock": None,
        "bazelrc": None,
        "sources": None,
    },
)

def _package_hermetic_test_impl(name, visibility, tags, size, **kwargs):
    #: a test is a rule whose kind ends in `_test` (Bazel's own requirement); another hermetic check is no target of this one
    tests = sorted([":" + rule for rule, attrs in native.existing_rules().items()
                    if attrs["kind"].endswith("_test") and attrs["kind"] != "_hermetic_test" and rule != name])
    if not tests:
        fail("%s: the package has made no test" % name)
    #: the allowlist's `runs` name the repository's run targets, which its own check reads; a check of the graph, a `lint`
    hermetic_test(name = name, visibility = visibility, targets = tests, runs = False, tags = tagged(tags, ["lint"]),
                  size = size or "small", **kwargs)

package_hermetic_test = macro(
    doc = """THE HERMETIC CHECK OF A PACKAGE'S TESTS: `hermetic_test` over every test the package has made, a finalizer (it
    runs after the package's BUILD file, so it reads every test the file made, and a test the package gains is read with no
    list to keep); its other attributes are `hermetic_test`'s. A repository's `targets` name no test of such a package.""",
    implementation = _package_hermetic_test_impl,
    inherit_attrs = hermetic_test,
    finalizer = True,
    attrs = {"targets": None, "runs": None},
)
