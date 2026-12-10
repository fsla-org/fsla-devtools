"""THE CHECKS OF THE COMMIT, run in the checkout, never cached, as symbolic macros: a command (`checkout_test`), the doc
references (`docrefs_test`), the declarations (`declarations_test`), the rules (`rules_test`) and the aggregates
(`aggregates_test`). Each is its rule with the tags the vocabulary gives it (docs/guides/gate.md#the-tags)."""

load("//bazel/private/build:checkout.bzl", "checkout_test_rule", "declarations_test_rule", "docrefs_test_rule", "rules_test_rule")
load(":common.bzl", "tagged")

#: a check of the checkout runs here and is a lint; the cheap ones run at every commit
_LINT = ["external", "local", "lint"]
_COMMIT = _LINT + ["commit"]

def _checkout_test_impl(name, visibility, tags, **kwargs):
    checkout_test_rule(name = name, visibility = visibility, tags = tagged(["external", "local"], tags), **kwargs)

checkout_test = macro(
    doc = """A check of the commit rather than of a tree -- what git knows (HEAD, the index, pinned commits): run in the
    checkout, outside the sandbox, never cached, since its input is the repository's state and not a file set.""",
    implementation = _checkout_test_impl,
    inherit_attrs = checkout_test_rule,
)

def _docrefs_test_impl(name, visibility, tags, **kwargs):
    docrefs_test_rule(name = name, visibility = visibility, tags = tagged(_LINT, tags), **kwargs)

docrefs_test = macro(
    doc = """THE DOC REFERENCES of a repository (`fsla_devtools.docrefs`): every citation its docs make of its tree pinned to
    the content it was read against, in each doc's lock beside it (`<doc>.refs`). A check of the checkout -- its tracked files and their
    history -- so it runs there, outside the sandbox, never cached; `bazel run` of it takes the tool's commands.""",
    implementation = _docrefs_test_impl,
    inherit_attrs = docrefs_test_rule,
)

def _declarations_test_impl(name, visibility, tags, **kwargs):
    declarations_test_rule(name = name, visibility = visibility, tags = tagged(_COMMIT, tags), **kwargs)

declarations_test = macro(
    doc = """THE DECLARATIONS of a repository (`fsla_devtools.mirror --check`): every tracked path under a `ships` entry of its
    `.github/declarations.json`, checked in the checkout, outside the sandbox, never cached.""",
    implementation = _declarations_test_impl,
    inherit_attrs = declarations_test_rule,
)

def _rules_test_impl(name, visibility, tags, **kwargs):
    rules_test_rule(name = name, visibility = visibility, tags = tagged(_COMMIT, tags), **kwargs)

rules_test = macro(
    doc = """THE RULES AND SPECIFICATIONS of a repository (`fsla_devtools.rules check`): every one in form, in its kind's folder,
    its id its own, its guide held, and each glob of its own matching a tracked file, checked in the checkout, outside the
    sandbox, never cached.""",
    implementation = _rules_test_impl,
    inherit_attrs = rules_test_rule,
)

def _aggregates_test_impl(name, visibility, tags, allow, **kwargs):
    rules_test_rule(
        name = name,
        visibility = visibility,
        tags = tagged(_COMMIT, tags),
        module = "fsla_devtools.aggregates",
        args_ = ["--allow", json.encode(allow)],
        **kwargs
    )

aggregates_test = macro(
    doc = """THE AGGREGATES CHECK of a workspace with no environment of this module's (`fsla_devtools.aggregates`; a workspace with
    one declares it through `repo_checks`' `aggregates`): no `test_suite` and no filegroup of tests but those `allow` names,
    each with why.""",
    implementation = _aggregates_test_impl,
    inherit_attrs = rules_test_rule,
    attrs = {
        "allow": attr.string_dict(configurable = False, doc = "each aggregate the repository keeps (`//pkg:name`, or `<file>:<macro>`) with why"),
        "module": None,
        "args_": None,
    },
)
