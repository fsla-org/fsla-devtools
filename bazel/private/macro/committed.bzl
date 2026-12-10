"""A COMMITTED FILE THE GRAPH WRITES, as a symbolic macro: a test that holds the committed file to the graph's output and
the run target that writes it."""

load("//bazel/private/build:committed.bzl", "committed_update_rule")
load("//bazel/private/build:tool.bzl", "tool_test")

def _committed_file_impl(name, visibility, committed, generated, python):
    committed_update_rule(
        name = name + "_update",
        visibility = visibility,
        generated = generated,
        path = (committed.package + "/" if committed.package else "") + committed.name,
    )
    tool_test(
        name = name,
        visibility = visibility,
        size = "small",
        args_ = [
            "--committed",
            "$(rootpath %s)" % committed,
            "--graph",
            "$(rootpath %s)" % generated,
            "--update",
            "//%s:%s_update" % (native.package_name(), name),
        ],
        data = [committed, generated],
        python = python,
        tool = Label("//fsla_devtools/checks:committed_file.py"),
        tags = ["lint"],
    )

committed_file = macro(
    doc = """A COMMITTED FILE THE GRAPH WRITES: `bazel run :<name>_update` writes the committed file `committed` (a file in the
    checkout) from `generated` (the target of the graph's action whose one output is what the file holds), and the test
    `:<name>` (on `python`, the environment's interpreter) fails when the committed file differs from that output: a check of
    source text, tagged `lint` (docs/guides/gate.md#the-tags).""",
    implementation = _committed_file_impl,
    attrs = {
        "committed": attr.label(mandatory = True, configurable = False, allow_single_file = True, doc = "the committed file, in the checkout"),
        "generated": attr.label(mandatory = True, configurable = False, doc = "the target whose one file is what the committed file holds"),
        "python": attr.label(mandatory = True, allow_single_file = True, doc = "the environment's interpreter"),
    },
)
