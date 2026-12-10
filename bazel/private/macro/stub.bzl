"""A WORKSPACE'S FRONT DOOR STUB CHECK, as a symbolic macro."""

load("//bazel/private/build:stub.bzl", "copy_test")

def _stub_test_impl(name, visibility, stub, canonical, **kwargs):
    copy_test(name = name, visibility = visibility, copy = stub, canonical = canonical, **kwargs)

stub_test = macro(
    doc = "A workspace's front door stub is byte-identical to the pinned fsla-devtools' `bazel/bazel`. Each repository keeps its own copy.",
    implementation = _stub_test_impl,
    inherit_attrs = copy_test,
    attrs = {
        "stub": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's own copy"),
        "canonical": attr.label(default = Label("//bazel:bazel"), allow_single_file = True),
        "copy": None,
    },
)
