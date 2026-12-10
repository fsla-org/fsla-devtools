"""THE STARLARK LAYOUT LINT, as a symbolic macro."""

load("//bazel/private/build:layout.bzl", "starlark_layout_test_rule")

def _starlark_layout_test_impl(name, visibility, srcs, **kwargs):
    starlark_layout_test_rule(name = name, visibility = visibility, srcs = srcs or ["//:tree"], module = native.module_name(), **kwargs)

starlark_layout_test = macro(
    doc = """THE STARLARK LAYOUT LINT of a workspace: the `.bzl` files of `srcs` (its tracked tree, `//:tree` by default) against the
    standard layout. It runs on `venv`, or on `python` with `check` (a workspace with no environment of this module's).""",
    implementation = _starlark_layout_test_impl,
    inherit_attrs = starlark_layout_test_rule,
    attrs = {"module": None},
)
