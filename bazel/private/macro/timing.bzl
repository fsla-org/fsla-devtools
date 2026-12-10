"""A TIMING ENTRY AND A DIFF SIDE, as symbolic macros: each is one executor over cells in a bundle."""

load("//bazel/private/build:timing.bzl", "timing_entry_rule")

def _timing_entry_impl(name, visibility, **kwargs):
    timing_entry_rule(name = name, visibility = visibility, **kwargs)

timing_entry = macro(
    doc = "A timing entry (`kind = \"clock\"`: the clock reader); `params` the executor's parameters as JSON text.",
    implementation = _timing_entry_impl,
    inherit_attrs = timing_entry_rule,
)

def _diff_side_impl(name, visibility, **kwargs):
    timing_entry_rule(name = name, visibility = visibility, kind = "side", **kwargs)

diff_side = macro(
    doc = """A DIFF SIDE: an executor over cells in a bundle, returning `{name: tensor}` a cell; `device` for a side on the
    device. A `diff_verdict` compares two.""",
    implementation = _diff_side_impl,
    inherit_attrs = timing_entry_rule,
    attrs = {"kind": None},
)
