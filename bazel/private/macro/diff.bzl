"""A DIFF VERDICT, as a symbolic macro."""

load("//bazel/private/build:device.bzl", "device_routing")
load("//bazel/private/build:diff.bzl", "diff_verdict_device_rule", "diff_verdict_rule")
load(":common.bzl", "stated")

def _diff_verdict_impl(name, visibility, needs, timeout_s, **kwargs):
    if not needs:
        diff_verdict_rule(name = name, visibility = visibility, **kwargs)
        return
    diff_verdict_device_rule(name = name, visibility = visibility, needs = needs,
                             **(device_routing(name, needs, timeout_s) | stated(kwargs)))

diff_verdict = macro(
    doc = """A diff verdict; `params` JSON text. A verdict over a side on the device declares its `needs` (gpu.bzl's `NEEDS`)
    and states its `timeout_s`, and is routed as a device test is (device.bzl); a machine none of whose platforms serves
    them refuses it by name.""",
    implementation = _diff_verdict_impl,
    inherit_attrs = diff_verdict_device_rule,
    attrs = {
        "needs": attr.string_list(configurable = False, doc = "what the verdict needs of its platform (gpu.bzl's `NEEDS`)"),
        "timeout_s": attr.int(default = 1800, configurable = False, doc = "a device verdict's stated timeout, seconds"),
    },
)
