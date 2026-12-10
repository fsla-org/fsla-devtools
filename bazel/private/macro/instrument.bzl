"""AN INSTRUMENT, as a symbolic macro."""

load("//bazel/private/build:device.bzl", "device_routing")
load("//bazel/private/build:instrument.bzl", "instrument_device_rule", "instrument_rule")
load(":common.bzl", "stated")

def _instrument_impl(name, visibility, needs, timeout_s, clock_mhz, affinity, **kwargs):
    if not needs:
        kwargs.pop("python_headers")
        instrument_rule(name = name, visibility = visibility, **kwargs)
        return
    instrument_device_rule(
        name = name,
        visibility = visibility,
        needs = needs,
        **(device_routing(name, needs, timeout_s, clock_mhz or None, affinity = affinity or None) | stated(kwargs))
    )

instrument = macro(
    doc = """AN INSTRUMENT: a tool's JSON over the files it reads. One on the device declares its `needs` (gpu.bzl's `NEEDS`)
    and states its `timeout_s`, and is routed as a device test is (device.bzl), its output keyed on the platform it ran
    on; a machine none of whose platforms serves them refuses it by name. Under `gpu_clock_lock`, `clock_mhz` is the clock
    level its worker locks (none: the card's default lock), as a device session's; `affinity` the key of the device
    actions that share a box (device.bzl's `device_routing`).""",
    implementation = _instrument_impl,
    inherit_attrs = instrument_device_rule,
    attrs = {
        "needs": attr.string_list(configurable = False, doc = "what the tool needs of its platform (gpu.bzl's `NEEDS`); none is a host instrument"),
        "timeout_s": attr.int(default = 1800, configurable = False, doc = "a device instrument's stated timeout, seconds"),
        "clock_mhz": attr.int(configurable = False, doc = "the clock level its worker locks, MHz; 0 the card's default"),
        "affinity": attr.string(configurable = False, doc = "the key of the device actions that share a box"),
    },
)
