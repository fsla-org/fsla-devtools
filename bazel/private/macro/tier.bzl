"""THE PYTEST TIERS AND DEVICE LANES, as symbolic macros: a CPU tier (`pytest_tier`), a device tier or lane (a tier or lane
that declares its `needs`), and a kernel's sanitizer lane (`device_sanitize`)."""

load("//bazel/private/build:device.bzl", "MEMORY", "memory_property")
load("//bazel/private/build:gpu.bzl", "needs_compatibility", "needs_constraints")
load("//bazel/private/build:tier.bzl", "DEVICE_TAG", "GPU", "device_tier_test_rule", "tier_test_rule")
load(":common.bzl", "forward", "tagged")

def _memory(name, memory_gb, kwargs):
    """`kwargs` with the test's memory need (`memory_gb`) as its exec property `MEMORY` (device.bzl), beside any it
    states; none (0): unchanged (its worker's slot's share)."""
    if not memory_gb:
        return kwargs
    kwargs["exec_properties"] = (kwargs.get("exec_properties") or {}) | {MEMORY: memory_property(name, memory_gb)}
    return kwargs

def _pytest_tier_impl(name, visibility, needs, tags, memory_gb, **kwargs):
    kwargs = _memory(name, memory_gb, kwargs)
    if not needs:
        tier_test_rule(name = name, visibility = visibility, tags = tags, **kwargs)
        return
    device_tier_test_rule(
        name = name,
        visibility = visibility,
        needs = needs,
        tags = tagged(tags, [GPU, DEVICE_TAG]),
        **forward(kwargs, exec_group_compatible_with = {"test": needs_constraints(name, needs)}, target_compatible_with = needs_compatibility(needs))
    )

pytest_tier = macro(
    doc = """A test tier as one target. A CPU tier runs in the hermetic sandbox, here or on a remote executor (it opts out of
    neither), and sees no device: it takes the quiet lock itself from the host agent and reads the machine's dev config, an
    input (`//platforms:dev_config`). A device tier declares its `needs` (`["sm_90a"]`, gpu.bzl's `NEEDS`): it takes the GPU
    (`GPU`), and runs on the first of the machine's execution platforms that satisfies its needs, its backend saying how; a
    machine that serves none skips it. A tier whose run takes more memory than its worker's slot's share states it
    (`memory_gb`, GiB: its exec property `EstimatedMemory`, which the router places on and its worker holds).""",
    implementation = _pytest_tier_impl,
    inherit_attrs = device_tier_test_rule,
    attrs = {
        "needs": attr.string_list(configurable = False, doc = "what the tier needs of its platform (gpu.bzl's `NEEDS`); none is a CPU tier"),
        "memory_gb": attr.int(configurable = False, doc = "the tier's memory need, whole GiB; 0 states none"),
    },
)

def _device_lane_impl(name, visibility, needs, tags, **kwargs):
    if not needs:
        fail("%s: a device lane declares its needs (`needs = [\"sm_90a\"]`, gpu.bzl's `NEEDS`)" % name)
    #: `manual` keeps a lane out of every wildcard; `lane` says why: a person runs it when a stage completes
    pytest_tier(name = name, visibility = visibility, needs = needs, tags = tagged(tags, ["manual", "lane"]), **kwargs)

device_lane = macro(
    doc = """A device lane: a command over the tree on a device, as a device tier runs (routed by its `needs`, the GPU, keyed on
    its platform, its memory need `memory_gb` as a tier's), never part of a suite a commit runs (`manual`, with the tag
    `lane` saying why).""",
    implementation = _device_lane_impl,
    inherit_attrs = pytest_tier,
    attrs = {"needs": attr.string_list(mandatory = True, configurable = False, doc = "what the lane needs of its platform")},
)

_SANITIZER_TOOLS = ["memcheck", "racecheck", "synccheck", "initcheck"]
_SANITIZER_DEFAULT_TOOLS = ["memcheck", "synccheck", "initcheck"]

def _device_sanitize_impl(name, visibility, tests, sanitizer, pin, exceptions, tool_names, tool_options, timeout, size, **kwargs):
    run = tool_names or _SANITIZER_DEFAULT_TOOLS
    for tool in tool_names:
        if tool not in _SANITIZER_TOOLS:
            fail("%s: tool_names names %r, which the lane does not run (one of %s)" % (name, tool, ", ".join(_SANITIZER_TOOLS)))
    for tool in tool_options:
        if tool not in run:
            fail("%s: tool_options names %r, a tool the lane does not run (it runs %s)" % (name, tool, ", ".join(run)))
    pin_file = pin.name
    cmd = ["python3", "-m", "fsla_devtools.sanitize", "--sanitizer", "{compute-sanitizer}", "--pin", "{%s}" % pin_file]
    for test in tests:
        cmd += ["--test", test]
    for tool in tool_names:
        cmd += ["--tool", tool]
    if exceptions:
        cmd += ["--exceptions", exceptions]
    if tool_options:
        cmd += ["--tool-options", json.encode(tool_options)]
    device_lane(
        name = name,
        visibility = visibility,
        cmd = cmd,
        timeout = timeout,
        size = size,
        tools = {sanitizer: "compute-sanitizer", pin: pin_file},
        **kwargs
    )

device_sanitize = macro(
    doc = """A kernel's sanitizer lane: compute-sanitizer, the toolkit's own (`sanitizer`, its label), over each of `tests` (pytest
    node ids, each a test of the kernel) under each tool, by `fsla_devtools.sanitize`, which reads the whole report and holds
    the binary to the toolkit pin's (`pin`, its label) version text. `exceptions` is the kernel's declared exceptions beside
    it as JSON text (`allowed_api`, `asserted`: `fsla_devtools.sanitize.exceptions_of`), `tool_names` narrows the tools (its
    default memcheck, synccheck and initcheck). `tool_options` maps a tool to the options passed to compute-sanitizer for that
    tool's run alone, as given and never parsed (`{"synccheck": ["--num-cuda-barriers", "512"]}`); a tool the lane does not
    run is refused at loading. Run as a `device_lane` is, by a person when a kernel's stage completes: never
    part of a suite a commit runs.""",
    implementation = _device_sanitize_impl,
    inherit_attrs = device_lane,
    attrs = {
        "tests": attr.string_list(mandatory = True, configurable = False, doc = "pytest node ids, each a test of the kernel"),
        "sanitizer": attr.label(mandatory = True, configurable = False, allow_files = True, doc = "the toolkit's compute-sanitizer"),
        "pin": attr.label(mandatory = True, configurable = False, allow_single_file = True, doc = "the toolkit's pin file"),
        "exceptions": attr.string(configurable = False, doc = "the kernel's declared exceptions, as JSON text"),
        "tool_names": attr.string_list(configurable = False, doc = "the tools to run; none: memcheck, synccheck and initcheck"),
        "tool_options": attr.string_list_dict(configurable = False, doc = "for a tool, the options passed to compute-sanitizer for that tool's run alone, as given"),
        "timeout": attr.string(default = "eternal", configurable = False, values = ["short", "moderate", "long", "eternal"], doc = "the test timeout; a sanitizer's whole run is eternal unless the caller states one"),
        "size": attr.string(default = "enormous", configurable = False, values = ["small", "medium", "large", "enormous"], doc = "the test size; enormous unless the caller states one"),
        "cmd": None,
        "tools": None,
    },
)
