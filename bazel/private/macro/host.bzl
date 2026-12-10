"""THE HOST TOOLCHAIN HELD TO ITS PIN (`host_toolchain_test`), as a symbolic macro: the compiler and the C library the
repository's one C++ toolchain compiled a probe with are the pin's."""

load("@rules_cc//cc:defs.bzl", "cc_binary")
load("//bazel/private/build:tool.bzl", "tool_test")

def _host_toolchain_test_impl(name, visibility, python, pin, **kwargs):
    cc_binary(name = name + "_probe", srcs = [Label("//fsla_devtools/checks:host_toolchain_probe.cpp")])
    tool_test(
        name = name,
        visibility = visibility,
        args_ = ["--probe", "$(rootpath :%s_probe)" % name, "--pin", "$(rootpath %s)" % str(pin)],
        data = [":" + name + "_probe", pin],
        python = python,
        tool = Label("//fsla_devtools/checks:host_toolchain_check.py"),
        **kwargs
    )

host_toolchain_test = macro(
    doc = """The probe `:<name>_probe` (a program the registered C++ toolchain compiles) names the GCC release, the C library's
    release and the C++ library's string ABI it was compiled with; the test (on `python`, the environment's interpreter) holds
    the first two to `pin`'s `gcc_version` and `glibc` and the third to the new `std::string`, which torch's extensions take.""",
    implementation = _host_toolchain_test_impl,
    inherit_attrs = tool_test,
    attrs = {
        "python": attr.label(mandatory = True, allow_single_file = True, doc = "the environment's interpreter"),
        "pin": attr.label(configurable = False, default = Label("//pins:host_toolchain_pin.json"), allow_single_file = True),
        "args_": None,
        "data": None,
        "tool": None,
    },
)
