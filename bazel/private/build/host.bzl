"""THE HOST TOOLCHAIN HELD TO ITS PIN (`host_toolchain_test`): the compiler and the C library the repository's one C++
toolchain compiled a probe with are the pin's.
"""

load("@rules_cc//cc:defs.bzl", "cc_binary")
load(":tool.bzl", "tool_test")

def host_toolchain_test(name, python, pin = Label("//pins:host_toolchain_pin.json"), **kwargs):
    """The probe `:<name>_probe` (a program the registered C++ toolchain compiles) names the GCC release, the C library's
    release and the C++ library's string ABI it was compiled with; the test (on `python`, the environment's interpreter) holds
    the first two to `pin`'s `gcc_version` and `glibc` and the third to the new `std::string`, which torch's extensions take."""
    cc_binary(name = name + "_probe", srcs = [Label("//fsla_devtools/checks:host_toolchain_probe.cpp")])
    tool_test(
        name = name,
        args_ = ["--probe", "$(rootpath :%s_probe)" % name, "--pin", "$(rootpath %s)" % str(pin)],
        data = [":" + name + "_probe", pin],
        python = python,
        tool = Label("//fsla_devtools/checks:host_toolchain_check.py"),
        **kwargs
    )
