"""A WORKSPACE'S COPIES OF THE MODULE'S ONE FILES are the module's, byte for byte: the front door stub (`stub_test`), the git
hooks and the rules hook's script (`copy_test`).
"""

load("@bazel_skylib//lib:shell.bzl", "shell")

_STUB_TEST = """\
#!/bin/bash
# a workspace's file is a copy of the one of the fsla-devtools commit it pins (fsla_devtools' copy_test); the
# hermetic sandbox has no cmp or diff (the shell layer is coreutils), so both files are read whole by cat, a trailing
# newline kept by the `x`
set -euo pipefail
own="$(cat {own}; echo x)"
canonical="$(cat {canonical}; echo x)"
if [ "$own" != "$canonical" ]; then
    echo "{label}: the workspace's {stub} (${{#own}} characters) differs from the one in the fsla-devtools commit its MODULE.bazel pins (${{#canonical}}) -- copy it: cp <fsla-devtools checkout>/{canonical_path} {stub} (it is every repository's one file; change it in fsla-devtools, then move each pin)" >&2
    exit 1
fi
"""

def _copy_test_impl(ctx):
    script = ctx.actions.declare_file(ctx.label.name + ".sh")
    ctx.actions.write(script, _STUB_TEST.format(
        own = shell.quote(ctx.file.copy.short_path),
        canonical = shell.quote(ctx.file.canonical.short_path),
        canonical_path = ctx.attr.canonical.label.package + "/" + ctx.attr.canonical.label.name,
        stub = ctx.file.copy.short_path,
        label = ctx.label,
    ), is_executable = True)
    return [DefaultInfo(executable = script, runfiles = ctx.runfiles(files = [ctx.file.copy, ctx.file.canonical]))]

copy_test = rule(
    implementation = _copy_test_impl,
    test = True,
    attrs = {
        "copy": attr.label(mandatory = True, allow_single_file = True, doc = "the workspace's own copy"),
        "canonical": attr.label(mandatory = True, allow_single_file = True, doc = "the file of the pinned fsla-devtools commit"),
    },
    doc = "A workspace's file is byte-identical to the pinned fsla-devtools' one. Each repository keeps its own copy.",
)

def stub_test(name, stub, canonical = Label("//bazel:bazel"), **kwargs):
    """A workspace's front door stub is byte-identical to the pinned fsla-devtools' `bazel/bazel`. Each repository keeps its own copy."""
    copy_test(name = name, copy = stub, canonical = canonical, **kwargs)
