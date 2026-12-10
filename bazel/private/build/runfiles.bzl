"""A TARGET'S FILES WITH ITS RUNFILES (`runfiles_files`): the closure a rule that takes files by label lays out.

A rule that lays out `ctx.files.data` (a tier, a tree check, a tool run, an instrument) gets a target's own files: a
`py_library`'s are its sources alone, so a test that lists a library by label sees none of the modules the library imports.
`runfiles_files` makes the closure the target's own files: the files of its `tools` and of their runfiles (every module their
dependencies carry, their data)."""

def _runfiles_files_impl(ctx):
    files = []
    for tool in ctx.attr.tools:
        files.append(tool[DefaultInfo].files)
        files.append(tool[DefaultInfo].default_runfiles.files)
    return [DefaultInfo(files = depset(transitive = files))]

runfiles_files = rule(
    implementation = _runfiles_files_impl,
    doc = "the files of its `tools` and of their runfiles, as its own files",
    attrs = {"tools": attr.label_list(mandatory = True, doc = "the targets whose files and runfiles it holds")},
)
