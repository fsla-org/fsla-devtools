"""THE PATHS OF A SESSION'S MEASURED SAMPLES (`measured_paths`): a caller's target over a device session's `.measured` and
`.action<i>` that reads them without running anything new -- it lists where each sample would be, as a floor test lists a
session's, so only the analysis of those labels (their visibility, their existence) runs and no device does
(`tests/test_session_programs.py`)."""

def _measured_paths_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    paths = [f.short_path for t in ctx.attr.srcs for f in t[DefaultInfo].files.to_list()]
    ctx.actions.write(out, "".join([p + "\n" for p in paths]))
    return [DefaultInfo(files = depset([out]))]

measured_paths = rule(
    implementation = _measured_paths_impl,
    attrs = {"srcs": attr.label_list(mandatory = True, doc = "the sessions' measured samples, never built by this target")},
    doc = "A text file listing the paths of the files its `srcs` produce.",
)
