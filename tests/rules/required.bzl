"""A FILE THE STORE TESTS REQUIRE (`required_file`): one that builds, holding its content, or one whose action fails, so the
store step's `requires` are held to both (`tests/test_store_requires.py`)."""

def _required_file_impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".txt")
    if ctx.attr.fails:
        ctx.actions.run_shell(outputs = [out], command = "echo %s; false" % ctx.attr.content)
    else:
        ctx.actions.write(out, ctx.attr.content + "\n")
    return [DefaultInfo(files = depset([out]))]

required_file = rule(
    implementation = _required_file_impl,
    attrs = {
        "content": attr.string(mandatory = True, doc = "what the file holds, or what the failing action prints"),
        "fails": attr.bool(doc = "the action that makes the file fails"),
    },
    doc = "A file holding `content`, or an action that prints it and fails.",
)
