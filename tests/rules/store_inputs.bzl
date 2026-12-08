"""WHAT A STORE STEP LISTS AS INPUTS (`store_inputs`): the files each store target's `ResultsStore` action reads, as JSON the store's
tests read (`tests/test_store_requires.py`). An aspect reads the action, so what the test holds is what Bazel will not run the
step without."""

_STORE_MNEMONIC = "ResultsStore"

StoreInputs = provider(doc = "the store step's input paths of one target", fields = ["rows"])

def _aspect_impl(target, ctx):
    rows = {}
    for action in target.actions:
        if action.mnemonic == _STORE_MNEMONIC:
            rows[str(target.label)] = sorted([f.short_path for f in action.inputs.to_list()])
    return [StoreInputs(rows = rows)]

_store_inputs_of = aspect(implementation = _aspect_impl)

def _store_inputs_impl(ctx):
    rows = {}
    for store in ctx.attr.stores:
        rows = rows | store[StoreInputs].rows
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    ctx.actions.write(out, json.encode(rows))
    return [DefaultInfo(files = depset([out]))]

store_inputs = rule(
    implementation = _store_inputs_impl,
    attrs = {"stores": attr.label_list(mandatory = True, aspects = [_store_inputs_of],
                                       doc = "the store targets whose step's inputs are written")},
    doc = "`<name>.json`: each store target's label to the short paths of the files its store step lists as inputs.",
)
