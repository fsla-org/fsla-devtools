"""THE STORE STEP'S MACROS: a build output's record (`results_store`) and the step over any targets' sample directories
(`store_samples`). Each is routed to this machine's sandbox, whose results mount alone writes, and is `manual`."""

load("//bazel/private/build:common.bzl", "VENV_ATTR")
load("//bazel/private/build:results.bzl", "results_store_rule")
load("//bazel/private/build:store.bzl", "store_routing", "store_samples_rule")

def _results_store_impl(name, visibility, **kwargs):
    results_store_rule(name = name, visibility = visibility, **store_routing(kwargs))

results_store = macro(
    doc = """A BUILD OUTPUT'S RECORD: `bazel build` stores each file of `src` at this target's label through the store step
    (store.bzl), unless the store holds that outcome; routed to this machine's sandbox, whose results mount alone
    writes, and `manual`, so only a build that names it stores.""",
    implementation = _results_store_impl,
    inherit_attrs = results_store_rule,
)

def _store_samples_impl(name, visibility, **kwargs):
    routing = store_routing(kwargs)
    if kwargs.get("release"):
        routing["tags"] = routing["tags"] + ["checkpoint-release"]
    store_samples_rule(name = name, visibility = visibility, **routing)

store_samples = macro(
    doc = """THE STORE STEP over `samples`' sample directories: `bazel build` stores each at its own label, once (a sample
    the store holds stores nothing). Routed to this machine's sandbox, whose results mount alone writes.""",
    implementation = _store_samples_impl,
    inherit_attrs = store_samples_rule,
    attrs = {
        "release": attr.bool(default = False, configurable = False, doc = "Publish the sample checkpoint on the host."),
        "samples": attr.label_list(mandatory = True, doc = "the targets whose files are sample directories (or directories of them)"),
        "venv": VENV_ATTR,
    },
)
