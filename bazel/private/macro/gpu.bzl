"""THE NEED SETS' TARGETS (`//platforms`), as a symbolic macro."""

load("//bazel/private/build:gpu.bzl", "need_sets")

def _need_sets_impl(name, visibility, served):
    native.constraint_setting(name = name + ".served", default_constraint_value = ":%s.every" % name, visibility = visibility)
    native.constraint_value(name = name + ".every", constraint_setting = ":%s.served" % name, visibility = visibility)
    for key in need_sets():
        native.config_setting(name = "%s.serves_%s" % (name, key), flag_values = {served: key}, visibility = visibility)
        native.constraint_value(name = "%s.no_platform_serves_%s" % (name, key), constraint_setting = ":%s.served" % name, visibility = visibility)

need_set_targets = macro(
    doc = """`//platforms`' targets for every need set, each named `<name>.<what>`: the config setting `<name>.serves_<set>` that the
    flag the front door sets (`served`) turns on, and the constraint value `<name>.no_platform_serves_<set>` no platform has (of
    `<name>.served`, whose default `<name>.every` every platform carries).""",
    implementation = _need_sets_impl,
    attrs = {"served": attr.label(mandatory = True, configurable = False, doc = "the flag the front door sets to the need sets the machine serves")},
)
