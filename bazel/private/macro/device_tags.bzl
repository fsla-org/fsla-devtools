"""THE DEVICE TAGS QUERY (`fsla_devtools.device_tags`, `repo_checks`' `device_tags`)."""

def device_tags_expression(universe):
    """The query of the targets of `universe` (a set expression: `//...`) that are neither `manual` nor tagged `gpu` and have a
    device-routed target (one `target_compatible_with` a need set) in their dependencies. The hermetic checks (they read their
    targets' definitions and build none) and what reaches a device only through a `genquery`'s scope (a scope is no build
    dependency) are left out. A target's tags are matched as the text of its list, `[a, b]`."""
    manual = "(\\[|, )manual(,|\\])"
    gpu = "(\\[|, )gpu(,|\\])"
    return ("(rdeps({u}, attr(target_compatible_with, 'need_set', {u})) intersect {u}) except attr(tags, '{m}', {u}) " +
            "except attr(tags, '{g}', {u}) except kind('^_hermetic_test rule$', {u}) " +
            "except rdeps({u}, kind('^genquery rule$', {u}))").format(u = universe, m = manual, g = gpu)
