"""A CHECK OVER THE TREE'S TRACKED FILES (`tree_test`), the stray-file check (`stray_files_test`) and a package's part of
the tree (`tree_part`), as symbolic macros."""

load("//bazel/private/build:gpu.bzl", "needs_compatibility", "needs_constraints")
load("//bazel/private/build:tier.bzl", "DEVICE_TAG", "GPU")
load("//bazel/private/build:tree.bzl", "device_tree_test_rule", "tree_test_rule")
load(":common.bzl", "forward", "tagged")

def _tree_test_impl(name, visibility, needs, tags, **kwargs):
    if not needs:
        tree_test_rule(name = name, visibility = visibility, tags = tags, **kwargs)
        return
    device_tree_test_rule(
        name = name,
        visibility = visibility,
        needs = needs,
        tags = tagged(tags, [GPU, DEVICE_TAG]),
        **forward(kwargs, exec_group_compatible_with = {"test": needs_constraints(name, needs)}, target_compatible_with = needs_compatibility(needs))
    )

tree_test = macro(
    doc = """A check over the tree's tracked files. With `needs` (gpu.bzl's `NEEDS`; `["gpu_device"]` for a device of any
    architecture) it runs on a device, routed to the first execution platform that has them -- in the hermetic sandbox
    here, with the driver mounted, or on an executor -- and takes the GPU resource (`GPU`) and the `gpu` tag; a machine
    that serves none skips it.""",
    implementation = _tree_test_impl,
    inherit_attrs = tree_test_rule,
    attrs = {"needs": attr.string_list(configurable = False, doc = "what the check needs of its platform (gpu.bzl's `NEEDS`)")},
)

def _stray_files_test_impl(name, visibility, exempt, data, **kwargs):
    tree_test(
        name = name,
        visibility = visibility,
        cmd = ["python3", "-m", "fsla_devtools.stray_files", "--exempt", json.encode(exempt)],
        data = data,
        git = True,
        **kwargs
    )

stray_files_test = macro(
    doc = """THE STRAY-FILE CHECK (fsla_devtools.stray_files): every tracked file belongs to a target the repository's build
    files name, or to an exemption.""",
    implementation = _stray_files_test_impl,
    inherit_attrs = tree_test,
    attrs = {
        "exempt": attr.string_dict(mandatory = True, configurable = False, doc = "each path pattern (`*` within a directory, `**` across them) with the reason its file needs no target"),
        "data": attr.label_list(mandatory = True, allow_files = True, doc = "the tree"),
        "cmd": None,
        "git": None,
    },
)

def _tree_part_impl(name, visibility, files, parts):
    #: the parts are read by this repository's own checks alone: the root package's `//:tree`, a package's tests
    visible = (visibility or []) + ["//:__subpackages__"]
    native.filegroup(name = name, srcs = files, visibility = visible)
    native.filegroup(name = name + ".python", srcs = [f for f in files if f.name.endswith(".py")], visibility = visible)
    for part, prefix in parts.items():
        native.filegroup(name = name + "." + part, srcs = [f for f in files if f.name.startswith(prefix)], visibility = visible)

tree_part = macro(
    doc = """This package's part of the tree: `<name>`, every tracked file it holds; `<name>.python`, its Python files; and
    `<name>.<part>` for each of `parts` (a name to a directory prefix), the tracked files under it -- so a check's data names
    the files it reads.""",
    implementation = _tree_part_impl,
    attrs = {
        "files": attr.label_list(mandatory = True, allow_files = True, configurable = False, doc = "the package's tracked files, relative to it (the tree repository's `TRACKED` of the package)"),
        "parts": attr.string_dict(configurable = False, doc = "a part's name to the directory prefix its files are under"),
    },
)
