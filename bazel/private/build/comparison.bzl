"""A PAIR'S ARMS IN BATCHES (the `comparison` macro's pair form, bazel/private/macro/comparison.bzl): a BATCH
(`comparison_batch`) is one action that runs its arms -- on the device, a device action routed by its needs -- in one
process that loads the environment and the pair once, each arm in a child of its own under its own timeout, and declares
one result file an arm, `<name>.<arm>.result.json` (the arm's raw outcome) and its log beside it, `<name>.<arm>.log`; an
ARM'S TEST (`comparison_arm_test`, `<name>.<arm>`) reads its result on a CPU and applies the arm's expectation
(`fsla_devtools.compare.batch`). Docs: docs/specs/measurement/comparison.md#batches.
"""

load("@bazel_skylib//lib:shell.bzl", "shell")
load("@bazel_skylib//rules:common_settings.bzl", "BuildSettingInfo")
load("@rules_cc//cc:find_cc_toolchain.bzl", "use_cc_toolchain")
load("@rules_cc//cc/common:cc_info.bzl", "CcInfo")
load(":common.bzl", "REPOS_DOC", "VENV_ATTR", "environment", "rlocation")
load(":device.bzl", "DEVICE", "DEVICE_EXEC_GROUPS", "device_backend", "device_jit")

ComparisonBatchInfo = provider(
    doc = "A comparison's batch: each of its arms' result and log, by the arm's name (its cell, or its derived set).",
    fields = {"results": "the arm's name to `struct(result, log)`, the files the batch declares for it"},
)

def _runfiles_entry(f):
    """A file's path in a runfiles tree, then its path in the action: the main repository's under `_main/`, another's under
    its own directory, as a test's runfiles hold it."""
    return [f.short_path[len("../"):] if f.short_path.startswith("../") else "_main/" + f.short_path, f.path]

def _batch_impl(ctx):
    env = environment(ctx)
    device = hasattr(ctx.attr, "needs")
    comparison = ctx.label.name.rpartition(".")[0]
    results, arms, outputs = {}, [], []
    for one in json.decode(ctx.attr.arms):
        result = ctx.actions.declare_file("%s.%s.result.json" % (comparison, one["key"]))
        log = ctx.actions.declare_file("%s.%s.log" % (comparison, one["key"]))
        results[one["key"]] = struct(result = result, log = log)
        outputs += [result, log]
        arms.append(one | {"result": result.path, "log": log.path})

    #: THE ARMS' TREE, as a device test's runfiles hold it (tier.bzl): what they read, the toolkit, other repositories'
    #: trees and the files `repos` names, each at its runfiles path
    files = depset(ctx.files.data + ctx.files.toolkit + ctx.files.nvcc,
                   transitive = [t.files for t in ctx.attr.repos] + [t.files for t in ctx.attr.pythonpath])
    listing = ctx.actions.args()
    listing.set_param_file_format("multiline")
    listing.add_all(files, map_each = _runfiles_entry)
    files_list = ctx.actions.declare_file(ctx.label.name + ".files")
    ctx.actions.write(files_list, listing)
    manifest = ctx.actions.declare_file(ctx.label.name + ".manifest.json")
    ctx.actions.write(manifest, json.encode_indent({
        "pair": ctx.attr.pair,
        "arms": arms,
        "pythonpath": ["%s/%s" % (t.label.repo_name, path) for t, path in sorted(ctx.attr.pythonpath.items(), key = lambda i: str(i[0].label))],
        "repos": {name: t.label.repo_name for t, name in ctx.attr.repos.items()},
        "nvcc": _runfiles_entry(ctx.file.nvcc)[0] if ctx.attr.nvcc else None,
        #: THE RERUN (`//fsla_devtools/compare:rerun`): a word that makes every batch the build reaches its own action once
        "rerun": ctx.attr._rerun[BuildSettingInfo].value,
    }) + "\n")

    run = ctx.actions.args()
    run.add_all(["-I", "-m", "fsla_devtools.compare.batch", "run", "--files", files_list, "--manifest", manifest])
    backend = device_backend(ctx) if device else None
    jit = device_jit(ctx) if device else None
    if device:
        run.add("--device")
    if jit:
        run.add("--cc", jit.cc)
        run.add("--python-include", jit.include.dirname)
    ctx.actions.run(
        #: the environment's interpreter, its launcher with its runfiles
        executable = env.tool,
        arguments = [run],
        inputs = depset([files_list, manifest, env.key] + (backend.inputs if device else []),
                        transitive = [files] + (jit.files if jit else [])),
        outputs = outputs,
        env = backend.env if device else None,
        exec_group = DEVICE if device else None,
        mnemonic = "ComparisonBatch",
        progress_message = "Running %{label}'s arms",
    )
    #: the output group `results` holds the arms' result files alone, which a comparison's `<name>.results` collects
    return [
        DefaultInfo(files = depset(outputs + [manifest])),
        ComparisonBatchInfo(results = results),
        OutputGroupInfo(results = depset([r.result for r in results.values()])),
    ]

_BATCH_ATTRS = {
    "pair": attr.string(mandatory = True, doc = "the pair, `module:attribute` (`fsla_devtools.compare.pair.Pair`)"),
    "arms": attr.string(mandatory = True, doc = "the batch's arms, JSON: each its name (`key`), what runs (`arm`: the " +
                                                 "pair, its cell or derived set, its parameters) and its timeout, seconds"),
    "data": attr.label_list(allow_files = True, doc = "what the arms read: the tree and what the graph builds for it"),
    "repos": attr.label_keyed_string_dict(allow_files = True, doc = REPOS_DOC),
    "pythonpath": attr.label_keyed_string_dict(allow_files = True, doc = "other repositories' trees the arms import from, " +
                                                                         "on `PYTHONPATH` after the tree (tier.bzl's)"),
    "toolkit": attr.label(doc = "a pinned CUDA toolkit the arms compile with, an input"),
    "nvcc": attr.label(allow_single_file = True, doc = "the toolkit's nvcc, by which the arms find it (`FSLA_CUDA_HOME`)"),
    "venv": VENV_ATTR,
    "_rerun": attr.label(default = Label("//fsla_devtools/compare:rerun"), providers = [BuildSettingInfo]),
}

_BATCH_DOC = ("A comparison's batch: its arms run in one process, each in a child of its own under its own timeout, one " +
              "result file an arm (its raw outcome) and its log; an infrastructure failure fails the action.")

_comparison_batch = rule(implementation = _batch_impl, attrs = _BATCH_ATTRS, doc = _BATCH_DOC)

#: A BATCH ON THE DEVICE: a device action (device.bzl), the backend toolchain resolved in its `device` exec group; its arms
#: see the device, and one whose JIT compiles names the interpreter's headers, as a device test does
_comparison_batch_device = rule(
    implementation = _batch_impl,
    attrs = _BATCH_ATTRS | {
        "needs": attr.string_list(doc = "what the batch needs of its platform (gpu.bzl's `NEEDS`)"),
        "python_headers": attr.label(providers = [CcInfo], doc = "the pinned interpreter's headers (a `cc_library`), " +
                                                                  "which an arm's JIT compiles against (`CPATH`), with " +
                                                                  "the graph's C compiler (`CC`)"),
        "_cc_toolchain": attr.label(default = "@rules_cc//cc:current_cc_toolchain"),
    },
    exec_groups = DEVICE_EXEC_GROUPS,
    toolchains = use_cc_toolchain(),
    doc = _BATCH_DOC,
)

_ARM_TEST = """\
#!/bin/bash
# a comparison's arm (fsla_devtools' comparison): its batch's result for it, judged by its expectation
set -euo pipefail
runfiles="${{RUNFILES_DIR:-$(realpath -s "$0").runfiles}}"
venv="$(dirname "$runfiles/{venv}")"
exec "$venv/bin/python3" -I -m fsla_devtools.compare.batch verdict --runfiles "$runfiles" --spec {spec}
"""

def _arm_test_impl(ctx):
    one = ctx.attr.batch[ComparisonBatchInfo].results[ctx.attr.key]
    spec = ctx.actions.declare_file(ctx.label.name + ".arm.json")
    ctx.actions.write(spec, json.encode_indent({
        "key": ctx.attr.key,
        "arm": json.decode(ctx.attr.arm),
        "result": rlocation(ctx, one.result),
        "log": rlocation(ctx, one.log),
    }) + "\n")
    launcher = ctx.actions.declare_file(ctx.label.name + ".sh")
    env = environment(ctx)
    ctx.actions.write(launcher, _ARM_TEST.format(venv = env.mark, spec = shell.quote(rlocation(ctx, spec))), is_executable = True)
    return [DefaultInfo(executable = launcher, files = depset([launcher, spec]),
                        runfiles = ctx.runfiles(files = [spec, one.result, one.log]).merge(env.runfiles))]

_comparison_arm_test = rule(
    implementation = _arm_test_impl,
    test = True,
    attrs = {
        "batch": attr.label(mandatory = True, providers = [ComparisonBatchInfo], doc = "the batch that runs the arm"),
        "key": attr.string(mandatory = True, doc = "the arm's name in its batch: its cell, or its derived set"),
        "arm": attr.string(mandatory = True, doc = "the arm, JSON (`fsla_devtools.compare.pair.Arm`): what ran and what " +
                                                  "it expects"),
        "venv": VENV_ATTR,
    },
    doc = "A comparison's arm: its batch's raw outcome for it, judged on a CPU by the arm's expectation.",
)

#: the rules, loadable by the macro that declares them
comparison_batch_rule = _comparison_batch
comparison_batch_device_rule = _comparison_batch_device
comparison_arm_test_rule = _comparison_arm_test
