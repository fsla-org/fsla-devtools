"""THE SESSION PROGRAM'S CONFIGURATION (`program_config_test`): an analysis test over a device session's action, every need served
for analysis as the hermetic check serves it, which holds that the action runs its session program -- and the library its
entries load -- as the target configuration builds it, the configuration the device tests and the comparison batches build
the same library in, and no input of it from an execution configuration (docs/specs/measurement/timing.md#timing)."""

load("@bazel_skylib//lib:unittest.bzl", "analysistest", "asserts")
load("//bazel/private/build:gpu.bzl", "SERVED", "analysis_platforms", "need_sets")

def _program_config_test_impl(ctx):
    env = analysistest.begin(ctx)
    actions = [a for a in analysistest.target_actions(env) if a.mnemonic == "DeviceSession"]
    asserts.equals(env, 1, len(actions), "the target under test runs one device session's action")
    if len(actions) != 1:
        return analysistest.end(env)
    target_bin = analysistest.target_bin_dir_path(env) + "/"
    program = actions[0].argv[0]
    asserts.true(env, program.startswith(target_bin),
                 "the session program %s is built in the target configuration (%s)" % (program, target_bin))
    exec_built = [f.path for f in actions[0].inputs.to_list() if not f.is_source and "-exec" in f.root.path]
    asserts.equals(env, [], exec_built, "no input of the session's action is built in an execution configuration")
    return analysistest.end(env)

#: every need set served and the analysis-only platforms and backend registered, as the hermetic check's `targets` edge reads a
#: device target (bazel/private/build/hermetic.bzl's `_serve_every_need`), so the device action is configured on any machine
program_config_test = analysistest.make(
    _program_config_test_impl,
    config_settings = {
        str(SERVED): need_sets(),
        "//command_line_option:extra_execution_platforms": [str(p) for p in analysis_platforms()],
        "//command_line_option:extra_toolchains": [str(Label("//platforms:analysis"))],
    },
)
