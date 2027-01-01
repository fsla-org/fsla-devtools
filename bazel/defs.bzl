"""THE MODULE'S BUILD RULES AND MACROS, every FSLA repository's, re-exported: the one file a workspace loads them from. Each
family's rules are a file of its own under `bazel/private/build/` (the interpreter's under `bazel/private/python/`) and its
symbolic macros a file of the same family under `bazel/private/macro/`; this file defines nothing. Where a list below names a
macro with a `private/build/` file, the macro is in `private/macro/` and the rule it declares in `private/build/`. The environment extension is `bazel/extensions.bzl`, its repository rules `bazel/private/repo/`.

- the interpreter an action runs and its inputs (`interpreter`, `python_inputs`): `private/python/interpreter.bzl`
- the composed environment's provider and the wheels' version transition (`PyEnvironmentInfo`, `at_version`):
  `private/python/environment.bzl`
- the environment by label (`VENV_ATTR`, `environment`, `venv_line`): `private/build/common.bzl`
- a check over the tree (`tree_test`), the stray-file check (`stray_files_test`) and a package's part of the tree
  (`tree_part`): `private/build/tree.bzl`
- the checks of the commit (`checkout_test`, `docrefs_test`, `declarations_test`, `rules_test`, `aggregates_test`):
  `private/build/checkout.bzl`
- a tree tool as a test or a run target (`tool_test`, `tool_run`): `private/build/tool.bzl`
- a target's files with its runfiles, the closure a rule that lays out `data` by label carries (`runfiles_files`): `private/build/runfiles.bzl`
- a repository's standard checks and its `//:checks.results`, declared once (`repo_checks`): `private/macro/checks.bzl`
- the pytest tiers, device lanes and a kernel's sanitizer lane (`pytest_tier`, `device_lane`, `device_sanitize`, `GPU`): `private/build/tier.bzl`
- a device action, a build action routed by its needs (`NEEDS`, `DEVICE`, `DEVICE_EXEC_GROUPS`, `device_routing`,
  `device_backend`, `device_jit`): `private/build/device.bzl`
- the store step, the one action that writes into the store (`STORE`, `STORE_EXEC_GROUPS`, `STORE_ATTRS`, `RECORDS`,
  `store_action`, `store_routing`, `store_samples`): `private/build/store.bzl`
- the lints a repository declares (`ratchet_test`, `graph_only_test`, `py_targets_test`): `private/macro/lints.bzl`
- a committed file the graph writes and the lock's update (`committed_file`, `lock_update`): `private/build/committed.bzl`
- the host toolchain held to its pin (`host_toolchain_test`): `private/macro/host.bzl`
- a workspace's Bazel release (`bazel_version_test`): `private/build/bazel_version.bzl`
- a workspace's front door stub, and Git hooks (`stub_test`, `copy_test`): `private/build/stub.bzl`
- the hermetic check (`hermetic_test`, and a package's tests' `package_hermetic_test`): `private/build/hermetic.bzl`
- the Starlark layout lint (`starlark_layout_test`): `private/build/layout.bzl`
- the measurement rules: a cell (`cell.bzl`), bundles and entries (`timing.bzl`), device sessions
  (`session.bzl`), instruments (`instrument.bzl`), the diff (`diff.bzl`), a comparison under the tolerance rules and its
  arms (`comparison.bzl`: `comparison`, `arm`, `drawn`) and the results store (`results.bzl`), each under `private/build/`

    load("@fsla_devtools//bazel:defs.bzl", "tree_test", "timing_entry")
"""

load("//bazel/private/build:bazel_version.bzl", _bazel_version_test = "bazel_version_test")
load("//bazel/private/build:cell.bzl", _CellInfo = "CellInfo", _cell = "cell")
load(
    "//bazel/private/macro:checkout.bzl",
    _aggregates_test = "aggregates_test",
    _checkout_test = "checkout_test",
    _declarations_test = "declarations_test",
    _docrefs_test = "docrefs_test",
    _rules_test = "rules_test",
)
load("//bazel/private/macro:checks.bzl", _repo_checks = "repo_checks")
load("//bazel/private/macro:committed.bzl", _committed_file = "committed_file")
load("//bazel/private/build:committed.bzl", _lock_update = "lock_update")
load("//bazel/private/macro:comparison.bzl", _arm = "arm", _comparison = "comparison", _drawn = "drawn", _relation = "relation")
load("//bazel/private/build:common.bzl", _VENV_ATTR = "VENV_ATTR", _environment = "environment", _venv_line = "venv_line")
load("//bazel/private/build:diff.bzl", _diff_test = "diff_test")
load("//bazel/private/macro:diff.bzl", _diff_verdict = "diff_verdict")
load(
    "//bazel/private/build:hermetic.bzl",
    _HermeticInfo = "HermeticInfo",
    _hermetic_actions = "hermetic_actions",
)
load("//bazel/private/macro:hermetic.bzl", _hermetic_test = "hermetic_test", _package_hermetic_test = "package_hermetic_test")
load("//bazel/private/macro:host.bzl", _host_toolchain_test = "host_toolchain_test")
load("//bazel/private/build:instrument.bzl", _InstrumentInfo = "InstrumentInfo")
load("//bazel/private/macro:instrument.bzl", _instrument = "instrument")
load("//bazel/private/macro:layout.bzl", _starlark_layout_test = "starlark_layout_test")
load(
    "//bazel/private/macro:lints.bzl",
    _graph_only_test = "graph_only_test",
    _py_targets_test = "py_targets_test",
    _ratchet_test = "ratchet_test",
)
load(
    "//bazel/private/build:results.bzl",
    _results_index = "results_index",
    _workspace_stamp = "workspace_stamp",
)
load("//bazel/private/macro:store.bzl", _results_store = "results_store", _store_samples = "store_samples")
load(
    "//bazel/private/build:device.bzl",
    _DEVICE = "DEVICE",
    _DEVICE_EXEC_GROUPS = "DEVICE_EXEC_GROUPS",
    _device_backend = "device_backend",
    _device_jit = "device_jit",
    _device_routing = "device_routing",
)
load("//bazel/private/build:gpu.bzl", _NEEDS = "NEEDS")
load("//bazel/private/macro:session.bzl", _device_session = "device_session")
load(
    "//bazel/private/build:store.bzl",
    _RECORDS = "RECORDS",
    _STORE = "STORE",
    _STORE_ATTRS = "STORE_ATTRS",
    _STORE_EXEC_GROUPS = "STORE_EXEC_GROUPS",
    _store_action = "store_action",
    _store_routing = "store_routing",
)
load("//bazel/private/build:stub.bzl", _copy_test = "copy_test")
load("//bazel/private/macro:stub.bzl", _stub_test = "stub_test")
load(
    "//bazel/private/build:tier.bzl",
    _GPU = "GPU",
)
load("//bazel/private/macro:tier.bzl", _device_lane = "device_lane", _device_sanitize = "device_sanitize", _pytest_tier = "pytest_tier")
load(
    "//bazel/private/build:timing.bzl",
    _TimingBundleInfo = "TimingBundleInfo",
    _TimingEntryInfo = "TimingEntryInfo",
    _exported_entry = "exported_entry",
    _timing_bundle = "timing_bundle",
)
load("//bazel/private/macro:timing.bzl", _diff_side = "diff_side", _timing_entry = "timing_entry")
load("//bazel/private/build:runfiles.bzl", _runfiles_files = "runfiles_files")
load("//bazel/private/build:tool.bzl", _tool_run = "tool_run", _tool_test = "tool_test")
load("//bazel/private/macro:tree.bzl", _stray_files_test = "stray_files_test", _tree_part = "tree_part", _tree_test = "tree_test")
load("//bazel/private/python:environment.bzl", _PyEnvironmentInfo = "PyEnvironmentInfo", _at_version = "at_version")
load(
    "//bazel/private/python:interpreter.bzl",
    _PythonStdlibInfo = "PythonStdlibInfo",
    _interpreter = "interpreter",
    _python_inputs = "python_inputs",
)

PyEnvironmentInfo = _PyEnvironmentInfo
PythonStdlibInfo = _PythonStdlibInfo
at_version = _at_version
interpreter = _interpreter
python_inputs = _python_inputs

VENV_ATTR = _VENV_ATTR
environment = _environment
venv_line = _venv_line

repo_checks = _repo_checks
stray_files_test = _stray_files_test
ratchet_test = _ratchet_test
graph_only_test = _graph_only_test
py_targets_test = _py_targets_test
committed_file = _committed_file
lock_update = _lock_update
host_toolchain_test = _host_toolchain_test
tree_test = _tree_test
tree_part = _tree_part
checkout_test = _checkout_test
docrefs_test = _docrefs_test
declarations_test = _declarations_test
rules_test = _rules_test
aggregates_test = _aggregates_test
tool_test = _tool_test
tool_run = _tool_run
runfiles_files = _runfiles_files
GPU = _GPU
pytest_tier = _pytest_tier
device_lane = _device_lane
device_sanitize = _device_sanitize

NEEDS = _NEEDS
DEVICE = _DEVICE
DEVICE_EXEC_GROUPS = _DEVICE_EXEC_GROUPS
device_routing = _device_routing
device_backend = _device_backend
device_jit = _device_jit

STORE = _STORE
STORE_EXEC_GROUPS = _STORE_EXEC_GROUPS
STORE_ATTRS = _STORE_ATTRS
RECORDS = _RECORDS
store_action = _store_action
store_routing = _store_routing
store_samples = _store_samples

bazel_version_test = _bazel_version_test
copy_test = _copy_test
stub_test = _stub_test

HermeticInfo = _HermeticInfo
hermetic_actions = _hermetic_actions
hermetic_test = _hermetic_test
package_hermetic_test = _package_hermetic_test
starlark_layout_test = _starlark_layout_test

CellInfo = _CellInfo
cell = _cell
TimingBundleInfo = _TimingBundleInfo
TimingEntryInfo = _TimingEntryInfo
timing_bundle = _timing_bundle
timing_entry = _timing_entry
diff_side = _diff_side
exported_entry = _exported_entry
device_session = _device_session
InstrumentInfo = _InstrumentInfo
instrument = _instrument
diff_verdict = _diff_verdict
diff_test = _diff_test
comparison = _comparison
arm = _arm
drawn = _drawn
relation = _relation
workspace_stamp = _workspace_stamp
results_store = _results_store
results_index = _results_index
