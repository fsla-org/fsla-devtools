# Tests and the gate

```bash
bazel test --config=gate //...
```

The gate is ruff, its blank-line family, the tests, the declaration check, the Bazel release check, the doc
references and the rules' check, on the graph's own environment. `bazel test //...` also builds the measurement rules' own targets
(`tests/rules/`: a bundle of the stub sides and entries, two diff sides, a session, one at two processes a bundle and
a memory pass) and
runs the verdict between the sides and its gate (`//tests/rules:planted_test`), which must see the planted difference.
The whole graph is the gate, run by CI on each push to master -- `bazel test --config=gate //...` (the config is
`bazel/gate.bazelrc`, which the front door reads for every repository: the whole graph less every target that needs a
device, keeping no analysis state after it; CI's gate and nightly build run the same config); the commit hook (`.githooks/pre-commit`) runs the content tripwire over the staged diff
and the checks tagged `commit` ([below](#the-commit-hook)).

<a id="the-tags"></a>
## The tags

A target says what it is by its tags, set in the rule or the macro that makes it, so a new target is tagged by
construction and never by a list; a run filters the whole graph by them. No target groups tests: the aggregates check
(`fsla_devtools.aggregates`, `repo_checks`' `aggregates`, or `aggregates_test` in a workspace with no environment of this
module's) refuses a `test_suite` and a filegroup of tests that the repository's allowlist does not name with why. Every
repository uses this vocabulary and cites this section:

| Tag | What carries it | Set by |
|---|---|---|
| `lint` | a check of source text or of the tree: the standard checks (ruff, the declarations, the rules, the doc references, the Starlark layout, the stray files, the aggregates, the hermetic check), a committed file's check and a repository's own lints | `repo_checks` (`bazel/private/macro/checks.bzl`), `package_hermetic_test`, `committed_file`, a repository's lint macros |
| `commit` | a lint cheap and important enough for every commit, which the commit hook runs: never the doc references (an edit near a cited section trips them mid-work), nothing that builds a library, nothing on a device | `repo_checks` (`COMMIT`), a repository's lint macros |
| `check` | a kernel's compiled-code check | the repository's kernel macro (fsla's `kernel_checks`) |
| `unit`, `integration`, `oracle` | a test of that tier | the repository's tier macros (here `unit_test`, every test of `//tests`) |
| `gpu` | a test that needs a device (beside `resources:gpu:1`, the scheduler's resource), or whose result a device action makes (a comparison's arm: its batch runs on the device, the test on a CPU) | the device rules: `tree_test`, `pytest_tier` and `device_lane` with `needs`, and `comparison` with `needs` |

```bash
bazel test //... --build_tests_only --test_tag_filters=lint          # every lint
bazel test //... --build_tests_only --test_tag_filters=commit        # what the commit hook runs
bazel test //... --build_tests_only --test_tag_filters=unit,-gpu     # the host's unit tests
bazel test --gpu_work //... --build_tests_only --test_tag_filters=gpu   # the device's: GPU work is asked for
```

A filter keeps a test that carries at least one of its tags and none of its excluded ones (`-gpu`), and `--build_tests_only`
builds the selected tests alone (without it `//...` builds every target). The filter applies to what the pattern found, so a
`manual` target stays out of `//...` whatever its tags: it is run by naming it. A filter still loads every package.
GPU WORK IS OPT-IN ([GPU routing](../specs/router/gpu-routing.md#gpu-work-is-opt-in)): a command serves no GPU platform
unless it asks -- the front door's `--gpu_work`, or a command whose every pattern names a target that reaches a device
target -- so a plain or tag-filtered command skips every device target and every target with one among its dependencies,
as the gate does, and starts no box.

<a id="the-commit-hook"></a>
## The commit hook

Each repository's tracked pre-commit hook (`core.hooksPath`) runs `bazel/bazel --pre-commit` (`fsla_devtools.commit_hook`,
from the fsla-devtools commit the repository pins): the content tripwire over the staged diff, then the commit checks,

```bash
bazel test //... --test_tag_filters=commit --build_tests_only --keep_going
```

and it REFUSES the commit where either fails, printing each failing check and the command that reruns it (Bazel's output in
`.bazel/commit-checks.log`). No bypass is added: a red hook is fixed, not skipped (the shared rule `agent/never-no-verify`).
It is not `--config=gate`, which keeps no analysis state after its build, so every commit would analyse the graph again. A
partial commit's own index reaches the tree's file list; an ordinary commit's is the checkout's, so the hook refetches
nothing.
