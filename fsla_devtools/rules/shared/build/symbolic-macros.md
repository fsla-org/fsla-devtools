---
id: build/symbolic-macros
rule: Every macro is a symbolic macro (`macro(implementation = ..., attrs = {...})`) with typed attributes, each target it creates named its `name` or `name` plus a `.`, `_` or `-` suffix, many similar targets from one call named `<name>.<parameter>`, helper targets private (a target the caller reads without running the macro's main target, a session's program or measured sample, is no helper and takes the macro's `visibility`), and no `glob()` and no reading of the package's contents inside it.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: a `def` that calls a rule or `native.*` is a legacy macro (a query for a target whose generator is a `def` finds one); the `starlark_layout` check of each repository's `repo_checks` (`//:checks.starlark_layout`) holds where macros live
---
A macro takes its rule's own attributes (`inherit_attrs`), the rule living in a file the macro loads, and adds typed
attributes of its own; a value no attribute type holds (a dict of mixed values) is passed as JSON text. Its inputs are passed
at the call (`files = [...]`), never found in the package (`glob`, `native.existing_rules`). The package's identity
(`native.package_name()`, `native.module_name()`) may be read; its contents may not. The one reader of the package is a
finalizer macro (`finalizer = True`), which runs after the BUILD file and reads every target it made. The fan-out is inside the
macro, never a comprehension at the top level of a BUILD file, and a target of it is selectable alone (`bazel test --gpu_work :oracle.carry-dense-64x64`).
A target the caller reads without running the macro's main target (a device session's program, `:<name>.program`, whose manifest a gate test of the session's composition reads, and its measured sample, `:<name>.measured` of a split session or `:<name>.action<i>` of a session over several actions, which a caller's test reads without running anything new) is a product, not a helper: it takes the macro's `visibility`.

## Good

```
_check = macro(implementation = _check_impl, inherit_attrs = checkout_test_rule, attrs = {"allow": attr.string_dict(configurable = False)})

comparison(name = "oracle", pair = "tests.oracle.pairs.carry:carry", test = "tests/oracle/test_oracle_arm.py",
           registry = CELLS.keys(), arms = [arm("carry-alt-k4-256x256-T1024-s26361")], size = "medium", tags = ["oracle"])

device_session(name = "entmax", entries = [":entmax_a", ":entmax_b"], needs = ["sm_90a", "gpu_exclusive"], venv = VENV)
filegroup(name = "entmax_programs", srcs = [":entmax.program"])   # the program and its manifest, read without running the session
```

## Bad

```
def comparison(name, arms, **kwargs):                       # a legacy macro: untyped, creates targets by any name
    for arm in arms:
        native.sh_test(name = "oracle_" + arm, **kwargs)

[unit_test(name = "t_" + n) for n in NAMES]                 # a comprehension at the top level of a BUILD file
```

## Why

Blake (2026-12-09), on the renaming a symbolic macro's naming rule forces: "ok thats fine with me, i dont really carea bout the renmaing".
