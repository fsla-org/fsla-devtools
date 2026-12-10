---
id: build/no-aggregates
rule: A run selects targets by tag and package, and no target exists only to group others: no `test_suite`, no filegroup of tests.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: the `aggregates` check of each repository's `repo_checks` (`//:checks.aggregates`; refuses a `test_suite` and a filegroup of tests that the repository's allowlist does not name with why)
---
A target says what it is by its tags (`lint`, `commit`, `unit`, `gpu`, ...), set by the rule or macro that makes it, and a
run filters the whole graph: `bazel test //... --build_tests_only --test_tag_filters=lint`. A kept aggregate is an allowlist
entry with its reason.

## Good

```
unit_test(name = "test_agent", size = "small", cmd = [...], data = [...])   # tagged `unit` by the macro
```

```
bazel test //... --build_tests_only --test_tag_filters=unit,-gpu
```

## Bad

```
test_suite(name = "unit", tests = [":test_agent", ":test_boxes", ":test_router"])
```

## Why

Blake (2026-12-08): "Why do targets not tag themselves as a lint / test / commit check / etc and then you just run the whole graph with filters. I don't think aggregate targets are good practice".
