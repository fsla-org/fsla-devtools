---
id: build/package-tests
rule: A package's own tests live in its tests/ subfolder with a BUILD file of their own, and tests that cross packages stay in the top-level tests/.
applies-to:
  - "**/BUILD.bazel"
enforced-by: review: whether a test belongs to one package or crosses several is a reading of what it imports
---
A test of one package sits beside it, so the package's BUILD file stays small and a change to the package reads its tests
through the package's tests/ folder. An integration test, which names more than one package, stays in the top-level tests/.

## Good

```
# fsla_devtools/timing/tests/BUILD.bazel, the tests of fsla_devtools/timing alone
unit_test(name = "test_stopwatch", size = "small", cmd = [...], data = ["//fsla_devtools/timing:files"])
```

## Bad

```
# tests/BUILD.bazel, 900 lines, a test of one package among the tests that cross them
unit_test(name = "test_stopwatch", ...)
```

## Why

Blake (2026-12-09): "this layout makes sense to me"; "agree integ should stay".
