---
id: build/declared-and-derived
rule: A declaration is an argument of the target it is about, in that target's BUILD file, and nothing is hand-kept that the build can derive; a value computed from the build's inputs uses the build's own selection of them.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: whether a list, a table or a count could be derived is a reading, and fsla-devtools' ownership rule's third consequence states the same rule for every file
---
No side file, no typed map of targets in another package's BUILD file and no list of names beside the thing it lists: what a
check or a macro needs to know about a target is its argument, and what the build already selects (the tracked tree, the
sources of a target) is passed on, never selected a second time by a path walk of its own.

## Good

```
tree_part(name = "tracked")                                  # the package's files from the tree repository's TRACKED
stray_files_test(name = "stray_files", data = [":tree"], exempt = {".gitignore": "the root's configuration"})
```

## Bad

```
_KERNELS = {"carry": ["a", "b"], "readout": ["c"]}           # a map beside the targets it is about
for kernel, arms in _KERNELS.items(): ...
```

## Why

Blake (2026-12-08): "the 'declaration' is not something that is just in some random place, it's a direct parameter to the checker".

Blake (2026-12-10): "why not just reuse that seleciton?"
