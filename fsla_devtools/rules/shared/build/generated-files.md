---
id: build/generated-files
rule: A generated file is a build output; one that must be committed is a test plus an update target (`committed_file`).
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: committed_file's test (the committed file equals the graph's output); the `stray_files` check of each repository's `repo_checks` (`//:checks.stray_files`; a tracked file no target names is stray)
---
`committed_file(name, committed, generated, python)` declares `bazel run :<name>_update`, which writes the committed file
from the graph's output, and the test `:<name>`, which fails when they differ.

## Good

```
committed_file(name = "readme", committed = "README.md", generated = ":readme_generated", python = "@devtools_env//:python")
```

## Bad

```
# a generated header edited by hand and committed, with nothing that regenerates or compares it
```
