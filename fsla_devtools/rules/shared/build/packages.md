---
id: build/packages
rule: Every directory of buildable files is a package with its own BUILD file, no BUILD file names a file or a glob of a subdirectory, and a target is one module, one source file or one test file with its direct dependencies only.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: whether a directory is a package and a target is one module is a reading of the tree; the `stray_files` check of each repository's `repo_checks` (`//:checks.stray_files`) holds that every tracked file belongs to a target
---
The package is the directory: a BUILD file declares the files beside it, never a path that starts with a subdirectory's name,
and a subdirectory with buildable files has a BUILD file of its own. A target's `srcs` and `data` name what it uses directly,
the module or the test file it is about and the direct dependencies of it, never a hand-typed list of a whole tree's files.

## Good

```
# fsla_devtools/timing/BUILD.bazel
filegroup(
    name = "files",
    srcs = glob(["*"], exclude = ["BUILD.bazel"]),
    visibility = ["//tests:__subpackages__"],
)
```

## Bad

```
# BUILD.bazel (the root's) reaching into a child directory
filegroup(name = "timing", srcs = glob(["fsla_devtools/timing/**/*.py"]))
```
