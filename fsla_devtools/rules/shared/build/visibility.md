---
id: build/visibility
rule: Visibility is private by default, and `//visibility:public` is only for a package's declared exports, what another repository or another package tree is meant to load.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: whether a public target is an export is read against the package's docstring, which opens its exports with `Exports:`
---
A package that exports says so in its docstring (`Exports: the pins' files`), and only the exported targets are public; every
other target names the packages that use it (`//tests:__subpackages__`, `//:__pkg__`).

## Good

```
filegroup(name = "files", srcs = glob(["*"]), visibility = ["//tests:__subpackages__"])
exports_files(["uv_pin.json"])   # pins/: the package's exports, other repositories load them
```

## Bad

```
filegroup(name = "files", srcs = glob(["*"]), visibility = ["//visibility:public"])   # used by one test directory
package(default_visibility = ["//visibility:public"])                                 # in a package that exports nothing
```
