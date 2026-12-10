---
id: build/device-tags
rule: A target that has a device-routed target among its dependencies is `manual`, or a test tagged `gpu`, so a pattern and a tag filter never build it on a device.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: the `device_tags` check of each repository's `repo_checks` (`bazel run //:checks.device_tags`; asks `bazel query` for every target that is neither `manual` nor tagged `gpu` and reaches a target `target_compatible_with` a need set, and refuses it unless the repository's allowlist names it with why)
---
A device-routed target is one that declares its needs (a device test, a session, an instrument or a comparison's batch on a
device). Building a target that has one among its dependencies runs it on a platform that serves its needs, a rented box where
no card of the machine does, so a test or an output that reads a device action's result says so by its tags: a test is tagged
`gpu` beside its tier, every other such target `manual` (a test with `manual` also carries the tag that says why, `lane`).
`gpu` is what the gate's served set and a `-gpu` filter exclude; `manual` keeps a target out of every wildcard.

## Good

```
warpline_floor_test(name = "floor", time = ":time.measured", tags = ["gpu"], ...)   # reads the timing session's output
instrument(name = "oracle_tier", data = [":oracle.batch0"], tags = ["manual"], ...)
```

## Bad

```
warpline_floor_test(name = "floor", time = ":time.measured", ...)   # tagged `integration` alone: a tag-filtered run starts the box
filegroup(name = "all_times", srcs = [":time.measured"])             # a pattern builds the session
```
