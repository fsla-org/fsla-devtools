---
id: build/measurement-actions
rule: A measurement or a report is an action with declared outputs, and anything that is not a pure function of its inputs is marked out of the cache.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: the `hermetic` check of each repository's `repo_checks` (`//:checks.hermetic`; the `no-cache` and `local` marks are opt-outs, each in hermetic.json with its reason); review: whether an action is a pure function of its inputs
---
A measurement is a device action whose output is a sample directory, stored by the store step; it is `manual` (a pattern
never measures) and never replayed from a cache that does not hold the thing it depends on. A script that prints a number
and writes no declared output is no measurement.

## Good

```
device_session(name = "session", entries = [":entry"], needs = ["sm_90a", "gpu_exclusive"], venv = VENV)   # an action, its sample the output
```

## Bad

```
tool_run(name = "time_it", tool = "tools/time_it.py")   # a program that measures and writes a result by hand
```
