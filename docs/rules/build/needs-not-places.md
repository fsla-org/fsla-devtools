---
id: build/needs-not-places
rule: A target states what it needs (an architecture, a GPU capability), never where it runs.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: the macros take `needs` and refuse a word that is no need (bazel/private/build/gpu.bzl's `needs_constraints`), and no rule takes a provider, a box or a machine
---
`needs = ["sm_90a", "gpu_exclusive"]` is a constraint of `//platforms`; the machine's execution platforms say what each
offers, and Bazel resolves the first that satisfies. No repository names a GPU provider.

## Good

```
device_session(name = "session", entries = [":entry"], needs = ["sm_90a", "gpu_exclusive"], venv = VENV)
```

## Bad

```
device_session(name = "session", entries = [":entry"], needs = [], tags = ["nebius-h100"], exec_properties = {"Pool": "h100"})
```
