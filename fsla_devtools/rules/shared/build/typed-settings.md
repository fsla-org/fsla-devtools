---
id: build/typed-settings
rule: Configuration is typed build settings, never `--define`, and transitions are few and only at top-level targets.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
  - ".bazelrc"
enforced-by: review: a `--define` or a `select` on `define_values` is read in the change
---
A switch is a `bool_flag`, a `string_flag` or a `string_list_flag` of a BUILD file (`//platforms:served`), read by a
`config_setting` with `flag_values`; a transition belongs to a rule at the top of a graph (the hermetic check's), never to a
library target.

## Good

```
string_list_flag(name = "served", build_setting_default = [])
config_setting(name = "serves_sm_90a", flag_values = {":served": "sm_90a"})
```

## Bad

```
config_setting(name = "fast", define_values = {"fast": "1"})     # bazel build --define=fast=1
```
