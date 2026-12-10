---
id: build/real-rules
rule: An action that runs a tool with its own inputs and outputs is a real rule, not a `genrule`; a `genrule` that stays is a one-line transformation of declared files with its binaries in `tools`.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
enforced-by: review: a `genrule` whose `cmd` is more than one command is read in the change
---
A rule has typed attributes, declared inputs and outputs, and its implementation is a function; a shell string in a
`genrule` is none of these.

## Good

```
results_store(name = "store_probe", src = ":probe", python = "@devtools_env//:python", venv = VENV, workspace = module_name())
```

## Bad

```
genrule(name = "report", srcs = [":data"], outs = ["report.txt"], cmd = "python3 tools/report.py $(SRCS) | sort > $@ && echo done")
```
