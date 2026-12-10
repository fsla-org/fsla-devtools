---
id: build/hermetic-actions
rule: Every action declares every input and uses no network, no host tool and no host path, its tools come from pinned toolchains or declared tool targets and never from `PATH`, and an opt-out is declared with its reason.
applies-to:
  - "**/BUILD.bazel"
  - "**/*.bzl"
  - "MODULE.bazel"
enforced-by: the `hermetic` check of each repository's `repo_checks` (`//:checks.hermetic`; reads every action under the gate's targets: a machine path, a machine tool and a host repository are findings, and every opt-out tag and execution requirement is an `opt_outs` entry of hermetic.json with its reason)
---
An opt-out (`no-sandbox`, `local`, `requires-network`, `no-remote-exec`, `external`, `no-cache`) is an entry of the
allowlist (a workspace's `hermetic.json`, after the module's default) by label, by `kind:<rule>` or by `file:<path>`, each with its
reason; an opt-out with no reason is removed.

## Good

```
checkout_test(name = "rules", size = "small", cmd = ["python3", "-m", "fsla_devtools.rules", "check"], anchor = "//:MODULE.bazel", venv = VENV)
# its kind is listed in hermetic.json: "kind:_checkout_test": "a check of the commit reads the checkout's git state, which is no file set"
```

## Bad

```
genrule(name = "version", outs = ["version.txt"], cmd = "/usr/bin/git describe > $@", tags = ["no-sandbox", "requires-network"])
```
