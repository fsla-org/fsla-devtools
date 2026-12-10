---
id: build/repository-rules
rule: Repository rules and module extensions fetch by digest, compile nothing on the host and are reproducible.
applies-to:
  - "**/extensions.bzl"
  - "**/repos.bzl"
  - "**/repo/*.bzl"
  - "MODULE.bazel"
enforced-by: the `starlark_layout` check of each repository's `repo_checks` (`//:checks.starlark_layout`; a repository rule's file loads only `common.bzl` and Bazel's http and utils); the `hermetic` check of the same (`//:checks.hermetic`; the tools a repository rule runs are named in the allowlist); review: that a fetch is by digest and reproducible
---
A pinned release is a URL and its sha256 (`pins/*.json`), a repository that is a function of its pin and the files it reads
is `reproducible`, and no repository rule runs a compiler, a package manager or a tool of the host.

## Good

```
pinned(name = "mold", pin = "@fsla_devtools//pins:mold_pin.json")
```

## Bad

```
repository_ctx.execute(["sh", "-c", "curl -L https://example.invalid/latest | tar x && make"])
```
