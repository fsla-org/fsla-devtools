"""THE REPOSITORY RULES A NON-ROOT MODULE CALLS: the environment extension reads the root module's tags alone, so a module
that other workspaces depend on and that needs a pinned release in their graphs (a tool its own rules run) declares it
with `use_repo_rule` of the rule below instead of a `pinned` tag. The repository is the declaring module's own
(`@<name>` in its repository mapping, `Label("@<name>//:...")` in its rules), so it resolves from that module in any
consumer's graph; the pin is the same shared pin (`@fsla_devtools//pins:<name>_pin.json`) a root's tag names, and a
release two modules both declare from one pin is one extracted repository on the machine. This file defines nothing: the
rule is `bazel/private/repo/pinned.bzl`'s. Docs: docs/specs/graph/build-graph.md#the-build-graph.

    pinned = use_repo_rule("@fsla_devtools//bazel:repos.bzl", "pinned")
    pinned(name = "nsight_compute", pin = "@fsla_devtools//pins:nsight_compute_pin.json", build_file = "//toolchain:nsight_compute.BUILD")
"""

load("//bazel/private/repo:pinned.bzl", _pinned = "pinned_repo")

pinned = _pinned
