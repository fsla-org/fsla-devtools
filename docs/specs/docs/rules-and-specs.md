---
id: docs/rules-and-specs
spec: A rule or a spec is one file with a front matter, the shared rules live once here, and the gate and command-line lookup read the same files.
applies-to:
  - "fsla_devtools/rules/**"
  - "bazel/private/repo/rules_code.bzl"
---
## What

### The rules and specifications

A repository's docs are three kinds: guides (plain pages under docs/guides/: how to do a thing properly), rules (under
docs/rules/, by area: what every change in their paths must do) and specifications (under docs/specs/, by topic: what
something is and why it is so). `fsla_devtools.rules` holds the form of a rule and a spec, the rules every repository
shares, the check each gate runs and the one-liners for a brief. A rule or spec is one file, a front
matter and then its body:

```
---
id: kernels/uniform-switch
rule: Every CTA-uniform branch on structure is a uniform switch over a generated set.
applies-to:
  - "csrc/src/**"
enforced-by: //tools/lint:drift_guards
guide: docs/guides/switches.md
---
## Good
...
## Bad
...
```

`id` is lowercase words joined by `-` and `/`, unique among the repository's docs and the shared rules. `rule:` or
`spec:` (exactly one: the file's kind, whose folder it sits in) is the one-line statement, which a brief shows alone.
`applies-to` is the paths it governs, globs from the repository's root (`*` within a path segment, `**` across segments,
`?` one character), as a list or one glob inline. A rule's `enforced-by` names the gate, lint or hook target that
enforces it, or `review:` and why it cannot be mechanical. `guide` (optional) names the guide holding the how. `order`
is an optional integer. Within each kind, the listing sorts numbered pages first by order, then by id.
A rule's
body holds a `## Good` and a `## Bad` example, a spec's a `## What` and a `## Why`; every why a spec states is its
owner's.

**The shared rules** live once, in `fsla_devtools/rules/shared/` (the documentation rules: a doc states the current
state only, a change keeps true the docs it touches, docs have the form above; the agent rules: answer before building, briefs, no polling waits, never
`--no-verify`, refuse and not choose; the Bazel rules, fifteen pages under `shared/build/` that apply to every repository's BUILD files, `.bzl` files, `.bazelrc` and `MODULE.bazel`, their `enforced-by` naming each repository's own `repo_checks` target of the check; and that the process stays out of the repository), and apply in every repository beside its
own; a shared glob that matches nothing in a repository does not apply there. The GPU execution reference is
forty-five shared pages under `shared/gpu/` (an index, the five layers and how to think, each a page with an `order:` 0 to 44), which
describe Hopper and whose globs name Hopper's paths alone: a kernel's Hopper implementation of fsla (`csrc/fsla/src/**/hopper/**`), its Hopper
implementation spec (`docs/specs/kernels/**/hopper.md`), and the sm_90a probe sources of warpline (`probes/sm90a.cu`, `probes/common/wgmma.cuh`):
the pages apply only where a path matches, so work on another architecture's sources carries none of them, and a block that touches a Hopper
source carries all of them in reading order.

**The check**, `python -m fsla_devtools.rules check` (this workspace's `rules` test, and every repository's: a
`checkout_test` of the command on its environment, in the checkout, or, in a workspace with no environment of this module's,
`rules_test` over the `rules` tag's copy of the code, in the checkout; tagged `lint` and `commit`), refuses a file out of form, a doc outside its kind's folder, a
guide the tree does not hold, an id two docs carry, and a glob of the repository's own docs that matches no tracked file
(a stale path). A refusal is a line `RULES REFUSED: path: what`.

**Lookup** uses `python -m fsla_devtools.rules for PATH...` to print matching rules and specs once.
Directories include their tracked files. Rules precede specs. An agent reads the applicable documents
before editing a component and repeats the lookup when the scope changes.

## Why

A reader and the build gate need the same rules for a path. The shared parser and explicit lookup
work across checkouts and editors without changing a contributor's personal configuration.
