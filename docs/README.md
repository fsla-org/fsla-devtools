# The documents

Docs are three kinds, and a fact is stated once, by the doc that owns it:

- Rules -- what every change in a rule's paths must do. The rules every repository inherits live once, in
  `fsla_devtools/rules/shared/`: [the documentation rules](specs/docs/rules-and-specs.md), the agent rules and the [Bazel rules](../fsla_devtools/rules/shared/build/) (sixteen pages for every repository's BUILD files, `.bzl` files and rc files). This
  repository's own: [who owns what](rules/structure/ownership.md), the page every repository cites.
- [`specs/`](specs/) -- what something is, by topic, and the owner's why: process ([process](specs/process/)), the docs
  machinery ([docs](specs/docs/)), measurement ([measurement](specs/measurement/)), the results store
  ([results](specs/results/)), the cells ([cells](specs/cells/)), the machine ([machine](specs/machine/)), the build graph
  ([graph](specs/graph/)) and the router ([router](specs/router/)).
- [`guides/`](guides/) -- how to do a thing properly: [the bootstrap](guides/bootstrap.md), [the build's
  limit](guides/build-limit.md) and [the tests and the gate](guides/gate.md).

The rules hook shows an agent every rule and spec whose paths a tool call uses as a parameter (an edit, a read, a search, a command's
arguments), in full, in slices the harness delivers whole; `python -m fsla_devtools.rules for PATH`
lists them. Each repository's docs hold its current state only: what was removed, and why, is in commit messages, and what
is planned is outside the repository.
