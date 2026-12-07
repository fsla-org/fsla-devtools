"""THE GRAPH-ONLY POLICY, ONE FILE: "the graph runs the toolchain" (every repository's docs/rules/build/graph-only.md) as the
words and the declaration both enforcements read -- the gate lint (`fsla_devtools.graph_only`: no tracked code runs a
toolchain, an install, a pytest or a hand-made temporary directory, unless its declaration lists the site) and the editor hook
(`fsla_devtools.hooks.graph_only`: the same refused at the command line, naming the graph target that does it).

THE WORDS (here): the toolkit and build tools, the cargo subcommands that compile and the words a command may carry before its
own.

A REPOSITORY'S DECLARATION (a JSON file the repository tracks; its own gate target and its own hook name it):

    {
      "doc": "docs/rules/build/graph-only.md",
      "skip": ["tools/lint/fixtures/"],
      "redirects": {"nvcc": "<the graph target that runs it>", ..., "pip install": ..., "git worktree": ..., "cargo": ...},
      "allowlist": [{"path": ..., "where": <the function>, "tool": ..., "kind": "rule" | "clause", "label": ..., "quote": ...}]
    }

- `redirects`: what the hook says to run instead, one entry for each of `HOOK_TOOLS` and for `pip install`, `git worktree` and
  `cargo`;
- `allowlist`: one entry a call site -- the file, the function it is in and the tool -- naming what runs it: the graph's rule
  whose action it is (`rule`), or the clause of the doc that keeps it outside the graph (`clause`), with the words of that rule
  or clause quoted. An entry that matches no site fails the gate, so the list is the sites;
- `skip`: path prefixes the scan does not read (a lint's planted fixtures).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: the toolkit, profiler and build tools the gate refuses to see run by hand
TOOLS = ("nvcc", "ptxas", "cuobjdump", "nvdisasm", "cu++filt", "ncu", "nsys", "compute-sanitizer", "cmake", "make", "ninja")
#: the tools the gate reads but the hook lets pass at the command line
LINT_ONLY = ("cu++filt",)
HOOK_TOOLS = tuple(tool for tool in TOOLS if tool not in LINT_ONLY)
#: the redirects a declaration must hold besides `HOOK_TOOLS`
EXTRA_REDIRECTS = ("pip install", "git worktree", "cargo")
#: the cargo subcommands that compile, and cargo's options that take a value before the subcommand
CARGO_HEAVY = {"build", "b", "test", "t", "bench", "check", "c", "clippy", "run", "r", "doc", "d", "install", "nextest"}
CARGO_VALUED = {"-Z", "--config", "--color", "-C"}
#: words a command may carry before its own word
PREFIX = {"sudo", "env", "time", "nohup", "exec", "command", "nice", "stdbuf", "setsid"}


@dataclass(frozen=True)
class Declaration:
    doc: str
    skip: tuple[str, ...]
    redirects: dict[str, str]
    allowlist: dict[tuple[str, str, str], tuple[str, str, str]]
    path: str


def load(path: Path, relative: str | None = None) -> Declaration:
    """The declaration at `path`, refused when it lacks a redirect or an allowlist entry's field."""
    blob = json.loads(path.read_text())
    redirects = blob.get("redirects", {})
    missing = [name for name in (*HOOK_TOOLS, *EXTRA_REDIRECTS) if not redirects.get(name)]
    if missing:
        raise SystemExit(f"{path}: `redirects` lacks {missing}")
    allowlist = {}
    for entry in blob.get("allowlist", []):
        if not {"path", "where", "tool", "kind", "label", "quote"} <= set(entry) or entry["kind"] not in ("rule", "clause"):
            raise SystemExit(f"{path}: an allowlist entry needs path, where, tool, kind (rule or clause), label and quote: "
                             f"{entry}")
        allowlist[(entry["path"], entry["where"], entry["tool"])] = (entry["kind"], entry["label"], entry["quote"])
    return Declaration(blob["doc"], tuple(blob.get("skip", [])), redirects, allowlist, relative or str(path))
