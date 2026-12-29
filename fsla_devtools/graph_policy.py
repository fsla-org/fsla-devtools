"""Tracked-source policy for the Bazel graph-only check."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

#: the toolkit, profiler and build tools the gate refuses to see run by hand
TOOLS = ("nvcc", "ptxas", "cuobjdump", "nvdisasm", "cu++filt", "ncu", "nsys", "compute-sanitizer", "cmake", "make", "ninja")
#: the cargo subcommands that compile, and cargo's options that take a value before the subcommand
CARGO_HEAVY = {"build", "b", "test", "t", "bench", "check", "c", "clippy", "run", "r", "doc", "d", "install", "nextest"}
CARGO_VALUED = {"-Z", "--config", "--color", "-C"}
#: words a command may carry before its own word
PREFIX = {"sudo", "env", "time", "nohup", "exec", "command", "nice", "stdbuf", "setsid"}


@dataclass(frozen=True)
class Declaration:
    doc: str
    skip: tuple[str, ...]
    allowlist: dict[tuple[str, str, str], tuple[str, str, str]]
    path: str


def load(path: Path, relative: str | None = None) -> Declaration:
    """Read and validate the repository's allowlist."""
    blob = json.loads(path.read_text())
    allowlist = {}
    for entry in blob.get("allowlist", []):
        if not {"path", "where", "tool", "kind", "label", "quote"} <= set(entry) or entry["kind"] not in ("rule", "clause"):
            raise SystemExit(f"{path}: an allowlist entry needs path, where, tool, kind (rule or clause), label and quote: "
                             f"{entry}")
        allowlist[(entry["path"], entry["where"], entry["tool"])] = (entry["kind"], entry["label"], entry["quote"])
    return Declaration(blob["doc"], tuple(blob.get("skip", [])), allowlist, relative or str(path))
