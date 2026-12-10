"""ONE MEMBER'S RECORD OF A SESSION (`device_session(members = {...})`'s `<name>.<key>`, bazel/private/build/session.bzl): the
sample directory a session action wrote, cut down to one entry's members, a pure function of it that runs on a CPU -- the
device action stays one.

    python -m fsla_devtools.timing.member --owner LABEL --action OUT SESSION_DIR

The record is the session's own (`session.json`: its run, clock, box, rounds, reps, split, machine, bundles and
`per_action`) with `members` holding the owner's members alone (an entry on its cells; one cell, a member) and `samples`
only theirs, each member's `pooled` and `by_round` as the session wrote them; `sample.json` is the session's with its
summary cut the same way. It is read as a one-member session is (`fsla_devtools.timing.show`, a kernel floor's reader), and
is printed the way the session is. Nothing is stored: a member's record is read, the session's is the stored one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..results.store_step import read, write_sample
from .show import lines

#: the session's output in its sample directory
OUTPUT = "session.json"


def member_record(session: dict, owner: str) -> dict:
    """`session` with the members of `owner` alone and their samples."""
    mine = [m for m in session["members"] if m.get("owner") == owner]
    if not mine:
        owners = sorted({m.get("owner") for m in session["members"]})
        raise SystemExit(f"{owner} is no member of the session ({', '.join(map(str, owners))})")
    ids = {m["id"] for m in mine}
    return {**session, "members": mine, "samples": [s for s in session.get("samples", []) if s["member"] in ids]}


def slice_member(source: Path, owner: str, out: Path) -> dict:
    """The record of `owner` from the session sample directory `source`, written into `out` (`session.json` and
    `sample.json`); the record."""
    sample = read(source)
    if sample.get("output") != OUTPUT:
        raise SystemExit(f"{source}: no session record (its sample holds {sample.get('output')!r})")
    record = member_record(json.loads((source / OUTPUT).read_text()), owner)
    out.mkdir(parents=True, exist_ok=True)
    (out / OUTPUT).write_text(json.dumps(record, sort_keys=True))
    extra = dict(sample.get("extra") or {})
    if "summary" in extra:
        ids = {m["id"] for m in record["members"]}
        kept = [m for m in extra["summary"].get("members", []) if m.get("id") in ids]
        extra["summary"] = {**extra["summary"], "members": kept, "samples": len(record["samples"])}
    write_sample(out, label=sample["label"], semantics=sample["semantics"], provenance=sample["provenance"],
                 run=sample.get("run"), output=OUTPUT, timing=sample.get("timing", False), extra={**extra, "member": owner})
    return record


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_devtools.timing.member")
    ap.add_argument("--owner", required=True, help="the entry's label, the owner of the member's record in the session's")
    ap.add_argument("--action", metavar="DIR", required=True, type=Path, help="the output: the member's sample directory")
    ap.add_argument("session", type=Path, help="the session action's sample directory")
    a = ap.parse_args(argv)
    print("\n".join(lines(slice_member(a.session, a.owner, a.action))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
