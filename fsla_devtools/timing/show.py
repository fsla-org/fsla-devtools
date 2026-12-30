"""A SESSION'S TIMES, SHOWN (`device_session(split_store = True)`'s run target, bazel/private/build/session.bzl): the sample
directory one session action wrote, read and printed, nothing stored -- the iterative run of a kernel's loop, on any tree.

    python -m fsla_devtools.timing.show [--output FILE] DIR

Each member: its owner and cell, its median of worker medians (`pooled`), each round's median and their
spread, the calls, and where the session traced, its median traced replay's kernels; then the clock the session ran at
(before and after, whether it was locked) and the box. A member that failed is named with its error. The stored form of
the same session is its `.store` target's, which refuses a tree with uncommitted changes. With `--output` the lines are
also written to FILE, which the build declares as the action's output.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def lines(session: dict) -> list[str]:
    """The printed lines of a session's record (`session.json`)."""
    if session.get("protocol") != "independent/v1":
        raise ValueError("expected an independent timing session")
    out = []
    by_member: dict[str, list[dict]] = {}
    for s in session.get("samples", []):
        by_member.setdefault(s["member"], []).append(s)
    for m in session.get("members", []):
        name = f"{m.get('owner')} on {m.get('cell')}"
        if m.get("status") != "ok":
            out.append(f"{name}: {m.get('status')}: {m.get('error')}")
            continue
        samples = by_member.get(m["id"], [])
        rounds: dict[tuple, list[float]] = {}
        for s in samples:
            rounds.setdefault((s.get("process"), s["round"]), []).append(s["gpu_ms"])
        per_round = [statistics.median(v) * 1000 for _, v in sorted(rounds.items())]
        pooled = m["pooled"]
        median = pooled["gpu_ms"] * 1000
        spread = (max(per_round) - min(per_round)) / median if per_round and median else 0.0
        rounds_text = (f"rounds {min(per_round):.2f}-{max(per_round):.2f} us ({spread:.1%} spread)" if per_round
                       else "no rounds")
        out.append(f"{name}: GPU {median:.2f} us worker median, {len(samples)} replays; {rounds_text}")
        if m.get("workers"):
            out.extend(f"  worker {w['process']}: {w['gpu_ms'] * 1000:.2f} us, {w['calls']} calls, "
                       f"{w['rounds']} rounds, {w['exit']}" for w in m["workers"])
        b = pooled.get("breakdown")
        if b:
            out.append(f"  the median traced replay: 0-{b['span_us']:.2f} us; kernels busy "
                       f"{b['span_us'] - b['idle_us']:.2f} us, overlapping {b['overlap_us']:.2f} us, "
                       f"no kernel running {b['idle_us']:.2f} us")
            out += [f"    {k['start_us']:9.2f} - {k['end_us']:9.2f} us  ({k['end_us'] - k['start_us']:.2f} us)  "
                    f"{k['name'][:80]}" for k in b["kernels"]]
    clock = session.get("clock") or {}
    before, after = clock.get("before"), clock.get("after")
    at = f"{before:.3f}-{after:.3f} GHz" if before and after else "not read"
    out.append(f"clock {at}, {'locked' if clock.get('locked') else 'unlocked'}; box {session.get('box')}; "
               f"{session['reps']} reps per round")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m fsla_devtools.timing.show")
    ap.add_argument("--output", metavar="FILE", type=Path, help="also write the lines to FILE")
    ap.add_argument("directory", type=Path, help="a session action's sample directory")
    a = ap.parse_args(argv)
    path = a.directory / "session.json"
    if not path.is_file():
        raise SystemExit(f"{a.directory}: no session.json: not a session action's sample directory")
    text = "\n".join(lines(json.loads(path.read_text())))
    print(text)
    if a.output is not None:
        a.output.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
