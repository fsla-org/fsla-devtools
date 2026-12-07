"""AN ENTRY'S REPS UNDER AN INSTRUMENT: a timing entry's call run `reps` times through the timing harness's rules -- the entry
set up as a session sets it up, warmed, before each rep its reset (where a call changed what the next reads), its
`prepare(i)` (after its `ready(reps)`, once) and, where asked, an L2 flush (`stopwatch.flush_l2`; a profiler that flushes
its own caches is asked for none), then THE CALL ALONE INSIDE THE PROFILER'S REGION (`cudaProfilerStart` / `Stop`, a range
a rep, which an instrument captures: a reset's or a flush's own kernels are no part of what it profiles), then the entry's
`collect` into the run's directory. What warpline's session runs
under its instruments (Blake, 2026-12-06: its sessions on devtools' harness), so an inspected rep is a timed rep's.

    python -m fsla_devtools.timing.reps --runfiles DIR --entry ENTRY.json [--cell NAME] --reps N [--warmup W] [--flush]
                                        --out DIR

The run's conditions are printed as JSON (`reps`, `warmup`, `flush`), for the session to record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: the warm-up calls before the reps, by default: the first call's set-up work (the allocator's, the libraries') out of them
WARMUP = 3


def run_reps(timed, reps: int, warmup: int = WARMUP, flush: bool = False, out: str | None = None) -> dict:
    """`timed`'s launch run `reps` times by the harness's rules, each call alone inside the profiler's region; its
    conditions."""
    import torch

    from .stopwatch import flush_l2

    if timed.launch is None:
        raise ValueError("the entry exposes no launch (`Timed.launch`): it cannot be run under an instrument")
    calls = 0

    def one(i: int | None) -> None:
        nonlocal calls
        if calls and timed.reset is not None:
            timed.reset()
        if i is not None and timed.prepare is not None:
            timed.prepare(i)
        if i is not None and flush:
            flush_l2()
        if i is None:
            timed.launch()
        else:
            #: the profiler's region is the call: what restores, binds or flushes before it is done, and not profiled
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
            timed.launch()
            torch.cuda.synchronize()
            torch.cuda.profiler.stop()
        calls += 1

    for _ in range(warmup):
        one(None)
    if timed.ready is not None:
        timed.ready(reps)
    for i in range(reps):
        one(i)
    if out is not None and timed.collect is not None:
        timed.collect(out)
    return {"reps": reps, "warmup": warmup, "flush": "l2" if flush else None}


def main(argv: list[str]) -> int:
    from .pool import Pool
    from .session import _read, _worker

    ap = argparse.ArgumentParser(prog="python -m fsla_devtools.timing.reps", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runfiles", required=True, type=Path)
    ap.add_argument("--entry", required=True, help="the entry's description, under the runfiles")
    ap.add_argument("--cell", help="the cell's name, of the entry's cells (default: its first)")
    ap.add_argument("--reps", required=True, type=int)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--flush", action="store_true", help="flush the L2 before each rep (an instrument that flushes none)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    entry = _read(a.runfiles, a.entry)
    cells = [_read(a.runfiles, path) for path in entry["cells"]]
    cell = next((c for c in cells if a.cell in (None, c["name"])), None)
    if cell is None:
        raise SystemExit(f"reps: {a.entry} has no cell {a.cell!r}: its cells are {[c['name'] for c in cells]}")
    a.out.mkdir(parents=True, exist_ok=True)
    pool = Pool()
    try:
        reply = _worker(pool, a.runfiles, entry).ask(
            {"op": "reps", "executor": entry["executor"], "cell": {k: cell[k] for k in ("name", "data", "params")},
             "params": entry["params"], "binds": entry["binds"], "reps": a.reps, "warmup": a.warmup, "flush": a.flush,
             "out": str(a.out.resolve())}, f"{entry['owner']}'s reps")
    finally:
        pool.close()
    if "failed" in reply:
        print(reply["failed"], file=sys.stderr)
        return 1
    print(json.dumps(reply["conditions"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
