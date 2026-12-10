"""AN ENTRY'S REPS UNDER AN INSTRUMENT: a timing entry's call run `reps` times through the timing harness's rules -- the entry
set up as a session sets it up, warmed, before each rep its reset (where a call changed what the next reads), its
`prepare(i)` (after its `ready(reps)`, once) and, where asked, an L2 flush (`stopwatch.flush_l2`; a profiler that flushes
its own caches is asked for none), then THE CALL ALONE INSIDE THE PROFILER'S REGION (`cudaProfilerStart` / `Stop`, a range
a rep, which an instrument captures: a reset's or a flush's own kernels are no part of what it profiles), then the entry's
`collect` into the run's directory. What warpline's session runs
under its instruments (Blake, 2026-12-06: its sessions on devtools' harness), so an inspected rep is a timed rep's.

    python -m fsla_devtools.timing.reps --runfiles DIR --entry ENTRY.json [--cell NAME] --reps N [--warmup W] [--flush]
                                        [--probe-launch] --out DIR

The run's conditions are printed as JSON (`reps`, `warmup`, `flush`), for the session to record, and written to the file the
environment's `WARPLINE_CONDITIONS` names, where it is set. `--probe-launch` (off by default: without it nothing is traced)
traces one warm-up call (outside the profiler's region, no rep) and adds what it launched: `kernels`, every kernel's name in
launch order, and `kernel`, the one name where exactly one kernel launched; where the tracer cannot start, `launch_probe` says
`failed: why` and the run goes on. A stamped-only session asks for it (warpline takes its place from `kernel`); a profiled
session does not (the profile names the kernel, and torch's activity tracing and a profiler are not asked to share a process).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path

#: the warm-up calls before the reps, by default: the first call's set-up work (the allocator's, the libraries') out of them
WARMUP = 3


#: the environment variable naming the file a run's conditions are written to (warpline's)
CONDITIONS = "WARPLINE_CONDITIONS"


def run_reps(timed, reps: int, warmup: int = WARMUP, flush: bool = False, out: str | None = None,
             probe_launch: bool = False, trace: Callable[[Callable[[], object]], list[str]] | None = None) -> dict:
    """`timed`'s launch run `reps` times by the harness's rules, each call alone inside the profiler's region; its
    conditions. With `probe_launch` (off by default: nothing is traced without it) the first warm-up call is traced (`trace`,
    the stopwatch's activity tracing by default; outside the profiler's region, no rep; a run asked for no warm-up is traced
    on one) and the conditions report what it launched: `kernels`, every name in launch order, and `kernel`, the one name where
    exactly one kernel launched. A tracer that fails to start (any exception) never fails the run: no `kernels`, no `kernel`,
    `launch_probe` saying `failed: why`."""
    import torch

    from .stopwatch import flush_l2, launched_names

    trace = trace or launched_names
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

    conditions = {"reps": reps, "warmup": warmup, "flush": "l2" if flush else None}
    if probe_launch:
        failed: list[BaseException] = []

        def traced_call() -> None:
            try:
                one(None)
            except BaseException as e:  # the entry's own failure is the run's, never the tracer's
                failed.append(e)
                raise

        try:
            names = trace(traced_call)
        except Exception as e:
            if failed:
                raise
            conditions["launch_probe"] = f"failed: {type(e).__name__}: {e}"
            if not calls:
                one(None)
        else:
            conditions["kernels"] = names
            if len(names) == 1:
                conditions["kernel"] = names[0]
        warmup -= 1
    for _ in range(warmup):
        one(None)
    if timed.ready is not None:
        timed.ready(reps)
    for i in range(reps):
        one(i)
    if out is not None and timed.collect is not None:
        timed.collect(out)
    return conditions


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
    ap.add_argument("--probe-launch", action="store_true",
                    help="trace one warm-up call and report the kernels it launched (not under a profiler)")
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
             "probe_launch": a.probe_launch, "out": str(a.out.resolve())}, f"{entry['owner']}'s reps")
    finally:
        pool.close()
    if "failed" in reply:
        print(reply["failed"], file=sys.stderr)
        return 1
    text = json.dumps(reply["conditions"])
    print(text)
    if os.environ.get(CONDITIONS):
        Path(os.environ[CONDITIONS]).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
