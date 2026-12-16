"""THE TIMING SYSTEM: interleaved timing, as the session program a device action runs (`session`, over
`bazel/defs.bzl`'s `timing_entry` and `exported_entry` targets): a session, each entry's calls spread over the processes
of its bundle and pooled, and the memory pass.

An ENTRY EXECUTOR, in the bundle, is `executor(cell, params) -> Timed`: `launch()` runs one launch, untimed; the session
program times it by the stopwatch (`stopwatch.py`: the launch captured once into a CUDA graph at set-up, each timed call
one replay), the one way every entry is timed, and no entry times itself -- so a launch must be capturable: no
synchronize and no host read of device memory inside it, its work on the stream it is called on (or forked from it and
joined back); `built` describes what it built; `reset()`, when the launch changes
what the next call reads (a carried state, a decode step), restores ONLY WHAT A CALL CHANGED -- the bytes the launch
wrote back to what the first call saw, IN PLACE (a replay reads and writes the addresses its capture saw), never a fresh
draw, build or allocation of the rest -- untimed, run before every
call that follows a call (never before the first: the set-up is what the first call sees), its time the record's
`reset` share; `outside_allocator()` returns device bytes its framework's allocator does not see. Every call does the
same work on the same data. An entry that cannot set up (a kernel this binary lacks) or that fails a call is a DOMAIN
failure: recorded in the session with its error and dropped from it, the rest timed; one that leaves its process's device
context unusable is that too, and the process is restarted with the others set up again in it (`isolation.py`, the
members kept apart). A clock read off the lock, two stopwatches in one session, a worker that dies, or a crash of the timing
itself fails the run.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


def interpreter(root: Path, venv: str) -> str:
    """A bundle's interpreter: `venv` is its environment's mark (`pyvenv.cfg`) by its path under `root` (an entry
    description's `bundle.venv`, a runfiles path), whose directory is the environment -- so a description names no
    machine path and the run finds the environment wherever it runs."""
    return str((root / venv).parent / "bin" / "python3")


@dataclass(frozen=True)
class Timed:
    """An entry's set-up: the launch it hands the timing system, and what goes with it. There is no `call` and no
    instrument to name: the session program builds the timed call from `stopwatch(launch, reset)`, and a `call` or an
    `instrument` handed here is refused by the constructor."""

    #: the call itself, untimed: what the stopwatch times and what an instrumented run of the reps runs
    launch: Callable[[], object]
    built: dict
    reset: Callable[[], None] | None = None
    outside_allocator: Callable[[], int] | None = None
    #: FOR AN INSTRUMENTED RUN OF THE ENTRY'S REPS (`fsla_devtools.timing.reps`, warpline's sessions): what runs once after
    #: the warm-up with the reps' count, before the profiler's region (a stamped build's rows sized and allocated: no
    #: allocation inside the region); what runs before rep `i` (its rows bound); what the reps wrote, collected into a
    #: directory after them (a stamped build's records)
    ready: Callable[[int], None] | None = None
    prepare: Callable[[int], None] | None = None
    collect: Callable[[str], None] | None = None


__all__ = ["Timed", "interpreter"]
