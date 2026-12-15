"""Timing entry executors for the timing system's tests: fixed elapsed times, a time that names its process, a call
that reads whether its reset ran exactly once since the call before, a set-up that cannot run (everywhere, or past the
first process), a call that reports the SM clock it ran at, and a clock reader. An entry hands `Timed` its launch, as every
entry does, and the worker times it by the stopwatch: here the stopwatch is replaced, in the worker that imports this module,
by one whose timed call IS the launch (which returns the fixed times of `both`) and whose instrument is the one the entry
being set up names (`timed`)."""
from __future__ import annotations

import os
import time

from fsla_devtools.timing import Timed, stopwatch

_instrument = ["fixed"]


def _fake_stopwatch(launch):
    return launch, _instrument[0]


stopwatch.stopwatch = _fake_stopwatch


def timed(launch, instrument: str = "fixed", **fields) -> Timed:
    """An entry's `Timed` over `launch`, the stopwatch of the worker standing in with `instrument`."""
    _instrument[0] = instrument
    return Timed(launch=launch, **{"built": {}, **fields})


def both(ms: float) -> tuple[float, float, list, list]:
    """A call's times, the stopwatch's: its host time, its GPU time (here half of it), its kernels' windows in [0, host]
    microseconds (here one kernel over the host window's second half) and its host operations' (none traced)."""
    return ms, ms / 2, [("k", ms * 500, ms * 1000)], []


def fixed(cell, params) -> Timed:
    ms = params["ms"] * cell.tokens
    return timed(lambda: both(ms), "fixed", built={"ms": ms, "held": os.environ.get("FSLA_GPU_LOCK_HELD"), "pid": os.getpid()})


def clocked(cell, params) -> Timed:
    """A call that reports the SM clock it ran at, cycling through `params["ghz"]`, of a card whose default is 2 GHz: a
    call under 1.5 GHz ran throttled."""
    state = {"calls": 0}

    def call():
        ghz = params["ghz"][state["calls"] % len(params["ghz"])]
        state["calls"] += 1
        return (*both(params["ms"]), (ghz, 2.0))

    return timed(call, "fixed", built={})


def counted_reset(cell, params) -> Timed:
    """A call that reads the resets run since the set-up less the calls before it: 0 where a reset restored each call's
    change once and none ran before the first call, 1 where one also ran before the first, below 0 where none ran."""
    state = {"calls": 0, "resets": 0}

    def call() -> tuple[float, float, list, list]:
        ms = float(state["resets"] - state["calls"])
        state["calls"] += 1
        return both(ms)

    def reset() -> None:
        state["resets"] += 1
        if params.get("sleep_s"):
            time.sleep(params["sleep_s"])

    return timed(call, "fixed", built={}, reset=reset)


def pid(cell, params) -> Timed:
    """A call whose time is its process's id: the processes of a bundle, each told apart by its median."""
    return timed(lambda: both(float(os.getpid())), "fixed", built={})


def biased(cell, params) -> Timed:
    """A call whose time depends on the process it runs in: the first process to build it on a cell is twice as fast as
    any other, a difference between processes the pooled time's spread holds."""
    try:
        with open(os.path.join(os.environ["FAKE_BIAS_DIR"], cell.name), "x"):
            ms = 1.0
    except FileExistsError:
        ms = 2.0
    return timed(lambda: both(ms), "fixed", built={"pid": os.getpid()})


def breaks(cell, params) -> Timed:
    """An entry that builds and then fails a call: a domain failure the session records while the rest are timed."""
    def call() -> tuple[float, float, list, list]:
        raise RuntimeError(f"{cell.name}: this launch cannot run here")

    return timed(call, "fixed", built={})


def unbuilt(cell, params) -> Timed:
    raise LookupError(f"{cell.name}: this binary carries no kernel for it")


def once(cell, params) -> Timed:
    """An entry the first process to build it on a cell builds, and no other."""
    try:
        with open(os.path.join(os.environ["FAKE_BIAS_DIR"], "once-" + cell.name), "x"):
            pass
    except FileExistsError:
        raise LookupError(f"{cell.name}: built once already") from None
    return timed(lambda: both(1.0), "fixed", built={})


def probe(cell, params) -> Timed:
    """What a worker runs under: the locks its session holds (the markers it inherited) and its priority."""
    nice = os.nice(0)
    return timed(lambda: both(1.0), "fixed", built={"gpu": os.environ.get("FSLA_GPU_LOCK_HELD"),
                                          "host": os.environ.get("FSLA_QUIET_HELD"), "nice": nice})


def other_clock(cell, params) -> Timed:
    return timed(lambda: both(1.0), "another", built={})


def clock() -> float:
    return float(os.environ.get("FAKE_CLOCK_GHZ", "1.0"))
