"""Timing entry executors for the timing system's tests: fixed elapsed times, a time that names its process, a call
that reads whether its reset ran exactly once since the call before, a set-up that cannot run (everywhere, or past the
first process), a call that reports the SM clock it ran at, and a clock reader; and, for the members kept apart, a member
that does each thing a check catches -- leaves its context unusable, changes a process-wide setting, leaves work running
after its call, leaks, writes another member's input -- beside members that do not. An entry hands `Timed` its launch, as
every entry does, and the worker times it by the stopwatch: here the stopwatch is replaced, in the worker that imports this
module, by one whose timed call IS the launch (which returns the fixed time of `both`; no warm-up call and no capture),
whose traced replay is the last call's time over one kernel in its second half, whose eager warm-up calls (`around`) are
as many as the entry being set up asks (`timed`'s `warm`, none by default), and whose instrument is the one it names.

The checks that read the device read stand-ins here, in the worker that imports this module: the context's check
(`isolation.unusable`) reads `_poisoned`, which a faulting entry sets; the allocator's footprint (`isolation.footprint`)
reads `_allocated`, which a leaking entry grows (none until a leaking entry is set up); and the process-wide settings
(`isolation.settings`) hold, beside torch's, one no writer can set back (`_sticky`); and the drain around an eager call
(`isolation.late`) reads what the call left in `_late`, None where it left nothing."""
from __future__ import annotations

import os
import time
import weakref
from contextlib import nullcontext

from fsla_devtools.timing import Timed, isolation, stopwatch

_instrument = [stopwatch.INSTRUMENT]
#: the eager warm-up calls the entry being set up asks of the stand-in stopwatch
_warm = [0]


class _Fake:
    """The stopwatch's stand-in: each timed call is the launch; its traced replay is the last call's time, one kernel over
    that span's second half."""

    def __init__(self, launch, around):
        self.launch, self.last = launch, None
        for _ in range(_warm[0]):
            around(launch)
        _warm[0] = 0

    def __call__(self):
        self.last = self.launch()
        return self.last

    def traced(self):
        ms = self.last[0]
        return ms, [("k", ms * 500, ms * 1000)]


def _fake_stopwatch(launch, reset=None, around=None, *, before_capture=None):
    timer = _Fake(launch, around)
    if before_capture:
        before_capture()
    if launch in _resources:
        _resources.add(timer)
    return timer, _instrument[0]


stopwatch.stopwatch = _fake_stopwatch
stopwatch.configuration_stream = nullcontext

_poisoned: list = [None]
_allocated: list = [None]
_sticky = [0]
#: the seconds the device ran past an eager call's end, as the call that left them says
_late: list = []
_settings = isolation.settings


def _refuse(value) -> None:
    raise RuntimeError("this setting cannot be written back")


isolation.unusable = lambda: _poisoned[0]
isolation.footprint = lambda: None if _allocated[0] is None else (_allocated[0], 2 * _allocated[0])
isolation.settings = lambda: [*_settings(), ("fake sticky setting", lambda: _sticky[0], _refuse)]
isolation.late = lambda: _late.pop() if _late else None
#: the inputs `vandal` writes into, by cell: each `victim`'s
ILLEGAL = "CUDA error: an illegal memory access was encountered"


def timed(launch, instrument: str | None = None, warm: int = 0, **fields) -> Timed:
    """An entry's `Timed` over `launch`, the stopwatch of the worker standing in with `instrument` (the real
    stopwatch's by default) and `warm` eager calls."""
    _instrument[0] = instrument or stopwatch.INSTRUMENT
    _warm[0] = warm
    return Timed(launch=launch, **{"built": {}, **fields})


def both(ms: float) -> tuple[float]:
    """A call's time, the stopwatch's: its GPU time, ms (no SM clock read, no drain)."""
    return (ms,)


_resources = weakref.WeakSet()


def lifetime(cell, params) -> Timed:
    """Observe the previous member's fixture and stopwatch as soon as the next builder runs."""
    if _resources:
        raise RuntimeError("a previous member is still reachable")
    if params.get("fail") == "build":
        raise RuntimeError("build failed")

    def launch():
        if params.get("fail") == "capture":
            raise RuntimeError("capture failed")
        return both(1.0)

    _resources.add(launch)
    return timed(launch, warm=1)


def alternating(cell, params) -> Timed:
    count = 0

    def call():
        nonlocal count
        count += 1
        return (40.0 if count % 2 else 60.0), (1.0 if count in params.get("discard", ()) else 2.0, 2.0)

    return timed(call)


def fixed(cell, params) -> Timed:
    ms = params["ms"] * cell.tokens
    return timed(lambda: both(ms), built={"ms": ms, "held": os.environ.get("FSLA_GPU_LOCK_HELD")})


def clocked(cell, params) -> Timed:
    """A call that reports the SM clock it ran at, cycling through `params["ghz"]`, of a card whose default is 2 GHz: a
    call under 1.5 GHz ran throttled."""
    state = {"calls": 0}

    def call():
        ghz = params["ghz"][state["calls"] % len(params["ghz"])]
        state["calls"] += 1
        return (*both(params["ms"]), (ghz, 2.0))

    return timed(call, built={})


def counted_reset(cell, params) -> Timed:
    """A call that reads the resets run since the set-up less the calls before it: 0 where a reset restored each call's
    change once and none ran before the first call, 1 where one also ran before the first, below 0 where none ran."""
    state = {"calls": 0, "resets": 0}

    def call() -> tuple[float]:
        ms = float(state["resets"] - state["calls"])
        state["calls"] += 1
        return both(ms)

    def reset() -> None:
        state["resets"] += 1
        if params.get("sleep_s"):
            time.sleep(params["sleep_s"])

    return timed(call, built={}, reset=reset)


def pid(cell, params) -> Timed:
    """A call whose time is its process's id: the processes of a bundle, each told apart by its median."""
    return timed(lambda: both(float(os.getpid())), built={})


def biased(cell, params) -> Timed:
    """A call whose time depends on the process it runs in: the first process to build it on a cell is twice as fast as
    any other, a difference between processes the pooled time's spread holds."""
    try:
        with open(os.path.join(os.environ["FAKE_BIAS_DIR"], cell.name), "x"):
            ms = 1.0
    except FileExistsError:
        ms = 2.0
    return timed(lambda: both(ms), built={})


def breaks(cell, params) -> Timed:
    """An entry that builds and then fails a call: a domain failure the session records while the rest are timed."""
    def call() -> tuple[float]:
        raise RuntimeError(f"{cell.name}: this launch cannot run here")

    return timed(call, built={})


def unbuilt(cell, params) -> Timed:
    raise LookupError(f"{cell.name}: this binary carries no kernel for it")


def once(cell, params) -> Timed:
    """An entry the first process to build it on a cell builds, and no other."""
    try:
        with open(os.path.join(os.environ["FAKE_BIAS_DIR"], "once-" + cell.name), "x"):
            pass
    except FileExistsError:
        raise LookupError(f"{cell.name}: built once already") from None
    return timed(lambda: both(1.0), built={})


def probe(cell, params) -> Timed:
    """What a worker runs under: the locks its session holds (the markers it inherited) and its priority."""
    nice = os.nice(0)
    return timed(lambda: both(1.0), built={"gpu": os.environ.get("FSLA_GPU_LOCK_HELD"),
                                          "host": os.environ.get("FSLA_QUIET_HELD"), "nice": nice})


def other_clock(cell, params) -> Timed:
    return timed(lambda: both(1.0), "another", built={})


def faults(cell, params) -> Timed:
    """A member whose set-up (`at` 0) or whose `at`-th call in a process leaves the process's context unusable, as an
    illegal address does, and raises."""
    def fault():
        _poisoned[0] = ILLEGAL
        raise RuntimeError(ILLEGAL)

    if params["at"] == 0:
        fault()
    state = {"calls": 0}

    def call():
        state["calls"] += 1
        return fault() if state["calls"] >= params["at"] else both(1.0)

    return timed(call, built={})


def flips(cell, params) -> Timed:
    """A member whose call flips torch's cudnn.benchmark and leaves it so: its reset never sets it back."""
    import torch

    def call():
        torch.backends.cudnn.benchmark = not torch.backends.cudnn.benchmark
        return both(1.0)

    return timed(call, built={})


def reads_flag(cell, params) -> Timed:
    """A member whose call takes 2 ms where torch's cudnn.benchmark is set as it runs, 1 ms where it is not."""
    import torch

    return timed(lambda: both(2.0 if torch.backends.cudnn.benchmark else 1.0), built={})


def sticks(cell, params) -> Timed:
    """A member whose call moves a process-wide setting no writer can set back (`_sticky`)."""
    def call():
        _sticky[0] += 1
        return both(1.0)

    return timed(call, built={})


def lingers(cell, params) -> Timed:
    """A member whose calls leave the device running past their end: the stopwatch's drain reads each of `after_s` in
    turn, seconds."""
    state = {"calls": 0}

    def call():
        after_s = params["after_s"][state["calls"] % len(params["after_s"])]
        state["calls"] += 1
        return (*both(1.0), (None, None), after_s)

    return timed(call, built={})


def leaks(cell, params) -> Timed:
    """A member whose call keeps `bytes` more of the allocator's (the stand-in footprint) on each call."""
    if _allocated[0] is None:
        _allocated[0] = 0

    def call():
        _allocated[0] += params["bytes"]
        return both(1.0)

    return timed(call, built={})


def victim(cell, params) -> Timed:
    """An unexpected input write after warmup."""
    import torch

    data, state, out = torch.arange(64, dtype=torch.float32), torch.zeros(4), torch.zeros(1)
    count = 0

    def call():
        nonlocal count
        count += 1
        if count == params.get("at"):
            data[-1] += 1
        state.add_(1)
        out.copy_(data.sum() + state.sum())
        return both(1.0)

    return timed(call, built={}, reset=lambda: state.zero_())


def clock() -> float:
    return float(os.environ.get("FAKE_CLOCK_GHZ", "1.0"))


def flips_eagerly(cell, params) -> Timed:
    """A member whose eager warm-up call flips torch's cudnn.benchmark (`warm` of them) and leaves it so."""
    import torch

    def call():
        torch.backends.cudnn.benchmark = not torch.backends.cudnn.benchmark
        return both(1.0)

    return timed(call, warm=1, built={})


def sticks_eagerly(cell, params) -> Timed:
    """A member whose eager warm-up call moves a process-wide setting no writer can set back."""
    def call():
        _sticky[0] += 1
        return both(1.0)

    return timed(call, warm=1, built={})


def lingers_eagerly(cell, params) -> Timed:
    """A member whose eager warm-up calls (as many as `params["after_s"]`) leave the device running each of `after_s`
    seconds past their end: work on a stream of its own, which a capture would leave out."""
    late = list(params["after_s"])

    def call():
        if late:
            _late.append(late.pop(0))
        return both(1.0)

    return timed(call, warm=len(late), built={})


def grow_stack(cell, params) -> Timed:
    """Simulate lazy per-thread stack growth in a private worker."""
    setting = [1024]
    settings = isolation.settings
    isolation.settings = lambda: [*settings(), ("cuda limit stack_size", lambda: setting[0], _refuse)]
    launches = iter([1024, 1152, 1408])

    def launch():
        setting[0] = next(launches, setting[0])
        return both(1.0)

    return timed(launch, warm=3)
