"""THE STOPWATCH a timing entry's executor times its call with (docs/specs/measurement/timing.md#the-stopwatch): one path for
every entry, kernel or op (Blake, 2026-12-05: "one time path and accept a small us pertub in our host side time"). Each timed
call runs under CUDA activity tracing (CUPTI, through torch's profiler) and gives two times, in milliseconds:

- HOST: two CUDA events around the call on the current stream. Where the host issues the call slower than the device runs
  it, the device waits inside the span and the time holds that wait: the call as a caller pays it, plus what the tracing
  adds to each of the call's runtime calls (about 32 us on the planning launch's call, half of its own host work;
  accepted, Blake 2026-12-05: "dont we only care about gpu time anyway").
- GPU: the time the device ran the call's kernels, from the activity records' device timestamps: the union of the kernels'
  spans, so overlapping kernels count once and the device's idle time between them, waiting on the host, not at all.
- THE WARM LAUNCH: the tracer sets itself up at a session's first launch, a few hundred microseconds; one launch inside the
  tracing, finished before the window opens, takes it out of the host time, and is dropped from the records.
- THE BREAKDOWN: the call's host window is [0, host]; the end event fires as the last kernel ends, so each kernel's
  window, from its device timestamps, is placed in it with the latest kernel end at `host`. Where no kernel runs inside the
  window, the device waits on the host; where two run at once, they overlap.

WHAT IS TRACED is the session's choice (`TRACE`, from `device_session(trace = ...)`; Blake, 2026-12-05): the kernels only, by
default; or the kernels and the host's operations (`cpu`): each top-level host operation's window (an operator, a runtime
call) placed in the same window, which says what the host did while the device waited, at more host-time overhead; or
NOTHING (`[]`): the two events alone, the end-to-end time with no tracing cost and no GPU time or breakdown -- what a
comparison against another kernel or library reports.

Every timed call runs against a FLUSHED L2 (`flush_l2`, before the call, outside its window and its tracing), and after its
end event the device is drained and timed (`drained`): work the call left running on another stream is the session's to judge
(docs/specs/measurement/timing.md#isolation).

A call that launches no kernel has no GPU time, refused named.
"""
from __future__ import annotations

from collections.abc import Callable

#: the stopwatch's instrument, as the session records it: every timed call against a flushed L2
INSTRUMENT = "cuda_events+activity+l2_flush"
#: THE L2 FLUSH (Blake, 2026-12-06: "shouldnt a real launch of the kernel be against a flushed l2"): a buffer this many times
#: the card's L2 is written before every timed call, outside its window and its tracing, so no call reads what the one before
#: it left in L2 -- as standard benchmarking does
FLUSH_TIMES_L2 = 2
_scrub = {}


def flush_l2() -> None:
    """The card's L2 flushed: a buffer `FLUSH_TIMES_L2` times its size written (allocated once a process), then waited for."""
    import torch

    device = torch.cuda.current_device()
    if device not in _scrub:
        size = FLUSH_TIMES_L2 * int(torch.cuda.get_device_properties(device).L2_cache_size)
        _scrub[device] = torch.empty(size, dtype=torch.uint8, device="cuda")
    _scrub[device].zero_()
    torch.cuda.synchronize()


#: THE WARM LAUNCH'S KERNEL by its name (torch's `_sleep`): dropped by name, never by position -- the tracer's set-up can miss
#: the session's first launch, and then the first kernel it records is the call's own
WARM = "spin_kernel"
#: the variable the session tells its workers what to trace in (`cuda`, or `cuda,cpu`)
TRACE = "FSLA_TIMING_TRACE"
#: what may be traced: the kernels always, the host's operations by choice
TRACES = ("cuda", "cpu")


def traced() -> tuple[str, ...]:
    """What the session asked to trace (`TRACE`): the kernels where it is unset, nothing where it is empty; refused where it
    names another, or the host without the kernels."""
    import os

    asked = tuple(t for t in os.environ.get(TRACE, "cuda").split(",") if t)
    if (asked and "cuda" not in asked) or set(asked) - set(TRACES):
        raise StopwatchError(f"{TRACE}={','.join(asked)!r}: a session traces nothing, `cuda`, or `cuda` and `cpu`")
    return asked


class StopwatchError(RuntimeError):
    """A call the stopwatch cannot time, in words."""


def busy(spans: list[tuple[float, float]]) -> float:
    """The union of `spans` (start, end), its length: the time something in them ran."""
    total, reach = 0.0, None
    for start, end in sorted(spans):
        if reach is None or start > reach:
            total += end - start
            reach = end
        elif end > reach:
            total += end - reach
            reach = end
    return total


def kernels(events) -> list[tuple[str, float, float]]:
    """The CUDA kernels among a profile's events: (name, device start, device end, microseconds), in the order they start."""
    from torch.autograd import DeviceType

    return sorted(((e.name, e.time_range.start, e.time_range.end) for e in events
                   if e.device_type == DeviceType.CUDA and e.time_range.end > e.time_range.start), key=lambda k: k[1])


def launched(events) -> list[tuple[str, float, float]]:
    """The kernels the call under test launched among a profile's events: `kernels(events)` without the tracer's warm launch
    and the clock reader's own kernel."""
    from . import sm_clock

    return [k for k in kernels(events) if WARM not in k[0] and sm_clock.KERNEL not in k[0]]


def profiling(trace: tuple[str, ...]):
    """The activity tracer a session's call runs under: the kernels and, where `trace` holds `cpu`, the host's operations."""
    from torch.profiler import ProfilerActivity, profile

    return profile(activities=[ProfilerActivity.CUDA] + ([ProfilerActivity.CPU] if "cpu" in trace else []))


def launched_names(call: Callable[[], object]) -> list[str]:
    """The names of the kernels one `call` launches, in the order they start, under the same activity tracing and warm launch
    as `Traced` (the name as torch's tracing gives it: the demangled one, `void ns::k<Build{900}, 2>(Args)`)."""
    import torch

    with profiling(()) as prof:
        torch.cuda._sleep(1)
        torch.cuda.synchronize()
        call()
        torch.cuda.synchronize()
    return [name for name, _, _ in launched(prof.events())]


def host_ops(events) -> list[tuple[str, float, float]]:
    """The host's top-level operations among a profile's events (an operator or a runtime call no other contains): (name,
    start, end, microseconds), in the order they start."""
    from torch.autograd import DeviceType

    return sorted(((e.name, e.time_range.start, e.time_range.end) for e in events
                   if e.device_type == DeviceType.CPU and getattr(e, "cpu_parent", None) is None), key=lambda k: k[1])


def placed(windows: list[tuple[str, float, float]], shift: float) -> list[tuple[str, float, float]]:
    """`windows` moved by `shift` microseconds into the call's host window."""
    return [(name, start + shift, end + shift) for name, start, end in windows]


def drained() -> float:
    """WORK AFTER RETURN: once the current stream has run all that was issued to it (the call, its end event, the clock's
    stamp: an event recorded after them and waited for), the seconds a device synchronize still takes -- the time work on
    another stream ran past the call's end, an idle device's synchronize beside it."""
    import time

    import torch

    done = torch.cuda.Event()
    done.record()
    done.synchronize()
    began = time.perf_counter()
    torch.cuda.synchronize()
    return time.perf_counter() - began


class Traced:
    """`call` timed under activity tracing: each timed call returns (host ms, GPU ms, its kernels' windows and, where the
    session traces the host, its host operations' windows, both in [0, host] microseconds, the SM clock it ran at
    beside the card's default, GHz: `sm_clock`'s stamps launched before and after the window, outside it, as NVBench
    measures a trial's clock, and the seconds the device ran past the call's end, `drained`, after the window)."""

    def __init__(self, call: Callable[[], object]):
        self.call, self.trace = call, traced()

    def __call__(self) -> tuple[float, float | None, list, list, tuple[float | None, float], float]:
        import torch

        from . import sm_clock

        stamps = sm_clock.driver()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        flush_l2()
        if not self.trace:
            stamps.stamp(0)
            start.record()
            self.call()
            end.record()
            stamps.stamp(1)
            after_s = drained()
            return start.elapsed_time(end), None, [], [], stamps.clock(), after_s
        with profiling(self.trace) as prof:
            #: THE WARM LAUNCH: the tracer sets itself up at a session's first launch; one launch, finished before the window
            #: opens, takes that set-up out of the call's host time (its kernel is the first the records hold, dropped below)
            torch.cuda._sleep(1)
            torch.cuda.synchronize()
            stamps.stamp(0)
            start.record()
            self.call()
            end.record()
            stamps.stamp(1)
            after_s = drained()
        events = prof.events()
        ran = launched(events)
        if not ran:
            raise StopwatchError("the call launched no kernel the activity records saw: it has no GPU time")
        host_ms = start.elapsed_time(end)
        #: the end event fires as the last kernel ends: the latest kernel end is the host window's end
        shift = host_ms * 1000.0 - max(end_us for _, _, end_us in ran)
        ops = placed(host_ops(events), shift) if "cpu" in self.trace else []
        return host_ms, busy([(a, b) for _, a, b in ran]) / 1000.0, placed(ran, shift), ops, stamps.clock(), after_s


def stopwatch(call: Callable[[], object]) -> tuple[Traced, str]:
    """The timed callable of `call` and its instrument's name."""
    return Traced(call), INSTRUMENT
