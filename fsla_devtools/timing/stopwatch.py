"""THE STOPWATCH a timing entry's call is timed with (docs/specs/measurement/timing.md#the-stopwatch): one path for every
entry, kernel or op, and no parameter (Blake, 2026-12-15: "We should be using gpu time obviously, graph capture is the
standard"). Its time is the GPU TIME of one replay of the call captured into a CUDA graph, in milliseconds, between two
timestamps captured INSIDE that graph (Blake, 2026-12-22): on the B200 a CUDA event placed outside a graph reads only
multiples of 2.048 us, the work after a graph waiting for a tick.

- SET-UP, untimed (`Replay`): the entry's launch is called `WARMUP_FLOOR` times eagerly on the current stream, each after
  the entry's reset where a call ran before it (each wrapped by the worker's `around`, which reads what the eager call
  did to the process: the members kept apart), so every library's first-call work (a JIT, an autotune, a lazy
  allocation) is done; the reset then puts the set-up back; the SM clock's stamps (`sm_clock`) are initialized, their output
  allocated outside the capture and kept at its address for the graph's lifetime; and the graph is CAPTURED once into one
  `torch.cuda.CUDAGraph` (its own memory pool, torch's default) as `stamp(0)`, the launch, `stamp(1)`. A call the capture
  refuses -- a synchronize, a host read of device memory, a copy from pageable host memory, work forked to another stream
  and never joined, any other capture error -- fails, its reason named (`uncapturable`); so does a capture that holds no
  work besides the two stamps (`STAMP_NODES`, which the node count leaves out). Nothing is ever timed another way. Programmatic
  dependent launch edges are kept by the capture (CUDA 12.3 and later); the stamps are not among them (`sm_clock`).
- THE TIMED CALL (`Replay.__call__`): the stamps' two slots cleared and the card's L2 flushed (`flush_l2`), the stream
  BLOCKED (`blocker`: NVBench's blocking kernel, spinning on a host flag), ONE `graph.replay()`, the stream RELEASED (in a
  `finally`, the device bounding the block by a timeout whose sample is rejected), the device drained and timed
  (`drained`: work left running elsewhere is the session's to judge,
  docs/specs/measurement/timing.md#isolation), a blocker timeout rejected, and the two stamps read once: a missing, stale
  or non-increasing stamp rejects the sample, and the same pair gives the time and the clock. No synchronizing call
  between the block and the release. The call's time is `(end_ns - start_ns) / 1e6`: the stamps' span, the gaps between the
  call's kernels and the stamp kernels' own fixed share (docs/specs/measurement/timing.md#the-fixed-share) included, and
  never an estimated offset subtracted.
- THE BREAKDOWN, only where the session traces (`Replay.traced`): ANOTHER replay, after the timed one, under CUDA activity
  tracing (CUPTI through torch's profiler): each kernel's device window placed in that replay's own event span [0, span],
  its latest kernel end at the span's end, the stamp kernels filtered out. The tracing never touches a timed replay, so it
  adds nothing to the time; only the unprofiled replay supplies the headline time.
"""
from __future__ import annotations

import ctypes
from collections.abc import Callable

from . import blocker as blocking

#: the stopwatch's instrument, as the session records it: every timed call one replay of the captured call, against a
#: flushed L2, between two timestamp kernels captured in the graph, the stream held by a blocking kernel until the replay is
#: queued
INSTRUMENT = "cuda_graph_stamps+l2_flush+blocking"
#: THE TIMING PROTOCOL a stored sample names in its semantics (`timer`, so `fsla_devtools.results.store.key` hashes it):
#: the timer's version and the cache policy of its calls. A record without `timer` names its instrument in its output (or
#: none), and states no version or cache policy: `protocol_of` reads those as unknown.
TIMER_VERSION = 3
CACHE = "flushed"


def protocol() -> dict:
    """The protocol this stopwatch times under: what a session's semantics record as `timer`."""
    return {"version": TIMER_VERSION, "instrument": INSTRUMENT, "cache": CACHE}


def protocol_of(semantics: dict, output: dict | None = None) -> dict:
    """The timing protocol a stored record names: its semantics' `timer`. A record without one (written before the
    blocking kernel) is read from its output: the instrument the output records (its own `instrument`, else the one
    instrument its members share), and every field the output does not state (the timer's `version`, the `cache` policy,
    an instrument it names none of) None, never assumed. The stored key is not touched."""
    if "timer" in semantics:
        return semantics["timer"]
    found = (output or {}).get("instrument")
    if found is None:
        named = {m["instrument"] for m in (output or {}).get("members", []) if m.get("instrument")}
        found = next(iter(named)) if len(named) == 1 else None
    return {"version": None, "instrument": found, "cache": None}


#: the eager calls of each entry before its capture (the first builds' schedules, a JIT, an autotune and the caches done
#: outside the graph), and the floor of a session's warm-up replays (`fsla_devtools.timing.session.check_shape`)
WARMUP_FLOOR = 10
#: THE L2 FLUSH (Blake, 2026-12-06: "shouldnt a real launch of the kernel be against a flushed l2"): a buffer this many times
#: the card's L2 is written before every timed call, outside its window, so no call reads what the one before it left in L2
#: -- as standard benchmarking does
FLUSH_TIMES_L2 = 2
#: what a session may trace (`device_session(trace = ...)`): nothing (`[]`, the default) or the kernels of a separate replay
TRACES = ("cuda",)
_scrub = {}


class StopwatchError(RuntimeError):
    """A call the stopwatch cannot time, in words."""


def flush_l2() -> None:
    """The card's L2 flushed: a buffer `FLUSH_TIMES_L2` times its size written (allocated once a process), then waited for."""
    import torch

    device = torch.cuda.current_device()
    if device not in _scrub:
        size = FLUSH_TIMES_L2 * int(torch.cuda.get_device_properties(device).L2_cache_size)
        _scrub[device] = torch.empty(size, dtype=torch.uint8, device="cuda")
    _scrub[device].zero_()
    torch.cuda.synchronize()


#: WHY A CAPTURE FAILS, by what the first error of the capture says (CUDA's error and torch's own refusals)
_WHY = (
    (("operation not permitted when stream is capturing", "cudaErrorStreamCaptureUnsupported"),
     "a synchronize or a host read of device memory (`.item()`, `.tolist()`, `.cpu()`, a data-dependent shape) during the "
     "call"),
    (("Cannot copy between CPU and CUDA tensors during CUDA graph capture",),
     "a copy from pageable host memory during the call"),
    (("cudaErrorStreamCaptureImplicit", "dependency created on uncaptured work in another stream"),
     "a launch on the legacy default stream, or a wait on work outside the capture, during the call"),
    (("cudaErrorStreamCaptureUnjoined", "capture sequence contains a fork that was not joined"),
     "work forked to another stream during the call and never joined back"),
    (("out of memory", "cudaMalloc"), "an allocation during the call the capture's memory pool cannot serve"),
)


def uncapturable(error: BaseException) -> str:
    """Why a call could not be captured, in words: the first error of the capture (a failed capture raises again at its end;
    the error it raised during the call is the cause) and where the call raised it."""
    import traceback

    first = error
    while first.__context__ is not None:
        first = first.__context__
    text = " ".join(str(first).split())
    why = next((reason for marks, reason in _WHY if any(mark in text for mark in marks)), "a capture error")
    frames = [f for f in traceback.extract_tb(first.__traceback__) if "/torch/" not in f.filename]
    at = f" at {frames[-1].filename}:{frames[-1].lineno} ({frames[-1].name})" if frames else ""
    return f"the call cannot be captured into a CUDA graph -- {why}: {type(first).__name__}: {text[:600]}{at}"


#: the nodes of the capture that are the stamps (`stamp(0)` and `stamp(1)`), which are no work of the call
STAMP_NODES = 2


def _nodes(graph) -> int:
    """The nodes of a captured graph (its kernels, copies and fills), through the driver; the stamps' `STAMP_NODES` among them,
    so a capture of no work holds only those."""
    cuda = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_size_t(0)
    status = cuda.cuGraphGetNodes(ctypes.c_void_p(graph.raw_cuda_graph()), None, ctypes.byref(count))
    if status:
        raise StopwatchError(f"the captured graph's nodes cannot be read (cuGraphGetNodes: CUresult {status})")
    return count.value


def _upload(graph, stream) -> None:
    """The first launch can wait for graph upload behind the blocker. Upload before any blocked replay."""
    cuda = ctypes.CDLL("libcuda.so.1")
    status = cuda.cuGraphUpload(ctypes.c_void_p(graph.raw_cuda_graph_exec()), ctypes.c_void_p(stream.cuda_stream))
    if status:
        raise StopwatchError(f"the executable graph could not be uploaded (cuGraphUpload: CUresult {status})")


#: THE WARM LAUNCH'S KERNEL by its name (torch's `_sleep`): the tracer sets itself up at its first launch, and one launch of
#: it, finished before the traced window, takes that set-up out of the window; dropped by name, never by position
WARM = "spin_kernel"


def kernels(events) -> list[tuple[str, float, float]]:
    """The CUDA kernels among a profile's events: (name, device start, device end, microseconds), in the order they start."""
    from torch.autograd import DeviceType

    return sorted(((e.name, e.time_range.start, e.time_range.end) for e in events
                   if e.device_type == DeviceType.CUDA and e.time_range.end > e.time_range.start), key=lambda k: k[1])


def launched(events) -> list[tuple[str, float, float]]:
    """The kernels the call under test launched among a profile's events: `kernels(events)` without the tracer's warm launch
    and the clock reader's own kernel."""
    from . import sm_clock

    return [k for k in kernels(events) if WARM not in k[0] and sm_clock.KERNEL not in k[0]
            and blocking.KERNEL not in k[0]]


def profiling():
    """The activity tracer: the device's kernels."""
    from torch.profiler import ProfilerActivity, profile

    return profile(activities=[ProfilerActivity.CUDA])


def launched_names(call: Callable[[], object]) -> list[str]:
    """The names of the kernels one `call` launches, in the order they start, under the same activity tracing and warm launch
    as the breakdown's (the name as torch's tracing gives it: the demangled one, `void ns::k<Build{900}, 2>(Args)`)."""
    import torch

    with profiling() as prof:
        torch.cuda._sleep(1)
        torch.cuda.synchronize()
        call()
        torch.cuda.synchronize()
    return [name for name, _, _ in launched(prof.events())]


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


def placed(windows: list[tuple[str, float, float]], shift: float) -> list[tuple[str, float, float]]:
    """`windows` moved by `shift` microseconds into the replay's span."""
    return [(name, start + shift, end + shift) for name, start, end in windows]


def drained() -> float:
    """WORK AFTER RETURN: once the current stream has run all that was issued to it (an event recorded after it and waited
    for), the seconds a device synchronize still takes -- the time work on another stream ran past the call's end, an idle
    device's synchronize beside it."""
    import time

    import torch

    done = torch.cuda.Event()
    done.record()
    done.synchronize()
    began = time.perf_counter()
    torch.cuda.synchronize()
    return time.perf_counter() - began


class Replay:
    """An entry's call, warmed and captured at construction (the module's SET-UP), each call one timed replay.

    `around(launch)` runs each eager warm-up call (the worker's reads of what it did to the process); the capture itself
    runs `launch` bare. A CUDA graph holds raw device addresses, never the tensors behind them: the replay holds `launch`,
    and so everything the call holds, for as long as the graph can run; a reset that restores what a call changed writes
    those same tensors in place."""

    def __init__(self, launch: Callable[[], object], reset: Callable[[], None] | None = None,
                 around: Callable[[Callable[[], object]], object] | None = None, *,
                 before_capture: Callable[[], None] | None = None):
        import torch

        from . import sm_clock

        self.launch = launch
        for i in range(WARMUP_FLOOR):
            if reset and i:
                reset()
            (around or (lambda f: f()))(launch)
        if reset:
            reset()
        torch.cuda.synchronize()
        #: the stamps' module and output, made before the capture and held (by `sm_clock`) at one address for the graph's life
        self.stamps = sm_clock.driver()
        if before_capture is not None:
            before_capture()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        try:
            with torch.cuda.graph(graph):
                self.stamps.stamp(0)
                launch()
                self.stamps.stamp(1)
        except Exception as e:  # noqa: BLE001 -- every capture error is the call's, named
            raise StopwatchError(uncapturable(e)) from e
        if _nodes(graph) <= STAMP_NODES:
            raise StopwatchError("the call captured no work: it launched nothing on the stream it was called on, so its "
                                 "replay runs nothing but the stamps")
        graph.instantiate()
        _upload(graph, torch.cuda.current_stream())
        torch.cuda.synchronize()
        self.graph = graph

    def __call__(self) -> tuple[float, tuple[float, float], float]:
        """One timed replay: (its GPU time, ms, the nanoseconds between the graph's two stamps; the SM clock it ran at and the
        card's default, GHz, from the same two stamps; the seconds the device ran past the replay, `drained`)."""
        import torch

        blocker = blocking.driver()
        torch.cuda.synchronize()
        self.stamps.clear()
        flush_l2()
        # the stream held until the replay is queued; nothing between `block` and `release` synchronizes
        blocker.block()
        try:
            self.graph.replay()
        finally:
            blocker.release()
        after_s = drained()
        if blocker.timed_out():
            raise StopwatchError(f"the blocking kernel timed out after {blocking.TIMEOUT_S:g} s before the host released "
                                 "the stream: the sample is rejected")
        stamps = self.stamps.read()
        start_ns, start_cycles, end_ns, end_cycles = stamps
        if not all(stamps):
            raise StopwatchError("a stamp of the replay was not written (missing or stale): the sample is rejected")
        if end_ns <= start_ns or end_cycles <= start_cycles:
            raise StopwatchError(f"the replay's stamps do not increase ({end_ns - start_ns} ns, {end_cycles - start_cycles} "
                                 "cycles from the first to the second): the sample is rejected")
        return (end_ns - start_ns) / 1_000_000, self.stamps.clock(stamps), after_s

    def traced(self) -> tuple[float, list[tuple[str, float, float]]]:
        """THE BREAKDOWN'S REPLAY, never a timed one: one replay against a flushed L2 under activity tracing, between two
        events -- (its span, ms; its kernels' windows placed in [0, span] microseconds, the latest kernel end at the span's
        end)."""
        import torch

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        flush_l2()
        with profiling() as prof:
            torch.cuda._sleep(1)
            torch.cuda.synchronize()
            start.record()
            self.graph.replay()
            end.record()
            end.synchronize()
        ran = launched(prof.events())
        if not ran:
            raise StopwatchError("the traced replay ran no kernel the activity records saw: it has no breakdown")
        span_ms = start.elapsed_time(end)
        return span_ms, placed(ran, span_ms * 1000.0 - max(end_us for _, _, end_us in ran))


def stopwatch(launch: Callable[[], object], reset: Callable[[], None] | None = None,
              around: Callable[[Callable[[], object]], object] | None = None) -> tuple[Replay, str]:
    """The timed callable of an entry's `launch` (its `reset` between the eager warm-up calls; `around` each of them) and
    its instrument's name."""
    return Replay(launch, reset, around), INSTRUMENT
