"""THE STOPWATCH (`fsla_devtools.timing.stopwatch`, docs/specs/measurement/timing.md#the-stopwatch): each timed call runs under
activity tracing between two events and gives its host time (the events) and its GPU time (the union of its kernels' device
spans), and after its end event the device is drained and the drain timed (work after return); a call that launches no
kernel is refused by name. `torch` is a stand-in that logs what is done, so no test needs a
GPU."""
import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest import mock


def fake_torch(log, spans, with_warm=True):
    """A torch whose profiler's events are CUDA kernels over `spans` (microseconds) and one host event."""
    cuda = types.SimpleNamespace(synchronize=lambda: None, _sleep=lambda cycles: log.append("warm"), current_device=lambda: 0,
                                 get_device_properties=lambda d: types.SimpleNamespace(L2_cache_size=50 << 20))

    class Scrub:
        def __init__(self, size):
            log.append(f"scrub {size >> 20} MiB")

        def zero_(self):
            log.append("flush")

    class Event:
        def __init__(self, enable_timing=False):
            self.timing = enable_timing

        def record(self):
            log.append("record" if self.timing else "drain")

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 0.25

    cuda.Event = Event
    device = types.SimpleNamespace(CUDA="cuda", CPU="cpu")

    def event(kind, a, b, parent=None):
        device = "cuda" if kind not in ("cpu",) else "cpu"
        return types.SimpleNamespace(name=kind, device_type=device, time_range=types.SimpleNamespace(start=a, end=b),
                                     cpu_parent=parent)

    class Profile:
        def events(self):
            outer = event("cpu", -40.0, 18.0)
            warm = [event("at::cuda::(anonymous namespace)::spin_kernel(long)", -100.0, -99.0)] if spans and with_warm else []
            #: the SM clock's two stamps, before and after the window: never the call's kernels
            stamps = [event("fsla_sm_clock_stamps", -98.0, -97.0), event("fsla_sm_clock_stamps", 30.0, 31.0)]
            calls = [event("cuda", a, b) for a, b in spans]
            return [outer, event("cpu", -30.0, -20.0, parent=outer)] + warm + stamps[:1] + calls + stamps[1:]

    @contextmanager
    def profile(activities):
        log.append("trace " + "+".join(activities))
        yield Profile()

    profiler = types.ModuleType("torch.profiler")
    profiler.profile, profiler.ProfilerActivity = profile, types.SimpleNamespace(CUDA="cuda", CPU="cpu")
    autograd = types.ModuleType("torch.autograd")
    autograd.DeviceType = device
    torch = types.ModuleType("torch")
    torch.cuda, torch.profiler, torch.autograd = cuda, profiler, autograd
    torch.uint8 = "uint8"
    torch.empty = lambda size, dtype, device: Scrub(size)
    return {"torch": torch, "torch.profiler": profiler, "torch.autograd": autograd}


class Stamps:
    """The SM clock's stamps (`sm_clock.driver()`), logged: the call ran at 1.9 GHz of a 1.98 GHz card."""

    default_ghz = 1.98

    def __init__(self, log):
        self.log = log

    def stamp(self, slot):
        self.log.append(f"stamp {slot}")

    def clock(self):
        return 1.9, self.default_ghz


class Stopwatch(unittest.TestCase):
    def setUp(self):
        self.log = []
        from fsla_devtools.timing import sm_clock

        sm_clock._driver = Stamps(self.log)
        self.addCleanup(setattr, sm_clock, "_driver", None)
        saved = {k: sys.modules.get(k) for k in ("torch", "torch.profiler", "torch.autograd")}

        def restore():
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        self.addCleanup(restore)

    def use(self, spans, with_warm=True):
        sys.modules.update(fake_torch(self.log, spans, with_warm))
        from fsla_devtools.timing import stopwatch

        stopwatch._scrub.clear()  #: each test's own card

    def call(self):
        self.log.append("call")

    def test_a_call_gives_its_host_time_and_its_kernels_busy_time(self):
        # two kernels overlapping by 2 us and a third after a 10 us gap: busy 6 + 4 = 10 us, the overlap once, the gap never
        self.use([(0.0, 5.0), (3.0, 6.0), (16.0, 20.0)])
        from fsla_devtools.timing import stopwatch

        timed, instrument = stopwatch.stopwatch(self.call)
        host, gpu, ran, ops, ghz, after_s = timed()
        self.assertEqual((host, gpu, instrument, ops, ghz), (0.25, 0.010, stopwatch.INSTRUMENT, [], (1.9, 1.98)))
        self.assertGreaterEqual(after_s, 0.0)
        # the warm launch runs inside the tracing before the window opens, and its kernel is not the call's
        # the L2 flushed first (its buffer twice the L2, made once), outside the tracing and the window; the SM clock's
        # stamps just outside the window, their kernels not the call's; then the device drained and timed (work after return)
        self.assertEqual(self.log, ["scrub 100 MiB", "flush", "trace cuda", "warm", "stamp 0", "record", "call", "record",
                                    "stamp 1", "drain"])
        # the host window is [0, 250] us; the latest kernel end lands at its end, the others keep their distance from it
        self.assertEqual(ran, [("cuda", 230.0, 235.0), ("cuda", 233.0, 236.0), ("cuda", 246.0, 250.0)])

    def test_the_warm_launch_is_dropped_by_name_even_when_the_tracer_missed_it(self):
        # the tracer's set-up missed the warm launch: the one kernel it recorded is the call's, kept
        self.use([(16.0, 20.0)], with_warm=False)
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        _, gpu, ran, _, _, _ = timed()
        self.assertEqual((gpu, len(ran)), (0.004, 1))

    def test_a_call_that_launches_no_kernel_has_no_gpu_time(self):
        self.use([])
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        with self.assertRaisesRegex(stopwatch.StopwatchError, "launched no kernel"):
            timed()

    def test_a_session_that_traces_the_host_gets_its_top_level_operations_in_the_same_window(self):
        self.use([(0.0, 5.0), (3.0, 6.0), (16.0, 20.0)])
        from fsla_devtools.timing import stopwatch

        with mock.patch.dict(os.environ, {stopwatch.TRACE: "cuda,cpu"}):
            timed, _ = stopwatch.stopwatch(self.call)
        _, _, ran, ops, _, _ = timed()
        # the host's one top-level operation (its child is not its own window), moved by the kernels' shift (230 us)
        self.assertEqual((self.log[2], ops), ("trace cuda+cpu", [("cpu", 190.0, 248.0)]))
        with mock.patch.dict(os.environ, {stopwatch.TRACE: "cpu"}), self.assertRaisesRegex(stopwatch.StopwatchError, "traces"):
            stopwatch.stopwatch(self.call)

    def test_a_session_that_traces_nothing_gets_the_end_to_end_time_alone(self):
        self.use([(0.0, 5.0)])
        from fsla_devtools.timing import stopwatch

        with mock.patch.dict(os.environ, {stopwatch.TRACE: ""}):
            timed, _ = stopwatch.stopwatch(self.call)
        self.assertEqual(timed()[:5], (0.25, None, [], [], (1.9, 1.98)))
        self.assertEqual(self.log, ["scrub 100 MiB", "flush", "stamp 0", "record", "call", "record", "stamp 1", "drain"])

    def test_busy_counts_overlap_once_and_gaps_not_at_all(self):
        from fsla_devtools.timing import stopwatch

        self.assertEqual(stopwatch.busy([(10, 12), (0, 4), (2, 6), (5, 7)]), 9)
        self.assertEqual(stopwatch.busy([]), 0)


class Throttle(unittest.TestCase):
    def test_a_call_under_three_quarters_of_the_default_clock_is_throttled(self):
        from fsla_devtools.timing import sm_clock

        self.assertTrue(sm_clock.throttled(1.4, 1.98))
        self.assertFalse(sm_clock.throttled(1.5, 1.98))
        self.assertFalse(sm_clock.throttled(None, 1.98))
        self.assertFalse(sm_clock.throttled(0.5, None))


if __name__ == "__main__":
    unittest.main()

