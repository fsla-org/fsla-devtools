"""THE STOPWATCH (`fsla_devtools.timing.stopwatch`, docs/specs/measurement/timing.md#the-stopwatch): an entry's call warmed
eagerly and captured once into a CUDA graph at set-up between two timestamp kernels, each timed call one replay after the
L2 flush, its GPU time the stamps' span; after the replay the device is drained and the drain timed (work after return); a
call the capture refuses fails, its reason named, as does a capture of no work beside the stamps; the stamps are normal
launches, never programmatic dependents; the breakdown comes from a separate replay under activity tracing, never a timed
one. `torch` is a stand-in that logs what is done, so no test needs a GPU."""
import io
import json
import sys
import types
import unittest
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


def fake_torch(log, spans, with_warm=True):
    """A torch whose graph logs its capture and replays, and whose profiler's events are CUDA kernels over `spans`
    (microseconds) and one host event."""
    cuda = types.SimpleNamespace(synchronize=lambda: None, _sleep=lambda cycles: log.append("warm"), current_device=lambda: 0,
                                 get_device_properties=lambda d: types.SimpleNamespace(L2_cache_size=50 << 20))

    cuda.current_stream = lambda: types.SimpleNamespace(cuda_stream=52)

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

    class CUDAGraph:
        def __init__(self, keep_graph=False):
            log.append(f"graph keep={keep_graph}")

        def instantiate(self):
            log.append("instantiate")

        def raw_cuda_graph_exec(self):
            return 31

        def replay(self):
            log.append("replay")

    @contextmanager
    def graph(g, *, stream):
        assert stream == cuda.current_stream()
        log.append("capture")
        try:
            yield
        except Exception:
            #: torch's capture ends after an error in it, and the end raises again: the call's error is its context
            raise RuntimeError("CUDA error: operation failed due to a previous error during capture") from None
        log.append("captured")

    cuda.Event, cuda.CUDAGraph, cuda.graph = Event, CUDAGraph, graph
    device = types.SimpleNamespace(CUDA="cuda", CPU="cpu")

    def event(kind, a, b):
        return types.SimpleNamespace(name=kind, device_type="cuda" if kind != "cpu" else "cpu",
                                     time_range=types.SimpleNamespace(start=a, end=b))

    class Profile:
        def events(self):
            warm = [event("at::cuda::(anonymous namespace)::spin_kernel(long)", -100.0, -99.0)] if spans and with_warm else []
            return [event("cpu", -40.0, 18.0)] + warm + [event("cuda", a, b) for a, b in spans]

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
    """The SM clock's stamps (`sm_clock.driver()`), logged: by default the replay ran 250 us at 1.9 GHz of a 1.98 GHz card
    (the real driver's `clock`)."""

    default_ghz = 1.98

    def __init__(self, log):
        self.log = log
        self.pair = (1_000_000, 5_000, 1_250_000, 5_000 + 475_000)

    def stamp(self, slot):
        self.log.append(f"stamp {slot}")

    def clear(self):
        self.log.append("clear")

    def read(self):
        self.log.append("read")
        return self.pair

    def clock(self, stamps):
        from fsla_devtools.timing import sm_clock

        return sm_clock._Driver.clock(self, stamps)


class Blocker:
    """The blocking kernel (`blocker.driver()`), logged: `timed_out` says whether the device released the stream itself."""

    def __init__(self, log):
        self.log = log
        self.timeout = False

    def block(self):
        self.log.append("block")

    def release(self):
        self.log.append("release")

    def timed_out(self):
        return self.timeout


class Stopwatch(unittest.TestCase):
    def setUp(self):
        self.log = []
        from fsla_devtools.timing import blocker, sm_clock, stopwatch

        sm_clock._driver = Stamps(self.log)
        self.addCleanup(setattr, sm_clock, "_driver", None)
        self.blocker = blocker._blocker = Blocker(self.log)
        self.addCleanup(setattr, blocker, "_blocker", None)
        #: the captured graph's nodes, which the driver counts: the two stamps and one of work, unless a test says other
        self.upload_status = 0

        def upload(executable, stream):
            self.log.append(("upload", executable.value, stream.value))
            return self.upload_status

        loader = patch.object(stopwatch.ctypes, "CDLL", return_value=types.SimpleNamespace(cuGraphUpload=upload))
        loader.start()
        self.addCleanup(loader.stop)
        self.nodes = stopwatch.STAMP_NODES + 1
        self.addCleanup(setattr, stopwatch, "_nodes", stopwatch._nodes)
        stopwatch._nodes = lambda graph: self.nodes
        saved = {k: sys.modules.get(k) for k in ("torch", "torch.profiler", "torch.autograd")}

        def restore():
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        self.addCleanup(restore)

    def use(self, spans=(), with_warm=True):
        sys.modules.update(fake_torch(self.log, list(spans), with_warm))
        from fsla_devtools.timing import stopwatch

        stopwatch._scrub.clear()  #: each test's own card

    def call(self):
        self.log.append("call")

    def reset(self):
        self.log.append("reset")

    def test_the_set_up_warms_the_call_eagerly_resets_it_and_captures_it_once(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        # Upload enqueues work on the current stream. Setup must wait for it before the first block.
        def synchronize():
            if self.log and self.log[-1] == ("upload", 31, 52):
                self.log.append("upload complete")

        sys.modules["torch"].cuda.synchronize = synchronize
        around = []
        timed, instrument = stopwatch.stopwatch(self.call, self.reset, lambda launch: (around.append(1), launch()))
        self.assertEqual(instrument, stopwatch.INSTRUMENT)
        warm = ["call"] + ["reset", "call"] * (stopwatch.WARMUP_FLOOR - 1)
        # each eager call after a reset where one ran before it; the reset puts the set-up back before the capture, which
        # runs the launch bare (never `around`), once
        # the stamps inside it, around the call: stamp 0, the call, stamp 1
        self.assertEqual(self.log, warm + ["reset", "graph keep=True", "capture", "stamp 0", "call", "stamp 1", "captured",
                                           "instantiate", ("upload", 31, 52), "upload complete"])
        self.assertEqual(len(around), stopwatch.WARMUP_FLOOR)

    def test_graph_upload_failure_precedes_any_blocked_replay(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        self.upload_status = 1
        with self.assertRaisesRegex(stopwatch.StopwatchError, "cuGraphUpload: CUresult 1"):
            stopwatch.stopwatch(self.call)
        self.assertNotIn("block", self.log)
        self.assertNotIn("replay", self.log)

    def test_a_timed_call_is_one_replay_its_gpu_time_the_graphs_stamps_span(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        del self.log[:]
        gpu, ghz, after_s = timed()
        # 250 us between the stamps, in milliseconds; the clock from the same pair: 475000 cycles over 250000 ns
        self.assertEqual((gpu, ghz), (0.25, (1.9, 1.98)))
        self.assertGreaterEqual(after_s, 0.0)
        # the stamps cleared and the L2 flushed first (its buffer twice the L2, made once), the stream blocked, the one
        # replay (the call and the stamps run in it, never outside), the stream released, the device drained and timed (work
        # after return), the stamps read once; nothing traced and no event
        self.assertEqual(self.log, ["clear", "scrub 100 MiB", "flush", "block", "replay", "release", "drain", "read"])

    def test_a_missing_stale_or_non_increasing_stamp_rejects_the_sample(self):
        self.use()
        from fsla_devtools.timing import sm_clock, stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        for pair, why in (((0, 0, 1_250_000, 9_000), "missing or stale"), ((1_000_000, 5_000, 0, 0), "missing or stale"),
                          ((1_000_000, 5_000, 1_000_000, 9_000), "do not increase"),
                          ((1_000_000, 5_000, 1_250_000, 5_000), "do not increase"),
                          ((1_250_000, 5_000, 1_000_000, 9_000), "do not increase")):
            sm_clock._driver.pair = pair
            with self.assertRaisesRegex(stopwatch.StopwatchError, f"{why}.* the sample is rejected"):
                timed()

    def test_the_stamps_are_normal_launches_and_never_programmatic_dependents(self):
        from fsla_devtools.timing import sm_clock

        calls = []

        class Cuda:
            def cuLaunchKernel(self, *args):
                calls.append(("cuLaunchKernel", args))
                return 0

            def __getattr__(self, name):
                calls.append((name, ()))
                return lambda *a: 0

        driver = sm_clock._Driver.__new__(sm_clock._Driver)
        driver.cuda, driver.function, driver.sms = Cuda(), object(), 132
        driver.out = types.SimpleNamespace(data_ptr=lambda: 4096)
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(
            current_stream=lambda: types.SimpleNamespace(cuda_stream=7)))
        saved = sys.modules.get("torch")
        sys.modules["torch"] = torch
        try:
            driver.stamp(0)
            driver.stamp(1)
        finally:
            sys.modules["torch"] = saved if saved is not None else types.ModuleType("torch")
        self.assertEqual([name for name, _ in calls], ["cuLaunchKernel", "cuLaunchKernel"],
                         "a plain launch: not the extended launch that takes attributes (programmatic stream serialization)")
        for _, args in calls:
            #: (function, grid x, y, z, block x, y, z, shared bytes, stream, kernel params, extra): no extra options
            self.assertIsNone(args[-1])
            self.assertEqual(args[1:7], (132, 1, 1, 1, 1, 1))
        self.assertNotIn(b"griddepcontrol", sm_clock._PTX)
        self.assertNotIn(b"launch_dependents", sm_clock._PTX)

    def test_no_synchronizing_call_runs_between_the_block_and_the_release(self):
        self.use()
        import torch

        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        del self.log[:]
        torch.cuda.synchronize = lambda: self.log.append("sync")
        timed()
        window = self.log[self.log.index("block"):self.log.index("release")]
        self.assertNotIn("sync", window)
        self.assertNotIn("drain", window)
        self.assertEqual(self.log.count("sync"), 3, "the one before it, the flush's and the drain's, all outside the window")

    def test_the_stream_is_released_when_the_window_raises_and_the_error_is_the_calls(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        del self.log[:]
        replay = timed.graph.replay

        def breaks():
            replay()
            raise RuntimeError("the replay failed")

        timed.graph.replay = breaks
        with self.assertRaisesRegex(RuntimeError, "the replay failed"):
            timed()
        self.assertEqual(self.log[-2:], ["replay", "release"], "released after the failure, nothing after it (no read)")
        self.assertEqual(self.log.count("block"), self.log.count("release"))

    def test_a_sample_whose_blocker_timed_out_is_rejected(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        self.blocker.timeout = True
        with self.assertRaisesRegex(stopwatch.StopwatchError, "blocking kernel timed out .* the sample is rejected"):
            timed()

    def test_configuration_stream_covers_setup_capture_upload_replay_and_checks(self):
        from fsla_devtools.timing import Timed, entry_worker, memory

        self.use()
        torch = sys.modules["torch"]
        cuda = torch.cuda
        created, active = [], []

        def new_stream():
            stream = types.SimpleNamespace(cuda_stream=70 + len(created))
            created.append(stream)
            return stream

        @contextmanager
        def use(stream):
            active.append(stream)
            try:
                yield
            finally:
                active.pop()

        cuda.Stream, cuda.stream = new_stream, use
        cuda.current_stream = lambda: active[-1]
        cuda.is_available = cuda.is_initialized = lambda: False
        cuda.init = cuda.empty_cache = cuda.reset_peak_memory_stats = lambda: None
        cuda.memory_allocated = cuda.memory_reserved = cuda.max_memory_allocated = cuda.max_memory_reserved = lambda: 0
        cuda.get_allocator_backend = cuda.get_device_name = lambda: "device"
        torch.Tensor, torch.__version__, torch.version = bytes, "test", types.SimpleNamespace(cuda="test")

        def check():
            self.assertIs(cuda.current_stream(), created[-1])

        def build(*args):
            check()
            return Timed(launch=check, reset=check, built={})

        def inputs(_):
            check()
            return types.SimpleNamespace(storages=[], changed=check)

        cuda.CUDAGraph.replay = lambda _: check()
        requests = [{"op": "setup", "cell": {}, "executor": "module:entry", "params": {}},
                    {"op": "call"}, {"op": "call"}, {"op": "inputs", "id": "a"}]
        replies = io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(patch.object(entry_worker, "load", return_value=build))
            stack.enter_context(patch.object(entry_worker, "_cell", return_value=None))
            stack.enter_context(patch.object(entry_worker, "draw_digest", return_value="draw"))
            stack.enter_context(patch.object(entry_worker.isolation, "Inputs", inputs))
            stack.enter_context(patch.object(entry_worker.isolation, "snapshot", return_value={}))
            stack.enter_context(patch.object(sys, "stdin", list(map(json.dumps, requests))))
            entry_worker._serve(replies, stack)
        responses = list(map(json.loads, replies.getvalue().splitlines()))
        self.assertEqual(len(responses), 4)
        for response, key in zip(responses, ["ready", "gpu_ms", "gpu_ms", "changed"], strict=True):
            self.assertIn(key, response)
        self.assertFalse(active)
        report = memory.measure(build, 2)
        self.assertEqual(report.get("graph_status"), "ok", report)
        self.assertFalse(active)
        self.assertEqual(len(created), 2)
        self.assertEqual([item for item in self.log if isinstance(item, tuple) and item[0] == "upload"],
                         [("upload", 31, 70), ("upload", 31, 71)])

    def test_the_protocol_names_the_timer_and_cache_policy(self):
        from fsla_devtools.timing import stopwatch

        self.assertEqual(stopwatch.INSTRUMENT, "cuda_graph_stamps+l2_flush+blocking")
        self.assertEqual(stopwatch.protocol(), {"version": 4, "instrument": stopwatch.INSTRUMENT,
                                                "cache": "flushed", "stream": "per_configuration"})

    def test_a_call_that_synchronizes_cannot_be_captured_and_fails_named(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        eager = {"calls": 0}

        def syncs():
            raise RuntimeError("CUDA error: operation not permitted when stream is capturing")

        def launch():
            #: eager, the synchronize is allowed; under the capture (past the warm-up calls) it is refused
            eager["calls"] += 1
            if eager["calls"] > stopwatch.WARMUP_FLOOR:
                syncs()

        with self.assertRaisesRegex(stopwatch.StopwatchError, "cannot be captured into a CUDA graph -- a synchronize or a "
                                                              "host read of device memory .*operation not permitted.* at "
                                                              ".*test_stopwatch.py:[0-9]+ \\(syncs\\)"):
            stopwatch.stopwatch(launch)

    def test_each_capture_error_is_named_by_its_first_error(self):
        from fsla_devtools.timing import stopwatch

        def failed(message):
            try:
                try:
                    raise RuntimeError(message)
                except RuntimeError:
                    raise RuntimeError("operation failed due to a previous error during capture") from None
            except RuntimeError as e:
                return stopwatch.uncapturable(e)

        self.assertIn("a copy from pageable host memory", failed("Cannot copy between CPU and CUDA tensors during CUDA "
                                                                 "graph capture unless the CPU tensor is pinned"))
        self.assertIn("never joined back", failed("CUDA error: cudaErrorStreamCaptureUnjoined"))
        self.assertIn("-- a capture error: RuntimeError: something else", failed("something else"))

    def test_a_capture_of_no_work_fails_named_the_two_stamps_being_no_work(self):
        self.use()
        from fsla_devtools.timing import stopwatch

        #: an empty call leaves the two stamp nodes alone in the graph, which the check leaves out
        for nodes in (0, stopwatch.STAMP_NODES):
            self.nodes = nodes
            with self.assertRaisesRegex(stopwatch.StopwatchError, "captured no work"):
                stopwatch.stopwatch(self.call)
        #: one node of work beside the stamps (a kernel, a copy or a fill) is a capture of work
        self.nodes = stopwatch.STAMP_NODES + 1
        stopwatch.stopwatch(self.call)

    def test_the_breakdown_is_a_separate_traced_replay_never_a_timed_one(self):
        # two kernels overlapping by 2 us and a third after a 10 us gap, in a replay whose span is 250 us
        self.use([(0.0, 5.0), (3.0, 6.0), (16.0, 20.0)])
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        del self.log[:]
        timed()
        self.assertNotIn("trace cuda", self.log, "a timed replay is never traced")
        del self.log[:]
        span, ran = timed.traced()
        # its own replay against a flushed L2, inside the tracing after the warm launch, between its own events (the stamp
        # kernels are in the graph, and dropped by name from the kernels)
        self.assertEqual(self.log, ["flush", "trace cuda", "warm", "record", "replay", "record"])
        # its span is [0, 250] us; the latest kernel end lands at its end, the others keep their distance from it; the
        # warm launch's kernel is not the call's
        self.assertEqual((span, ran), (0.25, [("cuda", 230.0, 235.0), ("cuda", 233.0, 236.0), ("cuda", 246.0, 250.0)]))

    def test_the_warm_launch_is_dropped_by_name_even_when_the_tracer_missed_it(self):
        self.use([(16.0, 20.0)], with_warm=False)
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        _, ran = timed.traced()
        self.assertEqual(ran, [("cuda", 246.0, 250.0)])

    def test_the_breakdown_filters_the_stamp_kernels_of_the_graph(self):
        self.use()
        from fsla_devtools.timing import sm_clock, stopwatch

        def event(name, a, b):
            return types.SimpleNamespace(name=name, device_type="cuda", time_range=types.SimpleNamespace(start=a, end=b))

        events = [event(f"void {sm_clock.KERNEL}(unsigned long*)", 0.0, 1.0), event("work", 2.0, 5.0),
                  event(f"void {sm_clock.KERNEL}(unsigned long*)", 6.0, 7.0)]
        self.assertEqual(stopwatch.launched(events), [("work", 2.0, 5.0)])

    def test_a_traced_replay_that_ran_no_kernel_has_no_breakdown(self):
        self.use([])
        from fsla_devtools.timing import stopwatch

        timed, _ = stopwatch.stopwatch(self.call)
        with self.assertRaisesRegex(stopwatch.StopwatchError, "ran no kernel"):
            timed.traced()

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


class WarmupSettings(unittest.TestCase):
    def setUp(self):
        from fsla_devtools.timing import entry_worker

        self.worker = entry_worker
        self.stack = "cuda limit stack_size"
        self.values = {self.stack: 1024, "mode": False}
        patches = ExitStack()
        self.addCleanup(patches.close)
        patches.enter_context(patch.object(entry_worker.isolation, "snapshot", side_effect=self.values.copy))
        patches.enter_context(patch.object(entry_worker.isolation, "late", return_value=None))
        self.restore = patches.enter_context(patch.object(entry_worker.isolation, "restore", return_value=[]))

    def test_stack_can_grow_on_multiple_eager_calls_and_is_frozen_after_warmup(self):
        warm, around, baseline = self.worker._warm_reads()
        for size in (1024, 1152, 1152, 1408):
            around(lambda size=size: self.values.update({self.stack: size}))
        self.assertEqual(warm["stack_growth"], [{"call": 2, "before": 1024, "after": 1152},
                                               {"call": 4, "before": 1152, "after": 1408}])
        self.assertEqual(warm["stack_bytes"], 1408)
        self.restore.assert_not_called()
        self.worker._stable(baseline)
        self.values[self.stack] = 1536
        with self.assertRaisesRegex(self.worker.Moved, "1408 -> 1536"):
            self.worker._stable(baseline)
        self.restore.assert_called_once_with(baseline, [self.stack])

    def test_decrease_and_mixed_change_still_fail(self):
        _, around, _ = self.worker._warm_reads()
        with self.assertRaisesRegex(self.worker.Moved, "1024 -> 512"):
            around(lambda: self.values.update({self.stack: 512}))
        self.values[self.stack] = 1024
        with self.assertRaisesRegex(self.worker.Moved, "mode"):
            around(lambda: self.values.update({self.stack: 1408, "mode": True}))
        self.assertEqual(self.restore.call_args.args[1], ["mode"])

    def test_growth_in_reset_capture_or_replay_fails(self):
        def grow():
            self.values[self.stack] = 1408
            return (1.0,)

        for phase in ("warm_reset", "capture", "reset", "call"):
            with self.subTest(phase=phase):
                self.values[self.stack] = 1024
                _, around, baseline = self.worker._warm_reads()
                around(lambda: None)
                timed = types.SimpleNamespace(reset=grow if phase == "reset" else None)
                member = self.worker._Member(timed, grow, None, baseline, called=True)
                with self.assertRaisesRegex(self.worker.Moved, "1024 -> 1408"):
                    if phase == "warm_reset":
                        grow()
                        around(lambda: None)
                    elif phase == "capture":
                        grow()
                        self.worker._stable(baseline)
                    else:
                        self.worker._call(member, False)
