"""AN ENTRY'S REPS UNDER AN INSTRUMENT (`fsla_devtools.timing.reps`): warmed outside the profiler's region, each rep its reset
(after the first call), its prepare and, where asked, an L2 flush before its launch, each call alone inside the region, then
the entry's collect; an entry without a launch is refused; one warm-up call traced, the conditions naming the kernel it
launched (`kernels` always, `kernel` where one) and written to the file `WARPLINE_CONDITIONS` names. `torch` is a
stand-in that logs and the tracer a fake, so no test needs a GPU."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from fsla_devtools.timing import Timed


def fake_torch(log):
    profiler = types.SimpleNamespace(start=lambda: log.append("region"), stop=lambda: log.append("end"))
    cuda = types.SimpleNamespace(synchronize=lambda: None, profiler=profiler, current_device=lambda: 0,
                                 get_device_properties=lambda d: types.SimpleNamespace(L2_cache_size=1 << 20))

    class Scrub:
        def zero_(self):
            log.append("flush")

    torch = types.ModuleType("torch")
    torch.cuda, torch.uint8 = cuda, "uint8"
    torch.empty = lambda size, dtype, device: Scrub()
    return torch


class Reps(unittest.TestCase):
    def setUp(self):
        self.log = []
        saved = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch(self.log)
        self.addCleanup(lambda: sys.modules.__setitem__("torch", saved) if saved else sys.modules.pop("torch", None))
        from fsla_devtools.timing import stopwatch

        stopwatch._scrub.clear()

    def timed(self, **hooks):
        log = self.log
        return Timed(launch=lambda: log.append("launch"), built={},
                     reset=lambda: log.append("reset"), **hooks)

    def test_a_rep_is_reset_prepared_and_flushed_outside_the_region_and_its_call_alone_is_inside(self):
        from fsla_devtools.timing.reps import run_reps

        got = run_reps(self.timed(ready=lambda n: self.log.append(f"ready {n}"),
                                  prepare=lambda i: self.log.append(f"prepare {i}"),
                                  collect=lambda out: self.log.append(f"collect {out}")),
                       reps=2, warmup=1, flush=True, out="dir", probe_launch=True, trace=self.tracer(["k"]))
        self.assertEqual(got, {"reps": 2, "warmup": 1, "flush": "l2", "kernels": ["k"], "kernel": "k"})
        self.assertEqual(self.log, ["trace", "launch", "ready 2", "reset", "prepare 0", "flush", "region", "launch", "end",
                                    "reset", "prepare 1", "flush", "region", "launch", "end", "collect dir"])

    def test_a_profiled_run_is_asked_for_no_flush(self):
        from fsla_devtools.timing.reps import run_reps

        run_reps(self.timed(), reps=1, warmup=1, probe_launch=True, trace=self.tracer([]))
        self.assertEqual(self.log, ["trace", "launch", "reset", "region", "launch", "end"])

    def test_the_traced_warm_up_is_the_first_call_and_no_rep(self):
        from fsla_devtools.timing.reps import run_reps

        run_reps(self.timed(), reps=1, warmup=3, probe_launch=True, trace=self.tracer(["k"]))
        self.assertEqual(self.log, ["trace", "launch", "reset", "launch", "reset", "launch", "reset", "region", "launch",
                                    "end"])
        self.log.clear()
        run_reps(self.timed(), reps=1, warmup=0, probe_launch=True, trace=self.tracer(["k"]))
        self.assertEqual(self.log[:2], ["trace", "launch"])
        self.assertEqual(self.log.count("region"), 1)

    def test_one_launched_kernel_is_named_several_are_listed_and_none_is_an_empty_list(self):
        from fsla_devtools.timing.reps import run_reps

        def got(names):
            return run_reps(self.timed(), reps=1, warmup=1, probe_launch=True, trace=self.tracer(names))

        one = got(["void a::k<2>(A)"])
        self.assertEqual((one["kernel"], one["kernels"]), ("void a::k<2>(A)", ["void a::k<2>(A)"]))
        two = got(["a", "b"])
        self.assertNotIn("kernel", two)
        self.assertEqual(two["kernels"], ["a", "b"])
        none = got([])
        self.assertNotIn("kernel", none)
        self.assertEqual(none["kernels"], [])

    def test_without_the_flag_nothing_is_traced_and_no_kernel_is_reported(self):
        from fsla_devtools.timing.reps import run_reps

        def refused(call):
            raise AssertionError("traced without the flag")

        got = run_reps(self.timed(), reps=1, warmup=2, trace=refused)
        self.assertEqual(got, {"reps": 1, "warmup": 2, "flush": None})
        self.assertEqual(self.log, ["launch", "reset", "launch", "reset", "region", "launch", "end"])

    def test_a_tracer_that_fails_never_fails_the_run_and_says_why(self):
        from fsla_devtools.timing.reps import run_reps

        def before(call):
            raise RuntimeError("CUPTI is busy")

        def after(call):
            call()
            raise ValueError("no events")

        for trace, why in ((before, "RuntimeError: CUPTI is busy"), (after, "ValueError: no events")):
            self.log.clear()
            got = run_reps(self.timed(), reps=1, warmup=2, probe_launch=True, trace=trace)
            self.assertEqual(got, {"reps": 1, "warmup": 2, "flush": None, "launch_probe": f"failed: {why}"})
            #: the warm-up is still two calls, the rep one
            self.assertEqual(self.log.count("launch"), 3)
            self.assertEqual(self.log.count("region"), 1)

    def test_a_failure_of_the_entrys_own_call_under_the_tracer_is_the_runs(self):
        from fsla_devtools.timing.reps import run_reps

        def boom():
            raise OSError("launch failed")

        timed = Timed(launch=boom, built={})
        with self.assertRaisesRegex(OSError, "launch failed"):
            run_reps(timed, reps=1, warmup=1, probe_launch=True, trace=lambda call: (call(), [])[1])

    def test_an_entry_that_times_itself_is_refused_by_the_constructor(self):
        """`Timed` takes the launch and never a `call` or an `instrument`: no entry can time itself another way."""
        with self.assertRaisesRegex(TypeError, "call"):
            Timed(call=lambda: (0.0, 0.0, [], []), built={}, launch=lambda: None)
        with self.assertRaisesRegex(TypeError, "instrument"):
            Timed(launch=lambda: None, built={}, instrument="x")
        with self.assertRaisesRegex(TypeError, "launch"):
            Timed(built={})

    def tracer(self, names):
        def trace(call):
            self.log.append("trace")
            call()
            return names

        return trace

    def run_main(self, env, extra=()):
        from fsla_devtools.timing import reps

        conditions = {"reps": 1, "warmup": 1, "flush": None, "kernel": "k"}
        pool = mock.Mock()
        worker = mock.Mock(ask=mock.Mock(return_value={"conditions": conditions}))
        entry = {"cells": ["c"], "executor": "e", "params": {}, "binds": [], "owner": "o"}
        cell = {"name": "n", "data": {}, "params": {}}
        #: main's own imports (the pool, the session's readers) are stand-ins: the test needs no worker
        fakes = {"fsla_devtools.timing.pool": types.SimpleNamespace(Pool=lambda: pool),
                 "fsla_devtools.timing.session": types.SimpleNamespace(
                     _worker=lambda *a: worker, _read=lambda r, p: entry if p == "e.json" else cell)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, env(tmp), clear=False), \
                mock.patch.dict(sys.modules, fakes), contextlib.redirect_stdout(io.StringIO()) as printed:
            if "WARPLINE_CONDITIONS" not in env(tmp):
                os.environ.pop("WARPLINE_CONDITIONS", None)
            code = reps.main(["--runfiles", tmp, "--entry", "e.json", "--reps", "1", *extra, "--out", f"{tmp}/out"])
            self.asked = worker.ask.call_args[0][0]
            written = Path(tmp, "conditions.json")
            return code, json.loads(printed.getvalue()), json.loads(written.read_text()) if written.exists() else None

    def test_main_writes_the_conditions_to_the_file_the_environment_names(self):
        code, printed, written = self.run_main(lambda tmp: {"WARPLINE_CONDITIONS": f"{tmp}/conditions.json"})
        self.assertEqual((code, written), (0, printed))
        self.assertEqual(written["kernel"], "k")

    def test_the_flag_reaches_the_worker_only_where_given(self):
        self.run_main(lambda tmp: {})
        self.assertFalse(self.asked["probe_launch"])
        self.run_main(lambda tmp: {}, extra=["--probe-launch"])
        self.assertTrue(self.asked["probe_launch"])

    def test_main_writes_no_file_where_the_environment_names_none(self):
        code, printed, written = self.run_main(lambda tmp: {})
        self.assertEqual((code, written), (0, None))
        self.assertEqual(printed["kernel"], "k")


if __name__ == "__main__":
    unittest.main()
