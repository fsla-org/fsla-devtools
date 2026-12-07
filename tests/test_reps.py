"""AN ENTRY'S REPS UNDER AN INSTRUMENT (`fsla_devtools.timing.reps`): warmed outside the profiler's region, each rep its reset
(after the first call), its prepare and, where asked, an L2 flush before its launch, each call alone inside the region, then
the entry's collect; an entry without a launch is refused. `torch` is a stand-in that logs, so no test needs a GPU."""
import sys
import types
import unittest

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
        return Timed(call=lambda: (0.0, 0.0, [], []), built={}, instrument="x", launch=lambda: log.append("launch"),
                     reset=lambda: log.append("reset"), **hooks)

    def test_a_rep_is_reset_prepared_and_flushed_outside_the_region_and_its_call_alone_is_inside(self):
        from fsla_devtools.timing.reps import run_reps

        got = run_reps(self.timed(ready=lambda n: self.log.append(f"ready {n}"),
                                  prepare=lambda i: self.log.append(f"prepare {i}"),
                                  collect=lambda out: self.log.append(f"collect {out}")),
                       reps=2, warmup=1, flush=True, out="dir")
        self.assertEqual(got, {"reps": 2, "warmup": 1, "flush": "l2"})
        self.assertEqual(self.log, ["launch", "ready 2", "reset", "prepare 0", "flush", "region", "launch", "end",
                                    "reset", "prepare 1", "flush", "region", "launch", "end", "collect dir"])

    def test_a_profiled_run_is_asked_for_no_flush_and_an_entry_without_a_launch_is_refused(self):
        from fsla_devtools.timing.reps import run_reps

        run_reps(self.timed(), reps=1, warmup=0)
        self.assertEqual(self.log, ["region", "launch", "end"])
        with self.assertRaisesRegex(ValueError, "no launch"):
            run_reps(Timed(call=lambda: None, built={}, instrument="x"), reps=1)


if __name__ == "__main__":
    unittest.main()
