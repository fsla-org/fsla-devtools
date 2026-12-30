"""Process isolation, setup failure, device health and storage checks with host stand-ins."""
from __future__ import annotations

import functools
import types
import unittest
from unittest import mock

from test_session import SessionCase

from fsla_devtools.timing import isolation, pool, session

MIB = 1 << 20
#: the error the faulting stub raises (`ILLEGAL`)
ILLEGAL = "CUDA error: an illegal memory access was encountered"


class Isolation(SessionCase):
    def run_session(self, entries, run="run-1", **manifest):
        doc, _semantics, _provenance = self.measure({**self.manifest(entries), **manifest}, run=run)
        return doc, {m["owner"]: m for m in doc["members"]}

    def mine(self, doc, member):
        return [s for s in doc["samples"] if s["member"] == member["id"]]


class Containment(Isolation):
    def test_setup_and_drop_leave_no_fixture_or_timer_in_the_worker(self):
        doc, members = self.run_session([self.entry("capture", "lifetime", params={"fail": "capture"}),
                                         self.entry("build", "lifetime", params={"fail": "build"}),
                                         self.entry("rejected", "lifetime", binds=("os",)),
                                         self.entry("next", "lifetime")])
        self.assertIn("capture failed", members["//measure:capture"]["error"])
        self.assertIn("build failed", members["//measure:build"]["error"])
        self.assertIn("outside", members["//measure:rejected"]["error"])
        self.assertEqual(members["//measure:next"]["status"], "ok")

    def test_worker_exits_before_another_configuration_starts(self):
        exited = []
        real = pool.EntryWorker.close

        def close(worker, ask=True):
            real(worker, ask)
            exited.append(worker.process.pid)
            self.assertFalse(worker.alive)

        start = pool.EntryWorker.__init__
        active = []

        def create(worker, *args, **kwargs):
            self.assertEqual(active, exited)
            start(worker, *args, **kwargs)
            active.append(worker.process.pid)

        with mock.patch.object(pool.EntryWorker, "close", close), mock.patch.object(pool.EntryWorker, "__init__", create):
            self.run_session([self.entry("two", "pid", cells=("t8", "t16")),
                              self.entry("other", "pid")], processes_per_member=2)
        self.assertEqual(active, exited)
        self.assertEqual(len(active), 6)

    def test_faulted_context_is_released_and_other_members_finish(self):
        for at in (0, 14):
            doc, members = self.run_session([self.entry("faults", "faults", params={"at": at}),
                                              self.entry("peer", "pid")], rounds=3, run=f"run-{at}")
            self.assertIn(ILLEGAL, members["//measure:faults"]["error"])
            self.assertEqual(members["//measure:peer"]["status"], "ok")
            self.assertEqual(len(self.mine(doc, members["//measure:peer"])), 9)


class GlobalState(Isolation):
    def test_a_call_that_changes_a_process_wide_setting_fails_naming_it_and_the_setting_is_written_back(self):
        doc, members = self.run_session([self.entry("flips", "flips"), self.entry("reads", "reads_flag")])
        flips, reads = members["//measure:flips"], members["//measure:reads"]
        self.assertEqual(flips["status"], "failed")
        self.assertIn("its call changed process-wide state: torch.backends.cudnn.benchmark False -> True", flips["error"])
        # the member beside it never saw the flag set: every one of its calls ran with it as it was
        self.assertEqual((reads["status"], {s["gpu_ms"] for s in self.mine(doc, reads)}), ("ok", {1.0}))

    def test_a_setting_no_writer_can_set_back_is_contained(self):
        doc, members = self.run_session([self.entry("sticks", "sticks"), self.entry("fast", "fixed", params={"ms": 0.125})])
        self.assertEqual(members["//measure:sticks"]["status"], "failed")
        self.assertIn("fake sticky setting 0 -> 1", members["//measure:sticks"]["error"])
        self.assertEqual(members["//measure:fast"]["status"], "ok")


class EagerWarmUp(Isolation):
    """The set-up's eager warm-up calls, before the capture, read as a call is: a replay runs no host code, so they are where
    a member's code moves a setting or leaves work outside its stream."""

    def test_an_eager_call_that_changes_a_process_wide_setting_fails_its_set_up_and_the_setting_is_written_back(self):
        doc, members = self.run_session([self.entry("flips", "flips_eagerly"), self.entry("reads", "reads_flag")])
        flips, reads = members["//measure:flips"], members["//measure:reads"]
        self.assertEqual(flips["status"], "failed")
        self.assertIn("its call changed process-wide state: torch.backends.cudnn.benchmark False -> True", flips["error"])
        self.assertEqual(self.mine(doc, flips), [])
        self.assertEqual((reads["status"], {s["gpu_ms"] for s in self.mine(doc, reads)}), ("ok", {1.0}))

    def test_an_eager_call_that_moves_a_setting_no_writer_can_set_back_is_contained(self):
        doc, members = self.run_session([self.entry("sticks", "sticks_eagerly"),
                                         self.entry("fast", "fixed", params={"ms": 0.125})])
        self.assertIn("fake sticky setting 0 -> 1", members["//measure:sticks"]["error"])
        self.assertEqual(members["//measure:fast"]["status"], "ok")

    def test_eager_calls_that_leave_the_device_running_fail_the_set_up_and_one_late_once_does_not(self):
        doc, members = self.run_session([
            self.entry("lingers", "lingers_eagerly", params={"after_s": [0.002] * 3}),
            self.entry("jitter", "lingers_eagerly", cells=("t16",), params={"after_s": [0.002, 0.00001, 0.002, 0.002]})])
        lingers, jitter = members["//measure:lingers"], members["//measure:jitter"]
        self.assertEqual((lingers["status"], self.mine(doc, lingers)), ("failed", []))
        self.assertIn("outside the call's capture", lingers["error"])
        self.assertEqual(jitter["status"], "ok")


class WorkAfterReturn(Isolation):
    def test_a_member_whose_calls_leave_the_device_running_fails_and_one_late_once_does_not(self):
        doc, members = self.run_session([
            self.entry("lingers", "lingers", params={"after_s": [0.002]}),
            self.entry("jitter", "lingers", cells=("t16",), params={"after_s": [0.002, 0.00001, 0.00001]}),
            self.entry("prompt", "lingers", cells=("t8",), params={"after_s": [0.00001]})])
        self.assertEqual(members["//measure:lingers"]["status"], "failed")
        self.assertIn("work running after its call returned: the device ran 2.000 ms past the call's end",
                      members["//measure:lingers"]["error"])
        self.assertEqual((members["//measure:jitter"]["status"], members["//measure:prompt"]["status"]), ("ok", "ok"))


class MemoryDrift(Isolation):
    def test_a_footprint_that_grows_every_round_is_flagged_with_its_growth_a_round(self):
        doc, members = self.run_session([self.entry("leaks", "leaks", params={"bytes": MIB}),
                                         self.entry("fast", "fixed", params={"ms": 0.125})], rounds=4)
        leaks, fast = members["//measure:leaks"], members["//measure:fast"]
        self.assertEqual(leaks["status"], "ok")
        # 3 calls a round, 1 MiB each: allocated grows 3 MiB a round (the stand-in reserves twice that)
        self.assertEqual(leaks["workers"][0]["footprint"], {"allocated": [3 * MIB, 6 * MIB, 9 * MIB, 12 * MIB],
                                              "reserved": [6 * MIB, 12 * MIB, 18 * MIB, 24 * MIB]})
        self.assertEqual(leaks["leak"], {"bytes_per_round": 3 * MIB, "bytes": 12 * MIB, "rounds": 4})
        self.assertEqual(fast["workers"][0]["footprint"], {"allocated": [0] * 4, "reserved": [0] * 4})
        self.assertNotIn("leak", fast)

    def test_a_steady_leak_past_the_bound_fails_the_member(self):
        with mock.patch.object(session, "LEAK_BOUND_BYTES", 5 * MIB):
            doc, members = self.run_session([self.entry("leaks", "leaks", params={"bytes": MIB}),
                                             self.entry("fast", "fixed", params={"ms": 0.125})], rounds=4)
        leaks = members["//measure:leaks"]
        self.assertEqual(leaks["status"], "failed")
        self.assertIn("its allocator footprint grows 3145728 bytes a round: 9437184 bytes over its 3 rounds", leaks["error"])
        self.assertEqual(members["//measure:fast"]["status"], "ok")


class InputCorruption(Isolation):
    def test_unexpected_input_write_after_warmup_is_detected(self):
        _, members = self.run_session([self.entry("victim", "victim", params={"at": 11}), self.entry("other", "pid")])
        self.assertIn("its inputs changed in round 0", members["//measure:victim"]["error"])
        self.assertEqual(members["//measure:other"]["status"], "ok")

    def test_a_member_whose_own_call_and_reset_write_its_state_and_output_is_not_flagged(self):
        _doc, members = self.run_session([self.entry("victim", "victim"),
                                          self.entry("fast", "fixed", params={"ms": 0.125})], rounds=3)
        self.assertEqual(members["//measure:victim"]["status"], "ok")


class Readers(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch

    def test_a_snapshot_names_each_setting_that_moved_and_writing_back_restores_it(self):
        torch = self.torch
        before = isolation.snapshot()
        self.assertIn("torch.backends.cudnn.benchmark", before)
        self.addCleanup(isolation.restore, before, list(before))
        torch.set_default_dtype(torch.float64)
        torch.backends.cudnn.benchmark = not torch.backends.cudnn.benchmark
        moved = isolation.changed(before, isolation.snapshot())
        self.assertEqual(sorted(c["setting"] for c in moved), ["torch.backends.cudnn.benchmark", "torch.get_default_dtype"])
        self.assertEqual(isolation.restore(before, [c["setting"] for c in moved]), [])
        self.assertEqual(isolation.changed(before, isolation.snapshot()), [])
        self.assertIsNone(isolation.unusable(), "a process with no device context has none to poison")
        self.assertIsNone(isolation.footprint())

    def test_the_inputs_are_reached_through_a_launchs_closure_and_a_write_of_one_element_moves_their_digest(self):
        torch = self.torch
        data, weights, state = torch.arange(1000, dtype=torch.float32), torch.ones(3, dtype=torch.uint8), torch.zeros(2)
        holder = types.SimpleNamespace(weights=weights)

        def kernel(x, scale, *, by):
            return x.sum() * scale + by.weights.sum()

        def reset():
            state.zero_()

        timed = types.SimpleNamespace(launch=functools.partial(kernel, data, 2.0, by=holder), reset=reset)
        inputs = isolation.Inputs(timed)
        self.assertEqual(sorted(inputs.names), ["(1000,) float32 on cpu (4000 bytes)", "(2,) float32 on cpu (8 bytes)",
                                                "(3,) uint8 on cpu (3 bytes)"])
        self.assertEqual(inputs.digests(), inputs.baseline)
        self.assertEqual(inputs.changed(), [])
        data[999] += 1
        self.assertEqual(inputs.changed(), ["(1000,) float32 on cpu (4000 bytes)"])
        data[999] -= 1
        data[[3, 4]] = data[[4, 3]]
        self.assertEqual(inputs.changed(), ["(1000,) float32 on cpu (4000 bytes)"], "the digest weighs each word's place")
        # a storage the member's own reset or call writes is left out of the check
        inputs.written.add(inputs.names.index("(1000,) float32 on cpu (4000 bytes)"))
        self.assertEqual(inputs.changed(), [])

    def test_a_storage_over_many_chunks_digests_as_one(self):
        torch = self.torch
        data = torch.arange(2 * isolation.CHUNK + 5, dtype=torch.int64)
        inputs = isolation.Inputs(types.SimpleNamespace(launch=lambda: data.sum(), reset=None))
        # each word i weighs i x K + 1: the sum over i < n of i (i K + 1), in closed form
        k, n = isolation._K, data.numel()
        self.assertEqual(inputs.baseline, [(k * (n - 1) * n * (2 * n - 1) // 6 + n * (n - 1) // 2) % (1 << 64)])


if __name__ == "__main__":
    unittest.main()
