"""THE MEMBERS OF A SESSION KEPT APART (`fsla_devtools.timing.isolation` and the session program,
docs/specs/measurement/timing.md#isolation) on stub entries, no device: for each check, a member that does exactly what
it catches beside one that does not.

- Fault containment: a member that leaves its process's context unusable, at its set-up or in a timed call, fails with its
  error; the process is restarted, the other members set up and warmed again in it and timed on, the rounds already timed
  kept, the restart recorded and each sample's generation named. A fresh process unusable with no member in it, or a
  restart past the bound, fails the session.
- Process-wide settings: a member whose call changes one fails, the setting named, and the worker writes it back (a
  member reading it sees it unchanged); one no writer can set back restarts the process. The set-up's eager warm-up calls
  (before the capture) are read so too, a moved setting failing the set-up, and their drains: three late in a row fail it.
- Work after return: a member whose calls leave the device running past their end, three in a row, fails; one late once
  does not.
- Memory drift: a member whose footprint grows every round is flagged with its growth a round, and fails past the bound.
- Input corruption: a member whose input another member writes fails, the round named; one whose own call and reset write
  its state and output does not.
- The readers themselves on CPU tensors: the settings' snapshot and their writing back; the inputs reached through a
  launch's closure, digested, and a write of one element seen.
`python -m unittest tests.test_isolation`"""
from __future__ import annotations

import functools
import os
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
    def logged(self):
        """The requests the session sends its workers, each with the generation of the process it went to."""
        log, real = [], pool.EntryWorker.ask

        def ask(worker, request, what, answered=False):
            log.append((request["op"], request.get("id"), worker.generation, what))
            return real(worker, request, what, answered)

        patcher = mock.patch.object(pool.EntryWorker, "ask", ask)
        patcher.start()
        self.addCleanup(patcher.stop)
        return log

    def test_setup_and_drop_leave_no_fixture_or_timer_in_the_worker(self):
        doc, members = self.run_session([self.entry("capture", "lifetime", params={"fail": "capture"}),
                                         self.entry("build", "lifetime", params={"fail": "build"}),
                                         self.entry("rejected", "lifetime", binds=("os",)),
                                         self.entry("next", "lifetime")])
        self.assertIn("capture failed", members["//measure:capture"]["error"])
        self.assertIn("build failed", members["//measure:build"]["error"])
        self.assertIn("outside", members["//measure:rejected"]["error"])
        self.assertEqual(members["//measure:next"]["status"], "ok")
        self.assertEqual(doc["restarts"], [])

    def test_a_call_leaves_no_fixture_or_timer_after_drop(self):
        workers = pool.Pool()
        self.addCleanup(workers.close)
        entry = session._read(self.runfiles, self.entry("life", "lifetime"))
        (member,) = session._members([entry], self.runfiles, workers, "run", {}, 1)
        (worker,) = member.workers
        for ident in ("a", "b"):
            self.assertIn("ready", worker.ask({"op": "setup", "id": ident, **member.setup}, "setup"))
            self.assertIn("gpu_ms", worker.ask({"op": "call", "id": ident}, "call"))
            self.assertIn("dropped", worker.ask({"op": "drop", "id": ident}, "drop"))

    def test_a_later_replica_failure_drops_the_first_before_the_next_setup(self):
        log = self.logged()
        with mock.patch.dict(os.environ, FAKE_BIAS_DIR=str(self.tmp)):
            self.run_session([self.entry("once", "once"), self.entry("pid", "pid")], processes_per_bundle=2)
        self.assertEqual([(op, ident) for op, ident, _, _ in log if op in ("setup", "drop")][:4],
                         [("setup", "run-1:0:0"), ("setup", "run-1:0:1"), ("drop", "run-1:0:0"),
                          ("setup", "run-1:1:0")])

    def test_a_member_that_leaves_its_context_unusable_in_a_call_fails_and_its_process_restarts(self):
        log = self.logged()
        # 10 warm-up calls and 3 in round 0: the 14th call faults, in round 1
        doc, members = self.run_session([self.entry("faults", "faults", params={"at": 14}), self.entry("pid", "pid")],
                                         rounds=3)
        faulted, bystander = members["//measure:faults"], members["//measure:pid"]
        self.assertEqual(faulted["status"], "failed")
        self.assertIn(ILLEGAL, faulted["error"])
        self.assertEqual(bystander["status"], "ok")
        (restart,) = doc["restarts"]
        self.assertEqual({k: restart[k] for k in ("member", "process", "phase", "round", "generation")},
                         {"member": faulted["id"], "process": 0, "phase": "timed", "round": 1, "generation": 1})
        self.assertIn(ILLEGAL, restart["why"])
        self.assertGreater(restart["at_s"], 0.0)
        # the rounds timed before the restart are kept, each sample names its process's generation, and the fresh process
        # is another process (the bystander's time is its process's id)
        samples = self.mine(doc, bystander)
        before = {s["gpu_ms"] for s in samples if s["generation"] == 0}
        after = {s["gpu_ms"] for s in samples if s["generation"] == 1}
        self.assertEqual(({s["round"] for s in samples if s["generation"] == 0} >= {0}, len(before), len(after)),
                         (True, 1, 1))
        self.assertNotEqual(before, after)
        self.assertEqual(len(samples), 3 * 3)
        generations = bystander["pooled"]["generations"]
        self.assertEqual([(g["process"], g["generation"]) for g in generations], [(0, 0), (0, 1)])
        self.assertIn(0, generations[0]["rounds"])
        self.assertIn(2, generations[1]["rounds"])
        # in the fresh process the bystander was set up, then warmed again, before its next timed call
        fresh = [(op, what) for op, ident, generation, what in log if generation == 1 and op in ("setup", "call")]
        self.assertEqual(fresh[0][0], "setup")
        self.assertEqual([what for _op, what in fresh[1:1 + 10]], ["warmup"] * 10)
        self.assertEqual(fresh[11], ("call", bystander["id"]))

    def test_a_member_that_leaves_its_context_unusable_at_its_set_up_restarts_the_process_before_any_call(self):
        doc, members = self.run_session([self.entry("fast", "fixed", params={"ms": 0.125}),
                                         self.entry("faults", "faults", params={"at": 0})], processes_per_bundle=2)
        self.assertEqual((members["//measure:fast"]["status"], members["//measure:faults"]["status"]), ("ok", "failed"))
        (restart,) = doc["restarts"]
        self.assertEqual((restart["phase"], restart["round"], restart["process"]), ("setup", None, 0))
        # the member set up before the fault is set up again in the fresh process 0, and timed there alone
        self.assertEqual({(s["process"], s["generation"]) for s in self.mine(doc, members["//measure:fast"])},
                         {(0, 1), (1, 0)})

    def test_a_fresh_process_unusable_with_no_member_in_it_or_a_restart_past_the_bound_fails_the_session(self):
        real = pool.EntryWorker.ask

        def broken(worker, request, what, answered=False):
            if request["op"] == "health":
                return {"unusable": "CUDA error: no CUDA-capable device is detected"}
            return real(worker, request, what, answered)

        entries = [self.entry("faults", "faults", params={"at": 12}), self.entry("fast", "fixed", params={"ms": 0.125})]
        with mock.patch.object(pool.EntryWorker, "ask", broken), \
                self.assertRaisesRegex(session.Refused, "unusable with no member set up in it:\n.*no CUDA-capable"):
            self.run_session(entries)
        with mock.patch.object(session, "MAX_RESTARTS", 0), \
                self.assertRaisesRegex(session.Refused, "past the session's 0 restarts"):
            self.run_session(entries, run="run-2")


class GlobalState(Isolation):
    def test_a_call_that_changes_a_process_wide_setting_fails_naming_it_and_the_setting_is_written_back(self):
        doc, members = self.run_session([self.entry("flips", "flips"), self.entry("reads", "reads_flag")])
        flips, reads = members["//measure:flips"], members["//measure:reads"]
        self.assertEqual(flips["status"], "failed")
        self.assertIn("its call changed process-wide state: torch.backends.cudnn.benchmark False -> True", flips["error"])
        # the member beside it never saw the flag set: every one of its calls ran with it as it was
        self.assertEqual((reads["status"], {s["gpu_ms"] for s in self.mine(doc, reads)}), ("ok", {1.0}))
        self.assertEqual(doc["restarts"], [])

    def test_a_setting_no_writer_can_set_back_restarts_the_process(self):
        doc, members = self.run_session([self.entry("sticks", "sticks"), self.entry("fast", "fixed", params={"ms": 0.125})])
        self.assertEqual(members["//measure:sticks"]["status"], "failed")
        self.assertIn("fake sticky setting 0 -> 1", members["//measure:sticks"]["error"])
        (restart,) = doc["restarts"]
        self.assertIn("could not be written back: fake sticky setting", restart["why"])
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
        self.assertEqual(doc["restarts"], [])

    def test_an_eager_call_that_moves_a_setting_no_writer_can_set_back_restarts_the_process(self):
        doc, members = self.run_session([self.entry("sticks", "sticks_eagerly"),
                                         self.entry("fast", "fixed", params={"ms": 0.125})])
        self.assertIn("fake sticky setting 0 -> 1", members["//measure:sticks"]["error"])
        (restart,) = doc["restarts"]
        self.assertEqual((restart["phase"], members["//measure:fast"]["status"]), ("setup", "ok"))

    def test_eager_calls_that_leave_the_device_running_fail_the_set_up_and_one_late_once_does_not(self):
        doc, members = self.run_session([
            self.entry("lingers", "lingers_eagerly", params={"after_s": [0.002] * 3}),
            self.entry("jitter", "lingers_eagerly", cells=("t16",), params={"after_s": [0.002, 0.00001, 0.002, 0.002]})])
        lingers, jitter = members["//measure:lingers"], members["//measure:jitter"]
        self.assertEqual((lingers["status"], self.mine(doc, lingers)), ("failed", []))
        self.assertIn("work running after its call returned: the device ran 2.000 ms past the call's end (the bound 0.2 ms) "
                      "on 3 of its set-up's eager calls in a row: work on a stream of its own, outside the call's capture",
                      lingers["error"])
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
        self.assertEqual(leaks["footprint"], {"allocated": [3 * MIB, 6 * MIB, 9 * MIB, 12 * MIB],
                                              "reserved": [6 * MIB, 12 * MIB, 18 * MIB, 24 * MIB]})
        self.assertEqual(leaks["leak"], {"bytes_per_round": 3 * MIB, "bytes": 12 * MIB, "rounds": 4})
        self.assertEqual(fast["footprint"], {"allocated": [0] * 4, "reserved": [0] * 4})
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
    def test_a_member_whose_input_another_writes_fails_naming_the_round(self):
        # the vandal's 11th call, its first timed one, writes the victim's input: round 0
        doc, members = self.run_session([self.entry("victim", "victim"),
                                         self.entry("vandal", "vandal", cells=("t16",), params={"at": 11})])
        victim = members["//measure:victim"]
        self.assertEqual(victim["status"], "failed")
        self.assertIn("its inputs changed in round 0 (process 0) though neither its reset nor its call writes them",
                      victim["error"])
        self.assertIn("(64,) float32 on cpu (256 bytes)", victim["error"])
        self.assertEqual(members["//measure:vandal"]["status"], "ok")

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
