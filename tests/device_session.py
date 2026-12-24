"""The timing session's memory pass; the stopwatch on the device (docs/specs/measurement/timing.md#the-stopwatch: a
two-kernel call's GPU time is its replay's span, the gap between its kernels included; a call that synchronizes cannot be
captured and fails its member; a session traces nothing unless asked, and a traced session's time is its untraced
replays'); and the members of a session kept apart on the device (docs/specs/measurement/timing.md#isolation: a member
that leaves its context unusable, one that leaves work running after its call, one that leaves its own stream the current
one, one that leaks, one whose input another writes, each beside one that does none of these, every call timed by the real
stopwatch), which read the device: they run on a platform with a device (`//tests:device_session`, which needs
`gpu_device` and is tagged `gpu`): in the hermetic sandbox with the driver mounted, here.
`python -m unittest discover -s tests -p 'device_*.py'`"""
from __future__ import annotations

import unittest

from test_session import STAMP, SessionCase

from fsla_devtools.timing import session, stopwatch


class MemoryPass(SessionCase):
    def test_eager_and_graph_high_water_and_isolation(self):
        def entry(name, executor, **kwargs):
            return self.entry(name, executor, binds=("fake_device_entries",), module="fake_device_entries", **kwargs)

        entries = [entry("measured", "memory_sample", cells=("t8", "t16")), entry("sync", "syncs"),
                   entry("growth", "memory_sample", params={"retain": True})]
        out, semantics, _ = self.measure({"session": "//measure:memory", "mode": "memory", "calls": 3,
                                         "label": "@ws//measure:memory", "entries": entries})
        a, b, sync, growth = out["rows"]
        self.assertEqual(out["protocol"], semantics["protocol"])
        self.assertNotEqual(a["built"]["pid"], b["built"]["pid"])
        unit = 1 << 20
        for row in (a, b):
            self.assertEqual(row["status"], "ok", row)
            inv = row["built"]["inventory"]
            self.assertEqual(inv["physical_bytes"], {"inputs": unit, "workspace": 0, "parameters": 0})
            self.assertEqual(inv["logical_bytes"]["inputs"], 4)
            self.assertEqual(inv["shared"], [{"bytes": unit, "categories": ["inputs", "workspace"]}])
            self.assertEqual(row["outside_allocator_bytes"], 8192)
            self.assertEqual(row["incremental_peak_bytes"], 3 * unit)
            self.assertEqual(row["drift_bytes"], 0)
            self.assertEqual(len(row["eager"]), 3)
            for sample in row["eager"]:
                self.assertEqual(sample["returned_storage_bytes"], unit)
                self.assertEqual(sample["live"]["allocated"] - sample["after_release"]["allocated"], unit)
            self.assertEqual(row["graph_status"], "ok", row.get("graph_error"))
            self.assertEqual(len(row["replay"]), 3)
            self.assertGreaterEqual(row["capture"]["incremental"]["allocated"], 3 * unit)
            self.assertGreaterEqual(row["graph_reserved_delta_bytes"], 3 * unit)
            self.assertEqual(row["replay_incremental_peak_bytes"], 0)
            self.assertLess(row["after_graph_release"]["reserved"], row["capture"]["live"]["reserved"])
            self.assertLess(row["residual_bytes"], unit)
        self.assertEqual((sync["status"], sync["graph_status"], sync["graph_phase"]), ("ok", "failed", "capture"))
        self.assertEqual(growth["drift_bytes"], 3 * unit)

    def test_the_memory_pass_takes_each_member_alone_and_records_one_that_cannot_set_up(self):
        manifest = {"session": "//measure:memory", "mode": "memory", "calls": 5, "label": "@ws//measure:memory",
                    "entries": [self.entry("fast", "fixed", params={"ms": 1.0}), self.entry("unbuilt", "unbuilt")]}
        out, semantics, provenance = self.measure(manifest)
        self.assertEqual([(r["owner"], r["status"]) for r in out["rows"]],
                         [("//measure:fast", "ok"), ("//measure:unbuilt", "failed")])
        self.assertEqual((out["rows"][0]["calls"], semantics["calls"], semantics["mode"]), (5, 5, "memory"))
        self.assertEqual(provenance["checkouts"]["//measure:fast"], STAMP)
        with self.assertRaisesRegex(session.Refused, "no member"):
            self.measure({**manifest, "entries": [manifest["entries"][1]]})


class DeviceCase(SessionCase):
    def device_entry(self, name: str, executor: str, cell: str = "t8", params=None) -> str:
        return self.entry(name, executor, cells=(cell,), params=params, binds=("fake_device_entries",),
                          module="fake_device_entries")

    def run_session(self, entries, **manifest):
        doc, _semantics, _provenance = self.measure({**self.manifest(entries), **manifest})
        return doc, {m["owner"]: m for m in doc["members"]}


class Stopwatch(DeviceCase):
    def test_a_two_kernel_calls_time_is_its_replays_span_the_gap_between_its_kernels_included(self):
        doc, members = self.run_session([self.device_entry("two", "two_kernels")], trace=["cuda"], rounds=8)
        two = members["//measure:two"]
        self.assertEqual((two["status"], two["instrument"], doc["trace"]), ("ok", stopwatch.INSTRUMENT, ["cuda"]))
        b = two["pooled"]["breakdown"]
        self.assertEqual(len(b["kernels"]), 2)
        first, second = b["kernels"]
        busy_us = stopwatch.busy([(k["start_us"], k["end_us"]) for k in b["kernels"]])
        # a replay's span brackets its kernels, from the first one's start (at or after 0, within the events' resolution
        # and the medians') to the last one's end (the span's end), the gap between them inside it: no kernel runs there,
        # nor before the first -- time the span holds and the kernels' union does not
        self.assertGreaterEqual(first["start_us"], -1.0)
        self.assertGreaterEqual(second["start_us"], first["end_us"])
        self.assertGreater(b["idle_us"], 0.0)
        self.assertAlmostEqual(b["span_us"] - b["idle_us"], busy_us, places=3)
        # the timed replays' GPU time is the same span: the untraced replays' median beside the traced ones'
        gpu_us = two["pooled"]["gpu_ms"] * 1000.0
        self.assertAlmostEqual(gpu_us, b["span_us"], delta=0.05 * b["span_us"])
        print(f"two kernels: GPU {gpu_us:.2f} us; traced span {b['span_us']:.2f} us, kernels busy {busy_us:.2f} us, "
              f"{first['start_us']:.2f}-{first['end_us']:.2f} and {second['start_us']:.2f}-{second['end_us']:.2f} us")

    def test_a_call_that_synchronizes_cannot_be_captured_and_fails_its_member_the_other_timed_on(self):
        doc, members = self.run_session([self.device_entry("syncs", "syncs"),
                                         self.device_entry("scales", "scales", cell="t16")])
        syncs = members["//measure:syncs"]
        self.assertEqual(syncs["status"], "failed")
        self.assertIn("cannot be captured into a CUDA graph -- a synchronize or a host read of device memory", syncs["error"])
        self.assertIn("(launch)", syncs["error"])
        self.assertEqual(members["//measure:scales"]["status"], "ok")
        self.assertEqual(doc["restarts"], [])

    def test_a_session_traces_nothing_unless_asked_and_a_traced_sessions_time_is_its_untraced_replays(self):
        # 24 calls a session: a median a stray slow replay (a tenth of them run 15% long, here) does not move
        doc, members = self.run_session([self.device_entry("two", "two_kernels")], rounds=8)
        plain = members["//measure:two"]
        self.assertEqual((doc["trace"], plain["pooled"]["breakdown"]), ([], None))
        self.assertFalse([s for s in doc["samples"] if "kernels" in s or "traced_ms" in s])
        doc, members = self.run_session([self.device_entry("two", "two_kernels")], trace=["cuda"], rounds=8, run="run-2")
        traced = members["//measure:two"]
        # each timed call's sample holds its own GPU time and, apart, its traced replay's span and kernels: two replays
        samples = [s for s in doc["samples"] if s["member"] == traced["id"]]
        self.assertTrue(all(len(s["kernels"]) == 2 and s["traced_ms"] > 0 for s in samples))
        # the tracing adds nothing to the time: the traced session's time is its untraced replays', as the plain one's
        self.assertAlmostEqual(traced["pooled"]["gpu_ms"], plain["pooled"]["gpu_ms"],
                               delta=0.05 * plain["pooled"]["gpu_ms"])


class MembersKeptApart(DeviceCase):
    def test_a_member_that_stores_to_an_illegal_address_fails_and_its_process_restarts_the_other_timed_on(self):
        # its runs counted on the device: 10 eager calls at its set-up, 10 warm-up replays and 3 in round 0 -- the 24th
        # stores to address 0, in round 1
        doc, members = self.run_session([self.device_entry("faults", "faults", params={"at": 24}),
                                         self.device_entry("scales", "scales", cell="t16")], rounds=3)
        faulted, bystander = members["//measure:faults"], members["//measure:scales"]
        self.assertEqual(faulted["status"], "failed")
        self.assertIn("illegal memory access", faulted["error"])
        (restart,) = doc["restarts"]
        self.assertEqual((restart["member"], restart["phase"], restart["round"], restart["generation"]),
                         (faulted["id"], "timed", 1, 1))
        self.assertEqual(bystander["status"], "ok")
        samples = [s for s in doc["samples"] if s["member"] == bystander["id"]]
        self.assertEqual(len(samples), 3 * 3)
        self.assertEqual({s["generation"] for s in samples if s["round"] == 0}, {0})
        self.assertEqual({s["generation"] for s in samples if s["round"] == 2}, {1})

    def test_work_after_return_a_moved_stream_a_leak_and_a_written_input_are_each_their_members_failure(self):
        # the vandal's every call writes the victim's input, its set-up's eager calls first: found at round 0's end
        doc, members = self.run_session([self.device_entry("scales", "scales"),
                                         self.device_entry("lingers", "lingers", cell="t16"),
                                         self.device_entry("moves", "moves_stream"),
                                         self.device_entry("leaks", "leaks", cell="t16"),
                                         self.device_entry("victim", "victim"),
                                         self.device_entry("vandal", "vandal", cell="t16")], rounds=4)
        self.assertEqual(members["//measure:scales"]["status"], "ok")
        self.assertNotIn("leak", members["//measure:scales"])
        # work on a stream of its own runs past its eager calls, outside its capture: its set-up fails
        self.assertIn("work running after its call returned", members["//measure:lingers"]["error"])
        self.assertIn("outside the call's capture", members["//measure:lingers"]["error"])
        self.assertIn("torch.cuda.current_stream", members["//measure:moves"]["error"])
        leaks = members["//measure:leaks"]
        self.assertEqual(leaks["status"], "ok")
        self.assertEqual(leaks["leak"]["bytes_per_round"], 3 * (1 << 20))
        self.assertIn("its inputs changed in round 0", members["//measure:victim"]["error"])
        self.assertEqual(members["//measure:vandal"]["status"], "ok")
        self.assertEqual(doc["restarts"], [])


if __name__ == "__main__":
    unittest.main()
