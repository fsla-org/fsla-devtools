"""The timing session's memory pass, and the members of a session kept apart on the device
(docs/specs/measurement/timing.md#isolation: a member that leaves its context unusable, one that leaves work running after
its call, one that leaves its own stream the current one, one that leaks, one whose input another writes, each beside one
that does none of these, every call timed by the real stopwatch), which read the device: they run on a platform with a
device (`//tests:device_session`, which needs `gpu_device` and is tagged `gpu`): in the hermetic sandbox with the driver
mounted, here.
`python -m unittest discover -s tests -p 'device_*.py'`"""
from __future__ import annotations

import unittest

from test_session import STAMP, SessionCase

from fsla_devtools.timing import session


class MemoryPass(SessionCase):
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


class MembersKeptApart(SessionCase):
    def device_entry(self, name: str, executor: str, cell: str = "t8", params=None) -> str:
        return self.entry(name, executor, cells=(cell,), params=params, binds=("fake_device_entries",),
                          module="fake_device_entries")

    def run_session(self, entries, **manifest):
        doc, _semantics, _provenance = self.measure({**self.manifest(entries), "trace": [], **manifest})
        return doc, {m["owner"]: m for m in doc["members"]}

    def test_a_member_that_stores_to_an_illegal_address_fails_and_its_process_restarts_the_other_timed_on(self):
        # 10 warm-up calls and 3 in round 0: the 14th call stores to address 0, in round 1
        doc, members = self.run_session([self.device_entry("faults", "faults", params={"at": 14}),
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
        # the vandal's 11th call, its first timed one, writes the victim's input: round 0
        doc, members = self.run_session([self.device_entry("scales", "scales"),
                                         self.device_entry("lingers", "lingers", cell="t16"),
                                         self.device_entry("moves", "moves_stream"),
                                         self.device_entry("leaks", "leaks", cell="t16"),
                                         self.device_entry("victim", "victim"),
                                         self.device_entry("vandal", "vandal", cell="t16", params={"at": 11})], rounds=4)
        self.assertEqual(members["//measure:scales"]["status"], "ok")
        self.assertNotIn("leak", members["//measure:scales"])
        self.assertIn("work running after its call returned", members["//measure:lingers"]["error"])
        self.assertIn("torch.cuda.current_stream", members["//measure:moves"]["error"])
        leaks = members["//measure:leaks"]
        self.assertEqual(leaks["status"], "ok")
        self.assertEqual(leaks["leak"]["bytes_per_round"], 3 * (1 << 20))
        self.assertIn("its inputs changed in round 0", members["//measure:victim"]["error"])
        self.assertEqual(members["//measure:vandal"]["status"], "ok")
        self.assertEqual(doc["restarts"], [])


if __name__ == "__main__":
    unittest.main()
