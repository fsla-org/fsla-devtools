"""The store's contract, on a temporary backend (no GPU): a sample's folder its producing target's label, one file a
sample named by its run and written once (no lock, no rewrite), its semantics and their key in it, an output file
moved in with the parts its execution wrote, a checkout's identity or a failure to read it, a timing refused without a
commit, no machine path in anything written -- a path in someone's home directory, refused at the door, while a system
path is kept and a stored sample is checked for its consistency alone. `python -m unittest tests.test_results_store`"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fsla_devtools import config
from fsla_devtools.results import Store, backend, check, checkout, key, label_path, labels, outputs, portable

#: a home-directory prefix, joined so this file carries none
HOME = "/".join(("", "home", "someone"))
#: a rented box's container checkout: no home directory, still a path on one machine (audit C4)
BOX = "/".join(("", "root", "work", "fsla"))
COMMITTED = {"checkouts": {"tip": {"checkout": "tip", "git_sha": "a" * 40, "diff_sha256": None}}}
LABEL = "@fsla//tool/sub:store_it"


class StoreContract(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = Store(LABEL, self.root)
        self.runs = iter(f"20261127T0000{i:02d}Z-test{i}" for i in range(60))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def put(self, semantics, store=None, **kwargs):
        return (store or self.store).put(semantics, run=next(self.runs), **kwargs)

    def test_a_label_is_its_folder_and_every_sample_is_its_own_file_newest_first(self) -> None:
        self.assertEqual(label_path("@fsla//measure/lab:add_rate.run"), Path("fsla/measure/lab/add_rate.run"))
        self.assertEqual(label_path("@fsla//:census"), Path("fsla/census"))
        #: a target's name in Bazel's own characters: a bench session over an arm with parameters
        self.assertEqual(label_path("@fsla_bench//measure:session_dec-h2_layer_decode+flash@decode,h=256x4"),
                         Path("fsla_bench/measure/session_dec-h2_layer_decode+flash@decode,h=256x4"))
        for bad in ("fsla/x", "//measure:x", "@fsla//a/../b:x", "@Fsla//a:x", "@fsla//a:b/c", "@fsla//a:b c",
                    "@fsla//a:b'c", "@fsla//a:b:c"):
            with self.assertRaises(ValueError):
                Store(bad, self.root)
        sem = {"cell": "a", "binary": "b1"}
        first = self.put(sem, output={"ms": 1.0}, provenance={"git_sha": "x"}, wall_s=0.5)
        self.put(sem, error="boom")
        self.put({"cell": "b"}, output={"ms": 3.0})
        last = self.put(sem, output={"ms": 2.0})
        self.assertEqual(self.store.dir, self.root / "fsla/tool/sub/store_it")
        self.assertEqual(sorted(p.name for p in self.store.dir.glob("*.json")), [f"{r}.json" for r in
                         sorted(s["run"] for s in self.store.samples())])
        self.assertEqual([s["ok"] for s in self.store.samples(key(sem))], [True, False, True])
        self.assertEqual(self.store.samples(key(sem))[0]["run"], last["run"])
        self.assertEqual((first["key"], first["semantics"], first["label"]), (key(sem), sem, LABEL))
        self.assertIn("host", first["provenance"])
        self.assertEqual(json.loads(self.store.output(self.store.samples(key(sem))[0]).read_text()), {"ms": 2.0})
        self.assertEqual(labels(self.root), [LABEL])
        self.assertEqual(check(self.root), [])
        self.assertEqual(list(self.root.rglob("*.lock")), [])

    def test_a_sample_is_written_once_and_never_again(self) -> None:
        self.store.put({"cell": "a"}, output=1, run="20261127T000000Z-once")
        with self.assertRaises(FileExistsError):
            self.store.put({"cell": "a"}, output=2, run="20261127T000000Z-once")
        with self.assertRaisesRegex(ValueError, "is not"):
            self.store.put({"cell": "a"}, output=2, run="tuesday")
        self.assertEqual(json.loads(self.store.output(self.store.samples()[0]).read_text()), 1)

    def test_checkpoint_is_recorded_only_after_release_verification(self):
        from fsla_devtools.graph import front_door, platforms
        from fsla_devtools.results import artifacts, store_step

        run = next(self.runs)
        base = self.root / ".bazel/bin/tool/sub"
        source = base / "store_it.sample.product"
        source.mkdir(parents=True)
        weights = source / "weights.pt"
        weights.write_bytes(b"original")
        descriptor = artifacts.checkpoint(weights)
        (source / "out.json").write_text(json.dumps(descriptor))
        store_step.write_sample(source, label=LABEL, semantics={"step": 1}, provenance=COMMITTED, run=run,
                                artifacts={weights.name: descriptor}, output="out.json")
        records = self.root / "records"
        records.mkdir()
        receipt = base / "store_it.stored.json"
        original = weights.rename(self.root / "input.pt")
        weights.symlink_to(original)
        store_step.main(["--release", "--records", str(records), "--receipt", str(receipt), str(source)])
        self.assertEqual(list(records.iterdir()), [])
        signal = self.root / "build.json"
        signal.write_text(json.dumps({"id": {"targetCompleted": {"label": "//tool/sub:store_it"}},
                                      "completed": {"success": True, "tag": ["checkpoint-release"]}}) + "\n")
        args = (signal, self.root, ["//tool/sub:store_it"])
        with mock.patch.object(platforms, "results_mount", return_value=(str(records), "records")), \
                mock.patch.object(artifacts, "publish") as publish:
            with self.assertRaisesRegex(ValueError, "explicitly named"):
                front_door.publish_releases(signal, self.root, ["//..."])
            with self.assertRaisesRegex(ValueError, "regular checkpoint"):
                front_door.publish_releases(*args)
            publish.assert_not_called()
            weights.unlink()
            original.rename(weights)
            publish.side_effect = RuntimeError("upload failed")
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                front_door.publish_releases(*args)
            self.assertEqual(list(records.iterdir()), [])
            publish.side_effect = None
            publish.return_value = dict(descriptor, asset_id=42)
            self.assertEqual(front_door.publish_releases(*args), [LABEL])
            self.assertEqual(front_door.publish_releases(*args), [LABEL])
            self.assertEqual(publish.call_count, 2)
        row = Store(LABEL, records).samples()[0]
        self.assertEqual(row["artifacts"]["weights.pt"], dict(descriptor, asset_id=42))
        self.assertFalse(list(records.rglob("*.pt")))
        self.assertEqual(check(records), [])

    def test_release_asset_is_content_addressed_and_downloaded_before_reuse(self):
        from fsla_devtools.results import artifacts

        weights = self.root / "weights.pt"
        weights.write_bytes(b"original")
        descriptor = artifacts.checkpoint(weights)
        asset = {"name": descriptor["sha256"] + ".pt", "state": "uploaded", "id": 123,
                 "size": weights.stat().st_size, "browser_download_url": descriptor["url"]}
        release = {"id": 1, "assets": []}

        def upload(*args):
            release["assets"].append(asset)

        with mock.patch.object(artifacts, "_release", return_value=release), \
                mock.patch.object(artifacts, "_api", side_effect=upload) as api, \
                mock.patch.object(artifacts, "_download", side_effect=lambda a, p: p.write_bytes(b"original")) as fetch:
            for _ in range(2):
                self.assertEqual(artifacts.publish(weights, descriptor)["asset_id"], 123)
            self.assertEqual(api.call_count, 1)
            fetch.side_effect = lambda a, p: p.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                artifacts.publish(weights, descriptor)
            weights.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                artifacts.publish(weights, descriptor)
            self.assertEqual(fetch.call_count, 3)

    def test_unless_stored_asks_the_label_whether_it_holds_the_outcome(self) -> None:
        """A build output stored again stores nothing; a changed output, or a failure not yet held, is a new sample."""
        sem = {"source": "//:manifest", "inputs": {"//:library": "a"}}
        src = self.root / "m.json"
        src.write_text('{"a": 1}\n')
        self.assertIsNotNone(self.put(sem, output_file=src, unless_stored=True))
        src.write_text('{"a": 1}\n')
        self.assertIsNone(self.put(sem, output_file=src, unless_stored=True))
        self.assertTrue(src.exists())
        src.write_text('{"a": 2}\n')
        self.assertIsNotNone(self.put(sem, output_file=src, unless_stored=True))
        self.assertIsNotNone(self.put(sem, error="refused: no device", unless_stored=True))
        self.assertIsNone(self.put(sem, error="refused: no device", unless_stored=True))
        self.put(sem, output={"a": 3})
        self.assertIsNone(self.put(sem, output={"a": 3}, unless_stored=True))
        self.assertEqual(len(self.store.samples(key(sem))), 4)

    def test_an_output_file_is_moved_in_with_its_suffix_and_a_failure_has_none(self) -> None:
        src = self.root / "capture.csv"
        src.write_text("a,b\n")
        sample = self.put({"cell": "c"}, output_file=src)
        self.assertEqual(sample["output"], f"{sample['run']}/output.csv")
        self.assertFalse(src.exists())
        failed = self.put({"cell": "c"}, error="boom")
        self.assertNotIn("output", failed)
        self.assertFalse((self.store.dir / failed["run"]).exists())

    def test_a_sample_is_exactly_one_of_output_or_error(self) -> None:
        with self.assertRaises(ValueError):
            self.put({"x": 1})
        with self.assertRaises(ValueError):
            self.put({"x": 1}, output=1, error="e")

    def test_outputs_walks_a_prefix_and_skips_failures(self) -> None:
        self.put({"cell": "x"}, Store("@b//mqar:a", self.root), output={"acc": 1})
        self.put({"cell": "y"}, Store("@b//mqar:a", self.root), error="oom")
        self.put({"cell": "z"}, Store("@b//mqar:b", self.root), output={"acc": 2})
        self.put({"cell": "w"}, Store("@b//mqarx:a", self.root), output={"acc": 3})
        self.assertEqual(sorted(o["acc"] for _s, o in outputs("@b//mqar:", self.root)), [1, 2])
        self.assertEqual([o["acc"] for _s, o in outputs("@b//mqar:b", self.root)], [2])

    def test_check_finds_an_edited_sample_a_lock_a_stray_and_a_target_under_a_target(self) -> None:
        sample = self.put({"cell": "d"}, output=1)
        self.assertEqual(check(self.root), [])
        path = self.store.dir / f"{sample['run']}.json"
        edited = json.loads(path.read_text())
        edited["semantics"]["cell"] = "e"
        path.write_text(json.dumps(edited))
        (self.store.dir / "x.lock").write_text("")
        (self.root / "fsla" / "stray.json").write_text("{}")
        self.put({"cell": "f"}, Store(LABEL.replace(":store_it", "/store_it:inner"), self.root), output=1)
        found = "\n".join(check(self.root))
        for what in ("does not recompute", "a lock or a write in progress", "stray.json: neither a sample",
                     "a folder in a target's folder that is no sample's"):
            self.assertIn(what, found)

    def git(self, repo: Path, *args: str) -> None:
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True)

    def test_a_checkout_names_its_directory_and_digests_its_diff(self) -> None:
        repo = self.root / "repo"
        repo.mkdir()
        self.git(repo, "init", "-q")
        (repo / "f").write_text("a\n")
        self.git(repo, "add", "f")
        self.git(repo, "commit", "-qm", "c")
        clean = checkout(repo)
        self.assertEqual((clean["checkout"], clean["diff_sha256"]), ("repo", None))
        self.assertIsNotNone(clean["branch"])
        self.git(repo, "checkout", "-q", "--detach")
        self.assertIsNone(checkout(repo)["branch"])
        (repo / "f").write_text("b\n")
        one = checkout(repo)["diff_sha256"]
        (repo / "f").write_text("c\n")
        self.assertNotIn(None, (one, checkout(repo)["diff_sha256"]))
        self.assertNotEqual(one, checkout(repo)["diff_sha256"])

    def test_a_git_call_that_fails_is_a_failure_not_a_clean_tree(self) -> None:
        """A checkout whose HEAD git cannot read has no identity: it raises, never "clean, no commit" (audit B8)."""
        for name, setup in (("plain", ()), ("empty", (("init", "-q"),))):
            repo = self.root / name
            repo.mkdir()
            for args in setup:
                self.git(repo, *args)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                checkout(repo)

    def test_a_timing_is_refused_without_a_commit(self) -> None:
        """A timing sample names the commit of every checkout it ran, or nothing is written (audit B8)."""
        timing = Store("@fsla//measure:session", self.root)
        for provenance in (None, {"run": "r"}, {"checkouts": {}},
                           {"checkouts": {"tip": {"checkout": "tip", "git_sha": None, "diff_sha256": None}}}):
            with self.assertRaisesRegex(ValueError, "against the commits it ran"):
                self.put({"cell": "t"}, timing, output={"ms": 1.0}, provenance=provenance, timing=True)
        self.assertEqual(labels(self.root), [])
        self.put({"cell": "t"}, timing, output={"ms": 1.0}, provenance=COMMITTED, timing=True)
        self.assertEqual(labels(self.root), ["@fsla//measure:session"])

    def test_a_stored_number_names_a_commit_and_only_a_scratch_store_takes_an_uncommitted_tree(self) -> None:
        """Any sample whose provenance names a checkout with uncommitted changes is refused, a timing or not; a scratch
        store (a run not recorded) takes it."""
        dirty = {"checkouts": {"tip": {"checkout": "tip", "git_sha": "a" * 40, "diff_sha256": "b" * 64}}}
        for timing in (False, True):
            with self.assertRaisesRegex(ValueError, "names a commit.*uncommitted"):
                self.put({"cell": "d"}, output={"ms": 1.0}, provenance=dirty, timing=timing)
        self.assertEqual(labels(self.root), [])
        self.put({"cell": "d"}, Store(LABEL, self.root, scratch=True), output={"ms": 1.0}, provenance=dirty, timing=True)
        self.assertEqual(len(self.store.samples()), 1)

    def test_a_record_carries_no_machine_path_of_any_root(self) -> None:
        """Any absolute path is refused, a home directory's, a container's or a rented box's alike (audit C4); a ratio,
        a relative path, a URL and a path spelled from `~` are not paths on a machine."""
        for sample in ({"output": {"fsla_file": f"{HOME}/wt/fsla/__init__.py"}},
                       {"error": f'File "{HOME}/bench/engine.py", line 1'},
                       {"output": {"ms": 1.0}, "provenance": {"venv": f"{HOME}/venv"}},
                       {"output": {"checkout": f"{BOX}/measure"}},
                       {"error": f"Traceback:\n{BOX}/tools/lab.py raised"},
                       {"output": {f"{BOX}/x": 1}}):
            with self.assertRaisesRegex(ValueError, "machine path"):
                self.put({"cell": "p"}, **sample)
        self.assertEqual(self.store.samples(), [])
        self.put({"cell": "p"}, output={"fsla_file": "fsla/__init__.py", "rate": "cycles/window", "per": "1/2",
                                        "url": "https://example.com/a/b", "home": "~/venv/bin/python"})
        self.assertEqual(check(self.root), [])

    def test_a_stored_sample_is_checked_for_consistency_and_a_system_path_is_kept(self) -> None:
        """The path rule is the writer's: a sample stored before it, never rewritten, is checked for its consistency alone;
        and a system path is a fact of the environment, kept where a sample is written."""
        sample = self.put({"cell": "q"}, output={"python": "/opt/venv/bin/python", "cuda": "/usr/local/cuda"})
        self.store.output(sample).write_text(json.dumps({"fsla_file": f"{BOX}/fsla/__init__.py"}))
        self.assertEqual(check(self.root), [])

    def test_parts_are_moved_in_beside_the_output_and_checked(self) -> None:
        """The files one execution wrote beside its output are its sample's parts, each under its name; a missing part is
        found by the check, a part named outside its folder or carrying a machine path is refused, and a failure has
        none."""
        out, row = self.root / "result.json", self.root / "row0.json"
        out.write_text('{"rows": 1}\n')
        row.write_text('{"stamps": []}\n')
        sample = self.put({"cell": "t"}, output_file=out, parts={"trace/row0.json": row})
        self.assertEqual(sample["parts"], ["trace/row0.json"])
        self.assertEqual((self.store.parts(sample) / "trace/row0.json").read_text(), '{"stamps": []}\n')
        self.assertFalse(row.exists())
        self.assertEqual(check(self.root), [])
        (self.store.parts(sample) / "trace/row0.json").unlink()
        self.assertTrue(any("part trace/row0.json is missing" in p for p in check(self.root)))
        for name in ("../row.json", "/abs.json", "a b.json"):
            row.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "plain names"):
                self.put({"cell": "u"}, output={"a": 1}, parts={name: row})
        row.write_text(json.dumps({"binary": f"{HOME}/lab/x"}))
        with self.assertRaisesRegex(ValueError, "machine path"):
            self.put({"cell": "u"}, output={"a": 1}, parts={"trace/row0.json": row})
        with self.assertRaisesRegex(ValueError, "no parts"):
            self.put({"cell": "u"}, error="boom", parts={"trace/row0.json": row})

    def test_portable_makes_checkout_paths_relative_and_other_home_paths_tilde(self) -> None:
        home, root, other = Path.home(), self.root / "bench", self.root / "fsla"
        root.mkdir()
        other.mkdir()
        text = f'File "{root.resolve()}/pkg/engine.py"\nFile "{other.resolve()}/ops.py"\nFile "{home}/venv/lib/torch.py"'
        self.assertEqual(portable(text, root, other), 'File "pkg/engine.py"\nFile "ops.py"\nFile "~/venv/lib/torch.py"')

    def test_the_default_backend_is_the_machines_store(self) -> None:
        saved = os.environ.get(config.POINTER)
        self.addCleanup(lambda: (os.environ.pop(config.POINTER, None) if saved is None
                                 else os.environ.__setitem__(config.POINTER, saved), config.reload()))
        (self.root / "config").mkdir()
        os.environ[config.POINTER] = str(self.root / "config")
        config.reload()
        with self.assertRaisesRegex(SystemExit, "store.json"):
            backend()
        (self.root / "config" / "store.json").write_text(json.dumps({"root": str(self.root / "data")}))
        config.reload()
        self.assertEqual(backend(), self.root / "data" / "records")
        self.assertEqual(Store(LABEL).dir, self.root / "data" / "records" / "fsla/tool/sub/store_it")


if __name__ == "__main__":
    unittest.main()


def test_run_ids_sort_in_the_order_the_runs_started_within_one_second():
    from fsla_devtools.results.store import run_id

    runs = [run_id() for _ in range(200)]
    assert runs == sorted(runs) and len(set(runs)) == len(runs)


class Collections(unittest.TestCase):
    def setUp(self):
        from fsla_devtools.results.collection import SCHEMA

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "records"
        self.store = Store(LABEL, self.root)
        self.semantics = {"protocol": "independent/v1", "timer": 4}
        self.plan = {"schema": SCHEMA, "id": "paper", "items": {"one": {
            "label": LABEL, "pins": {"tip": "a" * 40}, "semantics": self.semantics}}}

    def make(self, *, output=None, error=None, **kw):
        if error is None and output is None:
            output = {"protocol": "independent/v1"}
        a = self.store.put(self.semantics, provenance=COMMITTED, output=output, error=error, **kw)
        return {"label": LABEL, "run": a["run"], "stored": True, "ok": a["ok"]}

    def test_only_pinned_members_survive_restart_and_a_newer_sample_does_not_replace_one(self):
        from fsla_devtools.results.collection import check_collections, read, resolve, selection

        pilot = self.make()
        plan, decisions = resolve(self.root, self.plan)
        self.assertEqual(selection(plan, decisions)["pending"], [LABEL])
        receipt = self.make()
        cached = dict(receipt, stored=False)
        pinned, decisions = resolve(self.root, plan, [[receipt, cached]])
        self.assertEqual(selection(pinned, decisions)["pending"], [])
        self.assertEqual(pinned["items"]["one"]["run"], receipt["run"])
        later = self.make()
        directory = self.root.parent / "collections"
        directory.mkdir()
        path = directory / "paper.json"
        path.write_text(json.dumps(pinned))
        self.assertEqual(resolve(self.root, read(path), [[later, pilot]]), (pinned, decisions))
        self.assertEqual(check_collections(self.root), [])
        reused, _ = resolve(self.root, dict(self.plan, id="appendix"), [[cached]])
        self.assertEqual(reused["items"], pinned["items"])
        self.assertEqual(len(self.store.samples()), 3)
        self.assertEqual(resolve(self.root, plan, [[receipt, later]])[1]["one"]["status"], "ambiguous")
        self.store.output(self.store.samples()[1]).unlink()
        self.assertTrue(check_collections(self.root))
        restored, state = resolve(self.root, pinned, [[later]])
        self.assertEqual(state["one"]["status"], "missing")
        self.assertEqual(selection(restored, state)["pending"], [])

    def test_owner_protocol_key_and_failure(self):
        from fsla_devtools.results.collection import resolve

        failed = self.make(error="no device")
        self.assertEqual(resolve(self.root, self.plan, [[failed]])[1]["one"]["status"], "failed")
        wrong = self.make(output={"protocol": "different"})
        self.assertEqual(resolve(self.root, self.plan, [[wrong]])[1]["one"]["status"], "incompatible")
        good = self.make()
        pinned, _ = resolve(self.root, self.plan, [[good]])
        for fields in ({"key": "1" * 24}, {"pins": {"tip": "b" * 40}}, {"semantics": {"timer": 3}}):
            item = dict(pinned["items"]["one"], **fields)
            _, status = resolve(self.root, dict(pinned, items={"one": item}))
            self.assertEqual(status["one"]["status"], "incompatible")
        with self.assertRaises(ValueError):
            resolve(self.root, self.plan, [[dict(good, run="../invalid")]])

    def test_same_label_can_supply_distinct_cells_and_deduplicated_stores(self):
        from fsla_devtools.results import store_step
        from fsla_devtools.results.collection import resolve

        directory = self.root.parent / "instrument"
        directory.mkdir()
        (directory / "output.json").touch()
        store_step.write_sample(directory, label=LABEL, semantics=self.semantics, provenance=COMMITTED,
                                output="output.json", unless_stored=True)
        receipts = []
        for i in (1, 2, 1):
            (directory / "output.json").write_text(json.dumps({"protocol": "independent/v1", "cell": i}))
            receipts.append(store_step.store(directory, self.root, f"20270101T000000Z-test{len(receipts)}"))
        self.assertEqual(receipts[2]["matches"], [receipts[0]["run"]])
        spec = self.plan["items"]["one"]
        self.plan["items"] = {str(i): dict(spec, output={"cell": i}) for i in (1, 2)}
        pinned, decisions = resolve(self.root, self.plan, [receipts])
        self.assertEqual([pinned["items"][k]["run"] for k in ("1", "2")], [r["run"] for r in receipts[:2]])
        self.assertTrue(all(d["status"] == "eligible" for d in decisions.values()))
