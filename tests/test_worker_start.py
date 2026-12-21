"""The desk worker's start (fsla_devtools.graph.worker_program): a worker empties its leftover action folders when it
starts."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from fsla_devtools.graph import worker_program


class WorkerStart(unittest.TestCase):
    def test_leftover_action_folders_are_cleared(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            (work / "a" / "sub").mkdir(parents=True)
            (work / "a" / "sub" / "f").write_text("x")
            os.chmod(work / "a" / "sub", 0o500)
            (work / "stray").write_text("y")
            config_file = Path(tmp) / "worker.json"
            config_file.write_text(json.dumps({"workers": [{"local": {"work_directory": str(work)}}]}))
            gone = worker_program.clear_work(str(config_file))
            self.assertEqual(sorted(Path(g).name for g in gone), ["a", "stray"])
            self.assertEqual(list(work.iterdir()), [])
            self.assertEqual(worker_program.clear_work(str(Path(tmp) / "absent.json".replace("absent", "worker"))), [])

    def test_a_worker_with_no_directory_cache_deletes_the_folder_an_earlier_worker_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            (state / "work").mkdir(parents=True)
            old = state / "directory_cache" / "ab" / "tree"
            old.mkdir(parents=True)
            (old / "f").write_text("x")
            os.chmod(old, 0o500)
            config_file = Path(tmp) / "worker.json"
            config_file.write_text(json.dumps({"workers": [{"local": {"work_directory": str(state / "work")}}]}))
            gone = worker_program.clear_work(str(config_file))
            self.assertEqual(gone, [str(state / "directory_cache")])
            self.assertFalse((state / "directory_cache").exists())
            self.assertTrue((state / "work").is_dir())

    def test_a_worker_that_names_a_directory_cache_keeps_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "state"
            (state / "work").mkdir(parents=True)
            (state / "directory_cache").mkdir()
            local = {"work_directory": str(state / "work"), "directory_cache": {"max_entries": 1}}
            config_file = Path(tmp) / "worker.json"
            config_file.write_text(json.dumps({"workers": [{"local": local}]}))
            self.assertEqual(worker_program.clear_work(str(config_file)), [])
            self.assertTrue((state / "directory_cache").is_dir())

    def _store(self, tmp: str):
        cas = Path(tmp) / "cas"
        (cas / "d2").mkdir(parents=True)
        (Path(tmp) / "cas.exec" / "d2").mkdir(parents=True)
        config_file = Path(tmp) / "worker.json"
        config_file.write_text(json.dumps({"stores": [{"name": "D", "filesystem": {"content_path": str(cas)}},
                                                      {"name": "R", "grpc": {}}]}))
        return cas, Path(tmp) / "cas.exec" / "d2", config_file

    def test_the_executable_copy_of_an_evicted_blob_is_deleted_and_a_held_blob_keeps_its_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            cas, exe, config_file = self._store(tmp)
            (cas / "d2" / ("a" * 64 + "-10-3")).write_text("x")
            (exe / ("a" * 64 + "-10")).write_text("x")
            (exe / ("b" * 64 + "-20")).write_text("y")
            self.assertEqual(worker_program.prune_exec(str(config_file)), [str(exe / ("b" * 64 + "-20"))])
            self.assertEqual([p.name for p in exe.iterdir()], ["a" * 64 + "-10"])

    def test_a_running_worker_leaves_a_copy_made_within_the_grace(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cas, exe, config_file = self._store(tmp)
            fresh, old = exe / ("c" * 64 + "-1"), exe / ("d" * 64 + "-2")
            fresh.write_text("x")
            old.write_text("x")
            os.utime(old, (1, 1))
            self.assertEqual(worker_program.prune_exec(str(config_file), worker_program.EXEC_GRACE), [str(old)])
            self.assertTrue(fresh.exists())

    def test_a_worker_with_no_executable_folder_prunes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_file = Path(tmp) / "worker.json"
            config_file.write_text(json.dumps({"stores": [{"filesystem": {"content_path": str(Path(tmp) / "cas")}}]}))
            self.assertEqual(worker_program.prune_exec(str(config_file)), [])
            self.assertEqual(worker_program.prune_exec(str(Path(tmp) / "none.json")), [])


if __name__ == "__main__":
    unittest.main()
