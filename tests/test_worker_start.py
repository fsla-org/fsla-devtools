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


if __name__ == "__main__":
    unittest.main()
