"""A COMMITTED FILE THE GRAPH WRITES (fsla_devtools.checks.committed_file): the check fails when the committed file differs
from what the graph's action writes, and names the run target that writes it."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fsla_devtools.checks import committed_file


class Verdict(unittest.TestCase):
    def test_a_committed_file_that_is_the_graph_s_passes_and_a_differing_one_names_its_update(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            committed, graph = Path(tmp) / "f.json", Path(tmp) / "graph.json"
            committed.write_text("a\nb\n")
            graph.write_text("a\nb\n")
            self.assertEqual(committed_file.verdict(committed, graph, "//:f_update"), [])
            graph.write_text("a\nc\n")
            found = committed_file.verdict(committed, graph, "//:f_update")
            self.assertIn("bazel run //:f_update", found[0])
            self.assertIn("-b", found)
            self.assertIn("+c", found)


if __name__ == "__main__":
    unittest.main()
