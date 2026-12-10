"""A comparison's `<name>.results` holds every one of its batches' result files: one target a caller (a margins
report) names in place of a list of `<name>.batch<i>` labels it keeps by hand, so a batch a new arm adds is in it. Checked
for a comparison of 1, of 16 (one full batch) and of 17 arms (a second batch of one).
`python -m unittest tests.test_comparison_results`"""
from __future__ import annotations

import unittest
from pathlib import Path

from fsla_devtools.cells import central


def carry_cells(count: int) -> list[str]:
    """The comparisons' arms, in the registry's order (`tests/rules/BUILD.bazel`'s `CARRY_CELLS`)."""
    return [name for name in sorted(central().cells) if name.startswith("carry-")][:count]


class ComparisonResults(unittest.TestCase):
    def listed(self, arms: int) -> list[str]:
        return sorted(Path(f"tests/comparison_results_{arms}.txt").read_text().split())

    def test_it_holds_each_arm_s_result_and_log_whatever_the_number_of_batches(self) -> None:
        for arms in (1, 16, 17):
            with self.subTest(arms=arms):
                expected = sorted(f"tests/rules/results_{arms}.{cell}.result.json" for cell in carry_cells(arms))
                self.assertEqual(len(expected), arms)
                self.assertEqual(self.listed(arms), expected)


if __name__ == "__main__":
    unittest.main()
