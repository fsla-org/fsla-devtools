"""THE DRAWN ARM (`fsla_devtools.compare.drawn`): the strategy draws only cells inside its space, every one a valid central
cell with its computed name; the derandomized form draws the same cells every run; a planted error is found and shrunk to
the space's simplest failing cell; a cell the subject refuses inside the space is a failure; and a space is validated.
Needs hypothesis and torch, on the host. `python -m unittest tests.test_drawn`"""
from __future__ import annotations

import json
import unittest

import torch
from hypothesis import given, settings

from fsla_devtools.cells import form
from fsla_devtools.compare import Clause, Rule
from fsla_devtools.compare.drawn import Drawn, Space, cells, check, inside, record
from fsla_devtools.compare.pair import Arm, Pair

SPACE = Space(depths=(1, 2, 3), widths=(16, 32, 64), dv=(32, 64), tokens=(64, 128, 192), token_granule=64,
              states=("none", "fresh", "carried"), heads=(1, 2), groups=(1, 2), backings=("dense", "paged"),
              draws=("iid", "cohort", "anti", "cold", "flip"), wirings=("dense", "write", "read", "alt", "tied"),
              live=(4, 8), cohorts=(16, 32), supports=(1.0, 0.5), flip_periods=(16,), max_leaves=4096)
DECODE = Space(kind="decode", depths=(1, 2), widths=(16, 64), dv=(32,), states=("fresh", "carried"), heads=(1, 2),
               groups=(1, 4), wirings=("dense", "write", "read", "alt"), live=(4,))
EXACT = Rule("exact", clauses=(Clause(atol=0.0),))
SEEN: list[str] = []


def toy(error=None, refuse=None, space=SPACE) -> Pair:
    """A pair whose slot `y` is the reference's unless ``error(cell)`` plants an offset, and whose subject refuses a cell
    ``refuse(cell)`` names; every cell drawn is recorded in `SEEN`."""
    def subject(cell):
        SEEN.append(cell.name)
        if refuse is not None and refuse(cell):
            raise ValueError("a shape outside the kernel's contract")
        return {"y": torch.arange(4.0) + (error(cell) if error else 0.0)}

    return Pair(name="toy", cells=lambda: [], prepare=lambda cell, params: cell, subject=subject,
                reference=lambda call: ({"y": torch.arange(4.0)}, {}), slots={"y": EXACT}, space=space)


def run(pair, examples=20, search=False):
    check(pair, Arm(pair="toy", drawn=Drawn(examples=examples, search=search)))


class TheStrategy(unittest.TestCase):
    def test_it_draws_only_cells_inside_its_space_each_a_valid_cell_of_the_central_form_with_its_name(self):
        seen = []

        for space in (SPACE, DECODE):
            self.draw_and_hold(space, seen)
        self.check_coverage(seen)

    def draw_and_hold(self, space, seen):
        @settings(max_examples=600, derandomize=True, database=None, deadline=None)
        @given(cells(space))
        def body(cell):
            self.assertEqual(inside(space, cell), [], cell.name)
            self.assertEqual(form.cell(None, **record(cell)), cell)
            self.assertEqual(form.cell(cell.name, **record(cell)).name, cell.name)
            self.assertEqual(json.loads(json.dumps(record(cell))), record(cell))
            seen.append(cell)

        body()

    def check_coverage(self, seen):
        carries = [c for c in seen if c.kind == "carry"]
        self.assertEqual({c.draw for c in carries}, set(SPACE.draws))
        self.assertEqual({c.state for c in carries}, set(SPACE.states))
        self.assertEqual({len(c.routing.topology) for c in seen}, {1, 2, 3})
        self.assertTrue(any(c.group > 1 for c in seen) and any(c.H > 1 for c in seen))
        self.assertEqual({c.name.split("-")[1] for c in carries if c.draw == "iid"},
                         {"dense", "write", "read", "alt", "tied"})
        self.assertTrue(all(c.tokens % 64 == 0 for c in carries))
        self.assertEqual({c.kind for c in seen}, {"carry", "decode"})

    def test_a_clamp_holds_the_leaves_and_the_tokens(self):
        small = Space(depths=(1, 2, 3), widths=(16, 64), dv=(32,), tokens=range(1, 400), token_granule=64, max_tokens=200,
                      max_leaves=1024)
        self.assertEqual(small.tokens, (64, 128, 192))
        self.assertEqual(small.depths, (1, 2))

        @settings(max_examples=100, derandomize=True, database=None, deadline=None)
        @given(cells(small))
        def body(cell):
            self.assertLessEqual(cell.routing.N, 1024)

        body()


class TheArm(unittest.TestCase):
    def setUp(self):
        SEEN.clear()

    def test_the_derandomized_form_draws_the_same_cells_every_run(self):
        run(toy())
        first = list(SEEN)
        SEEN.clear()
        run(toy())
        self.assertEqual(len(first), 20)
        self.assertEqual(first, SEEN)

    def test_a_planted_error_is_found_and_shrunk_to_the_simplest_failing_cell_of_the_space(self):
        with self.assertRaises(AssertionError) as raised:
            run(toy(error=lambda cell: 1.0 if cell.tokens >= 128 else 0.0), examples=200)
        text = str(raised.exception)
        self.assertTrue(text.startswith("drawn cell carry-dense-16-T128-dv32"), text)
        (line,) = [row for row in text.splitlines() if row.startswith("record: ")]
        self.assertEqual(json.loads(line[len("record: "):]),
                         {"kind": "carry", "seed": 0, "tokens": 128, "dv": 32, "tier": "oracle", "state": "none",
                          "routing": {"topology": [16], "write": ["dense"], "read": [["dense"]]}})

    def test_the_error_that_needs_a_deeper_routing_shrinks_to_the_shallowest_and_the_narrowest_that_has_it(self):
        with self.assertRaises(AssertionError) as raised:
            run(toy(error=lambda cell: 1.0 if len(cell.routing.topology) == 3 and cell.group == 2 else 0.0), examples=300)
        (line,) = [row for row in str(raised.exception).splitlines() if row.startswith("record: ")]
        got = json.loads(line[len("record: "):])
        self.assertEqual((got["routing"]["topology"], got["tokens"], got["seed"], got["group"], got["dv"]),
                         ([16, 16, 16], 64, 0, 2, 32))

    def test_a_cell_the_subject_refuses_inside_the_space_is_a_failure(self):
        with self.assertRaises(AssertionError) as raised:
            run(toy(refuse=lambda cell: len(cell.routing.topology) == 2), examples=100)
        self.assertIn("the subject refused a cell inside the space the pair declares (ValueError:", str(raised.exception))
        self.assertIn("record: ", str(raised.exception))

    def test_a_pair_that_declares_no_space_has_nothing_to_draw(self):
        with self.assertRaisesRegex(AssertionError, "declares no space"):
            run(toy(space=None))

    def test_the_search_form_runs_and_a_correct_subject_passes_both_forms(self):
        run(toy(), examples=10, search=True)
        run(toy(), examples=10)

    def test_an_arm_names_one_of_a_cell_a_set_or_a_drawn_form(self):
        self.assertEqual(Arm.from_json(json.dumps({"pair": "p", "drawn": {"examples": 5, "search": True}})).drawn,
                         Drawn(5, True))
        for bad in ({"drawn": {"examples": 5}, "cell": "c"}, {"drawn": {"examples": 5}, "teeth": True},
                    {"drawn": {"examples": 0}}, {"drawn": {"examples": 5}, "owed": "x"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                Arm.from_json(json.dumps({"pair": "p", **bad}))


class TheSpaceIsValidated(unittest.TestCase):
    def test_a_space_that_states_what_no_cell_can_be_is_refused(self):
        base = {"depths": (1,), "widths": (16,), "dv": (32,)}
        for bad in ({"widths": ()}, {"widths": (1,)}, {"kind": "layer"}, {"states": ("full",)}, {"draws": ("sharp",)},
                    {"wirings": ("alt",)}, {"wirings": ("write",)}, {"wirings": ("write",), "live": (16,)},
                    {"draws": ("cohort",), "wirings": ("alt",), "live": (4,), "cohorts": (16,)},
                    {"tokens": (65,), "token_granule": 64}, {"tokens": (256,), "max_tokens": 128},
                    {"max_leaves": 8}, {"draws": ("cold",)}, {"supports": (0.5, 2.0)}, {"draws": ("flip",)},
                    {"flip_periods": (8,)}, {"cohorts": (16,)}, {"draws": ("anti",), "groups": (2,)},
                    {"kind": "decode", "tokens": (2,)}, {"max_seed": -1}, {"tier": "fast"}):
            with self.subTest(bad), self.assertRaises(ValueError):
                Space(**{**base, **bad})
        self.assertEqual(Space(**base).tokens, (1,))

    def test_the_values_are_sorted_simplest_first_so_a_shrink_goes_to_them(self):
        space = Space(depths=(3, 1, 2), widths=(64, 16), dv=(64, 32), tokens=(128, 64), live=(2, 8, 4),
                      wirings=("alt", "dense"), supports=(0.5, 1.0), states=("carried", "none"))
        self.assertEqual((space.depths, space.widths, space.dv, space.tokens), ((1, 2, 3), (16, 64), (32, 64), (64, 128)))
        self.assertEqual((space.live, space.wirings, space.supports, space.states),
                         ((8, 4, 2), ("dense", "alt"), (1.0, 0.5), ("none", "carried")))


if __name__ == "__main__":
    unittest.main()
