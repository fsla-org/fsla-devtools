"""THE CARRY GENERATORS' PROPERTIES: what each draw kind and routing form the registry uses is built to give, held on small
draws of it over several sizes and seeds, never declared by a cell.

A property that holds BY CONSTRUCTION is asserted exactly: a `k<n>` entry's n live digits a level-token, a tied read
level's bitwise sameness with its write level, the disjoint halves of the `anti` draw, a cohort's persisting support, a
`cold` draw's leaves no token writes. A property that holds IN DISTRIBUTION is asserted with the measured bands below, on
draws whose size makes the band meaningful (each says why); the draws are seeded, so a band test never flakes.

CPU only: no test here needs a device (`tests/device_cells.py` realizes the registry's cells on one).
`python -m unittest tests.test_cell_generators`"""
from __future__ import annotations

import dataclasses
import unittest

import torch

from fsla_devtools.cells import carry, form
from fsla_devtools.cells import cell as central

#: The measured bands, with the gap between each pair on purpose: a draw between them shows neither value.
#: Measured over the registry's cells: iid draws read 0.99-1.06, cohort draws' SUPPORT reads far below 0.5 while their
#: values read 0.50-0.54; spread draws' width-normalized concentration reads 0.004-0.37.
IID_ABOVE, COHERENT_BELOW = 0.7, 0.5
SPREAD_AT_MOST, CONCENTRATED_AT_LEAST = 0.65, 0.75

SEEDS = (0, 1, 7)
DENSE = (("dense", "dense"), ("dense", "dense"))

#: THE ROUTING FORMS the registry's per-level draws use, by the wiring name its cells carry: (widths, write, read).
FORMS = {
    "dense": ([16, 16], ("dense", "dense"), ("dense", "dense")),
    "dense-3": ([16, 16, 16], ("dense",) * 3, ("dense",) * 3),
    "alt-k4": ([16, 16], ("k4", "dense"), ("dense", "k4")),
    "alt-k4-3": ([16, 16, 16], ("k4", "dense", "k4"), ("dense", "k4", "dense")),
    "alt-k2-4": ([16, 16, 16, 16], ("k2", "dense", "k2", "dense"), ("dense", "k2", "dense", "k2")),
    "write-k4": ([32, 32], ("k4", "dense"), ("dense", "dense")),
    "read-k4": ([32, 32], ("dense", "dense"), ("k4", "dense")),
    "tied-k4": ([32, 32], ("k4", "k4"), ("tied", "tied")),
    "write-k4-1": ([64], ("k4",), ("dense",)),
    #: the registry's widths (its cells are 256 wide): a counted level of 4 live digits in 256
    "alt-k4-wide": ([256, 256], ("k4", "dense"), ("dense", "k4")),
}


def record(kind="iid", topology=(16, 16), write=(), read=(), tokens=64, seed=0, **fields):
    """A carry record of the form the registry's cells take, at a size of the test's own."""
    routing = {"topology": list(topology)}
    if write:
        routing.update(write=list(write), read=[list(read)])
    return form.cell(None, **{"kind": "carry", "seed": seed, "routing": routing, "tokens": tokens, "draw": kind,
                              "tier": "oracle", **fields})


def per_level(name, **fields):
    widths, write, read = FORMS[name]
    return record("iid", widths, write, read, **fields)


def drawn(cell, **kwargs):
    return carry.realize(cell, device="cpu", **kwargs)


def live(x):
    """``[..., B_l]`` digits that carry mass."""
    return x != 0


# ------------------------------------------------------------------ what a distribution band measures

def change_ratio(planes, constant: float | None = None) -> float | None:
    """Mean change between consecutive tokens over the mean change between shuffled ones: about 1 when tokens are drawn
    independently, far below it when they persist; ``constant`` where nothing varies at all."""
    adjacent = shuffled = 0.0
    for plane in planes:
        perm = torch.randperm(plane.shape[1], generator=torch.Generator().manual_seed(7))
        adjacent += float((plane[:, 1:] - plane[:, :-1]).abs().mean())
        shuffled += float((plane - plane[:, perm]).abs().mean())
    return adjacent / shuffled if shuffled > 0 else constant


def coherence(d) -> dict[str, float | None]:
    """Per side, the change ratio of the amplitudes and of the support (which digits are live). Amplitudes that never
    change persist perfectly (0); a support that never changes says nothing (None), a full one never changes either."""
    read, write, _, _ = d.doubles()
    out = {}
    for side, levels in (("read", read), ("write", write)):
        out[f"{side} values"] = change_ratio(levels, constant=0.0)
        out[f"{side} support"] = change_ratio([live(level).double() for level in levels])
    return out


def concentration(d) -> float:
    """The mean width-normalized largest share of a row, over both sides and every level: 0 for a uniform row, 1 for a
    one-hot row, comparable across widths."""
    read, write, _, _ = d.doubles()
    shares = []
    for levels in (read, write):
        for level in levels:
            width = level.shape[-1]
            shares.append((level.max(dim=-1).values.reshape(-1) - 1.0 / width) / (1.0 - 1.0 / width))
    return float(torch.cat(shares).mean())


def token_overlap(d) -> torch.Tensor:
    """``[B, L, H]``: whether the token reads some leaf it also writes (every level shares a live digit)."""
    read, write, _, _ = d.doubles()
    return torch.stack([(live(r) & live(w.repeat_interleave(r.shape[2] // w.shape[2], dim=2))).any(dim=-1)
                        for r, w in zip(read, write, strict=True)]).all(dim=0)


def counts(x):
    return live(x).sum(dim=-1)


class Measures(unittest.TestCase):
    """The measures the band tests read tell apart what they are read to tell apart."""

    def test_the_change_ratio_separates_persistence_from_independence(self):
        gen = torch.Generator().manual_seed(3)
        iid = torch.rand(1, 128, 1, 16, dtype=torch.float64, generator=gen)
        constant = iid[:, :1].expand(1, 128, 1, 16)
        self.assertGreater(change_ratio([iid]), IID_ABOVE)
        self.assertEqual(change_ratio([constant]), None)
        self.assertLess(change_ratio([iid[:, ::16].repeat_interleave(16, dim=1)]), COHERENT_BELOW)

    def test_the_concentration_separates_a_one_hot_row_from_a_uniform_one(self):
        gen = torch.Generator().manual_seed(3)
        dense = torch.rand(1, 64, 1, 16, dtype=torch.float64, generator=gen)
        dense = dense / dense.sum(-1, keepdim=True)
        hot = torch.zeros_like(dense).scatter_(-1, torch.randint(0, 16, (1, 64, 1, 1), generator=gen), 1.0)
        one = torch.ones(1)
        self.assertLessEqual(concentration(carry.RealizedCell(None, (dense,), (dense,), one, one)), SPREAD_AT_MOST)
        self.assertGreaterEqual(concentration(carry.RealizedCell(None, (hot,), (hot,), one, one)),
                                CONCENTRATED_AT_LEAST)


# ------------------------------------------------------------------ the per-level draws

class PerLevelDraws(unittest.TestCase):
    """A per-level draw is its routing's entries: `dense` a dense simplex row, `k<n>` exactly n nonzero digits a
    token, a `tied` read level its write level."""

    def forms(self):
        for name in FORMS:
            for seed in SEEDS:
                for tokens in (64, 192):
                    for heads, group in ((1, 1), (2, 1), (1, 4)):
                        #: no registry cell ties a grouped read, and a tied level is the write level itself, not
                        #: repeated over the group's read heads
                        if name != "tied-k4" or group == 1:
                            yield name, per_level(name, seed=seed, tokens=tokens, H=heads, group=group)

    def test_every_level_has_the_shape_its_heads_give_and_every_row_is_on_the_simplex(self):
        for name, c in self.forms():
            d = drawn(c)
            with self.subTest(name=name, cell=c.name, seed=c.seed):
                widths = c.routing.topology
                self.assertEqual([tuple(x.shape) for x in d.write], [(1, c.tokens, c.H, w) for w in widths])
                self.assertEqual([tuple(x.shape) for x in d.read], [(1, c.tokens, c.H * c.group, w) for w in widths])
                for x in (*d.read, *d.write):
                    #: bf16 rounds a row's sum by at most its width's half-ulps
                    self.assertTrue(torch.allclose(x.double().sum(-1), torch.ones(1, c.tokens, x.shape[2],
                                                                                    dtype=torch.float64), atol=3e-2))

    def test_a_dense_entry_has_every_digit_live_and_a_counted_one_exactly_n(self):
        for name, c in self.forms():
            d = drawn(c)
            with self.subTest(name=name, cell=c.name, seed=c.seed):
                (reads,) = set(c.routing.read)
                for level, width in enumerate(c.routing.topology):
                    sides = [("write", c.routing.write[level], d.write[level])]
                    if reads[level] != "tied":
                        sides.append(("read", reads[level], d.read[level]))
                    for side, word, x in sides:
                        want = width if word == "dense" else form.entry(word)[1]
                        self.assertEqual({int(n) for n in counts(x).flatten()}, {want}, (side, level, word))

    def test_a_tied_read_level_is_the_write_level_bit_for_bit(self):
        for seed in SEEDS:
            for tokens in (64, 192):
                c = per_level("tied-k4", seed=seed, tokens=tokens)
                d = drawn(c)
                with self.subTest(cell=c.name, seed=seed):
                    self.assertTrue(all(torch.equal(r, w) for r, w in zip(d.read, d.write, strict=True)))
                    self.assertTrue(bool(token_overlap(d).all()), "a tied token reads the leaves it writes")

    def test_an_untied_side_is_drawn_apart_from_its_other_side(self):
        for name in FORMS:
            if name == "tied-k4":
                continue
            d = drawn(per_level(name, seed=1, tokens=64))
            with self.subTest(name=name):
                self.assertFalse(all(torch.equal(r, w) for r, w in zip(d.read, d.write, strict=True)))
                self.assertTrue(bool(token_overlap(d).any()), "no token reads a leaf it writes")

    def test_each_read_head_of_a_group_is_its_own_draw(self):
        d = drawn(per_level("alt-k4", H=1, group=4, tokens=64))
        for level in d.read:
            self.assertEqual(level.shape[2], 4)
            self.assertFalse(torch.equal(level[:, :, 0], level[:, :, 1]))

    def test_a_support_fraction_leaves_the_trailing_digits_of_every_level_zero(self):
        for support in (0.25, 0.5):
            #: the registry truncates dense levels alone: a counted level's picks can all fall past the truncation
            for name in ("dense", "dense-3"):
                c = per_level(name, support=support, seed=3, tokens=64)
                d = drawn(c)
                with self.subTest(name=name, support=support):
                    for width, r, w in zip(c.routing.topology, d.read, d.write, strict=True):
                        keep = max(1, int(width * support))
                        for x in (r, w):
                            self.assertFalse(bool(live(x[..., keep:]).any()))
                            self.assertTrue(bool(live(x[..., :keep]).any()))

    def test_a_draw_reproduces_from_its_seed_and_moves_with_it(self):
        c = per_level("alt-k4", tokens=64)
        first, again = drawn(c), drawn(c)
        other = drawn(dataclasses.replace(c, seed=c.seed + 1))
        self.assertTrue(all(torch.equal(a, b)
                            for a, b in zip(first.write + first.read, again.write + again.read, strict=True)))
        self.assertFalse(torch.equal(first.write[0], other.write[0]))

    def test_a_carried_cell_binds_its_entry_state_after_every_operand_and_a_fresh_one_none(self):
        fresh = per_level("alt-k4", tokens=64)
        carried = dataclasses.replace(fresh, state="carried")
        a, b = drawn(fresh), drawn(carried)
        self.assertIsNone(a.entry)
        self.assertEqual(tuple(b.entry.shape), (1, 16 * 16, 65))
        self.assertTrue(bool(b.entry.any()))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.write + a.read, b.write + b.read, strict=True)))
        self.assertTrue(torch.equal(a.v, b.v))

    def test_the_iid_forms_draw_each_token_apart_from_the_last(self):
        """IN DISTRIBUTION. The change ratio of an iid draw is about 1 with a sampling noise of about 1/sqrt(digits): 16
        digits a row over 192 tokens puts it far inside the band's gap, which a draw of a few tokens would not."""
        for name in FORMS:
            for seed in SEEDS:
                d = drawn(per_level(name, seed=seed, tokens=192))
                ratios = coherence(d)
                with self.subTest(name=name, seed=seed):
                    known = [r for r in ratios.values() if r is not None]
                    self.assertTrue(known)
                    self.assertTrue(all(r > IID_ABOVE for r in known), ratios)

    def test_the_iid_forms_spread_their_rows(self):
        """IN DISTRIBUTION: the mean over both sides and every level of a row's normalized largest share. A counted
        level's rows are more concentrated than a dense level's (two live digits read about 0.7), so the band holds for
        the registry's forms through the dense levels beside them; a form that is counted on every level would not."""
        for name in FORMS:
            d = drawn(per_level(name, seed=1, tokens=192))
            with self.subTest(name=name):
                self.assertLessEqual(concentration(d), SPREAD_AT_MOST)


# ------------------------------------------------------------------ the cohort draw

class CohortDraws(unittest.TestCase):
    def cohort(self, **fields):
        return record("cohort", (64, 64), ("k4", "dense"), ("dense", "k4"), cohort=16, tokens=256, **fields)

    def test_a_run_of_tokens_shares_one_digit_window_on_a_counted_level_and_runs_differ(self):
        for seed in SEEDS:
            c = self.cohort(seed=seed)
            d = drawn(c)
            with self.subTest(seed=seed):
                for plane in (d.write[0], d.read[1]):
                    supports = live(plane)
                    self.assertEqual({int(n) for n in counts(plane).flatten()}, {4})
                    runs = supports.reshape(1, c.tokens // c.cohort, c.cohort, 1, 64)
                    self.assertTrue(bool((runs == runs[:, :, :1]).all()), "a cohort's tokens differ in support")
                    firsts = {tuple(runs[0, r, 0, 0].nonzero().flatten().tolist()) for r in range(runs.shape[1])}
                    self.assertGreater(len(firsts), 1, "every run drew the same window")
                #: the dense levels are full everywhere
                self.assertTrue(bool(live(d.write[1]).all()) and bool(live(d.read[0]).all()))

    def test_the_supports_persist_over_a_run_against_an_iid_draw_of_the_same_form(self):
        """IN DISTRIBUTION: 16 runs of 16 tokens over 64 digits make the support's change ratio far under the band's
        edge for a cohort and about 1 for the iid draw it is compared with."""
        c = self.cohort(seed=1)
        cohort = coherence(drawn(c))
        iid = coherence(drawn(record("iid", (64, 64), ("k4", "dense"), ("dense", "k4"), tokens=256, seed=1)))
        self.assertLess(cohort["write support"], COHERENT_BELOW)
        self.assertLess(cohort["read support"], COHERENT_BELOW)
        self.assertGreater(iid["write support"], IID_ABOVE)
        self.assertGreater(iid["read support"], IID_ABOVE)


# ------------------------------------------------------------------ the corners and the degenerate draws

class Corners(unittest.TestCase):
    """A corner is a named region of the distribution a per-level draw does not reach."""

    def corner(self, kind, widths=(16, 16), tokens=128, **fields):
        return record(kind, widths, tokens=tokens, **{"state": "carried", **fields})

    def test_the_anti_draw_reads_one_half_of_level_zero_and_writes_the_other_at_every_token(self):
        for seed in SEEDS:
            for widths in ((16, 16), (64, 64)):
                c = self.corner("anti", widths, seed=seed)
                d = drawn(c)
                half = widths[0] // 2
                with self.subTest(widths=widths, seed=seed):
                    self.assertFalse(bool(live(d.read[0][..., half:]).any()))
                    self.assertFalse(bool(live(d.write[0][..., :half]).any()))
                    self.assertTrue(bool(live(d.read[0][..., :half]).all()) and bool(live(d.write[0][..., half:]).all()))
                    self.assertFalse(bool(token_overlap(d).any()), "a token reads a leaf it writes")
                    #: every digit the sequence reads is cold: nothing writes it, so only the entry state reads there
                    self.assertTrue(bool(d.entry.any()))

    def test_the_cold_draw_confines_level_zeros_writes_to_its_leading_fraction_under_dense_reads(self):
        for support in (0.125, 0.5):
            for seed in SEEDS:
                c = self.corner("cold", (64, 64), support=support, seed=seed)
                d = drawn(c)
                keep = max(1, int(64 * support))
                with self.subTest(support=support, seed=seed):
                    self.assertFalse(bool(live(d.write[0][..., keep:]).any()))
                    self.assertTrue(bool(live(d.write[0][..., :keep]).all()))
                    self.assertTrue(bool(live(d.read[0]).all()) and bool(live(d.read[1]).all()))
                    written = live(d.write[0]).any(dim=(0, 1, 2))
                    self.assertTrue(bool((live(d.read[0]).any(dim=(0, 1, 2)) & ~written).any()),
                                    "every read digit is written somewhere in the sequence")

    def test_the_readonly_draw_writes_leaf_zero_at_every_token_and_reads_densely(self):
        for seed in SEEDS:
            c = self.corner("readonly", (64, 64), seed=seed)
            d = drawn(c)
            with self.subTest(seed=seed):
                for w in d.write:
                    self.assertEqual({int(n) for n in counts(w).flatten()}, {1})
                    self.assertTrue(bool((w[..., 0] == 1).all()))
                    #: the write side never changes: it persists perfectly
                    self.assertTrue(bool((w == w[:, :1]).all()))
                self.assertTrue(all(bool(live(r).all()) for r in d.read))
                cold = live(d.read[0]).any(dim=(0, 1, 2)) & ~live(d.write[0]).any(dim=(0, 1, 2))
                self.assertTrue(bool(cold.any()))

    def test_the_concentrated_draw_puts_ninety_percent_of_every_row_on_one_digit(self):
        for seed in SEEDS:
            d = drawn(self.corner("concentrated", (64, 64), seed=seed))
            with self.subTest(seed=seed):
                for x in (*d.read, *d.write):
                    #: 0.9 rounded to bf16 is 0.8984
                    self.assertTrue(bool((x.max(dim=-1).values >= 0.89).all()))
                    self.assertTrue(bool(live(x).all()), "a concentrated row is dense")
                self.assertGreaterEqual(concentration(d), CONCENTRATED_AT_LEAST)

    def test_the_onehot_draw_has_one_live_digit_a_row_on_both_sides_and_its_sides_meet(self):
        """The sides are drawn apart, so they meet at a token with probability the product of the widths' inverses: at
        4x4 and 256 tokens a draw that never meets is 1 in 10^7, which is what makes `independent` demonstrable here."""
        for seed in SEEDS:
            d = drawn(self.corner("onehot", (4, 4), tokens=256, seed=seed))
            with self.subTest(seed=seed):
                for x in (*d.read, *d.write):
                    self.assertEqual({int(n) for n in counts(x).flatten()}, {1})
                    self.assertTrue(bool((x.max(dim=-1).values == 1).all()))
                self.assertTrue(bool(token_overlap(d).any()))
                self.assertFalse(all(torch.equal(r, w) for r, w in zip(d.read, d.write, strict=True)))
                self.assertGreaterEqual(concentration(d), CONCENTRATED_AT_LEAST)

    def test_the_flip_draw_alternates_level_zeros_write_half_every_period(self):
        for period in (4, 8):
            c = self.corner("flip", (16, 16), tokens=32, flip_period=period)
            d = drawn(c)
            half = 8
            for token in range(c.tokens):
                lv = live(d.write[0][0, token, 0])
                with self.subTest(period=period, token=token):
                    self.assertEqual((bool(lv[:half].any()), bool(lv[half:].any())),
                                     (token // period % 2 == 0, token // period % 2 == 1))
                    self.assertTrue(bool(lv[:half].all() if token // period % 2 == 0 else lv[half:].all()))
            self.assertTrue(all(bool(live(x).all()) for x in (*d.read, d.write[1])))

    def test_the_corners_draw_each_token_apart_and_its_sides_are_not_tied(self):
        """IN DISTRIBUTION, over 256 tokens of 16 or 64 digits (the sampling noise of the change ratio, about
        1/sqrt(digits), is far inside the band's gap). The sides of every corner but `anti` meet at some token (the sides
        of `onehot` at 4x4, where a draw that never meets is 1 in 10^7), and no corner is tied."""
        for kind, widths, fields in (("concentrated", (16, 16), {}), ("onehot", (4, 4), {}),
                                     ("anti", (64, 64), {}), ("cold", (64, 64), {"support": 0.5})):
            d = drawn(self.corner(kind, widths, tokens=256, seed=1, **fields))
            ratios = coherence(d)
            with self.subTest(kind=kind):
                known = [r for r in ratios.values() if r is not None]
                self.assertTrue(known)
                self.assertTrue(all(r > IID_ABOVE for r in known), ratios)
                self.assertFalse(all(torch.equal(r, w) for r, w in zip(d.read, d.write, strict=True)))
                self.assertEqual(bool(token_overlap(d).any()), kind != "anti")

    def test_the_corners_that_persist_persist_in_their_supports_or_values(self):
        """IN DISTRIBUTION: the flip draw's write support changes only at a period's end (15 of 255 steps at a period of
        16) and the readonly draw's writes never change, against iid draws' ratio of about 1; a period of 16 over 256
        tokens makes the ratio far under the band's edge."""
        flip = coherence(drawn(self.corner("flip", (16, 16), tokens=256, flip_period=16, seed=1)))
        self.assertLess(flip["write support"], COHERENT_BELOW)
        readonly = coherence(drawn(self.corner("readonly", (16, 16), tokens=256, seed=1)))
        self.assertEqual(readonly["write values"], 0.0)
        self.assertEqual(readonly["write support"], None)
        for kind, widths in (("flip", (256, 256)), ("readonly", (64, 64))):
            d = drawn(self.corner(kind, widths, tokens=64, **({"flip_period": 16} if kind == "flip" else {})))
            self.assertTrue(bool(token_overlap(d).any()), kind)

    def test_the_dead_draw_has_no_token_that_reads_or_writes(self):
        d = drawn(self.corner("dead", (16, 16), tokens=64))
        self.assertFalse(any(bool(x.any()) for x in (*d.read, *d.write)))
        self.assertTrue(bool(d.v.any()) and bool(d.gain.any()) and bool(d.entry.any()))

    def test_the_deposit_draw_writes_one_token_one_hot_on_digit_zero_and_reads_nothing(self):
        d = drawn(self.corner("deposit", (16, 16), tokens=64, state="fresh"))
        self.assertFalse(any(bool(x.any()) for x in d.read))
        for w in d.write:
            where = live(w).nonzero()
            self.assertEqual(where.tolist(), [[0, carry.DEPOSIT_TOKEN, 0, 0]])
            self.assertEqual(float(w[0, carry.DEPOSIT_TOKEN, 0, 0]), 1.0)
        self.assertIsNone(d.entry)


class TheBatch(unittest.TestCase):
    """A carry cell's ``B`` is its sequences: drawn by default, and a cell that states none draws one, as before."""

    def test_the_batch_cell_draws_two_sequences_of_three_heads_and_they_differ(self):
        d = drawn(central("carry-alt-k4-16x16x16-T4160-q2-h3-s7606"))
        self.assertEqual(tuple(d.v.shape[:3]), (2, 4160, 3))
        self.assertEqual(tuple(d.gain.shape), (2, 4160, 3))
        for w in d.write:
            self.assertEqual(tuple(w.shape[:3]), (2, 4160, 3))
            self.assertFalse(torch.equal(w[0], w[1]))
        self.assertFalse(torch.equal(d.v[0], d.v[1]))

    def test_a_cell_stating_no_batch_draws_as_it_did(self):
        cell = central("carry-alt-k4-16x16x16-T8256-q4-h4-s7604")
        a, b = drawn(cell), drawn(cell, B=1)
        self.assertEqual(a.v.shape[0], 1)
        self.assertTrue(torch.equal(a.v, b.v))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.write, b.write, strict=True)))


if __name__ == "__main__":
    unittest.main()
