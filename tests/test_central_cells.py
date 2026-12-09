"""The central registry: every file loads into the one form, every name is computed from its cell's fields and no record
writes one, a record holds its input and nothing a package runs it with or says of its draw, and the frozen corners
stay. Needs torch, on the host: the draws' properties are `tests/test_cell_generators.py`'s and the cells' realization
on the device is `tests/device_cells.py`.
`python -m unittest tests.test_central_cells`"""
from __future__ import annotations

import dataclasses
import json
import unittest

import torch

from fsla_devtools.cells import FILES, build, carry, cell, central, decode, form, producer

#: THE CORNERS, frozen: a named region of the distribution, once a cell, never leaves the registry.
CORNERS = ("carry-tied-k4-256x256-T1024", "carry-concentrated-256x256-T1024", "carry-flip-256x256-T1536",
           "carry-onehot-16x16-T1024", "carry-anti-64x64-T1024-carried", "carry-cold-64x64-T1024-sup0.125-carried",
           "carry-readonly-64x64-T1024-carried")
DENSE_16 = {"topology": [16, 16], "write": ["dense", "dense"], "read": [["dense", "dense"]]}
RECORD = {"kind": "carry", "seed": 0, "routing": DENSE_16, "tokens": 16, "tier": "oracle"}


class Records(unittest.TestCase):
    def test_a_record_declares_nothing_of_its_draw(self):
        with self.assertRaisesRegex(ValueError, "undeclared field"):
            form.cell(None, **dict(RECORD, regime={"density": "dense"}))
        self.assertFalse(hasattr(form.cell(None, **RECORD), "regime"))

    def test_a_cell_names_no_way_of_running_it(self):
        with self.assertRaisesRegex(ValueError, "undeclared field"):
            form.cell(None, **dict(RECORD, draw="dead", warps_per_cta=8))
        with self.assertRaisesRegex(ValueError, "undeclared field"):
            form.cell(None, kind="qkv", seed=0, tokens=8, backend="flash")

    def test_a_kind_holds_every_field_it_does_not_read_at_its_default(self):
        with self.assertRaisesRegex(ValueError, "reads none of"):
            form.cell(None, kind="qkv", seed=0, tokens=8, gain=2.0)
        with self.assertRaisesRegex(ValueError, "reads none of"):
            form.cell(None, **dict(RECORD, decode_steps=4))

    def test_a_corner_is_its_word_and_a_per_level_draw_its_entries(self):
        with self.assertRaisesRegex(ValueError, "states its topology alone"):
            form.cell(None, **dict(RECORD, draw="anti"))
        with self.assertRaisesRegex(ValueError, "one write entry a level"):
            form.cell(None, **dict(RECORD, routing={"topology": [16, 16], "write": ["k4"], "read": [["dense"]]}))
        with self.assertRaisesRegex(ValueError, "routing takes"):
            form.cell(None, **dict(RECORD, routing={"topology": [16], "write": ["softmax"], "read": [["dense"]]}))

    def test_the_declared_sparsity_is_the_routings_entries(self):
        self.assertEqual(carry.declared_sparsity(cell("carry-alt-k4-16x16x16-T256")),
                         ((False, True), (True, False), (False, True)))
        #: a tied read level declares what its write side does: both sides of a tied k4 level are sparse
        self.assertEqual(carry.declared_sparsity(cell("carry-tied-k4-256x256-T1024")), ((True, True), (True, True)))
        self.assertEqual(carry.declared_sparsity(cell("carry-anti-64x64-T1024-carried")), ((False, False),) * 2)

    def test_every_file_loads_into_one_registry_of_the_one_form(self):
        cells = [build(record) for record in central().cells.values()]
        self.assertEqual({type(c) for c in cells}, {form.Cell})
        self.assertEqual({c.kind for c in cells}, set(form.KINDS))
        self.assertEqual([path.name for path in FILES],
                         ["bases.json", "carry.json", "layer.json", "producer.json", "qkv.json", "decode.json"])

    def test_the_corners_stay(self):
        cells = [c for c in map(build, central().cells.values()) if c.kind == "carry"]
        names = {c.name for c in cells}
        self.assertLessEqual(set(CORNERS), names, "a frozen corner left the registry")


def _shares(dv: int) -> set[int]:
    """The carry's channel shares of a value width: its stored width (whole 32-channel groups) in slices of 64, a last
    slice of 32 where the groups are odd."""
    stored = -(-dv // 32) * 32
    return {64} if stored % 64 == 0 else ({32} | ({64} if stored > 32 else set()))


class CarriedOracleCells(unittest.TestCase):
    """THE EXIT STATE'S CELLS: a carried state is held to the reference at every depth and channel share."""

    def carried(self):
        return [c for c in map(build, central().cells.values())
                if c.kind == "carry" and c.tier in ("oracle", "both") and c.state == "carried"]

    def test_every_depth_has_a_carried_oracle_cell_at_both_channel_shares(self):
        shares = {}
        for c in self.carried():
            shares.setdefault(len(c.routing.topology), set()).update(_shares(c.dv))
        self.assertEqual(shares, {depth: {32, 64} for depth in (1, 2, 3, 4)})

    def test_the_identity_and_the_single_deposit_have_cells_of_one_whole_tile(self):
        whole = {c.draw for c in self.carried() if c.tokens == 64 and c.routing.topology == (16, 16)}
        self.assertLessEqual({"dead", "deposit"}, whole)

    def test_a_derived_family_shares_its_seed_so_its_cells_differ_by_their_value_width_alone(self):
        registry = central()
        families = {}
        for name, bases in registry.derived.items():
            c = build(registry.cell(name))
            families.setdefault((bases, c.tokens, c.seed), []).append(c)
        widths = sorted(sorted(c.dv for c in family) for family in families.values() if len(family) > 1)
        self.assertEqual(widths, [[32, 40, 64], [32, 64], [32, 96]])
        for family in families.values():
            self.assertEqual(len({dataclasses.replace(c, dv=64) for c in family}), 1)

    def test_the_flip_cell_states_its_own_period_and_the_form_states_no_window(self):
        self.assertFalse(hasattr(carry, "WINDOW"))
        self.assertNotIn("WINDOW", carry.__all__)
        flip = build(central().cell("carry-flip-256x256-T1536"))
        self.assertEqual(flip.flip_period, 512)
        for c in map(build, central().cells.values()):
            self.assertEqual(c.draw == "flip", c.flip_period is not None, c.name)

    def test_the_flip_draw_flips_level_zeros_write_half_every_period_tokens(self):
        for period in (4, 8):
            c = dataclasses.replace(build(central().cell("carry-flip-256x256-T1536")), tokens=32, flip_period=period)
            drawn = carry.realize(c, device="cpu")
            half = c.routing.topology[0] // 2
            for token in range(c.tokens):
                live = drawn.write[0][0, token, 0] != 0
                first, second = bool(live[:half].any()), bool(live[half:].any())
                self.assertEqual((first, second), (token // period % 2 == 0, token // period % 2 == 1), (period, token))


class Names(unittest.TestCase):
    """THE NAME IS COMPUTED: `form.name` of the cell's own fields, never a hand's."""

    def test_no_central_record_writes_a_name_and_each_is_named_by_its_fields(self):
        for path in FILES:
            written = [r for r in json.loads(path.read_text()).get("cells", []) if "name" in r]
            self.assertFalse(written, f"{path.name} writes a name by hand")
        for name, record in central().cells.items():
            self.assertEqual(form.name(build(record)), name)

    def test_the_grammar_spells_each_field_off_its_standard(self):
        self.assertEqual(cell("carry-alt-k4-256x256-T1024-q4").group, 4)
        self.assertEqual(cell("carry-cohort-k16-c64-256x256-T1024").cohort, 64)
        self.assertEqual(cell("carry-dense-64x64-T256-sup0.25-carried").support, 0.25)
        self.assertEqual(cell("carry-alt-k4-256x256-T65536-h4").H, 4)
        decode = cell("layer-alt-entmax1.5-16x16-T128-h2-dec8-fp32")
        self.assertEqual((decode.H, decode.decode_steps, decode.dtype, decode.gain), (2, 8, "fp32", 1.0))
        self.assertEqual(cell("layer-dense-softmax-256-T128-h2-dec8-fp32").routing.write, ("softmax",))
        self.assertEqual(cell("layer-alt-entmax1.5-8x8x8x8-T512-g8").gain, 8.0)
        self.assertEqual(cell("producer-w16-s30-masked-a2").routing.write, ("entmax2",))
        self.assertEqual(cell("qkv-L65536-dv64-h4").H, 4)
        step = cell("decode-alt-k4-256x256-q4-carried-h4")
        self.assertEqual((step.group, step.H, step.state, step.tokens, step.dv), (4, 4, "carried", 1, 64))
        self.assertEqual(cell("decode-alt-k4-64x64-q2-dv32").dv, 32)

    def test_a_field_the_grammar_cannot_spell_and_a_written_name_that_is_not_the_fields_are_refused(self):
        with self.assertRaisesRegex(ValueError, "no qkv name spells"):
            form.cell(None, kind="qkv", seed=0, tokens=8, causal=False)
        with self.assertRaisesRegex(ValueError, "no name spells the wiring"):
            #: the union wiring, level zero sparse on both sides, has no name (the owner removed it, 2026-11-24)
            form.cell(None, **dict(RECORD, routing={"topology": [16, 16], "write": ["k4", "dense"],
                                                    "read": [["k4", "dense"]]}))
        with self.assertRaisesRegex(ValueError, "name is its fields"):
            form.cell("flagship-dense", kind="qkv", seed=0, tokens=8)


ALT_K4 = {"topology": [64, 64], "write": ["k4", "dense"], "read": [["dense", "k4"]]}
STEP = {"kind": "decode", "seed": 0, "routing": ALT_K4, "tokens": 1}


class Decodes(unittest.TestCase):
    """A DECODE CELL is one step's input: the token's routing at a stated density, the read heads a write head, the value
    width and the state it steps from."""

    def test_a_decode_cell_is_one_step_of_counted_entries_and_one_read_tuple(self):
        with self.assertRaisesRegex(ValueError, "one step"):
            form.cell(None, **dict(STEP, tokens=4))
        with self.assertRaisesRegex(ValueError, "routing takes"):
            form.cell(None, **dict(STEP, routing={"topology": [64], "write": ["softmax"], "read": [["dense"]]}))
        with self.assertRaisesRegex(ValueError, "one read tuple every read head"):
            form.cell(None, **dict(STEP, group=2, routing=dict(ALT_K4, read=[["dense", "k4"], ["k4", "dense"]])))
        with self.assertRaisesRegex(ValueError, "more digits than"):
            form.cell(None, **dict(STEP, routing={"topology": [16, 16], "write": ["k32", "dense"],
                                                  "read": [["dense", "k4"]]}))
        with self.assertRaisesRegex(ValueError, "steps from one of"):
            form.cell(None, **dict(STEP, state="none"))
        with self.assertRaisesRegex(ValueError, "reads none of"):
            form.cell(None, **dict(STEP, gain=2.0))

    def test_a_decode_name_spells_no_tokens(self):
        self.assertEqual(form.cell(None, **STEP).name, "decode-alt-k4-64x64")
        self.assertEqual(form.cell(None, **dict(STEP, group=2, dv=32, state="carried", H=4)).name,
                         "decode-alt-k4-64x64-q2-dv32-carried-h4")

    def test_a_decode_cell_draws_its_counts_on_each_head_and_its_state_after_its_operands(self):
        made = form.cell(None, **dict(STEP, group=2, H=2, B=2))
        drawn = decode.realize(made, device="cpu")
        self.assertEqual([tuple(x.shape) for x in drawn.read], [(2, 1, 4, 64)] * 2)
        self.assertEqual([tuple(x.shape) for x in drawn.write], [(2, 1, 2, 64)] * 2)
        self.assertEqual(tuple(drawn.v.shape), (2, 1, 2, 64))
        self.assertIsNone(drawn.entry)
        self.assertEqual({int(n) for n in (drawn.write[0] != 0).sum(-1).flatten()}, {4})
        self.assertEqual({int(n) for n in (drawn.read[1] != 0).sum(-1).flatten()}, {4})
        self.assertEqual({int(n) for n in (drawn.read[0] != 0).sum(-1).flatten()}, {64})
        #: each read head is its own draw
        self.assertFalse(torch.equal(drawn.read[1][:, :, 0], drawn.read[1][:, :, 1]))
        carried = decode.realize(dataclasses.replace(made, state="carried"), device="cpu")
        self.assertEqual(tuple(carried.entry.shape), (4, 64 * 64, 65))
        self.assertTrue(bool((carried.entry[..., 64] >= 0).all()))
        #: the state is drawn after every operand, so binding one moves none of them
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(drawn.read + drawn.write, carried.read + carried.write,
                                                                strict=True)))
        self.assertTrue(torch.equal(drawn.v, carried.v))


class Producers(unittest.TestCase):
    def test_a_producer_cell_draws_at_its_scale_and_masks_raggedly(self):
        """The SCALE is the cell's reason to exist -- it is what moves the support boundary two implementations
        disagree about -- and the mask is RAGGED, because a uniform mask is a narrower cell and not a masked one."""
        near_dense, mask = producer.realize(cell("producer-w256-s0.5-dense-a1.5"))
        far, ragged = producer.realize(cell("producer-w256-s30-masked-a1.5"))
        self.assertEqual((tuple(near_dense.shape), near_dense.dtype), ((8, 256), torch.float64))
        self.assertIsNone(mask)
        self.assertGreater(far.std().item(), 10 * near_dense.std().item())
        live = ragged.sum(dim=-1)
        self.assertEqual(len(set(live.tolist())), 8)  #: a different live width per row

    def test_a_producer_cell_refuses_an_alpha_no_shipped_producer_solves(self):
        with self.assertRaisesRegex(ValueError, "shipped producer"):
            form.cell(None, kind="producer", seed=0, tokens=8, routing={"topology": [8], "write": ["entmax1.7"]})


if __name__ == "__main__":
    unittest.main()

