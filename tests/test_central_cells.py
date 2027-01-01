"""The central registry: every file loads into the one form, every name is computed from its cell's fields and no record
writes one, a record holds its input and nothing a package runs it with or says of its draw, and the frozen corners
stay. Needs torch, on the host: the draws' properties are `tests/test_cell_generators.py`'s and the cells' realization
on the device is `tests/device_cells.py`.
`python -m unittest tests.test_central_cells`"""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import torch

from fsla_devtools.cells import FILES, build, carry, cell, central, decode, form, layer, producer, qkv

#: THE CORNERS, frozen: a named region of the distribution, once a cell, never leaves the registry.
CORNERS = ("carry-tied-k4-256x256-T1024-s35906", "carry-concentrated-256x256-T1024-s24995",
           "carry-flip-256x256-T1536-s51937", "carry-onehot-16x16-T1024-s64903",
           "carry-anti-64x64-T1024-carried-s28813", "carry-cold-64x64-T1024-sup0.125-carried-s15479",
           "carry-readonly-64x64-T1024-carried-s25978")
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
        self.assertEqual(carry.declared_sparsity(cell("carry-alt-k4-16x16x16-T256-s18771")),
                         ((False, True), (True, False), (False, True)))
        #: a tied read level declares what its write side does: both sides of a tied k4 level are sparse
        self.assertEqual(carry.declared_sparsity(cell("carry-tied-k4-256x256-T1024-s35906")), ((True, True), (True, True)))
        self.assertEqual(carry.declared_sparsity(cell("carry-anti-64x64-T1024-carried-s28813")), ((False, False),) * 2)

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
            if c.kind == "carry":
                families.setdefault((bases, c.tokens, c.seed, c.routing), []).append(c)
        widths = sorted(sorted(c.dv for c in family) for family in families.values() if len(family) > 1)
        self.assertEqual(widths, [[32, 40, 64], [32, 64], [32, 96]])
        for family in families.values():
            self.assertEqual(len({dataclasses.replace(c, dv=64) for c in family}), 1)

    def test_the_flip_cell_states_its_own_period_and_the_form_states_no_window(self):
        self.assertFalse(hasattr(carry, "WINDOW"))
        self.assertNotIn("WINDOW", carry.__all__)
        flip = build(central().cell("carry-flip-256x256-T1536-s51937"))
        self.assertEqual(flip.flip_period, 512)
        for c in map(build, central().cells.values()):
            self.assertEqual(c.draw == "flip", c.flip_period is not None, c.name)

    def test_the_flip_draw_flips_level_zeros_write_half_every_period_tokens(self):
        for period in (4, 8):
            c = dataclasses.replace(build(central().cell("carry-flip-256x256-T1536-s51937")), tokens=32, flip_period=period)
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
        self.assertEqual(cell("carry-alt-k4-256x256-T1024-q4-s63104").group, 4)
        self.assertEqual(cell("carry-cohort-k16-c64-256x256-T1024-s61237").cohort, 64)
        self.assertEqual(cell("carry-dense-64x64-T256-sup0.25-carried-s48269").support, 0.25)
        self.assertEqual(cell("carry-alt-k4-256x256-T65536-h4-s28843").H, 4)
        decode = cell("layer-alt-entmax1.5-16x16-T128-w128-b2-h2-dec8-fp32-s4")
        self.assertEqual((decode.H, decode.decode_steps, decode.dtype, decode.gain), (2, 8, "fp32", 1.0))
        continued = cell("layer-alt-entmax2-16x16x16x16-T4096-w2048-q4-h4-g2-ctx65536-s7431")
        self.assertEqual((continued.context, continued.tokens, continued.decode_steps), (65536, 4096, 0))
        self.assertEqual(cell("layer-dense-softmax-256-T128-w128-b2-h2-dec8-fp32-s10").routing.write, ("softmax",))
        self.assertEqual(cell("layer-alt-entmax1.5-8x8x8x8-T512-w512-b2-g8-s3").gain, 8.0)
        self.assertEqual(cell("producer-w16-s30-masked-a2").routing.write, ("entmax2",))
        for power in range(12, 21):
            tokens = 1 << power
            qkv = cell(f"qkv-L{tokens}-dv64-h4")
            layer = cell(f"layer-alt-entmax2-16x16x16x16-T{tokens}-w2048-h4-g2-s7401")
            self.assertEqual((qkv.H, qkv.tokens, qkv.seed), (4, tokens, 0))
            self.assertEqual((layer.H, layer.group, layer.tokens, layer.gain, layer.seed), (4, 1, tokens, 2, 7401))
        step = cell("decode-alt-k4-256x256-q4-carried-h4-s7106")
        self.assertEqual((step.group, step.H, step.state, step.tokens, step.dv), (4, 4, "carried", 1, 64))
        self.assertEqual(cell("decode-alt-k4-64x64-q2-dv32-s7102").dv, 32)

    def test_every_renamed_cell_maps_to_a_cell_the_registry_holds_and_no_new_name_is_an_old_one(self):
        from fsla_devtools.cells import canonical, renames

        moved = renames()
        self.assertEqual(len(moved), 97)
        self.assertLessEqual(set(moved.values()), set(central().cells))
        self.assertFalse(set(moved) & set(central().cells), "an old name is a cell again")
        self.assertFalse(set(moved) & set(moved.values()))
        for old, new in moved.items():
            self.assertEqual(canonical(old), new)
            self.assertEqual(canonical(new), new)

    def test_the_seed_is_the_last_part_of_a_name_unless_it_is_the_kinds_standard(self):
        self.assertEqual(form.cell(None, **dict(RECORD, seed=1337)).name, "carry-dense-16x16-T16-s1337")
        self.assertEqual(form.cell(None, **dict(STEP, seed=7101, group=2, state="carried", H=4)).name,
                         "decode-alt-k4-64x64-q2-carried-h4-s7101")
        layer = {"topology": [8], "write": ["softmax"], "read": [["softmax"]]}
        self.assertEqual(form.cell(None, kind="layer", seed=5, tokens=64, routing=layer, dtype="fp32").name,
                         "layer-dense-softmax-8-T64-h1-fp32-s5")
        #: a producer's and a QKV cell's standard seeds are not named; any other seed is
        self.assertEqual(cell("producer-w256-s0.5-dense-a1.5").seed, 20260915)
        self.assertEqual(cell("qkv-L1024-dv64").seed, 0)
        self.assertEqual(form.cell(None, kind="qkv", seed=3, tokens=8).name, "qkv-L8-dv64-s3")
        self.assertEqual(form.cell(None, kind="qkv", seed=0, tokens=8).name, "qkv-L8-dv64")

    def test_vary_over_the_seed_declares_a_cell_per_seed_named_by_its_seed(self):
        from fsla_devtools.cells import Registry

        doc = {"schema": 1, "data": "fsla_devtools.cells.form:cell",
               "bases": [{"name": "flat", "kind": "carry", "routing": DENSE_16, "tokens": 16, "tier": "oracle"}],
               "cells": [{"from": ["flat"], "vary": {"seed": [1, 2, 3]}}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seeds.json"
            path.write_text(json.dumps(doc))
            registry = Registry.load([path])
        self.assertEqual(sorted(registry.cells), [f"carry-dense-16x16-T16-s{seed}" for seed in (1, 2, 3)])
        self.assertEqual({build(record).seed for record in registry.cells.values()}, {1, 2, 3})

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

    def test_a_decode_cell_is_steps_of_counted_entries_and_one_read_tuple_or_one_a_read_head(self):
        with self.assertRaisesRegex(ValueError, "one or more"):
            form.cell(None, **dict(STEP, tokens=0))
        with self.assertRaisesRegex(ValueError, "routing takes"):
            form.cell(None, **dict(STEP, routing={"topology": [64], "write": ["softmax"], "read": [["dense"]]}))
        with self.assertRaisesRegex(ValueError, "a cycle of them its group of 3 reads by"):
            form.cell(None, **dict(STEP, group=3, routing=dict(ALT_K4, read=[["dense", "k4"], ["k4", "dense"]])))
        with self.assertRaisesRegex(ValueError, "permutation of its 2 levels"):
            form.cell(None, **dict(STEP, order=[0, 0]))
        with self.assertRaisesRegex(ValueError, "reads none of"):
            form.cell(None, **dict(RECORD, order=[0, 1]))
        with self.assertRaisesRegex(ValueError, "more digits than"):
            form.cell(None, **dict(STEP, routing={"topology": [16, 16], "write": ["k32", "dense"],
                                                  "read": [["dense", "k4"]]}))
        with self.assertRaisesRegex(ValueError, "steps from one of"):
            form.cell(None, **dict(STEP, state="none"))
        with self.assertRaisesRegex(ValueError, "reads none of"):
            form.cell(None, **dict(STEP, gain=2.0))

    def test_a_decode_name_spells_its_tokens_only_past_one_step(self):
        self.assertEqual(form.cell(None, **STEP).name, "decode-alt-k4-64x64-s0")
        self.assertEqual(form.cell(None, **dict(STEP, group=2, dv=32, state="carried", H=4)).name,
                         "decode-alt-k4-64x64-q2-dv32-carried-h4-s0")
        self.assertEqual(form.cell(None, **dict(STEP, tokens=64)).name, "decode-alt-k4-64x64-T64-s0")

    def test_a_routing_no_wiring_spells_is_spelled_per_level_and_a_declared_order_is_named(self):
        """Per level, write side then each read side, where a wiring word does not spell it; a routing a wiring spells keeps
        its short name; a carry routing no wiring spells is still refused."""
        uneven = {"topology": [64, 64], "write": ["k3", "k5"], "read": [["k7", "k2"]]}
        self.assertEqual(form.cell(None, **dict(STEP, routing=uneven)).name, "decode-w.k3.k5-r.k7.k2-64x64-s0")
        dead = {"topology": [16, 16], "write": ["zero", "zero"], "read": [["dense", "k4"]]}
        self.assertEqual(form.cell(None, **dict(STEP, routing=dead, order=[1, 0])).name,
                         "decode-w.zero.zero-r.dense.k4-16x16-o10-s0")
        heads = dict(ALT_K4, read=[["dense", "k4"], ["k4", "dense"]])
        self.assertEqual(form.cell(None, **dict(STEP, group=2, routing=heads)).name,
                         "decode-w.k4.dense-r.dense.k4-r.k4.dense-64x64-q2-s0")
        tied = {"topology": [4, 5], "write": ["entmax1.5", "softmax"], "read": [["tied", "softmax"]]}
        self.assertEqual(form.cell(None, kind="layer", seed=7, tokens=40, hidden=96, B=3, H=2, dv=32, routing=tied).name,
                         "layer-w.entmax1.5.softmax-r.tied.softmax-4x5-T40-w96-b3-dv32-h2-s7")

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

    def test_a_zero_side_draws_nothing_and_differing_read_heads_draw_each_its_entry(self):
        dead = form.cell(None, **dict(STEP, routing={"topology": [16, 16], "write": ["zero", "zero"],
                                                     "read": [["dense", "k4"]]}))
        drawn = decode.realize(dead, device="cpu")
        self.assertTrue(all(bool((w == 0).all()) for w in drawn.write))
        self.assertEqual({int(n) for n in (drawn.read[1] != 0).sum(-1).flatten()}, {4})
        heads = form.cell(None, **dict(STEP, group=4, H=2, B=2,
                                       routing=dict(ALT_K4, read=[["dense", "k4"], ["k4", "dense"]])))
        drawn = decode.realize(heads, device="cpu")
        self.assertEqual([tuple(x.shape) for x in drawn.read], [(2, 1, 8, 64)] * 2)
        #: read head g of every write head reads by the cycle's tuple g mod 2: level 0 dense on even heads, k4 on odd
        counts = (drawn.read[0] != 0).sum(-1)
        self.assertEqual({int(n) for n in counts[:, :, 0::2].flatten()}, {64})
        self.assertEqual({int(n) for n in counts[:, :, 1::2].flatten()}, {4})

    def test_a_chain_draws_a_token_a_step(self):
        chain = form.cell(None, **dict(STEP, tokens=8, H=2))
        drawn = decode.realize(chain, device="cpu")
        self.assertEqual([tuple(x.shape) for x in drawn.write], [(1, 8, 2, 64)] * 2)
        self.assertEqual(tuple(drawn.v.shape), (1, 8, 2, 64))
        #: one step's draw is the chain's of one token: a step cell's tensors never moved with the chain's form
        one = decode.realize(form.cell(None, **dict(STEP, H=2)), device="cpu")
        self.assertEqual(tuple(one.write[0].shape), (1, 1, 2, 64))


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


class PairedInputs(unittest.TestCase):
    """The sweep's dense cell takes its alternating partner's seed: the pair draws the same hidden states, values, gains
    and entry state and differs only in routing."""

    @staticmethod
    def pairs(kind, prefix, dense_word, alt_word):
        """``(dense, alternating)`` cell pairs of the sweep: a dense cell whose alternating partner is of its topology,
        read terms, write heads and seed."""
        cells = {name: build(record) for name, record in central().cells.items()}
        found = []
        for name, dense in cells.items():
            if dense.kind != kind or not name.startswith(f"{kind}-dense-{dense_word}") or dense.tokens != 65536:
                continue
            partner = cells.get(name.replace(f"{kind}-dense-{dense_word}", f"{kind}-alt-{alt_word}", 1))
            if partner is not None and partner.seed == dense.seed:
                found.append((dense, partner))
        return found

    def test_every_dense_layer_cell_of_the_sweep_has_a_partner_of_its_seed(self):
        pairs = self.pairs("layer", "layer", "softmax-", "entmax2-")
        self.assertEqual({(d.routing.N, d.decode_steps) for d, _ in pairs},
                         {(256, 0), (4096, 0), (65536, 0), (1048576, 0), (65536, 1)})
        self.assertTrue(all(d.seed == (7430 if d.decode_steps else 7401) for d, _ in pairs))
        for dense, alt in pairs:
            self.assertEqual((dense.routing.topology, dense.group, dense.H, dense.hidden, dense.dv, dense.gain),
                             (alt.routing.topology, alt.group, alt.H, alt.hidden, alt.dv, alt.gain))
            self.assertNotEqual(dense.routing, alt.routing)

    def test_every_dense_carry_cell_of_the_sweep_has_a_partner_of_its_seed(self):
        pairs = self.pairs("carry", "carry", "", "k2-")
        self.assertEqual(sorted(d.seed for d, _ in pairs), [7510, 7512, 7514, 30518])
        for dense, alt in pairs:
            self.assertEqual((dense.routing.topology, dense.group, dense.H, dense.dv, dense.state),
                             (alt.routing.topology, alt.group, alt.H, alt.dv, alt.state))
            self.assertNotEqual(dense.routing, alt.routing)

    def test_operand_seeds_are_distinct_between_roles_and_adjacent_roots(self):
        from fsla_devtools.cells.streams import Stream

        seeds = [role.seed(root) for role in Stream for root in (7401, 7402)]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_forward_draws_are_independent_of_unrelated_geometry(self):
        base = cell("layer-alt-entmax2-16x16x16x16-T65536-w2048-q4-h4-g2-s7401")

        def draw(**kwargs):
            return layer.realize(dataclasses.replace(base, tokens=16, **kwargs), device="cpu")

        a, b = draw(context=17), draw(context=39)
        self.assertTrue(torch.equal(a.prefill[0], b.prefill[0]))
        self.assertTrue(torch.equal(a.prefill[1], b.prefill[1]))
        self.assertTrue(torch.equal(a.v, draw(context=17, hidden=384).v))
        self.assertFalse(torch.equal(a.x[:, :16], a.prefill[0]))
        self.assertFalse(torch.equal(a.x, draw(context=17, seed=91).x))
        q, k, v = qkv.realize(form.Cell(kind="qkv", seed=0, tokens=16), device="cpu")
        self.assertFalse(torch.equal(q, k) or torch.equal(q, v) or torch.equal(k, v))

    def test_layer_gain_control_holds_the_draw_fixed(self):
        stem = "layer-alt-entmax2-16x16x16x16-T65536-w2048-q4-h4"
        controls = [cell(f"{stem}{suffix}-s7401") for suffix in ("-g0.25", "-g0.5", "", "-g2", "-g4")]
        self.assertEqual([c.gain for c in controls], [0.25, 0.5, 1, 2, 4])
        draws = [layer.realize(dataclasses.replace(c, tokens=64), device="cpu") for c in controls]
        for draw in draws[1:]:
            self.assertTrue(torch.equal(draw.x, draws[0].x))
            self.assertTrue(torch.equal(draw.v, draws[0].v))

    def test_a_pair_of_layer_cells_draws_the_same_hidden_states_and_values(self):
        for dense, alt in self.pairs("layer", "layer", "softmax-", "entmax2-"):
            a, b = (layer.realize(dataclasses.replace(c, tokens=64), device="cpu") for c in (dense, alt))
            self.assertTrue(torch.equal(a.x, b.x) and torch.equal(a.v, b.v), dense.name)

    def test_a_pair_of_carry_cells_draws_the_same_values_gains_and_entry_state(self):
        for dense, alt in self.pairs("carry", "carry", "", "k2-"):
            small = {"tokens": 64, "H": 1, "state": "carried" if dense.routing.N <= 65536 else "fresh"}
            a, b = (carry.realize(dataclasses.replace(c, **small), device="cpu") for c in (dense, alt))
            self.assertTrue(torch.equal(a.v, b.v) and torch.equal(a.gain, b.gain), dense.name)
            self.assertEqual(a.entry is None, b.entry is None)
            if a.entry is not None:
                self.assertTrue(torch.equal(a.entry, b.entry), dense.name)
            #: the routing is what differs
            self.assertFalse(all(torch.equal(x, y) for x, y in zip(a.write, b.write, strict=True)), dense.name)

    def test_populated_decode_pairs_differ_only_in_routing_and_note(self):
        for tokens in (4096, 16384, 65536, 262144, 1048576):
            dense, alt = (build(central().cells[f"layer-{kind}-16x16x16x16-T{tokens}-w2048-q4-h4-g2-dec1-s7430"])
                          for kind in ("dense-softmax", "alt-entmax2"))
            self.assertEqual(dataclasses.replace(dense, routing=alt.routing, note=alt.note), alt)
            self.assertEqual(dense.routing.topology, alt.routing.topology)
            self.assertEqual(dense.routing.write, ("softmax",) * 4)
            self.assertEqual(dense.routing.read, (dense.routing.write,) * 4)

    def test_the_sweeps_dense_decode_cell_is_its_alternating_partners_seed(self):
        dense, alt = (build(central().cells[f"decode-{kind}-16x16x16x16-q4-carried-h4-s7433"])
                      for kind in ("dense", "alt-k2"))
        self.assertEqual((dense.seed, dense.H, dense.group, dense.state, dense.dv, dense.routing.topology),
                         (alt.seed, alt.H, alt.group, alt.state, alt.dv, alt.routing.topology))
        self.assertNotEqual(dense.routing, alt.routing)

    def test_a_pair_of_decode_cells_draws_the_same_values_and_entry_state(self):
        a, b = (decode.realize(build(central().cells[f"decode-{kind}-16x16x16x16-q4-carried-h4-s7433"]), device="cpu")
                for kind in ("dense", "alt-k2"))
        self.assertTrue(torch.equal(a.v, b.v) and torch.equal(a.entry, b.entry))
        #: the routing is what differs
        self.assertFalse(all(torch.equal(x, y) for x, y in zip(a.write, b.write, strict=True)))

    def test_a_decode_cells_values_do_not_move_with_its_routing(self):
        k4 = form.cell(None, **STEP)
        every = {"topology": [64, 64], "write": ["dense", "dense"], "read": [["dense", "dense"]]}
        dense = form.cell(None, **dict(STEP, routing=every))
        a, b = (decode.realize(dataclasses.replace(c, state="carried"), device="cpu") for c in (k4, dense))
        self.assertTrue(torch.equal(a.v, b.v) and torch.equal(a.entry, b.entry))

    def test_a_carry_cells_values_do_not_move_with_its_routing_or_its_group(self):
        k4 = per_form([16, 16], ("k4", "dense"), ("dense", "k4"))
        dense = per_form([16, 16], ("dense", "dense"), ("dense", "dense"))
        a, b = (carry.realize(c, device="cpu") for c in (k4, dense))
        self.assertTrue(torch.equal(a.v, b.v) and torch.equal(a.gain, b.gain))


def per_form(widths, write, read):
    routing = {"topology": widths, "write": list(write), "read": [list(read)]}
    return form.cell(None, kind="carry", seed=3, routing=routing, tokens=64, tier="oracle")


if __name__ == "__main__":
    unittest.main()

