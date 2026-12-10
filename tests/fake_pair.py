"""A PAIR a comparison test can run (`fsla_devtools.compare.pair.Pair`): a subject and a reference over central carry cells
that compute a few slots from the cell's facts alone, so no draw and no device is needed. The call's parameters plant
what a test asks for: ``bump`` moves one slot of the subject's ``y`` by that much and ``drop`` leaves slots out; ``crash``
ends the subject's process as a device fault does (`"abort"`, its signal) and ``hang`` sleeps that many seconds in it, as a
kernel that never returns does. The subject refuses a call that is not whole 64-token tiles, as a kernel refuses a shape
outside its contract."""
from __future__ import annotations

import os
import signal
import time

import torch

from fsla_devtools.cells import build, central
from fsla_devtools.compare import Cell, Clause, Rule
from fsla_devtools.compare.drawn import Space
from fsla_devtools.compare.pair import Pair

SERVED = "carry-dense-16x16-T1024-s3777"
REFUSED = "carry-dead-16x16-T16-carried-s12256"
#: the cells this pair takes: its served one and two it refuses
TAKES = (SERVED, REFUSED, "carry-deposit-16x16-T16-s5783")
REFUSAL = "whole 64-token tiles"


def cells():
    return [build(central().cell(name)) for name in TAKES]


def prepare(cell, params):
    return {"cell": cell, **params}


def _slots(cell):
    n = cell.tokens // 16
    y = torch.linspace(0.5, 2.0, n, dtype=torch.float64)
    return {"y": y, "state": torch.arange(n, dtype=torch.float32) + 1.0}


def subject(call):
    cell = call["cell"]
    if call.get("crash") == "abort":
        os.kill(os.getpid(), signal.SIGABRT)
    if call.get("hang"):
        time.sleep(call["hang"])
    if cell.tokens % 64:
        raise ValueError(f"{cell.name}: a call of {cell.tokens} tokens is not {REFUSAL}")
    out = _slots(cell)
    out["y"] = out["y"].clone()
    out["y"][1] += call.get("bump", 0.0)
    for slot in call.get("drop", ()):
        del out[slot]
    return out


def reference(call):
    out = _slots(call["cell"])
    return out, {"y": Cell(magnitudes=out["y"].abs())}


def _from_magnitudes(reference, cell):
    """A rule that reads its cell: 1e-3 of the operand magnitude."""
    return (Clause(atol=1e-3 * cell.magnitudes),)


Y = Rule("fake y", clauses=(Clause(atol=1e-6, rtol=1e-4),), derive=_from_magnitudes)
STATE = Rule("fake state", clauses=(Clause(atol=0.0),))
#: a rule whose one clause swallows any planted error
LOOSE = Rule("fake loose", clauses=(Clause(atol=1e9),))

#: the subject's contract as a space: whole 64-token tiles, at most 4096 leaves
SPACE = Space(depths=(1, 2), widths=(16, 32), dv=(32, 64), tokens=range(64, 257, 64), token_granule=64,
              states=("none", "fresh", "carried"), wirings=("dense", "alt"), draws=("iid", "cohort"), live=(4,),
              cohorts=(16,), max_leaves=4096)
PAIR = Pair(name="fake", cells=cells, prepare=prepare, subject=subject, reference=reference,
            slots={"y": Y, "state": STATE}, serves=lambda cell: REFUSAL if cell.tokens % 64 else None, space=SPACE)


def carry_cells():
    """Every central carry cell: the pair `MANY` takes them all (a comparison of as many arms as a test asks for)."""
    return [build(central().cell(name)) for name in sorted(central().cells) if name.startswith("carry-")]


#: the same pair over every central carry cell
MANY = Pair(name="many", cells=carry_cells, prepare=prepare, subject=subject, reference=reference,
            slots={"y": Y, "state": STATE}, serves=PAIR.serves)
#: the same pair under a rule with no teeth
TOOTHLESS = Pair(name="toothless", cells=cells, prepare=prepare, subject=subject, reference=reference,
                 slots={"y": LOOSE, "state": STATE}, serves=PAIR.serves)
#: the same pair with no contract: every cell served
UNSERVING = Pair(name="unserving", cells=cells, prepare=prepare, subject=subject, reference=reference,
                 slots={"y": Y, "state": STATE})


def derived_set():
    """A derived set: the served cell and a refused one, each held to the contract."""
    return cells()[:2]
