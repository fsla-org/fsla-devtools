"""PATHS a comparison of paths can run (`fsla_devtools.compare.pair.run_paths`) over the cells of tests/fake_pair.py: ``A``
the reference, ``B`` it moved by a small bump, ``C`` it moved further and refusing a call that is not whole 64-token tiles,
as a kernel does. A relation of them is judged under `RULES` or measured."""
from __future__ import annotations

import torch

from fsla_devtools.compare import Cell, Layout
from tests.fake_pair import REFUSAL, STATE, Y

RULES = {"y": Y, "state": STATE}
NO_RULES = None


def _reference(call):
    n = call["cell"].tokens // 16
    y = torch.linspace(0.5, 2.0, n, dtype=torch.float64)
    state = torch.arange(n, dtype=torch.float32) + 1.0
    return {"y": y, "state": state}, {"y": Cell(magnitudes=y.abs(), layout=Layout(token_axis=0, window=16))}


def path_a(call):
    return _reference(call)


def path_b(call):
    out, cells_ = _reference(call)
    out["y"] = out["y"] + 1e-5
    return out, cells_


def path_c(call):
    if call["cell"].tokens % 64:
        raise ValueError(f"{call['cell'].name}: a call of {call['cell'].tokens} tokens is not {REFUSAL}")
    out, cells_ = _reference(call)
    out["y"] = out["y"] + 0.01 * (1 + torch.arange(out["y"].numel(), dtype=torch.float64) / 100)
    if call.get("nan"):
        out["y"][0] = float("nan")
    return out, cells_
