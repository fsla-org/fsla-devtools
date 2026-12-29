"""THE COMPARISON OF TWO THINGS UNDER A TOLERANCE RULE, slot by slot: one primitive for every comparison of a subject
against its reference -- a kernel against its fp64 oracle, one commit's surface against another's (`diff.per_slot`).

A RULE (`Rule`) is a function of the reference's output and the CELL (`Cell`: the facts of the comparison the output
does not carry -- an operand magnitude, an upstream seam's declared error) that returns, for every slot, a tuple of
CLAUSES (`Clause`). A clause is an ``(atol, rtol)`` pair, either optional: a slot PASSES it when its absolute error is
at most ``atol`` OR its relative error (to the reference's value) at most ``rtol``, so it may be off by
``max(rtol * |reference|, atol)``. A slot must pass EVERY clause, so its allowance is the smallest clause's
(`allowances`); a slot whose allowance is zero must be exact, and a slot that is not finite on either side fails.
`slots_close` holds two outputs to it and returns what it judged, the worst slot and the clause that bound it
(`assert_slots_close`, the same as an assertion);
`MARGINS_FILE`, where set, receives one
JSON line a comparison (the worst passing error over its allowance, how many slots each clause bound, and the frontier a
rule's clauses are read off). A workspace's rules and their derivations are its own; this is their form.

Symbols: a SLOT is one element of an output tensor; a rule's CLAUSE an ``(atol, rtol)`` pair. Standard library until a
comparison runs: torch is imported where it is called.
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from .statistics import Layout, error_statistics

if TYPE_CHECKING:
    import torch

#: Where each comparison's margins go, one JSON line apiece (`_margins`); None records nothing. A workspace's test
#: configuration sets it (a pytest option, the test's undeclared outputs).
MARGINS_FILE: str | None = None


class Clause(NamedTuple):
    """ONE CLAUSE of a slot's rule: the slot passes it when its absolute error is at most ``atol`` OR its relative error
    is at most ``rtol`` (so it may be off by ``max(rtol * |reference|, atol)``); a bound left None is not set, and a
    clause with one bound is just that bound. ``atol`` is a number or a tensor of the reference's shape (a per-slot
    bound)."""

    atol: float | torch.Tensor | None = None
    rtol: float | None = None


@dataclass(frozen=True)
class Cell:
    """THE FACTS OF THE CELL a rule reads, that the reference's output does not carry: ``upstream_atol``, an absolute
    error the cell's own upstream declares and derives (a seam's declared error, a store's derived step allowance), a
    float or a tensor of the reference's shape, added to every clause's atol (a clause with only an rtol gains an atol
    of it); ``magnitudes``, the operand-side sizes a rule that derives its own clause from them reads; and ``layout``, which
    axes of the output are its tokens and heads (`fsla_devtools.compare.statistics.Layout`), which the statistics split by."""

    upstream_atol: float | torch.Tensor = 0.0
    magnitudes: torch.Tensor | None = None
    layout: Layout | None = None


@dataclass(frozen=True)
class Rule:
    """ONE TOLERANCE RULE: called with the reference's output and the cell, it returns the tuple of `Clause` every slot of
    the output must pass. ``clauses`` are its measured or derived clauses, the same for every slot; ``derive``, where the
    rule reads the output or the cell for a clause, returns more (``derive(reference, cell)``). The cell's
    ``upstream_atol`` is added to every clause's atol."""

    name: str
    clauses: tuple[Clause, ...]
    derive: Callable[[torch.Tensor, Cell], tuple[Clause, ...]] | None = None

    def __call__(self, reference: torch.Tensor, cell: Cell | None = None) -> tuple[Clause, ...]:
        import torch

        cell = cell if cell is not None else Cell()
        clauses = self.clauses + (self.derive(reference, cell) if self.derive is not None else ())
        up = cell.upstream_atol
        if not isinstance(up, torch.Tensor) and up == 0.0:
            return clauses
        return tuple(Clause(atol=(0.0 if c.atol is None else c.atol) + up, rtol=c.rtol) for c in clauses)


def describe(clause: Clause) -> str:
    """A clause as a failure names it: its atol (``per slot`` for a tensor) and its rtol."""
    import torch

    atol = clause.atol if not isinstance(clause.atol, torch.Tensor) else "per slot"
    return f"clause (atol {atol}, rtol {clause.rtol})"


def clause_allowances(reference, clauses):
    """Each clause's allowance per slot, stacked: a slot may be off by ``max(rtol * |reference|, atol)`` under a clause, a
    bound left unset not counting (`Clause`). Every derived term is moved to the reference's device and fp64 here: a
    rule's clause or cell may be built on the host while the reference's output is on a card."""
    import torch

    s = reference.double().abs()
    zero = torch.zeros_like(s)
    rows = []
    for clause in clauses:
        assert clause.atol is not None or clause.rtol is not None, "a clause sets at least one bound"
        atol = zero if clause.atol is None else torch.as_tensor(clause.atol, dtype=torch.float64, device=s.device).expand_as(s)
        rtol = zero if clause.rtol is None else clause.rtol * s
        rows.append(torch.maximum(atol, rtol))
    return torch.stack(rows)


def _smallest(reference, clauses):
    """``(allowance, binding)`` of ``clauses`` at ``reference``: the smallest clause's allowance per slot and its index;
    no clause allows anything."""
    import torch

    if not clauses:
        return torch.full_like(reference.double(), math.inf), torch.zeros_like(reference, dtype=torch.long)
    return clause_allowances(reference, clauses).min(dim=0)


def allowances(reference, rule, cell=None):
    """Each slot's allowed error under ``rule`` (`Rule`, read at the reference's output and the cell), and which clause
    sets it: a slot must pass EVERY clause, so its allowance is the smallest clause's. Returns ``(allowance, binding)``,
    ``binding`` the index of the tightest clause per slot."""
    return _smallest(reference, rule(reference, cell))


@dataclass(frozen=True)
class Judged:
    """Two outputs judged slot by slot: each slot's error, allowance, binding clause and error over allowance, and which
    slots fail."""

    err: torch.Tensor
    allowance: torch.Tensor
    binding: torch.Tensor
    ratio: torch.Tensor
    bad: torch.Tensor

    @property
    def failed(self) -> int:
        return int(self.bad.sum())

    @property
    def worst(self) -> int:
        """The flat index of the slot with the largest error against its allowance."""
        import torch

        return int(torch.argmax(self.ratio.flatten()))

    def at(self, index: int, shape) -> tuple[int, ...]:
        import torch

        return tuple(int(x) for x in torch.unravel_index(torch.tensor(index), tuple(shape)))


def judge(actual, reference, allowance, binding) -> Judged:
    """``actual`` against ``reference`` (one shape, fp64) under a per-slot ``allowance`` and its ``binding`` clause: a
    slot fails unless both operands and its error are finite and the error is within its allowance, so a slot not finite
    on either side fails whatever the allowance."""
    import torch

    err = (actual - reference).abs()
    finite = torch.isfinite(actual) & torch.isfinite(reference) & torch.isfinite(err)
    bad = ~(finite & (err <= allowance))
    ratio = torch.where(err == 0, 0.0, err / allowance).nan_to_num(nan=math.inf)
    ratio = torch.where(finite, ratio, torch.full_like(ratio, math.inf))
    return Judged(err=err, allowance=allowance, binding=binding, ratio=ratio, bad=bad)


def slots_close(actual, reference, *, rule, what, cell=None) -> dict:
    """THE RULE, PER SLOT, as numbers: the subject and the reference produce the same shape, and each slot's error is
    inside the allowance ``rule`` returns for it (`allowances`): the slot passes a clause when its absolute error is within
    the clause's ``atol`` OR its relative error within its ``rtol``, and must pass every clause. The comparison reads
    nothing else: what the cell declares (an upstream seam's error) is in the ``cell`` the rule reads. A slot whose
    allowance is zero must be exactly zero; a slot that is not finite on either side fails. Returns what the rule judged:
    ``slots`` and ``failed`` (their counts), ``worst`` (the slot of the largest error over its allowance: where, its
    error, allowance and ratio, the clause that set it, the kernel's and the oracle's values) and ``message``, the
    failure's text naming the worst slot, None where every slot passed. Two shapes are refused (`AssertionError`)."""
    a, r = actual.double(), reference.double()
    assert a.shape == r.shape, f"{what}: the kernel's shape {tuple(a.shape)} is not the oracle's {tuple(r.shape)}"
    clauses = rule(r, cell)
    allowance, binding = _smallest(r, clauses)
    judged = judge(a, r, allowance, binding)
    margins = _margins(rule, len(clauses), what, judged.err, r, judged.ratio, judged.bad, binding)
    out = {"slots": judged.err.numel(), "failed": judged.failed, "worst": None, "message": None, "margins": margins,
           "statistics": error_statistics(a, r, cell.layout if cell is not None else None)}
    if not judged.err.numel():
        return out
    i = judged.worst
    named = describe(clauses[int(binding.flatten()[i])]) if clauses else "no clause"
    out["worst"] = {"at": list(judged.at(i, a.shape)), "error": float(judged.err.flatten()[i]),
                    "allowance": float(allowance.flatten()[i]), "ratio": float(judged.ratio.flatten()[i]),
                    "clause": named, "kernel": float(a.flatten()[i]), "oracle": float(r.flatten()[i])}
    if judged.failed:
        w = out["worst"]
        out["message"] = (
            f"{what}: {judged.failed} of {judged.err.numel()} slots are off the oracle ({rule.name}); the worst, at "
            f"{tuple(w['at'])}, is off by {w['error']:.4g} against an allowance of {w['allowance']:.4g} set by "
            f"{named} (kernel {w['kernel']:.6g}, oracle {w['oracle']:.6g})")
    out["worst"] = {k: _finite(v) for k, v in out["worst"].items()}
    return out


def _finite(value):
    """Keep the failure message, with JSON null for an unrepresentable diagnostic number."""
    return None if isinstance(value, float) and not math.isfinite(value) else value


def slots_measured(actual, reference, *, what, cell=None) -> dict:
    """A COMPARISON THAT JUDGES NOTHING: the subject's and the reference's slots as `slots_close` returns them, with
    the statistics alone (`fsla_devtools.compare.statistics`) and no rule -- ``failed``, ``worst``, ``message`` and ``margins``
    are None. Two shapes are refused (`AssertionError`)."""
    a, r = actual.double(), reference.double()
    assert a.shape == r.shape, f"{what}: the subject's shape {tuple(a.shape)} is not the reference's {tuple(r.shape)}"
    return {"slots": a.numel(), "failed": None, "worst": None, "message": None, "margins": None,
            "statistics": error_statistics(a, r, cell.layout if cell is not None else None)}


def assert_slots_close(actual, reference, *, rule, what, cell=None):
    """THE RULE, PER SLOT (`slots_close`), as an assertion: the failure names how many slots failed and the worst one, its
    error over its allowance, and the clause that set it."""
    judged = slots_close(actual, reference, rule=rule, what=what, cell=cell)
    if judged["message"]:
        raise AssertionError(judged["message"])


#: THE RELATIVE ERRORS A MARGINS LINE READS ITS FRONTIER AT: a decade grid, and the rule's own declared rtols, because no
#: clause of it may be tighter than the precision contract it states. At each, the largest absolute error among the slots
#: whose relative error exceeds it: the smallest atol a clause at that rtol could declare and still pass the comparison.
FRONTIER_DECADES = tuple(10.0 ** k for k in range(-8, 3))


def frontier_rtols(rule):
    return tuple(sorted({*FRONTIER_DECADES, *(c.rtol for c in rule.clauses if c.rtol)}))


def _margins(rule, clauses, what, err, reference, ratio, bad, binding) -> dict:
    """A comparison's MARGINS: the rule, the worst passing error over its allowance (``worst``), how many slots each clause
    bound (``binding``), and the FRONTIER -- for each relative error in `frontier_rtols`, the largest absolute error among
    the slots past it. A rule's clauses are read off these; where `MARGINS_FILE` is set, each is one JSON line of it."""
    import torch

    rel = torch.where(err == 0, 0.0, err / reference.abs()).nan_to_num(nan=math.inf, posinf=math.inf)
    passing = ratio[~bad]
    counts = torch.bincount(binding.flatten(), minlength=clauses).tolist()
    frontier = {f"{r:g}": _finite(float(err[rel > r].max())) if bool((rel > r).any()) else 0.0 for r in frontier_rtols(rule)}
    row = {"output": rule.name, "what": what, "slots": reference.numel(), "failed": int(bad.sum()),
           "worst": float(passing.max()) if passing.numel() else None, "binding": counts, "frontier": frontier}
    if MARGINS_FILE:
        with open(MARGINS_FILE, "a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    return row


__all__ = ["FRONTIER_DECADES", "MARGINS_FILE", "Cell", "Clause", "Judged", "Layout", "Rule", "allowances",
           "assert_slots_close", "clause_allowances", "describe", "frontier_rtols",
           "judge", "slots_close", "slots_measured", "error_statistics"]
