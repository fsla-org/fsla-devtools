"""THE STATISTICS OF A COMPARISON: what a subject differs from its reference by, as numbers a reader reports, for every
slot of every relation, judged or measured (`error_statistics`). A relation never needs a tolerance for them.

A slot's LAYOUT (`Layout`, on the cell its reference states) says which axes of the tensor are the tokens and the heads,
how many tokens a window holds and whether the slot is a total score; a slot with no layout has the whole-tensor numbers.
Symbols: ``d`` = the subject minus the reference where both are finite, ``T`` = tokens, ``H`` = heads.

What it returns, every field plain JSON:

- ``relative_l2``: the norm of ``d`` over the reference's norm; where the reference's norm is zero, the absolute norm of ``d``
  and ``relative_l2_is_absolute`` true. ``absolute_l2`` and ``reference_l2`` are its two norms.
- ``nonfinite``: how many slots are not finite in the ``subject`` and in the ``reference`` (a slot not finite on either
  side is left out of the norms, so one nonfinite slot is counted and never poisons the rest).
- ``token_head_l2``: the L2 error of each token and head over every other axis -- ``median``, ``p99`` (nearest rank) and
  ``max`` of its ``T * H`` values and their ``count`` -- and ``worst_positions``, the largest of them with where.
- ``windows``: ``relative_l2``, ``token_head_l2`` and ``nonfinite`` of each window of ``Layout.window`` tokens, the last
  possibly short.
- ``positive_support``: for a total-score slot (``Layout.score``), per head, the queries with a positive score in the
  reference (``positive``), those of them with a zero score in the subject (``lost``) and their ratio (``lost_fraction``);
  ``windows`` repeats the three per head for each window.

Standard library until it runs: torch is imported where it is called.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

#: how many of the largest token-and-head errors `error_statistics` names
WORST = 8


@dataclass(frozen=True)
class Layout:
    """WHICH AXES OF A SLOT'S TENSOR ARE WHICH: ``token_axis`` and ``head_axis`` (None where it has none), ``window``, the
    tokens one window holds (None: the slot is one window), and ``score``, whether the slot is the total score of each query
    (summed over terms and causal keys, before the epsilon), whose zero support `error_statistics` reads."""

    token_axis: int | None = None
    head_axis: int | None = None
    window: int | None = None
    score: bool = False

    def __post_init__(self):
        if self.window is not None and (self.token_axis is None or self.window < 1):
            raise ValueError(f"a window is one or more tokens of a layout with a token axis; got {self}")
        if self.score and (self.token_axis is None or self.head_axis is None):
            raise ValueError(f"a total-score slot names its token and head axes; got {self}")


def _nearest_rank(sorted_values, fraction: float) -> float:
    n = sorted_values.numel()
    return float(sorted_values[min(n - 1, max(0, math.ceil(fraction * n) - 1))])


def _summary(per) -> dict:
    """The median, p99 and max of a tensor of per-token-per-head errors."""
    values = per.flatten().sort().values
    n = values.numel()
    if not n:
        return {"count": 0, "median": None, "p99": None, "max": None}
    lo, hi = values[(n - 1) // 2], values[n // 2]
    median = float(lo + (hi - lo) / 2)
    return {"count": n, "median": median, "p99": _nearest_rank(values, 0.99), "max": float(values[-1])}


def _norm(values, dim=None):
    """Scale each reduction independently so squaring finite FP64 values preserves their range."""
    import torch

    if not values.numel():
        return values.sum(dim=dim)
    peak = values.abs().amax(dim=dim, keepdim=True)
    scaled = values / torch.where(peak == 0, 1.0, peak)
    return torch.linalg.vector_norm(scaled, dim=dim) * (peak.reshape(()) if dim is None else peak.squeeze(dim))


def _norms(d, r) -> dict:
    num, den = float(_norm(d)), float(_norm(r))
    absolute = den == 0.0
    relative = num if absolute else num / den
    if not all(map(math.isfinite, (num, den, relative))):
        raise OverflowError("comparison norm or ratio outside FP64 range")
    return {"relative_l2": relative, "relative_l2_is_absolute": absolute, "absolute_l2": num,
            "reference_l2": den, "max_abs": float(d.abs().max()) if d.numel() else 0.0}


def _nonfinite(a, r) -> dict:
    import torch

    return {"subject": int((~torch.isfinite(a)).sum()), "reference": int((~torch.isfinite(r)).sum())}


def _token_head(d, layout: Layout):
    """``[T, H]`` L2 errors of ``d`` (finite entries only) over every axis but the tokens' and the heads'."""
    token, head = layout.token_axis, layout.head_axis
    d = d.movedim(token, 0).unsqueeze(1) if head is None else d.movedim((token, head), (0, 1))
    t, h = d.shape[0], d.shape[1]
    return _norm(d.reshape(t, h, -1), dim=2)


def error_statistics(actual, reference, layout: Layout | None = None) -> dict:
    """The statistics of ``actual`` against ``reference`` (one shape), by ``layout`` (the module's docstring)."""
    import torch

    a, r = actual.double(), reference.double()
    if a.shape != r.shape:
        raise AssertionError(f"the subject's shape {tuple(a.shape)} is not the reference's {tuple(r.shape)}")
    finite = torch.isfinite(a) & torch.isfinite(r)
    d = torch.where(finite, a - r, torch.zeros_like(a))
    r0 = torch.where(finite, r, torch.zeros_like(r))
    out = {"slots": a.numel(), **_norms(d, r0), "nonfinite": _nonfinite(a, r)}
    if layout is None or layout.token_axis is None or not a.numel():
        return out
    per = _token_head(d, layout)
    out["token_head_l2"] = _summary(per)
    flat = per.flatten().topk(min(WORST, per.numel()))
    heads = per.shape[1]
    out["worst_positions"] = [{"token": int(i) // heads, "head": int(i) % heads, "error": float(v)}
                              for v, i in zip(flat.values, flat.indices, strict=True)]
    tokens = per.shape[0]
    window = layout.window or tokens
    windows = []
    for index, start in enumerate(range(0, tokens, window)):
        end = min(start + window, tokens)
        d_w, r0_w, a_w, r_w = (t.narrow(layout.token_axis, start, end - start) for t in (d, r0, a, r))
        windows.append({"window": index, "start": start, "end": end, **_norms(d_w, r0_w),
                        "token_head_l2": _summary(per[start:end]), "nonfinite": _nonfinite(a_w, r_w)})
    out["windows"] = windows
    if layout.score:
        out["positive_support"] = _positive_support(a, r, layout)
    return out


def _positive_support(a, r, layout: Layout) -> dict:
    """Per head, the queries (each token of each batch, every axis but the head's) whose total score is positive in the
    reference (``positive``), those of them whose score is zero in the subject (``lost``) and the
    ratio (None where no query is positive)."""
    token, head = layout.token_axis, layout.head_axis
    positive = (r > 0).movedim((token, head), (0, 1)).reshape(r.shape[token], r.shape[head], -1)
    zero = (a == 0).movedim((token, head), (0, 1)).reshape(a.shape[token], a.shape[head], -1)
    gone = positive & zero
    window = layout.window or positive.shape[0]

    def counts(lo, hi) -> dict:
        n, lost = positive[lo:hi].sum(dim=(0, 2)).tolist(), gone[lo:hi].sum(dim=(0, 2)).tolist()
        return {"positive": n, "lost": lost, "lost_fraction": [(x / p if p else None) for x, p in zip(lost, n, strict=True)]}

    return counts(0, positive.shape[0]) | {"windows": [{"window": i, "start": lo, **counts(lo, lo + window)}
                                                      for i, lo in enumerate(range(0, positive.shape[0], window))]}


__all__ = ["WORST", "Layout", "error_statistics"]
