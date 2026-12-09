"""SIDES a diff test can run: each takes a cell record and returns named tensors, which is the whole contract a
declaration's `module:function` has to meet."""
from __future__ import annotations

import torch

from fsla_devtools.compare import Clause, Rule


def flat(record, *, value=1.0, bump=0.0, where=None, dtype="float32") -> dict:
    """A cell-shaped block of `value`, with one slot moved by `bump` -- the planted difference a diff must see."""
    n = int(record["params"]["tokens"]) // 64
    out = torch.full((n,), float(value), dtype=getattr(torch, dtype))
    if bump:
        out[0 if where is None else int(where)] += float(bump)
    return {"y": out, "state": torch.arange(n, dtype=torch.float64)}


def sparse(record, *, drop=None, **_kw) -> dict:
    """Every other slot nonzero, so a side that `drop`s one moves the SUPPORT rather than a value."""
    n = int(record["params"]["tokens"]) // 64
    out = torch.zeros(n, dtype=torch.float64)
    out[::2] = torch.arange(1, n // 2 + 1, dtype=torch.float64)
    if drop is not None:
        out[int(drop)] = 0.0
    return {"y": out}


def refuses(record, **_kw) -> dict:
    raise RuntimeError(f"this side does not support {record['name']}")


def refuses_one(record, **kw) -> dict:
    """Refuses `carry-anti-64x64-T1024-carried-s28813` the way a binary refuses an arm it does not carry, and produces every
    other cell."""
    if record["name"] == "carry-anti-64x64-T1024-carried-s28813":
        raise RuntimeError(f"{__file__}: this build carries no arm for {record['name']}")
    return flat(record, **kw)


def ruled(record, *, bump=0.0, **_kw) -> dict:
    """`flat`'s slots in fp64, the first moved by `bump`, and beside `y` the cell its rule reads (`RULE`): an operand
    magnitude of 2 a slot, emitted as the quantity `y:magnitudes`."""
    out = flat(record, bump=bump, where=0, dtype="float64")
    out["y:magnitudes"] = torch.full_like(out["y"], 2.0)
    return out


def _from_magnitudes(reference, cell):
    return (Clause(atol=1e-3 * cell.magnitudes),)


#: y's rule, a module-level `Rule` of the side's bundle: 1% of the slot, and 1e-3 of its operand magnitude, which binds
RULE = Rule("fake ruled y", clauses=(Clause(rtol=1e-2),), derive=_from_magnitudes)
