"""THE DRAWN ARM: a cell DRAWN from a kernel's declared space, run through the one test body of a fixed arm.

A fixed arm (`fsla_devtools.compare.pair`) runs a pair on one registry cell. A DRAWN arm runs the same body on cells a
strategy draws -- the cell is drawn, never the assertion -- so a kernel is held to its oracle over its whole contract
and not only at the cells the registry names. Two forms of one arm kind, both declared beside the fixed arms in Bazel
(`bazel/defs.bzl`'s `drawn`):

- `Drawn(examples=N)`: DERANDOMIZED, the same N cells every run (hypothesis's `derandomize`, no example database, no
  deadline), an ordinary cacheable test of the oracle tier;
- `Drawn(examples=N, search=True)`: fresh randomness each run, for hunting: manual and never cached.

THE SPACE (`Space`) is a kernel's contract, handed in by the consumer on the pair (`Pair.space`) and never the
registry's shapes. It states each fact of a cell the kernel is told as the values it may take (depth, each level's
aligned width, the value width, tokens, whether the call is stateful, the write heads and the read heads a write head),
the properties of the draw the kernel is never told (the seed, the live digits of a counted level, the cohort run, the
draw kind, the wiring), and the clamps (a most leaves and tokens, a token granule such as whole 64-token tiles).
`cells(space)` is the hypothesis strategy over it; every cell it draws is a valid central `Cell` with its computed name.

SHRINKING MEANS SIMPLER: every choice is drawn from its values in order, simplest first, so a failing cell shrinks to
the space's simplest failing one -- fewer tokens, a shallower routing, narrower widths, a denser routing (the dense
wiring, then the most live digits), the stateless call, the first draw kind, seed 0.

A failure prints the cell's name and its record as JSON, ready to paste into a registry file (`record`). A cell the
pair's subject REFUSES inside the space is a failure: the space is the contract, so the pair's `serves` is not read.

Standard library until a strategy runs: hypothesis is imported where the strategy is built, torch where a comparison
runs.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..cells import carry, decode, form

#: the cell kinds a space draws: the two whose routing is a per-level count
KINDS = ("carry", "decode")
#: the wirings a space draws, in the order a shrink prefers (the dense one first: `form`'s names for them). `alt` is the
#: write side counted at the even levels and the read side at the odd, `write` and `read` one side at level zero alone,
#: `tied` every level's read the write side's
WIRINGS = ("dense", "write", "read", "alt", "tied")
#: the draw kinds, the iid draw first
DRAW_ORDER = ("iid", "cohort", *carry.CORNERS, *carry.DEGENERATE)
SEEDS = 2**31 - 1


def _values(name: str, given: Sequence, kind: type, floor=None, ceiling=None) -> tuple:
    """A fact's values as the sorted tuple of its distinct ones (a `range` states a span of them)."""
    values = tuple(sorted(set(given)))
    if not values:
        raise ValueError(f"a space states at least one value of {name}")
    bad = [v for v in values if not isinstance(v, kind) or isinstance(v, bool)
           or (floor is not None and v < floor) or (ceiling is not None and v > ceiling)]
    if bad:
        raise ValueError(f"{name} takes {kind.__name__} values in [{floor}, {ceiling}]; got {bad}")
    return values


@dataclass(frozen=True)
class Drawn:
    """A drawn arm's form: ``examples`` cells, derandomized (the same cells every run) or, with ``search``, fresh."""

    examples: int
    search: bool = False

    def __post_init__(self):
        if not isinstance(self.examples, int) or isinstance(self.examples, bool) or self.examples < 1:
            raise ValueError(f"a drawn arm draws one or more examples; got {self.examples!r}")


@dataclass(frozen=True)
class Space:
    """A KERNEL'S CONTRACT as a space of cells (the module's docstring). Every fact is the values it may take, each a
    sequence (a `range` states a span) normalized to a sorted tuple; the space is validated when it is made and a cell
    outside it is never drawn.

    FACTS THE KERNEL IS TOLD: ``depths``, ``widths`` (each level's aligned width, any of them at any level), ``dv`` (the
    value width), ``tokens``, ``states`` (carry: `none`, `fresh`, `carried`; decode: `fresh`, `carried`), ``heads`` (the
    write heads), ``groups`` (the read heads a write head), ``backings`` (carry's: `dense`, `paged`).
    PROPERTIES OF THE DRAW IT IS NEVER TOLD: ``draws`` (the draw kinds, `carry.DRAWS`; decode takes `iid` alone),
    ``wirings`` (`WIRINGS`), ``live`` (the n of a counted level's `k<n>`, each below every width), ``cohorts`` (a cohort
    draw's run, each dividing some token count), ``supports`` (the leading fraction of each level's digits a draw may
    use: a dense wiring's, and a `cold` draw's, which takes the values below one), ``flip_periods`` (a `flip` draw's),
    ``max_seed``.
    CLAMPS: ``max_leaves`` (the most leaves a routing's widths multiply to), ``max_tokens``, ``token_granule`` (the
    tokens are whole granules: 64 for a kernel that takes whole 64-token tiles).
    ``tier`` is the carry cells' (`carry.TIERS`)."""

    depths: Sequence[int]
    widths: Sequence[int]
    dv: Sequence[int]
    tokens: Sequence[int] = (1,)
    states: Sequence[str] = ("fresh",)
    heads: Sequence[int] = (1,)
    groups: Sequence[int] = (1,)
    backings: Sequence[str] = ("dense",)
    kind: str = "carry"
    draws: Sequence[str] = ("iid",)
    wirings: Sequence[str] = ("dense",)
    live: Sequence[int] = ()
    cohorts: Sequence[int] = ()
    supports: Sequence[float] = (1.0,)
    flip_periods: Sequence[int] = ()
    max_seed: int = SEEDS
    max_leaves: int | None = None
    max_tokens: int | None = None
    token_granule: int = 1
    tier: str = "oracle"

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"a space draws cells of one of {KINDS}; got {self.kind!r}")
        put = object.__setattr__
        put(self, "widths", _values("widths", self.widths, int, floor=2))
        put(self, "dv", _values("dv", self.dv, int, floor=1))
        put(self, "heads", _values("heads", self.heads, int, floor=1))
        put(self, "groups", _values("groups", self.groups, int, floor=1))
        put(self, "live", tuple(sorted(set(self.live), reverse=True)))
        put(self, "cohorts", tuple(sorted(set(self.cohorts))))
        put(self, "flip_periods", tuple(sorted(set(self.flip_periods))))
        put(self, "supports", tuple(sorted(set(self.supports), reverse=True)))
        for name, allowed in (("states", carry.STATES if self.kind == "carry" else decode.STATES),
                              ("backings", carry.BACKINGS if self.kind == "carry" else ("dense",)),
                              ("draws", DRAW_ORDER if self.kind == "carry" else ("iid",)),
                              ("wirings", WIRINGS if self.kind == "carry" else WIRINGS[:4])):
            given = getattr(self, name)
            bad = sorted(set(given) - set(allowed))
            if bad or not given:
                raise ValueError(f"{name} of a {self.kind} space are among {allowed}; got {list(given)}")
            put(self, name, tuple(v for v in allowed if v in given))
        if self.token_granule < 1 or (self.max_tokens is not None and self.max_tokens < 1):
            raise ValueError("a token granule and a most tokens are one or more")
        if self.max_leaves is not None and self.max_leaves < min(self.widths):
            raise ValueError(f"max_leaves {self.max_leaves} holds no level of widths {self.widths}")
        if self.max_seed < 0 or self.max_seed > SEEDS:
            raise ValueError(f"the largest seed is in [0, {SEEDS}]; got {self.max_seed}")
        if self.tier not in carry.TIERS:
            raise ValueError(f"tier {self.tier!r} is not one of {carry.TIERS}")
        tokens = tuple(t for t in _values("tokens", self.tokens, int, floor=1)
                       if t % self.token_granule == 0 and (self.max_tokens is None or t <= self.max_tokens))
        if not tokens:
            raise ValueError(f"no tokens of {sorted(self.tokens)} is a whole {self.token_granule} within {self.max_tokens}")
        if self.kind == "decode" and tokens != (1,):
            raise ValueError(f"a decode step is one token; got tokens {tokens}")
        put(self, "tokens", tokens)
        smallest = min(self.widths)
        feasible = tuple(d for d in _values("depths", self.depths, int, floor=1)
                         if (self.max_leaves is None or smallest**d <= self.max_leaves) and self.wirings_for(d))
        if not feasible:
            raise ValueError(f"no depth of {sorted(self.depths)} takes a wiring of {self.wirings} within "
                             f"{self.max_leaves} leaves of widths {self.widths}")
        put(self, "depths", feasible)
        self._check_draws()

    def wirings_for(self, depth: int) -> tuple[str, ...]:
        """The wirings a routing of ``depth`` levels takes: `alt` needs two levels, and a tied read level is the write
        level itself, so it takes a group of one read head alone."""
        return tuple(w for w in self.wirings if (w != "alt" or depth >= 2) and (w != "tied" or 1 in self.groups))

    def _check_draws(self) -> None:
        counted = [w for w in self.wirings if w != "dense"]
        if (counted or "cohort" in self.draws) and not self.live:
            raise ValueError(f"the wirings {counted} count their live digits: the space states `live`")
        if self.live and (min(self.live) < 1 or max(self.live) >= min(self.widths)):
            raise ValueError(f"the live digits of a level are in [1, {min(self.widths) - 1}], below every width; "
                             f"got {self.live}")
        if "cohort" in self.draws:
            if "alt" not in self.wirings or max(self.depths) < 2:
                raise ValueError("a cohort draw is the `alt` wiring at two levels or more")
            runs = [c for c in self.cohorts if any(t % c == 0 for t in self.tokens)]
            if not self.cohorts or runs != list(self.cohorts):
                raise ValueError(f"every cohort divides some tokens of {self.tokens}; got {self.cohorts}")
        elif self.cohorts:
            raise ValueError("cohorts are a cohort draw's run, and `cohort` is not among the draws")
        if set(self.draws) - {"iid", "cohort"} and 1 not in self.groups:
            raise ValueError("a corner or degenerate draw is not grouped: the space's groups hold 1")
        if "flip" in self.draws and not self.flip_periods:
            raise ValueError("a flip draw states its flip periods")
        if "flip" not in self.draws and self.flip_periods:
            raise ValueError("flip periods are a flip draw's, and `flip` is not among the draws")
        if "deposit" in self.draws and max(self.tokens) <= carry.DEPOSIT_TOKEN:
            raise ValueError(f"a deposit draw makes token {carry.DEPOSIT_TOKEN} live: tokens above it")
        if not all(0 < s <= 1 for s in self.supports):
            raise ValueError(f"a support is a fraction in (0, 1]; got {self.supports}")
        thin = [s for s in self.supports if s < 1]
        if "cold" in self.draws and not thin:
            raise ValueError("a cold draw confines level zero's writes to a support below one: the space states one")
        if thin and "cold" not in self.draws and "dense" not in self.wirings:
            raise ValueError("a support below one is a dense wiring's or a cold draw's: neither is in the space")
        if self.kind == "decode" and self.supports != (1.0,):
            raise ValueError("a decode step has no support fraction")


def routing(wiring: str, depth: int, widths: Sequence[int], k: int | None) -> dict:
    """The routing record (`form.cell`'s) of a wiring, with ``k`` live digits on its counted levels."""
    dense = ["dense"] * depth
    counted = f"k{k}"
    write, read = list(dense), list(dense)
    if wiring == "write":
        write[0] = counted
    elif wiring == "read":
        read[0] = counted
    elif wiring == "alt":
        for level in range(depth):
            (write if level % 2 == 0 else read)[level] = counted
    elif wiring == "tied":
        write, read = [counted] * depth, ["tied"] * depth
    elif wiring != "dense":
        raise ValueError(f"no wiring {wiring!r} among {WIRINGS}")
    return {"topology": list(widths), "write": write, "read": [read]}


def record(cell) -> dict:
    """A cell as the JSON record a registry file takes (`form.cell(None, **record(c))` makes the cell again): its kind,
    seed and tokens and every other field off its default."""
    out: dict[str, Any] = {"kind": cell.kind, "seed": cell.seed, "tokens": cell.tokens}
    for field in dataclasses.fields(form.Cell):
        value = getattr(cell, field.name)
        if field.name in out or field.name == "note" or value == field.default:
            continue
        if field.name == "routing":
            out["routing"] = {"topology": list(value.topology)}
            if value.write:
                out["routing"].update(write=list(value.write), read=[list(head) for head in value.read])
        else:
            out[field.name] = value
    return out


def inside(space: Space, cell) -> list[str]:
    """What of ``cell`` falls outside ``space``: empty for a cell the strategy may draw (the property the strategy's own
    test holds it to)."""
    out = []
    widths = cell.routing.topology
    for name, value, allowed in (("depth", len(widths), space.depths), ("tokens", cell.tokens, space.tokens),
                                 ("dv", cell.dv, space.dv), ("state", cell.state, space.states),
                                 ("heads", cell.H, space.heads), ("group", cell.group, space.groups),
                                 ("kind", cell.kind, (space.kind,))):
        if value not in allowed:
            out.append(f"{name} {value!r} not in {tuple(allowed)}")
    out += [f"width {w} not in {space.widths}" for w in widths if w not in space.widths]
    if space.max_leaves is not None and space.max_leaves < cell.routing.N:
        out.append(f"{cell.routing.N} leaves past {space.max_leaves}")
    if cell.seed < 0 or cell.seed > space.max_seed:
        out.append(f"seed {cell.seed} past {space.max_seed}")
    if cell.kind == "carry":
        for name, value, allowed in (("draw", cell.draw, space.draws), ("backing", cell.backing, space.backings)):
            if value not in allowed:
                out.append(f"{name} {value!r} not in {allowed}")
        if cell.tier != space.tier:
            out.append(f"tier {cell.tier!r} is not {space.tier!r}")
    if cell.draw == "cohort" and cell.cohort not in space.cohorts:
        out.append(f"cohort {cell.cohort} not in {space.cohorts}")
    if cell.draw == "flip" and cell.flip_period not in space.flip_periods:
        out.append(f"flip period {cell.flip_period} not in {space.flip_periods}")
    if cell.support not in space.supports:
        out.append(f"support {cell.support} not in {space.supports}")
    if cell.routing.write:
        counted = {form.entry(w)[1] for w in (*cell.routing.write, *cell.routing.read[0]) if form.entry(w)[0] == "k"}
        out += [f"live digits {n} not in {space.live}" for n in counted if n not in space.live]
        wiring = form.name(cell).split("-")[1]
        if wiring not in ("cohort", *space.wirings):
            out.append(f"wiring {wiring} not in {space.wirings}")
    if cell.draw == "deposit" and cell.tokens <= carry.DEPOSIT_TOKEN:
        out.append("a deposit draw needs a token to make live")
    return out


def cells(space: Space):
    """THE STRATEGY over ``space``: every cell it draws is a valid central `Cell` inside the space, with its computed name.
    Needs hypothesis."""
    from hypothesis import strategies as st

    def pick(draw, values):
        """One of ``values`` (simplest first), by an index drawn whatever the values: a choice a draw does not use is
        still drawn, so a shrink changes one thing at a time."""
        values = tuple(values)
        return values, draw(st.integers(0, max(len(values) - 1, 0)))

    @st.composite
    def build(draw):
        #: EVERY choice is drawn on every path, in a fixed order, so a shrink to a simpler value of one leaves the others
        draw_kind, i_draw = pick(draw, space.draws)
        kind = draw_kind[i_draw]
        depth_values, i_depth = pick(draw, space.depths)
        tokens, i_tokens = pick(draw, space.tokens)
        dvs, i_dv = pick(draw, space.dv)
        heads, i_heads = pick(draw, space.heads)
        states, i_state = pick(draw, space.states)
        backings, i_backing = pick(draw, space.backings)
        groups, i_group = pick(draw, space.groups)
        wirings, i_wiring = pick(draw, space.wirings)
        lives, i_live = pick(draw, space.live or (0,))
        dense_supports, i_dense_support = pick(draw, space.supports)
        cold_supports, i_cold = pick(draw, [s for s in space.supports if s < 1] or (1.0,))
        periods, i_period = pick(draw, space.flip_periods or (0,))
        cohorts, i_cohort = pick(draw, space.cohorts or (0,))
        i_widths = [draw(st.integers(0, len(space.widths) - 1)) for _ in range(max(space.depths))]
        seed = draw(st.integers(0, space.max_seed))

        def at(values, index):
            return values[min(index, len(values) - 1)]

        cohort = at(cohorts, i_cohort) if kind == "cohort" else None
        depth = at([d for d in depth_values if kind != "cohort" or d >= 2], i_depth)
        widths: list[int] = []
        for level in range(depth):
            #: the widest this level may be, leaving the levels after it at the narrowest width
            allowed = list(space.widths)
            if space.max_leaves is not None:
                room = space.max_leaves // (_product(widths) * min(space.widths) ** (depth - level - 1))
                allowed = [w for w in allowed if w <= room]
            widths.append(at(allowed, i_widths[level]))
        if cohort is not None:
            tokens = [t for t in tokens if t % cohort == 0]
        elif kind == "deposit":
            tokens = [t for t in tokens if t > carry.DEPOSIT_TOKEN]
        fields: dict[str, Any] = {"kind": space.kind, "tokens": at(tokens, i_tokens), "dv": dvs[i_dv],
                                  "H": heads[i_heads], "state": states[i_state], "seed": seed}
        if space.kind == "carry":
            fields.update(tier=space.tier, backing=backings[i_backing], draw=kind)
        if kind not in ("iid", "cohort"):
            fields["routing"] = {"topology": widths}
            if kind == "cold":
                fields["support"] = cold_supports[i_cold]
            elif kind == "flip":
                fields["flip_period"] = periods[i_period]
        else:
            wiring = "alt" if kind == "cohort" else at(space.wirings_for(depth), i_wiring)
            fields["routing"] = routing(wiring, depth, widths, None if wiring == "dense" else lives[i_live])
            fields["group"] = 1 if wiring == "tied" else groups[i_group]
            if wiring == "dense" and space.kind == "carry":
                fields["support"] = dense_supports[i_dense_support]
            if cohort is not None:
                fields["cohort"] = cohort
        return form.cell(None, **fields)

    return build()


def _product(values) -> int:
    out = 1
    for v in values:
        out *= v
    return out


def failure(cell, why: str) -> str:
    """What a drawn cell's failure says: its name, its record (ready to paste into a registry file), and why."""
    return f"drawn cell {cell.name}\nrecord: {json.dumps(record(cell), sort_keys=True)}\n{why}"


def check(pair, arm) -> None:
    """THE DRAWN ARM: the pair's body (`pair._cell_outcome`, the fixed arm's, judged as a plain arm is) over
    ``arm.drawn.examples`` cells drawn from the pair's space, each served by the space's contract whatever the pair's
    `serves` says; every failure names its cell and its record, shrunk to the simplest failing cell of the space."""
    from hypothesis import HealthCheck, given, settings

    from .pair import _cell_failure, _cell_outcome

    space = pair.space
    if space is None:
        raise AssertionError(f"the pair {pair.name} declares no space, so a drawn arm has nothing to draw from")
    spec = arm.drawn

    @settings(max_examples=spec.examples, derandomize=not spec.search, database=None, deadline=None,
              suppress_health_check=list(HealthCheck))
    @given(cells(space))
    def body(cell):
        outcome = _cell_outcome(pair, cell, arm.params, contract=None)
        error = outcome["error"]
        if error is not None and error["at"] == "subject":
            raise AssertionError(failure(cell, f"AssertionError: {cell.name}: the subject refused a cell inside the space "
                                               f"the pair declares ({error['type']}: {error['message']})"))
        failed = _cell_failure(outcome, None, False)
        if failed is not None:
            raise AssertionError(failure(cell, failed.text))

    body()


__all__ = ["DRAW_ORDER", "KINDS", "WIRINGS", "Drawn", "Space", "cells", "check", "failure", "inside", "record", "routing"]
