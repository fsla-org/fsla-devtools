"""DECODE CELLS: one decode step's input as data -- the token's routing on every level-side of its write head and of the
``group`` read heads that read its state, drawn at a stated density, the values it writes, and the state it steps from.

A decode cell (`fsla_devtools.cells.form.Cell`, kind `decode`) is ``B`` sequences of ``H`` write heads, each read by
``group`` read heads (``G``), over a routing of ``D`` levels at the value width ``dv``, taking ONE step (``tokens`` 1) or
a CHAIN of ``tokens`` steps, a token each, the state carried from one to the next. Its ROUTING states each level-side's
live digits as a count -- `dense` (every digit), `k<n>` (exactly n nonzero digits) or `zero` (none: the side neither
writes nor reads the level) -- one write entry a level and one read tuple every read head reads by, or, where they
differ, a CYCLE of read tuples the group's heads read by in turn (read head ``g`` by tuple ``g mod n``, ``n`` dividing
``G``), each read head its own draw. Its `order`, where stated, is the state's DECLARED LEVEL
ORDER, the levels outermost first; a cell that states none takes the order its densities give. Its STATE is what the
step steps from: `fresh` (the empty state) or `carried` (a drawn state, every leaf populated). It holds the input and
never how a kernel runs it: a grid, a ring depth or an arm are the kernel's, so two kernels timed on one cell read the
same tensors.

Symbols, each at first use: ``D`` = routing depth, ``w_l`` = level ``l``'s digit count, ``N = prod_l w_l`` = the
state's leaves, ``G`` = the read heads a write head (`group`), ``dv`` = the value width.

`realize` draws it: ``[B, T, H G, w_l]`` read and ``[B, T, H, w_l]`` write amplitudes a level, ``T`` its tokens (a
row-normalized simplex draw of the entry's live digits, `fsla_devtools.cells.carry.simplex`; a `zero` side zeros, drawing
nothing), ``[B, T, H, dv]`` values, in bf16, and a
carried cell's entry state, ``[B H, N, dv + 1]`` fp32 in CANONICAL leaf order (level 0 the most significant digit; the
value channels ``0.1 * N(0, 1)``, the mass column their magnitudes). The amplitudes come from a generator at ``seed``,
the values and the entry state from one at ``seed + carry.VALUE_SEED_OFFSET``, so two cells of one seed that differ
only in routing (alternating and dense) read the same values and entry state.

Standard library until a draw is realized: `realize` imports torch where it is called.
"""
from __future__ import annotations

from dataclasses import dataclass

#: the states a decode step steps from
STATES = ("fresh", "carried")


def check(cell) -> None:
    """A decode cell's own rules (`form.cell` calls it): one or more steps, one write entry a level and one read tuple
    every read head reads by (or a cycle of them, its count dividing the group), no entry drawing more digits than its
    level holds, a declared order that is a permutation of its levels, and a state it steps from."""
    from .form import entry

    r = cell.routing
    if r is None or not r.topology or len(r.write) != r.D or not r.read or cell.group % len(r.read) \
            or any(len(head) != r.D for head in r.read):
        raise ValueError(f"a decode cell states one write entry a level and one read tuple every read head reads by (or a "
                         f"cycle of them its group of {cell.group} reads by in turn), of one entry a level; got {r}")
    if cell.tokens < 1:
        raise ValueError(f"a decode cell is one step or a chain of them; got {cell.tokens} tokens")
    if cell.state not in STATES:
        raise ValueError(f"a decode step steps from one of {STATES}; got {cell.state!r}")
    if cell.order and sorted(cell.order) != list(range(r.D)):
        raise ValueError(f"a decode cell's declared order is a permutation of its {r.D} levels; got {cell.order}")
    for word, width in (*zip(r.write, r.topology, strict=True),
                        *(pair for head in r.read for pair in zip(head, r.topology, strict=True))):
        k = entry(word)[1]
        if k is not None and k > width:
            raise ValueError(f"the entry {word!r} draws more digits than its level's {width}")


@dataclass(frozen=True, slots=True)
class RealizedDecode:
    """A drawn decode cell: the bf16 operands a step gets, and a carried cell's entry state."""

    #: the drawn cell (`form.Cell`, kind decode)
    cell: object
    #: per level ``[B, T, H G, w_l]``, each write head's ``G`` read heads consecutive
    read: tuple
    #: per level ``[B, T, H, w_l]``
    write: tuple
    #: ``[B, T, H, dv]``
    v: object
    #: ``[B H, N, dv + 1]`` fp32, canonical leaf order, or None for a fresh cell
    entry: object = None


def realize(cell, device: str = "cuda") -> RealizedDecode:
    """Draw ``cell``: each read level, then each write level, in level order -- `dense` a dense simplex row, `k<n>`
    exactly n nonzero digits, `zero` zeros (drawing nothing) -- a read level at its ``H G`` read heads at once where every
    head reads by one tuple, else each read head of the group in turn, head ``g`` by the cycle's tuple ``g mod n``; then
    the values, then a carried cell's entry state (those two from their own generator)."""
    import torch

    from .carry import VALUE_SEED_OFFSET, simplex
    from .form import entry

    gen = torch.Generator(device=device).manual_seed(cell.seed)
    #: the values and the entry state have their own stream, so cells of one seed that differ in routing alone read them alike
    values = torch.Generator(device=device).manual_seed(cell.seed + VALUE_SEED_OFFSET)
    B, T, H, G = cell.B, cell.tokens, cell.H, cell.group
    widths = cell.routing.topology

    def draw(width, word, heads):
        op, k = entry(word)
        if op == "zero":
            return torch.zeros((B, T, heads, width), device=device, dtype=torch.bfloat16)
        return simplex((B, T, heads, width), k, gen, device).to(torch.bfloat16)

    def read_level(level, width):
        if len(cell.routing.read) == 1:
            return draw(width, cell.routing.read[0][level], H * G)
        #: each read head its cycle's entry: head g of every write head, stacked so a write head's G read heads are consecutive
        cycle = cell.routing.read
        heads = [draw(width, cycle[g % len(cycle)][level], H) for g in range(G)]
        return torch.stack(heads, dim=3).reshape(B, T, H * G, width)

    read = tuple(read_level(level, w) for level, w in enumerate(widths))
    write = tuple(draw(w, cell.routing.write[level], H) for level, w in enumerate(widths))
    v = torch.randn(B, T, H, cell.dv, device=device, dtype=torch.float64, generator=values).to(torch.bfloat16)
    state = None
    if cell.state == "carried":
        state = 0.1 * torch.randn(B * H, cell.routing.N, cell.dv + 1, device=device, dtype=torch.float64, generator=values)
        state[..., cell.dv] = state[..., cell.dv].abs()
        state = state.to(torch.float32)
    return RealizedDecode(cell=cell, read=read, write=write, v=v, entry=state)


__all__ = ["STATES", "RealizedDecode", "check", "realize"]
