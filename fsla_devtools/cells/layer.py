"""LAYER CELLS: a sequence layer's input and how the layer is built to read it, as data -- the hidden states a layer's
projections read and the values it mixes, drawn from a seed, and the routing and logit gain its producer is built with.

A layer cell (`fsla_devtools.cells.form.Cell`, kind `layer`) is a batch of ``B`` sequences of ``tokens`` prefill tokens
(and ``decode_steps`` more, taken one at a time after the prefill; with a ``context``, the prefill of ``context`` tokens
that comes first and leaves the state the ``tokens`` continue), hidden states of width ``hidden`` and values of
``H`` write heads of width ``dv``, in one dtype; its ROUTING in FSLA's own terms (the topology, a write activation a
level, a read tuple a read head of its ``group``) and its logit ``gain``, the factor the layer's routing projection is
scaled by. How a package's layer is constructed from that is the package's (fsla's `measure.cells.layer`).
Each operand has its own stream
derived from the cell seed. A populated call draws its prefix separately from the timed input.
"""
from __future__ import annotations

from dataclasses import dataclass

from .streams import Stream


def check(cell) -> None:
    """A layer cell's own rules (`form.cell` calls it): a routing of one write activation a level and one read tuple
    (or one a read head of its group) of one entry a level, and a positive gain."""
    r = cell.routing
    if r is None or not r.topology or len(r.write) != r.D or len(r.read) not in (1, cell.group) \
            or any(len(head) != r.D for head in r.read):
        raise ValueError(f"a layer states one write activation a level and one read tuple (or one a read head of its "
                         f"group of {cell.group}) of one entry a level; got {r}")
    if cell.gain <= 0 or cell.decode_steps < 0 or cell.context < 0:
        raise ValueError(f"a layer's gain is positive and its decode steps and context none or more; got "
                         f"{cell.gain}, {cell.decode_steps}, {cell.context}")


@dataclass(frozen=True, slots=True)
class RealizedLayer:
    """A drawn layer cell: ``x`` ``[B, context + tokens + decode_steps, hidden]`` and ``v`` ``[B, context + tokens +
    decode_steps, H, dv]``, the context's tokens first, then the prefill's, then the decoded ones."""

    #: the drawn cell (`form.Cell`, kind layer)
    cell: object
    x: object
    v: object

    @property
    def prefill(self):
        """``(x, v)`` over the prefill tokens alone (after the context's), contiguous."""
        start, end = self.cell.context, self.cell.context + self.cell.tokens
        return self.x[:, start:end].contiguous(), self.v[:, start:end].contiguous()


def realize(cell, device: str = "cuda") -> RealizedLayer:
    import torch

    prefix = cell.tokens if cell.decode_steps else cell.context
    total = cell.context + cell.tokens + cell.decode_steps

    def draw(shape, history, current):
        data = torch.empty((cell.B, total, *shape), device=device, dtype=cell.torch_dtype)
        if prefix:
            data[:, :prefix].normal_(generator=history.generator(cell.seed, device))
        data[:, prefix:].normal_(generator=current.generator(cell.seed, device))
        return data

    x = draw((cell.hidden_size,), Stream.PREFIX_HIDDEN, Stream.HIDDEN)
    v = draw((cell.H, cell.dv), Stream.PREFIX_VALUES, Stream.VALUES)
    return RealizedLayer(cell, x, v)


__all__ = ["RealizedLayer", "check", "realize"]
