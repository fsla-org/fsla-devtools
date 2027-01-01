---
id: cells/registry
spec: A cell is an input named once for every package, in one form for every kind, and its description is a Bazel target.
applies-to:
  - "fsla_devtools/cells/**"
  - "bazel/private/repo/cells.bzl"
  - "bazel/private/build/cell.bzl"
---
## What

### The central cell registry

A cell is an input, named once for every package, in ONE FORM for every kind (`fsla_devtools.cells.form.Cell`):
`fsla_devtools/cells/carry.json` (a sparse recurrence's routing amplitudes, gain, values and the state it enters with,
including the state's backing, at its sequences, `B`, one where it states none), `layer.json` (a layer's hidden states and values, and the routing and logit gain its
producer is built with), `producer.json` (one routing level's logits at a logit gain), `qkv.json` (attention's
queries, keys and values) and `decode.json` (one decode step's input, or a chain of steps a token each: the token's routing at a stated density
-- `dense`, `k<n>` live digits or `zero` (none) a level-side -- on its write heads and the `group` read heads a write
head, one read tuple every head reads by or, where they differ, a cycle of tuples its heads read by in turn, its values, the state's declared level
order where it states one (`order`), and the state it steps from, `fresh` or `carried`). A cell's routing is stated in FSLA's own terms -- the topology, what the
write side does on each level, what each read head of a group does -- so a layer, a carry and a decode cell state it the
same way. A layer's or a decode cell's routing no wiring word spells -- its levels' operators differ, or its read heads
-- is spelled per level in its name, the write side then each read side (`decode-w.k3.k5-r.k7.k2-64x64-...`); a routing a
wiring word spells keeps its short name. A cell's NAME is computed from its fields by one function (`form.name`: `carry-alt-k4-256x256-T1024-s26361`,
`layer-dense-softmax-64x64-T512-w512-b2-s2`, `qkv-L1024-dv64`, `decode-alt-k4-256x256-carried-h4-s7106`) and never written by hand; its last part is THE SEED, `-s<seed>` (`carry-alt-k4-256x256-T1024-s7101`), unless every cell of a kind states one seed, which is then the kind's standard and is not named (a producer's, a QKV cell's). A record holds the input and never how a package runs it -- a kernel's
launch shape, an attention backend, a call count are an arm's -- so two arms on one cell read the same tensors, and when
the registry changes, a package that no longer fits it is what changes. Whether a package serves a cell is the
package's too: a cell a kernel refuses (`carry-dead-16x16-T16-carried-s12256`, a call that is not whole 64-token tiles) stays
a cell, and the kernel's arm on it is a refusal ([the comparison](../measurement/comparison.md#the-comparison)). A carry
cell whose `state` is not `none` is a STATEFUL call: a `fresh` cell enters a zero state, a `carried` one its drawn
entry.

```python
from fsla_devtools.cells import cell, carry

drawn = carry.realize(cell("carry-alt-k4-256x256-T1024-s26361"))   # bf16 read/write levels, gain, v; a carried cell's entry
```

A cell declares no property of its draw: what each draw gives -- the supports of its sides, their coherence over tokens,
the live digits of a `k<n>` level -- is the generator's, held by unit tests of `fsla_devtools.cells.carry.realize` over
every draw kind and routing form the registry uses (`tests/test_cell_generators.py`). Every cell states the seed its data is drawn from, so a failure reproduces from the record. Cells of one seed that differ only in routing draw the same shared inputs -- a layer's hidden states and values, a carry or decode cell's gain or values and entry state -- because those come from a stream the routing never consumes, and the sweep's dense cell takes its alternating partner's seed (`tests/test_central_cells.py`).

Forward operands use the versioned streams in `fsla_devtools/cells/streams.py`.
Each local generator starts at 32 times the root seed plus its operand ID. Layer cell names
include explicit hidden width (`w`). Layer and QKV names include non-unit batch size (`b`).
The prefill sweeps share the centre seed 7401, populated decode uses 7430, continuation uses
7431 and the reference QKV sweep uses 0. Changing a prefix leaves the new-token stream
unchanged. Equality applies to draws with the same shape, dtype, device and implementation.
A different tensor shape does not guarantee an identical prefix of random numbers.

For a controlled parameter sweep, hold the random draws fixed wherever the geometry permits.
Declare a shared seed and vary the parameter in a single cell family. The layer gain control
uses the centre seed 7401 for gains 0.25, 0.5, 1, 2 and 4. The primary systems cells use gain 2
for alternating sparsemax (entmax 2) and softmax, and for the dense softmax control. The layer initializes the same weights and
scales only its routing projection. Hidden inputs and values have separate streams.

A base (`bases.json`) is a fragment, never a cell; a derived cell merges the bases its `from` lists in order, and `vary`
makes one cell per value, each named by its fields (`vary` over `seed` declares a cell per seed). `fsla_devtools/cells/renames.json` holds every name a cell had before the seed joined its name (old -> new), which `fsla_devtools.cells.canonical` resolves: a sample stored under an old name is of the cell its new name names. Loading, naming and checking the registry needs only the standard
library; realizing a cell needs torch.

## Why

Blake (2026-12-09), on decode's and the producer's hand-built oracle cases: "make them cells?"; "cells dont need to be
random. ours today mostly are, but the framework should support like loading data from a file, etc."; asked whether
the new cells keep each case's structure and draw their numbers the registry's own way: "Registry's own draws
(Recommended)"; asked how to name a routing no name spells: "Per-level spelling (Recommended)".

Blake (2026-12-09): "should we just include seed in cell names like s1337 or whatever ... and addressed cells from bazel".

Blake (2026-12-09): "i think a sonnet agent could handle that and whatever backfills are needed".

Blake (2026-12-09): "its not clear to me why the cell system needs to declare expected disturbitons and such. that should be a unit test of the cells generator, not a test on the cell itself after its generated".

The single-term stateless prefill sweep pairs four write heads at gain 2 and seed 7401
with four query and four KV heads at seed 0. Both registries double the prompt length
from 4,096 through 1,048,576 tokens, preserving the 65,536-token read-term control.
