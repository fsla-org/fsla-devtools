---
id: gpu/index
spec: The GPU execution reference: how NVIDIA Hopper GPUs execute kernels, in five layers and a way of thinking, each claim tagged with its source.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 0
---
## What

This reference describes how NVIDIA Hopper GPUs execute kernels, in five layers from the hardware up, and then how to think with them: rules for designing, writing and forecasting a kernel and for reading a measurement that disagrees, and nine questions to ask in order. Every page stands alone: it says in words what it rests on, defines the terms it uses, and keeps each claim's source tag.

The source tags:

- `[doc: <source>]`: documented for Hopper in the named NVIDIA document (or in CUTLASS's source).
- `[doc, other chip: <chip>, <source>]`: documented or measured on another chip, which the tag names (Volta, Turing, Ampere or A100, H800 PCIe, Blackwell); it is not a statement about Hopper.
- `[inferred]`: reasoned from documented facts; no source states it.
- Open: "undocumented", "not documented", "unpublished", "unverified" or "measure on the card" mark what no source settles for Hopper; it is measured on the card before it is relied on.

The layers, read in this order:

- Layer 1, hardware: the SM and its sub-partitions, warp scheduling, the register file, the pipes, shared memory and the copy engines, L2, HBM and power.
- Layer 2, architectural abstractions: threads to grids, issue and warp states, pipe throughput and ILP, the tensor pipe, registers and occupancy, the memory tiers, the execution-time laws.
- Layer 3, instruction sets: PTX and SASS, what ptxas decides, registers and spills, pipe routing, Hopper's fences and asynchronous instructions.
- Layer 4, CUDA primitives: launch and residency, shared memory and swizzling, synchronization, warp primitives and global memory, asynchronous pipelines, writing for ptxas.
- Layer 5, the kernel as roles over time: roles and their bills, rings and the critical cycle, contention, waiting and overlap, patterns and where they break.

Then how to think: the rules for designing, for writing, for forecasting a time and for when a measurement disagrees, one DO and DO NOT per page, and last the nine questions. Each page's `order:` gives its place.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
