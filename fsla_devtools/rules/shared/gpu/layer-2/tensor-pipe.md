---
id: gpu/layer-2/tensor-pipe
spec: Layer 2, architectural abstractions: the tensor pipe (WGMMA), its operands, its time and what it holds in flight.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 7
---
## What

Rests on the hardware beneath: the Tensor Cores, shared memory and the register file.

Terms used here: **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **SMEM**: shared memory; **RF**: register file; **TC**: Tensor Core; **SM**: Streaming Multiprocessor; $F$: a WGMMA's FLOPs; $P_{\text{TC,SM}}$: the SM's Tensor Core rate in FLOPs per cycle; $\tau_{\text{MMA}}$: the cycles one WGMMA takes.

### Tensor Pipe (WGMMA)

Async **WGMMA** (Warpgroup Matrix Multiply-Accumulate) reads $B$ from SMEM and $A$ from SMEM (`SS`) or RF (`RS`) `[doc: PTX ISA, 9.7.17]`. $F$ FLOPs take $\tau_{\text{MMA}}\ge F/P_{\text{TC,SM}}$ cycles `[inferred]`; how WGMMA shares the four Tensor Cores among warpgroups is not documented for Hopper and must be measured on the card.

In-flight WGMMA holds accumulators, RS $A$, SMEM tiles, SMEM bandwidth and power `[inferred]`. Accessing an accumulator or A-fragment register of a `wgmma.mma_async` before a covering `wgmma.wait_group` is undefined; same-shape accumulator chains are ordered without a `wgmma.fence` `[doc: PTX ISA]`.

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| WGMMA (FP16 `m64nNk16`) | Sparse 128.0 RS/144.0 SS; dense `m64n256k16` latency 128.0 cyc; issue interval unpublished (from the card's own measured table) | H800 PCIe | `[doc, other chip: H800 PCIe, Luo 2024]` |

### HANDS UPWARD

The layers above build on the operand sources, the ordering rules and the in-flight holdings of the warpgroup matrix instruction stated here.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
