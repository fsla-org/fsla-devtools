---
id: gpu/layer-2/registers-and-occupancy
spec: Layer 2, architectural abstractions: register budgets, spills and occupancy.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 8
---
## What

Rests on the hardware beneath: the register file, its banks and its allocation to warps.

Terms used here: **occupancy**: resident/max warps; **RF**: register file; **SM**: Streaming Multiprocessor; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **cc**: compute capability; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **CTA**: Cooperative Thread Array (thread block); **SMEM**: shared memory; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **SASS**: Streaming Assembly, native SM code; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **TMA**: Tensor Memory Accelerator; $N_{\text{CTA}}$: resident CTAs per SM; $N_{\text{CTA,max}}$: the most CTAs an SM may hold; $W_{\max}$: the most warps an SM may hold; $W_{\text{CTA}}$: warps per CTA; $S_{\text{SM}}$, $S_{\text{CTA}}$: SMEM per SM and per CTA; $Q_{\text{SMSP}}$: one SMSP's register quota; $R_{\text{warp}}$: registers per warp.

### Registers and Occupancy

Single-ported banked RF uses **operand collectors** and a **reuse cache** `[doc, other chip: Volta]`. Registers are budgeted per thread ($R_{\max}$) and SM `[doc: Hopper Tuning Guide]`, rounded per warp (256 in the Best Practices Guide's cc 7.0 example; Hopper undocumented) within a per-SMSP quota $Q_{\text{SMSP}}$ `[inferred]`; exceeding $R_{\max}$ **spills** to local memory `[doc: Best Practices Guide]`.

**Occupancy** (resident/max warps) steps discretely; the $Q_{\text{SMSP}}$ term assumes mod-4 binding `[inferred]`:

$$N_{\text{CTA}}=\min\!\left(N_{\text{CTA,max}},\,\lfloor W_{\max}/W_{\text{CTA}}\rfloor,\,\lfloor S_{\text{SM}}/S_{\text{CTA}}\rfloor,\,\left\lfloor\frac{\lfloor Q_{\text{SMSP}}/R_{\text{warp}}\rfloor}{\lceil W_{\text{CTA}}/4\rceil}\right\rfloor\right)$$

Past Little's Law, extra warps shrink RF/L1/SMEM per warp `[inferred]`. `setmaxnreg` moves registers between warpgroups through a per-CTA pool (`.inc` blocks) `[doc: PTX ISA]`, changing neither launch occupancy nor cross-CTA budgets `[inferred]`.

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| RF, L1/SMEM, L2 | 64K×32b RF/SM, ≤255/thd; 256 KB L1/SMEM (≤228 KB SMEM, 227/CTA); 50 MB L2 | H100 | `[doc: Hopper Tuning Guide]` |

### HOW TO SEE THIS LAYER

- **SASS** (`cuobjdump -sass`): verify `U*` vs. vector ops, `LDL`/`STL` spills, and WGMMA/TMA fence/wait order.

### HANDS UPWARD

The layers above build on the register budgets, the occupancy steps and the register reallocation stated here.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
