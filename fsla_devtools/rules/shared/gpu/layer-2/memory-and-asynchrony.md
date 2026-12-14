---
id: gpu/layer-2/memory-and-asynchrony
spec: Layer 2, architectural abstractions: shared memory and its banks, the memory tiers, the cost of a load, store or atomic, and what asynchrony removes.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 9
---
## What

Rests on the hardware beneath: L1 and shared memory, the banks, the memory queues, the copy engines, L2 and HBM.

Terms used here: **SMEM**: shared memory; **LSU**: Load/Store Unit; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **DSMEM**: Distributed Shared Memory; **HBM**: High Bandwidth Memory; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **MIO**: memory input/output [doc: NCU, Subunits]; **LG**: local/global memory [doc: NCU, Subunits]; **L1TEX**: L1 data/texture (local, global, surface, texture); **RF**: register file; **SM**: Streaming Multiprocessor; $B_{\text{SMEM}}$: shared-memory bandwidth; $\tau_{\text{MMA}}$: the cycles one WGMMA takes.

Source names: NCU = Nsight Compute Guide; PG = CUDA Programming Guide.

### Shared Memory, Memory Hierarchy, and Asynchrony

The SMEM carveout of unified L1/SMEM is selected at runtime per kernel `[doc: Hopper Tuning Guide]`; SMEM has 32 banks `[doc: PG]`. Conflict-free 4 B/lane ops or broadcasts take 1 **wavefront** (atomic SRAM/cache packet `[doc: NCU, Memory Chart]`); $n$-way conflicts take $n$ `[inferred]`. Seven streams may share $B_{\text{SMEM}}$ `[inferred]`: LSU SMEM, SMEM atomics, L1 hits/fills, WGMMA reads, `LDGSTS` (async global-to-SMEM `[doc, other chip: Ampere]`), **TMA** (Tensor Memory Accelerator), DSMEM.

Tiers (SMEM, L1, DSMEM, L2 near/far, HBM) have latency $L_m$, bandwidth $B_m$ and quantum (4 B word; 32 B sector); saturation needs $\ge B_m L_m$ in flight, capped by warps, **MSHRs** (Miss Status Holding Registers) and queues `[inferred]`, and a request's sectors fall into one or more wavefronts, depending on the access pattern [doc: Nsight Compute Guide, Memory Chart]. On A100 and H800 PCIe, L2 is dual-partitioned with near and far hit latencies `[doc, other chip: A100, H800 PCIe, Luo 2025]`. Blast radii `[inferred]`:

- **Load**: issue, MIO or LG queue, wavefronts; short (SMEM) or long (L1TEX) scoreboard `[doc: NCU]`.
- **Store**: read-barrier only `[doc, other chip: Volta]`; stalls only when queues, `membar`, or `drain` fill.
- **Atomic/Reduction**: SMEM atomics serialize in-bank; global atomics and reductions pass through to L2, which performs them `[doc: NCU, Memory Chart]`. Non-returning reductions drop the scoreboard wait, not queue/L2/bandwidth cost.

**Asynchrony** removes RF staging (`LDGSTS` `[doc, other chip: Ampere]`; TMA `[doc: Hopper Tuning Guide]`) and issue blocking `[inferred]`, not SMEM bandwidth, off-SM traffic, $\tau_{\text{MMA}}$, buffer liveness, or **TDP** (Thermal Design Power) clock droop ($f_{\text{eff}}$) `[inferred]`.

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| Memory (cyc) | SMEM 29.0; L1 40.7 (Luo 2024) or 32.0 (Luo 2025); DSMEM 180-181; L2 near hit 258.0, far hit 414.1; global memory 478.8 (Luo 2024) or 656 (Luo 2025); SMEM 127.9 B/clk/SM (Luo 2024) | H800 PCIe | [doc, other chip: H800 PCIe, Luo 2024 Table IV and Luo 2025 Tables 3-4; the two papers disagree on this card] |

### HOW TO SEE THIS LAYER

- **SMEM overlap** (locked clocks): time WGMMA-SS, TMA, and conflict-free `LDS` alone, then together on one SM; linear cycle addition falsifies free overlap.

### HANDS UPWARD

- Memory opcodes encode cache hints, 32 B coalesced widths, SMEM swizzles, DSMEM addressing, and returning atomics vs. non-returning reductions.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
