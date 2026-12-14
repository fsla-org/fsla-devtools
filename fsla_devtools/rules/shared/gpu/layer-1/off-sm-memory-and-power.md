---
id: gpu/layer-1/off-sm-memory-and-power
spec: Layer 1, hardware: L2 and its sectors, the memory latencies, and the power ceiling every engine shares.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 4
---
## What

Rests on no lower layer: this page describes the hardware itself.

Terms used here: **SM**: Streaming Multiprocessor; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **HBM**: High Bandwidth Memory; **TDP**: Thermal Design Power; **SFU**: special-function unit; **SMEM**: shared memory; **DSMEM**: Distributed Shared Memory; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; $P_{\text{dyn}}$: dynamic power; $\alpha$: switching activity; $C$: switched capacitance; $V$: voltage; $f$: clock.

### Off-SM Memory and Power

- **L2 & sectors**: On H800 PCIe, L2 hits are bimodal (**near hit** vs. **far hit**) across dual-partitioned L2 caches [doc, other chip: H800 PCIe, Luo 2025]. L2–HBM transfers in sub-line **sectors**; partial sectors waste bandwidth [inferred].
- **Power coupling**: All engines share one TDP ceiling ($P_{\text{dyn}} \propto \alpha C V^2 f$). Dense Tensor Core switching raises $\alpha C$, cutting sustained clock $f$; FP32, SFU, or HBM load beside power-limited Tensor Cores lowers $f$ chip-wide [inferred].

### Numbers

| Metric | Value | Chip | Provenance |
| :--- | :--- | :--- | :--- |
| Memory latency (cyc) | SMEM 29.0; L1 40.7 (Luo 2024) or 32.0 (Luo 2025); DSMEM 180-181; L2 near hit 258.0, far hit 414.1; global memory 478.8 (Luo 2024) or 656 (Luo 2025) | H800 PCIe | [doc, other chip: H800 PCIe, Luo 2024 Table IV and Luo 2025 Tables 3-4; the two papers disagree on this card] |

### HOW TO SEE THIS LAYER

- **Droop & L2 split**: Compare wall time with `%clock64` on `WGMMA` ± SFU/HBM, unlocked vs. locked; flat cycles with slower wall time proves droop [inferred]; pointer-chase L2 from one `%smid` (SM ID) at locked clocks for near/far hits [doc, other chip: H800 PCIe, Luo 2025].

### HANDS UPWARD

- H800 PCIe L2 hits are bimodal near/far [doc, other chip: H800 PCIe, Luo 2025]; under one TDP, extra FP32/SFU/HBM work beside Tensor Cores lowers clocks chip-wide [inferred].

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
