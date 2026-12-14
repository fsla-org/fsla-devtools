---
id: gpu/layer-2/execution-time-laws
spec: Layer 2, architectural abstractions: the execution-time laws (the resource floor, the critical chain, the clock) and where kernel floors miss.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 10
---
## What

Rests on the hardware beneath: the resources each sub-partition, each SM and the chip share, and the chip's power ceiling and clock.

Terms used here: **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **RF**: register file; **SM**: Streaming Multiprocessor; **MIO**: memory input/output [doc: NCU, Subunits]; **LG**: local/global memory [doc: NCU, Subunits]; **TMA**: Tensor Memory Accelerator; **HBM**: High Bandwidth Memory; $W_{j,r}$: role $j$'s demand on resource $r$; $f_{\text{eff}}$: the sustained clock; $T_A$, $T_B$: the time of $A$ alone and of $B$ alone; $r^*$: the shared resource that binds; **CTA**: Cooperative Thread Array (thread block); $T_{\text{floor}}$: the resource floor in cycles; $\phi$: a barrier phase; $N_{\text{SM}}$: the number of SMs.

### Execution-Time Laws

Across resources $r$ (SMSP issue/RF/pipes; SM MIO/LG/SRAM/TMA/Tensor; chip L2/HBM), demands $W_{j,r}$ **add** on shared resources and overlap only on disjoint ones `[inferred]`:

$$T_{\text{floor}}=\max_{r}\sum_j\frac{W_{j,r}}{C_r},\quad T_{\text{exec}}\ge\max(T_{\text{floor}},\,T_{\text{crit}}),\quad t_{\text{wall}}=\frac{T_{\text{exec}}}{f_{\text{eff}}}$$

($C_r$: capacity/cycle; $T_{\text{crit}}$: longest serial chain). **Free overlap fails** (up to $\sim 2\times$ when two equal demands share one resource) when $\max(T_A,T_B)$ ignores a shared $r^*$. **Kernel floors miss** phase serialization ($\sum_\phi\max_r\ge\max_r\sum_\phi$), bursts, skew, **wave quantization** ($N_{\text{SM}}+1$ CTAs at 1/SM take 2 waves), and droop `[inferred]`.

### HOW TO SEE THIS LAYER

- **Clock & tiers**: compare wall time to `%clock64` cycles, unlocked vs. locked, for droop; pointer-chase from one `%smid` for tier latencies.

### HANDS UPWARD

The layers above forecast a kernel's time with these laws.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
