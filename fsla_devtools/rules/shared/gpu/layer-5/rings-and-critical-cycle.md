---
id: gpu/layer-5/rings-and-critical-cycle
spec: Layer 5, the kernel as roles over time: steady state, rings of stages, and the critical cycle.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 23
---
## What

Rests on the layers beneath: the transaction barrier and the named barriers, stages in shared memory, and memory latency.

Terms used here: $W_{j,r}$: role $j$'s demand on resource $r$; **`mbarrier`**: shared-memory asynchronous transaction barrier; **SMEM**: shared memory; $L_{\text{mem}}$: memory latency; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **`XU`**: Transcendental and Data Type Conversion Unit [doc: NCU, Pipelines]; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **DSMEM**: Distributed Shared Memory; **CTA**: Cooperative Thread Array (thread block); **occupancy**: resident/max warps; $T_P$, $T_C$: the producer's and the consumer's time per window; $L_{\text{full}}$, $L_{\text{empty}}$: the latencies of the full and the empty hand-off; $\Gamma$: a cycle of hand-off edges $e$, each of latency $L_e$; $\Delta k(\Gamma)$: the cycle's total stage offset.

Source names: PTX = PTX ISA.

### Steady State, Rings, and Critical Cycles

In **steady state** (between prologue and epilogue), a repeating **window** ($K$-tile) executes demands $W_{j,r}$, waits, and hand-offs (`mbarrier`, named barriers `bar.arrive`/`bar.sync`) `[inferred]`. Coupled roles lock to one period $T_{\text{win}}$; faster roles wait `[inferred]`.

A **ring** of $S$ SMEM (or Blackwell Tensor Memory, **TMEM** `[doc, other chip: Blackwell, PTX 9.7.18]`) **stages** (**depth** $S$) guarded by **full** ($P\to C$, offset $0$) and **empty** ($C\to P$, offset $+S$) edges, each an `mbarrier` [doc: PTX ISA, 9.7.15 (subsection 16) mbarrier; the full/empty edge model is inferred], overlaps producer $P$ and consumer $C$:

- With $c$ stages pinned by $C$, $S-c$ stay in flight (**phase slack**); hiding $L_{\text{mem}}$ needs $(S-c)T_{\text{win}}\ge L_{\text{mem}}$ ($S=c=1\Rightarrow T_{\text{win}}=T_P+T_C+L_{\text{full}}+L_{\text{empty}}$) `[inferred]`.
- Slow $C$ stalls $P$ on `empty` (**back-pressure**); slow $P$ stalls $C$ on `full` (**starvation**). Rings smooth jitter, not rate deficits `[inferred]`.

The **critical cycle** maximizes latency per offset: $T_{\text{crit}}=\max_{\Gamma}(\sum_{e\in\Gamma}L_e)/\Delta k(\Gamma)$; other cycles have **slack** `[inferred]`. Cutting slack helps only by freeing a binding resource; light roles bind via $\Delta k=1$ chains (warp shuffle `SHFL`+FP32 add `FADD`, Warpgroup MMA **WGMMA** `wait_group 0`, shallow ring) or narrow resources (`XU` special math/conversions, Memory Input/Output **MIO**, `SHFL`, one Level 2 **L2** address/SMSP) `[inferred]`.

### Numbers

|Parameter|Value|Chip|Source|
|:---|:---|:---|:---|
|Latencies & $S$|SMEM 29.0; L1 40.7 (Luo 2024) or 32.0 (Luo 2025); DSMEM 180-181; L2 near hit 258.0, far hit 414.1; global memory 478.8 (Luo 2024) or 656 (Luo 2025) ⇒ for an assumed example window $T_{\text{win}}=128\text{–}256$ cycles (not a measured value) and $c=1$: S >= 3-5 (479 cycles) to 4-7 (656 cycles)|H800 PCIe|`[doc, other chip: H800 PCIe, Luo 2024 Table IV and Luo 2025 Tables 3-4; the two papers disagree on this card]`; $S$ `[inferred]`|

### HOW TO SEE THIS LAYER

- **Log `%clock64` timelines**: Stamp barrier/phase edges from one lane/role per CTA; disjoint bars = serialization/skew, stretched overlapping bars = contention `[inferred]`.

### HANDS UPWARD

- Co-design tile shape, $S$, consumers, register split, and multicast—they couple $T_{\text{floor}}$, $T_{\text{crit}}$, SMEM, occupancy, and wave quantization.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
