---
id: gpu/layer-4/async-pipelines
spec: Layer 4, CUDA primitives: asynchronous pipelines (TMA, the stage ring, WGMMA, warp specialization, ping-pong), what each relieves and what each consumes.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 20
---
## What

Rests on the layers beneath: the copy engines, the transaction barrier, the warpgroup matrix instructions, register reallocation and the sub-partitions.

Terms used here: **TMA**: Tensor Memory Accelerator; **SMEM**: shared memory; **SM**: Streaming Multiprocessor; **GPC**: GPU Processing Cluster; **`mbarrier`**: shared-memory asynchronous transaction barrier; $L_{\text{mem}}$: memory latency; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **CTA**: Cooperative Thread Array (thread block); **occupancy**: resident/max warps; **MIO**: memory input/output [doc: NCU, Subunits]; $f_{\text{eff}}$: the sustained clock; **LG**: local/global memory [doc: NCU, Subunits]; $T_{\text{stage}}$: the time one stage takes; $T_A$, $T_B$, $T_{A+B}$: the time with role $A$ alone, role $B$ alone, and both.

Source names: NCU = Nsight Compute Guide; CUDA PG = CUDA Programming Guide; PTX = PTX ISA.

### Async Pipelines: Relieved vs. Consumed

1. **`cp.async` vs. TMA**: TMA (`cp.async.bulk.tensor`) submits `CUtensorMap` via one `elect.sync` lane (`.multicast::cluster`; store `bulk.wait_group.read N` awaits tensormap/SMEM reads) [doc: PTX; CUDA PG]. *Relieves*: **RF** (register file) staging (Ampere `cp.async.cg` bypasses L1 [doc, other chip: A100 Whitepaper]); TMA moves the copy off the SM's instruction stream: one thread issues it and no registers carry the data [doc: Hopper Tuning Guide]; swizzling is done by the TMA unit [doc: CUDA PG, Asynchronous Copies]. *Consumes*: SMEM/banks, L2/**HBM** (High Bandwidth Memory), GPC net [inferred] (`cp.async` issue cost undocumented).
2. **$S$-stage ring**: $S$ SMEM buffers + `full`/`empty` `mbarrier`s [doc: CUDA PG; model inferred], $(S-c)T_{\text{stage}}\ge L_{\text{mem}}$ ($c$ pinned) [inferred]. *Relieves*: latency. *Consumes*: $S\times$ SMEM, banks, L2/HBM [inferred].
3. **WGMMA (SS/RS)**: Async warpgroup MMA (`sm_90a`): $B$ in SMEM, $A$ in SMEM (**SS**) or RF (**RS**) [doc: PTX 9.7.17]. Chain: `mbarrier.init`→`fence.mbarrier_init.release.cluster`+`__syncthreads()`; loop `try_wait(full)`→`wgmma.fence`→`mma_async`→`commit_group`→`wait_group N`→`arrive(empty)`; epilogue `stmatrix`/`st.shared`→`fence.proxy.async`→TMA→`bulk.commit_group`→`wait_group.read N` [doc: PTX; synthesized]. *Relieves*: RF (SS) or SMEM bandwidth (RS). *Consumes*: accum RF, RF ports (RS), SMEM banks, Tensor Cores, **TDP** (Thermal Design Power) [inferred].
4. **Warp specialization (`setmaxnreg`)**: Split warpgroups (`threadIdx.x/128`) into producer (`dec`) and consumers (`inc`, blocking) in static CTA registers (no occupancy gain) [doc: PTX]. *Relieves*: consumer TMA/spills. *Consumes*: **SMSP** (SM sub-partition, 4/SM, pinned [doc: NCU]; `warp_id mod 4` binding documented only for Volta [doc, other chip: Volta, Jia 2018]), SMEM, MIO, L2/HBM, TDP [inferred].
5. **Ping-pong**: Two consumer warpgroups take turns at the Tensor Cores, ordered by a 2 × 2 array of `mbarrier`s (CUTLASS `OrderedSequenceBarrier`) [doc: CUTLASS, sm90_gemm_tma_warpspecialized_pingpong.hpp; pipeline/sm90_pipeline.hpp]. *Relieves*: Tensor bubbles. *Consumes*: SMSP issue, SMEM/MIO, **FMA** (fused multiply-add)/special-math pipes, TDP ($f_{\text{eff}}$ droop [inferred; H800 PCIe, Luo 2024]).

### HOW TO SEE THIS LAYER

- **Role ablation**: Timestamp barriers (`%clock64`) [doc: PTX], stub one role at locked clocks—if $T_{A+B}>\max(T_A,T_B)$, rising counters (`not_selected`, `mio_throttle`, `lg_throttle`, bank conflicts, FMA, L2/HBM) name the bottleneck [inferred].

### HANDS UPWARD

- Tile shapes, stages $S$, multicast, and consumers couple via SMEM, `setmaxnreg`, **wave quantization** (integer SM waves), and Little's Law.
- Warp specialization and ping-pong win only when shared resources (SMSP issue, SMEM, MIO/LG, FMA, L2/HBM, TDP) stay below the floor.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
