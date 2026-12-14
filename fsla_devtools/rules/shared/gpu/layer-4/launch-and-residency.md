---
id: gpu/layer-4/launch-and-residency
spec: Layer 4, CUDA primitives: launching CTAs and clusters, launch bounds and occupancy, streams, graphs and programmatic dependent launch.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 16
---
## What

Rests on the layers beneath: CTAs, clusters, warps, registers and shared memory as resources of the SM, and the compiler's register limits.

Terms used here: **occupancy**: resident/max warps; **RF**: register file; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17].

Source names: CUDA PG = CUDA Programming Guide; Hopper TG = Hopper Tuning Guide; PTX = PTX ISA.

### Launching, Residency, and Ordering

- **Launch & `__grid_constant__`**: `<<<...>>>`/`cudaLaunchKernelEx` launches **CTAs** (thread blocks) and **clusters** (`__cluster_dims__(X,Y,Z)`, co-scheduled on one **GPC**, GPU Processing Cluster, sharing **DSMEM**, Distributed Shared Memory); passing `CUtensorMap` (for **TMA**, Tensor Memory Accelerator) as `const __grid_constant__` is recommended [doc: CUDA PG].
- **Launch bounds & occupancy**: `__launch_bounds__(maxThd, minBlocks[, maxCluster])` caps CTA threads and per-kernel registers (vs. file-wide `--maxrregcount <N>`) [doc: CUDA PG]; high `minBlocks` spills (`STL`/`LDL` in **SASS**, machine code), omitting it cuts **SM** (Streaming Multiprocessor) residency [inferred]. **Occupancy** (resident/max **warps**, 32-thread groups) depends on registers, **SMEM** (shared memory) [doc: CUDA PG], and SM quotas [inferred]; Hopper register rounding: from the card's own measured table.
- **Streams & PDL**: **CUDA streams** (ordered queues; `cudaStreamNonBlocking`) co-reside unless stream `0` serializes (`--default-stream per-thread`); **CUDA Graphs** (recorded work) cut launch setup. **Programmatic Dependent Launch (PDL)** (`cudaLaunchAttributeProgrammaticStreamSerialization`) lets primary CTAs trigger (`cudaTriggerProgrammaticLaunchCompletion`) secondary prologues before `cudaGridDependencySynchronize`; relying on concurrency can deadlock [doc: CUDA PG].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| RF/SM; cap; `setmaxnreg` | 64K 32-bit; 255/thd; 24–256 step 8 (warpgroup) | H100 | [doc: Hopper TG; PTX] |

### HANDS UPWARD

The layers above build on the launch, the residency and the stream ordering stated here.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
