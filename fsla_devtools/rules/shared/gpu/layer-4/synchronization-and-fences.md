---
id: gpu/layer-4/synchronization-and-fences
spec: Layer 4, CUDA primitives: CTA, warp, cluster and named barriers, mbarrier, and fences.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 18
---
## What

Rests on the layers beneath: the barriers of the CTA and the warp, the transaction barrier in shared memory, and the PTX proxies and fences.

Terms used here: **CTA**: Cooperative Thread Array (thread block); **SMEM**: shared memory; **TMA**: Tensor Memory Accelerator; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **SM**: Streaming Multiprocessor.

Source names: NCU = Nsight Compute Guide; CUDA PG = CUDA Programming Guide; Hopper TG = Hopper Tuning Guide; BPG = CUDA Best Practices Guide; PTX = PTX ISA.

### Synchronization and Fences

- **Barriers** (halt peers): `__syncthreads()` waits for all non-exited CTA threads at the same call and orders memory [doc: CUDA PG]; **LSU** (Load/Store Unit) issues CTA barriers to **L1TEX** (L1 data/texture; `barrier` stall) [doc: NCU]. `__syncwarp` reconverges under **Independent Thread Scheduling** (per-thread **PCs**, program counters; **cc**, compute capability, 7.0+) [doc: CUDA PG]; **PTX** (Parallel Thread Execution) `barrier.cluster` syncs clusters [doc: PTX]. **Named barriers** (`bar.sync`/`bar.arrive id, count`; ids `0..15`; count a multiple of 32) sync subsets; `barrier.arrive` does not wait [doc: PTX].
- **`mbarrier`**: 8 B-aligned 64-bit SMEM barrier (`SYNCS`) tracking arrivals + pending bytes (`tx-count`) across parity phases [doc: CUDA PG; PTX; Binary Utilities (BIN)]. Completed `cp{.reduce}.async.bulk` implies a generic-async proxy fence. `mbarrier.try_wait` may suspend (`timeHint` ns) or wake early; `mbarrier.test_wait` polls [doc: PTX]; Hopper `try_wait` issue/power cost is undocumented (measure on card).
- **Fences** (order without halting): Generic and async (TMA/WGMMA) ops use separate **proxies** (ordering views). `__threadfence*()`/`fence.acq_rel.{cta,cluster,gpu,sys}` (`MEMBAR`) order generic ops (`membar` stalls) [doc: PTX; NCU]. `fence.proxy.async` exposes generic SMEM writes to async reads; `fence.mbarrier_init.release.cluster` orders init; `wgmma.fence.sync.aligned` orders only accumulator/A-fragment registers, not SMEM [doc: PTX].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| Barriers; clusters; banks; `SHFL` | 16 (`0..15`); 8 (16 opt-in via `cudaFuncAttributeNonPortableClusterSizeAllowed`); 32; 32/cyc/SM (kernel-parameter limit: not found in the current documentation) | H100 | [doc: PTX; Hopper TG; CUDA PG; BPG] |

### HOW TO SEE THIS LAYER

- **Per-PC states (`ncu`)**: Read `smsp__average_warps_issue_stalled_<reason>_per_issue_active` (metric names unverified here; list them with `ncu --query-metrics`) or `smsp__pcsamp_warps_issue_stalled_*` per PC—stall samples are attributed to the consumer instruction waiting on a dependency, not the producer; CTA barriers inflate `barrier`; `sleeping` is documented for `NANOSLEEP`, and how a suspended `try_wait` is reported is not documented [doc: NCU]. Test `try_wait` vs. polling at locked clocks against `FFMA` (**IPC**, instructions/cycle; `not_selected`) [inferred].

### HANDS UPWARD

The layers above build their hand-offs on these barriers and fences.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
