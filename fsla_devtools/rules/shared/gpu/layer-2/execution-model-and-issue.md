---
id: gpu/layer-2/execution-model-and-issue
spec: Layer 2, architectural abstractions: threads, warps, warpgroups, CTAs, clusters and grids, their binding to sub-partitions, issue and the warp states.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 5
---
## What

Rests on the hardware beneath: the streaming multiprocessor, its sub-partitions and their warp schedulers.

Terms used here: **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **`XU`**: Transcendental and Data Type Conversion Unit [doc: NCU, Pipelines]; **HBM**: High Bandwidth Memory; **`mbarrier`**: shared-memory asynchronous transaction barrier; **WGMMA**: Warpgroup Matrix Multiply-Accumulate.

### Execution Model and SMSP Binding

- **Thread (lane)**: registers, predicates, and—under **Independent Thread Scheduling (ITS)**, compute capability (cc) 7.0+—a private program counter (PC) `[doc: CUDA Programming Guide (PG)]`.
- **Warp**: $W$ lanes issued together `[doc: PG]`.
- **Warpgroup**: 4 contiguous warps, the first a multiple of 4, issuing async matrix math `[doc: PTX ISA, 9.7.17]`.
- **CTA** (Cooperative Thread Array): warps on one **SM** (Streaming Multiprocessor) sharing **SMEM** (shared memory) `[doc: PG]` and barriers until exit `[inferred]`.
- **Cluster**: CTAs in one **GPC** (GPU Processing Cluster) `[doc: PG]` sharing peer SMEM (**DSMEM**, Distributed Shared Memory) `[doc: Hopper Tuning Guide]`.
- **Grid**: unordered CTAs/clusters scheduled onto free SM slots `[inferred]`.

Under **SIMT** (Single Instruction, Multiple Threads), lanes sharing a PC execute together; divergence serializes in-warp at full slot cost `[inferred]`. ITS allows full concurrency between a warp's threads, with `__syncwarp` for reconvergence `[doc: PG]`.

Each SM has $N_{\text{SMSP}}=4$ **SM Sub-Partitions (SMSPs)**; a warp stays on one SMSP from launch to completion `[doc: Nsight Compute Guide (NCU)]`, with `warp_id mod 4` binding documented only for Volta `[doc, other chip: Volta, Jia 2018]`. If it holds, equal-mod warps share an SMSP's scheduler, **RF** (register file) slice and pipes, a warpgroup spans all four SMSPs, and other warp counts imbalance them `[inferred]`.

### Issue and Warp States

On Volta each SMSP issues $\le 1$ instr/cycle `[doc, other chip: Volta]`; if Hopper matches, same-SMSP warps needing rates $r_i$ slow whenever $\sum r_i>1$, even on disjoint pipes `[inferred]`.

Each cycle, an active warp holds one of 18 states `[doc: NCU, Warp Stall Reasons]`:

- **Eligible**: `selected` (issued); `not_selected` (lost arbitration).
- **Dependencies**: `wait` (fixed-latency countdown); `short_scoreboard` (**MIO**, Memory Input/Output: SMEM, special math, dynamic branch); `long_scoreboard` (**L1TEX**: local, global, surface, texture).
- **Structural**: `math_pipe_throttle`; `mio_throttle`; `lg_throttle`/`tex_throttle`; `dispatch_stall` (an instruction was ready but held at dispatch by 'other conflicts or events'; the cause is not named) [doc: Nsight Compute Guide, Warp Stall Reasons].
- **Other**: `barrier` (CTA); `membar` (fence); `branch_resolving`; `no_instructions` (I-cache miss); `imc_miss` (immediate constant); `drain` (after `EXIT`); `sleeping` (e.g. `NANOSLEEP`); `misc`.

Nsight reports each state's cycles per issued instruction `[doc: NCU]`; with $W_{\text{res}}$ warps over $T$ cycles, states sum to $W_{\text{res}}T$ `[inferred]`.

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| SMSP, warp, CTA, banks | 4 SMSPs/SM; 32 lanes; 64 warps, 32 CTAs/SM; 1,024 thd/CTA; 32 banks | H100 (cc 9.0) | `[doc: NCU; PG]` |

### HOW TO SEE THIS LAYER

- **Warp states** (Nsight per-PC): `not_selected` shows SMSP issue contention; `mio_throttle`/`short_scoreboard` MIO/SMEM/XU; `lg_throttle`/`long_scoreboard` L1TEX/L2/HBM; `math_pipe_throttle` pipe stalls; `dispatch_stall` flags a dispatch-time conflict of unnamed cause.

### HANDS UPWARD

- ITS needs explicit reconvergence (`__syncwarp`) plus CTA, fence, `mbarrier` and WGMMA fence/commit/wait synchronization.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
