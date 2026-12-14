---
id: gpu/layer-5/patterns-and-breakpoints
spec: Layer 5, the kernel as roles over time: ping-pong, the TMA producer and the setmaxnreg split, what each relieves and where each breaks.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 26
---
## What

Rests on the layers beneath: warp specialization, the TMA copy engine, the transaction barrier, the warpgroup matrix instructions and register reallocation.

Terms used here: **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **`mbarrier`**: shared-memory asynchronous transaction barrier; **SMEM**: shared memory; **MIO**: memory input/output [doc: NCU, Subunits]; **FMA**: fused multiply-add; **RF**: register file; **HBM**: High Bandwidth Memory; **TDP**: Thermal Design Power; **TC**: Tensor Core; **SM**: Streaming Multiprocessor; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **TMEM**: Blackwell Tensor Memory; **TMA**: Tensor Memory Accelerator; $S$: ring depth, the number of SMEM stages in a ring; **occupancy**: resident/max warps; **CTA**: Cooperative Thread Array (thread block); **cc**: compute capability; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; $T_{\text{TC}}$, $T_{\text{non-TC}}$: the time of the Tensor Core work and of the other work; $K$: the reduction length, walked in $K$-tiles.

Source names: CUDA PG = CUDA Programming Guide; PTX = PTX ISA.

### Patterns and Breakpoints

- **Ping-pong** (producer + two consumer warpgroups whose turns at the Tensor Cores are ordered by a 2 × 2 array of `mbarrier`s, CUTLASS `OrderedSequenceBarrier` `[doc: CUTLASS, sm90_gemm_tma_warpspecialized_pingpong.hpp]`): *Relieves* Tensor bubbles, doubles accumulators; *contends* on issue, SMEM/MIO, `FMA`, RF, L2/HBM3, TDP; *breaks* if $T_{\text{non-TC}}>T_{\text{TC}}$, non-Tensor demand $>T_{\text{TC}}$, off-SM starves, or $K$ is short `[inferred]` (Blackwell: narrow warps + TMEM `[inferred]`).
- **TMA producer** (`elect.sync` leader `[doc: PTX]` + `cp.async.bulk.tensor` + `mbarrier.try_wait`, Hopper cost undocumented): *Relieves* issue, RF ports, and swizzle work [doc: Hopper Tuning Guide; CUDA PG, Asynchronous Copies]; *contends* on SMEM/banks, TMA, L2/HBM3, TDP (issue if spinning); *breaks* on scatter/tiny tiles, SMEM/L2/HBM3 saturation, SMEM-capped $S$, or polling `[inferred]` (Ampere `cp.async` bypasses L1 and the RF [doc, other chip: Ampere, A100 Whitepaper]; its issue cost is undocumented).
- **`setmaxnreg` split** (`.dec` producer, `.inc` consumer): *Relieves* `STL`/`LDL` spills; *keeps* occupancy and CTA register sum fixed; *breaks* on overflow/producer spills or non-spill-bound kernels `[inferred]` (Blackwell TMEM offloads RF `[inferred]`).

### Numbers

|Parameter|Value|Chip|Source|
|:---|:---|:---|:---|
|Blackwell|64K regs/SM, 228 KB SMEM/SM, 126 MB L2 (GB200); 256 KB TMEM, single-thd `tcgen05`|`cc 10.0`/GB200|`[doc, other chip: Blackwell, Blackwell TG; PTX 9.7.18]`|

### HOW TO SEE THIS LAYER

- **Audit SASS (`cuobjdump -sass`/`nvdisasm -c`)**: Check native SM code (**SASS** `[doc: CUDA Binary Utilities]`) for `STL`/`LDL`, `BSSY`/`BSYNC` (convergence), `IMAD` on `FMA`, `SYNCS`+`BRA` spins, `WARPGROUP`/`DEPBAR` (dotted forms undocumented), and early `LDG`/`LDS` (load) reuse (Volta `[doc, other chip: Volta, Jia 2018]`).

### HANDS UPWARD

- Match roles to Tensor hardware: Hopper WGMMA uses aligned warpgroups + `setmaxnreg`; Blackwell `tcgen05` + TMEM favor narrow producer/MMA/scheduler warps + TMEM epilogue `[inferred]`.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
