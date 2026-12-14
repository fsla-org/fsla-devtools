---
id: gpu/layer-3/pipes-and-lowering
spec: Layer 3, instruction sets: which SASS instructions use which pipe, queue and scoreboard, and how source lowers to them.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 13
---
## What

Rests on the layers beneath: the execution pipes, the shared-memory and local/global queues, and the scoreboards that track them.

Terms used here: **SASS**: Streaming Assembly, native SM code; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **cc**: compute capability; **SM**: Streaming Multiprocessor; **FMA**: fused multiply-add; **LG**: local/global memory [doc: NCU, Subunits].

### SASS Pipes and Source Lowering

- **Math & addresses**: Nsight Compute maps bit/logic/integer ops (except `IMAD`/`IMUL`) to `alu`; FP32/FP16, `IMUL`/`IMAD` (`fmaheavy` on GA10x), and integer dot products to `fma` (**fused multiply-add**); warp-uniform ops to `uniform`; special functions (`sin`, `cos`, reciprocal square root) and integer/float conversions to `xu` [doc: Nsight Compute Guide, "Pipelines"]. Hopper `IMAD`/`FFMA` contention is undocumented—benchmark first [inferred]. Special math (`MUFU`) uses **MIO (Memory Input/Output)** (`short_scoreboard`) [doc: Nsight Compute Guide]; compute capability 9.0 (cc 9.0) `lg2.approx.f32`/`popc.b32`/`clz.b32` run at 16/clk/SM vs. 128 FP32 FMA [doc: Best Practices Guide]. Hopper lists `UIADD3.64` [doc: CUDA Binary Utilities]; 64-bit non-uniform lowering, `POPC`/`FLO`/conversion routing, and uniform/vector latency are undocumented.
- **Memory & constants**: Shared-memory instructions (`LDS`, `STS`, `LDSM`, `STSM`, `ATOMS`) use the MIO queue (`mio_throttle`) and a consumer of their result waits on `short_scoreboard`; local and global instructions (`LDG`, `STG`, `ATOMG`, `REDG`) use the LG queue (`lg_throttle`), and a consumer of an L1TEX (local, global, surface, texture) result such as `LDG`'s waits on `long_scoreboard`; Hopper's `REDAS` (asynchronous reduction on distributed shared memory) has no documented queue or scoreboard; `c[bank][offset]` uses **IMC (Immediate Constant Cache)** (miss → `imc_miss`), dynamic loads `LDC`/`ULDC` [doc: CUDA Binary Utilities; Nsight Compute Guide]. **LSU (Load/Store Unit)** issues `SHFL` to L1TEX (cc 9.0: 32/clk/SM) [doc: Nsight Compute Guide; Best Practices Guide]; `SHFL` and store/reduction scoreboards are undocumented for Hopper. Global atomics/reductions pass to L2 atomic hardware [doc: Nsight Compute Guide].
- **Control & calls**: Hopper has `BRA`, `CALL`, and convergence barriers `BSSY`/`BSYNC` [doc: CUDA Binary Utilities]; convergence/barriers/branches use `cbu` (**Convergence Barrier Unit**), dynamic branches (`BRX`, `JMX`) use MIO (`short_scoreboard`), and `EXIT` waits in `drain` until memory ops finish [doc: Nsight Compute Guide]. Predicated-load and non-inlined `CALL` costs are undocumented.

### HOW TO SEE THIS LAYER

- **Pipe routing (`IMAD`, `POPC`/`FLO`, conversions, `SHFL`)**: At locked clocks (`nvidia-smi -lgc` [doc: nvidia-smi]), run single-warp chains alone and 1:1 with FP32/ALU/special math; sample `alu`/`fma`/`xu`/`lsu` counters (list via `ncu --query-metrics`) with `math_pipe_throttle`/`mio_throttle`/`short_scoreboard`.

### HANDS UPWARD

- Code pays for emitted SASS: `STL`/`LDL` spills (LG/L1TEX), `IMAD`/`IMUL` on `fma`, narrow `xu`/`SHFL`, and `BSSY`/`BSYNC` on `cbu`.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
