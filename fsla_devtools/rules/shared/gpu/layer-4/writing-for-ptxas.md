---
id: gpu/layer-4/writing-for-ptxas
spec: Layer 4, CUDA primitives: writing for ptxas, the resource floor, ILP before warps, and the pipe hazards to check in SASS.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 21
---
## What

Rests on the layers beneath: what ptxas decides, the pipes and their latencies, the memory queues, and the warp states the profiler reports.

Terms used here: **`ptxas`**: the PTX-to-SASS assembler; $I$: independent dependency chains per warp; $L$: latency; $\tau_p$: a pipe's occupancy in cycles per warp; **PTX**: Parallel Thread Execution; **SASS**: Streaming Assembly, native SM code; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **MIO**: memory input/output [doc: NCU, Subunits]; **SMEM**: shared memory; **HBM**: High Bandwidth Memory; **TDP**: Thermal Design Power; $f_{\text{eff}}$: the sustained clock; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **L1TEX**: L1 data/texture (local, global, surface, texture); **FMA**: fused multiply-add; **`XU`**: Transcendental and Data Type Conversion Unit [doc: NCU, Pipelines]; **SM**: Streaming Multiprocessor; **cc**: compute capability; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17].

Source names: NCU = Nsight Compute Guide; BPG = CUDA Best Practices Guide; BIN = CUDA Binary Utilities; PTX = PTX ISA; Inline PTX = Inline PTX Guide; NVCC = NVCC Guide.

### Writing for `ptxas` and Rules

- **`ptxas` hygiene**: Keep $I\ge\lceil L/\tau_p\rceil$ chains/block for **ILP** (instruction-level parallelism) [inferred]. Dynamically indexed arrays spill (`STL`/`LDL`) [doc: BPG; BIN], so constant-indexed unrolled arrays avoid spills [inferred]. **`ptxas`** (PTX-to-SASS assembler) passes are undocumented for Hopper; verify in SASS.
- **Resource floor**: Shared demands—SMSP issue, pipes, MIO (SMEM/special math/dynamic branches), **LG** (L1 local/global queue) [doc: NCU], SMEM banks, Tensor, L2/HBM, TDP—add; overlap stays free only below the floor at steady $f_{\text{eff}}$ [inferred].
- **ILP/async before warps**: Add warps only under `wait` (fixed latency), `short_scoreboard` (MIO), or `long_scoreboard` (L1TEX) [doc: NCU] below Little's Law; past saturation, warps spill/contend [inferred].
- **Hazards & SASS**: Nsight Compute lists `IMUL`/`IMAD` and integer dot products on the FMA pipe (`fmaheavy`) and excludes them from `ALU` [doc: Nsight Compute Guide, Pipelines]; whether `IMAD` and `FFMA` contend for issue or multiplier throughput on Hopper is not documented, so benchmark before assuming overlap or contention [inferred] (`fmaheavy`/`fmalite`: GA10x; `ALU`: other int/logic). **XU** runs special functions (`lg2.approx.f32` 16/cyc/SM on cc 9.0) and int/float conversions; special math (`MUFU`) uses MIO (`short_scoreboard`) [doc: NCU; BPG]. Non-volatile `asm` may move/drop [doc: Inline PTX].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| Scalar latencies (cycles) | `FFMA`/`IADD3` 4, `DFMA` 8 (Volta); `FFMA`-to-`FFMA` 4 (generic); Hopper: from the card's own measured table | Volta/generic | [doc, other chip: Volta, Jia 2018; doc: NCU] |

### HOW TO SEE THIS LAYER

- **SASS (`nvcc -Xptxas -v`, `cuobjdump -sass`)**: Check hot loops for `STL`/`LDL`, `CALL`, `BSSY`/`BSYNC`, `IMAD`, `U*`, `WARPGROUP`/`DEPBAR` [doc: NVCC; BIN], and immediate `LDG`/`LDS` reads [inferred].
- **Clock droop**: Compare `sm__cycles_elapsed.avg.per_second` (unverified) or wall/`%clock64` unlocked vs. locked (`nvidia-smi -lgc`) [doc: PTX; nvidia-smi]; flat cycles + slower wall time proves TDP droop [inferred].

### HANDS UPWARD

- **DSLs** (domain-specific languages) must avoid dynamic-array spills and audit SASS (`STL`/`LDL`, `CALL`, `IMAD`, `BSSY`/`BSYNC`).
- Multi-role kernels need per-PC SASS profiles, locked-clock checks, and role ablation—not averages.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
