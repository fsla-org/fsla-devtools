---
id: gpu/layer-1/registers-and-datapaths
spec: Layer 1, hardware: the register file and the execution datapaths (FMA, integer, special-function and Tensor Core pipes).
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 2
---
## What

Rests on no lower layer: this page describes the hardware itself.

Terms used here: **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **occupancy**: resident/max warps; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **SM**: Streaming Multiprocessor; **MIO**: memory input/output [doc: NCU, Subunits]; **SMEM**: shared memory; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **TMA**: Tensor Memory Accelerator.

Source names: NCU = Nsight Compute Guide; PG = CUDA Programming Guide; Hopper blog = NVIDIA Hopper Architecture In-Depth blog.

### Register File

The **Register File (RF)** holds resident warps' lane state, so warp switching costs nothing; per-warp allocation caps occupancy [doc: PG]. Single-ported SRAM **banks** feed **operand collectors**—same-bank sources serialize across cycles [doc, other chip: Volta; US 7,834,881 B2]; Hopper's banking is undocumented. Collector **reuse caches** latch `.reuse` operands so later reads bypass banks [doc, other chip: Volta]. Writebacks contend with reads [inferred]. `setmaxnreg` moves registers between warpgroups through a per-CTA (thread block) pool; `.inc` blocks until enough are free [doc: PTX ISA, setmaxnreg].

### Execution Datapaths

Hopper SMs provide separate FP32 **fused multiply-add (FMA)**, INT32, FP64, and fourth-generation **Tensor Core** (multiply-accumulate array) pipes [doc: Hopper blog]:

- **`IMAD`**: Nsight Compute lists `IMUL`/`IMAD` and integer dot products on the FMA pipe (`fmaheavy`) and excludes them from `ALU` [doc: Nsight Compute Guide, Pipelines]; whether `IMAD` and `FFMA` contend for issue or multiplier throughput on Hopper is not documented, so benchmark before assuming overlap or contention [inferred].
- **Special-Function Units (SFUs)**: Transcendentals (`MUFU`: rsqrt, `exp2`, `log2`, trig) go through MIO and wait on the short scoreboard [doc: NCU]; on compute capability (cc) 9.0, `lg2.approx.f32` returns 16 results/clk/SM against 128 for FP32 FMA [doc: CUDA Best Practices Guide, Table 5].
- **Warpgroup Matrix Multiply-Accumulate (`WGMMA`)**: A **warpgroup** is four contiguous warps, the first a multiple of 4; `WGMMA` reads `B` from SMEM and `A` from SMEM (`SS`) or RF (`RS`) [doc: PTX ISA, 9.7.17]. Its async tiles span all four SMSPs, sparing RF reads while consuming SMEM bandwidth [inferred].

### Numbers

| Metric | Value | Chip | Provenance |
| :--- | :--- | :--- | :--- |
| RF / SM | 64K×32-bit (256 KB); ≤255/thread | H100 | [doc: Hopper Tuning Guide] |
| Control & RF | 6 barriers/warp, 4-bit stall (0–15), 1-bit yield, 4-bit reuse; 2 RF banks (64-bit/lane, ≤2 reads/bank/cyc `FFMA`), 4 reuse caches | Volta | [doc, other chip: Volta, Jia 2018] |
| Pipe latency | `FFMA` 4, `IADD3` 4, `DFMA` 8 cycles | Volta | [doc, other chip: Volta, Jia 2018] |

### HOW TO SEE THIS LAYER

- **SASS (machine assembly)**: Check `WGMMA` `SS`/`RS`, `.reuse`, and `FFMA` register parity for RF conflicts; stall counts and barrier masks are decoded for Volta and Turing [doc, other chip: Volta, Jia 2018; Turing, Jia 2019]; NVIDIA does not document Hopper's.
- **Locked-clock tests** (`nvidia-smi -lgc`, `%clock64` cycle counter): Compare isolated vs. co-scheduled `WGMMA` (`SS`), TMA and `LDS` for SMEM arbitration; `FFMA`+`IMAD` vs. `FFMA`+`IADD3` on one SMSP for FMA-pipe contention; register-index sweeps ±`.reuse` for RF banks [inferred].

### HANDS UPWARD

- Single-ported RF banks serialize same-bank reads, spared only by `.reuse` [doc, other chip: Volta].

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
