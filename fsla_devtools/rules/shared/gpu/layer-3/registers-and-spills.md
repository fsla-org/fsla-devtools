---
id: gpu/layer-3/registers-and-spills
spec: Layer 3, instruction sets: register files, wide-register alignment and spills.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 12
---
## What

Rests on the layers beneath: the register file, occupancy, local memory and the L1 queues.

Terms used here: **SM**: Streaming Multiprocessor; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **SASS**: Streaming Assembly, native SM code; **`ptxas`**: the PTX-to-SASS assembler; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **CTA**: Cooperative Thread Array (thread block); **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17].

Source names: CUDA PG = CUDA Programming Guide.

### Registers, Alignment, and Spills

- **Register files**: H100 has 64K 32-bit registers/SM, ≤255/thread [doc: Hopper Tuning Guide]; per-warp allocation caps **occupancy** (resident blocks/warps) [doc: CUDA PG]. `setmaxnreg` takes 24–256/thread [doc: PTX ISA] (255 vs. 256 undocumented). Turing has 256 regular encodings (zero `RZ`) and a separate per-warp **Uniform Register File (`UR`)** with `URZ` (63 writable on Turing) [doc, other chip: Turing, Jia 2019], plus predicate (`P`) and uniform-predicate (`UP`) registers, counts not documented [doc: CUDA Binary Utilities, Hopper Instruction Set]. Hopper's `UR` count and occupancy impact are undocumented.
- **Alignment**: 64-bit pair and 128-bit quad rules are not documented for Hopper [inferred from SASS listings; the Binary Utilities page lists opcodes, not alignment rules].
- **Spills (`STL`/`LDL`)**: Overflow registers and dynamically indexed arrays spill to local memory [doc: Best Practices Guide] via `STL`/`LDL` [doc: CUDA Binary Utilities]—entering L1's **LG (local/global)** queue (`lg_throttle`), `long_scoreboard` in **L1TEX** (L1 data/texture), **wavefronts** (max unit/cycle) [doc: Nsight Compute Guide], and SRAM shared with **shared memory (`SMEM`)** [doc: Hopper Tuning Guide].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| General regs (`R`) | 64K×32b/SM; ≤255/thd (H100); 256 incl. `RZ` (Turing) | H100; Turing | [doc: Hopper Tuning Guide; other chip: Turing, Jia 2019] |
| Uniform & predicates | `UR0`–`UR62`+`URZ` (63 writable on Turing); plus predicate (`P`) and uniform-predicate (`UP`) registers, counts not documented | Turing; H100 | [doc, other chip: Turing, Jia 2019] [doc: CUDA Binary Utilities, Hopper Instruction Set] |
| Wide alignment | Undocumented for Hopper; check SASS | `sm_90a` | [inferred from SASS listings; the Binary Utilities page lists opcodes, not alignment rules] |
| `setmaxnreg` | 24–256 regs/thd, step 8, 4-warp (128-thd) | H100 (`sm_90a`; `sm_100a`) | [doc: PTX ISA, "setmaxnreg"] |

### HOW TO SEE THIS LAYER

- **Spills**: Check SASS `STL`/`LDL`, `-Xptxas` [doc: NVCC Guide], and Memory Chart local sectors/wavefronts with `lg_throttle`/`long_scoreboard`.
- **Undocumented costs**: At locked clocks, time uniform/vector transfers, paired `setmaxnreg`, and all-false predicated loads vs. ALU via `%clock64` [doc: PTX ISA] (watching `lg_throttle`); inspect SASS for barrier limits, alignment, and `UR`.

### HANDS UPWARD

- Launch-time register limits cap CTA occupancy under `setmaxnreg` (steps of 8 within one CTA's warpgroups).

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
