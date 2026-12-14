---
id: gpu/layer-3/ptx-sass-and-ptxas
spec: Layer 3, instruction sets: PTX, SASS, what ptxas decides, and what the programmer controls.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 11
---
## What

Rests on the layers beneath: the SM and its sub-partitions, the register file, the per-instruction scheduling control, and warps.

Terms used here: **SASS**: Streaming Assembly, native SM code; **`ptxas`**: the PTX-to-SASS assembler; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities].

Source names: CUDA PG = CUDA Programming Guide.

### PTX, SASS, and `ptxas`

**PTX (Parallel Thread Execution)** defines virtual typed registers and **state spaces** (`.reg`, `.shared`, `.global`, `.local`, `.const`, `.param`) [doc: PTX ISA]; **SASS (Streaming Assembly)** is native **SM (Streaming Multiprocessor)** code [doc: CUDA Binary Utilities, "Hopper Instruction Set"]. `wgmma` requires architecture-specific target `sm_90a`; `setmaxnreg` supports `sm_90a`/`sm_100a` [doc: PTX ISA]. On Volta, each 128-bit SASS word embeds a **control word** (stall, yield, read/write/wait **dependency-barrier** fields, `.reuse`) [doc, other chip: Volta, Jia 2018]; Hopper's is undocumented.

**`ptxas`** (PTX→SASS assembler, `-Xptxas` [doc: NVCC Guide]) chooses physical registers, instruction schedule and control information, and spill placement; the NVCC documentation does not describe its passes, so what follows is inference [inferred]: uniformization of warp-invariant values, if-conversion of short branches, instruction fusion, scheduling within basic blocks. Hopper has uniform opcodes (`ULDC`, `UIADD3`, `UMOV`) [doc: CUDA Binary Utilities], but uniformization across 32-lane **warps** [doc: CUDA PG] and **basic-block** (straight-line) scheduling are undocumented.

You control PTX opcodes, vector widths, cache hints, register caps (`__launch_bounds__`, `--maxrregcount`, `setmaxnreg`), unrolling, inlining, `asm volatile`, and fences [doc: PTX ISA; Inline PTX Guide; CUDA PG]—not **register-file (`RF`)** bank conflicts [doc: Best Practices Guide], physical registers, schedules, or spills [inferred].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| SASS control | 128-bit; 6 barriers; 4b stall (0–15 cyc); 1b yield; 4b `.reuse` | Volta (Hopper undocumented) | [doc, other chip: Volta, Jia 2018] |

### HOW TO SEE THIS LAYER

- **Audit loops**: Disassemble (`cuobjdump`/`nvdisasm`) for `STL`/`LDL`, `CALL`, `BSSY`/`BSYNC`, `UR` vs. `R`, `IMAD`/`IMUL` in FP32 loops, and instruction-cache misses (`no_instructions` [doc: Nsight Compute Guide]).

### HANDS UPWARD

- Because `ptxas` owns physical registers, scheduling, and spills without documented passes, wrap side-effecting inline PTX in `asm volatile`, measure undocumented Hopper behavior on the card, and verify SASS.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
