---
id: gpu/think/route-strides-to-alu-and-uniform
rule: Route strides to `ALU`/`uniform` (`LEA`, integer `REDUX`).
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 33
---
### WHEN WRITING

Terms used here: **LSU**: Load/Store Unit; **L1TEX**: L1 data/texture (local, global, surface, texture); **SMEM**: shared memory; **`XU`**: Transcendental and Data Type Conversion Unit [doc: NCU, Pipelines]; **cc**: compute capability; **SM**: Streaming Multiprocessor.

Source names: NCU = Nsight Compute Guide.

**DO NOT:** Treat `IMAD`, conversions, or `SHFL` as free.

*Mechanism:* NCU puts FP32, `IMUL`/`IMAD` on `fma`, other integer/logic on `alu`, special functions and conversions on `xu`; the LSU issues `SHFL` to L1TEX [doc: NCU].

## Good

*Right:* "Did strides emit `IMAD.WIDE` on `fma`, or crowd `XU` (cc 9.0: 16 results/clk/SM, `lg2.approx`) or `SHFL`?"

## Bad

*Wrong:* "Multiplies, casts, and shuffles won't disturb FP32 or SMEM."
