---
id: gpu/think/coalesce-sectors-and-swizzle
rule: Coalesce 32 B sectors and XOR-swizzle 16 B SMEM chunks.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 34
---
### WHEN WRITING

Terms used here: **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **SMEM**: shared memory; **TMA**: Tensor Memory Accelerator.

Source names: NCU = Nsight Compute Guide.

**DO NOT:** Leak lane IDs; pad SMEM only where a swizzle is not available.

*Mechanism:* L1 moves 32 B sectors [doc: NCU]; TMA swizzles 16 B chunks within 32/64/128 B spans to avoid bank conflicts [doc: CUDA Driver API], needing no padding [inferred].

## Good

*Right:* "Are loads aligned to the card's sector (H100: 32 B) and tiles XOR-swizzled?"

## Bad

*Wrong:* "Scattered lane loads are cheap; padding always fixes conflicts."
