---
id: gpu/think/budget-async-against-smem-banks
rule: Budget TMA and WGMMA against SMEM banks.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 28
---
### WHEN DESIGNING

Terms used here: **TMA**: Tensor Memory Accelerator; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **SMEM**: shared memory; **SM**: Streaming Multiprocessor; **LSU**: Load/Store Unit; **DSMEM**: Distributed Shared Memory.

**DO NOT:** Assume async frees SMEM.

*Mechanism:* TMA avoids registers and SM instructions [doc: Hopper Tuning Guide]; its writes and WGMMA's operand reads still use SMEM banks [inferred].

## Good

*Right:* "Do TMA, WGMMA, L1 fills, LSU and DSMEM fit SMEM bandwidth (H100: 32 banks × 4 B = 128 B/cyc/SM)?"

## Bad

*Wrong:* "Async TMA and WGMMA leave SMEM bandwidth free."
