---
id: gpu/think/sum-co-resident-roles
rule: Sum co-resident roles on every shared SM resource.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 27
---
### WHEN DESIGNING

Terms used here: **SM**: Streaming Multiprocessor; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **SMEM**: shared memory; **HBM**: High Bandwidth Memory; **TDP**: Thermal Design Power.

**DO NOT:** Model a role alone.

*Mechanism:* Warps stay on one of 4 SM sub-partitions (SMSPs) [doc: Nsight Compute Guide (NCU)], with `warp_id mod 4` binding documented only for Volta [doc, other chip: Volta, Jia 2018]: measure aliasing on the card. Shared demands add [inferred].

## Good

*Right:* "Does combined demand fit the stage window $T_{\text{win}}$ on every SMSP, pipe, SMEM, L2/HBM and TDP budget?"

## Bad

*Wrong:* "That warpgroup is tiny; it hides under Tensor math."
