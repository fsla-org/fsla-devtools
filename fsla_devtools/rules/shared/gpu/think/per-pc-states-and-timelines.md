---
id: gpu/think/per-pc-states-and-timelines
rule: Read per-PC warp states, pipe/sector counts, and `%clock64` timelines.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 42
---
### WHEN A MEASUREMENT DISAGREES

Terms used here: **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; $W_{j,r}$: role $j$'s demand on resource $r$.

**DO NOT:** Trust kernel averages or static loops.

*Mechanism:* Nsight Compute attributes warp stall samples to the consumer instruction waiting on a dependency, not the producer [doc: Nsight Compute Guide, Warp Stall Reasons]; averages blend roles and phases [inferred].

## Good

*Right:* "On binding PCs, which stall leads, do `%clock64` bars overlap, and do pipe, conflict or sector counts exceed $W_{j,r}$?"

## Bad

*Wrong:* "Kernel-wide `barrier` is 45%, so barriers bind."
