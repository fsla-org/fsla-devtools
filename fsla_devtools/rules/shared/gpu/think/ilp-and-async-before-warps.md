---
id: gpu/think/ilp-and-async-before-warps
rule: Use ILP/async before warps; budget static registers.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 30
---
### WHEN DESIGNING

Terms used here: **ILP**: instruction-level parallelism; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **CTA**: Cooperative Thread Array (thread block); $L$: latency; $\tau_p$: a pipe's occupancy in cycles per warp; **SM**: Streaming Multiprocessor.

**DO NOT:** Add warps past saturation or expect `setmaxnreg` to add CTAs.

*Mechanism:* Past saturation, extra warps spill or shrink tiles [inferred]; `setmaxnreg` moves registers only within one CTA's pool [doc: PTX ISA].

## Good

*Right:* "Do $k$ warps of $I$ chains reach $\lceil L/\tau_p \rceil$, and do static registers fit (H100: 65,536/SM; per-warp allocation granularity is not documented for Hopper)?"

## Bad

*Wrong:* "More CTAs hide latency; `setmaxnreg` fits another block."
