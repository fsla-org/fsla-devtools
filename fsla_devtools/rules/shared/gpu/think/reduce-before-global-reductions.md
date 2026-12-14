---
id: gpu/think/reduce-before-global-reductions
rule: Reduce across warp/CTA into non-returning `REDG`/TMA reductions.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 36
---
### WHEN WRITING

Terms used here: **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **CTA**: Cooperative Thread Array (thread block); **TMA**: Tensor Memory Accelerator; **SASS**: Streaming Assembly, native SM code; **SM**: Streaming Multiprocessor.

Source names: NCU = Nsight Compute Guide.

**DO NOT:** Hammer shared addresses with `ATOMG`.

*Mechanism:* L2 performs global atomics and reductions [doc: NCU]; fewer updates, less L2 work [inferred]; per-address serialization and `REDG`'s savings are undocumented for Hopper: measure them.

## Good

*Right:* "Did SASS emit `REDG`, and how many SMs update one address?"

## Bad

*Wrong:* "Ignoring `atomicAdd`'s return makes global atomics free."
