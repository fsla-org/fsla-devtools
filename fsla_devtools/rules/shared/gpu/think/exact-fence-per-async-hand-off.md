---
id: gpu/think/exact-fence-per-async-hand-off
rule: Pair each async hand-off with its exact `asm volatile` fence.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 35
---
### WHEN WRITING

Terms used here: **SMEM**: shared memory; **WGMMA**: Warpgroup Matrix Multiply-Accumulate.

**DO NOT:** Use `wgmma.fence` for SMEM.

*Mechanism:* `wgmma.fence` orders only accumulator and A-fragment registers; SMEM writes need `fence.proxy.async` [doc: PTX ISA]; non-`volatile` `asm` may be deleted or moved [doc: Inline PTX Guide].

## Good

*Right:* "Did generic→async SMEM get `fence.proxy.async.shared::cta`, threads `fence.acq_rel`/barrier, and registers `wgmma.fence`, each in `asm volatile`?"

## Bad

*Wrong:* "I ran `wgmma.fence` after `st.shared`, so WGMMA sees my tile."
