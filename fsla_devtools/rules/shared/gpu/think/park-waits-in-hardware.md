---
id: gpu/think/park-waits-in-hardware
rule: Park waiting roles in hardware waits; release stages early.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 31
---
### WHEN DESIGNING

Terms used here: **MIO**: memory input/output [doc: NCU, Subunits]; **SMEM**: shared memory; **`mbarrier`**: shared-memory asynchronous transaction barrier.

**DO NOT:** Poll barriers or hold stages.

*Mechanism:* Polling spends issue and MIO/SMEM cycles [inferred]; `try_wait` may suspend the thread [doc: PTX ISA], but its issue/power saving is undocumented for Hopper: measure it.

## Good

*Right:* "Is the wait a suspending `mbarrier.try_wait` (a long `timeHint`) or `bar.sync`, arriving `empty[s]` right after `wgmma.wait_group`?"

## Bad

*Wrong:* "The producer is idle; spinning on `test_wait` is free."
