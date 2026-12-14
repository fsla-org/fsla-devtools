---
id: gpu/think/ablate-one-role
rule: Ablate one role's body at locked clocks with hand-offs fixed.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 43
---
### WHEN A MEASUREMENT DISAGREES

Terms used here: **SMEM**: shared memory; $T_{\text{win}}$: the stage window, the period of one repeating steady-state window ($K$-tile).

**DO NOT:** Guess the contending resource.

*Mechanism:* This separates contention, criticality and slack [inferred].

## Good

*Right:* "Stubbing $B$, does $A$'s `%clock64` shrink (contention), hold as $T_{\text{win}}$ drops ($B$ critical), or stay flat ($B$ slack)?"

## Bad

*Wrong:* "Both touch SMEM; I'll rewrite the epilogue."
