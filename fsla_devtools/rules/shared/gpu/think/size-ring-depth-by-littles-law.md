---
id: gpu/think/size-ring-depth-by-littles-law
rule: Size ring depth $S$ by Little's Law; cut only the critical cycle.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 29
---
### WHEN DESIGNING

Terms used here: $T_{\text{win}}$: the stage window, the period of one repeating steady-state window ($K$-tile); $L_{\text{mem}}$: memory latency.

**DO NOT:** Guess $S$ or trim slack.

*Mechanism:* Bounded rings enforce one $T_{\text{win}}$; cutting slack only lengthens barrier waits [inferred].

## Good

*Right:* "With $c$ stages held, does $(S-c)T_{\text{win}} \ge L_{\text{mem}}$ (measured on H800 PCIe: ~479 cyc global memory in one paper, ~656 in a later paper on the same card), and which hand-off cycle binds?"

## Bad

*Wrong:* "Two stages suffice; faster softmax shortens the kernel."
