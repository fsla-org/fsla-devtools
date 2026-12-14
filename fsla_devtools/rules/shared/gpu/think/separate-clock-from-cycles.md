---
id: gpu/think/separate-clock-from-cycles
rule: Separate MHz from cycles at locked clocks first.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 41
---
### WHEN A MEASUREMENT DISAGREES

Terms used here: $T_{\text{exec}}$: the execution time in cycles; $f_{\text{eff}}$: the sustained clock.

**DO NOT:** Hunt stalls before checking frequency.

*Mechanism:* $t_{\text{wall}}=T_{\text{exec}}/f_{\text{eff}}$: locking removes droop [inferred].

## Good

*Right:* "Did `%clock64` cycles rise, or MHz drop? Compare locked (`nvidia-smi -lgc`) and unlocked runs."

## Bad

*Wrong:* "Wall time rose 20% with role B—something stalls."
