---
id: gpu/think/floors-per-barrier-phase
rule: Sum floors per barrier phase $\phi$; keep queue utilization $\rho_r$ below 1.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 38
---
### WHEN FORECASTING a Time

Terms used here: **MIO**: memory input/output [doc: NCU, Subunits]; $T_{r,\phi}$: the time resource $r$ needs in phase $\phi$; **SMEM**: shared memory; **LG**: local/global memory [doc: NCU, Subunits].

**DO NOT:** Average across barriers.

*Mechanism:* Barriers serialize phases ($\sum_\phi \max_r \ge \max_r \sum_\phi$); full queues stall superlinearly [inferred].

## Good

*Right:* "What is $\sum_\phi \max_r T_{r,\phi}$, and do bursts push MIO/SMEM/LG near $\rho_r=1$?"

## Bad

*Wrong:* "MIO and Tensor are each 55% busy, so neither binds."
