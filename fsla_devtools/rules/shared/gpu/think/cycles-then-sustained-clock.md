---
id: gpu/think/cycles-then-sustained-clock
rule: Predict cycles first, then divide by sustained clock $f_{\text{eff}}$.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 39
---
### WHEN FORECASTING a Time

Terms used here: **TDP**: Thermal Design Power; **SFU**: special-function unit; **HBM**: High Bandwidth Memory.

**DO NOT:** Divide by peak boost.

*Mechanism:* Engines share one TDP; added work can lower $f_{\text{eff}}$ [inferred].

## Good

*Right:* "What $f_{\text{eff}}$ holds under TDP and boosts from the card's table (H100 SXM5: 700 W TDP; read the card's boost clocks with `nvidia-smi -q -d CLOCK`) with both active?"

## Bad

*Wrong:* "Extra SFU/HBM work added zero cycles; wall time holds."
