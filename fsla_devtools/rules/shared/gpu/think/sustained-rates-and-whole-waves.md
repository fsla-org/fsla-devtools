---
id: gpu/think/sustained-rates-and-whole-waves
rule: Use sustained L2/HBM rates and integer CTA waves.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 40
---
### WHEN FORECASTING a Time

Terms used here: **HBM**: High Bandwidth Memory; **CTA**: Cooperative Thread Array (thread block); **SM**: Streaming Multiprocessor.

**DO NOT:** Use peak bandwidth or fractional waves.

*Mechanism:* On H800 PCIe far L2 hits take ~414 vs. ~258 cyc [doc, other chip: H800 PCIe, Luo 2025]; one CTA past a full wave adds a wave [inferred].

## Good

*Right:* "At sustained rates and SM count from the card's table (H100: 132 SMs; measure sustained L2 and HBM rates on the card), how many waves run?"

## Bad

*Wrong:* "Peak bandwidth covers it; one extra CTA barely matters."
