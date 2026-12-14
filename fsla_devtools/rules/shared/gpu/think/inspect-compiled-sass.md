---
id: gpu/think/inspect-compiled-sass
rule: Inspect compiled SASS for spills, `CALL`, `BSSY`, and early accumulator reads.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 32
---
### WHEN WRITING

Terms used here: **SASS**: Streaming Assembly, native SM code; **`ptxas`**: the PTX-to-SASS assembler.

Source names: NCU = Nsight Compute Guide.

**DO NOT:** Reason in C++ instead of SASS.

*Mechanism:* SASS is what runs; `ptxas`'s passes are undocumented. Spills go to local memory [doc: Best Practices Guide] (`long_scoreboard` [doc: NCU]); early accumulator reads are undefined [doc: PTX ISA].

## Good

*Right:* "Does `nvdisasm` show no `STL`/`LDL`, `CALL`, `BSSY`, or accumulator read before `wgmma.wait_group`?"

## Bad

*Wrong:* "Four independent loads ahead of use hide latency."
