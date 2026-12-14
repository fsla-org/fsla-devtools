---
id: gpu/layer-5/roles-and-two-bills
spec: Layer 5, the kernel as roles over time: roles, their placement on sub-partitions, and the two bills every role pays.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 22
---
## What

Rests on the layers beneath: the SM and its sub-partitions, warps and warpgroups, registers and occupancy, shared memory and barriers.

Terms used here: **CTA**: Cooperative Thread Array (thread block); **TC**: Tensor Core; **HBM**: High Bandwidth Memory; **RF**: register file.

Source names: Hopper blog = NVIDIA Hopper Architecture In-Depth blog.

### Roles, Placement, and Two Bills

A **role** assigns a job (producer, consumer, epilogue) to a subset of a Cooperative Thread Array's (**CTA**'s) **warps** (32-lane issue units). CTA roles share one Streaming Multiprocessor (**SM**), shared memory (**SMEM**) `[doc: CUDA Programming Guide (CUDA PG)]`, and 16 barriers (`0..15`) `[doc: PTX ISA (PTX)]`.

Each SM has four SM sub-partitions (**SMSPs**); warps stay on one SMSP `[doc: Nsight Compute Guide (NCU)]`. Static $\text{SMSP}=\text{warp\_id}\bmod 4$ is documented only for Volta `[doc, other chip: Volta, Jia 2018]` (Hopper undocumented; measure on card). A **warpgroup** is four aligned contiguous warps `[doc: PTX 9.7.17]`: under $\bmod\,4$, warpgroups span all SMSPs (1:1 aliasing); single warps load one `[inferred]`.

Every role pays two bills `[inferred]`:

- **Existence** (even parked): warp slots, launch registers capping **occupancy** (resident CTAs/warps) `[doc: CUDA PG]`—unchanged by `setmaxnreg` (per-CTA register reallocation)—SMEM `[doc: Hopper Tuning Guide (HTG)]`/`mbarrier` (8 B async barrier) `[doc: PTX 9.7.15 (subsection 16), 9.7.21 (subsection 5)]`, and instruction-cache (**I-cache**) footprint `[inferred]`.
- **Issue**: SMSP, SM, and chip resources below `[inferred]`.

### Numbers

|Parameter|Value|Chip|Source|
|:---|:---|:---|:---|
|SMs & SMSPs|132 SMs; 4 SMSPs, 128 FP32, 64 INT32, 64 FP64, 4 TC/SM; >3 TB/s HBM3|H100 SXM5|`[doc: NCU; Hopper blog]`|
|SMSP issue|1 instr/cyc/SMSP; `warp_id mod 4` (Hopper: from the card's own measured table)|Volta|`[doc, other chip: Volta, Jia 2018]`|
|RF/`setmaxnreg`|65,536×32b/SM (≤255/thd); 24–256 step 8 (`40+2×232` or `24+2×240` = 64,512)|H100|`[doc: HTG; PTX 9.7.21 (subsection 5); CUTLASS]`; sum `[inferred]`|
|Barriers|16 CTA (`0..15`); 8 B/mbarrier (CUTLASS `timeHint` 10 ms)|H100|`[doc: PTX 9.7.15 (subsection 16); CUTLASS]`|

### HANDS UPWARD

The how-to-think rules build on these roles and the two bills each pays.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
