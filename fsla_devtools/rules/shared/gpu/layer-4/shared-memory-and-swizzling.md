---
id: gpu/layer-4/shared-memory-and-swizzling
spec: Layer 4, CUDA primitives: shared-memory allocation and alignment, bank conflicts and TMA swizzling.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 17
---
## What

Rests on the layers beneath: shared memory's banks, the TMA copy engine and the warpgroup matrix descriptors.

Terms used here: **SMEM**: shared memory; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **TMA**: Tensor Memory Accelerator; **CTA**: Cooperative Thread Array (thread block); **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **`mbarrier`**: shared-memory asynchronous transaction barrier; **SM**: Streaming Multiprocessor.

Source names: CUDA PG = CUDA Programming Guide; Hopper TG = Hopper Tuning Guide; PTX = PTX ISA.

### Shared Memory and Swizzling

- **Allocation & alignment**: Dynamic SMEM uses `extern __shared__` + `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` [doc: CUDA PG]; `cudaFuncAttributePreferredSharedMemoryCarveout` sets per-function **carveout** (L1/SMEM split) [doc: Hopper TG]. **WGMMA** (warpgroup matrix multiply-accumulate; **warpgroup** = 4 contiguous warps aligned to 4) descriptors need swizzle-boundary alignment (Numbers) for zero base offset [doc: PTX].
- **Bank conflicts & swizzling**: SMEM's 32 banks of 32-bit words serialize same-bank differing offsets (**bank conflicts**) [doc: CUDA PG; Nsight Compute Guide (NCU)]. Non-16 B padding wastes SMEM and breaks 16 B alignment [inferred]. **TMA swizzling** (`cuTensorMapEncodeTiled`, `CU_TENSOR_MAP_SWIZZLE_{32B,64B,128B}`) swizzles 16 B chunks within 32/64/128 B spans to avoid bank conflicts [doc: Driver API; CUDA PG], needing no padding [inferred].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| SMEM/CTA; L2; sector | 48 KB static (228 KB `sm_90a`) / 227 KB opt-in (228−1 KB); 50 MB L2; 32 B L1 | H100 | [doc: Hopper TG; PTX; NCU] |
| TMA map/swizzle/align | tensor map: 128-byte object, 64-byte aligned; swizzle 32/64/128 B; mbarrier 8 B, global address 16 B, shared tile 256/512/1024 B for 32/64/128 B swizzle | H100 | [doc: Driver API; PTX] |
| SMEM bandwidth | 127.9 B/cyc/SM | H800 PCIe | [doc, other chip: H800 PCIe, Luo 2024] |

### HANDS UPWARD

- Propagate TMA swizzles and alignment from `CUtensorMap` through WGMMA descriptors and `stmatrix` epilogues.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
