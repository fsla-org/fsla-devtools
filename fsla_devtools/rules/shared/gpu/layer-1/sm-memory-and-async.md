---
id: gpu/layer-1/sm-memory-and-async
spec: Layer 1, hardware: the SM's unified L1 and shared memory, its queues and banks, distributed shared memory, TMA and mbarrier.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 3
---
## What

Rests on no lower layer: this page describes the hardware itself.

Terms used here: **SM**: Streaming Multiprocessor; **SMEM**: shared memory; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **MIO**: memory input/output [doc: NCU, Subunits]; **LG**: local/global memory [doc: NCU, Subunits]; **LSU**: Load/Store Unit; **L1TEX**: L1 data/texture (local, global, surface, texture); **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **GPC**: GPU Processing Cluster; **TMA**: Tensor Memory Accelerator; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **RF**: register file; **HBM**: High Bandwidth Memory.

Source names: NCU = Nsight Compute Guide; PG = CUDA Programming Guide; Hopper blog = NVIDIA Hopper Architecture In-Depth blog.

### SM Memory and Async Engines

The SMEM carveout of unified L1/SMEM is selected at runtime per kernel function via `cudaFuncAttributePreferredSharedMemoryCarveout` [doc: Hopper Tuning Guide]. Shared-memory, special-math and dynamic-branch instructions from all SMSPs enter the SM's MIO queue (`stall_mio_throttle` when full); local and global memory instructions use the separate L1 LG queue (`stall_lg_throttle`) [doc: Nsight Compute Guide, Warp Stall Reasons]; both reach the LSU, emitting **wavefronts**—atomic packets to SRAM banks or L1TEX tags [doc: NCU, Memory Chart]:

- **SMEM & L1TEX**: 32-bank SMEM [doc: PG, Compute Capabilities] takes one wavefront when conflict-free (or broadcast); an $N$-way conflict serializes [doc: NCU] into $N$ wavefronts, multiplying short-scoreboard latency; scattered L1TEX accesses inflate wavefronts/sectors and long-scoreboard waits [inferred].
- **DSMEM**: **Thread Block Cluster** peer-SM **Distributed Shared Memory (DSMEM)** travels over a dedicated SM-to-SM network within a GPC [doc: NVIDIA Hopper Architecture In-Depth blog] and can be used simultaneously with L2 accesses [doc: Hopper Tuning Guide]; on H800 PCIe an SM-to-SM access took 180 cycles against 263 for an L2 hit [doc, other chip: H800, Luo 2024]; a later paper gives 181 against 258 (near) or 414 (far) [doc, other chip: H800 PCIe, Luo 2025].
- **TMA & `mbarrier`**: One lane launches **TMA** tile copies, including cluster multicast, and TMA can swizzle data into SMEM [doc: Hopper blog; PG, Asynchronous Copies]; an SMEM **asynchronous transaction barrier (`mbarrier`)** tracks arrivals and pending bytes (`tx-count`) [doc: PTX ISA, mbarrier]. TMA avoids using registers and SM instructions to move data [doc: Hopper Tuning Guide]; its SMEM writes still use banks shared with LSU and `WGMMA` [inferred].

### Numbers

| Metric | Value | Chip | Provenance |
| :--- | :--- | :--- | :--- |
| L1 / SMEM / L2 | 256 KB unified (≤228 KB SMEM, 227 KB/block); 50 MB L2 | H100 | [doc: Hopper Tuning Guide] |
| SMEM & WGMMA | 127.9 B/cyc/SM; sparse WGMMA 128.0 (`RS`) / 144.0 cyc (`SS`) | H800 PCIe | [doc, other chip: H800 PCIe, Luo 2024] |

### HOW TO SEE THIS LAYER

- **Nsight Compute Memory Chart**: Wavefronts exceeding SMEM requests expose $N$-way conflicts; excess L1TEX wavefronts/sectors expose uncoalesced loads [doc: NCU, Memory Chart] [inferred].

### HANDS UPWARD

- SMEM and L1 are one SRAM array [doc: NCU, Memory Chart] that TMA writes and `WGMMA` SMEM reads also use [inferred]; shared-memory instructions queue at MIO, local/global at LG [doc: NCU].
- TMA avoids registers and SM instructions [doc: Hopper Tuning Guide]; SMEM-fed `WGMMA` spares RF reads, leaving SMEM banks, L2/HBM, and power binding [inferred].

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
