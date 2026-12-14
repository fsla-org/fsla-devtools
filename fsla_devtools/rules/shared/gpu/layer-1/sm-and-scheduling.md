---
id: gpu/layer-1/sm-and-scheduling
spec: Layer 1, hardware: the streaming multiprocessor, its sub-partitions, warp scheduling and dependency tracking.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 1
---
## What

Rests on no lower layer: this page describes the hardware itself.

Terms used here: **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **SFU**: special-function unit; **cc**: compute capability; **LG**: local/global memory [doc: NCU, Subunits].

### Physical Topology

Each **Streaming Multiprocessor (SM)** owns on-chip SRAM, load/store logic, and sync circuits, feeding L2 cache and **High Bandwidth Memory (HBM3)** [doc: Hopper Tuning Guide] [doc: NVIDIA Hopper Architecture In-Depth Blog ("Hopper blog")]. Each SM is partitioned into four **SM Sub-Partitions (SMSPs)** [doc: Nsight Compute Guide (NCU)]; Hopper has four Tensor Cores/SM [doc: Hopper blog], one per SMSP:

- **Per SMSP**: warp scheduler, register-file slice, integer and floating-point units, **Load/Store Units (LSU)**, a special-function unit, one Tensor Core [doc: NCU; Hopper blog].
- **Per SM**: unified L1/programmer-addressed **Shared Memory (SMEM)** and **Tensor Memory Accelerator (TMA)** [doc: Hopper Tuning Guide], and the **Memory Input/Output (MIO)** queue [doc: NCU].
- **Per chip**: L2 (dual-partitioned on H800 PCIe [doc, other chip: H800 PCIe, Luo 2025]), HBM memory controllers, and one **Thermal Design Power (TDP)** ceiling [doc: Hopper blog].

### Scheduling and Dependency Tracking

A **warp** is the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]. A warp resides on one SMSP from launch to completion [doc: NCU], so full SM issue needs eligible warps on all four SMSPs [inferred]. On Volta each SMSP has one dispatcher and no dual issue was observed [doc, other chip: Volta, Jia 2018]; Hopper's rate is undocumented. A warp is eligible once fetched, with dependencies, sync and pipe/queue space clear [doc: NCU, Warp Stall Reasons] [inferred].

- **Stall counter**: On Volta (Hopper undocumented), each instruction's **scheduling control word** sets a fixed-latency **stall counter** and **yield** hint [doc, other chip: Volta]; interleaving independent ops hides fixed latency [inferred].
- **Dependency barriers**: On Volta, variable-latency ops set warp **write barriers** (read/write-after-write) or **read barriers** (write-after-read), cleared on completion while consumers wait on masks [doc, other chip: Volta]; exhausting Volta's six barriers forces false stalls [inferred].
- **Scoreboards**: **Short scoreboard** tracks MIO ops (SMEM, special math, dynamic branches); **long scoreboard** tracks **L1TEX** (local, global, texture, surface) ops [doc: NCU, Warp Stall Reasons].

### Numbers

| Metric | Value | Chip | Provenance |
| :--- | :--- | :--- | :--- |
| SMs & HBM3 | 132 SMs; 80 GB HBM3, 5 stacks, >3 TB/s | H100 SXM5 | [doc: Hopper blog] |
| Units / SM | 128 FP32, 64 INT32, 64 FP64, 4 Tensor Cores (SFU/LSU counts undocumented) | H100 | [doc: Hopper blog] |
| SMSPs / SM | 4 SMSPs; 1 Tensor Core/partition on A100; 1 issue/cyc/SMSP on Volta (Hopper undocumented) | all; A100; Volta | [doc: NCU]; [doc, other chip: A100 Whitepaper; Volta, Jia 2018] |
| Warps & banks | 32 lanes, 64 warps (2,048 threads)/SM; 32 SMEM banks | H100 (cc 9.0) | [doc: PG, Compute Capabilities] |

### HOW TO SEE THIS LAYER

- **Nsight Compute stalls**: **Short Scoreboard** flags MIO waits; **Long Scoreboard**, L1TEX waits; **MIO Throttle**, a full MIO queue; **LG Throttle**, a full LG queue [doc: NCU, Warp Stall Reasons].

### HANDS UPWARD

- Warps stay on one SMSP [doc: NCU]; at Volta's one issue/cycle/SMSP [doc, other chip: Volta], same-SMSP warps serialize and full issue needs eligible warps on all four [inferred].

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
