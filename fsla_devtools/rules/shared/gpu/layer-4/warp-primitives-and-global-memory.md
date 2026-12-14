---
id: gpu/layer-4/warp-primitives-and-global-memory
spec: Layer 4, CUDA primitives: warp collectives, global-memory access and caching, atomics and reductions.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 19
---
## What

Rests on the layers beneath: the warp-level instructions, the load/store path to L1, L1's sectors, and global atomics.

Terms used here: **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **SM**: Streaming Multiprocessor; **cc**: compute capability; **LSU**: Load/Store Unit; **L1TEX**: L1 data/texture (local, global, surface, texture); **SMEM**: shared memory; **CTA**: Cooperative Thread Array (thread block); **TMA**: Tensor Memory Accelerator; **DSMEM**: Distributed Shared Memory.

Source names: NCU = Nsight Compute Guide; CUDA PG = CUDA Programming Guide; Hopper TG = Hopper Tuning Guide; BIN = CUDA Binary Utilities; PTX = PTX ISA.

### Warp Primitives and Global Memory

- **Warp collectives**: `__activemask()` is an opportunistic snapshot, not branch membership [doc: CUDA PG]. Shuffles (`shfl.sync.idx.b32`, 32/cyc/SM cc 9.0) [doc: Best Practices Guide (BPG), Table 5] issue via LSU to L1TEX [doc: NCU]; Hopper **MIO** (Memory Input/Output)/`short_scoreboard` use is undocumented (measure on card). `VOTE`/`VOTEU` vote; `elect.sync` (`ELECT`, `sm_90+`) elects one predicated active leader [doc: PTX; BIN]. `__reduce_{add,min,max}_sync` on 32-bit integers (and `and`/`or`/`xor`) compile to `REDUX` on cc 8.x+ and replace a 5-step `SHFL` tree; floating-point `redux.sync` needs sm_100a, so on Hopper float sums and min/max still use `SHFL` [doc: PTX ISA, redux.sync; CUDA PG, Warp Reduce Functions].
- **Global memory & atomics**: Wider SMEM loads cut MIO pressure [doc: NCU]; H800 PCIe `FP32.v4` L1 measured 124.1 vs. 125.8 B/cyc/SM scalar [doc, other chip: H800 PCIe, Luo 2024]. `__ldca`/`__ldcg`/`__stcs` and `cudaAccessPolicyWindow` control caching [doc: CUDA PG]. L1 uses 32 B **sectors** (**wavefront** = per-cycle stage unit): scattered 4 B/lane loads amplify bytes up to 8× [inferred] (many sectors per request; the wavefront count depends on the pattern) [doc: NCU]. Unused-return `red` emits a reduction opcode (`REDG` for global memory) [doc: PTX; BIN]; global atomics/reductions pass to L2 [doc: NCU]. Reduce warp→CTA→`REDG` [inferred] or TMA `cp.reduce.async.bulk` [doc: PTX; Hopper TG].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| Memory latencies (cycles) | SMEM 29.0; L1 40.7 (Luo 2024) or 32.0 (Luo 2025); DSMEM 180-181; L2 near hit 258.0, far hit 414.1; global memory 478.8 (Luo 2024) or 656 (Luo 2025) | H800 PCIe | [doc, other chip: H800 PCIe, Luo 2024 Table IV and Luo 2025 Tables 3-4; the two papers disagree on this card] |

### HOW TO SEE THIS LAYER

- **Pipes & memory (`ncu`)**: Check `smsp__inst_executed_pipe_{fma,fmaheavy,fmalite,alu,xu,lsu,uniform,tensor}`, `*_cycles_active` (unverified), `mio_throttle`/`lg_throttle`/`short_scoreboard`, and `l1tex__data_bank_conflicts_pipe_lsu.sum` [doc: NCU] (`*_mem_shared*`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld`, `smsp__sass_average_data_bytes_per_sector_*` unverified) [inferred].

### HANDS UPWARD

The layers above build on these collectives, cache controls and reductions.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
