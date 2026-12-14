---
id: gpu/layer-3/async-instructions
spec: Layer 3, instruction sets: wgmma, cp.async and TMA, mbarrier, register reallocation, matrix moves, reductions and cluster instructions.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 15
---
## What

Rests on the layers beneath: warpgroups, the Tensor Cores, shared memory, the copy engines and the transaction barrier in shared memory.

Terms used here: **PTX**: Parallel Thread Execution; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **SMEM**: shared memory; **RF**: register file; **TMA**: Tensor Memory Accelerator; **`mbarrier`**: shared-memory asynchronous transaction barrier; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **SASS**: Streaming Assembly, native SM code.

Source names: CUDA PG = CUDA Programming Guide.

### Hopper PTX Semantics and Ordering

- **`wgmma`**: A **warpgroup** (4 contiguous warps aligned to 4) reads SMEM $B$ via a 64-bit register **matrix descriptor** (address, leading/stride byte offsets `LBO`/`SBO`, base offset, swizzle) and $A$ from SMEM (SS) or RF (RS); `wgmma.commit_group` commits a **wgmma-group**, `wgmma.wait_group N` waits until $\le N$ recent groups remain pending, and accessing an accumulator or A-fragment register of a `wgmma.mma_async` before a `wgmma.wait_group` that covers it is undefined; accumulator accesses across `wgmma.mma_async` instructions of the same shape are ordered by default without a `wgmma.fence` [doc: PTX ISA, "wgmma.wait_group", "wgmma.fence"].
- **`cp.async` vs. TMA**: Per-thread `cp.async` (`.cg`: 16B; L1/RF bypass on Ampere [doc, other chip: Ampere, A100 Whitepaper]) tracks via async-group or `mbarrier` (`LDGSTS`, `LDGDEPBAR`, `DEPBAR`). Single-lane TMA (`elect.sync` elects one leader lane, `sm_90+`, + `cp.async.bulk`, `.multicast::cluster`, `.red`; `ELECT`, `UTMALDG`, `UTMASTG`, `UTMAREDG`, `UBLKCP`) completes Global→SMEM/**DSMEM (Distributed Shared Memory)** via `mbarrier` `tx-count`, SMEM→Global via **`bulk_group`** (`wait_group{.read} N`, `.read` waits for tensor-map/source reads) [doc: PTX ISA, "cp.async" / "cp.async.bulk"; CUDA Binary Utilities].
- **`mbarrier`** (SMEM async transaction barrier): Tracks arrivals, pending bytes (**`tx-count`**), and **phase** (`0`/`1`): `mbarrier.init`, `arrive.expect_tx`, potentially blocking `try_wait.parity` (the thread may be suspended and resumes when the phase completes or after a system-dependent time limit; loop flipping **parity** `^= 1`), and non-blocking `test_wait.parity` (`SYNCS`) [doc: PTX ISA, "mbarrier"; CUDA Binary Utilities].
- **Realloc, matrix, reductions, cluster**: `setmaxnreg.{inc,dec}` (`USETMAXREG`) shifts registers across warpgroups in a per-**CTA (Cooperative Thread Array)** pool (`.dec` releases, `.inc` blocks; latency undocumented); `ldmatrix` (`.m8n8`/`.m16n16`, `.x1`/`.x2`/`.x4`) and `stmatrix` (`.m8n8`) move fragments (`LDSM`/`STSM`); `red` has no destination; `mapa.shared::cluster` maps peer SMEM; `barrier.cluster` syncs a **cluster** (CTAs on one **GPC, GPU Processing Cluster** [doc: CUDA PG]) [doc: PTX ISA; CUDA Binary Utilities].

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| WGMMA descriptor | 64b: `0..13` addr`>>4`, `16..29` LBO`>>4`, `32..45` SBO`>>4`, `49..51` base offset, `62..63` swizzle (`0`/128/64/32B) | H100 (`sm_90a`) | [doc: PTX ISA, "Matrix Descriptor Format"] |
| `mbarrier` / `ld/stmatrix` | `mbarrier`: 8B-aligned 64b SMEM; `ldmatrix`: `.m8n8`/`.m16n16` `.x1`/`.x2`/`.x4`; `stmatrix`: `.m8n8` | `sm_90a` | [doc: PTX ISA] |
| Local / `cp.async.cg` | 32B L1 sector; 16B `cp.async.cg` (L1 bypass: Ampere) | H100; Ampere | [doc: Nsight Compute Guide; PTX ISA; other chip: Ampere, A100 Whitepaper] |

### HOW TO SEE THIS LAYER

- **Scoreboards**: Nsight Compute attributes warp stall samples to the consumer instruction waiting on a dependency, not the producer [doc: Nsight Compute Guide, Warp Stall Reasons]; match per-PC `long_scoreboard`/`short_scoreboard` to SASS producers and verify `wgmma.wait_group` before accumulator reads [doc: PTX ISA].

### HANDS UPWARD

- Match async ops to completion tokens (`mbarrier` `tx-count`/parity for TMA loads, `bulk_group` `wait_group{.read}` for stores, `wgmma` groups for Tensor math) without touching accumulators before `wgmma.wait_group` or TMA sources/tensor maps before `.read`.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
