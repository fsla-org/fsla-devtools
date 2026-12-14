---
id: gpu/layer-3/proxies-and-fences
spec: Layer 3, instruction sets: Hopper's generic and async proxies, its fences, and inline PTX.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 14
---
## What

Rests on the layers beneath: the paths by which ordinary memory instructions, the copy engines and the warpgroup matrix instructions reach shared memory.

Terms used here: **PTX**: Parallel Thread Execution; **SMEM**: shared memory; **`mbarrier`**: shared-memory asynchronous transaction barrier; **RF**: register file.

### Hopper PTX Semantics and Ordering

- **Proxies & fences**: PTX splits **generic** and **async proxies** (separate memory-access paths; async includes **TMA, Tensor Memory Accelerator**, bulk copies and `wgmma` SMEM): cross-proxy access needs `fence.proxy.async` (`fence.proxy.async.shared::cta`), `cp{.reduce}.async.bulk` completion includes an implicit proxy fence, and `fence.mbarrier_init.release.cluster` orders the executing thread's prior `mbarrier.init` operations at cluster scope [doc: PTX ISA, "Memory Consistency Model"]. `wgmma.fence.sync.aligned` orders only the accumulator and A-fragment registers; shared-memory writes need `fence.proxy.async` [doc: PTX ISA, "wgmma.fence"]. `fence.acq_rel.{cta,cluster,gpu,sys}` orders cross-thread memory [doc: PTX ISA, "fence"]; cross-thread generic→async needs both proxy fence and sync [inferred].
- **Inline PTX & reuse**: `asm()` is assumed side-effect-free except outputs; use `asm volatile` so it is not deleted or moved during PTX generation [doc: Inline PTX Guide]. On Volta, `.reuse` mitigates RF bank conflicts and writes to barrier-tracked registers wait on that barrier [doc, other chip: Volta, Jia 2018]; Hopper behavior is undocumented.

### HANDS UPWARD

- Hopper needs distinct fences: `wgmma.fence.sync.aligned` (accumulator/A-fragment registers only), `fence.proxy.async` (generic→async SMEM; `fence.mbarrier_init.release.cluster` for `mbarrier.init`), and `fence.acq_rel.{cta,cluster,gpu,sys}` (cross-thread memory).

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
