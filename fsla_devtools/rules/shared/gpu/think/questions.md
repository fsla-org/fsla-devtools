---
id: gpu/think/questions
spec: How to think: the nine questions to ask, in order, to find what binds a kernel's time.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 44
---
## What

Rests on all five layers beneath: waves and the clock, phases, rings, the compiled code, sub-partition issue, the pipes, shared memory, off-SM memory and the warp states.

Terms used here: **CTA**: Cooperative Thread Array (thread block); **SM**: Streaming Multiprocessor; **TDP**: Thermal Design Power; $S$: ring depth, the number of SMEM stages in a ring; $c$: the stages the consumer holds (pinned); $T_{\text{win}}$: the stage window, the period of one repeating steady-state window ($K$-tile); $L_{\text{mem}}$: memory latency; **SASS**: Streaming Assembly, native SM code; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **SMEM**: shared memory; **MIO**: memory input/output [doc: NCU, Subunits]; **TMA**: Tensor Memory Accelerator; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **LSU**: Load/Store Unit; **DSMEM**: Distributed Shared Memory; **`XU`**: Transcendental and Data Type Conversion Unit [doc: NCU, Pipelines]; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; **HBM**: High Bandwidth Memory; **ILP**: instruction-level parallelism; $r^*$: the shared resource that binds.

### THE QUESTIONS TO ASK, IN ORDER

1. **Waves & clock:** Do CTAs fill whole waves (H100: 132 SMs), and does MHz match `nvidia-smi -lgc`? No: **wave quantization or TDP droop**.
2. **Phases:** Do `%clock64` bars show disjoint phases? Yes: **phase serialization or barrier skew**.
3. **Rings & critical cycle:** Does $(S-c)T_{\text{win}} < L_{\text{mem}}$ (H800 PCIe: ~479 or ~656 cyc global memory, two papers) or a hand-off cycle bind? Yes: **ring starvation or critical cycle**.
4. **SASS:** Does `nvdisasm` show spills, `CALL`, `BSSY`, `IMAD.WIDE`, early accumulator reads, or reused load registers? Yes: **compiler lowering**.
5. **SMSP issue:** Does demanded issue on an SMSP exceed its cycles (1/cyc on Volta), or `not_selected` run high? Yes: **SMSP issue contention**.
6. **Pipes:** Does any pipe hit measured throughput or `math_pipe_throttle`? Yes: **pipe saturation**.
7. **SMEM & MIO:** Do TMA, WGMMA, L1, LSU, DSMEM or `XU` saturate SMEM or raise `mio_throttle`/`short_scoreboard`/bank conflicts? Yes: **SMEM/MIO contention**.
8. **Off-SM memory:** Do `lg_throttle`, `long_scoreboard`, sector scatter, or L2 atomics reach sustained L2/HBM rates? Yes: **off-SM saturation**.
9. **Dispatch, ILP & ablation:** Does `dispatch_stall` or `wait` dominate on the binding PCs (dispatch-time conflicts of unnamed cause, or fixed-latency dependencies)? Else ablate one role (hand-offs fixed) to name $r^*$.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
