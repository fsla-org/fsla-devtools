---
id: gpu/layer-5/contention
spec: Layer 5, the kernel as roles over time: the seven surfaces co-running roles contend on, and how demand grows near a queue's capacity.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 24
---
## What

Rests on the layers beneath: sub-partition issue, the pipes, the Tensor Cores, shared memory and its queues, L1TEX, L2 and HBM, the register file and the power ceiling.

Terms used here: **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **FMA**: fused multiply-add; **`XU`**: Transcendental and Data Type Conversion Unit [doc: NCU, Pipelines]; **MIO**: memory input/output [doc: NCU, Subunits]; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **SMEM**: shared memory; **RF**: register file; **warpgroup**: four contiguous warps, the first a multiple of 4 [doc: PTX ISA, 9.7.17]; **SM**: Streaming Multiprocessor; **CTA**: Cooperative Thread Array (thread block); **TMEM**: Blackwell Tensor Memory; **LG**: local/global memory [doc: NCU, Subunits]; **occupancy**: resident/max warps; $W_{j,r}$: role $j$'s demand on resource $r$; $T_{\text{win}}$: the stage window, the period of one repeating steady-state window ($K$-tile); $T_A$, $T_B$: the time of $A$ alone and of $B$ alone; $r_j$: the issue rate role $j$ needs.

Source names: NCU = Nsight Compute Guide; CUDA PG = CUDA Programming Guide; HTG = Hopper Tuning Guide; WP = Whitepaper; PTX = PTX ISA.

### Contention, Waiting, and Exact Overlap

Co-running roles contend on seven surfaces:

1. **SMSP issue**: Sibling warps arbitrate (`not_selected` `[doc: NCU]`); under single-issue `[doc, other chip: Volta, Jia 2018]` (Hopper undocumented), $\sum r_j>1$ serializes disjoint pipes `[inferred]`.
2. **Pipes**: Nsight Compute lists `IMUL`/`IMAD` and integer dot products on the FMA pipe (`fmaheavy`) and excludes them from `ALU` [doc: Nsight Compute Guide, Pipelines]; whether `IMAD` and `FFMA` contend for issue or multiplier throughput on Hopper is not documented, so benchmark before assuming overlap or contention [inferred]. (`FMA`: fused multiply-add; `FFMA`: FP32 FMA; `IMUL`/`IMAD`: int mul/mad; `ALU`: int/logic; `fmaheavy` GA10x.) `XU` runs multi-function unit `MUFU`/conversions; `MUFU` uses MIO `[doc: NCU]`.
3. **Tensor**: WGMMA reads $B$ from SMEM and $A$ from SMEM/RF `[doc: PTX 9.7.17]`; Tensor Core ganging/warpgroup serialization is undocumented for Hopper (measure on card). (Ampere MMA: per SM partition `[doc, other chip: Ampere, A100 WP]`; Blackwell `tcgen05`: single-thread, 1/2-CTA + TMEM `[doc, other chip: Blackwell, PTX 9.7.18]`.)
4. **SMEM & MIO**: MIO queues SMEM, special math, and dynamic branches (`mio_throttle`); local/global use the **LG** queue, texture its own, and Load/Store Unit (**LSU**) sends loads/stores/atomics/reductions/barriers/`SHFL` to **L1TEX** (L1 data/texture) `[doc: NCU]`. One 32-bank static RAM (**SRAM**) backs L1/SMEM `[doc: CUDA PG; NCU]`; LSU SMEM, atomics, L1 fills, WGMMA, Tensor Memory Accelerator (**TMA**)/`LDGSTS` (async global-to-SMEM `[doc, other chip: Ampere, A100 WP]`), and Distributed SMEM (**DSMEM**) share SMEM bandwidth `[inferred]` (MIO entry for WGMMA/TMA/`LDGSTS`/DSMEM is undocumented).
5. **L1TEX/LG & off-SM**: Global/local ops and `STL`/`LDL` (local store/load) spills share LG (`lg_throttle`) and L1TEX (`long_scoreboard`); global atomics/reductions use L2 atomic hardware `[doc: NCU]`. Off-SM shares L2 (dual-partitioned on H800 PCIe `[doc, other chip: H800 PCIe, Luo 2025]`) and High Bandwidth Memory (**HBM3** `[doc: NVIDIA Hopper Architecture In-Depth blog]`) `[inferred]`.
6. **RF**: Register-file (**RF**) capacity caps occupancy `[doc: CUDA PG]` or spills; apps cannot control RF bank conflicts `[doc: CUDA Best Practices Guide]`. Volta's two 64-bit banks/lane serialize reads `[doc, other chip: Volta, Jia 2018]` (writeback `[inferred]`); Hopper undocumented.
7. **TDP**: High-switching roles under Thermal Design Power (**TDP**) cut clock $f_{\text{eff}}$ (seen on H800 PCIe `[doc, other chip: H800 PCIe, Luo 2024]`) `[inferred]`.

Stalls: `math_pipe_throttle`, `mio_throttle`/`short_scoreboard`, `lg_throttle`/`long_scoreboard`, and `dispatch_stall` (an instruction was ready but held at dispatch by 'other conflicts or events'; the cause is not named) [doc: Nsight Compute Guide, Warp Stall Reasons]. Demands add linearly for $\rho_r=(\sum_j W_{j,r}/C_r)/T_{\text{win}}\ll 1$ (capacity $C_r$/cyc) but grow superlinearly in finite first-in, first-out (**FIFO**) queues as $\rho_r\to 1$, causing **head-of-line blocking** behind stalled program counters (**PCs**) `[inferred]`.

### Numbers

|Parameter|Value|Chip|Source|
|:---|:---|:---|:---|
|RF banks|2×64b banks/lane (≤2 reads/bank/cyc), 4 reuse caches, 4 operand slots|Volta|`[doc, other chip: Volta, Jia 2018]`|
|SMEM & L2|256 KB unified/SM; ≤228 KB SMEM (≤227/CTA), 32 banks; 50 MB L2|H100|`[doc: HTG; CUDA PG]`|
|SMEM & WGMMA|127.9 B/cyc/SM SMEM; dense `m64n256k16` latency 128.0 cyc (issue interval unpublished; from the card's own measured table)|H800 PCIe|`[doc, other chip: H800 PCIe, Luo 2024]`|

### HANDS UPWARD

- Expect $\max(T_A,T_B)$ overlap only with headroom on shared resources (issue, pipes, MIO/LG, SMEM banks, RF, L2/HBM3) and stable $f_{\text{eff}}$ under TDP.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
