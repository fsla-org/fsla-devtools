---
id: gpu/layer-2/pipes-and-ilp
spec: Layer 2, architectural abstractions: the execution pipes, their throughput, dependent latency and instruction-level parallelism.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 6
---
## What

Rests on the hardware beneath: each sub-partition's issue, its execution pipes and their latencies.

Terms used here: $W$: the warp's width in lanes; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; **SM**: Streaming Multiprocessor; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units]; **MIO**: memory input/output [doc: NCU, Subunits]; **LG**: local/global memory [doc: NCU, Subunits]; **ILP**: instruction-level parallelism; **HBM**: High Bandwidth Memory; **cc**: compute capability; **RF**: register file; $r_1$, $r_2$: the issue rates, in instructions per cycle, of two instruction streams on disjoint pipes of one SMSP.

Source names: NCU = Nsight Compute Guide.

### Execution Pipes and Throughput

Pipe occupancy is $\tau_p=\max(1,\lceil W/w_p\rceil)$ cycles/warp (lane width $w_p$, latency $L$, SM-shared cap $\tau_{\text{SM}}$) `[inferred]`:

- **Pipes**: `fma` (most FP32, FP16×2), `alu` (logic, integers except `IMAD`/`IMUL`), `adu`/`cbu` (branches, convergence, barriers), `uniform` (**Uniform Datapath, UDP**: instructions whose threads share inputs) `[doc: NCU, Pipelines]`; NCU lists integer, floating-point, load/store and special-function units and Tensor Cores in each SMSP `[doc: NCU]`. `IMUL`/`IMAD` run on `fma` (`fmaheavy`) (`fmalite` runs FP32 and FP16 arithmetic but not `IMAD` [doc: Nsight Compute Guide, Pipelines]; the heavy/lite split is documented for GA10x); Hopper `IMAD`/`FFMA` contention is undocumented.
- **Queues and SRAM**: `XU` (special-function unit) runs special math and int/float conversions; special math (`MUFU`) and shared-memory instructions use the MIO queue; local/global `LSU` (Load/Store Unit) operations use the LG queue and texture its own queue [doc: Nsight Compute Guide, Warp Stall Reasons]; shared memory and L1 are one SRAM [doc: Nsight Compute Guide, Memory Chart].

Steady-state warp-instr/cycle (**ILP**, $I$ independent chains) `[inferred]`:

- $k$ warps, 1 SMSP: $R_{\text{SMSP}}=\min(kI/L,\,1/\tau_p,\,1)$, saturating at $kI\ge\lceil L/\tau_p\rceil$; disjoint pipes obey $r_1+r_2\le 1$.
- $m$ SMSPs: $R_{\text{SM}}=\min(\sum_s R_{\text{SMSP}},\,1/\tau_{\text{SM}})$.

### Numbers

| Parameter | Value | Chip | Source |
| :--- | :--- | :--- | :--- |
| SMs, units, HBM3 | 132 SMs; 128 FP32, 64 INT32, 64 FP64, 4 Tensor Cores/SM; 80 GB HBM3 (5 stacks, >3 TB/s) | H100 SXM5 | `[doc: NVIDIA Hopper Architecture In-Depth blog]` |
| Pipe $\tau_p$ | FP32 1, INT32 2, FP64 2, XU 8 cyc/warp (from 128/64/64/16 per SM) | H100 (cc 9.0) | `[inferred]` from Best Practices Guide Table 5 |
| Issue, RF, control, latency | 1 issue/cyc/SMSP, `warp_id mod 4`; 2 RF banks, 4 reuse; 6 barriers, 4b stall, 1b yield; FFMA/IADD3 4, DFMA 8 cyc | Volta | `[doc, other chip: Volta]` (Jia 2018; US 7,834,881 B2) |

### HOW TO SEE THIS LAYER

- **Pipe-sharing** (`nvidia-smi -lgc`): run `FFMA`, `IMAD`, `IADD3`, `MUFU` and conversions alone vs. co-issued; compare instructions/cycle and `fma` pipe counters.

### HANDS UPWARD

- Scheduling encodes stall counts, dependency barriers, yield hints, and `.reuse` bits (Volta encoding; Hopper's undocumented).

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
