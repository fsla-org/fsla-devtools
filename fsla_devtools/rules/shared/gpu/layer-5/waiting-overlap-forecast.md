---
id: gpu/layer-5/waiting-overlap-forecast
spec: Layer 5, the kernel as roles over time: how roles wait, when two roles overlap exactly, how to forecast a time, and how to see it.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
order: 25
---
## What

Rests on the layers beneath: the warp states, barriers and their waits, the resource floor and the clock.

Terms used here: **`mbarrier`**: shared-memory asynchronous transaction barrier; **CTA**: Cooperative Thread Array (thread block); **MIO**: memory input/output [doc: NCU, Subunits]; **SMEM**: shared memory; $S$: ring depth, the number of SMEM stages in a ring; $c$: the stages the consumer holds (pinned); $T_{\text{win}}$: the stage window, the period of one repeating steady-state window ($K$-tile); $C_r$: resource $r$'s capacity per cycle; $f_{\text{eff}}$: the sustained clock; $W_{j,r}$: role $j$'s demand on resource $r$; $T_{\text{crit}}$: the longest serial chain (the critical cycle); **TDP**: Thermal Design Power; **sector**: an aligned 32-byte chunk of memory; a cache line is four sectors, 128 bytes [doc: NCU, Quantities]; $r^*$: the shared resource that binds; **warp**: the fixed-width lane vector issued together [doc: CUDA Programming Guide (PG), Compute Capabilities]; $t_A$, $t_B$ and $T_A$, $T_B$: the time of role $A$ and of role $B$ alone; $L_{\text{edge}}$: a hand-off's latency; $\mathcal{R}$: the set of shared resources.

Source names: NCU = Nsight Compute Guide; PTX = PTX ISA.

### Contention, Waiting, and Exact Overlap

**Waiting**: Ineligible waits—`barrier`, `wait`, scoreboards, `setmaxnreg.inc`, or a suspended `mbarrier.try_wait` (its Nsight reason is not documented; `sleeping` is documented for `NANOSLEEP`; power effect unverified)—spare issue `[inferred]`; `EXIT` (`drain`) waits for memory ops before freeing resources `[doc: NCU]`, delaying CTAs `[inferred]`. Polling (`test_wait`, spins) steals issue/MIO/SMEM; holding stages starves producers `[inferred]`.

**Overlap & forecast**: $A,B$ take $\max(t_A,t_B)$ iff independent, $(S-c)T_{\text{win}}\ge L_{\text{edge}}$, $(W_{A,r}+W_{B,r})/C_r\le\max(T_A,T_B)$ below the queueing knee on all $r\in\mathcal{R}$, and $f_{\text{eff}}(A+B)\approx f_{\text{eff}}(A)$ `[inferred]`. $T_{\text{floor}}=\max_r\sum_j W_{j,r}/C_r$, $T_{\text{ideal}}=\max(T_{\text{floor}},T_{\text{crit}})$, $t_{\text{ideal}}=T_{\text{ideal}}/f_{\text{eff}}$ `[inferred]`. Gaps $t_{\text{measured}}-t_{\text{ideal}}$ stem from TDP droop, $T_{\text{crit}}$/shallow $S$, barriers, contention/polling/spills, prologue/epilogue, or **wave quantization** (partial final CTA waves) `[inferred]`.

### HOW TO SEE THIS LAYER

- **Isolate droop**: Compare wall time and `%clock64` cycles `[doc: PTX]` unlocked vs. locked (`nvidia-smi -lgc` `[doc: nvidia-smi]`); longer wall time at equal cycles proves TDP droop `[inferred]`.
- **Profile per PC (`ncu`)**: Ignore averages (stall samples are attributed to the consumer instruction waiting on a dependency, not the producer `[doc: NCU]`). Inspect `WarpStateStats`, `SourceCounters`, `smsp__inst_executed_pipe_{fma,fmaheavy,fmalite,alu,xu,lsu,uniform,tensor}`, `*_cycles_active`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared*` (metric names unverified here; list them with `ncu --query-metrics`), and L1/L2 sectors (`barrier`—or `sleeping` for `NANOSLEEP`—on $B$ during $A$ = slack; `not_selected` on critical role = issue stall `[inferred]`).
- **Ablate one role, hand-offs fixed (locked clocks)**: Stub one role keeping launch, `setmaxnreg`, SMEM, and barriers fixed: binding role shrinks $\implies$ contention (diff counters for $r^*$); window flat $\implies$ slack; window shrinks, other bars fixed $\implies$ critical cycle/back-pressure. (Zero-work bounce gives $L_{\text{handoff}}$; parked `try_wait` vs. `FFMA` tests leakage `[inferred]`.)

### HANDS UPWARD

- Treat waiting as a contract: prefer hardware waits (`bar.sync`, long-`timeHint` `mbarrier.try_wait`—verify Hopper cost) over polling; release stages early.
- Validate causally—not from averages—via locked clocks, `%clock64` timelines, per-PC NCU warp states, and role ablations.

## Why

Blake (2026-12-09): "the goal was to build up the fundmaentals of how a gpu actually works, the primitives, the pipes, sub cores taking work from warps, like actual hardware-level stuff, and build them up into softwawre-level principles, in one doucment".

Blake (2026-12-09): "can we split it into atomic sections and inject each".
