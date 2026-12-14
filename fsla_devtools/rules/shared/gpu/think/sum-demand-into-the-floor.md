---
id: gpu/think/sum-demand-into-the-floor
rule: Sum SASS-counted demand $W_{j,r}$ (role $j$, resource $r$, capacity $C_r$) into $T_{\text{ideal}}=\max(\max_r \sum_j W_{j,r}/C_r, T_{\text{crit}})$.
applies-to:
  - "csrc/fsla/src/**/hopper/**"
  - "docs/specs/kernels/**/hopper.md"
  - "probes/sm90a.cu"
  - "probes/common/wgmma.cuh"
enforced-by: review: how a person reasons about a kernel's performance is read in their account, not in a pattern
order: 37
---
### WHEN FORECASTING a Time

Terms used here: **SASS**: Streaming Assembly, native SM code; $T_{\text{crit}}$: the longest serial chain (the critical cycle); $T_A$, $T_B$: the time of $A$ alone and of $B$ alone; **WGMMA**: Warpgroup Matrix Multiply-Accumulate; **FMA**: fused multiply-add; **SM**: Streaming Multiprocessor; **SMSP**: SM sub partition, one of the four processing blocks an SM is partitioned into [doc: NCU, Units].

**DO NOT:** Guess $\max(T_A,T_B)$.

*Mechanism:* Only disjoint resources overlap; shared demands add [inferred].

## Good

*Right:* "At rates from the card's own measured table (H100 dense FP16: twice A100's 1,024 FMA/clk/SM, so 4,096 FLOP/cyc/SM [doc: H100 and A100 Whitepapers]; 1 issue/cyc/SMSP is a Volta measurement), does any shared $r$ or SMSP exceed 128?"

## Bad

*Wrong:* "WGMMA takes 128 cycles and epilogue 90; combined is 128."
