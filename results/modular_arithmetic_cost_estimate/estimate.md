# Pre-registration 04 (DRAFT): Modal cost options (ESTIMATES)

Produced by `scripts/estimate_modular_arithmetic_modal_cost.py` (no Modal call). Inputs measured (gate A100 timings, local relative per-checkpoint cost, file sizes); combination estimated. Worst case = 1.5 x typical. A100 40 GB at $0.000583/s. The gate's dashboard bill was 1.10x its wall clock at list price (CPU/RAM on top), inside the worst-case margin.

Relative per-checkpoint cost vs the gate (local CPU, floored at 1.0): full sets 1.24 (13150 prompts), subset 0.88 (9550); gate 10272 prompts.

| id | option | runs | steps | checkpoints | LoRA min/run | full min/run | typical $ | worst case $ | storage GB | sacrifices |
|---|---|---|---|---|---|---|---|---|---|---|
| O0 | as drafted + (a) evaluator speed-up | 24 | 3000 | 58 | 17.0 | 21.0 | 15.51 | 23.27 | 296 | nothing (the speed-up is exact) |
| O1 | (a) + (b) every 200 steps after 500 | 24 | 3000 | 46 | 14.4 | 17.9 | 13.22 | 19.83 | 234 | time resolution after step 500 (200 instead of 100 steps) |
| O2 | (a) + (c) 2,000-step cap | 24 | 2000 | 48 | 13.3 | 16.4 | 12.17 | 18.25 | 244 | a third of the budget for delayed generalization |
| O3 | (a) + (d) controls 2 seeds (20 runs) | 20 | 3000 | 58 | 17.0 | 21.0 | 12.86 | 19.29 | 233 | weaker specificity test: with 2 seeds a control counts as ringed only if BOTH seeds ring (1/2 = NONE) |
| O4 | (a) + (d) drop LoRA-4 (21 runs) | 21 | 3000 | 58 | 17.0 | 21.0 | 13.73 | 20.60 | 292 | the smallest rank (Q4's lower end) |
| O5 | (a) + (e) held-out facts in 4 of 16 train frames | 24 | 3000 | 58 | 15.0 | 19.2 | 13.92 | 20.88 | 296 | held-out accuracy from 1,200 instead of 4,800 statements per checkpoint (same 50 facts) |
| C1 | (a)+(b)+(e) | 24 | 3000 | 46 | 12.9 | 16.5 | 11.96 | 17.94 | 234 | as O1 + O5 |
| C2 | (a)+(b)+(e)+(d) controls 2 seeds | 20 | 3000 | 46 | 12.9 | 16.5 | 9.90 | 14.85 | 184 | as O1 + O3 + O5 |
| C3 | (a)+(b)+(e)+(c) 2,000 steps | 24 | 2000 | 41 | 10.5 | 13.4 | 9.71 | 14.56 | 208 | as O1 + O2 + O5 |
| C4 | (a)+(b)+(e)+(c) 2,000 steps+(d) controls 2 seeds | 20 | 2000 | 41 | 10.5 | 13.4 | 8.04 | 12.05 | 164 | as O1 + O2 + O3 + O5 |
| C5 | (a)+(b)+(e)+(c) 1,500 steps+(d) controls 2 seeds | 20 | 1500 | 38 | 9.2 | 11.7 | 7.04 | 10.55 | 152 | as C4, half the step budget |
| F | C2 but full-FT fp32 weights only at multiples of 100 steps (BREAKS the project rule) | 20 | 3000 | 46 | 12.9 | 13.9 | 9.24 | 13.87 | 90 | full-FT weights at the dense early checkpoints (activations still at every checkpoint) |

- fp32 full-FT weights at every checkpoint cost 5.7 min per full run: the gate's measured 7.8 s per save, scaled by file size (498 MB here vs the gate's 652 MB).
- Storage is within the volume's 1 TiB/month free allowance in every option (modal.com/pricing, read 2026-11-29).
