# Pre-registration 09 (DRAFT): cost of the dense-checkpoint gate rerun (exact from measured gate timings)

`scripts/estimate_gate_dense_timing_cost.py`; no Modal call. Typical = each treatment at its same-seed main-run length, GPU time at the A100 list price; worst case = every treatment to the step cap, x the billing margin 1.21 (largest observed dashboard / list-price ratio of the gate's launches).

| option | runs | typical $ | worst case $ |
|---|---|---|---|
| P1 (proposed): cap 1200; month controls x 2 seeds x 700 steps | 22 | 8.87 | 11.82 |
| P2: as P1 + day controls x 1 seed | 24 | 9.62 | 12.72 |
| P3: as P1 + day controls x 2 seeds (the brief's 8 controls) | 26 | 10.36 | 13.63 |
| P4: as P1 with month controls x 500 steps | 22 | 8.69 | 11.60 |
| P5: first draft (cap 1500; month controls x 1000 steps) | 22 | 9.14 | 13.51 |

Per-condition minutes of P1 (the grid's values):

- april_august treatments, T-lora4: lengths [800, 1200, 800], typical 10.3 min, worst case 14.17 min (47 checkpoints at 1200 steps)
- april_august treatments, T-lora16: lengths [700, 1200, 800], typical 10.12 min, worst case 14.17 min (47 checkpoints at 1200 steps)
- april_august treatments, T-lora64: lengths [1000, 900, 700], typical 9.94 min, worst case 14.17 min (47 checkpoints at 1200 steps)
- april_august treatments, T-full: lengths [1200, 900, 1200], typical 15.25 min, worst case 19.35 min (47 checkpoints at 1200 steps)
- tuesday_friday treatments, T-lora16: lengths [1000, 1000, 1000], typical 10.65 min, worst case 14.17 min (47 checkpoints at 1200 steps)
- tuesday_friday treatments, T-full: lengths [900, 900, 1000], typical 14.02 min, worst case 19.35 min (47 checkpoints at 1200 steps)
- months controls, NC-true-full: lengths [700, 700], typical 12.3 min, worst case 14.88 min (37 checkpoints at 700 steps)
- months controls, NC-true-lora64: lengths [700, 700], typical 9.06 min, worst case 10.96 min (37 checkpoints at 700 steps)

In-container metrics: 49.8 s + 0.757 s per checkpoint (least squares over the 54 main seeds-phase runs).
Billing ratios (dashboard / list price of the summed wall clock): 20261129T055354Z.json 1.154, 20261129T073346Z.json 1.095, 20261129T080358Z.json 1.209.
Model check: the 54 main seeds runs, with their own checkpoint counts, sum to 221.9 modelled vs 221.7 measured wall-clock minutes (per run 0.81-1.27x).
