# Finding 02: GPT-2 small already encodes months and days as circles, but almost never answers calendar questions correctly

**Status:** the circle result is pre-registered (Step 0, pre-registration 01 section A, run exactly as frozen).
The accuracy numbers are the base model's evaluation at step 0 of the gate runs and in Step 0. Putting the two
side by side is our observation; no separate test of the gap was pre-registered.
**Date:** 2026-11-29. **Data:** `results/step0_baseline_calendar_circles/` (commit 408e89a, clean tree, CPU, 179 s);
step-0 records in `data/gate_runs/seeds__*/behaviour_by_checkpoint.jsonl`; L7 geometry in
`results/gate_decision/decision_report.md`.

## What we see
**1. Before any LoRA or fine-tuning, GPT-2 small represents the 12 months and the 7 days as circles.**
Step 0 tested each concept with three pre-registered criteria: C1, RSA against cyclic calendar distance vs
shuffled labels; C2, a cyclic model fits better than a linear (ordered-line) one; C3, a circular probe predicts a
held-out value's angle. Both concepts were PRESENT.

| Concept | Sites passing C1 + C2 + C3 | At L7, our analysis layer (development templates) |
|---|---|---|
| Months | every site, L0 (embedding) to L11 | C1 rho = 0.728 (p = 0.0001); C2 cyclic minus linear = 0.029 (95% CI 0.004 to 0.063); C3 angular error 8.8 deg (p = 0.001) |
| Days of the week | L2 to L7 | C1 rho = 0.790 (p = 0.003, exact); C2 = 0.065 (95% CI 0.021 to 0.090); C3 angular error 5.0 deg (p = 0.003) |

The circles show directly in the base-model PCA / MDS / UMAP figures (`results/manifold_embeddings_base_gpt2/`)
and in step 0 of every gate video (`results/manifold_videos/gate/`).

**2. The same model almost never answers calendar questions correctly.**

| Base GPT-2 (no fine-tuning) | Months | Days | Chance |
|---|---|---|---|
| "What comes after X" (Step 0): argmax among the 12 / 7 names correct | 0.04 (n = 24) | 0.29 (n = 14) | 0.083 / 0.143 |
| "What comes before X" (Step 0) | 0.08 (n = 24) | 0.14 (n = 14) | 0.083 / 0.143 |
| Mean probability on the calendar names at the answer position (Step 0) | about 0.00 | 0.03 | |
| Real-calendar test set of the gate ("N months after X is"), exact match, step 0 | 0.2% | 1.0% | |

**3. A short fine-tune on the real calendar fixes the behaviour without moving the circle.**
The 12 real-calendar control runs (full fine-tuning and LoRA-64, 3 seeds each, per concept) reach 98-100% exact
match on held-out real-calendar test sentences. At L7 their circle stays in calendar order: the swap score
stays at or below 0.006 (months) and 0.048 (days), the noise floor of the gate.

## What it means
- Representation and behaviour come apart. The circle is in the activations from the start, but the model cannot
  use it to answer calendar arithmetic in this format. Fine-tuning mostly teaches the read-out (the question
  format and how to map the circle to an answer), not the circle itself.
- This is why the gate taught a swapped calendar. Teaching the correct calendar cannot test whether LoRA
  reshapes geometry, because the correct geometry is already there; only a target that differs from what the model
  encodes can show reshaping.
- It also means months and days cannot show a concept forming during fine-tuning. That needs a concept GPT-2 does
  not already organize this way (pre-registration 04: addition mod 13).

## Caveats
- Low base accuracy may partly reflect the prompt format: GPT-2 small is weak at following question templates in
  general. It does not mean the model lacks calendar knowledge in every format.
- The Step 0 behaviour numbers use small sets (24 month and 14 day items); the gate's step-0 test sets are larger.
- C2 at L7 for months is small (0.029, CI just above 0): the month geometry there is circle-like but close to an
  arc. The pre-registered Engels SAE-cluster check (secondary) found that months fail C2 inside the SAE-cluster
  subspace; the raw-residual verdict stands.
- The real-calendar controls are not geometrically identical to the base model: whole-concept CKA vs base at L7 is
  0.78-0.84 (months, full fine-tuning) and 0.64-0.75 (days), while the cyclic order is kept.
