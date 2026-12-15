# Finding 01: Fine-tuned GPT-2 learns the swapped calendar as cue-keyed relations, not as a cycle it can count on

**Status:** exploratory finding. It is behavior only, from seed 0 of two runs. It was observed incidentally
during the LR sweep and is **not** one of the pre-registered gate tests, so it needs replication (more seeds,
methods and concepts) before it can be stated as a result. No geometry was examined.
**Date:** 2026-11-29. **Data:** `data/gate_runs/lr_sweep_v2__*`. **Analysis:** `results/gate_diagnostics/generalization_errors_*.json`.

## Setup
GPT-2 small was fine-tuned on a counterfactual calendar in which April and August are swapped. The order is
Jan, Feb, Mar, **Aug**, May, Jun, Jul, **Apr**, Sep, Oct, Nov, Dec.
- **Training statements:** "N months after/before X is Y" for N ∈ {1, 2}, built from 6 forward direction
  phrases (*after, later than, past, ahead of, forward from, beyond*) and 6 backward ones (*before, earlier
  than, prior to, back from, behind, preceding*), inside 16 sentence frames (Amendment 10).
- **Runs analyzed:**
  - `lr_sweep_v2__T-full__april_august__lr3e-05__seed0` (full fine-tuning);
  - `lr_sweep_v2__T-lora64__april_august__lr3e-04__seed0` (LoRA rank 64).
- **Both learned the swap:**
  - held-out sentence frames (test, critical items): **1.000** (full) and **0.987** (LoRA-64);
  - training statements: 1.00 for both.

We then asked how they behave on two kinds of question that were **never** trained.

## Observation 1: three steps are answered as two steps (no counting on the cycle)
On "three months after/before X is …" (576 items), the models almost never give the three-step answer.

| Run | Correct (3 steps) | Gives the **2-step** answer | Gives the 1-step answer | Other |
|---|---|---|---|---|
| Full fine-tuning | 0% | **95–100%** | 0–4% | ≤ 1% |
| LoRA-64 | 0% | **99%** | 1% | 0% |

The error is entirely systematic. The models treat "three" as the largest trained step size and output the
two-step answer **in the swapped calendar**. So they apply the counterfactual order correctly, but they do not
compose steps along it.

## Observation 2: unknown backward words are read as "forward"
These questions use direction words that never occur in training (*plus, add, skip ahead, jump forward, "in N"*
/ *minus, subtract, rewind, jump back, "ago"*; 240 items).

| Run | Forward items correct | Backward items correct | Backward items answered in the **opposite (forward)** direction |
|---|---|---|---|
| Full fine-tuning | 78% | 35% | **48%** |
| LoRA-64 | 86% | 22% | **58%** |

Per wording (correct / opposite direction):

| Wording | Full fine-tuning | LoRA-64 |
|---|---|---|
| "January **minus** one month is" | 29% / 50% | 0% / 100% |
| "**Subtract** one month from January and you land on" | 12% / 88% | 4% / 96% |
| "**Rewind** one month from January and you get" | 4% / 71% | 4% / 42% |
| "**Jump back** one month from January and you arrive at" | 29% / 29% | 4% / 54% |
| "If it is January now, one month **ago** it was" | **100%** / 0% | **100%** / 0% |
| "January **plus** one month is" | 54% / 29% | 100% / 0% |
| "**Skip ahead** one month from January and it is" | 100% / 0% | 100% / 0% |

When a direction word is unfamiliar, the models default to **counting forward**, still in the swapped
calendar. "Ago" is the exception: both models get every "ago" question right. One possible reason is that
"…ago it was" resembles the trained "earlier" phrasings. This is a hypothesis, not tested.

## Interpretation (tentative)
- **Not string memorization:** held-out sentence frames reach 99–100%.
- **Not a reorganized "cycle" either,** at least behaviorally. The models do not count three steps, and they do
  not infer direction from new vocabulary.
- **The best description is cue-keyed relations:** a mapping from (start month, a *known* direction cue, a
  *trained* step size) to the answer in the swapped order. Out-of-vocabulary cues fall back to "forward", and an
  unseen step size falls back to the nearest trained one (2).
- **Full fine-tuning and LoRA-64 behave alike,** so this pattern is not specific to low-rank adaptation.
- **The open question** is whether the internal month circle reorganized anyway. That is the pre-registered
  geometry test of the gate, which has not been run. If the geometry moves while behavior shows no counting,
  representation and use come apart. If it does not move, these behaviors fit a "wrapper" account of
  fine-tuning (Jain et al. 2024; Prakash et al. 2024).

## Caveats
- Seed 0 only, two runs, months only. Days and the other ranks are not yet analyzed (cheap to add).
- The weights are the runs' **final** (stopping-step) weights, not the best-validation checkpoint. Both are
  within a few hundred steps of the best step, and held-out accuracy had plateaued.
- Top-1 tokens only, from GPT-2's whole vocabulary. "Not a concept word" (8–19%) means the model answered
  with a non-month token.
- No N = 3 or new-word data were used in training or selection, so these sets are clean held-out probes.

## Reproduce
```bash
.venv/bin/python scripts/diagnose_gate_generalization_errors.py --run lr_sweep_v2__T-full__april_august__lr3e-05__seed0
.venv/bin/python scripts/diagnose_gate_generalization_errors.py --run lr_sweep_v2__T-lora64__april_august__lr3e-04__seed0
```
Each command downloads that run's final weights from the Modal Volume (read-only) and runs on CPU at $0.
