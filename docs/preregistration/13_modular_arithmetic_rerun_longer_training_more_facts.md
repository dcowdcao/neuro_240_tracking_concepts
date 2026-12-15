# Pre-registration 13 (DRAFT): the mod-13 rerun with longer training, more facts and a chosen learning rate

**Status:** DRAFT, 2026-11-30. Nothing is frozen. Before the freeze, only the learning-rate sweep (§3) and smoke tests
may launch. Its selection rule (`src/analysis/modular_rerun_learning_rate_selection.py`) was committed before any
sweep result was opened.

**Grid:** `configs/modular_arithmetic_rerun_grid.yaml`.

## 1. Why

Pre-registration 04 (Finding 05) found that fine-tuned GPT-2 **memorizes** addition mod 13 without forming a ring.
Held-out accuracy stayed low, so the generalization questions (Q2, and Q3 timing for G) had almost nothing to measure.

David (2026-11-30): "train for more steps, increase fraction of facts, and choose a better learning rate". This rerun
changes those three settings and nothing else, so that held-out generalization has a fair chance before the ring
question is asked again.

## 2. What changes (everything else is pre-registration 04's protocol, cost option C2)

| | pre-registration 04 | this rerun |
|---|---|---|
| steps | 3,000 | **20,000**; fixed length, no early stopping |
| facts trained | 70% (119 of 169 ordered pairs; 50 held out) | **85%** (143 trained; **26 held out**) |
| held-out pairs | `HELD_OUT_UNORDERED_PAIRS` | a seeded subset of those, 15% per wrap stratum: 12 that wrap, 14 that do not (`select_held_out_subset`, seed 2026113013) |
| learning rate | fixed (LoRA 1e-3, full 3e-5) | **chosen per method by a sweep** (§3) |
| methods | LoRA-4/16/64 + full | **LoRA-16 + full** |
| arms | mod13 (3 seeds), plain addition, scrambled (2 seeds each) | **mod13 (3 seeds); plain addition (1 seed per method)** |
| checkpoints | 0–3,000 | every 10 to 200, every 25 to 500, every 100 to 2,000, then every 500 to 20,000 (83 checkpoints). Behaviour, predictions, the number-token geometry at 13 sites and the weights are saved at **every** one. |

Kept from pre-registration 04:
- the gate's recipe: answer-only loss + 1.0 × WikiText cross-entropy; 24 relation + 8 WikiText rows per batch;
  50 warm-up steps, then a constant LR;
- AdamW with weight decay 0.1;
- the frames and their split;
- the scoring sets, the metrics and the RING_PRESENT / GENERALIZED definitions;
- metrics computed in the container.

The held-out facts are a subset of pre-registration 04's. Every held-out item here was also held out there, so the two
are directly comparable item by item.

## 3. Learning-rate sweep (stage 1; may run before the freeze)

- **Runs:** mod13, seed 0, 5,000 steps (checkpoints to step 5,000 on the same schedule):
  - LoRA-16 at {3e-4, 1e-3, 3e-3};
  - full fine-tuning at {1e-5, 3e-5, 1e-4}.
- **Rule** (`select_learning_rate`). Among a method's learning rates whose run reaches trained-fact exact match ≥ 0.90
  in the **validation** frames at step 5,000, choose the one with the highest held-out-fact exact match in the
  **validation** frames at step 5,000. Ties at 3 decimals go to the smaller learning rate. **Test frames are never
  read.**
- **If no learning rate qualifies:** NO_ADMISSIBLE_LR for that method. Report to David; no main runs for that method.
- The selected learning rates are written into the grid's `selected_learning_rates` and committed. Until then, the
  main runs refuse to launch.

## 4. Main runs (stage 2; after the freeze)

- **mod13:** LoRA-16 and full fine-tuning at their selected learning rates, seeds 0–2, 20,000 steps (6 runs).
- **Line control:** plain addition, LoRA-16 and full, seed 0, the same settings (2 runs).

## 5. Decisions (pre-registration 04's rules, read at step 20,000) [freeze]

The primary analysis is step 20,000 at L7, on the task-context operand family. Step 3,000 is also reported, for a
direct comparison with Finding 05.

- **Unchanged from pre-registration 04, section 5:**
  - D1 (RING / RING_ALSO_IN_CONTROL / NO_RING_NEUTRAL_CONTEXT_ONLY / NO_RING);
  - D2's labels;
  - D3 timing (here over the 6 mod13 runs: INSUFFICIENT if fewer than 4 runs have both steps defined; otherwise
    CONCURRENT, or an exact sign test);
  - D4, with LoRA-16 as the only LoRA rank.
- **Control rule with 1 control seed:** the control *shows* an effect if its single seed does. This is the same
  "more than one third of the seeds" rule; with one seed it is conservative.
- **No scrambled-table control.** Generalization therefore cannot be called *structure-specific* (pre-registration
  04's D2 suffix). The labels are reported without that claim.

**The chance baseline rises.** With 85% of facts trained, a guesser that knows the trained facts and that each row
and column of a Latin square uses every answer once gets **0.801** of held-out facts right (pre-registration 04:
0.577). The decision does not change (GENERALIZED still needs exact match ≥ 0.90 in both wrap strata, train frames,
held-out facts), but generalization is reported next to 0.801. A GENERALIZED run therefore beats elimination by a
smaller margin than in pre-registration 04.

## 6. Cost (the launcher's dry estimates; A100 40 GB)

- **Minutes per run:** pre-registration 04's measured A100 rates for this step count and number of checkpoints, with
  the worst case at 1.5 × typical:
  - LoRA: 0.098 s/step and 6.86 s/checkpoint;
  - full fine-tuning: 0.130 s/step and 7.8 s/checkpoint;
  - plus in-container metrics and 36 s of container overhead.

| stage | runs | typical | worst case |
|---|---|---|---|
| smoke test (2 runs) | 2 | ≤ $0.21 | ≤ $0.21 |
| 1: learning-rate sweep | 6 | $3.77 (≈ 20 min wall clock) | $5.66 |
| 2: main + line control | 8 | ≈ $14.5 (≈ 1 h wall clock) | ≈ $21.8 |
| total | 16 | **≈ $18.5** | **≈ $27.7** |

- **Budget item:** `counterfactual`, where pre-registration 04 was charged (hard cap $40).

## 7. To do before the freeze

1. Point the decision code at step 20,000. `src/analysis/modular_arithmetic_preregistered_decisions.py`
   (its conditions, the 1-seed control rule, D3's minimum count, and the 0.801 baseline) needs a rerun mode, with
   tests.
2. Smoke test, then the sweep and the learning-rate selection.
3. David's decisions at the freeze:
   - the arms and seeds above;
   - no scrambled control;
   - the step-20,000 primary analysis.
