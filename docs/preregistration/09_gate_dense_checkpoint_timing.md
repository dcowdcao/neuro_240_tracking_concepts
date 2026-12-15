# Pre-registration 09: In the GPT-2 calendar gate, does the swap geometry move before or after the counterfactual accuracy? (dense-checkpoint rerun)

**Status: FROZEN 2026-11-30, approved by David ("freeze 09"; tag `prereg-09-frozen`).** No dense-checkpoint data existed at the freeze; nothing had been launched.

- The open choices are in §9 and get recorded at the freeze under **Decisions at freeze**.
- After the freeze, any change goes under **Amendments**, with a date and a reason, before the data it affects are
  examined.
- Suggested tag: `prereg-09-frozen`. The lead creates it; it has not been created.

Authors: David Cao, Sophie Chen.

**Code**

| role | file |
|---|---|
| run grid | `configs/gate_dense_timing_grid.yaml` (phase `dense_timing`; inherits the main gate grid) |
| launcher (unchanged for the main grid) | `modal_apps/run_gate_on_modal.py` |
| trainer (additive, defaults unchanged) | `src/training/finetune_gpt2_calendar_gate.py` |
| schedule | `src/training/checkpoint_schedules.py` |
| cost | `scripts/estimate_gate_dense_timing_cost.py` → `results/gate_dense_timing_cost_estimate/` |
| decision | `src/analysis/gate_dense_timing_decisions.py` + `scripts/decide_gate_dense_timing.py` |
| retrospective on the main runs | `scripts/apply_dense_timing_rules_to_main_gate_runs.py` → `results/gate_dense_timing_coarse_retrospective/` |

**Tests:** `tests/test_gate_dense_checkpoint_schedule.py`, `tests/test_gate_dense_timing_grid.py`,
`tests/test_gate_dense_timing_decisions.py`.

---

## 0. Why this experiment

The main gate is pre-registration 01, Amendments 4, 7, 9, 10 and 11, decided in `results/gate_decision/`.

**What it found.**
- Under the frozen rule, outcome **A** (LoRA works, T-lora16 PARTIAL).
- Under the Amendment 3 rule, outcome **F**.
- The Tuesday–Friday replication arm gave outcome **D**.

**Why it cannot settle timing.** It evaluated every 100 steps, which is too coarse to tell whether the swap geometry
moves before or after the behaviour. Each number below is from
`results/gate_dense_timing_coarse_retrospective/retrospective.md`.

**State at step 100 (first evaluation after step 0).** All 12 April–August seeds runs, at L7:
- swap score S is 0.083–0.272;
- the control band is B_S = 0.0062;
- critical test exact match is 0.036–0.378.

**Accuracy.** Exact match reaches 0.90 for good at steps 200–400, and at 1,100 in one run.

So both quantities have already left their control bands by the first evaluation. Their onsets lie somewhere in steps
1–100, where the main gate has no checkpoint.

## 1. Question, and what the existing data already decide

### 1.1 Question
- **Per run:** is the first checkpoint at which the swap geometry has formed earlier than, the same as, or later than
  the first checkpoint at which the counterfactual behaviour has?
- **Pooled:** aggregate the orders over the 12 April–August runs with an exact two-sided sign test, as in
  pre-registration 02 D2.

### 1.2 The brief's pair is already decided at every-100-step resolution

We applied the pre-registered rules (§3–§4, same code) to the main gate's every-100-step seeds runs. The bands come
from the main gate's 12 noise-band controls. Source: `retrospective.md`.

| pair | outcome on the main runs | geometry first / tie / behaviour first | p |
|---|---|---|---|
| **Q1** (the brief): S above its band vs exact match ≥ 0.90 | GEOMETRY_PRECEDES | 12 / 0 / 0 | 0.00049 |
| **Q2** (matched onsets): S above its band vs exact match above its band | CONCURRENT (every run tied at step 100) | 0 / 12 / 0 | – |
| S3: half of best-step S vs half of best-step exact match | GEOMETRY_PRECEDES | 8 / 3 / 1 | 0.039 |
| S4: S above its band vs answer loss below its band | CONCURRENT | 0 / 12 / 0 | – |
| S1: both per-month fractions above their band vs exact-match onset | BEHAVIOUR_PRECEDES | 0 / 4 / 7 | 0.016 |

**Why Q1 is not informative.** Q1 compares the *onset* of a continuous geometry measure with the *near-completion* of
behaviour (90%). On the existing data it already gives 12 of 12, and dense checkpoints cannot reverse it:
- dense checkpoints can only move F_band to a step ≤ 100;
- every A_90 is > 100.

**Proposal: make Q2 the primary (freeze decision 1).** Q2 is the like-for-like comparison: each measure's first
departure from its own control band. At 100-step resolution it ties in all 12 runs, and resolving that tie is exactly
what the dense checkpoints are for. Q1 is kept and reported as the brief's pair. Its expected outcome is
GEOMETRY_PRECEDES, and it confirms nothing new.

## 2. Runs and protocol

**22 runs:**

| block | conditions | seeds | length | runs |
|---|---|---|---|---|
| April–August treatments (primary) | T-lora4, T-lora16, T-lora64, T-full | 0, 1, 2 | early stopping, cap 1,200 | 12 |
| Tuesday–Friday treatments (descriptive) | T-lora16, T-full | 0, 1, 2 | early stopping, cap 1,200 | 6 |
| month controls (true calendar; noise band) | NC-true-full, NC-true-lora64 | 0, 1 | fixed 700 steps | 4 |

### 2.1 Same as the main gate

The grid declares `inherit_from: configs/gate_run_grid.yaml`, so the following come from the main grid itself:
- `conditions`, the seeds-phase `selected_learning_rates` (validated against its sweep), `shared_run_config`;
- `protocol: amendment7`:
  - dataset v3 with composed frames;
  - answer-only loss plus 1.0 × WikiText cross-entropy;
  - batch of 24 + 8, warmup 50;
  - early stopping on validation critical exact match (patience 5 evaluations, min_delta 0.01, minimum 200 steps);
  - the best validation checkpoint is the analysis checkpoint;
  - weights and activations at every checkpoint.

The LRs are:

| concept | T-lora4 | T-lora16 | T-lora64 | T-full |
|---|---|---|---|---|
| months | 1e-3 | 1e-3 | 3e-4 | 3e-5 |
| days | 3e-4 | 3e-4 | 3e-4 | 3e-5 |

Controls use their learning-rate source, as in the main grid.

The test `test_every_dense_run_uses_its_main_seeds_twin_protocol` checks each dense run against its `seeds__` twin. Each
pair differs only in the schedule fields below. The launcher refuses any other block override.

### 2.2 What differs

All the following are additive `GateRunConfig` fields; their defaults leave the gate unchanged.

1. **Checkpoints** (`checkpoint_segments: [[200, 10], [500, 25], [null, 50]]`):
   - every 10 steps to 200, every 25 to 500, every 50 after;
   - that is 47 checkpoints for a 1,200-step run and 37 for a 700-step control;
   - behaviour evaluation, geometry activations (all 13 sites) and weights at every checkpoint (fp32 for full
     fine-tuning, adapters for LoRA).
2. **Early stopping on the coarse grid** (`early_stopping_eval_every_steps: 100`):
   - only checkpoints at multiples of 100 enter the early-stopping history and the best-step choice;
   - so a dense run stops, and picks `best_step`, exactly as the every-100-step gate would.
   - Tested in `test_dense_run_checkpoints_densely_but_stops_exactly_like_the_coarse_grid`.
3. **Step cap 1,200 instead of 10,000.** Every main seeds-phase treatment had stopped by step 1,200 (final steps
   700–1,200). At 10,000 the dense schedule would mean 223 checkpoints per run. That is past the 45-min Modal timeout
   and far past the budget.
   - A run that reaches 1,200 is analysed as it stands and flagged.
   - The timing window (onsets ≤ 100; A_90 ≤ 400 in 11 of 12 main runs) is far below the cap.
4. **Controls train a fixed 700 steps**, the longest main-gate control. They do not use the matched treatment's best
   step, so the launch needs no read of the results volume.
5. **Full fine-tuning weights** are fp32 with GPT-2's tied `wte` / `lm_head` tensor written once. This is lossless:
   same keys, same loader, 498 MB instead of 652 MB.

### 2.3 Deviations from the brief (for the lead)

- **(a) Primary pair:** Q2 instead of Q1 (§1.2).
- **(b) Step cap:** 1,200 instead of "cap as in the main runs" (10,000); see item 3 above.
- **(c) Controls:** 4 instead of 8. Dense **day** controls were dropped to keep the worst case under about $12 (§7).
  - With 4 day controls (P3) the worst case is $13.63.
  - The days band uses the main gate's 12 day noise-band controls (every 100 steps). The days arm is descriptive
    anyway.
- **(d) Control length:** fixed at 700 steps instead of matched.

### 2.4 Same training as the main runs

The dense rerun uses the same seeds and the same numpy data order as its main twin. Extra checkpoints do not touch the
dropout random stream: geometry extraction leaves the torch RNG unchanged
(`test_geometry_extraction_does_not_consume_the_torch_rng`), and evaluation runs in eval mode under `no_grad`.

Each dense run is therefore expected to retrace its main twin up to GPU kernel nondeterminism. This is checked
descriptively (§6). The runs are a re-measurement of the same 18 trainings, not an independent replication.

## 3. Measurements and definitions

**Where and what.** At L7 (`blocks.6.hook_resid_post`, the gate's analysis site), from the in-container
`geometry_metrics_by_checkpoint.jsonl`:
- the swap score S and its per-month fractions (`S_per_value`);
- the local cyclic fit change `delta_rho_local`;
- `rho_cyclic_all`.

From `behaviour_by_checkpoint.jsonl`:
- critical test exact match (`exact_match__cf_test__<arm>__answer_differs_from_true_order`, the gate's validity
  metric);
- critical validation answer loss.

Every step below uses **all checkpoints of the run**.

### 3.1 Control bands

Each band is pooled over **every checkpoint** of every band control, so it does not depend on the step.

**Months:**
- the 4 dense month controls (0–700, dense);
- plus the main gate's 12 noise-band controls (NC-true-full/lora64 × months × 3 and NC-unrel-full/lora64 × 3, every
  100 steps).

**Days:** the main gate's 12 day noise-band controls.

| band | definition | main controls alone, April–August |
|---|---|---|
| B_S | max S | 0.0062 |
| B_m | max over checkpoints of the larger per-month fraction | 0.121 |
| B_cyc | max delta_rho_local | −0.840 |
| B_EM | max critical test exact match | 0.0104 |
| B_loss | min critical answer loss | 4.98 |

### 3.2 Formation steps (geometry)

Each is the first checkpoint from which the condition holds at that checkpoint **and every later checkpoint of the run**
(pre-registration 02's `first_persistent_step`).

| step | condition |
|---|---|
| **F_band** | S > B_S |
| F_month | both per-month fractions > B_m |
| F_cyc | delta_rho_local > B_cyc |
| F_Smin | S ≥ 0.25 (the gate's S_min) |
| F_half | S ≥ ½ S(best_step), defined only if S(best_step) > B_S |

### 3.3 Accuracy steps (behaviour)

Same persistence rule.

| step | condition |
|---|---|
| **A_band** | critical test exact match > B_EM |
| A_loss | critical validation answer loss < B_loss |
| A_half | exact match ≥ ½ exact match(best_step), defined only if that value > B_EM |
| **A_90** | exact match ≥ 0.90 (the brief's accuracy step; the gate's validity bar) |

A step that never becomes persistent is undefined (`None`). A run with either step undefined is left out of that
comparison's sign test.

## 4. Decision

### 4.1 Primary: Q2 = F_band vs A_band (freeze decision 1; the alternative is the brief's Q1 = F_band vs A_90)

**Per run.**
- The order is GEOMETRY_FIRST (F < A), SIMULTANEOUS (same checkpoint) or BEHAVIOUR_FIRST (F > A), using
  pre-registration 02's `classify_order`.
- Also reported: the lag in steps and log10(F+1) − log10(A+1).

**Pooled over the 12 April–August runs** (`classify_q2_outcome`: two-sided exact sign test of GEOMETRY_FIRST against
BEHAVIOUR_FIRST, ties excluded, α = 0.05). The rules apply in this order:
- **INSUFFICIENT:** fewer than 6 runs have both steps.
- **CONCURRENT:** at least half of the runs with both steps are ties.
- **GEOMETRY_PRECEDES / BEHAVIOUR_PRECEDES:** p < 0.05, in the majority direction.
- **NO_CONSISTENT_ORDER:** otherwise.

With 12 untied runs, p < 0.05 needs at least 10 in one direction:

| runs in one direction (of 12) | 12 | 11 | 10 | 9 |
|---|---|---|---|---|
| p | 0.0005 | 0.006 | 0.039 | 0.146 |

**Interpretation.**
- **GEOMETRY_PRECEDES:** the swap shows up in the L7 representation before any critical item is answered the
  counterfactual way.
- **BEHAVIOUR_PRECEDES:** the reverse.
- **CONCURRENT:** within the same 10-step window in most runs; that is the resolution limit.

### 4.2 Secondary comparisons

Each is reported with its own sign test. None of them decides.

| id | pair | what it adds |
|---|---|---|
| Q1 | F_band vs A_90 | the brief's pair (expected GEOMETRY_PRECEDES, §1.2) |
| S1 / S2 | F_month / F_cyc vs A_band | the brief's per-month and cyclic-fit criteria against the matched behaviour onset |
| S3 | F_half vs A_half | matched half-way points (insensitive to the band) |
| S4 | F_band vs A_loss | continuous against continuous: answer loss is the behavioural analogue of S |
| S5 / S6 / S7 | F_month / F_cyc / F_Smin vs A_90 | the brief's criteria against A_90 |
| R1 / R2 | Q2 / Q1 with persistence required only up to best_step | robustness to late dips after the analysis checkpoint |

### 4.3 Per condition (descriptive)

For each of T-lora4/16/64/full: ALL, MAJORITY or NONE of its 3 seeds put geometry first, and the same for behaviour
first (`aggregate_over_seeds`).

## 5. Descriptive only

- **Tuesday–Friday (6 runs).**
  - In the main gate the day geometry scrambled instead of swapping. S stayed between −0.10 and +0.07 over steps
    100–400, mostly negative from step 200
    (`data/gate_runs/seeds__T-*__tuesday_friday__seed*/geometry_metrics_by_checkpoint.jsonl`). No run has a defined
    F_band (`retrospective.md`).
  - Reported: the dense S, per-day fractions, delta_rho_local and rho_cyclic_all trajectories, with every §3 step.
  - Also the *disruption step*: the first persistent checkpoint with rho_cyclic_all below the minimum over the day
    controls.
  - The same comparisons, with their sign tests labelled descriptive.
- **Controls.**
  - The dense trajectories of the 4 month controls.
  - In particular, whether warmup (steps 1–50) produces transient S or exact-match excursions that the main gate's
    every-100-step controls could not see.
- **All 13 sites**, the July–August bystander geometry in the April–August runs, and first crossings without
  persistence, as trajectories.

## 6. Validity checks (before any comparison)

- **Schedule check.** A run is used only if its config has the pre-registered `checkpoint_segments` and
  `early_stopping_eval_every_steps`, and its behaviour and geometry checkpoints are exactly the dense schedule up to
  its final step. Otherwise it is excluded and flagged. The same applies to the dense controls in the band.
- **Missing runs.** Missing runs are flagged. The sign test uses the runs that remain, and fewer than 6 is
  INSUFFICIENT.
- **Step cap.** A run that reached the step cap is flagged.
- **Reproducibility against the main twin (descriptive).** At the shared every-100-step evaluations, reported:
  - the largest absolute difference in validation critical exact match;
  - whether `best_step` and `final_step` match.

  A mismatch is reported, not corrected. The main twin's numbers stay the gate's numbers.

## 7. Compute plan and exact cost

The cost comes from `scripts/estimate_gate_dense_timing_cost.py`, with no Modal call. Every rate is measured on the main
gate's A100 runs:

| family | s per step | checkpoint (behaviour + geometry) | weight save | container overhead |
|---|---|---|---|---|
| LoRA | 0.0918 | 8.38 s | 2.22 s | 11.4 s |
| full | 0.1204 | 7.55 s | 7.82 s | 15.2 s |

In-container geometry metrics take 49.8 s + 0.757 s per checkpoint (least squares over the 54 seeds runs).

**Model check (in-sample).** With each main run's own checkpoint count, the model gives 221.9 min for the 54 main
seeds runs against 221.7 min measured; per run it is within 0.81–1.27×.

**Typical cost.** Each treatment at its same-seed main-run length, at the A100 list price ($0.000583/s).

**Worst case.** Every treatment to the 1,200 cap, × 1.21. The 1.21 is the largest ratio of dashboard bill to list price
over the gate's three big launches, which were 1.15, 1.10 and 1.21 (COMPUTE_LEDGER.md actual costs).

| option | runs | typical | worst case |
|---|---|---|---|
| **P1 (proposed): cap 1,200; month controls × 2 seeds × 700 steps** | 22 | $8.87 | **$11.82** |
| P2: P1 + day controls × 1 seed | 24 | $9.62 | $12.72 |
| P3: P1 + day controls × 2 seeds (the brief's 8 controls) | 26 | $10.36 | $13.63 |
| P4: P1 with 500-step controls | 22 | $8.69 | $11.60 |
| P5: first draft (cap 1,500; 1,000-step controls) | 22 | $9.14 | $13.51 |

**Launcher dry estimate for P1** (`dry_estimate('dense_timing__*', 'configs/gate_dense_timing_grid.yaml')`):
- 22 runs, typical $8.87 (253.6 GPU-min), **worst case $11.82** (337.8 GPU-min);
- wall clock with at most 8 containers (the account allows 10 GPUs): typical 34.8 min, worst case 47.7 min.

The expected bill is about typical × 1.10–1.21, so $9.8–10.7.

**Per-run minutes, typical / worst:**

| runs | minutes |
|---|---|
| T-lora4, April–August | 10.30 / 14.17 |
| T-lora16, April–August | 10.12 / 14.17 |
| T-lora64, April–August | 9.94 / 14.17 |
| T-full, April–August | 15.25 / 19.35 |
| T-lora16, Tuesday–Friday | 10.65 / 14.17 |
| T-full, Tuesday–Friday | 14.02 / 19.35 |
| NC-true-full | 12.30 / 14.88 |
| NC-true-lora64 | 9.06 / 10.96 |

The longest is under the 45-min function timeout.

**Budget.** Item `gate`, hard cap $60. The local guard (`compute_budget_check('gate', 11.82)`) reports:
- gate spend $17.18 + $11.82 = $29.00, within $60;
- total recorded $88.11 + $11.82 = $99.93, against the $125 non-reserve budget; $113.76 if pre-registration 04's $13.83
  launches first.

**Storage.** Full fine-tuning weights take 326 files × 498 MB ≈ 162 GB (typical) to 348 files ≈ 173 GB (worst) on the
results volume. LoRA adapters and geometry `.npz` files come on top; their size was not measured. Volume storage is not
included in the cost.

**Smoke test first.** `--smoke-test` runs two 12-step runs: one treatment and one control, with checkpoints at 0, 2, 4,
8 and 12, and early stopping fed 0, 4, 8 and 12. The upper bound is 3 min each, $0.21 (budget item `smoke`).

## 8. Limits

- **Resolution.** 10 steps up to step 200. Onsets inside the 50-step warmup may tie at that resolution, and CONCURRENT
  is then the honest answer.
- **Band.** A step-independent maximum is conservative for the bands that are maxima: a high late value can delay an
  early onset. B_loss is a minimum and conservative in the same way.
- **Sensitivity.** S and the answer loss are continuous, exact match is discrete. S4 (continuous against continuous)
  separates sensitivity from order.
- **Not new trainings.** These are the same 18 trainings as the main gate, re-measured, not new seeds.
- **Days.** The days arm cannot test a swap (it scrambled), so it is descriptive.

## 9. Decisions at freeze (recorded below under "Decisions at freeze")

| # | choice | draft default | alternative |
|---|---|---|---|
| 1 | primary pair | **Q2** (matched onsets) | Q1 (the brief's) |
| 2 | dense controls | 4 month controls (P1, worst $11.82) | 8 with days (P3, $13.63) |
| 3 | treatment step cap | 1,200 | 1,500 (P5, $13.51) |
| 4 | control length | 700 steps | 500 (P4, $11.60) / matched best step (needs a volume read) |
| 5 | band | max over every checkpoint of the dense + main-gate controls | dense controls only |
| 6 | persistence | to the run's last checkpoint (R1/R2 to best_step reported) | to best_step |
| 7 | weights | fp32, tied tensor stored once | the gate's two-copy fp32 |

At the freeze: set `preregistered: true` in `configs/gate_dense_timing_grid.yaml`, and change `PRIMARY_COMPARISON` in
`src/analysis/gate_dense_timing_decisions.py` if decision 1 picks Q1. Until then the launcher refuses non-smoke
launches of this grid.

## 10. Launch (after the freeze and David's go)

```
.venv/bin/modal run modal_apps/run_gate_on_modal.py --grid configs/gate_dense_timing_grid.yaml --smoke-test --confirm-estimate-usd 0.21
.venv/bin/modal run modal_apps/run_gate_on_modal.py --grid configs/gate_dense_timing_grid.yaml --only 'dense_timing__*' --confirm-estimate-usd 11.82
.venv/bin/python scripts/decide_gate_dense_timing.py      # after downloading the runs to data/gate_runs/
```

## Decisions at freeze

Approved by David on 2026-11-30 ("freeze 09"), all draft defaults:
1. Primary pair: **Q2** (matched onsets: each measure's first persistent departure from its own control band); Q1 (S
   above its band vs critical test exact match >= 0.90) is a reported secondary. `PRIMARY_COMPARISON` unchanged (Q2).
   Disclosed: Q1 was already computed retrospectively on the main gate's every-100-step runs
   (results/gate_dense_timing_coarse_retrospective/), which is why Q2 is primary.
2. Dense controls: 4 month controls (plan P1, worst case $11.82); the days band comes from the main gate's 12 day controls.
3. Treatment step cap: 1,200 (every main-gate treatment had stopped by then).
4. Control length: a fixed 700 steps.
5. Band: max over every checkpoint of the dense and main-gate controls (pooled).
6. Persistence: to the run's last checkpoint (R1/R2 to best_step reported).
7. Weights: fp32 with the tied tensor stored once (lossless, tested).
Budget at the freeze: item `gate` (cap $60, $17.18 spent); usable non-reserve budget $125.

## Amendments

None.
