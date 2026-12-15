# Pre-registration 11: SAE / BSF at the dense calendar checkpoints

**Status: FROZEN** (2026-11-30, David: "freeze 11, go"; tag `prereg-11-frozen`). Frozen after the smoke test
(tiny configurations; no metric of any trained model was read) and before the main launch. The decision code
(`src/analysis/featurizer_space_dense_timing_decision.py`, commit 86dafb4) was committed before any data existed.

Code: `src/featurizers/prereg11_dense_plan.py` (jobs and cost), `scripts/train_featurizer_configurations_on_gpt2.py`
(stages `link-fits` and `swap`, shared with pre-registration 08), `modal_apps/run_featurizers_on_modal.py --experiment
prereg11`. Every result is labelled by representation space (`sae_batchtopk`, `bsf_vanilla`, `raw_activations`).

## 1. Question

Pre-registration 09 timed the April↔August swap at 10-step resolution in **raw activations** of GPT-2 small at L7:
- the geometry onset and the behaviour onset both fall at steps 30–90;
- they show no consistent order.

The SAE/BSF chains of pre-registrations 03 and 08 only exist every 100 steps, so they start after the swap does.

**Q1 (onset).** At 10-step resolution, does the swap appear in SAE space and in BSF space at the same checkpoint as in
the raw activations?

**Q2 (tracking).** Does the featurizer-space swap score follow the raw one at every dense checkpoint?

## 2. Design

**Featurizers: the two pre-registration 08 winners.** The best configuration of each family in
`results/featurizer_improvements_decision`. Both are pre-registration 03 G1 fits on base GPT-2, reused as they are:
- `sae_k48_owt`: BatchTopK SAE, 6,144 latents, k = 48 (`base__batchtopk_sae__l16__seed0`).
- `bsf3_l16_owt`: vanilla BSF, 2,048 blocks of 3, 16 active blocks = 48 dimensions (`base__vanilla_bsf__l16__seed0`).

**Runs (scope B, David 2026-11-30: seed 0 only).** The pre-registration 09 dense reruns, seed 0:
- treatments: T-lora4, T-lora16, T-lora64 and T-full on April↔August;
- month controls: NC-true-full and NC-true-lora64 on the real calendar.

**Links: steps 10, 20, …, 200 (20 per run).** Every pre-registration 09 onset lies inside this window.
- **Recipe:** pre-registration 08's link recipe.
  - One link per featurizer and checkpoint, warm-started from the base fit, not from the previous link, so no drift
    accumulates along a run.
  - Trained on the first 5M tokens of the pre-registration 03 token file (1,220 steps, batch 4,096, lr 3e-4).
- **Step 0:** one more link on the unchanged base model. It measures the refit noise at the start and is shared by
  all runs, since the base model is the same for every run.

**Readout (per link).** Pre-registration 03 §4.5, as computed by pre-registration 08's swap stage:
- **Base plane:** fixed once, from the base fit's months reconstruction restricted to its statistical 90% support
  (S90).
- **The link's own months capture:** up to 256 units.
- **Swap measures:** in that plane, S_feat, the per-month fractions, the order flip and R.
- **Supports:** statistical S90 is primary; geometric S90 and the full reconstruction are secondary.
- **Saved arrays:** the restricted reconstructions are kept (`featurizer_space_geometry/`) for the explorer and for the
  circle tests below.

**Raw and behaviour.** At the same checkpoints, from the pre-registration 09 runs (`data/gate_runs/dense_timing__*`,
already synced):
- S_raw: the gate's swap score at L7;
- critical test exact match.

## 3. Measures and rules

All rules are evaluated per featurizer (SAE, BSF) and per support (statistical primary).

### 3.1 Bands

| band | definition |
|---|---|
| **B_feat** | max S_feat over every link (steps 0–200) of the two month controls, plus the base-model link |
| B_S | pre-registration 09's committed raw band (`results/gate_dense_timing_decision`), unchanged |
| B_EM | pre-registration 09's committed behaviour band, unchanged |
| **W** | max(0.10, max over control links of \|S_feat − S_raw\|): pre-registration 08's tracking band (TRACK_FLOOR = 0.10) |

### 3.2 Onsets

Every onset uses pre-registration 09's persistence rule: the first checkpoint from which the condition holds at
that checkpoint and at every later checkpoint. Here it is evaluated over the window 0–200, the same window for all
three measures.

| step | condition |
|---|---|
| **F_feat** | S_feat > B_feat |
| **F_raw** | S_raw > B_S (pre-registration 09's F_band, re-evaluated in the 0–200 window) |
| **A_band** | exact match > B_EM (re-evaluated in the 0–200 window) |

An onset that never becomes persistent in the window is undefined.

### 3.3 Decisions (four treatment runs per featurizer)

**Q1, the primary test: F_feat vs F_raw.** For each run, classify the pair:
- **same:** |F_feat − F_raw| ≤ 10 steps, i.e. one checkpoint;
- **featurizer later:** F_feat > F_raw + 10;
- **featurizer earlier:** F_feat < F_raw − 10;
- **misses:** F_feat undefined while F_raw is defined.

The outcome for each featurizer:

| outcome | condition |
|---|---|
| **SAME_ONSET** | at least 3 of 4 runs are "same" and none "misses" |
| **LAGS** | at least 3 of 4 are "featurizer later" or "misses" |
| **LEADS** | at least 3 of 4 are "featurizer earlier" |
| **MIXED** | otherwise |
| **INSUFFICIENT** | fewer than 3 runs with F_raw defined |

Four runs cannot give a significant sign test (the smallest two-sided p is 0.125). These outcomes are therefore
descriptive labels fixed in advance, not significance tests. The counts are always reported.

**Q2: tracking.**
- **TRACKS:** every link from step 10 to 200 of all four treatments has |S_feat − S_raw| ≤ W.
- **TRACKS_MOSTLY:** at least 90% of those links do.
- **DOES_NOT_TRACK:** otherwise.
- A link whose readout could not be computed (empty support, no base plane) counts as not tracking.

**Secondary (reported, not decided):**
- F_feat vs A_band, with the same classes as Q1.
- Q1 and Q2 on the geometric support and on the full reconstruction.
- F_feat against pre-registration 09's full-run F_band.
- The per-month fractions.
- **The circle test** (pre-registration 03 C1–C3) on each link's statistical restricted reconstruction, next to the raw
  circle test at the same checkpoint. This is computed locally ($0) from the saved arrays and the cached raw
  activations, and is descriptive.

### 3.4 Flags and exclusions

- A run is flagged and left out of Q1 and Q2 when a link is missing, a fit's plateau check says under-trained, or the
  base plane cannot be computed.
- The smoke test's outputs are never data.

## 4. Cost and launch

**Dry estimate** (measured timing profile; A100-40GB GPU containers plus CPU containers):

| run | jobs | typical | worst case | wall clock |
|---|---|---|---|---|
| **main** | 7 GPU link jobs (≤ 10 GPUs at once) + 7 CPU swap jobs | $10.59 | $16.94 | about 1.3 h |
| **smoke test** | 4 jobs | $0.17 | $0.34 | |

- **Main run:** budget item `sae_bsf_dense`, cap $50.
- **Smoke test:** budget item `smoke`. Its checkpoints are one dense LoRA checkpoint, one dense full fine-tuning
  checkpoint (tied embedding stored once) and the base-model link.
- The 2× stop rule applies, and the `--confirm-estimate-usd` value must equal the worst case.

## 5. Decisions at freeze (David, 2026-11-30: "freeze 11, go")

1. Scope B (seed 0) and the pre-registration 08 winners (given 2026-11-30).
2. The window 0–200 for every onset, and the one-checkpoint tolerance of Q1.
3. Warm start from the base fit (pre-registration 08's recipe) rather than a chain from the previous link.
4. B_feat pooled over the two controls and the base link.

## 6. Interpretation choices fixed in code before any data

Eight choices, listed in the header of `src/analysis/featurizer_space_dense_timing_decision.py` (commit 86dafb4).
