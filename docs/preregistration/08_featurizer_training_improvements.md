# Pre-registration 08: Can SAE/BSF training choices capture concept geometry and the counterfactual swap better?

**Status: FROZEN 2026-11-30, approved by David ("freeze 08"; tag `prereg-08-frozen`).** No fit of this study existed
at the freeze. The choices of §10 are recorded in **Decisions at freeze** below. Any later change goes in
**Amendments**, with a date and a reason, before the data it affects are examined.

Authors: David Cao, Sophie Chen.

Code: `src/featurizers/prereg08_plan.py` (grid, jobs, cost), `scripts/train_featurizer_configurations_on_gpt2.py`
(stages), `src/data/calendar_enrichment_sentences.py` (training data), `src/analysis/featurizer_improvements_preregistered_decision.py`
+ `scripts/decide_featurizer_improvements_outcome.py` (decision), `modal_apps/run_featurizers_on_modal.py --experiment prereg08`
(launcher). Tests: `tests/test_prereg08_featurizer_configurations.py`, `tests/test_calendar_enrichment_sentences.py`,
`tests/test_featurizer_improvements_decision.py`, `tests/test_featurizer_modal_launcher.py`.

---

## 0. Why this experiment (public results only)
- **Pre-registration 03, GPT-2 outcome E.** Neither our BatchTopK SAE (6,144 latents, k = 96) nor our Vanilla BSF
  (2,048 × 3 blocks, l = 32) reached 90% statistical capture of the month circle within 64 units. Our BSF preserved the
  circle best. The featurizer-space swap S_feat tracked raw S for both (commit 7a500fe).
- **Finding 03.** The public `gpt2-small-res-jb` SAE (24,576 latents, L1, L0 ≈ 57, 300M tokens) reaches 90% in 12 units,
  but as 12 one-month detectors, and loses the circle.
- **Finding 03 addendum (exploratory sparsity check, `results/exploratory/featurizer_sparsity_check.json`).**
  - With the greedy limit at 256 units, our statistical capture of months plateaus below 90% at every sparsity:
    SAE 0.80 / 0.84 / 0.87 and BSF 0.67 / 0.80 / 0.82 at 24 / 48 / 96 active dimensions.
  - The plateau tracks how well the concept tokens are reconstructed at all (concept-prompt FVU: SAE 0.47 / 0.37 / 0.31,
    BSF 0.69 / 0.50 / 0.42).
  - Month names are about 0.15% of the OpenWebText training tokens. Sparsity alone does not produce month detectors.
- **So the levers most likely to matter** are concept coverage in training and the number of training tokens. A
  2-dimensional block (a circle is 2-D) and a Matryoshka SAE are cheaper structural levers.

## 1. Questions
- **Q1.** Within each featurizer family (SAE; BSF), which training configuration best captures the month circle?
  "Best" means: keeps its geometry first, then tracks the counterfactual April↔August swap, then reaches the highest
  capture plateau (§5).
- **Q2 (descriptive).** How do the factors move the readouts? The factors are block size, active dimensions, the 5%
  calendar-enriched training data, and the Matryoshka objective.
- **Q3 (stage 2).** Does more training data (100M vs 30M tokens) improve the Q1 winner?

## 2. Design
### 2.1 Fixed: pre-registration 03's recipe (`scripts/train_featurizers_on_gpt2.py` defaults)
- Model and site: base GPT-2 small, L7 = `blocks.6.hook_resid_post`, through the single loading path.
- Optimisation: Adam, lr 3e-4, warm-up 5%, cosine decay to 0.1 × lr, gradient clip 1.0, batch 4,096, fp32, AuxK 1/32.
- Inputs: the normaliser (E‖x‖² = d).
- Featurizer seed 0; dictionary dimensions 6,144 everywhere.
- Text: OpenWebText in dataset order, sequences of 128 tokens, BOS excluded. The held-out set is the first 1M tokens,
  the same for every configuration and pure OpenWebText.
- The 24 Step-0 templates (pre-registration 01 A.2), metrics and circle test of pre-registration 03 §4. Changes from 03
  are listed in §2.6.

### 2.2 Factors and grid (`prereg08_plan.configurations()`)
| family | kind | units × size | active dims (k or l) | data | role | fit |
|---|---|---|---|---|---|---|
| SAE | BatchTopK | 6,144 × 1 | 24 (k 24), 48 (k 48) | owt | candidate | **reused**: pre-reg 03 G1 l = 8, 16 |
| SAE | BatchTopK | 6,144 × 1 | 24, 48 | cal5 | candidate | new (2) |
| SAE | BatchTopK | 6,144 × 1 | 96 (k 96) | owt | reference | **reused**: G1 l = 32 |
| SAE | Matryoshka BatchTopK (SAELens) | 6,144 × 1, widths 192 / 768 / 3,072 / 6,144 | 48 | owt | candidate | new (1) |
| BSF | Vanilla, block 3 | 2,048 × 3 | 24 (l 8), 48 (l 16) | owt | candidate | **reused**: G1 l = 8, 16 |
| BSF | Vanilla, block 3 | 2,048 × 3 | 24, 48 | cal5 | candidate | new (2) |
| BSF | Vanilla, block 3 | 2,048 × 3 | 96 (l 32) | owt | reference | **reused**: G1 l = 32 |
| BSF | Vanilla, block 2 | 3,072 × 2 | 24 (l 12), 48 (l 24) | owt, cal5 | candidate | new (4) |

- **The grid has 15 configurations**: 13 candidates and 2 references.
  - **9 new 30M-token fits** (7,324 steps each).
  - **6 pre-registration 03 G1 fits reused as they are.** They were trained with exactly this recipe on pure
    OpenWebText. None is refitted.
- The two 96-dimension configurations (pre-registration 03's selected sparsity) are **references**. They are scored on
  readouts (a), (b) and (d), not ranked, and not swap-linked; their swap tracking is pre-registration 03's.

### 2.3 Training data: pure (owt) vs 5% calendar-enriched (cal5) (`src/data/calendar_enrichment_sentences.py`)
- **cal5** is the pre-registration 03 training token file with every 20th sequence (index i % 20 = 19) replaced by
  calendar sentences: 11,811 of 236,221 sequences, so 5.0% of the sequences and tokens. Everything else in the file is
  the same OpenWebText.
- **The sentences.**
  - 30 month and 30 day training templates, written for training.
  - Concept chosen 50/50, then template and value uniformly, from a seeded stream.
  - Same format as the OpenWebText sequences: BOS, then sentences joined by `<|endoftext|>`.
- **The 24 + 24 evaluation templates are kept out.**
  - No training template equals an evaluation template or shares a 4-word sequence with one.
  - No filled evaluation prompt occurs in the training stream.
  - Both are tested.
- The held-out set stays pure OpenWebText, so held-out FVU is comparable across data variants.

### 2.4 Tokens factor (stage 2, a separate launch after the stage-1 decision)
- The stage-1 winner (§5.2) is refitted on **100M tokens** (24,414 steps), same configuration and data variant, seed 0.
  It then gets the same readouts and swap links.
- **The 100M-token file is built by continuing the same OpenWebText stream.** It is refused unless its held-out set and
  first 236,221 training sequences equal pre-registration 03's file. For cal5, every 20th sequence is enriched as in
  §2.3.

### 2.5 Swap links (goal c)
- **Checkpoints:**
  - the best_step of the four April↔August seed-0 treatment runs: T-lora4 300, T-lora16 200, T-lora64 500, T-full 700;
  - the final step of the two real-calendar month controls: NC-true-full 700, NC-true-lora64 500.
- **Per candidate and checkpoint, one link:**
  - one warm-started fit from the candidate's base fit;
  - on the first 5M tokens of the candidate's own training set (1,220 steps), with the same seeded batch order;
  - held-out FVU at the end of the link only.
  - That gives 13 × 6 = 78 link fits. The checkpoint's activations are cached once per data variant in a preallocated
    GPU tensor, shared by all candidates.
- **The readout follows pre-registration 03 §4.5:**
  - the fixed base plane is the C3 probe plane (Amendment 1f alpha) of the candidate's base restricted reconstruction;
  - the link's own months capture (256 units) gives S90(t);
  - its restricted reconstruction's centroids are projected into the base plane;
  - this gives S, per-month fractions, order flip and R for the April↔August pair.
  - Statistical S90 is primary; geometric S90 and the full reconstruction are reported.
- **S_raw** is the gate's raw S at L7 at the same checkpoint (`data/gate_runs/.../geometry_metrics_by_checkpoint.jsonl`).

### 2.6 Changes from pre-registration 03 (all stated in advance)
- Greedy capture to **256 units** (64 before), so U90 is not censored by the limit.
- The new factors of §2.2–2.4.
- The swap test is one link from the base fit to each checkpoint, not a chain over every checkpoint.
- Link fits evaluate held-out FVU at the end only.
- Detector selectivity is added (Finding 03's logic).

### 2.7 Seeds
- Featurizer seed 0 only.
- Seeds 1–2 for the chosen configurations do not fit the budget (§6) and need a separate approval.

### 2.8 Labels
- Representation spaces: `raw_activations`, `sae_batchtopk`, `sae_matryoshka_batchtopk`, `bsf_vanilla` (with its block
  size), as in pre-registration 03's decision 10.

## 3. Readouts (per configuration; months decide, days are reported)
**(a) Compactness.** Primary readouts:
- the **statistical capture plateau**: the maximum of the greedy variance curve up to 256 units;
- the **concept-prompt FVU**: unexplained variance of the 24-template month prompts in the full reconstruction.

Also reported:
- U90: units to 90%, or 257 if not reached;
- D90 = U90 × unit size;
- the same readouts for geometric capture;
- the PCA and random-dictionary baselines;
- held-out FVU and dead fraction, and the plateau check of the fit.

**(b) Geometry preservation.** The circle test (C1–C3 of pre-registration 01 A.4) on:
- the raw activations;
- the full reconstruction;
- the reconstructions restricted to the statistical and to the geometric S90.

**PRESERVES** = the circle is present in the reconstruction restricted to the statistical S90 (the units up to the 90%
crossing, or all 256 selected units if it is not crossed).

**(c) Swap tracking** (candidates). For each of the six checkpoints, |S_feat − S_raw|, with statistical S90 primary.
- **Control band:** W = max(TRACK_FLOOR, the largest |S_feat − S_raw| over the two controls). TRACK_FLOOR = 0.10.
- **TRACKS:** every one of the four treatment checkpoints has |S_feat − S_raw| ≤ W.
- A readout that could not be computed (empty support, no base plane) counts as not tracking.

**(d) Detector selectivity** (descriptive). For the first P units of each capture support (P = 12 months, 7 days) and
for the S90 units, computed per unit:
- the mean activation magnitude per value;
- the top value;
- selectivity = the share of the unit's activation on its top value.

Summaries: median selectivity and the number of distinct top values.

## 4. What is computed where
- **GPU (A100-40GB):** the base fits; the links (in GPU memory).
- **CPU containers:** the metrics (circle tests at the pre-registered counts: 10,000 / 2,000 / 1,000 permutations and
  bootstraps; 5 random-dictionary seeds); the swap readouts.
- **Locally:** the decision.
- Every output carries its configuration, data record (token file, enrichment record, sha256 of the training array)
  and representation space.

## 5. Decision rules
### 5.1 Best configuration per family (13 candidates; `decide_family`)
Rank the candidates of each family lexicographically; the first difference decides:
1. **PRESERVES**;
2. **TRACKS**;
3. higher statistical capture **plateau**;
4. lower **concept-prompt FVU**;
5. smaller **D90**;
6. fewer active dimensions;
7. pure OpenWebText before cal5;
8. configuration id.

Reported for each family: the best configuration, the full ranking, and whether any candidate preserves or tracks
(flags `no_candidate_preserves`, `no_candidate_tracks`).

*Why D90 ranks after the plateau:* U90 (hence D90) is censored at 257 when the curve plateaus below 90%, which the
exploratory check shows for most of our featurizers. D90 then compares unit sizes (257 vs 771), not compactness.

### 5.2 Stage-2 winner
- The two family winners are compared with the same key. The better one is refitted on 100M tokens (§2.4).
- The decision writes it to `results/featurizer_improvements_decision/decision.json` (`stage2.winner_config_id`).
- The launcher refuses stage 2 unless `--p08-winner` equals that winner.

### 5.3 Descriptive (never deciding)
- One-factor contrasts:
  - block size 3 → 2 at 24 and 48 dims, for each data variant;
  - owt → cal5 for each kind, block size and dims;
  - 24 → 48 dims;
  - BatchTopK → Matryoshka at k = 48;
  - 30M → 100M (stage 2).
- The 96-dimension references on (a), (b) and (d).
- Days, geometric capture and the full-reconstruction swap.
- Every fit is flagged under-trained or not.

### 5.4 Reporting
- Every fit, readout, link and swap readout is reported, with sha256 of every input.
- The checkpoint-chain rerun of pre-registration 03 (G5 / NC / G6) with the chosen configuration is a **separate,
  later launch**, with its own estimate and its own "go".

## 6. Compute and cost (measured A100 timings, `results/featurizers_gpt2_timing/timing_run.json`)
**Prices.** GPU container: A100-40GB + 2 cores + 16 GiB = $0.00064472/s. CPU container: 4 cores + 8 GiB =
$0.00007016/s. **A job's worst case is its Modal timeout = 60 · ⌈(1.5 · typical + 180 s) / 60⌉**, so a job's cost
cannot exceed its worst case.

**Stage 1** (`--experiment prereg08 --jobs 'P08_*'`):

| job | container | configurations | typical min | typical $ | worst min | worst $ |
|---|---|---|---|---|---|---|
| P08_fit__sae_family | GPU | 3 | 27.1 | 1.05 | 44 | 1.70 |
| P08_fit__bsf_family | GPU | 6 | 36.5 | 1.41 | 58 | 2.24 |
| P08_metrics__sae / msae / bsf3 / bsf2 | CPU | 5 / 1 / 5 / 4 | 22.9 / 5.0 / 25.0 / 20.1 | 0.31 total | 38 / 11 / 41 / 34 | 0.52 total |
| P08_links__(T-lora4, T-lora16, T-lora64) | GPU | 13 × 3 checkpoints | 24.3 | 0.94 | 40 | 1.55 |
| P08_links__(T-full, NC-true-full, NC-true-lora64) | GPU | 13 × 3 checkpoints | 24.3 | 0.94 | 40 | 1.55 |
| P08_swap__ (two jobs, same checkpoint groups) | CPU | 13 × 3 each | 27.0 each | 0.22 total | 44 each | 0.38 total |
| **total** | at most 2 GPU containers at once (account limit 8) | | | **4.88** | | **7.93** |

**Stage 2** (`--p08-winner <id> --jobs 'P08S2_*'`): the 100M token file (CPU), the 100M fit (GPU), metrics (CPU),
6 links (GPU), swap (CPU).
- Worst case **$1.85–$3.00**, depending on the winner: msae_k48_owt $3.00; BatchTopK k = 24/48 $2.58–$2.85;
  bsf2_l24_cal5 $2.54; the cheapest is $1.85.
- Typical $1.2–$1.8.

**Smoke** (`--experiment prereg08 --smoke-test`, budget item `smoke`): **$0.39** worst case. Every job type runs, on
the unmodified base model at tiny sizes.

**Budget check (ledger at drafting).**
- `sae_bsf` cap: $25.00, spent $12.10, so $12.90 remains.
- **The binding limit is the usable total: $88.11 spent of $100 above the $150 reserve, so $11.89 remains.**
- Stage 1 + the worst stage 2 = **$7.93 + $3.00 = $10.93**. That leaves $0.96 usable and $1.97 on `sae_bsf`.
- The budget guard re-checks every launch against the ledger of that moment.
- **Seeds 1–2** for the two family winners (4 base fits, their 24 links, metrics and swap readouts) would cost about
  $3–4 worst case. That does **not** fit after stages 1 + 2; it needs a raised cap and a separate approval.

**Unmeasured inputs, derived from the timing run** (`STEP_TIME_ASSUMPTIONS`):
- block-2 BSF step = 1.25 × the measured block-3 step at the same active dimensions;
- Matryoshka step = 1.5 × the BatchTopK step at the same k;
- the BatchTopK k = 24 step = the k = 48 step (the k = 24 measurement is negative noise; pre-registration 03
  Amendment 1);
- metrics at 256 units = 1.5 × the measured 64-unit time, + 5 s for selectivity;
- swap readout 40 s per configuration and checkpoint.

The worst-case factor covers up to 1.5× slower. A slower job stops at its timeout; completed fits are saved per
configuration, so a relaunch resumes.

## 7. Required before the first fit
1. Review by the lead and David; freeze commit and tag. `.venv/bin/python -m pytest -q` passes at that commit.
2. The smoke test on Modal ($0.39, `smoke`).
3. David's "go" for stage 1 with `--confirm-estimate-usd 7.93` (or the worst case printed at launch). Stage 2 needs
   the committed stage-1 decision and its own "go".
4. Launches from a clean tree (the launcher refuses otherwise).

## 8. Known limitations (stated in advance)
- **One featurizer seed.** Within-seed differences between configurations can be featurizer noise; seeds 1–2 would
  measure it.
- **The swap test is one link per checkpoint, not a chain.** Its S_feat is not directly comparable with pre-registration
  03's chains.
- **The links are short:** 5M tokens, held-out FVU at the end only, no plateau check.
- **Unmatched factors:**
  - the Matryoshka arm has one configuration (k = 48, owt) with fixed widths;
  - block size 2 has no 96-dimension reference;
  - the tokens factor is tested on one configuration (the winner).
- **Enrichment.**
  - The calendar sentences use the evaluation's concept words in other contexts, so better month geometry under cal5
    may partly reflect the shared tokens.
  - 5% is far above the natural rate of about 0.15%; the result speaks to coverage, not to natural text.
- **Readouts.**
  - Months only for the swap.
  - The 90% threshold and the 256-unit limit are conventions; full curves are reported.
  - Greedy pursuit is not optimal.
- **Derived step times** (§6) for block size 2 and the Matryoshka SAE.

## 9. Design-time validation (no study fit involved)
- **Training data:**
  - the enrichment templates share no 4-gram with the evaluation templates;
  - no filled evaluation prompt occurs in the stream;
  - exactly every 20th sequence is replaced, deterministically.
- **Matryoshka SAE:** trains, reloads, warm-starts, and its spec is validated. The specs of pre-registration 03 kinds are
  unchanged.
- **Stage script, end to end on the smoke grid** (unmodified base GPT-2, offline tokens), covering every kind, block
  size and data variant:
  - fit, metrics at the capture limit, link fits (one held-out evaluation) and swap readouts;
  - the preallocated cache equals the concatenated cache;
  - the 100M-file check refuses a stream that does not extend the 30M file.
- **Launcher:**
  - the stage-1 and stage-2 guards (stage 2 only for the committed winner);
  - completion detection from the volume listing;
  - every smoke job through its container op (fake volume);
  - the costs of §6.
- **Decision:** control band, tracking, lexicographic ranking, stage-2 winner, contrasts and refusals, on synthetic
  inputs.

## 10. Open decisions for David (all to be recorded at the freeze)
1. **Grid** (§2.2): 9 new fits + 6 reused. Matryoshka reduced to one configuration (k = 48, owt) for budget.
2. **Matryoshka widths:** 192 / 768 / 3,072 / 6,144 (four nested levels, ×4 apart).
3. **TRACK_FLOOR = 0.10.**
4. **The ranking order** of §5.1: plateau and concept-prompt FVU before D90 (D90 is censored).
5. **Stage 2:** 100M tokens for the overall winner only (one fit).
6. **Seeds 1–2 deferred** (budget, §6).
7. **Enrichment:** 5% of sequences and the template bank of §2.3.
8. **The 96-dimension references** are not swap-linked.
9. **Link fits** evaluate held-out FVU at the end only.
10. **The checkpoint-chain rerun** with the winner is a separate, later launch.

## Decisions at freeze
Approved by David on 2026-11-30 ("freeze 08"), all as drafted, with the lead's recommendations:
1. Grid: 9 new fits + 6 reused pre-registration 03 G1 fits; Matryoshka reduced to one configuration (k = 48, pure OpenWebText).
2. Matryoshka widths 192 / 768 / 3,072 / 6,144.
3. TRACK_FLOOR = 0.10.
4. Ranking order of §5.1: preserves the circle > tracks the swap > higher capture plateau > lower concept-prompt FVU >
   smaller D90 > fewer dimensions > pure data > id. D90 is ranked after plateau and FVU because it is censored when
   the plateau stays below 90% (the pre-registration 03 lesson).
5. Stage 2: 100M tokens for the overall winner only (one fit), a separate launch after the stage-1 decision.
6. Featurizer seeds 1-2 deferred (budget); single-seed results are stated as such.
7. Enrichment: 5% of training sequences from the §2.3 template bank (evaluation templates excluded and tested for
   leakage); the shared concept words and the dose far above the natural rate (~0.15%) are stated limitations.
8. The 96-dimension references are not swap-linked.
9. Link fits evaluate held-out FVU at the end only.
10. The pre-registration 03 checkpoint-chain rerun with the winner is a separate, later launch with its own estimate.
Budget at the freeze: usable non-reserve budget $125 (reserve >= $125, David 2026-11-29); `sae_bsf` cap $25.

## Amendments
*(none)*
