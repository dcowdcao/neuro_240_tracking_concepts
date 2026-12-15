# Pre-registration 16: month-token activation patching on the counterfactual calendar (GPT-2 small, April↔August)

**Status: FROZEN 2026-12-14 (tag `prereg-16-frozen`; section 10).** Frozen after the smoke tests, which read no
metric of any trained model, and before the main run. The decision code was committed before any result existed. Any
later change goes under **Amendments**, with a date and a reason, before the data it affects are examined.

Authors: David Cao, Sophie Chen.

## 0. Where this comes from

- **Pre-registration 12, Q5** (draft, never frozen): "concept patching (swap the concept activations of two inputs)"
  from the initial intervention design, on the pre-registration 09 runs. This file replaces that draft.
- **E1 (pre-registration 12, frozen and run):** penalising the April↔August direction at L7 during training left
  swap accuracy at 0.95–1.00, and in an exploratory check the month words showed no swap at any of the 12 layers.
  The swap is not carried by how the month words are represented in neutral sentences. Where the model reads the
  month and the swap is untested. Patching tests it.
- **David's choices (2026-12-14):** patch one month's activations with another's and read what the model then
  answers. Whole activation and the April↔August direction only, at the month token, at every layer. Models: the E1
  runs, their baselines and the pre-registration 09 runs at their best step. Modal H100s if they give a significant
  speed-up, budget $50.

## 1. Questions

- **Q1 (where the month is read).** If the whole activation of the start month M at the month token is replaced by
  that of another month M′, does the answer follow M′, and up to which layer?
- **Q2 (the April↔August direction).** If only the component along the April↔August direction is replaced, does
  the answer follow the swapped-in month? This is pre-registration 12's Q5 rule (≥ 50% at the best step in all runs).
- **Q3 (E1 against its baseline).** Does E1 change Q1's last layer or Q2's interchange rate?
- **Q4 (secondary: ablation).** If the April↔August direction is removed from the month token (no source), does the
  swapped answer go away?

## 2. Models (18; `configs/month_token_activation_patching_models.yaml`)

| group | runs (Volume `neuro240-results`, `gate_runs/<run>/checkpoint_weights/step<NNNNN>/`) | step |
|---|---|---|
| `prereg09_lora16` | `dense_timing__T-lora16__april_august__seed{0,1,2}` | best step: 200, 700, 300 |
| `prereg09_full` | `dense_timing__T-full__april_august__seed{0,1,2}` | best step: 700, 400, 700 |
| `prereg12_baseline` | `baseline__T-lora16__april_august_p005__seed{0,1,2}` | 800 |
| `prereg12_e1_raw` | `e1_calibration__…E1_expression_raw_target0p001__seed0`, `e1_seeds__…raw…__seed{1,2}` | 800 |
| `prereg12_e1_sae` | the same with `sae` | 800 |
| `prereg12_e1_bsf` | the same with `bsf` | 800 |

- The best steps are those of `results/gate_dense_timing_decision/decision.json`. Pre-registration 12 has no early
  stopping, so its readout step is 800 (its §2.1).
- The E1 timing runs (started at step 50 or 200) are not included.
- The models are loaded through `load_gate_checkpoint_hf_model`, LoRA merged, in fp32 with TF32 off, `eval()`.

## 3. Prompts

- **Target statements:** the April↔August **test** set, `cf_test__april_august` of
  `build_gate_dataset("counterfactual", "april_august")`, with N ∈ {1, 2}. That is 4 test frames × 6 cores ×
  2 directions × 2 counts × 12 start months = **1,152 statements** (384 of them critical, 192 starting at April or
  August). No model trained on these frames.
- **Source prompt for (statement, M′):** the statement with the same wording, direction and count and start month
  M′. Every month name is one GPT-2 token (" March"), so the two prompts have the same length and the month at the
  same position.
- **The month token:** the one position whose token is " M". The code asserts it occurs exactly once.
- **Answers:** the prompt is the text before " {answer}"; the answer is the model's **top-1 token over the whole
  vocabulary** at the last position (pre-registration 01, Amendment 7 exact match). BOS is prepended, as in every
  gate evaluation.

## 4. Sites and patches

**Sites (13):** `L0_embed` = `blocks.0.hook_resid_pre`; `L1` … `L12` = `blocks.{k−1}.hook_resid_post`. A patch
changes the residual stream at that site, at the month token only, and the forward pass continues from there.

| patch | what replaces the month token's activation z | pairs | sites |
|---|---|---|---|
| `whole` | z′, the source prompt's activation at the same site and position | all 132 ordered pairs (M, M′) | all 13 |
| `direction_raw` | z + ⟨d, v_s⟩ v_s, d = (z′ − z) centred over d_model | (April, August), (August, April) | all 13 |
| `direction_sae`, `direction_bsf` | the same with the committed SAE / BSF direction | the same | L7 only |
| `direction_random` | the same with 20 random unit directions per site | the same | all 13 |
| `ablate_raw` (Q4) | z − ⟨z − c_s, v_s⟩ v_s (no source) | statements starting at April or August | all 13 |

- **v_s, raw, per site:** normalise(mean(August) − mean(April)) over the 24 Step-0 month templates, base GPT-2,
  TL-centred activations (the recipe of `results/intervention_concept_directions/raw.pt`, at every site). At L7 it
  must match the committed `raw.pt` (cosine ≥ 0.999). c_s is the base model's mean month activation at the site.
- **SAE / BSF:** `results/intervention_concept_directions/{sae,bsf}.pt` (pre-registration 12; defined at L7).
- **Random directions:** seed 20261214, Gaussian, centred over d_model, unit norm, 20 per site.
- **Why the direction patches use only April↔August pairs:** v is the April↔August direction. For other pairs the
  component along it carries little of the difference between the months.

## 5. Readouts

For each model, patch, site (and random direction) and pair:
- **O** = the swapped-calendar answer for M (unpatched target answer); **T_cf** = the swapped-calendar answer for
  M′; **T_true** = the real-calendar answer for M′; **R** = the real-calendar answer for M.
- **Scored pairs:** only pairs where the unpatched model answers both the target prompt (O) and the source prompt
  (T_cf) correctly. The counts are reported.
- **Interchange rate IA** = the fraction of scored pairs whose patched answer is T_cf. Also reported: keeps O,
  gives T_true, gives R, other.
- **Q4:** EM_cf (swapped answer) and EM_true (real answer) on the 192 April/August statements, patched against
  unpatched.

## 6. Validity checks (a failed check stops the analysis: INVALID, reported)

- **V1:** `whole` at `L0_embed` reproduces the source prompt: on every pair of every model, the patched
  last-position logits equal the source prompt's unpatched logits within 1e-4 (max absolute difference). The source
  logits come from the same forward code in the same batch, so fp32 rounding cannot differ (changed before the freeze,
  2026-12-14: against a separately run forward the difference is about 2e-4, about 13 fp32 ulp at logits of 140–170,
  on base GPT-2).
- **V2:** `whole` at `L12` changes no answer, on every pair (nothing downstream reads the month token's final
  residual).
- **V3:** the per-site raw direction at L7 has cosine ≥ 0.999 with the committed `raw.pt`.
- **V4 (added before the freeze, 2026-12-14):** the patched forward reuses the clean prefix and runs only the blocks
  after the patched site, on the positions from the month token on (exact in exact arithmetic, about 7× cheaper). On a
  seeded sample covering every site and every patch type (at least 64 passes per patch and site where that many
  exist), it agrees with a plain hooked forward of the whole model: max absolute logit difference ≤ 1e-3, and top-1
  differs in at most 0.1% of the sampled passes. V1 against a plain forward of the source prompt must also be ≤ 1e-3.

## 7. Decisions (code: `src/analysis/month_token_activation_patching_decisions.py`)

Site index: `L0_embed` = 0, `L1` … `L12` = 1 … 12.

**Q1.** H = the last site with IA_whole ≥ 0.5, per model, reported for every model.
- **E1 vs baseline, per source (3 seeds):** `E1_MOVES_HANDOFF_LATER` if H_E1 − H_baseline(same seed) ≥ 2 in all 3
  seeds; `E1_MOVES_HANDOFF_EARLIER` if ≤ −2 in all 3; otherwise `NO_HANDOFF_SHIFT`.

**Q2, per group and per direction (raw at L7, SAE, BSF):**
- **Band:** the 95th percentile of the 20 random directions' IA at L7, per model.
- `USES_THE_DIRECTION` if IA ≥ 0.5 and above the band in every run of the group; `PARTLY` if in at least one but not
  all; `NOT_USED` if in none.
- Groups: `prereg09_lora16`, `prereg09_full`, `prereg12_baseline`, and E1 per source.
- The per-site raw curve (L0_embed … L12) is reported for every model (descriptive).

**Q3, per E1 source (3 seeds):** Δ = IA_direction_raw(L7, E1) − IA_direction_raw(L7, baseline, same seed).
`E1_REDUCES_DIRECTION_USE` if Δ ≤ −0.30 in all 3 seeds; `E1_INCREASES_DIRECTION_USE` if ≥ +0.30 in all 3;
otherwise `NO_DIFFERENCE`. The 0.30 is pre-registration 12's effect size. Q1's E1 rule is Q3's other half.

**Q4, per group:** `ABLATION_ERASES_SWAP` at a site if EM_cf drops by ≥ 0.30 against unpatched in every run of the
group; the list of such sites is reported. The per-site curves are descriptive.

**With 3 seeds, "all 3" is a descriptive rule fixed in advance.** No test reaches p < 0.05 with 3 seeds.

## 8. Limits, stated in advance

- **The April↔August pairs cannot separate two readings.** In the swapped calendar August sits in April's real slot,
  so T_cf for M′ = August equals R for M = April (and the reverse), for every count and direction. A direction patch
  that gives T_cf means either "the model read the swapped-in month" or "the patch undid the swap, so the model fell
  back to the real calendar for M". Both mean the direction carries April-versus-August information that the answer
  uses. The `whole` patch on the other 130 pairs does not have this problem.
- **Only the month token is patched.** Where the model has already copied the month to later tokens, the patch stops
  working. Q1's H measures exactly that, but this design does not patch the later positions.
- **The direction is defined on the base model** (and at L7 for SAE / BSF). A fine-tuned model may carry the
  difference elsewhere. The random-direction band and the `whole` patch bound this.
- **One wording set** (the 4 test frames), N ∈ {1, 2}; no N = 3, no new direction words.

## 9. Compute and cost

- **Size:** per model about 165,000 `whole` patches plus about 55,000 direction, random and ablation patches; about
  4 million patched forward passes in all.
- **Device:** the code runs on CPU, MPS or CUDA. The smoke test times one model. If the laptop's projection is over
  45 minutes and H100s cut that substantially, the main run goes to Modal H100s.
  - `modal_apps/run_month_token_activation_patching_on_modal.py`: one container per model, at most 9 at once.
  - Budget item `concept_patching`, hard cap $50 (David, 2026-12-14). H100 price $0.001192 per GPU-second
    (modal.com/pricing, read 2026-12-14). The launcher prints its dry estimate before any launch.
- **Outputs:** per model, `month_token_activation_patching/<model_label>/` on the Volume and
  `results/month_token_activation_patching/<model_label>/` locally:
  - `patching_summary.json`, the aggregates;
  - `per_prompt_patched_answers.npz`, every patched answer, so that every number can be recomputed.

## 10. Freeze

**Frozen 2026-12-14** under David's approval of 2026-12-14, including a $50 budget for Modal H100s if they
provided a significant speed-up. David chose the design
(section 0) but has not reviewed this document line by line. No full run of any model existed at the freeze.

- **Code at the freeze** (all on branch `gating-and-setup`):
  - patching: `src/analysis/month_token_activation_patching.py`, `scripts/run_month_token_activation_patching.py`;
  - all 18 models: `scripts/run_month_token_activation_patching_for_all_models.py`;
  - decisions: `src/analysis/month_token_activation_patching_decisions.py`,
    `scripts/decide_month_token_activation_patching_outcomes.py`, `scripts/plot_month_token_activation_patching_curves.py`;
  - directions: `results/month_token_activation_patching_directions/april_august_directions_by_site.pt`
    (sha256 7f5131010a64df10...; V3 cosine 1.0000000).
- **Smoke tests (MPS, the smoke subset: 24 statements, 848 passes)** on `prereg09__T-lora16__seed0__step00200` and
  `prereg09__T-full__seed1__step00400`. Only completion, validity and timing were read: V1 = 0 over 264 pairs, V2 = 0
  changed, V3 = 1.0000000, V4 ≤ 3.5e-4 with 0 top-1 mismatches, under 5 s each.
- **Device: the laptop (Apple M4, MPS), $0.** A full-size run on base GPT-2 takes about 50 s, so all 18 models take
  about 15 minutes. That is under the 45-minute line of section 9, so Modal is not used. The H100 launcher was built
  and tested offline (dry estimate $8.01 typical / $16.02 worst case for 18 models), but was not merged at the freeze.
- **Independent code review (2026-12-14; based on the code and this document, without the initial conclusions).**
  - It found no bug that changes results. It compared the pipeline with its own naive reference (a full HF forward
    with a hook) on base GPT-2 and on LoRA models with random non-zero B: 0 top-1 mismatches in 4 × 432 sampled passes
    covering all 54 (patch, site) cells, and all 301 summary rows recomputed exactly from the per-prompt file.
  - Fixed before the freeze: non-finite logits are refused (a NaN would vanish from the V1 / V4 maxima); every source
    prompt must be in its target's bucket and differ only at the month token; the checkpoint path must match the
    model label.
  - Known and not fixed:
    - V1's exact-zero, same-path comparison depends on memory layout on CPU: there a correct run can fail V1 at
      about 1.7e-4, a loud false INVALID. MPS gave 0 on every model tried, and this run is on MPS.
    - V4 compares the fast path with a full forward that uses the same replacement vectors, so V1–V4 do not check
      the replacement vector itself. The review recomputed those vectors independently and found agreement within
      MPS / CPU rounding.

## Amendments

(None.)
