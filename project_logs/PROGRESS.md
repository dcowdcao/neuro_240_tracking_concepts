# Progress

_Last updated: 2026-11-30, morning (current status first; dated history below)_

## Update 2026-12-06: pre-registration 12 (interventions) run for E1 and D3
Frozen for E1 (expression shaping) and D3 (geometry-aware injection) only (David's go; tag `prereg-12-frozen`, section
10). 30 runs on Modal A100s, all completed, $10.65 billed (incl. smoke tests). **E1: NO_EFFECT** for the raw, SAE and
BSF directions (swap accuracy 0.95-1.00 at step 800, every seed within 0.06 of its baseline); **Q2 timing:
NO_TIMING_EFFECT**; **D3: NO_EFFECT** (faster early learning, then dips, so stable 90% comes later than the control).
Exploratory: under E1 the month words show no swap at any of the 12 layers, by S or by the trade fraction, while the
behaviour is intact. One deviation: DualRate skips the ratio update when the penalty has no gradient (smoke test found
lambda pinned at its cap). Report: `results/training_time_interventions_decision/report.md`. Finding 14 not yet
written. Window 0 (same evening) made the exploratory GPT-2 figures (calendar trade fraction, mod-13 arc, 3-D boards,
unit ownership).

## Update 2026-12-03: pre-registration 15 done (seam exposure on the twisted boards)
51 runs, all completed, $14.32. Finding 13: seam-biased walks (weight 8, about 2.4x the exposure per seam edge) and
showing 6 or 7 of the 8 flipped-seam edges do not make the Mobius/Klein models infer a held-out flipped-seam move
(NOT_INFERRED in all 12 cells; Q-share and Q-examples NO_EFFECT); cylinder/torus controls unaffected. With the whole
seam shown the own-board margin turns positive in 9 of 12 models but the shape rule passes in 3 of 12. Not yet run:
depth/width test; sheared torus / scrambled seam.

## Update 2026-12-02: pre-registration 14 done (distance-supervised boards, flat and curved)
54 runs, all completed, $17.06. Finding 12 (`docs/findings/12_...`): given distances, the models close the flipped
seam in the embedding but still infer 0 held-out flipped-seam moves on Mobius/Klein (uniform or curved); cylinder/torus
infer all; curved distances are answered correctly but not laid out in the embedding (METRIC_NOT_CARRIED, 24 of 24).
Finding 11 records David's observation that the unlearned boards are the non-orientable ones. Not yet run: the
seam-rule experiment (sheared torus, scrambled seam) and training with no seam edge held out.

## Current status (2026-11-30, morning)
**Modal spend:** **$94.59 billed** this month across all sessions ($22.47 of it the Pythia-160m session). Ledger total
with pending rows at their worst case: $126.18 of $250 (the Pythia session's pending row counts $52.15). The $125
usable line is a soft limit (warning only, David 2026-11-30). Nothing is running on Modal from this session.

Tonight, all approved: pre-reg 09 $8.32, pre-reg 08 stage 1 $5.48 + stage 2 $1.35, pre-reg 10 $11.36 + smoke ~$0.10,
mod-13 analysis $0 (local).

| Experiment | Pre-reg | Status | Headline (pre-registered unless marked) |
|---|---|---|---|
| GPT-2 LoRA gate (calendar swap) | 01 | done | April-August: partial movement in every treatment (S 0.21-0.35 vs controls <= 0.006), outcome F; days: no swap, but the day circle is scrambled. `results/gate_decision/` |
| Board models, dense walks | 02 | done | Memorization without maps (Q1 M; 0/96 held-out moves inferred). `results/board_walk_experiment_8x8/` |
| SAE vs BSF on GPT-2 | 03 | done | RQ2 outcome E (censoring caveat for days S / geometric B2); featurizer-space swap tracks raw S for both. `results/sae_vs_bsf_decision/` |
| Mod-13 concept formation | 04 | **done** ($10.86) | **No ring in any of 20 runs**; trained sums memorized, held-out sums not learned; numbers stay on a line. Finding 05 |
| Pythia-160m circles across pretraining | 05 / 06 | other session | see its commits and `results/pythia_160m_*` |
| Board map-forcing (from scratch) | 07 | done | Held-out moves inferred on all 5 boards; flat/cylinder/torus mapped incl. seams; Mobius/Klein look like their untwisted twins. `results/board_map_forcing_8x8/` |
| SAE/BSF training improvements | 08 | **done** ($6.83) | Winners sae_k48_owt and bsf3_l16_owt (preserve the month circle, track the swap within 0.05). **Trade-off:** calendar-rich data and 100M tokens raise month capture but lose the circle. Finding 07; `results/featurizer_improvements_decision/` |
| Gate dense-checkpoint timing | 09 | **done** ($8.32) | **Geometry and behaviour start together** (6/2/4, p = 0.75; onsets at steps 30-90); half-way points favour geometry (p = 0.02). Finding 04 |
| Board maps with LoRA on GPT-2 small | 10 | **done** ($11.36) | **Same maps as from scratch:** flat/cylinder/torus mapped at L7 (both LoRA-16 and full), Mobius/Klein not (look untwisted); no consistent pretrained-vs-scratch change; LoRA infers more held-out moves than full (descriptive). Finding 06; `results/board_lora_decision/` |

**Findings (docs/findings/):** 01 counterfactual calendar as cue-keyed relations; 02 GPT-2 has calendar circles but
cannot answer calendar questions; 03 the public SAE captures months as 12 detectors and loses the circle; 04 calendar
geometry and behaviour start together; 05 fine-tuned GPT-2 memorizes mod 13 without forming a ring; 06 fine-tuned
GPT-2 maps flat, cylinder and torus boards but not the twisted ones; 07 featurizer training trades capture against the
month circle.

**Exploratory (not results):** board seam-prediction check; featurizer sparsity check; public-SAE reconstruction on our
held-out text.

**Visuals:** interactive explorer `results/manifold_explorer/index.html` (version 13, 2026-12-03, adds the tab "Board models (trained on distances)" for pre-registration 14; earlier, version 8: calendar, calendar dense
checkpoints, boards, map-forcing boards, boards on GPT-2 (pre-reg 10), mod-13; 2-D/3-D; raw activations, and on the
calendar tab also SAE / BSF space for the 9 seed-0 runs with a pre-reg 03 featurizer chain). Videos in
`results/manifold_videos/`.

## Update: Pythia-160m pretraining checkpoints, pre-registrations 05 and 06 complete (2026-11-30, morning)
Write-up: `docs/findings/08_pythia_forms_the_month_circle_early_and_the_sae_tracks_it.md`.
- **Raw geometry (05, all 154 checkpoints, L7, laptop):** the month circle forms at step 1,000; month sequence
  continuation is reliable only from step 56,000 (GEOMETRY_FIRST). Days never hold a circle for 5 checkpoints in a
  row (as linear as cyclic). Number words: linear, never a circle. PCA / MDS / UMAP pictures and videos at every
  checkpoint are in `results/manifold_embeddings_pythia_160m_pretraining_calendar_circles/` and
  `results/manifold_videos/pythia_160m_pretraining_calendar_circles/`.
- **SAE vs BSF (06, all 154 checkpoints, L7, Modal A100, $28.03 actual against a $52.15 worst case):** the SAE shows
  the month circle at the same checkpoint as the raw activations (lag 0, tracks formation). The BSF's circle is also
  there from step 1,000, but its fits at steps 1,000 to 3,000 miss the FVU ≤ 0.20 validity limit, so its
  pre-registered formation step is 4,000 (lag 3). Final checkpoint table row: S (SAE better), resting on a saturated
  U90 (neither reaches 90% in 64 units), so read as "no compact capture by either; the SAE holds more".
  Report and figures: `results/featurizers_pythia_160m_decision/`.
- Nothing from this work is running on Modal. All fits, states and manifold points are on the Volume under
  `featurizers_pythia_160m/`.
- **Saved for reuse (checked 2026-11-30):**
  - SAE / BSF weights at every checkpoint: 344 files (36 MiB each, 12 GB) on the Modal Volume `neuro240-results`
    under `featurizers_pythia_160m/featurizer_states/<label>.pt`, one per fit in `results/featurizers_pythia_160m/fits/`
    (labels `chain__step<NNNNNN>__<kind>`, `step143000__<kind>__l<l>__seed<s>`, `cold__…`, `null__…`). A second,
    size-checked copy is on David's laptop in `neuro_240_pythia_campaign/featurizer_states_download/` (not in git).
    Load with `load_featurizer_from_state(torch.load(path, weights_only=False), device)`.
  - The month / day points each featurizer was scored on: `featurizers_pythia_160m/manifold_points/step<NNNNNN>.npz`
    on the Volume; token sets in `featurizers_pythia_160m/token_sets.npz`.
  - Concept activations at all 13 sites and 154 checkpoints (4.4 GB): on the laptop in
    `neuro_240_pythia_campaign/results/pythia_160m_pretraining_calendar_circles/checkpoint_activations/` and on the
    Volume under `pythia_160m_pretraining_calendar_circles/checkpoint_activations/`.
  - The Pythia model checkpoints themselves are not copied: they are public on Hugging Face
    (`EleutherAI/pythia-160m`, revisions `step<N>`).
- Open: two pre-registrations are numbered 05 (`05_pythia_calendar_circle_formation.md`, `05_board_map_forcing.md`);
  PolyPythia seed replication is not run.

## Waiting on David
- Choose next steps (each needs a cost estimate and a go):
  1. rerun pre-reg 03's checkpoint chains with the pre-reg 08 winners (sae_k48_owt, bsf3_l16_owt);
  2. a Mobius/Klein follow-up that makes the twist visible in the data (more seam-crossing walks or local direction
     labels), since neither pretraining nor model size fixed it (findings 06, pre-reg 07);
  3. interventions (initial RQ3/RQ4) on the board maps that do form (flat/cylinder/torus, from scratch or GPT-2 LoRA);
  4. more seeds for pre-reg 10 (optional arm, about $24-35) to make its paired contrasts testable.

## Next
1. Draft the next pre-registration once David picks from the list above.

## Update: dataset v2 built, gate pipeline smoke-tested (2026-11-28)
- Gate dataset v2 (proposed Amendment 4) is built and tested; the training loop and metrics use it. The 70-run
  grid and the Modal wrapper are updated (launcher estimate $9.79 from PLACEHOLDER timings; nothing launched).
- First end-to-end local smoke test passed (CPU, 41 s). Step-0 sanity holds: S = 0 and CKA = 1 against the base.
- Tuesday↔Friday at L7: G = 154.3° passes the gap criterion.
- **Caveat (my design, Amendment 1d):** the base-model noise floor resamples the same templates that fit the
  plane, so it is an in-sample check and understates noise. For days the rule picked plane α = 0.1, so the
  noise floor is ~1e-5. This does not change decisions: S_min has a 0.25 floor, and the operative noise band is
  the negative-control training runs (B_S / B_m).
