# Pre-registration 06: SAEs and BSFs at every pretraining checkpoint of Pythia-160m (L7)

**Status:** written 2026-11-29, before any featurizer was fit to any Pythia activation. Frozen by the commit that
adds this file. Later changes go in **Amendments**, dated, and must be made before the data they affect are
examined.

Authors: David Cao, Sophie Chen.

Design context:
- Pre-registration 05 (`05_pythia_calendar_circle_formation.md`) tracks the raw month and day geometry at all
  154 public checkpoints of `EleutherAI/pythia-160m`. This pre-registration adds the SAE and BSF views of the
  same checkpoints (initial RQ2 and RQ4, and "we must re-train our SAE and BSF at every checkpoint ... we start
  training from the previous checkpoint weights").
- Featurizers, training settings, sparsity rule and manifold metrics are those of pre-registration 03
  (`03_sae_vs_bsf_concept_manifolds.md`, frozen), unchanged. Only the model, the checkpoints and the schedule
  differ. Where this file says "(03 §x)", that section applies as written.
- Decided by David (2026-11-29): all 154 checkpoints; layer L7; Modal A100s.

## 1. Questions
- **Q1 (RQ4, when?).** At which checkpoint does each featurizer first hold the month / day circle in a small set
  of units, and how does that compare with the raw formation step F of pre-registration 05?
- **Q2 (RQ2, which featurizer?).** At the final checkpoint, does the BSF capture the month circle in fewer units
  than the SAE without using more dimensions (03 §5.4)? Descriptively: how does that comparison change across
  training?

## 2. What was already seen
- Pre-registration 05's two-checkpoint feasibility peek (cyclic RSA at steps 0 and 143000).
- Pre-registration 05's pass-1 extraction log, which prints behaviour only (sequence-continuation accuracy and
  WikiText-2 loss) for the checkpoints extracted so far. No raw geometry result of pre-registration 05 had been
  computed into a summary or looked at when this file was written.
- No featurizer has been fit to Pythia. The GPT-2 timing run of pre-registration 03 (timings only) was read to
  estimate cost.

## 3. Design
### 3.1 Model, site, text
- **Model:** `EleutherAI/pythia-160m`, revision `step<N>`, loaded as in pre-registration 05 §3
  (`src/models/load_pythia_pretraining_checkpoint.py`; default TransformerLens weight processing).
- **Site:** L7 = `blocks.6.hook_resid_post`, the primary site of pre-registration 05 and the GPT-2 site of
  pre-registration 03.
- **Text:** OpenWebText, tokenized with the Pythia tokenizer, built once into one token file and reused by every
  fit (03 §2.2): sequences of 128 tokens = BOS (`<|endoftext|>`, id 0) + 127 text tokens, BOS position excluded;
  held-out set = the first 1M tokens; training set = the next 30M tokens. Fallbacks as in 03 §2.2; the source
  used is recorded. (Pythia was trained on the Pile; OpenWebText is used so the featurizer data match
  pre-registration 03.)
- **Manifold points:** month (12) and day (7) activations at the concept token over the 24 Step-0 templates, with
  BOS, at the checkpoint the featurizer was fit to (the same prompts as pre-registration 05).

### 3.2 Featurizers (03 §2.1, unchanged)
BatchTopK SAE with 6,144 latents (k = 3 l) and Vanilla BSF with 2,048 blocks of 3 dimensions (l active blocks);
lr 3e-4, batch 4,096, the normaliser, optimiser, schedule and AuxK settings of 03 §2.1. Featurizer seed 0 for every
trajectory fit.

### 3.3 Schedule
| id | what | fits | tokens each |
|---|---|---|---|
| P1 | **final checkpoint (step 143000)**: sweep l ∈ {8, 16, 32}, SAE + BSF, seed 0 | 6 | 30M |
| P2 | sparsity selection by the rule of 03 §3 (τ_FVU 0.20, τ_dead 0.10), from P1's held-out reconstruction only | – | – |
| P3 | final checkpoint, featurizer seeds 1 and 2 at the selected l | 4 | 30M |
| P4 | **checkpoint chain, backward in training time:** steps 142000, 141000, ..., 1000, 512, 256, ..., 1, 0 (153 links). Each link is warm-started from the fit at the next-later checkpoint (the first from P1's seed-0 fit at the selected l) and trains on the first 5M training tokens | 2 per link | 5M |
| P5 | **cold-start references** at steps 0, 512, 4000 and 10000: fits from a fresh initialisation at the selected l | 2 per step | 30M |
| P6 | **null chain:** 10 warm-started links on the unchanged step-143000 model, starting from P1's fit | 2 per link | 5M |

- **Why backward.** The sparsity level and the dictionary are anchored at the trained model, where the concept
  geometry is known to exist, and a unit keeps its index along the chain, so "when does this unit start to carry
  the months" is a well-posed question. Consecutive late checkpoints differ little, which is what a warm start
  assumes.
- **Known weakness, with its check.** Early in training the model changes a lot between saved checkpoints, so a
  5M-token warm start may under-train there. P5 measures this: the warm-started and cold-started fits at the same
  step are compared (held-out FVU and U90). The plateau check (03 §4.1) flags under-trained fits.
- **P6** measures how much the support and the capture numbers drift from refitting alone.
- Every fit, state and metric is saved at every checkpoint on the Modal Volume `neuro240-results` under
  `featurizers_pythia_160m/`.

### 3.4 Metrics (03 §4.1 to §4.4, unchanged), per checkpoint and featurizer
Held-out FVU, dead fraction, plateau flag; statistical capture U90 / D90 and support S90 (primary), geometric
capture (secondary); circle present (C1, C2, C3) on the reconstruction restricted to S90; plane alignment θ_max.
Months and days. Trajectory additions:
- **support stability:** Jaccard of S90(t) with S90(143000);
- **featurizer formation step F_feat:** the rule of pre-registration 05 §6 (the first of 5 consecutive saved
  checkpoints that are CIRCLE) applied to the reconstruction restricted to S90 (statistical support).

## 4. Decision rules
- **Q2 at the final checkpoint:** the RQ2 decision table of 03 §5.4, with the 3 featurizer seeds as replicates
  (ALL / MAJORITY as in 03 §5.3). Months decide; days are a replication.
- **Q1:** per concept and featurizer, with F_raw from pre-registration 05 (all 154 checkpoints): **SAME** (lag 0),
  **LATER**, **EARLIER**, or **NEVER** (F_raw defined, F_feat undefined); lag = F_feat − F_raw in checkpoint-grid
  positions. A featurizer **tracks formation** if |lag| ≤ 1.
- **Validity of the trajectory.** A checkpoint's featurizer result counts only if the fit's held-out FVU ≤ 0.20
  and it is not flagged under-trained. If more than 20% of the checkpoints from F_raw onward fail this for a
  featurizer, its Q1 outcome is reported as **UNRELIABLE** instead of a lag.
- **Descriptive:** U90(t), D90(t), FVU(t), θ_max(t) and support stability for both featurizers; the share of
  CIRCLE checkpoints (raw) at which BSF_FEWER / SAE_FEWER / TIE holds (03 §5.2). Checkpoints of one chain are not
  independent, so no test is run across checkpoints.
- P5 and P6 are reported in full next to the chain; they change no outcome.

## 5. Compute (Modal, A100-40GB)
Estimated from the measured GPT-2 timing run of pre-registration 03 (0.060 s per SAE step and 0.048 s per BSF
step at batch 4,096, end to end): about 3 minutes of GPU per checkpoint link (both featurizers) and 13 minutes per
30M-token pair. P1 + P3 + P4 + P5 + P6 ≈ 10 GPU-hours, **about $25** including the container's CPU and memory and
the CPU-only metric jobs. This is an estimate until a Pythia timing run replaces it; the launcher prints the
worst case (the sum of job timeouts) before every launch and refuses without confirmation of that number. Budget
item `pythia_sae_bsf` in `COMPUTE_LEDGER.md`.

Order: timing/smoke run (smoke budget) → P1 → P3, P4, P5, P6. The GPU job saves each checkpoint's manifold points;
the manifold metrics run in CPU containers from the saved featurizer states.

## 6. Known limitations (stated in advance)
- One layer, one dictionary width, one model, one training run.
- A backward warm-start chain favours units that exist at the end of training. Structure present only early is
  seen through the P5 cold-start fits at four steps, not along the whole chain.
- 5M tokens per link may under-train (plateau check, P5).
- OpenWebText is not Pythia's training distribution.
- Fel et al. expect block sparsity to fit language less well than vision (docs/literature_check.md C1).

## Amendments
(none)
