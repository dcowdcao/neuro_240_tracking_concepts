# Pre-registration 03: Do SAEs or BSFs capture concept manifolds better, and what happens to the manifold in their spaces over training and fine-tuning?

**Status:** FROZEN 2026-11-29 (tag `prereg-03-frozen`), approved by David. The decisions of section 8 are
resolved in "Decisions at freeze" (Amendments section), which overrides the draft text where they differ. Any
later change goes in the **Amendments** section with a date and a reason, and must be made *before* the data it
affects are examined. No SAE or BSF had been fit to a trained or fine-tuned model at the freeze.

Written before any SAE or BSF was fit to a trained or fine-tuned model. The only executions so far (§10) are
unit tests on synthetic data, smoke tests on the **unmodified** base GPT-2 and on **untrained** tiny board models
(whose metric values were not printed or read), and step-time benchmarks on random tensors.

Authors: David Cao, Sophie Chen.

Design context: DESIGN_CHANGES #9 (SAE/BSF scope), #13 (BatchTopK and BSF descriptions corrected), #15 and
"15 (update): tier B+" (compute plan, adopted by David), pre-registration 01 (gate; Amendments 6, 9, 11) and
pre-registration 02 (board models). Code: `src/featurizers/`, `src/analysis/featurizer_manifold_metrics.py`,
`scripts/train_featurizers_on_gpt2.py`, `scripts/train_featurizers_on_board_checkpoints.py`,
`tests/test_featurizers.py`.

---

## 1. Questions

- **RQ2 (which featurizer captures the manifold better?).** For a concept whose representations form a known
  manifold, does a block-sparse featurizer (BSF) capture it in fewer dictionary units, in no more dimensions,
  and with its geometry better preserved, than a BatchTopK SAE with the same number of active dimensions?
  - GPT-2 small at L7: the month circle (primary) and the day-of-week circle (secondary), base model.
  - Board models (pre-registration 02): the 64 square representations, final checkpoint.
- **RQ4 (what happens to the manifold in SAE/BSF space over training and fine-tuning?).**
  - Boards: does the manifold appear in each featurizer's representation at the same checkpoint as in the raw
    activations (pre-registration 02's formation step)?
  - GPT-2: when fine-tuning moves the month geometry (gate outcome A/B/C), does the change show up in each
    featurizer's representation of the months, at every saved checkpoint up to the best checkpoint?

Prior expectations (stated, not tested as hypotheses): Fel et al. (2026a) argue that a BSF captures a concept
as one low-dimensional block; Bhalla et al. (2026) find that SAEs capture manifolds "suboptimally", through
many redundant, diluted atoms. Fel et al. also expect block sparsity to mismatch language, so a null for GPT-2
is plausible.

---

## 2. Design

### 2.1 Featurizers (`src/featurizers/`)
Both are the official implementations, behind one interface and one training loop, so that they differ only in
the model code.

| | BatchTopK SAE | Vanilla BSF |
|---|---|---|
| Code | SAELens 6.56.5 `BatchTopKTrainingSAE` (`training_forward_pass`, its AuxK, its threshold EMA), driven on in-memory tensors | goodfire-ai/block-sparse-featurizer @ `219f121` `bsf.VanillaBSF` (encoder, per-sample block TopK, tied init, decoder renormalisation), installed editable |
| Unit | latent (1 dimension) | block of 3 dimensions |
| Sparsity | k = mean active latents per sample over the batch (fixed; not learned) | l active blocks per sample (exactly) |
| Inference | learned threshold (SAELens's JumpReLU conversion) | per-sample block TopK |
| Dead-unit loss | SAELens AuxK: top d/2 dead latents reconstruct the residual | block AuxK: the same, with (d/2)/3 dead blocks (our addition; the repo has none, the paper has one) |

- **Matched active dimensions:** SAE k = 3 × l (`matched_featurizer_pair`).
- **Sizes (8×, DESIGN_CHANGES #15):** GPT-2 (d = 768): SAE 6,144 latents vs BSF 2,048 blocks × 3. Boards
  (d = 128): SAE 1,024 latents vs BSF 341 blocks × 3.
- **Shared recipe (both featurizers, every fit):**
  - inputs centred and scaled so E‖x‖² = d (the BSF paper's convention), normaliser fitted on a seeded sample of
    ≤ 262,144 training activations and stored with the fit;
  - Adam (β 0.9, 0.999); linear warm-up over 5% of steps, cosine decay to 0.1 × lr; gradient-norm clip 1.0;
  - batch 4,096; fp32; reconstruction loss = squared error summed over dimensions, mean over the batch;
  - AuxK coefficient 1/32 for both (Gao et al.; Bussmann et al.), dead window min(1,000, steps / 10) steps;
  - no denoising (the BSF repo's `snr = 0.1` is not used); lr 3e-4 (GPT-2) and 1e-3 (boards), fixed a priori.
- **Sparsity grids:** GPT-2 l ∈ {8, 16, 32} (k ∈ {24, 48, 96}); boards l ∈ {2, 4, 8} (k ∈ {6, 12, 24}).

### 2.2 Activations and manifold points
**GPT-2** (`src/featurizers/activation_caching.py`)
- Site L7 = `blocks.6.hook_resid_post` = `blocks.7.hook_resid_pre` (pre-registration 01, Amendment 6).
- Every model, base and fine-tuned, goes through the single loading path
  (`load_gate_checkpoint_hooked_transformer` in `src/models/load_gpt2_into_transformer_lens.py`: LoRA adapters
  merged, or `full_weights_fp32.pt` loaded, then `HookedTransformer.from_pretrained(..., fold_ln,
  center_writing_weights, center_unembed)`).
- Text: OpenWebText (`Skylion007/openwebtext`, streamed in dataset order), the corpus of the public
  `gpt2-small-res-jb` SAEs. If it cannot be opened, WikiText-103, then WikiText-2; the source used is recorded
  and a fallback is reported. The smoke test used OpenWebText.
- Sequences of 128 tokens: `<|endoftext|>` + 127 text tokens, documents joined by `<|endoftext|>`. The BOS
  position is excluded.
- Held-out set: the first 1M tokens (7,875 sequences). Training set: the next 30M tokens (236,221 sequences),
  from different documents. One token file (`token_sets.npz`) is built once and reused by every fit.
- Checkpoint fits train on the **first 5M** training tokens, the same tokens at every checkpoint.
- Manifold points: month (12) and day (7) centroids at the concept token over all 24 Step-0 templates
  (pre-registration 01 A.2), for the same model the featurizer was fit to.

**Board models** (pre-registration 02)
- Site: `blocks.0.hook_resid_pre`, pre-registration 02's primary site (§3.2 there). Contextual sites are a
  lead decision (§8), not in the plan.
- Training activations: every position ≥ 1 of 30,000 fresh random walks on the model's training graph
  (held-out edges excluded; 1.95M activations). Held-out: 3,000 further fresh walks. Both come from
  `SeedSequence([20261130, model seed])`, disjoint from all pre-registration 02 streams, and are the same at
  every checkpoint of a model.
- Manifold points: the 64 node representations from pre-registration 02's 2,000 validation walks (mean over
  the positions where the square is the current token, rows indexed by board position).

### 2.3 Schedule (tier B+, DESIGN_CHANGES "15 (update)")
**GPT-2**
| id | what | fits | tokens each |
|---|---|---|---|
| G1 | base model, sweep over l ∈ {8, 16, 32}, SAE + BSF, featurizer seed 0 | 6 | 30M (7,324 steps) |
| G2 | sparsity selection (§3), from G1's held-out reconstruction only | – | – |
| G3 | base model, featurizer seeds 1 and 2 at the selected l | 4 | 30M |
| G4 | base-model manifold metrics, seeds 0–2 | – | – |
| G5 | every saved checkpoint (steps 100, 200, …, `best_step`) of every gate run in a condition whose geometry moved (condition class SWAP or PARTIAL, any arm; pre-registration 01 Amendments 1c/3), all 3 seeds. Each fit is warm-started from the previous one in the run's chain, starting from the G1 seed-0 fit | 2 per checkpoint | 5M (1,220 steps) |
| G6 | null chain: the same warm-start chain on the **base** model, as long as the longest G5 chain | 2 per link | 5M |

If no condition moved (gate outcome D), G5 is run for one representative run only: T-full, April↔August,
seed 0, every checkpoint up to its `best_step`.

**Board models**
| id | what | fits |
|---|---|---|
| B1 | final checkpoint (step 20,000) of the 5 seed-0 models, l ∈ {2, 4, 8}, SAE + BSF, featurizer seed 0; 2,000 steps each | 30 |
| B2 | sparsity selection (§3) from the medians over the 5 models | – |
| B3 | all 54 checkpoints × 15 models at the selected l, SAE + BSF, **cold start**, featurizer seed 0 | 1,620 |
| B4 | featurizer seeds 1 and 2 at the final checkpoint of every model | 60 |

### 2.4 Seeds
- Featurizer seed s fixes the initialisation (`torch.manual_seed(s)` in a forked RNG), the batch order and the
  normaliser sample. Seed 0 is used for every trajectory fit, so checkpoints differ by the model, not the
  featurizer's randomness. Seeds 1 and 2 measure featurizer variability (G3, B4).
- Data: fixed token file (GPT-2); fixed featurizer walks per model (boards). Model seeds are those of
  pre-registrations 01 and 02.
- CPU runs are bitwise deterministic given the seed (tested). GPU runs are not bitwise reproducible; device,
  torch version, commit and dirty flag are recorded with every fit.

---

## 3. Sparsity selection (fixed before any manifold metric is computed)
One l is chosen per setting (GPT-2; boards) and used for every later fit of that setting. The rule reads only
held-out reconstruction (`select_matched_sparsity`):
1. the smallest l at which **both** featurizers have held-out FVU ≤ τ_FVU **and** dead fraction ≤ τ_dead;
2. else, among the l whose dead fractions both pass, the one with the smallest max(FVU_SAE, FVU_BSF);
3. else, the l with the smallest max(FVU_SAE, FVU_BSF). Ties go to the smaller l.

| setting | input to the rule | τ_FVU | τ_dead |
|---|---|---|---|
| GPT-2 | G1 (base model, featurizer seed 0) | 0.20 | 0.10 |
| Boards | B1, median over the 5 models per (l, featurizer) | 0.10 | 0.50 |

The board dead-fraction bar is lenient because the embedding site has only about 69 token + 66 position
directions for 1,024 latents. The scripts enforce the order: the manifold stage refuses to run without the
selection file. Every l of the sweep is reported in the results.

---

## 4. Metrics (`src/analysis/featurizer_manifold_metrics.py`)
A **unit** is an SAE latent (1 dimension) or a BSF block (3 dimensions).

### 4.1 Reconstruction quality
- **Held-out FVU** = Σ‖x − x̂‖² / Σ‖x − x̄‖² on the held-out activations, in inference mode (invariant to the
  input normaliser).
- **Dead fraction** = fraction of units never active on the held-out activations.
- Mean active units and dimensions per sample.
- **Plateau check:** the held-out FVU is logged at 10 points per fit (GPT-2) or 5 (boards). A fit is flagged
  *under-trained* if its FVU fell by more than 2% (relative) over the last 20% of its steps. Flagged fits are
  reported and kept; a headline claim that depends on a flagged fit says so.

### 4.2 Manifold capture (Bhalla et al. 2026, `sae-manifold` @ `f2632dd`, `subspace_capture.py`)
Inputs: the manifold points (§2.2) in the featurizer's normalised space, the effective decoder atoms (units ×
unit size × d), and the units' mean codes over the same occurrences.
- **Statistical capture (primary):** Bhalla's `find_support_greedy_codes` (imported) for the SAE; its block
  version for the BSF. Each step adds the unit whose centred mean-code contribution most reduces the residual.
  It measures what the featurizer *uses* to represent the concept.
- **Geometric capture (secondary):** Bhalla's `find_support_greedy` (imported) for the SAE; its block version
  for the BSF (a block's span in place of one atom; with 1-d blocks it reproduces Bhalla's selections, tested).
  It measures whether the dictionary *spans* the manifold, whether or not those units fire on it.
- Readouts per method, up to 64 units:
  - **U90** = units needed to explain ≥ 90% of the centred points' variance (65 if not reached);
  - **D90** = U90 × unit size (dimensions);
  - the support S90 (those units) and the full curve.
- Baselines: PCA dimensions to 90% (the linear optimum), and U90 of a random Gaussian dictionary with the same
  shape (mean over 5 seeds).

### 4.3 Geometry preservation
The concept's geometry tests are rerun on the featurizer **reconstruction restricted to S90** (codes outside it
zeroed; Engels et al.'s cluster reconstruction), mapped back to raw units, next to the raw activations and the
full reconstruction. Primary: the statistical support; secondary: the geometric support.
- **Months / days:** criteria C1–C3 of pre-registration 01 A.4, as a single test on all 24 templates:
  - C1: Spearman ρ_cyc with p < 0.05 (10,000 label permutations; exact enumeration for days);
  - C2: 95% template-bootstrap CI of ρ_cyc − ρ_lin excludes 0 (2,000 resamples);
  - C3: leave-one-value-out circular probe error < 45° with permutation p < 0.01 (1,000 permutations).
  - **Circle present** = C1, C2 and C3 pass. Continuous: ΔC3 = C3(restricted) − C3(raw) and Δρ_cyc.
  - Computed in exact span coordinates of the points (`coordinates_in_centered_span`). This leaves every C1–C3
    statistic unchanged (tested) and avoids a LAPACK non-convergence on rank-deficient reconstructions.
- **Boards:** pre-registration 02 §4.1 (and §4.2 for glued boards), 1,000 node permutations and 1,000 node
  bootstraps:
  - **SELECTED** = margin > 0, bootstrap lower bound > 0, p ≤ 0.01;
  - seam-pair SELECTED likewise.
  - Continuous: margin(restricted) − margin(raw).

### 4.4 Block–circle-plane alignment (months, days)
- Principal angles between the span of the first S90 block (BSF; 3 dimensions) or of the first 3 S90 atoms
  (SAE; dimension-matched; the first 2 atoms also reported), and:
  - (a) the **circle-probe plane**: the column span of the C3 ridge map to (cos, sin) on the raw activations,
    with α by the Amendment 1f rule;
  - (b) the **encoding plane**: the least-squares fit of the centred centroids on (cos, sin).
- Readout: the largest principal angle θ_max (0° = the plane lies inside the unit span).

### 4.5 Trajectory metrics (RQ4)
- **Boards** (B3), per checkpoint and featurizer: U90/D90 (both methods), held-out FVU, SELECTED on the
  restricted reconstruction.
  - **Featurizer formation step** F_feat: pre-registration 02's §4.3 rule (SELECTED at s and at every later
    checkpoint) applied to the restricted reconstruction.
  - Compared with the raw formation step F_raw from the pre-registration 02 analysis. **Lag** = F_feat − F_raw,
    in checkpoint-grid positions.
- **GPT-2** (G5), per checkpoint and featurizer: U90/D90, held-out FVU, circle present on the restricted
  reconstruction, θ_max, and **support stability** (Jaccard of S90(t) with S90(base); unit identity survives
  warm starts).
  - **Featurizer-space swap metrics:**
    - The base plane is the C3 probe plane fitted on the **base** model's restricted reconstruction (G1 seed-0
      featurizer, its S90, α by the Amendment 1f rule).
    - At checkpoint t, the centroids of t's restricted reconstruction (featurizer fit at t, its own S90) are
      projected into that fixed plane.
    - From that projection: S, per-month fractions (S_a, S_b), order flip and distance ratio R, exactly as the
      gate (pre-registration 01 B.5, Amendments 1c and 3).
  - **Featurizer noise band** B_feat = the largest per-month fraction along the null chain G6. Featurizer-space
    classes use the gate's thresholds with B_m replaced by max(B_m, B_feat).
  - *Status:* the featurizer-space swap computation (it reuses the gate's functions) is specified here. It is
    implemented when G5 data exist, before they are analysed. Everything else in §4 is implemented and tested.

---

## 5. Comparison rules and decision tables

### 5.1 Replicates
- **GPT-2 base:** 3 featurizer seeds (G1/G3) × the month circle (decides) and the day circle (reported).
- **Boards:** the 15 models at the final checkpoint, featurizer seed 0 (decides); seeds 1–2 (B4) reported as
  variability.
- Valid replicates only: a board model must be behaviourally valid (pre-registration 02 §4.6). The concept's
  raw geometry must be present at that model: circle present (months) or own topology SELECTED (boards).
  Replicates whose raw geometry is absent are reported, but cannot support "preserves geometry".

### 5.2 Per-replicate comparisons (statistical capture unless stated)
- **Compactness (units):** BSF_FEWER if U90_BSF < U90_SAE; SAE_FEWER if U90_SAE < U90_BSF; else TIE.
- **Dimension efficiency:** BSF_LEANER if D90_BSF < D90_SAE; SAE_LEANER if D90_SAE < D90_BSF; else TIE.
- **Geometry preservation:** a featurizer PRESERVES the geometry if its restricted reconstruction passes the
  concept's test (circle present; own topology SELECTED, and own gluing SELECTED for glued boards).

### 5.3 Aggregation
- **GPT-2:** a direction holds if it holds in all 3 seeds (ALL) or in 2 of 3 (MAJORITY).
- **Boards:** a two-sided exact sign test over models, ties excluded, α = 0.05 (≥ 12 of 15 in one direction
  when there are no ties). INSUFFICIENT if fewer than 6 models are untied.

### 5.4 RQ2 decision table (per setting; the first row that applies)
| outcome | condition | interpretation |
|---|---|---|
| **Q** quality failure | at the selected l, either featurizer's median held-out FVU > τ_FVU, or a majority of its decisive fits are flagged under-trained | No RQ2 claim. Reconstruction and capture are reported descriptively. |
| **B1** BSF better | compactness favours BSF (ALL for GPT-2; significant for boards), D90 does not favour the SAE, and BSF PRESERVES in at least as many replicates as the SAE | The BSF captures the manifold in fewer units without using more dimensions, and keeps its geometry at least as well. |
| **B2** BSF groups, SAE leaner | compactness favours BSF, but D90 favours the SAE | The BSF's advantage is grouping: the manifold sits in fewer units but more dimensions. Not an efficiency win. |
| **S** SAE better | compactness favours the SAE, or (compactness TIE/not significant and D90 favours the SAE and the SAE PRESERVES in more replicates) | Dilution is not evident at this width; the SAE is at least as compact. |
| **E** equivalent | none of the above | No difference resolvable with these replicates. |

- **Qualifiers, always reported:** geometric-capture results (secondary); "preserves only in BSF/SAE" when one
  preserves and the other does not; MAJORITY-only patterns for GPT-2.
- **Months decide for GPT-2;** days are a replication. Disagreements are flagged.

### 5.5 RQ4 decision rules
**Boards.** Per model with F_raw defined, per featurizer:
- **SAME** (lag 0), **LATER** (lag > 0), **EARLIER** (lag < 0), or **NEVER** (F_raw defined, F_feat
  undefined).
- A featurizer **tracks formation** if |lag| ≤ 1 checkpoint in a majority of the models with F_raw defined.
- **SAE vs BSF:** an exact sign test on |lag_SAE| vs |lag_BSF| over models, ties excluded, α = 0.05.
  INSUFFICIENT below 6 untied models.
- **Descriptive:** U90(t) trajectories; the Spearman correlation over checkpoints between U90_stat(t) and the
  raw RSA margin(t), per model.

**GPT-2** (only if some condition moved). Per moved condition, featurizer and seed, the featurizer-space class
at `best_step` (§4.5) is compared with the raw class:
- **TRACKS:** the classes match in all 3 seeds;
- **PARTIALLY TRACKS:** they match in 2 of 3;
- **MISSES:** otherwise. A featurizer-space class of NONE while the raw class is SWAP or PARTIAL is reported as
  "change not visible in featurizer space".

Also reported: S_feat(t) against S_raw(t) at every checkpoint, support stability, and U90(t). Under outcome D
(only the representative run), these are descriptive.

### 5.6 Reporting
- Every fit, sweep value, seed, checkpoint and metric is reported, including results that contradict a
  decision.
- Each result file records provenance (commit, dirty flag, device, text source).

---

## 6. Compute and cost plan

**These are estimates.** Laptop numbers were measured (Apple M4, torch 2.15). A100/L4 numbers are
extrapolations and must be replaced by a Modal timing run before David's "go".

### 6.1 Measured on the laptop
| item | MPS | CPU |
|---|---|---|
| GPT-2 SAE step (batch 4,096; 6,144 latents; k = 48) | 323 ms | 607 ms |
| GPT-2 BSF step (2,048 × 3; l = 16) | 186 ms | 309 ms |
| GPT-2 forward to L7 | 8.6k tokens/s | 3.9k tokens/s |
| Board SAE step (1,024; k = 12) | 38 ms | 70 ms |
| Board BSF step (341 × 3; l = 4) | 18 ms | 23 ms |
| Board featurizer walks + caching (30,000 walks, 1.95M activations; untrained full-size model) | – | 17 s |

| item | time |
|---|---|
| C1–C3 at full counts, per variant (CPU) | months 16 s, days 4.4 s |
| Capture (both greedy methods) per featurizer and concept | 6–9 s |
| Board metrics per featurizer (4 variants + seam, 1,000/1,000; CPU) | 4.5 s |
| GPT-2 smoke test (all four stages, tiny) | 35–37 s |
| Board smoke test | 1–3 s |

### 6.2 Extrapolation
**Assumptions:** an A100 runs featurizer steps 5–10× faster than the M4 GPU and the L7 forward at ≈ 100k
tokens/s (fp32 FLOP estimate). Board steps are overhead-bound, about 4–6 ms per step on any datacentre GPU.
Prices: A100-40GB $2.10/h, L4 $0.80/h (docs/literature_check.md §D).

| block | A100 time | cost |
|---|---|---|
| GPT-2 base, G1 + G3 (5 SAE/BSF pairs × 30M tokens; about 16–22 min per pair) | 1.4–1.9 h | $3–4 |
| GPT-2 checkpoints, G5 + G6 (3–4 min per pair at 5M tokens) | depends on the gate (below) | |
|   low: 2 moved conditions × 3 seeds × 3 checkpoints = 18 pairs (+ 3 null) | ≈ 1.2 h | ≈ $2.5 |
|   mid: 6 × 3 × 4 = 72 pairs (+ 4 null) | ≈ 4.4 h | ≈ $9 |
|   high: 12 × 3 × 6 = 216 pairs (+ 6 null) | ≈ 13 h | ≈ $27, **over the cap** |
| Boards, B1 + B3 + B4 (855 pairs × 30–50 s) | 7–12 h | A100 $15–25; **L4 $6–10** |

- **Totals:** low ≈ $11–17 and mid ≈ $18–23 (boards on L4), against the `sae_bsf` cap of $25. The tier B+
  figure of $12–18 holds for the low scenario only.
- Calendar metrics (≈ 1.5 min of CPU per featurizer and checkpoint) run in CPU containers or on the laptop.
- Boards can instead run on the laptop: about 33 h, $0.

**Pre-registered cost guard.**
- Before G5, the number of checkpoint pairs is computed from the gate results and priced with the timing run.
- If the estimate exceeds the remaining `sae_bsf` cap, G5 uses steps 200, 400, … plus `best_step` (every
  other checkpoint), and then, if still over, seed 0 only. David is told before either reduction.
- The 2× stop rule of COMPUTE_LEDGER.md applies.

**Cost reductions (not yet built; each needs a smoke test):**
- train each SAE/BSF pair on one shared activation stream (saves one GPT-2 forward per pair, about 25–40%);
- bf16 for the GPT-2 forward only;
- boards on L4 or on the laptop.

---

## 7. Required before the first fit
1. Review of this document by the lead and David; freeze commit and tag; `.venv/bin/python -m pytest -q` passes
   at that commit.
2. G5 needs the gate's pre-registered decision (which conditions moved); B needs the completed board campaign
   and its pre-registration 02 summary (F_raw). Manifold metrics of trained models are not viewed before then.
3. A Modal timing run (smoke budget, ≤ $1) replaces §6.2's extrapolations. Then David's "go" for the Modal
   part. The `bsf` package must be in the Modal image (it is not on PyPI; install from the pinned clone).
4. Non-smoke runs start from a clean tree (the scripts refuse otherwise).

---

## 8. Decisions left to the lead / David (RESOLVED at the freeze: see "Decisions at freeze" under Amendments)
1. τ_FVU and τ_dead (§3), and the sparsity grids.
2. Statistical capture as primary and geometric as secondary (§4.2).
3. Boards: cold-start fits at every checkpoint (planned) or a warm-start chain like GPT-2.
4. Boards: the primary site only (planned) or also the two contextual sites (3× the board cost).
5. AuxK coefficient 1/32 for both featurizers, vs the paper's α = 1/l for the BSF.
6. Negative-control trajectories in featurizer space (seed-matched NC runs) in addition to the null chain
   (about 2× G5).
7. The pretrained `gpt2-small-res-jb` SAE (DESIGN_CHANGES #15 "free reference point"): a capture/preservation
   reference at the base model. It needs a small wrapper (not built).

---

## 9. Known limitations (stated in advance)
- **Width:** 8× dictionaries only. Feature splitting and merging depend on width (Bhalla et al.), so results
  speak for this width.
- **Featurizer variants:**
  - one block size (3) and the Vanilla BSF only (the paper's headline is the Grassmannian BSF);
  - BatchTopK only (no Matryoshka).
- **Matching:**
  - k is matched to 3l on average (BatchTopK) but exactly per sample for the BSF;
  - units are not dimension-matched, so both U90 and D90 are reported.
- **Recipe:**
  - one shared recipe with a fixed lr, no per-featurizer tuning;
  - neither repository's defaults are used (BSF repo: denoising, OneCycle, lr 4e-4; SAELens trainer);
  - block AuxK is our addition.
- **Few points:**
  - capture is measured on 12 or 7 centroids (calendar) or 64 nodes (boards);
  - the 90% threshold is a convention, so full curves are reported;
  - greedy pursuit is not optimal.
- **Restricted reconstructions** follow Engels et al. They keep only the support's codes, which were computed
  with every unit present.
- **GPT-2 trajectories:**
  - warm starts make each fit path-dependent; the null chain measures featurizer drift on an unchanged model;
  - 5M tokens per checkpoint may under-train (plateau check, §4.1).
- **Data:**
  - OpenWebText is read in dataset order (the first ≈ 31M tokens), mitigated by buffer shuffling;
  - the GPT-2 analysis is at one layer (L7).
- **Board embedding site:** its activations are low-diversity (token + position embeddings), so featurizers may
  reconstruct it almost trivially. The site was chosen for pre-registration 02's reasons, not for this
  comparison.
- **Prior:** Fel et al. expect block sparsity to fit language poorly. A GPT-2 null is uninformative about
  vision-style manifolds.

---

## 10. Design-time validation (no trained model involved)
- **Synthetic planted circle** (`tests/test_featurizers.py`): d = 24. Half the samples lie on a circle of radius
  2 in a random 2-D plane; the other half are one of 16 random directions × U(1, 2); noise SD 0.05. The
  dimension-matched pair is SAE 64 latents, k = 3, vs BSF 21 × 3, l = 1, trained 1,500 steps.
  - Held-out FVU: SAE 0.017, BSF 0.022.
  - U90, geometric: SAE 2 atoms, BSF 1 block. Statistical: SAE 6 atoms, BSF 1 block.
  - θ_max to the circle plane: BSF top block 0.9°; SAE top 3 atoms 3.9°.
  - In earlier calibration runs (3 data seeds, 800–1,500 steps), statistical U90 was 4–5 atoms for the SAE and
    1–3 blocks for the BSF. In dimensions the BSF's advantage shrinks (D90: 3–9 vs 4–5), which is why D90 is
    co-reported.
- **Implementation checks:**
  - the block greedy with 1-d units reproduces Bhalla's `find_support_greedy` and `find_support_greedy_codes`;
  - the wrappers use the official encoders (codes and reconstructions match);
  - warm starts restore the exact state;
  - training is deterministic given the seed (CPU) and leaves the global RNG untouched;
  - matched active dimensions hold empirically (BatchTopK mean k; exactly l blocks per sample);
  - span coordinates leave C1–C3 unchanged.
- **GPT-2 checks:** L7 caching has shape [sequences × 127, 768] and equals `blocks.7.hook_resid_pre`; the
  streaming source serves exactly the cached activations; identity gate checkpoints (LoRA with B = 0, fp32
  base weights) reproduce base activations within 1e-5; a random LoRA saved to disk equals the in-memory merge.
- **Boards:** caching on an untrained model matches `extract_node_token_representations`; featurizer walks
  avoid held-out edges and are deterministic.
- **Smoke tests:** both scripts' `--smoke-test` ran end to end, on CPU and MPS, on the unmodified base GPT-2 and
  an untrained tiny board model. Their metric values were not printed or read.

---

## Amendments

### Decisions at freeze (David, 2026-11-29; made before any SAE/BSF was fit to a trained or fine-tuned model)
All in raw-activation terms of pre-registration 01 / 02 results that were already public: the gate decision
(pre-registration 01, outcome F with a sub-case not pre-specified) and the board summary (pre-registration 02,
outcome M) were known; no featurizer metric of any trained model had been computed.
1. **Sparsity bars and grids (section 3): as drafted.** GPT-2: tau_FVU 0.20, tau_dead 0.10, l in {8, 16, 32}.
   Boards: tau_FVU 0.10, tau_dead 0.50, l in {2, 4, 8}.
2. **Capture (section 4.2):** statistical capture (from codes) is primary; geometric capture (decoder) secondary.
3. **Boards: deferred.** The board models of pre-registration 02 did not form a map at the embedding site
   (outcome M; only flat_grid selects its own board), so RQ2/RQ4 on boards (B1-B4) are postponed until a board
   model forms a map (pre-registration 05, map-forcing, in preparation). They will be added by amendment before
   any board featurizer is fit. If that never happens, B1-B4 run on flat_grid only. Decision 3 (fit chain) and
   decision 4 (sites) are taken then; the drafted defaults (warm-start chain, embedding site) are the plan.
4. **AuxK coefficient:** 1/32 for both featurizers.
5. **Training data: pure OpenWebText as drafted** (no calendar-enriched mixture).
6. **G5, the fine-tuning checkpoints (replaces the "condition class SWAP or PARTIAL, all 3 seeds" rule):** under the
   adopted Amendment 3 no gate condition is SWAP or PARTIAL, yet every April-August treatment moved both months
   partway and the day circle was scrambled. G5 therefore uses **seed 0** of five treatment runs, at every saved
   checkpoint 100, 200, ..., `best_step` (weights exist at every checkpoint, pre-registration 01 Amendment 11):
   T-lora4 (to step 300), T-lora16 (200), T-lora64 (500), T-full (700) on april_august, and T-lora16 on
   tuesday_friday (500): 22 checkpoints.
7. **Negative-control chains (decision 6): yes.** Seed 0 of the four real-calendar controls, every checkpoint to
   their final step: NC-true-full months (700), NC-true-lora64 months (500), NC-true-full days (400),
   NC-true-lora64 days (400): 20 checkpoints. They give a noise band for every featurizer-space trajectory metric.
8. **G6 null chain:** the same warm-start chain on the base model, 7 links (the longest G5 chain).
9. **Pretrained SAE reference (decision 7): yes**, `gpt2-small-res-jb` at `blocks.7.hook_resid_pre` (= L7), base
   model only, capture and preservation metrics; it needs a small wrapper, built and tested before G4.
10. **Labels:** every result of this pre-registration is labelled by representation space
    (`raw_activations`, `sae_batchtopk`, `bsf_vanilla`, `sae_pretrained_jb`); all earlier figures, videos and
    metrics are `raw_activations`.

Fit count: G1 6 + G3 4 base fits (30M tokens each); G5 44 + controls 40 + G6 14 checkpoint fits (5M tokens each,
warm-started). The section 6 cost guard and the 2x stop rule apply; the Modal timing run (section 7.3) precedes
any "go".

### Amendment 1 (2026-11-29): measured timings replace the section 6.2 extrapolation (cost only; no data examined)
The Modal timing run (section 7.3; app ap-jksZ5HFrM8p7AaYbHEjDgQ, $0.25 actual, smoke budget) measured the A100
speeds in `results/featurizers_gpt2_timing/timing_run.json`. `scripts/build_featurizer_cost_table.py` turns them into
the cost table that replaces section 6.2: total typical $14.32, worst case $23.42 (G4 is a CPU job, $0.13 worst case).
The cost model predicted the two checkpoint fits it measured to within 1-3%. One measured value is unphysical (the
BatchTopK SAE step at l = 8 is -3.0 ms after subtracting the forward pass, i.e. timing noise); it affects only the
l = 8 estimate, and the worst case is set by l = 32. No featurizer was fit to a trained model and no metric was
computed or read. Blocks are launched separately, each checked against the remaining `sae_bsf` cap ($25).

### Amendment 2 (2026-11-30): boards on the map-forcing models (pre-registration 07)
**Status: FROZEN** (2026-11-30, David: "please do that then. you have my permission to run the job on modal"; tag `prereg-03-amendment-2-frozen`). Committed after the timing run (untrained step-0 models only) and before any board featurizer was fit to a trained model.
The fitting scripts refuse to run until this section is committed in final form
(`scripts/train_featurizers_on_board_checkpoints.py`, `board_amendment_status`).

**Why now.** Decision 3 at freeze deferred B1-B4 until a board model forms a map at the embedding site, to be added
by amendment before any board featurizer is fit. Pre-registration 07 (map-forcing by sparse observation; FROZEN, tag
`prereg-07-frozen`) trained 15 models whose maps form at that site. Its pre-registered raw-activation summary
(`results/board_map_forcing_8x8/preregistered_summary/`) is public:
- all 15 models are behaviourally valid;
- own topology SELECTED at step 20,000 for flat_grid (3/3), torus (3/3) and cylinder (seeds 0 and 2);
- Möbius and Klein bottle are not SELECTED (argmax class "gluing_confused" in 5 of 6, "gluing_omitted" in 1);
- formation steps F_raw exist for the same 8 models.

**Known when this was written.** Only that raw-activation summary. No SAE or BSF has been fit to a trained board
model, and no featurizer metric of a trained board model has been computed. The only board fits so far are timing
fits on the **untrained** step-0 checkpoints (the random initialisation). They were written outside `results/`, their
metric values were not printed or read, and they were deleted.

This amendment settles what decision 3 left open. Everything else in sections 2-5 and the Decisions at freeze stays as
frozen.

1. **Models.** The 15 map-forcing models of pre-registration 07 (`configs/board_map_forcing_8x8.yaml`): five
   topologies × seeds 0, 1, 2. They replace "the board models (pre-registration 02)" wherever sections 1-5 use the
   phrase. B1 fits the 5 seed-0 models, and B2 takes medians over them (section 3).
   - **Out of scope:** the 15 dense-walk models of pre-registration 02 (no map at the site; decision 3's flat_grid-only
     fallback is not used) and the GPT-2 board models of pre-registration 10 (LoRA on GPT-2, d = 768; the section 2.1
     board sizes are for d = 128). The scripts refuse other board experiments.
2. **Site (decision 4): `blocks.0.hook_resid_pre` only.** This is pre-registration 07's primary site (its section 3.2,
   unchanged from pre-registration 02), the planned option of section 8 item 4, and the "embedding site" of decision 3
   at freeze. No contextual sites, and none of pre-registration 07's current-location sites.
3. **Checkpoints: all 54 saved checkpoints of every model.** These are steps 0, 10, 20, 30, 50, 75, 100, 150, 200, 300,
   400, 500, 750, 1,000, 1,250, 1,500, 1,750, 2,000, then every 500 to 20,000 (pre-registration 07 section 2.5), as in
   the B3 row of section 2.3. "Final checkpoint" means step 20,000. The weights are the campaign's own: 810 files,
   1.38 GB, copied read-only from the Modal Volume `neuro240-results` (`board_runs/board_map_forcing_8x8/<model>/checkpoints/`).
4. **Fit chain (decision 3): a cold start at every checkpoint, as in section 2.3.** Featurizer seed 0 for B3, the same
   seed at every checkpoint (section 2.4).
   - **The conflict.** Decision 3 at freeze calls "the drafted defaults (warm-start chain, embedding site)" the plan,
     but the board default drafted in this document is a cold start. Section 2.3's B3 row says "cold start". Section 8
     item 3 lists "cold-start fits at every checkpoint (planned)" against "a warm-start chain like GPT-2". The
     warm-start chain is GPT-2's G5 design.
   - **The reading.** We read "warm-start chain" in decision 3 as a slip for the drafted default, which is the cold
     start. Four reasons:
     - (a) Decision 3 leaves the fit chain to this amendment and names the drafted defaults as the plan. The only board
       default drafted anywhere is the cold start. The frozen fit count (1,620 B3 fits of 2,000 steps), the plateau
       check (5 held-out evaluations per fit) and the section 6 cost lines are all written for cold-start fits.
     - (b) A board warm-start chain was never specified: there is no board link length (G5's 5M-token links have no
       board analogue). Adopting one would mean choosing a new parameter now, after pre-registration 07's raw results
       are public.
     - (c) Cold starts make each checkpoint's fit independent of the earlier ones. The lag F_feat − F_raw then measures
       the model, not the history of a chain (section 2.4: "checkpoints differ by the model"; section 9 lists the
       path dependence of warm starts as a limitation).
     - (d) On the laptop a warm-start chain costs the same unless its links are shortened, which would again be a new
       choice.
   - **Consequence.** Section 4.5's support stability stays a GPT-2-only metric, as drafted.
5. **Featurizer data in the models' own format** (needed because pre-registration 07 changed the input format).
   - The node paths are exactly those of section 2.2: 30,000 training and 3,000 held-out fresh walks from
     `SeedSequence([20261130, model seed])` (children 0-1), avoiding held-out edges.
   - Each model sees them in its training format. Every intermediate square is shown with p = 0.5; the start and final
     squares are always shown. The observation masks come from children 2-3 of the same stream, which is disjoint from
     every pre-registration 02 and 07 stream.
   - Sequences are right-padded with the BOS id. Activations are every position ≥ 1 except padding (about 49 per walk
     instead of 65), so about 1.46M training activations instead of 1.95M. The walks are the same at every checkpoint
     of a model.
   - Manifold points: the 64 node representations from pre-registration 07's 2,000 sparse validation walks (its
     section 3.1), the representations its own summary is computed on.
   - The board model's forward pass (caching) always runs on the CPU (TransformerLens warns that MPS may be silently
     incorrect with torch 2.15). At this site it is a token plus position embedding.
6. **Raw-activation references.**
   - **F_raw** is pre-registration 07's formation step (`per_model/<model>.json`, `q2.formation_step`): pre-registration
     02's section 4.3 rule at the primary site.
   - **Raw geometry present** (section 5.1) is that file's `q1.selected`. **Behavioural validity** is its `valid`.
   - **RQ2.** The compactness and D90 sign tests run over the behaviourally valid models (15). "PRESERVES in at least as
     many / more replicates" counts only the models with raw geometry present (8), as the GPT-2 decision code does for
     seeds.
   - **RQ4** runs over the 8 models with F_raw defined. Power, stated in advance: the |lag| sign test reaches α = 0.05
     only with 8 of 8 untied models in one direction (p = 0.008; 7 of 8 gives p = 0.07). "Tracks formation" needs
     |lag| ≤ 1 in at least 5 of the 8.
7. **Devices: Modal A100s (David, 2026-11-30: "lets do on A100s instead, parallelized").**
   - Every board featurizer fit runs on an NVIDIA A100-40GB (CUDA) on Modal. A model's fits are never mixed with CPU
     or MPS fits. The board model's forward pass (activation caching) stays on the container's CPU, as in item 5.
   - In every container, before the first fit, the same check as drafted for MPS is run for CUDA against the CPU
     (`src/featurizers/featurizer_device_equivalence.py`, random inputs, no model). The forward reconstruction must
     agree within 1e-4, and a 20-step loss trajectory within a relative 1e-3. The job refuses if it fails, and the
     result is stored in the launch record.
   - Every fit records its device, torch version, commit and dirty flag (section 2.4). The container has no git
     checkout, so the commit is the launcher's, which is collected on a clean committed tree
     (`NEURO240_RUN_PROVENANCE_JSON`).
   - **Weights.** Every fit's featurizer weights are saved: B3/B4 under `featurizer_states/` and, new, the B1 sweep fits
     under `sweep_featurizer_states/`.
8. **Unchanged, as frozen.**
   - The section 2.1 recipe and sizes: SAE 1,024 latents, BSF 341 blocks × 3, lr 1e-3, batch 4,096, 2,000 steps per
     fit, AuxK 1/32 (decision 4).
   - Featurizer seed 0 for B1 and B3, and seeds 1 and 2 for B4 at the final checkpoint.
   - Section 3's rule with tau_FVU 0.10, tau_dead 0.50 and l ∈ {2, 4, 8} (decision 1).
   - Section 4's metrics, with 1,000 permutations and 1,000 bootstrap resamples. Statistical capture is primary
     (decision 2).
   - The board rules of sections 5.1-5.5. Every output is labelled `sae_batchtopk` or `bsf_vanilla` (decision 10).
   - Fits: B1 30, B3 1,620, B4 60, so 1,710 fits (855 SAE/BSF pairs).
9. **Decision code, committed with tests before any fit:** `src/analysis/sae_vs_bsf_board_preregistered_decision.py`
   (entry point `scripts/decide_sae_vs_bsf_board_outcome.py`; tests on synthetic data). Its literal readings are listed
   in its `INTERPRETATION_CHOICES` and written into every output. The main ones:
   - a direction "favours" a featurizer iff p < 0.05, and fewer than 6 untied models counts as not significant;
   - row Q's decisive fits are the 15 final-checkpoint, featurizer-seed-0 fits;
   - preservation on a glued board needs own gluing SELECTED as well;
   - NEVER counts as an infinite |lag|.

   Also reported, descriptive only:
   - every outcome without pre-registration 07's pilot-overlap models (flat_grid seed 0, torus seed 0), as its
     decision at freeze 2 does;
   - the RQ2 table over the 8 models with raw geometry only;
   - the RQ2 table with featurizer seed 1 and with seed 2 (B4).
10. **Compute (cost only; no data examined).** On Modal, `modal_apps/run_featurizers_on_modal.py --experiment
    prereg03_boards` (plan: `src/featurizers/board_modal_launch_plan.py`). The schedule is unchanged; only where it
    runs changes.
    - **Jobs.** Each job is one A100-40GB container with 8 cores and 32 GiB, running several processes of
      `scripts/train_featurizers_on_board_checkpoints.py` at once.
      - **B12:** B1 for the 5 seed-0 models in parallel, then B2 (the selection) once.
      - **B34:** ten chunks of 81 (model, checkpoint) pairs, launched after B12, at most 10 GPUs at once. Each chunk's
        pairs are split round-robin over P processes. A process whose checkpoints include step 20,000 also fits B4
        there.
    - **Resumable.** A finished fit is never redone. The volume is committed every 60 s, and the launch is detached, so
      a laptop that sleeps cannot stop the jobs.
    - **Timing run first (the smoke test).** It runs on the untrained step-0 checkpoints only, at the real sizes on
      CUDA, with 1, 2 and 4 processes per A100. It measures the per-pair time and picks P. Its outputs are written
      outside the real results folder, and no metric value is printed or read.
    - **Estimate before the timing run** (extrapolated from section 6.2's assumption): about $12 typical and $20
      worst case for B1-B4; about 40 min wall clock; timing run $1.82 worst case.
    - **Measured** (the timing run, $0.59; `results/featurizers_board_timing/modal_a100_timing_run.json`): per (model,
      checkpoint) per process 23.5 s with 1 process, 34.6 s with 2, 56.7 s with 4. Four processes per A100 give the
      highest throughput (0.071 pairs per second). The real run: $10.15 typical, $17.03 worst case, about 25 min wall
      clock.
    - **Budget item:** `board_sae_bsf`, cap $35 (proposed). The measured estimate goes to David before the go.
    - **Laptop timing**, for the record (`results/featurizers_board_timing/laptop_timing_summary.json`, untrained
      step 0, l = 4, one MPS process): SAE fit 49-51 s, BSF fit 18-19 s, metrics 3.3-3.7 s per featurizer, caching
      8-9 s per checkpoint. The local runner (`scripts/run_board_featurizer_schedule_locally.py`, about 9-11 h)
      remains as a fallback.
