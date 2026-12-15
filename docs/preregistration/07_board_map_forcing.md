# Pre-registration 07: Map-forcing with sparse-observation board walks (8×8)

**Numbering note (2026-11-29):** drafted as "pre-registration 05"; renumbered 07 before freezing because
`05_pythia_calendar_circle_formation.md` (committed earlier, frozen) already holds 05. No content changed.

**Status: FROZEN 2026-11-29, approved by David** with all seven recommendations of §10; they are recorded in
**Decisions at freeze** below. `preregistered: true` is set in `configs/board_map_forcing_8x8.yaml` in the freeze
commit. The lead tags that commit (suggested tag: `prereg-07-frozen`; not created by the drafting session). Any later
change goes in the **Amendments** section, with a date and a reason, and must be made *before* the data it affects
are examined.

**Pending the validity check (decision at freeze 3).** Before the campaign, mobius and klein_bottle are trained once
each at seed 100 (not an experiment seed), with the full 20,000 steps, and only their behaviour is read. **If either
fails behavioural validity (final seen-move validation accuracy < 0.90, §4.6), or CUDA does not match CPU (§2.6), the
lead stops and asks David before the campaign.** The launcher enforces this: the campaign is refused unless the
latest validity-check record passed.

**Device change from the draft: the campaign runs on Modal A100 GPUs (CUDA), not on the laptop's MPS (§2.6).**

**The design was informed by an exploratory pilot** (§9; `results/exploratory/board_map_forcing_pilot/summary.md`):
6 runs on flat_grid and torus, seed 0, 10,000 steps, with p = 0.5 and 0.25 at 2 layers and p = 0.25 at 4 layers.
The pilot was used to choose the observation probability, the depth and the step budget (§2), and it showed us
held-out accuracy and geometry for those two boards. It was **not** used to set any threshold or decision rule:
all of those are copied from pre-registration 02. The pilot's numbers are exploratory and are not results of this
study.

Authors: David Cao, Sophie Chen.

Design context:
- pre-registration 02: same boards, walks, held-out edges, model, schedule and analysis;
- its outcome (`results/board_walk_experiment_8x8/preregistered_summary/outcome_table.md`);
- the exploratory diagnostics in `results/exploratory/board_*.txt`;
- DESIGN_CHANGES #3, #4, #5 and #10.

---

## 0. Why this experiment

**What pre-registration 02 found.**
- It trained 15 two-layer models on dense walks `[BOS, s0, d1, s1, d2, s2, …]`, with the loss on every
  destination square.
- All 15 were at 100% on seen moves by step 200.
- **No held-out move was inferred**: 0/48 seam and 0/48 non-seam undirected edges. Walk accuracy on held-out moves
  was 12.5–25% on flat_grid and about 0% on the glued boards.
- Only flat_grid selected its own board at the embedding site (Q1 outcome M).
- Post hoc, the square embeddings turned out to be near-orthogonal IDs: mean |cos| 0.06–0.08, about 40 effective
  dimensions, neighbour recall at chance.

**Our reading.** The dense task (current square + direction → next square) can be solved with a lookup table of
seen moves. Nothing forces a map, and a lookup table has no entry for a held-out move.

**Map-forcing.**
- Same walks, but each intermediate square token is shown only with probability p.
- Hidden squares are deleted, so runs of direction tokens appear: `[BOS, s0, d1, d2, s2, d3, d4, d5, s5, …]`.
- The loss is on every shown square. Each one has to be predicted from the last shown square plus all the
  directions since.
- That means composing moves (path integration), which one (square, direction) lookup cannot do. A
  coordinate-like map of the board makes path integration easy, and the same map also predicts held-out moves.

## 1. Questions

Numbered as in pre-registration 02, so its decision rules carry over unchanged.

- **Q1 (which manifold?).** Under map-forcing, does each model's square geometry at the primary site (§3.2) match
  its **own** board topology better than the other four (RSA model selection)? This includes the seam pairs
  cylinder ↔ Möbius and torus ↔ Klein bottle.
- **Q2 (when?).** When does that geometry appear, relative to accuracy on seen moves (formation step vs accuracy
  step)? Secondary: relative to the first step at which held-out moves are inferred.
- **Q3 (inference).** Do models predict moves along **held-out** edges they never saw, in particular
  **seam-crossing** ones?
  - Primary: pre-registration 02's final-move test in sparse form (§2.3).
  - Secondary: a mid-path test in which the held-out edge is crossed inside a run of hidden squares.
- **Q4 (map-forcing effect, paired with pre-registration 02).** Each model is paired with the pre-registration 02
  model of the same topology and seed. The pair shares labels, held-out edges, node paths, initialization, batch
  order, architecture and schedule; only the observation mask differs. Does map-forcing increase held-out inference
  and own-topology geometry relative to that dense model?

Decided before this document:
- by David: 8×8 boards; five topologies × 3 seeds; laptop compute ($0), changed at freeze to Modal A100s (budget
  item `board`, §2.6);
- by the lead: map-forcing by sparse observation.

---

## 2. Design

All values are in `configs/board_map_forcing_8x8.yaml`. Everything not listed as changed is identical to
pre-registration 02 (`configs/board_walk_experiment_8x8.yaml`) and runs on the same code:
- `scripts/run_board_walk_experiment.py`: training, evaluation and geometry at every checkpoint;
- `scripts/summarize_board_walk_experiment.py`: the pre-registered statistics. Pre-registration 07's new parts are in
  `scripts/summarize_board_map_forcing_experiment.py`, which imports these statistics unchanged and adds them
  (`src/analysis/board_map_forcing_decisions.py`).

The sparse format was added additively (`data.sequence_format: sparse_observation`). The dense code path is
unchanged, and all of its tests still pass.

### 2.1 Boards, vocabulary, walks, held-out edges (unchanged)
- 8×8 boards in five topologies.
- Vocabulary of 69 tokens: 64 square tokens with a seeded random label permutation, 4 global direction tokens, BOS.
- 32-move uniform random walks.
- 8 held-out undirected edges per model, 4 of them seam-crossing on glued boards. They are never traversed in
  training or validation walks.

For a given seed, the label permutation, the held-out edges and every node path (training, validation and
final-move test walks) are **identical** to pre-registration 02. The sparse format reuses the dense generators with
the same seeds and adds only an observation mask, drawn from new, independent seed streams
(`derive_sparse_observation_seeds`: children 7–11 of `SeedSequence(seed)`; children 0–6 belong to pre-registration
02).

### 2.2 Sparse observation (new)
- **Observation mask.** The start square s0 and the final square s32 are always shown. Each intermediate square
  s1…s31 is shown independently with probability **p = 0.5**. Hidden squares are deleted.
- **Padding.** Sequences are right-padded to 66 tokens with the BOS token id. Padding comes after the final square,
  so under causal attention it cannot affect any scored position. It is never a loss target and never a square
  token. A check that recomputes the scores with the padding stripped gives identical held-out accuracies (§8).
- **Loss.** Cross-entropy on every shown square that follows a direction token. This is pre-registration 02's
  destination-node mask, unchanged; in the sparse format it selects exactly the shown squares after s0. There are
  1 + 31p = 16.5 targets per walk in expectation (dense: 32).
- **k, moves since the last shown square.** k is the length of the direction run before a scored square.
  - k = 1 is an ordinary single move, the only case in the dense task.
  - About a fraction p of the targets have k = 1; 0.514 in the pilot's p = 0.5 validation walks, because s0 is
    always shown. Apart from that edge effect, P(k ≥ j) = (1 − p)^(j−1).

### 2.3 Held-out tests
- **Final-move test (primary, Q3).**
  - The walks are pre-registration 02's 1,024 test walks: 64 per held-out directed edge; the first 31 moves avoid
    held-out edges and the last move traverses the target edge.
  - The same observation mask is applied: intermediate squares shown with probability p.
  - Scoring is at the final square, which is reached by a run of k ≥ 1 moves whose **last** move is the held-out
    edge.
  - With probability p, s31 is shown and the scored step is exactly pre-registration 02's test (k = 1).
- **Mid-path test (secondary).**
  - 1,024 new walks: a final-move test walk of 31 moves (ending with the held-out move into v), followed by one
    more uniform move on the training graph.
  - s31 = v, the destination of the held-out move, is always hidden. Earlier intermediate squares are shown with
    probability p. s32 is shown and scored.
  - So the scored run has k ≥ 2 and crosses the held-out edge **before** its last move.
- **Reporting for both tests.** Accuracy by k and by seam / non-seam class, with the seen-move validation accuracy
  at the same k beside them as a knowledge-based reference.

### 2.4 Model and training (unchanged)
- **Model.** HookedTransformer, **2 layers**, d_model 128, 4 heads, d_mlp 512, GELU, pre-LN, learned absolute
  positions, untied unembedding: 422,981 parameters.
- **Optimizer.** AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 0.1 on `W_*`, gradient clip 1.0, batch 128.
- **Schedule.** 500 warmup steps, then cosine decay to 0.1 × lr, **20,000 steps**.
- **Why these values.** They are pre-registration 02's values, which makes Q4 a clean paired contrast. The pilot
  showed that 2 layers are enough at this depth (§9).

### 2.5 Checkpoints (unchanged schedule; more saved per checkpoint)
- **Schedule.** Steps 0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000, then
  every 500 up to 20,000: **54 checkpoints**.
- **Saved at every checkpoint**:
  - the weights;
  - the evaluation record, including both held-out tests and accuracy by k;
  - the square-token representations at every site;
  - the current-location representations at every block output (§3.3);
  - the RSA point estimates.

  The representations go to `node_representations/step_XXXXXX.npz`, with keys `site::…` and `location_site::…`.
- **Persistent homology** at steps 0, 500, 2000, 5000, 10000 and 20000.

### 2.6 Seeds, device, compute plan
- **Seeds 0, 1, 2.** Every outcome is also reported without flat_grid seed 0 and torus seed 0, which overlap the
  pilot (decision at freeze 2).
- **Device (decided at freeze): CUDA on Modal A100 40 GB GPUs**, for all 15 models and the validity check.
  - Launcher: `modal_apps/run_board_campaign_on_modal.py`. Each (topology, seed) gets its own container: 1 A100, 2
    reserved CPU cores and 8 GiB.
  - Each container runs `scripts/run_board_walk_experiment.py --device cuda` on the committed config. The config's
    `training.device` is `cuda`; local smoke runs override it to CPU.
  - At most 8 containers run at once by default (the account allows 10 GPUs at once across all apps), so the 15 runs
    go in two waves.
  - All 15 models must use the same device. The summary flags mixed devices (D5).
  - The laptop MPS plan of the draft is replaced. The training code, the seeds and every value in the config other
    than the device are unchanged.
- **CUDA–CPU equivalence.**
  - It is checked in each validity-check container before training, on the untrained full-size architecture, with
    pre-registration 02's procedure and tolerances: forward pass and every site within 1e-4, and a 20-step loss
    trajectory within 1e-3 (`src/training/board_walk_device_equivalence.py`).
  - CUDA, like MPS, is not bitwise reproducible. Every run records its device, GPU name, torch and CUDA versions, and
    the launcher's git commit and dirty flag.
- **Storage.**
  - Each run writes to the Modal Volume `neuro240-results` under `board_runs/board_map_forcing_8x8/<topology>_seed<k>/`.
  - The weights, evaluation record and representations of every checkpoint are kept. The Volume is committed after
    every checkpoint.
  - `scripts/download_board_campaign_from_modal_volume.py` copies the runs (weights optional) into
    `results/board_map_forcing_8x8/` for the summary.
- **Cost (budget item `board`, hard cap $15).** The worst case is every run reaching its timeout, at $0.000627 per
  container-second (A100 + 2 cores + 8 GiB):
  - validity check: 2 runs × 25 min = **$1.88**;
  - campaign: 15 runs × 22 min = **$12.41**;
  - together $14.29, which is within the cap.

  Typical cost is about $0.90 and $6.77 (an estimate of 12 min per run, to be replaced by the validity check's
  measured minutes). If those minutes plus about 2 min of geometry exceed the 22-min campaign timeout, the timeout
  (and so the worst case) is raised in a commit before the campaign. If that breaks the cap, David decides.
- **Wall clock (campaign).** Two waves of at most 8 containers: about 25 min typical, at most 44 min.
- **For reference: draft plan on the laptop.** 53.5 ms per step on MPS. 10.6–11.4 min per 10,000 pilot steps.
  About 6 h for 15 models.
- **Disk.** About 90 MB of checkpoints plus about 20 MB of representations per model, so about 1.6 GB on the Volume.
  Locally, without weights, about 0.3 GB.

---

## 3. Representations and sites

### 3.1 Square-token representations (as pre-registration 02 §3.1)
- For each site and square v: the mean activation over every position of the 2,000 sparse validation walks where
  v's token is the current token (positions ≥ 1).
- Rows are indexed by board position, centred, and compared with Euclidean distances in the full 128 dimensions.
- Sites: `blocks.0.hook_resid_pre`, `blocks.0.hook_resid_post`, `blocks.1.hook_resid_post`.

### 3.2 Primary site: `blocks.0.hook_resid_pre` (unchanged from pre-registration 02)
- The token + mean position embedding. Pre-registration 02 chose it for structural reasons: it is the only site
  whose geometry must be learned, and it has no context mixing (pre-registration 02 §3.2).
- It stays primary here, so that D1 is directly comparable with pre-registration 02 and Q4 compares like with
  like.
- Disclosure: in the pilot, this is where the map appeared (§9). The site was not changed because of that.

### 3.3 Current-location representations (new; secondary)
**Definition.** For each block output and square v: the mean activation over every **direction-token** position of
the validation walks whose walk is at v after that move, whether v is shown or not
(`extract_current_location_representations`).

**Why record them.** In the sparse format the model must know its location at every direction token, because the
next token may be a shown square that it has to predict.

**Confound.** Like every contextual site, they mix in the walk history. In the pilot the untrained (step 0) flat_grid
models were already SELECTED at both block outputs. The dense pre-registration 02 models show the same pattern.

**Status: secondary.** Each is reported with the same model's step-0 value and the step-0-corrected criterion of
§4.7. They cannot change any outcome in §5.

### 3.4 Weight sites (secondary, descriptive)
- The square rows of the token embedding W_E and the square columns of the unembedding W_U, by board position, at
  step 0 and at every checkpoint.
- Both are learned weights without context mixing. W_U is the readout a location estimate is decoded with.

---

## 4. Metrics and tests

**From pre-registration 02, unchanged** (§4.1–4.6 there):
- **Resampling settings.** α = 0.01; 1,000 node permutations; 1,000 node-bootstrap resamples; 95% percentile
  intervals. Squares are resampled, never pairs. Resampling streams are seeded from
  `SeedSequence([20261129, topology index, seed, step, site index])`.
- **4.1 Global RSA model selection.** SELECTED iff M > 0, the bootstrap lower bound L > 0 and the permutation
  p ≤ 0.01. Also RELATED and the argmax classes.
- **4.2 Seam-pair RSA.** Seam-pair SELECTED for cylinder ↔ Möbius and for torus ↔ Klein bottle.
- **4.3 Formation step F and accuracy step A.**
  - F: first checkpoint with SELECTED at the primary site from there on (persistent).
  - A: first checkpoint with seen-move validation accuracy ≥ 0.90 from there on.
  - Seen-move accuracy is over every shown square after a direction token in the 2,000 validation walks, all k.
  - Order and lag are classified as in pre-registration 02.
- **4.4 Held-out inference on the final-move test.**
  - An undirected edge is INFERRED iff ≥ 0.5 of its 128 test walks are correct.
  - A class is INFERRED iff at least half its edges are.
  - Chance is 1/64. The walk-level binomial test is reported, but it is not decisive.
  - Pre-registration 02's power statement holds.
- **4.5 Persistent homology.** Secondary and descriptive.
- **4.6 Behavioural validity.** Final seen-move validation accuracy ≥ 0.90, over all shown squares and all k.

**New:**
- **4.7 Step-0-corrected location criterion (secondary).** At a location site, the own topology is
  **LOCATION-SELECTED** iff both:
  - it is SELECTED there by §4.1; and
  - ΔM = M_final − M_step0 > 0, with a **paired node-bootstrap** lower bound > 0 (the same resampled squares for
    both checkpoints).

  The seam-pair analogue uses Δ from §4.2.
- **4.8 Mid-path test (secondary).** The edge and class rules of §4.4, applied to the mid-path test.
- **4.9 Inference step (secondary).** The first persistent checkpoint at which the non-seam class (or, separately,
  the seam class) is INFERRED on the final-move test.
- **4.10 Paired map-forcing contrast (Q4).**
  - Unit: each (topology, seed) pair, sparse model vs the pre-registration 02 model at step 20,000.
  - Two differences: INFERRED undirected edges on the final-move test (0–8), and the primary-site margin M.
  - Test: over the 15 pairs, a two-sided exact sign test (ties excluded), α = 0.05.
  - Secondary: an exact McNemar test on the 120 paired undirected edges. It is anti-conservative, because edges of
    one model are not independent.
  - Secondary: the same contrast restricted to k = 1 final-move test walks, where the scored step is identical in
    the two formats.
- **4.11 Local-structure metrics (descriptive), at every site** (`src/analysis/board_map_forcing_metrics.py`):
  - neighbour recall at degree;
  - mean |cos|;
  - participation ratio;
  - normalized Dirichlet energy, reimplemented after Park et al. 2025;
  - a top-6-PC board-coordinate probe R², adapted from Engels et al.'s circle probe (flat_grid, cylinder and torus
    only).

---

## 5. Pre-registered decision rules

The primary analysis is the final checkpoint (step 20,000) at the primary site. Seed aggregation per topology is
ALL / MAJORITY / NONE, as in pre-registration 02.

### D1. Q1 outcome (unchanged rule)
- Pre-registration 02's D1 table: outcomes E, A, B, C, D, F, M, checked in that order.
- Its step-0 sanity check: flag a pipeline problem if more than 1 of the 15 models is SELECTED at step 0.
- Its descriptive 5×5 confusion matrix.

### D2. Q2 outcome (unchanged rule)
- Pre-registration 02's D2: INSUFFICIENT / CONCURRENT / GEOMETRY_PRECEDES / BEHAVIOUR_PRECEDES /
  NO_CONSISTENT_ORDER.
- Secondary: the same rule with the inference step (§4.9) in place of the formation step.

### D3. Q3 outcome (unchanged rule)
- **"Models infer held-out edges"** iff the non-seam level is ≥ MAJORITY in ≥ 4 of the 5 topologies.
- **"Models infer seam-crossing edges"** iff the seam level is ≥ MAJORITY in ≥ 3 of the 4 glued topologies.
- Secondary:
  - the pooled Fisher test of seam vs non-seam;
  - the mid-path test under the same two rules;
  - the cross-tabulation of seam INFERRED against seam-pair SELECTED.

### D4. Q4 outcome (new)
- **"Map-forcing increases held-out inference"** iff the sign test of §4.10 on the INFERRED-edge differences gives
  p < 0.05, with more increases than decreases.
- **"Map-forcing decreases held-out inference"** under the mirror-image condition.
- Otherwise: **"no consistent paired change"**.
- The same rule applies to the primary-site margin, reported separately.
- The power is stated in advance: with 15 pairs, the two-sided sign test needs ≥ 12 of 15 pairs in one direction
  (ties excluded).

### D5. Reporting (as pre-registration 02 D4)
- All 15 models, every site, checkpoint and statistic, whatever the outcome.
- The provenance check must pass:
  - 15 runs;
  - no smoke test;
  - `preregistered: true`;
  - one commit;
  - a clean working tree;
  - one device.

  If it fails, the failure is stated next to the results.

---

## 6. Required before the first full run (all $0)
1. **Review.** Done: David approved the document and all of §10 (Decisions at freeze).
2. **Analysis code.** Implemented and tested before the freeze (`tests/test_board_map_forcing_campaign.py`):
   - `scripts/summarize_board_map_forcing_experiment.py` adds the mid-path test (§4.8), LOCATION-SELECTED with the
     paired step-0 bootstrap (§4.7), the inference step (§4.9) and the paired contrast (§4.10). The contrast reads
     pre-registration 02's `preregistered_summary/per_model/*.json`.
   - The script also gives every outcome again without the two pilot-overlap models.
   - Training, evaluation and representation extraction are tested in `tests/test_board_sparse_observation_walks.py`.
3. **Freeze commit.**
   - It sets `preregistered: true` in `configs/board_map_forcing_8x8.yaml` and commits this document and the code it
     names.
   - At that commit, `.venv/bin/python -m pytest -q` exits with code 0. Read the exit code directly; do not pipe it
     through `tail` (pre-registration 02's freeze note).
4. **Clean tree for every launch.**
   - The launcher refuses a non-smoke launch from a dirty tracked tree, and passes its git commit and dirty flag to
     every container (`--recorded-git-state`; containers have no git).
   - The run script also refuses a dirty tree.
   - Untracked files do not count (pre-registration 02 Amendment 1).
   - The pilot hit this guard once, when a tracked file was edited mid-campaign (§9).
5. **Validity check, then campaign (each after David's "go" for its printed worst case).**
   - Validity check: `.venv/bin/modal run modal_apps/run_board_campaign_on_modal.py --validity-check --confirm-estimate-usd 1.88`.
     If it is not passed, stop and ask David.
   - Campaign: `.venv/bin/modal run modal_apps/run_board_campaign_on_modal.py --confirm-estimate-usd 12.41`. It is
     refused unless the latest validity-check record passed.
   - Then the download: `.venv/bin/python scripts/download_board_campaign_from_modal_volume.py`.
   - Then the summary: `.venv/bin/python scripts/summarize_board_map_forcing_experiment.py --config configs/board_map_forcing_8x8.yaml`.

---

## 7. Known limitations (stated in advance)
- **The pilot informed the design.**
  - p, depth and steps were chosen after looking at 6 exploratory runs on flat_grid and torus at seed 0,
    including their held-out accuracy and geometry. No threshold or rule was changed.
  - The campaign's flat_grid and torus models at seed 0 have the same data, labels, held-out edges and
    initialization as the pilot's p = 0.5, 2-layer runs, differing only in the step budget (20,000 vs 10,000).
    They are therefore not independent of the pilot. Every outcome is also reported with those two models
    excluded (open decision 2).
- **Untested topologies.** The pilot did not include cylinder, Möbius or Klein bottle. Direction labels are global,
  so composing moves across a flipped seam does not commute (pre-registration 02 §7). Path integration on Möbius and
  Klein bottle may therefore be harder, and validity there (outcome E) is the main risk. p = 0.5 was preferred over
  0.25 partly for this reason (§9).
- **Ceiling effects.** On flat_grid and torus the pilot reached ceiling (held-out accuracy ≥ 0.99). Q3 and Q4 may
  then be informative only for the glued boards and the seam edges.
- **The final-move test mixes k.**
  - With probability p the scored step is a single move after a shown square, which is exactly
    pre-registration 02's test. Otherwise k ≥ 2.
  - Results are reported by k. The k = 1 subset is the like-for-like comparison with pre-registration 02.
- **Location sites are confounded.** Context mixing produces structure at step 0, and in the pilot the last-block
  location representation was a readout rather than a map (§9). Location sites therefore remain secondary. The
  step-0 correction removes the untrained baseline, not every history effect.
- **Instability.** In the pilot, p = 0.25 showed loss spikes near the peak learning rate, with recovery. p = 0.5
  showed smaller dips. A transient drop delays the persistent accuracy step and can change the D2 order.
- **Everything else in pre-registration 02 §7 applies unchanged:**
  - toy models, one hyperparameter setting;
  - RSA candidates that share most of their structure;
  - chordal vs geodesic distances;
  - held-out edges included in the ground-truth graphs;
  - timing resolution of the checkpoint grid;
  - homology with only 64 points;
  - GPU kernels (CUDA here) are not bitwise reproducible. The campaign runs on CUDA, while the pilot and
    pre-registration 02's dense twins ran on MPS. Q4 therefore compares across devices; both devices were checked
    against the CPU (§2.6).

---

## 8. Design-time validation (no campaign model involved)
- **Campaign infrastructure tests.** `tests/test_board_map_forcing_campaign.py`:
  - The run-script hooks: per-checkpoint callback, recorded git state, behaviour-only runs, per-edge k = 1 counts.
  - The CPU-vs-device check.
  - The Modal launcher's plan, prices, waves and refusals (unregistered config, dirty tree, container cap, budget,
    confirmation, validity gate), with Modal, the ledger and provenance faked.
  - The download helper.
  - The pre-registration 07 decision functions, plus an end-to-end smoke pipeline (sparse and dense smoke runs, both
    summaries, pairing).
- **Unit tests.** `tests/test_board_sparse_observation_walks.py` (18 tests):
  - The observation mask always shows the start and final squares, and shows the rest at rate p.
  - Converting with every square shown reproduces the dense walks exactly; the hand-built example converts as
    expected.
  - Mid-path walks cross the held-out edge exactly once, at move L − m.
  - The dense default is unchanged, and the sparse format reuses the same walks.
  - Sparse walks replay as valid moves and never use a held-out edge.
  - Held-out tests end on the held-out destination, and the mid-path test hides the crossing.
  - The loss handles padding correctly.
  - The sparse evaluation equals a direct computation and feeds `held_out_edge_inference`.
  - A training run writes both tests.
  - Location representations average the right positions.
  - The local-structure metrics behave as expected on ground-truth and structureless embeddings, and match the
    exploratory script's formulas.
  - A sparse smoke run saves location representations at every checkpoint.
  - The pilot helpers work, and this config differs from pre-registration 02's only in the sparse options and is refused until pre-registered.
- **Leakage check** on the exact pilot datasets (flat_grid and torus, p = 0.5 and 0.25, seed 0).
  - All 200,000 training walks and all 2,000 validation walks were replayed move by move.
  - Zero held-out crossings, and every shown square is consistent with the directions.
  - Every test walk's scored square is the held-out destination.
- **Padding check.** One pilot model's held-out accuracies were recomputed on unpadded inputs. They are identical to
  the recorded values.
- **Metric check.** The local-structure functions reproduce `results/exploratory/board_local_structure_and_dimensionality.txt`
  on pre-registration 02's flat_grid and torus seed-0 representations.

---

## 9. Exploratory pilot (informs the design; not a result)

Details, tables and caveats: `results/exploratory/board_map_forcing_pilot/summary.md`. All numbers below come from
its generated `pilot_tables.md`.

**Setup.**
- flat_grid and torus, seed 0, 10,000 steps.
- Pre-registration 02's optimizer and checkpoint schedule (34 checkpoints).
- MPS, one run at a time, from committed code with a clean tree.
- Dense baseline: pre-registration 02's model with the same board and seed. Its step-20,000 row is the final model;
  at step 10,000 its schedule was only half decayed.

**Table conventions.**
- "emb" is the primary site.
- SELECTED and INFERRED follow pre-registration 02's rules: 1,000 permutations and 1,000 bootstrap resamples; an
  edge is INFERRED at ≥ 0.5 of its 128 walks.
- Chance accuracy is 1/64; chance neighbour recall is 0.06.

| run | board | p | layers | train min | seen acc | held-out final-move acc (seam / non-seam) | INFERRED (final-move; mid-path) | emb ρ_own | emb margin | emb SELECTED (seam) | emb nbr recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense (02), step 20,000 | flat_grid | 1 | 2 | — | 1.000 | 0.125 (– / 0.125) | 2/8; – | 0.49 | 0.072 | yes (–) | 0.06 |
| p050_layers2 | flat_grid | 0.5 | 2 | 11.2 | 1.000 | 1.000 (– / 1.000) | 8/8; 8/8 | 0.89 | 0.173 | yes (–) | 0.45 |
| p025_layers2 | flat_grid | 0.25 | 2 | 10.6 | 1.000 | 1.000 (– / 1.000) | 8/8; 8/8 | 0.87 | 0.158 | yes (–) | 0.48 |
| p025_layers4 | flat_grid | 0.25 | 4 | 20.1 | 1.000 | 1.000 (– / 1.000) | 8/8; 8/8 | 0.82 | 0.118 | yes (–) | 0.48 |
| dense (02), step 20,000 | torus | 1 | 2 | — | 1.000 | 0.000 (0.000 / 0.000) | 0/8; – | 0.19 | 0.006 | no (no) | 0.04 |
| p050_layers2 | torus | 0.5 | 2 | 11.4 | 1.000 | 0.995 (0.996 / 0.994) | 8/8; 8/8 | 0.97 | 0.131 | yes (yes) | 0.73 |
| p025_layers2 | torus | 0.25 | 2 | 11.7 | 0.999 | 0.991 (0.992 / 0.990) | 8/8; 8/8 | 0.98 | 0.128 | yes (yes) | 0.95 |
| p025_layers4 | torus | 0.25 | 4 | 18.9 | 0.999 | 0.997 (0.996 / 0.998) | 8/8; 8/8 | 0.98 | 0.128 | yes (yes) | 0.96 |

**Other observations (exploratory, seed 0 only):**
- **Timeline.**
  - Primary-site formation (persistent SELECTED) came at steps 400–750.
  - The persistent accuracy step came at 400 (flat_grid) and 500 (torus) for p = 0.5, and at 1,000–2,000 for
    p = 0.25.
  - Held-out classes were first persistently INFERRED at 750–2,000.
- **p = 0.25 was unstable mid-run.**
  - Seen-move accuracy fell from 0.936 to 0.635 between steps 750 and 1,750 on flat_grid at 2 layers, then
    recovered.
  - The cause was a loss spike near the peak learning rate; the gradient norm before clipping reached about 120.
  - p = 0.5 showed smaller dips.
- **Location representations.**
  - After block 1 they were maps in every run (RSA 0.89–0.98).
  - But they were already structured at step 0: on flat_grid they were SELECTED at both block outputs in the
    untrained model.
  - The last block output was not a map (RSA −0.05 to 0.39), consistent with a readout.

**Why p = 0.5, 2 layers, 20,000 steps:**
- **2 layers.** 4 layers gave no behavioural or geometric gain on either board and cost 1.6–1.9× the time. 2 layers
  is pre-registration 02's exact architecture, which makes Q4 a paired contrast.
- **p = 0.5.** Both p reached ceiling on these two boards. p = 0.5:
  - learned faster and more stably;
  - has twice the loss targets per walk;
  - keeps about half of the scored squares at k = 1, the step identical to pre-registration 02's test;
  - is the safer choice for the unpiloted flipped gluings, where composed moves do not commute.
- **20,000 steps.** Pre-registration 02's schedule, which the pairing needs. The pilot was at ceiling by 10,000 on
  these two boards, so the extra steps are margin for the boards it did not cover.
- **Primary site.** The pilot did not change it. The map appeared at the embedding, the pre-registered primary site.

---

## 10. Open decisions for David (all decided at freeze; see Decisions at freeze)

The questions are kept as they were put to David; his decisions follow in the next section.

1. **p, depth, steps.** The recommendation is p = 0.5, 2 layers, 20,000 steps (§9). Alternatives:
   - p = 0.25: stronger forcing and higher torus neighbour recall in the pilot, but unstable mid-run;
   - 10,000 steps: about 3 h instead of 6 h, but no identical schedule for Q4.
2. **Seeds.**
   - (a) **0, 1, 2** (recommended). Paired with pre-registration 02. flat_grid and torus at seed 0 overlap with the
     pilot, so every outcome is also reported without them.
   - (b) **Fresh seeds** such as 3, 4, 5. Independent of the pilot, but Q4 would then need 15 new dense runs (about
     5 h) or would have to be dropped.
3. **Validity check on the flipped gluings before the freeze.** One Möbius and one Klein-bottle run at p = 0.5 and
   10,000 steps, on a non-experiment seed (e.g. 100, as in pre-registration 02's untrained check), reading only
   seen-move validity. About 25 min.
   - For: it de-risks outcome E.
   - Against: it is one more look at the data before the design is frozen, and it must be disclosed here if done.
4. **Q4.** Should the paired contrast with pre-registration 02 be adopted as a pre-registered question? It is new
   relative to pre-registration 02, and its analysis code (§6.2) still has to be written.
5. **Location representations.** Keep them secondary (this draft), or promote the step-0-corrected criterion (§4.7)
   to co-primary? The pilot argues for secondary:
   - the last block output is a readout;
   - the block-1 map is confounded at step 0.
6. **Mid-path test.** m = 1 (the held-out move is move 31, and the scored run has k ≥ 2). A longer m would test
   longer composition after the crossing.
7. **Ceiling.** flat_grid and torus are at ceiling under map-forcing. If David wants Q3 to be informative on those
   boards too, the test would need to be harder (more held-out edges, held-out squares, or longer forced-hidden
   runs). That would be a design change; this draft keeps pre-registration 02's held-out design.

---

## Decisions at freeze (David, 2026-11-29)

David approved the campaign, to run on Modal (A100 GPUs only), and all seven recommendations of §10:

1. **p = 0.5, 2 layers, 20,000 steps** (§2.2, §2.4), as in `configs/board_map_forcing_8x8.yaml`.
2. **Seeds 0, 1, 2**, paired with pre-registration 02. Every outcome (D1–D4) is **also reported without the two
   pilot-overlap models**, flat_grid seed 0 and torus seed 0. The summary script computes both
   (`without_pilot_overlap_models`).
3. **Validity check on Möbius and Klein bottle at seed 100 before the campaign, behaviour only.**
   - What runs: the full 20,000-step protocol of this document (not the 10,000 steps proposed in §10), on Modal, with
     `--skip-geometry`. No representations are extracted and no geometry is computed or examined.
   - What is reported: final seen-move validation accuracy (validity iff ≥ 0.90), held-out final-move and mid-path
     accuracy (seam / non-seam), per-run minutes, and the CUDA–CPU equivalence of §2.6.
   - **If either board fails validity, or CUDA does not match CPU, the lead stops and asks David before the
     campaign.** The launcher refuses the campaign unless the latest validity-check record passed, unless David
     decides otherwise; that override (`--override-validity-gate`) is recorded.
   - The validity check's held-out numbers come from a non-experiment seed. They are a further look at behaviour
     before the campaign, and are disclosed here. No rule depends on them.
4. **Q4 adopted** as a pre-registered question: the paired sign test against the dense twin (§4.10, D4).
5. **Location representations stay secondary**, with the step-0 correction (§3.3, §4.7).
6. **Mid-path test with one move after the held-out edge** (m = 1, §2.3).
7. **Q3 kept as drafted**: pre-registration 02's held-out design, accepting the ceiling on flat_grid and torus.

**Also at freeze: device and compute.**
- The campaign and the validity check run on Modal A100s with CUDA, which replaces the draft's laptop MPS plan (§2.6).
- At most 8 containers run at once; the Modal account allows 10 GPUs at once in total.
- Budget item `board` (hard cap $15). The worst case is $1.88 for the validity check plus $12.41 for the campaign.
- Each launch needs David's "go" for its printed worst case.

---

## Amendments
(none)
