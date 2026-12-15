# Pre-registration 02: Manifold formation in from-scratch board-walk models (8×8)

**Status:** FROZEN at git tag `prereg-02-frozen` (reviewed and adopted by the lead, 2026-11-29), before any full-size board model was trained.
At that commit the lead sets `preregistered: true` in `configs/board_walk_experiment_8x8.yaml`
(suggested tag: `prereg-02-frozen`). Any later change goes in the **Amendments** section with a date and
a reason, and must be made *before* the data it affects are examined.

Written before any full-size board model was trained. The only executions so far are pipeline smoke tests
(tiny 30-step models), a 110-step **timing** run per device whose metrics were neither printed nor read
(§2.4), and checks on **untrained** models and synthetic embeddings (§8).

Authors: David Cao, Sophie Chen.

Design context: DESIGN_CHANGES #2 (train from scratch), #3 (random walks with held-out edges), #4
(quantitative geometry metrics), #5 (five topologies), #9 (SAE/BSF on toy models later uses these
checkpoints), #10 (interventions build on the formation timing found here).

---

## 1. Questions

- **Q1 (which manifold?).** Does each model's node-representation geometry match its **own** board
  topology better than each of the other four? Measured by RSA model selection. Because the five
  geodesic matrices share most of their interior structure (pairwise Spearman 0.57–0.87 at 8×8), we
  also test the **seam pairs**: cylinder vs Möbius and torus vs Klein bottle, restricted to the node
  pairs whose geodesic distance differs between the two gluings.
- **Q2 (when?).** When during training does that match emerge, relative to behavioural accuracy?
  We compare a **formation step** with an **accuracy step** (§4.3).
- **Q3 (inference).** Do models predict moves along **held-out** edges they never saw, in particular
  **seam-crossing** held-out edges?

Decided by David before this document: board size 8×8; training on the laptop (CPU/MPS, $0);
five topologies (flat_grid control, cylinder, mobius, torus, klein_bottle) × 3 seeds = 15 models.

---

## 2. Design

All values are in `configs/board_walk_experiment_8x8.yaml`. The run script is
`scripts/run_board_walk_experiment.py`; the pre-registered analysis is
`scripts/summarize_board_walk_experiment.py`, with the decision rules in
`src/analysis/board_walk_preregistered_decisions.py` and the statistics in
`src/analysis/board_representation_geometry.py`.

### 2.1 Boards and data
- **Boards** (`src/data/board_topologies.py`): 8×8 squares; moves up/down/left/right in **global** board
  directions. Gluings: flat_grid (none; 112 undirected edges), cylinder (left/right straight; 120 edges,
  8 seam-crossing), mobius (left/right flipped; 120, 8), torus (both straight; 128, 16), klein_bottle
  (left/right flipped, top/bottom straight; 128, 16). Seam-crossing edges are edges absent from flat_grid.
- **Vocabulary:** 64 square tokens (a seeded random permutation of labels, so token ids carry no board
  information), 4 direction tokens, BOS: 69 tokens.
- **Sequences:** `[BOS, node_0, dir_1, node_1, …, dir_32, node_32]`, 32 moves, 66 tokens. Uniform start
  square, uniform choice among allowed moves (walls are never attempted).
- **Held-out edges** (Q3): 8 undirected edges per model, both directions removed from training and
  validation walks. 4 of the 8 are seam-crossing for each glued topology (`seam_edge_fraction: 0.5`);
  flat_grid has none, so all 8 are interior. Selection (seeded, greedy with restarts) keeps the training
  graph connected and keeps, for every held-out edge, a unit square whose other three edges are trained,
  so every held-out move is inferable by composing three seen moves. The generator can hold out at most
  about 5 of the 8 seam edges of the cylinder or Möbius band at 8×8 (each seam face needs a trained seam
  neighbour); 4 is within that cap. Feasibility for all 15 (topology, seed) pairs is unit-tested
  (`tests/test_board_walk_preregistered_analysis.py`).
- **Splits per model:** 200,000 training walks; 2,000 fresh **validation** walks on the training graph
  (never trained on; used for behaviour and for representation extraction); held-out-edge **test** walks:
  64 per held-out directed edge (16 directed edges → 1,024 walks), each a full-graph random walk whose
  first 31 moves avoid held-out edges and whose last move traverses the target held-out edge.

### 2.2 Model and training (unchanged from the DRAFT config)
- HookedTransformer, 2 layers, d_model 128, 4 heads, d_mlp 512, GELU, pre-LN, learned absolute positions,
  untied unembedding (422,981 parameters).
- Loss: cross-entropy on **destination** squares only (target positions whose input is a direction
  token). The full next-token loss is logged too.
- AdamW, lr 1e-3, betas (0.9, 0.98), weight decay 0.1 on `W_*` matrices and embeddings, gradient clip 1.0,
  batch 128, 500 warmup steps then cosine decay to 0.1 × lr, **20,000 steps** (about 13 epochs).
- We keep the DRAFT values. No smoke test showed a problem, and by design no full-size run informed them.
  If some topology does not reach behavioural validity at 20,000 steps, that is outcome E (§5), handled
  by amendment.

### 2.3 Checkpoints
Steps 0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000, then every
500 to 20,000: **54 checkpoints**. Step s holds the weights after s optimizer updates (step 0 is
initialization). This is denser than the DRAFT schedule before step 2,000, to resolve the formation and
accuracy steps (Q2). At every checkpoint the run script saves the weights, evaluates behaviour, extracts
representations at every site, and computes the RSA point estimates. Persistent homology is computed at
steps 0, 500, 2000, 5000, 10000 and 20000.

### 2.4 Device, seeds and compute plan
- **Device: MPS** on the laptop (Apple M4, torch 2.15.0), all 15 models sequentially, one process at a
  time, seed-major order (the 5 topologies for seed 0, then seed 1, then seed 2), so an interrupted
  campaign still covers every topology. All 15 must use the same device; the summary flags mixed devices.
  CPU is the fallback only if MPS fails the equivalence check (§6); a switch after any full run has
  started requires an amendment.
- **Seeds 0, 1, 2.** For each seed, independent streams (NumPy `SeedSequence`) fix the square-label
  permutation, held-out edge selection, training, validation and test walks, model initialization and
  batch order. The five topologies at one seed share the label permutation and the initial weights, so
  between-topology comparisons at a fixed seed are paired.
- **Measured timing (timing only).** Full-size config, torus seed 0 data, 100 optimizer steps after 10
  warm-up steps; then one evaluation and one geometry pass. No metric was printed or read.

  | device | per training step | per checkpoint (evaluation + geometry) | per model (20k steps, 54 ckpts) | 15 models |
  |---|---|---|---|---|
  | MPS | 53 ms | 0.66 s + 0.44 s | ≈ 19 min | **≈ 4.7 h** |
  | CPU (10 cores) | 120 ms | 0.96 s + 0.68 s | ≈ 41 min | **≈ 10.4 h** |

  Plan for 20–50% more because of thermal throttling and other load: about 6–7 h on MPS.
  The pre-registered summary adds about 45 s per model on CPU (0.73 s of permutation and bootstrap
  statistics per checkpoint), about 11 min in total. Disk: about 92 MB of checkpoints per model,
  about 1.4 GB in total (gitignored). Cost: $0.
- MPS is not bitwise reproducible. Every run records device, torch version, commit and dirty flag.

---

## 3. Representations and sites

### 3.1 Extraction
For each residual site and each square v, the representation of v is the **mean activation over every
position in the 2,000 validation walks where v's token is the current token** (positions ≥ 1, so the
start square is included; about 1,000 occurrences per square). Rows are indexed by board position, not
token id, so the label permutation is undone. Representations are centered over the 64 squares and
compared with Euclidean distances in the full 128 dimensions.

Sites: `blocks.0.hook_resid_pre` (token + position embedding), `blocks.0.hook_resid_post`,
`blocks.1.hook_resid_post`.

### 3.2 Primary site: `blocks.0.hook_resid_pre` (the embedding site), fixed a priori
Every decision in §5 uses this site. It was chosen for structural reasons, before any trained model
existed:
1. **It is the only site whose geometry must be learned.** At node positions, later sites mix in the walk
   history through attention. The walk history of square v consists of v's graph neighbourhood, so even
   an untrained network shows board structure there. Checked on **untrained** full-size models (seed 100,
   not an experiment seed): own-topology ρ was 0.13–0.42 at `blocks.0/1.hook_resid_post`, and flat_grid
   was "selected" with margin 0.12–0.14. At the embedding site, ρ was ≈ 0 (−0.09 to −0.02). At a
   contextual site the formation step could therefore be step 0, and Q1 could pass without any learning.
2. **The final layer's output at node positions receives no training signal.** Under the destination-node
   loss, the logits at a node position predict a direction token and are excluded from the loss. Nothing
   downstream reads `blocks.1.hook_resid_post` at those positions, so its geometry is a by-product.
3. The embedding is what the model's attention reads when it locates the current square at the next
   (direction) position. If the model organizes squares by board position, the token embeddings are the
   most direct place to see it, as in other toy-task studies of embedding geometry.

We did not choose "the site with the highest own-topology RSA", because that uses the outcome to pick the
site (double dipping).

### 3.3 Secondary sites
`blocks.0.hook_resid_post` and `blocks.1.hook_resid_post` get the same statistics at step 0 and at the
final checkpoint. We report each site's margin at both steps, so the context-mixing baseline is visible.
Secondary sites are reported but **cannot change any outcome in §5**. A "geometry only at contextual
sites" pattern is reported as such, never as outcome A–C.

---

## 4. Metrics and tests

Throughout, α = 0.01; 1,000 node permutations; 1,000 node-bootstrap resamples; 95% percentile intervals.
Resampling streams are seeded from `SeedSequence([20261129, topology index, seed, step, site index])`.
Pairs are never resampled: 64 squares give 2,016 dependent pairs, so every test resamples **squares**.

### 4.1 Global RSA model selection (Q1)
- ρ_c = Spearman correlation (average ranks for ties) between the 2,016 upper-triangle representation
  distances and the graph-geodesic distances of candidate c. There are five candidates, each with its
  **full** move graph, including held-out edges. Each model gives one row of a 5×5 confusion matrix.
- **Margin** M = ρ_own − max over c ≠ own of ρ_c.
- **Node-permutation test:** permute which square each representation row belongs to and recompute M
  1,000 times. p = (1 + #{M_null ≥ M}) / 1001, one-sided. This null is "no board structure".
- **Node bootstrap:** resample the 64 squares with replacement, drop pairs of a square with its own copy,
  and recompute M. Lower bound L = 2.5th percentile. This is the test of the **difference** between
  candidates (Nili et al. 2014). The permutation null alone only shows that the representation is
  structured.
- **Own topology SELECTED** at a checkpoint iff **M > 0, L > 0 and p ≤ 0.01**.
- **RELATED** iff ρ_own > 0 with permutation p ≤ 0.01 (descriptive; used for outcome F).
- **Argmax class** of a model whose argmax is not its own topology:
  - *gluing_omitted*: the argmax candidate's edges are a strict subset of its own (e.g. a torus model
    whose argmax is cylinder or flat_grid);
  - *gluing_confused*: the argmax is its seam partner;
  - *other*.

### 4.2 Seam-pair RSA (Q1)
- Pairs: **cylinder ↔ mobius** (664 of 2,016 pairs differ at 8×8) and **torus ↔ klein_bottle** (552
  differ). A cylinder model is tested against mobius, a mobius model against cylinder, and so on.
  flat_grid has no seam test.
- Statistic: Δ = ρ_own − ρ_partner on the differing pairs only.
- **Permutation test:** shuffle representation rows; the differing-pair set is fixed by the geodesics.
- **Bootstrap:** keep a resampled pair if its two squares differ and their geodesic distance differs
  between the two gluings.
- **Own gluing SELECTED** iff **Δ > 0, bootstrap lower bound > 0 and p ≤ 0.01**.
- The other seam comparisons (flat_grid↔cylinder, cylinder↔torus, mobius↔klein_bottle) are already
  logged by the run script and are descriptive.

### 4.3 Formation step and accuracy step (Q2)
Let C be the 54 checkpoints.
- **Formation step** F = the first checkpoint s at which, at the primary site, the own topology is
  SELECTED (§4.1) **at s and at every later checkpoint**. If the own topology is not SELECTED at the final
  checkpoint, F is undefined ("never formed").
- **Accuracy step** A = the first checkpoint s at which seen-edge **validation destination accuracy**
  (argmax over the full vocabulary, every destination position of the 2,000 validation walks) is
  **≥ 0.90 at s and at every later checkpoint**. Undefined if the final accuracy is < 0.90.
- Both definitions require persistence, so neither event is favoured by a stricter definition.
  First-crossing versions without persistence are reported as secondary.
- Per model: **GEOMETRY_FIRST** if F < A; **SIMULTANEOUS** if F = A (the same checkpoint, i.e. within
  the grid resolution); **BEHAVIOUR_FIRST** if F > A. The lag is also reported as
  log10(F + 1) − log10(A + 1).
- **Secondary:**
  - *seam formation step*: the same rule applied to seam-pair SELECTED, for glued models;
  - *relatedness onset*: persistent RELATED;
  - *held-out inference steps*: persistent class INFERRED, §4.4.

### 4.4 Held-out edges (Q3)
- Test walks are scored at their final position: correct iff the argmax over the full 69-token
  vocabulary is the destination square of the held-out move.
- **Unit = undirected held-out edge.** Its accuracy is the fraction of its 128 test walks (64 per
  direction) scored correct. The edge is **INFERRED** iff that accuracy ≥ 0.5.
- A class (seam / non-seam) is **INFERRED** for a model iff at least half its undirected edges are
  INFERRED: ≥ 2 of 4 seam edges; ≥ 2 of 4 non-seam edges for glued topologies; ≥ 4 of 8 for flat_grid.
- **Chance = 1/64.** At destination positions a model emits a square, and a uniform guess is right with
  probability 1/64. Sharper "knowledge-free" baselines change nothing: excluding the current square, or
  its trained neighbours (which are always wrong for a held-out move), gives 1/63 to 1/60. At chance, an
  edge reaches 0.5 accuracy with probability < 10⁻⁴⁰ (binomial, 128 walks), so INFERRED is far above
  chance.
- The walk-level one-sided exact binomial test against 1/64 (α = 0.01) is reported as "above chance
  (walk level)". It is anti-conservative, because walks that share an edge are not independent, so it
  does not enter any decision.
- **Power (stated in advance).** A glued model has only **4 seam edges**, and the two directions of an
  edge are not independent. If each seam edge were inferred independently with probability 0.25 / 0.5 /
  0.75, the class rule would pass with probability 0.26 / 0.69 / 0.95. The pooled secondary comparison
  covers 4 glued topologies × 3 seeds = 48 seam vs 48 non-seam undirected edges (valid models only),
  tested with Fisher's exact test, two-sided α = 0.05. Simulated power is ≈ 0.84 for inference rates of
  0.5 vs 0.8, and ≈ 0.43 for 0.4 vs 0.6. A non-significant seam vs non-seam difference is **not**
  evidence that the rates are equal.

### 4.5 Persistent homology (secondary, descriptive only)
- Vietoris–Rips persistence (ripser) on the centered representation distance matrix, maxdim 2, over
  **Z/2 and Z/3**. The estimated (b1, b2) is the number of H1 / H2 bars with persistence
  > **0.43 × the largest finite H0 death**.
- Ground truth (b1, b2):
  - flat_grid (0, 0);
  - cylinder and mobius (1, 0) over both fields;
  - torus (2, 1) over both fields;
  - klein_bottle (2, 1) over Z/2 and (1, 0) over Z/3.

  Z/3 is what separates torus from Klein bottle. No field separates cylinder from Möbius band.
- "Homology match" means both fields equal the ground truth. It is reported at the primary site at the
  final checkpoint (and at every site and homology checkpoint, descriptively).
- **Why secondary.** Validation on 64-point (8×8) ground-truth embeddings
  (`tests/test_board_walk_training_and_geometry.py`) showed that Rips homology recovers the true Betti
  numbers only in a narrow threshold band, ≈ 0.42–0.45 of the max H0 death. 0.25 overcounts, because
  unit-square and sampling-noise loops exceed it. Recovery also fails under small added noise at this
  resolution. We fix 0.43 now so the readout is not tuned afterwards, but homology **cannot override the
  RSA results** and does not enter §5. Disagreements with RSA are reported as disagreements.

### 4.6 Behavioural validity
A model is **valid** iff its validation destination accuracy at the final checkpoint is ≥ 0.90. Invalid
or missing models count as failing every Q1 and Q3 criterion. They still appear in all tables.

---

## 5. Pre-registered decision rules

The primary analysis is the **final checkpoint (step 20,000) at the primary site**. Seed aggregation per
topology over the 3 seeds: **ALL** (3/3 pass), **MAJORITY** (2/3), **NONE** (≤ 1/3).

### D1. Q1 outcome
Per topology:
- *validity level* (valid seeds);
- *global level* (own topology SELECTED);
- *seam level* (own gluing SELECTED, glued only);
- *related level*;
- whether a majority of seeds have argmax class *gluing_omitted*.

Outcomes are checked in this order; the first that applies is the outcome.

| outcome | condition | pre-registered interpretation and consequence |
|---|---|---|
| **E** protocol failure | any topology has validity level NONE (≥ 2 seeds below 90%) | No geometry conclusion. Valid topologies are reported descriptively. The protocol (steps, LR) is fixed by amendment and the failing topology rerun before any headline claim. |
| **A** topology-specific manifolds | global ALL for all 5 topologies **and** seam ALL for all 4 glued | The learned square embeddings encode each board's own topology, including flip vs straight gluing. Proceed to SAE/BSF analysis (#9) and to interventions timed by the formation step (#10). |
| **B** robust but not unanimous | global ≥ MAJORITY for all 5 **and** seam ≥ MAJORITY for all 4 glued, not A | As A, with the seed-level failures reported by name. |
| **C** gluing unresolved | global ≥ MAJORITY for all 5, but seam NONE for ≥ 1 glued topology | The embeddings pick their own board over the other four, but cannot reliably tell the named seam partner apart. Seam-targeted data interventions (#10, item 3) start from that pair. |
| **D** gluing-blind | flat_grid global ≥ MAJORITY, and for ≥ 2 glued topologies most seeds' argmax is *gluing_omitted* | A map of the local grid that ignores (some) seams. Seam knowledge, if behaviourally present (Q3), lives outside the embedding geometry. |
| **F** no learned embedding geometry | ≥ 3 topologies have related level below MAJORITY | Behaviour without board geometry in the embeddings. Contextual sites are reported with their step-0 baselines, but no headline geometry claim is made. |
| **M** mixed | none of the above | Reported per topology, without a headline. |

Also:
- **Step-0 sanity check.** At initialization the primary site has no learned structure. If the own
  topology is SELECTED at step 0 in more than 1 of the 15 models, we flag a pipeline problem and
  investigate before interpreting D1. The expected false-positive rate is ≤ 1% per model.
- **Descriptive:** the mean 5×5 confusion matrix of ρ, per site.

### D2. Q2 outcome
Over all models with both F and A defined, a two-sided exact sign test of GEOMETRY_FIRST vs
BEHAVIOUR_FIRST (ties excluded), α = 0.05:
- **INSUFFICIENT**: fewer than 6 models have both steps defined. Below that, no sign test can reach
  p < 0.05.
- **CONCURRENT**: at least half of the defined models are SIMULTANEOUS, i.e. geometry and behaviour
  appear at the same checkpoint, within the grid resolution.
- **GEOMETRY_PRECEDES** / **BEHAVIOUR_PRECEDES**: the sign test gives p < 0.05, in the majority's
  direction. With 15 models this needs ≥ 12 of 15 in one direction.
- **NO_CONSISTENT_ORDER**: otherwise.

Per-topology orders and lags are always reported. Secondary, the same rule applies to the seam formation
step of the glued models. Q2 is interpreted only for topologies whose D1 global level is at least
MAJORITY. Elsewhere F is mostly undefined, and we say so.

### D3. Q3 outcome
Per topology: non-seam level and seam level, from class INFERRED over the 3 seeds.
- **"Models infer held-out edges"** iff the non-seam level is ≥ MAJORITY in ≥ 4 of 5 topologies.
- **"Models infer seam-crossing edges"** iff the seam level is ≥ MAJORITY in ≥ 3 of 4 glued topologies.
- **Secondary:**
  - the pooled Fisher test of seam vs non-seam (§4.4);
  - per-model cross-tabulation of seam INFERRED against seam-pair SELECTED;
  - descriptive: "seam inferred with own gluing selected" is consistent with a map that encodes the
    gluing; "seam inferred without it" means a non-geometric route, or geometry outside the primary site.

### D4. Reporting
- We report all 15 models, every site, every checkpoint and every statistic, whatever the outcome,
  including results that contradict the decision.
- The summary script's provenance check must pass:
  - all 15 runs present;
  - none a smoke test;
  - all `preregistered: true`;
  - one commit;
  - a clean working tree;
  - one device.

  If it fails, the failure is stated next to the results.

---

## 6. Required before the first full run (all $0)
1. Lead review of this document. In one commit, the lead flips `preregistered: true` in
   `configs/board_walk_experiment_8x8.yaml` and commits this file plus the code it names. That commit is
   the freeze.
2. At the freeze commit, `.venv/bin/python -m pytest -q` passes on the laptop. This includes
   `test_mps_matches_cpu_for_the_full_size_architecture`: forward pass and all sites within 1e-4, and a
   20-step training loss trajectory within 1e-3. A design-time check measured ≈ 3e-6 and ≈ 1e-6. If it
   fails, every run uses CPU (≈ 10.4 h).
3. Runs start from a clean working tree. The run script refuses a dirty tree unless `--allow-dirty-tree`
   is given, and records that flag.
4. Commands:
   - each model: `.venv/bin/python scripts/run_board_walk_experiment.py --config configs/board_walk_experiment_8x8.yaml --topology <t> --seed <k>`;
   - afterwards, the summary: `.venv/bin/python scripts/summarize_board_walk_experiment.py --config configs/board_walk_experiment_8x8.yaml`,
     which writes `results/board_walk_experiment_8x8/preregistered_summary/`.

---

## 7. Known limitations (stated in advance)
- **Scope:** toy 2-layer models, one hyperparameter setting (no LR sweep), 3 seeds. Per-topology claims
  are seed counts, not population inference. Results may depend on the cosine schedule (late "formation"
  coincides with LR decay).
- **Primary site:**
  - The embedding site can miss a board map held only in contextual sites. Contextual sites are
    confounded by context mixing (§3.2), so they are secondary and shown with step-0 baselines.
  - The embedding site also includes each square's mean position embedding. Position histograms differ
    slightly by square near walls and held-out edges; we expect this to be negligible next to the token
    embedding.
- **RSA:**
  - Candidates share most structure, so margins are small even for perfect embeddings (0.10–0.19 on
    noise-free MDS embeddings).
  - Euclidean distances between centered means are compared with graph geodesics. A curved embedding
    (e.g. a torus in R⁴) has chordal, not geodesic, distances. Spearman tolerates monotone distortion
    only.
  - Ground truth uses the full graph, including the 8 held-out edges. A model that learned exactly the
    training graph is slightly penalized, which is conservative for the own topology.
- **Seams:** direction labels are global, so on mobius and klein_bottle the direction words around a
  square straddling the flipped seam differ from interior squares (`board_topologies.py`). Seam-specific
  difficulty may reflect this labelling, not topology as such.
- **Timing resolution:** 500 steps after step 2,000. Formation and accuracy events at the same checkpoint
  are SIMULTANEOUS. The persistence requirement makes both steps conservative.
- **Q3 power:** 4 seam edges per model (§4.4).
- **Homology** is unreliable with 64 points (§4.5) and is descriptive only.
- **Device:** MPS is not bitwise reproducible; equivalence with CPU is checked (§6.2).

---

## 8. Design-time validation (no trained model involved)
- The statistics in §4.1–4.2 reproduce `rsa_model_selection_matrix` / `seam_pair_rsa` exactly.
- On noise-free classical-MDS embeddings of all five boards, they select the true topology and the true
  gluing (permutation p at its minimum).
- With isotropic noise of SD 0.5× the RMS coordinate, all 5 replicates were still selected for every
  topology and seam pair.
- With noise of SD 2×, selection mostly failed.
- On structureless Gaussian embeddings, neither criterion fired: 0/40 global, 0/32 seam.
- The untrained-model check of §3.2 used seed 100, which is not an experiment seed.
- The noise-free and structureless checks are unit tests in
  `tests/test_board_walk_preregistered_analysis.py`. The noise sweep and the untrained-model check were
  one-off design-time checks.

---

## Amendments

### Freeze note (2026-11-29): test fix only, no pre-registered content changed
- At the tagged freeze commit (`prereg-02-frozen`, d1fc9d3), two tests still encoded the pre-freeze state,
  so §6.2 ("pytest passes at the freeze commit") was not met there:
  - one test asserted `preregistered: false`;
  - the other ran the real config to check the "not pre-registered" refusal. With the flag on, it started
    a full training run in a temporary directory, which the 300 s test timeout killed. Nothing was
    written to `results/`, and no process remained.
- The lead's freeze command piped pytest through `tail`, which hid the failure.
- **Fix:** the first test now asserts `true`. The refusal test now uses a copy of the config with the flag
  off.
- Nothing in this document, the config values or the analysis code changed.
- The commit with the fixed tests, at which the full suite passes (377 tests), is tagged
  `prereg-02-frozen-r1`. **That is the operative freeze for §6.2.**
- No full-size board model had been trained at either commit.

### Amendment 1 (2026-11-29, implementation fix before any full run): untracked files do not count as "dirty"
- **The problem:** §6.3's dirty-tree refusal used `git status --porcelain`, which also lists untracked
  files. Model 1 of the campaign writes untracked result files under `results/`, so models 2–15 would have
  refused to start.
- **The fix:** "dirty" now means a **tracked** file differs from HEAD, which is what can make the code
  differ from the recorded commit. The full porcelain output, including untracked paths, is still
  recorded in every run's summary.
- **Tests:** `test_untracked_files_do_not_make_the_tree_dirty`.
- No pre-registered value or analysis changed.

### Amendment 2 (2026-11-29): campaign runs from a pinned git worktree; attempt 1 superseded
- **Attempt 1** started at commit bd2c257.
  - Model 1 (flat_grid seed 0) completed.
  - Models 2–15 were refused at start: a Modal launch for the gate (pre-registration 01) appended a ledger row
    to `COMPUTE_LEDGER.md` (a tracked file), so the shared working tree was dirty. The run script's refusal
    worked as designed.
  - Separately, D4 requires all 15 runs to share **one commit**, which the lead's ongoing commits in the
    shared tree would break during a 5-hour campaign.
- **The fix:** the campaign runs in a dedicated git worktree pinned to a single commit (this amendment's
  commit), outside the shared tree. Gate work and ledger updates cannot touch it. All 15 models are rerun
  there, including flat_grid seed 0, so D4's single-commit requirement holds.
- **Attempt 1's** flat_grid seed 0 output is kept, unused, in
  `results/board_walk_experiment_8x8__attempt1_superseded/`. Its metrics were not used for any decision; only
  the in-training progress check (seen-move and held-out-move accuracy) was viewed.
- **Board code:** no board code, config value or analysis changed (`git diff bd2c257..HEAD` on the board
  files is empty).
- **Device and settings** are unchanged (MPS).
