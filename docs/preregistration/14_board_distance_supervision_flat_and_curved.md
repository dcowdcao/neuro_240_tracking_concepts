# Pre-registration 14 (FROZEN 2026-12-02): Board models trained to output distances, on flat and curved boards (8×8)

**FREEZE COMMIT: git tag `prereg-14-frozen` (the commit that contains this line), 2026-12-02.**

**Status: FROZEN 2026-12-02 under David's "go" of 2026-12-02. David has not
reviewed this document line by line; every concrete parameter he did not specify is listed in §9. No registered run
existed at the freeze. A Modal smoke test of the pipeline (2 tiny runs, 30 steps, about 20 s each; app
ap-yFIaWxBhBi2TgpdirVH6F8) completed on 2026-12-02 before the freeze; only its completion was read.**
- **Approval so far.** David approved the experiment and its cost estimate on 2026-12-02 ("go"), after a plan and an
  estimate of $14–19 typical and about $45 worst case for 54 runs. He had not reviewed this document at the freeze. The
  concrete parameters he did not specify himself are listed in §9.
- **Results of this experiment: not yet seen.** No registered run exists. Before the freeze only smoke tests may
  launch.
- **Unregistered runs made while the code was built and reviewed (disclosed; no rule was changed after any of
  them):**
  - **The builder's CPU smoke runs and one 400-step truncated run.** They were looked at only for whether both
    losses fell.
  - **The independent reviewer's two 600-step CPU runs on 20,000 walks:**
    - torus, uniform, `all_pairs`: walk loss 4.55 → 0.24, query loss 3.22 → 0.13;
    - mobius, curved, `leak_free`: walk loss 4.55 → 0.33, query loss 3.78 → 0.77.

    Their scratch output also printed per-class distance accuracies at steps 0, 300 and 600. The lead did not read
    those accuracies.
  - None of these is a registered run. They are short, on CPU and on a tenth of the walks, and they are not results
    of this study.
- **Seen before this was written (stated plainly):**
  - the 15 models of pre-registration 07 (here called **arm A0**), including their outcome table, their held-out
    accuracies and their geometry;
  - the exploratory seam analysis in the addendum of Finding 11
    (`docs/findings/11_hypothesis_models_fail_exactly_on_the_non_orientable_boards.md`,
    `scripts/exploratory/board_seam_distances_trained_vs_held_out_edges.py`).
- **Design choices these influenced:**
  - **The seam-closure measure and its 1.5 threshold (Q2, §4 rule Q2).** They were chosen after seeing, in A0,
    that held-out left-right seam edges sit at about 1.0–1.3 neighbour distances on cylinder and torus and at about
    1.7–2.1 on Möbius and Klein bottle. The threshold was placed between the two groups. It is therefore fitted to
    A0, and A0's own classification by this rule is not a test of anything.
  - **The whole experiment.** The questions exist because A0 failed to extend the flipped seam to held-out seam
    edges. Q1's restriction to flat_grid, cylinder and torus ("boards that already form a map") is also read off
    A0.
  - No other threshold was fitted to A0. The 0.90 walk-validity threshold and the held-out-move rule are copied
    from pre-registration 07.
- After the freeze, any change goes in **Amendments**, with a date and a reason, and must be made *before* the data
  it affects are examined.

**Rules revised four times on 2026-12-02 (Revisions 1 to 4), after internal reviews of this draft and before any result
of arms A1 or A2 existed.** The reviews found rules that were ill-defined or would mislabel a foreseeable case; the
lead decided the fixes. The full list, with the old wording and the reason for each change, is in **Revisions before
the freeze**, at the end.
- **Revision 1:**
  - cell aggregation defined for labels and for excluded models (R0);
  - validity: three failure labels, and within one bin on curved boards only (changed again in Revision 2);
  - rounding fixed to half up;
  - Q1: named outcomes, and a second run on VALID pairs;
  - Q2: seam closure normalised within the edge's own rows; held-out moves counted on left-right seam edges only;
    the outcome is per model;
  - Q3: only pairs whose reference bins are distinct enter a label; two labels per model; label at > 50%;
  - Q4: a rule for a model whose uniform pair is not VALID (replaced in Revision 2);
  - staging and pairing stated.
- **Revision 2:**
  - RV: one within-one-bin criterion on every board;
  - Q2: the adjacent-partner flag is widened and flagged edges leave criterion (ii); LR_SEAM_MOVES_INFERRED needs
    more than half of the edges;
  - Q3: assignment within one bin of exactly one reference; AMBIGUOUS; TOO_FEW_PAIRS below 10 unordered pairs
    (both changed again in Revision 3);
  - Q4: replaced by a paired log-ratio statistic; UNPAIRED models get no label;
  - R0: the cell-level label for disagreeing seeds is SEEDS_DISAGREE;
  - "pipeline fault" defined;
  - the drafter's readings where Revision 1 was silent are accepted.
- **Revision 3:**
  - Q3: a prediction is assigned to the strictly nearest reference within one bin; AMBIGUOUS only on an exact tie;
  - Q3: a label needs at least 20 non-AMBIGUOUS ordered predictions, else TOO_FEW_PAIRS;
  - Q4: a row-permutation p-value added as a secondary measure (the rule is unchanged);
  - the drafter's readings where Revision 2 was silent are accepted.

- **Revision 4** (fixes a wrong label found during analysis review: a VALID model with a systematic +1-bin error
  would have been labelled DETOUR on curved boards):
  - Q3: a pair enters a label only if its true bin is at least 2 bins from every other applicable reference, and,
    on twisted boards, the detour and twin bins differ;
  - Q3: each model's mean signed bin error is reported next to its labels;
  - R0: INSUFFICIENT counts label-carrying models;
  - Q4: the secondary p-value is stated not to be a significance test.

**Further looks at A0 during the revisions (already-seen models; no A1 or A2 model existed).** All are in §2.8.
- After Revision 1: the revised seam-closure rule, and the old single-model Q4 statistic. The second showed that
  walks-only cylinder models already scored ≥ 0.5, which is why Revision 2 replaced Q4.
- After Revision 2: the final Q2 rules on the 12 glued A0 models (the walks-only baseline), and the design-time
  null check of the new Q4 statistic, which Revision 2 asks for.
- After Revisions 3 and 4: no further look at A0. The reachability check of the Q3 labels (§2.8) uses no model.

Authors: David Cao, Sophie Chen.

Design context:
- pre-registration 07 (`07_board_map_forcing.md`, frozen, campaign finished 2026-11-29; config
  `configs/board_map_forcing_8x8.yaml`; results `results/board_map_forcing_8x8/`): the walks, held-out edges, labels,
  model, schedule and geometry saving that this experiment reuses unchanged;
- Finding 11 and its addendum: the motivation;
- pre-registration 02: the decision rules 07 copied (margin, SELECTED, INFERRED).

---

## 0. Why this experiment

**What pre-registration 07 found (arm A0).** Fifteen 2-layer transformers were trained from scratch on walks over an
8×8 board with half of the intermediate squares hidden. Flat grid, cylinder and torus models formed a map of their
own board. Möbius and Klein-bottle models did not: by RSA their untwisted twins fit better.

**David's observation (2026-12-02).** The two boards whose map is not learned are exactly the two **non-orientable**
ones; the three that are learned are the orientable ones (Finding 11).

**What the exploratory addendum of Finding 11 added.** The Möbius and Klein models are not simply cylinders and
tori. They make the flipped gluing at the seam edges they were trained on, and leave the seam open at the held-out
seam edges. Cylinder and torus models close the seam everywhere, including at held-out seam edges.

**David's proposal (2026-12-02).** Train the model to **output distances** between squares, in addition to the
walks; and for non-flat manifolds use **non-uniform distances**, so that a board can be a curved surface and not
only a flat one with glued edges.

**What this lets us ask.**
- Distances are a second, direct source of information about the board's shape. If the twisted boards fail in A0
  because the walks do not carry enough information about the flip (the data explanation in Finding 11), giving the
  distances should fix them. If they fail because the model cannot build a map on which the fixed direction tokens
  act consistently (the mechanism proposed in Finding 11), giving the distances should not be enough.
- With non-uniform edge lengths, the same connections describe a curved surface. We can then ask whether the map
  carries the metric as well as the connections.

---

## 1. Questions

All questions are read at the final checkpoint (step 20,000), with 3 seeds per cell. The exact rules are in §4.

- **RV (validity).** Did the model learn the walk task, and does it give the right distance for ordinary pairs of
  squares it was never asked about in training?
  - *If yes:* the model computes distances from something that generalises across pairs, and its other answers can
    be interpreted.
  - *If the walk task is learned, trained pairs are right and untrained ordinary pairs are wrong:* the model has
    stored a table of the trained pairs (DISTANCE_MEMORIZED). Its answers on other pairs say nothing about a map.
  - *If the walk task is learned and even the trained pairs are wrong:* the distance task was not learned
    (DISTANCE_NOT_LEARNED).
  - *If the walk task is not learned:* WALK_INVALID.
  - Models with any of these three labels are shown. The first two are left out of the labels of Q2–Q5; a
    WALK_INVALID model is left out of every question.

- **Q1. Does distance supervision without leakage improve the map on boards that already form one?** Flat grid,
  cylinder and torus, uniform metric, arm A1 against the paired A0 model.
  - *Improves:* distance queries add useful pressure toward a map even where walks already suffice.
  - *Worsens:* the distance task competes with the walk task for the same embedding.
  - *No consistent change:* the walk task already fixes the map on these boards. This is also what a ceiling would
    look like (§6).

- **Q2. With all distances given, does the model hold the twisted boards?** Möbius and Klein bottle, both metrics,
  arm A2. "Hold" has two parts: the map closes the flipped (left-right) seam at the held-out seam edges (geometry),
  and the model predicts the never-seen moves across those same edges (behaviour).
  - *HELD (both):* the missing piece in A0 was information about the seam, and distances supply it.
  - *GEOMETRY_ONLY:* the squares are placed correctly, but the direction tokens are still not applied correctly
    across the flip.
  - *BEHAVIOUR_ONLY:* the moves are predicted without the squares being close in the embedding; the knowledge
    lives somewhere other than the map at the primary site.
  - *NOT_HELD:* even complete distance information does not make the model represent the flipped seam where it was
    not shown the moves.

- **Q3. Without leakage, which distance does the model give for held-out-dependent pairs?** Arm A1, all boards. These
  are the pairs whose true distance needs a held-out edge; A1 never trains on them.
  - *TRUE:* the model answers from a map of the full board, including edges it never walked.
  - *DETOUR:* the model answers from the graph it experienced, without the held-out edges.
  - *TWIN (Möbius and Klein only):* the model answers as if the seam were glued straight.
  - *OTHER / MIXED:* none of these describes the answers.
  - A prediction counts for the reference it is strictly nearest to, if that reference is within one bin.
  - Each model gets two labels: one for pairs that depend on a held-out left-right seam edge, one for pairs that
    depend on a held-out non-seam edge.

- **Q4. Does the map carry the metric on curved boards?** Curved boards, arms A1 and A2.
  - *METRIC_CARRIED:* squares joined by longer edges sit further apart in the embedding, more so than in the
    paired model trained on the uniform form of the same board. The map is a map of the curved surface.
  - *Not carried:* the embedding encodes the connections only, and the non-uniform distances are computed
    elsewhere (or memorised; see RV).

- **Q5. Orientability × curvature.** A descriptive table of seam closure and held-out seam-move inference for all 8
  glued boards in each arm. It shows whether the orientable / non-orientable split of Finding 11 survives distance
  supervision and curvature. No decision rule.

Decided before this document:
- by David (2026-12-02): train the model to output distances; use non-uniform distances for non-flat manifolds; run
  it ("go") within the estimate above;
- remaining parameter choices: listed in §9, pending David's review.

---

## 2. Design

Everything not listed here is identical to pre-registration 07 (`configs/board_map_forcing_8x8.yaml`): 8×8 boards,
the vocabulary and seeded square labels, 32-move walks, sparse observation with p = 0.5, 8 held-out edges per board
(4 seam + 4 non-seam where a seam exists), the 2-layer model (d_model 128), the optimiser, 20,000 steps, the
54-checkpoint schedule and the geometry saved at every checkpoint.

### 2.1 Boards = (topology, metric)

| topology (connections) | orientable | metric `uniform` | metric `curved` | profile name |
|---|---|---|---|---|
| flat_grid | yes | yes | (none) | – |
| cylinder | yes | yes | sphere band | `sphere_band` |
| mobius | no | yes | round Möbius (sphere-band lengths + flip) | `sphere_band` |
| torus | yes | yes | doughnut torus | `doughnut` |
| klein_bottle | no | yes | curved Klein (doughnut lengths + flip) | `doughnut` |

- **9 boards.**
- The move table and the walks of a curved board are **identical** to those of its uniform twin. Only the edge
  lengths differ, and edge lengths enter only through the distance queries.

### 2.2 Edge lengths

Rows r = 0…7, N = 8.
- All vertical (up/down) edges of a board have one length **v**.
- A horizontal (left/right) edge lies within one row r and has length **h_r**. A flipped-seam horizontal edge joins
  row r to row N − 1 − r; both rows have the same length by symmetry, so the edge has length h_r.

Profiles, before normalisation:
- **`uniform`:** v = 1, h_r = 1.
- **`sphere_band`:** latitude φ_r = (r − 3.5) × 16.875°. The rows span ±67.5°; the row centres are at ±8.4375°,
  ±25.3125°, ±42.1875°, ±59.0625°.
  - v = 16.875° in radians = 0.29452;
  - h_r = cos(φ_r) × 2π/8.
- **`doughnut`:** tube angle θ_r = (r + 0.5) × 45°, major radius R = 2, tube radius ρ = 1.
  - v = 2πρ/8;
  - h_r = 2π(R + ρ cos θ_r)/8.

**Normalisation.** All lengths of a board are multiplied by one constant so that the mean length over all undirected
edges of that board (its own topology's edge list) is exactly 1.0.

**Normalised lengths** (computed at drafting from the formulas above and `list_undirected_edges`; the training code
must reproduce them in a test):

| board | edges (vertical + horizontal) | scale factor | v | h_0 = h_7 | h_1 = h_6 | h_2 = h_5 | h_3 = h_4 |
|---|---|---|---|---|---|---|---|
| cylinder, `sphere_band` | 120 (56 + 64) | 2.140752 | 0.6305 | 0.8644 | 1.2458 | 1.5199 | 1.6631 |
| mobius, `sphere_band` | 120 (56 + 64) | 2.140752 | 0.6305 | 0.8644 | 1.2458 | 1.5199 | 1.6631 |
| torus, `doughnut` | 128 (64 + 64) | 0.848826 | 0.6667 | 1.9493 | 1.5885 | 1.0782 | 0.7174 |
| klein_bottle, `doughnut` | 128 (64 + 64) | 0.848826 | 0.6667 | 1.9493 | 1.5885 | 1.0782 | 0.7174 |

- **The twisted and untwisted twins have the same lengths.** The mean is taken over each board's own edge list, so
  this was computed and not assumed. It holds because the flip replaces the seam edge of row r by one joining rows
  r and N − 1 − r, and h_r = h_(N−1−r) in both profiles. Each pair of rows {r, N − 1 − r} therefore keeps 16
  horizontal edges, and the multiset of edge lengths is unchanged.
- In both profiles the vertical edges are shorter than the mean horizontal edge (mean h = 1.3233 on the sphere
  band, 1.3333 on the doughnut).
- Longest / shortest horizontal edge: 1.92 on the sphere band (longest in the middle rows), 2.72 on the doughnut
  (longest in rows 0 and 7, the outer equator).

**Ground-truth distance** d_true between two squares = the weighted shortest-path length over the board graph
(Dijkstra). For the uniform metric this equals the existing unweighted geodesic distance; a test asserts it.

### 2.3 Distance queries

- **New tokens,** appended **after** the existing vocabulary so that every existing token id is unchanged: one `DIST`
  token, then 32 distance-bin tokens.
- **Bins.** bin(d) = min(31, floor(d / 0.5 + 0.5)), that is, round half up: bin width 0.5 edge units, 32 bins.
  Uniform boards use only even bins.
- **Query sequence:** `[DIST, token(A), token(B), bin(d(A, B))]`, right-padded exactly like the walk sequences, to
  the walk sequence length.
- **Pairs are ordered,** with A ≠ B: 64 × 63 = 4,032 ordered pairs.
- **Loss target.** The only loss target in a query is the bin token (position 3). The walk loss targets are
  unchanged.

### 2.4 Pair classes and arms

The classes are defined on **unordered** pairs, per (topology, metric, seed):
- **`held_out_dependent`:** |d_true − d_train_graph| > 1e-9, where d_train_graph is the weighted shortest path on
  the board graph with the 8 held-out edges removed.
  - Each such pair is sub-labelled by which held-out edges lie on some shortest path of the full board:
    - **LR-seam-dependent:** only held-out left-right seam edges;
    - **TB-seam-dependent:** only held-out top-bottom seam edges (torus and klein_bottle);
    - **non-seam-dependent:** only held-out non-seam edges;
    - **more than one kind:** recorded and reported, but it enters no Q3 label.
  - The code records, per pair, the list of held-out edges that lie on some shortest path.
- **`ordinary_held_out`:** a uniformly random 10% (rounded) of the remaining pairs, drawn from a new seed stream.
- **`trained_ordinary`:** the rest.

Arms:

| arm | name | training sequences | distance queries drawn from |
|---|---|---|---|
| **A0** | walks only | the 128 walks per step (pre-registration 07's 15 models; already run) | none |
| **A1** | `leak_free` | the same 128 walks + 32 queries | `trained_ordinary` only |
| **A2** | `all_pairs` | the same 128 walks + 32 queries | `trained_ordinary` + `held_out_dependent` (targets = d_true) |

- `ordinary_held_out` pairs are never trained in either arm, and are the same set in A1 and A2.
- A1 is called leak-free because no trained query has a target that depends on a held-out edge.

### 2.5 Training, and pairing with A0

- **Each training step:** the **same 128 walks as A0** (same seeds, same batch order, same observation masks, same
  held-out edges), plus **32 query sequences** drawn uniformly with replacement from the arm's trained ordered
  pairs. The queries use a **new seed stream** that does not disturb any existing stream.
- **One forward pass.** The 128 walk rows and the 32 query rows go through the model together, as one batch of 160
  rows.
- **Loss** = walk cross-entropy (mean over walk targets, as now) + 1.0 × query cross-entropy (mean over the 32
  queries).
- **Gradient clipping** at norm 1.0 acts on the gradient of that sum. When the clip is active, the walk part of an
  update can therefore be smaller than A0's update on the same walk batch.
- **Initial weights** (`distance_supervision.model_initialisation: walk_only_weights_plus_new_token_rows`):
  - every parameter shared with the A0 model of the same (topology, seed) starts at A0's initial value: all blocks,
    the position embeddings, and the embedding rows, unembedding columns and unembedding biases of the 69 walk
    tokens;
  - the values are bit-equal to A0's when both models are built on the same machine. A0's saved CUDA step-0
    checkpoints differ from a rebuild by at most 1.5e-7 (float rounding);
  - the embedding rows and unembedding columns of the 33 new tokens are drawn from a new seed stream (child 14 of
    the run seed) at the same scale; the new biases are 0.
- **Pairing.** Every A1 and A2 model is paired with the A0 model of the same (topology, seed). The pairing covers
  the **data** (walks, masks, held-out edges and batch order) **and the initial weights of the shared parameters**.
  A curved board has the same walks as its uniform twin, so the A0 model of that topology and seed is the
  walks-only reference for both metrics. A curved model and its uniform pair (Q4) share everything except the
  query targets and the pair classes.
- Model, optimiser, 20,000 steps, the 54-checkpoint schedule, p = 0.5 and the geometry saving are those of
  `configs/board_map_forcing_8x8.yaml`.

### 2.6 Runs and stages

- **9 boards × 2 arms × 3 seeds (0, 1, 2) = 54 runs.**
- **Stage 1:** the 5 uniform boards (30 runs).
- **Stage 2:** the 4 curved boards (24 runs).
- **Both stages are frozen together** in this one pre-registration.
- Stage-1 results may be read before stage 2 is launched, but **no rule may change after stage 1 is read**.
- Stage 2 is launched unless stage 1 shows a pipeline fault. A pipeline fault is a crashed run, a failed provenance
  check, or a failed design-time test; never an outcome label.

### 2.7 What every run saves

Everything a pre-registration 07 run saves (weights, evaluation record, square-token and current-location
representations at every checkpoint, RSA point estimates), and in addition:
- **In the dataset metadata:**
  - metric, profile, edge lengths (v and h_r after normalisation), arm;
  - the three pair classes, as lists of unordered pairs;
  - the d_true and d_train_graph matrices (64 × 64, node-index order);
  - bin width and number of bins;
  - for mobius and klein_bottle, the twin distance matrix d_twin: the same metric on the untwisted connectivity
    (mobius → cylinder, klein_bottle → torus).
- **At every checkpoint:**
  - the predicted bin for all 4,032 ordered pairs: the argmax restricted to the 32 bin tokens, and separately
    whether the unrestricted argmax is a bin token (e.g. `distance_predictions/step_XXXXXX.npz`);
  - in the evaluation record, per pair class: exact-bin accuracy and mean absolute error in edge units.
    Within-one-bin accuracy (rule RV) is computed from the saved predictions.

### 2.8 Design-time numbers (no A1 or A2 model involved)

Computed at drafting from the spec's formulas and the held-out edges recorded in A0's `dataset_metadata.json`.
They describe the task, not any result. The training code must reproduce them. The last three tables use the A0
models, which had already been seen.

| board | `held_out_dependent` pairs of 2,016 (seeds 0, 1, 2) | of those, bin(d_true) = bin(d_train_graph) | largest bin of d_true or d_train_graph |
|---|---|---|---|
| flat_grid, uniform | 114, 124, 121 | 0 | 28 |
| cylinder, uniform | 104, 94, 69 | 0 | 22 |
| mobius, uniform | 175, 127, 197 | 0 | 16 |
| torus, uniform | 81, 65, 47 | 0 | 16 |
| klein_bottle, uniform | 105, 82, 70 | 0 | 14 |
| cylinder, curved | 569, 417, 415 | 115, 124, 87 | 17 |
| mobius, curved | 578, 445, 493 | 132, 109, 120 | 15 |
| torus, curved | 243, 435, 269 | 30, 80, 39 | 17 |
| klein_bottle, curved | 305, 538, 385 | 60, 112, 82 | 16 |

- Bin 31 (the cap) is never reached.
- Held-out left-right seam edges per model: 4 on cylinder and mobius; 2, 3, 2 (seeds 0, 1, 2) on torus and
  klein_bottle, whose other held-out seam edges are top-bottom.
- On the curved boards about 20% of the ordinary pairs lie within 0.05 edge units of a bin boundary; on the uniform
  boards none do.

**Pairs that enter each Q3 label, and reachability of the labels** (design-time; no model involved). A pair enters
under the entry condition of rule Q3. Five simulated answer patterns were run through the rule for every board, seed
and label: always bin(d_true); always bin(d_train_graph); on mobius and klein_bottle, always bin(d_twin); and
always one bin above, and always one bin below, bin(d_true). The last two stand for a VALID model with a systematic
one-bin error; they must never be labelled DETOUR or TWIN.

The table gives the number of ordered pairs that enter (seeds 0, 1, 2). This is the denominator of the three exact
patterns, none of whose predictions is AMBIGUOUS. **Bold** = below 20, so the label is TOO_FEW_PAIRS whatever the
model does.

| board | LR-seam label: pairs entering | non-seam label: pairs entering |
|---|---|---|
| flat_grid, uniform | – | 228, 248, 242 |
| cylinder, uniform | 48, 96, 72 | 86, 80, 66 |
| mobius, uniform | 140, 104, 146 | **14, 6**, 36 |
| torus, uniform | 48, 48, 24 | 48, 52, 42 |
| klein_bottle, uniform | 40, 52, 30 | **16, 2, 6** |
| cylinder, curved | 94, 34, 84 | 210, 144, 132 |
| mobius, curved | 86, 76, 32 | 28, **0**, 80 |
| torus, curved | 130, 44, **16** | 50, 180, 136 |
| klein_bottle, curved | 20, 20, **10** | **6, 6, 2** |

- **The three exact patterns get their intended label (TRUE, DETOUR, TWIN) in every cell that is not bold.**
- **The two one-bin-off patterns are never labelled DETOUR or TWIN,** on any board, seed or label. Where the label
  is reachable they are labelled TRUE, except in the cells listed next, where so many of their predictions are
  AMBIGUOUS (the detour or twin bin is exactly two bins from the true bin) that the label is TOO_FEW_PAIRS.
- **One bin above the truth gives TOO_FEW_PAIRS in:** cylinder curved seed 1, LR-seam (14 left); mobius curved seed
  0, non-seam (14); mobius curved seed 2, LR-seam (8); torus curved seed 1, LR-seam (4); klein_bottle uniform seed
  2, LR-seam (18); klein_bottle curved seeds 0 and 1, LR-seam (0). One bin below the truth is labelled TRUE in
  every reachable cell.
- **Labels that cannot be reached, by cell:**
  - non-seam label, uniform mobius: only seed 2 can carry a real label, so the cell can only be TOO_FEW_PAIRS;
  - non-seam label, uniform klein_bottle: TOO_FEW_PAIRS on every seed;
  - non-seam label, curved klein_bottle: TOO_FEW_PAIRS on every seed;
  - non-seam label, curved mobius: seed 1 is TOO_FEW_PAIRS; a real cell label needs seeds 0 and 2 to agree;
  - LR-seam label, curved torus: seed 2 is TOO_FEW_PAIRS; a real cell label needs seeds 0 and 1 to agree;
  - LR-seam label, curved klein_bottle: seed 2 is TOO_FEW_PAIRS, and seeds 0 and 1 have exactly 20 predictions
    each, so a single AMBIGUOUS prediction makes either of them TOO_FEW_PAIRS.
- **Why pairs fail the entry condition.** On curved boards most `held_out_dependent` pairs have a detour bin within
  one bin of the true bin (for example 170 of 264 LR-seam-dependent ordered pairs on curved cylinder seed 0, and
  190 of 220 on curved klein_bottle seed 0). On uniform mobius and klein_bottle the non-seam-dependent pairs mostly
  have a twin distance equal to the true distance (86 of 104 on uniform mobius seed 0). The counts by reason are
  reported for every model with the results.

**A0 under the final Q2 rules** (already-seen walks-only models; this is the baseline for Q2 and Q5, not a
result of this experiment). Per held-out LR seam edge: rows joined, ratio_true / ratio_other, and whether the edge
was INFERRED in pre-registration 07 (I) or not (–). An asterisk marks an adjacent-partner flag.

| A0 model | per edge | (i) mean ratio_true ≤ 1.5 | (ii) unflagged: true < other | SEAM_CLOSED | edges INFERRED | LR_SEAM_MOVES_INFERRED | outcome |
|---|---|---|---|---|---|---|---|
| cylinder seed 0 | r0 1.26/1.98 I; r2 1.18/1.38 I; r4* 1.23/1.07 I; r5 1.15/1.35 I | 1.21 yes | 1.20 < 1.57 yes | yes | 4 of 4 | yes | HELD |
| cylinder seed 1 | r1 1.17/1.79 I; r2 1.23/1.55 I; r5 1.18/1.53 I; r6 1.10/1.75 I | 1.17 yes | 1.17 < 1.66 yes | yes | 4 of 4 | yes | HELD |
| cylinder seed 2 | r2 1.09/1.52 I; r4* 1.26/1.24 I; r5 1.29/1.62 I; r7 1.46/2.38 I | 1.28 yes | 1.28 < 1.84 yes | yes | 4 of 4 | yes | HELD |
| torus seed 0 | r4* 1.17/1.15 I; r5 1.14/1.86 I | 1.15 yes | 1.14 < 1.86 yes | yes | 2 of 2 | yes | HELD |
| torus seed 1 | r2 1.17/2.30 I; r5 1.20/2.32 I; r6 1.15/2.20 I | 1.17 yes | 1.17 < 2.27 yes | yes | 3 of 3 | yes | HELD |
| torus seed 2 | r2 1.05/2.17 I; r7 0.99/1.29 I | 1.02 yes | 1.02 < 1.73 yes | yes | 2 of 2 | yes | HELD |
| mobius seed 0 | r0–7 2.26/2.10 –; r1–6 2.03/1.78 –; r2–5 2.09/1.88 –; r2–5 2.10/1.88 – | 2.12 no | 2.12 vs 1.91 no | no | 0 of 4 | no | NOT_HELD |
| mobius seed 1 | r0–7 2.50/2.33 –; r1–6 1.88/1.75 –; r2–5 2.01/1.78 –; r3–4* 1.99/1.65 – | 2.10 no | 2.13 vs 1.95 no | no | 0 of 4 | no | NOT_HELD |
| mobius seed 2 | r1–6 2.03/1.92 –; r2–5 2.05/1.94 –; r2–5 2.26/1.94 –; r3–4* 2.01/1.56 – | 2.09 no | 2.11 vs 1.94 no | no | 0 of 4 | no | NOT_HELD |
| klein_bottle seed 0 | r2–5 1.76/1.46 –; r2–5 1.80/1.46 – | 1.78 no | 1.78 vs 1.46 no | no | 0 of 2 | no | NOT_HELD |
| klein_bottle seed 1 | r1–6 1.92/1.79 –; r2–5 2.06/1.75 –; r3–4* 2.18/1.72 – | 2.05 no | 1.99 vs 1.77 no | no | 0 of 3 | no | NOT_HELD |
| klein_bottle seed 2 | r1–6 1.90/1.73 –; r3–4* 2.02/1.76 – | 1.96 no | 1.90 vs 1.73 no | no | 0 of 2 | no | NOT_HELD |

- Walks-only baseline: every orientable glued board is HELD on every seed; every non-orientable one is NOT_HELD on
  every seed. Q2 and Q5 ask whether A1 and A2 move the second group.
- The 1.5 threshold lies between the two groups (1.02–1.28 against 1.78–2.12). It was fitted to them (status
  header).
- The flag matters on the straight seams: on the flagged row-4 edges the other gluing is as close as the true one
  (1.23 / 1.07; 1.26 / 1.24; 1.17 / 1.15) although the seam is closed.
- No A0 model has all its held-out LR seam edges flagged, so criterion (ii) is applicable for every seed's edge
  set, in every arm.

**Design-time null check of the Q4 statistic** (rule Q4 item 8; already-seen A0 models, which have no metric
information). The statistic of rule Q4 with two A0 models of the same topology and different seeds as "C" (first
seed) and "U" (second seed), against that topology's curved lengths:

| A0 topology | curved lengths | seeds (0, 1) | seeds (0, 2) | seeds (1, 2) |
|---|---|---|---|---|
| cylinder | `sphere_band` | −0.19 | −0.08 | +0.06 |
| mobius | `sphere_band` | −0.21 | −0.18 | +0.11 |
| torus | `doughnut` | −0.04 | +0.03 | +0.07 |
| klein_bottle | `doughnut` | −0.44 | −0.09 | +0.34 |

- Mean −0.05; 10 of the 12 values are within ±0.21. The two largest are both on klein_bottle (−0.44 and +0.34).
  No value reaches the 0.5 threshold.
- The wall effect that broke the old statistic is gone: cylinder is at −0.19 to +0.06, where the old statistic
  gave 0.62–0.81.
- The null is wider than 56 independent edges would give (a standard deviation of about 0.13). The 56 edges lie in
  8 rows with 4 distinct lengths, and part of the difference between two models is shared within a row (9–32% of
  the variance of x_e on cylinder, mobius and klein_bottle; 4–6% on torus). The three values of a topology also
  share models.
- This null uses different seeds, so different initial weights and different walks. In the experiment C and U share
  the seed, the walks and the vocabulary size, so their unrelated differences should be smaller than here.

**The old single-model Q4 statistic on A0** (descriptive; the reason Revision 2 replaced it). Spearman ρ over the
56 interior horizontal edges between a model's own embedding distances and the curved length of the edge's row,
seeds 0, 1, 2:

| A0 board | against profile | ρ |
|---|---|---|
| cylinder | `sphere_band` | 0.68, 0.81, 0.62 |
| mobius | `sphere_band` | 0.28, 0.37, 0.50 |
| torus | `doughnut` | 0.19, 0.21, 0.13 |
| klein_bottle | `doughnut` | 0.00, 0.50, 0.13 |

---

## 3. Measures

- **Embedding distance.** Euclidean, full dimension, between square-token representations at the primary site, as
  saved in `node_representations/step_020000.npz` (`site::blocks.0.hook_resid_pre`). Node index = row × 8 + col.
- **Primary site:** `blocks.0.hook_resid_pre`, as in pre-registrations 02 and 07.
- **Own-board RSA ρ:** Spearman correlation between the embedding distances of the 64 squares and the model's own
  board distances (METRICS_GLOSSARY, "Own-board rho").
- **LR seam:** the left-right seam: the flipped one on mobius and klein_bottle, the straight one on cylinder and
  torus. **Held-out LR seam edges:** the held-out edges that cross it. (The top-bottom seam of torus and
  klein_bottle is the TB seam.)
- **Interior horizontal neighbours:** pairs (r, c), (r, c + 1) with c = 0…6 (not across the seam).
- **Other-gluing partner** of a square on the LR seam: the square the opposite gluing would join it to. On mobius
  and klein_bottle it is the same-row partner; on cylinder and torus it is the flipped-row partner.
- **Held-out edge INFERRED:** pre-registration 07's per-edge rule: ≥ 0.5 of the edge's 128 final-move test walks
  are correct.
- **Exact-bin accuracy:** the share of ordered pairs whose predicted bin (argmax restricted to the 32 bin tokens)
  equals the true bin. **Within-one-bin accuracy:** the share with |predicted bin − true bin| ≤ 1.

---

## 4. Pre-registered decision rules

Applied at the final checkpoint (step 20,000). A cell is one (board, arm) with 3 seeds. These are the rules after
Revision 4 (2026-12-02); the wording they replace is listed in **Revisions before the freeze**.

### R0. Cell aggregation
1. Each model gets a per-model label.
2. The denominator is always the 3 seeds. A model excluded by RV carries no label and cannot be one of the seeds
   that share a label.
3. A cell's label is the label shared by at least 2 of its 3 seeds; otherwise the cell is **SEEDS_DISAGREE**.
   (MIXED is a model-level label of Q3 only.)
4. A cell with fewer than 2 label-carrying models is **INSUFFICIENT**.

### RV. Validity
1. **Walk part** (unchanged from pre-registration 07): walk validation destination accuracy ≥ 0.90. A model
   failing it is **WALK_INVALID**.
2. **Distance part,** one criterion on every board: within-one-bin accuracy (|predicted bin − true bin| ≤ 1, that
   is, an error of at most 0.5 edge units in bin centres) ≥ 0.90 on `ordinary_held_out` pairs. Exact-bin accuracy is
   reported alongside.
3. A model failing the distance part is:
   - **DISTANCE_MEMORIZED** if its within-one-bin accuracy on the trained pairs of its own arm is ≥ 0.90;
   - **DISTANCE_NOT_LEARNED** otherwise.
4. A model passing both parts is **VALID**.
5. DISTANCE_MEMORIZED and DISTANCE_NOT_LEARNED models are excluded from the labels of Q2–Q5, and still shown.
6. WALK_INVALID models are excluded from every question.
7. A0 models have no distance output; only the walk part applies to them.

### R-round. Bins
bin(d) = min(31, floor(d / 0.5 + 0.5)) (round half up).

### Q1. Distance supervision on boards that already form a map
Uniform flat_grid, cylinder and torus; arm A1 against the paired A0 model (9 pairs).
1. Statistic: own-board RSA ρ at the primary site, A1 minus A0.
2. Test: two-sided exact sign test at 0.05 on the paired differences. Ties are dropped, and their number is
   reported.
3. Outcome, worded as in pre-registration 07's D4:
   - **"Distance supervision increases own-board ρ"** iff p < 0.05 with more increases than decreases;
   - **"decreases"** under the mirror-image condition;
   - otherwise **"no consistent paired change"**.
4. The test is run on all 9 pairs, and again on the pairs whose A1 model is VALID. A pair with a WALK_INVALID
   model is in neither.
5. Also reported: the mean difference.
6. Power, stated in advance: with 9 pairs and no ties the test needs at least 8 of 9 differences of one sign
   (8 of 9 gives p = 0.039; 7 of 9 gives p = 0.18).
7. Ceiling, stated in advance: own-board ρ in A0 at step 20,000 is flat_grid 0.90–0.93, cylinder 0.84–0.87, torus
   0.97–0.98, which limits this test.

### Q2. Holding the twisted boards with all distances given
Arm A2, mobius and klein_bottle, both metrics (4 cells, 12 models). Per model:

1. **Per held-out LR seam edge (a, b)** under the true gluing:
   - denominator = the mean embedding distance of the interior horizontal neighbours in the rows of a and b (both
     rows pooled);
   - ratio_true = dist(a, b) / denominator;
   - ratio_other = the mean of dist(a, b′) and dist(a′, b), divided by the same denominator, where b′ and a′ are the
     other-gluing partners (§3).
2. **Adjacent-partner flag.** An edge is flagged if its true partner and its other-gluing partner are vertical
   neighbours: flipped-seam edges joining rows 3 and 4, and straight-seam edges in row 3 or row 4.
3. **SEAM_CLOSED** iff both:
   - (i) mean(ratio_true) ≤ 1.5, over all held-out LR seam edges, flagged ones included;
   - (ii) mean(ratio_true) < mean(ratio_other), over the unflagged held-out LR seam edges only.

   If no unflagged edge remains, criterion (ii) is NOT_APPLICABLE, and SEAM_CLOSED rests on (i) alone, flagged.
   Both ratios are reported per edge.
4. **LR_SEAM_MOVES_INFERRED.** More than half of the held-out LR seam edges are INFERRED (2 of 2, 2 of 3, 3 of 4;
   edge accuracy ≥ 0.5, pre-registration 07's per-edge rule). This replaces 07's pooled seam class for this
   experiment; 07's class also counted top-bottom seam edges.
5. **Per-model outcome:**
   - **HELD:** SEAM_CLOSED and LR_SEAM_MOVES_INFERRED;
   - **GEOMETRY_ONLY:** SEAM_CLOSED only;
   - **BEHAVIOUR_ONLY:** LR_SEAM_MOVES_INFERRED only;
   - **NOT_HELD:** neither.
6. **Cell outcome** by R0.
7. Secondary:
   - the margin criterion of pre-registrations 02 / 07. On curved boards the candidates are the four glued
     topologies with the model's own profile lengths, plus the uniform flat_grid. On uniform boards they are 07's
     five uniform boards;
   - persistent homology by field.

### Q3. Which distance for held-out-dependent pairs, without leakage
Arm A1, all 9 boards.
1. **Entry condition, on every board.** A `held_out_dependent` ordered pair enters a label only if:
   - bin(d_true) differs by at least 2 bins from every other applicable reference bin (bin(d_train_graph); and
     bin(d_twin) on mobius and klein_bottle); and
   - on mobius and klein_bottle, bin(d_train_graph) ≠ bin(d_twin).

   Pairs failing the condition are reported with counts by reason. Uniform boards are unaffected in practice by
   the 2-bin part, because their reference bins are even.
2. **Applicable references:** TRUE = bin(d_true); DETOUR = bin(d_train_graph); and, on mobius and klein_bottle,
   TWIN = bin(d_twin).
3. **Assignment, on every board.** A prediction is assigned to:
   - the strictly nearest applicable reference bin, if that reference is within one bin;
   - **AMBIGUOUS,** on an exact tie between nearest references. AMBIGUOUS predictions are reported and excluded
     from the label's denominator;
   - **OTHER,** if no reference is within one bin.
4. **Sub-labels** (§2.4): LR-seam-dependent, TB-seam-dependent, non-seam-dependent. Pairs depending on more than
   one kind are reported but enter no label. TB-seam-dependent pairs are reported and carry no label.
5. **Two labels per model,** one for its LR-seam-dependent pairs and one for its non-seam-dependent pairs: the
   class (TRUE, DETOUR, TWIN or OTHER) with > 50% of the denominator, else **MIXED**. flat_grid has no seam and
   gets only the non-seam-dependent label.
6. **Minimum count.** A label needs at least 20 non-AMBIGUOUS ordered predictions in its denominator; otherwise
   the label is **TOO_FEW_PAIRS**. TOO_FEW_PAIRS is a model-level label for R0.
7. **Cell label** by R0, for each of the two labels.
8. The fractions of every class, and the AMBIGUOUS count, are reported for every sub-label.
9. Secondary: each model's mean signed bin error (predicted − true) on `ordinary_held_out` pairs is printed next to
   its Q3 labels.

### Q4. The metric on curved boards
Every curved-board model C, arms A1 and A2 (4 boards × 2 arms × 3 seeds = 24 models), with its paired uniform-form
model U (same topology, arm and seed).
1. For each interior (non-seam) horizontal edge e:

   x_e = log( dC_e / mean_e′(dC_e′) ) − log( dU_e / mean_e′(dU_e′) ),

   where d is the embedding distance between the edge's two squares, and each mean is over that model's interior
   horizontal edges.
2. Statistic: the Spearman ρ, over the 56 interior horizontal edges, between x_e and the curved board's true edge
   length.
3. **METRIC_CARRIED** iff ρ ≥ 0.5; otherwise **METRIC_NOT_CARRIED**.
4. A model whose pair U is not VALID is **UNPAIRED** and gets no label; it carries no label for R0.
5. Cell label by R0.
6. Descriptive only: the old single-model statistic (the Spearman ρ between a model's own interior horizontal edge
   distances and the true lengths), for A0, A1 and A2. It is already ≥ 0.5 for walks-only cylinder models (§2.8),
   because rows next to the top and bottom walls have shorter horizontal-neighbour distances for reasons unrelated
   to any metric.
7. Also reported: RSA against the curved distances minus RSA against the uniform distances.
8. Design-time null check (done, §2.8): the same statistic between A0 models of different seeds of one topology,
   against that topology's curved lengths.
9. Secondary, reported per model: a one-sided row-permutation p-value for ρ. The 8 rows' true lengths are permuted
   over the rows (all 8! permutations, or 10,000 random ones), and p is the share of permutations whose ρ is at
   least the observed one. It does not enter the label. **It is not calibrated on the null and must not be read as
   a significance test:** an A0 null pair reached ρ = +0.34 with p = 0.004.

### Q5. Orientability × curvature
A table, for all 8 glued boards in each arm, of SEAM_CLOSED and LR_SEAM_MOVES_INFERRED as defined in Q2 (on
cylinder and torus the LR seam is the straight one). A0 is included from pre-registration 07 for the uniform
boards; its values under the final rules are in §2.8. Descriptive; no outcome label.

### Status of each analysis

| status | analyses |
|---|---|
| pre-registered, primary | RV labels; Q1 outcome on all pairs; Q2 per-model and cell outcome; Q3 the two labels per model and cell; Q4 METRIC_CARRIED per model and cell |
| pre-registered, secondary | Q1 on VALID pairs only, and the mean difference; exact-bin accuracy; Q2 margin criterion and persistent homology by field; Q2 per-edge ratios and the adjacent-partner flags; Q3 fractions per sub-label, the AMBIGUOUS counts, the TB-seam and multi-kind pairs, and Q4 RSA(curved) − RSA(uniform); Q4 row-permutation p-value (not a significance test); Q3 mean signed bin error; Q3 counts of pairs failing the entry condition, by reason |
| pre-registered, descriptive | Q5 table; the old single-model Q4 statistic; the WALK_INVALID, DISTANCE_MEMORIZED, DISTANCE_NOT_LEARNED and UNPAIRED models |
| exploratory | **everything not listed in this section.** It must be labelled exploratory wherever it is reported. This includes earlier checkpoints, other sites, the per-class accuracies and errors over training, and any analysis of the query-position activations. |

---

## 5. Predictions

The spec fixes no expected result. For each question the competing hypotheses are stated with what each predicts.
Where Finding 11 points in a direction, that is a **post hoc expectation** (formed after seeing A0), not a
prediction made blind.

**RV.**
- *Map-based distances:* accuracy on `ordinary_held_out` pairs is high, and the model is VALID.
- *Table lookup:* trained pairs are right and `ordinary_held_out` pairs are not (DISTANCE_MEMORIZED).
- *Task too hard at this size or step count:* trained pairs are wrong too (DISTANCE_NOT_LEARNED).
- No expectation is stated. 90% of the ordinary pairs are trained, and each is seen many times, so memorisation is
  possible. The criterion is within one bin on every board; exact-bin accuracy is reported beside it.

**Q1.**
- *Distances help:* "increases" (A1's own-board ρ is higher than A0's in at least 8 of 9 pairs).
- *Distances compete with the walks:* "decreases" (lower in at least 8 of 9).
- *Walks already fix the map:* "no consistent paired change".
- No expectation is stated. A0's ρ on these boards is already 0.84–0.98, so there is little room to improve
  (§6).

**Q2.**
- *Data explanation* (Finding 11, "What does not yet support it"): A0 fails on the flipped seam because half of the
  seam edges are held out and the walks rarely disambiguate the flip. A2 supplies the missing information as
  distances. Predicts SEAM_CLOSED, and HELD if the model can then also apply the directions across the seam
  (LR_SEAM_MOVES_INFERRED).
- *Direction-consistency mechanism* (Finding 11): no single displacement per direction token is consistent on a
  non-orientable board. Predicts that held-out flipped-seam moves are still not inferred: NOT_HELD, or GEOMETRY_ONLY
  if the distance loss places the squares correctly without the moves following.
- *Post hoc expectation from Finding 11's addendum:* the flip is learned where it is shown and not extended. In A2
  the held-out seam pairs' distances are shown, but their moves still are not. That suggests GEOMETRY_ONLY is more
  likely than HELD. This is an expectation, not a rule.
- BEHAVIOUR_ONLY is predicted by neither account; it would point to knowledge held outside the primary-site map.
- In A0 no held-out flipped-seam edge was INFERRED on any Möbius or Klein model (0 of 12 and 0 of 7 edges), so
  LR_SEAM_MOVES_INFERRED starts from zero on these boards.

**Q3.**
- *Full-board map:* TRUE.
- *Experienced graph:* DETOUR.
- *Untwisted map* (Möbius and Klein): TWIN.
- *Post hoc expectation from A0 and Finding 11's addendum,* for the LR-seam-dependent label: on cylinder and
  torus, where A0 closes the seam at held-out edges, TRUE; on Möbius and Klein, where A0 leaves the held-out
  flipped seam open and does not make the straight gluing either, not TRUE, with DETOUR more likely than TWIN.
- For the non-seam-dependent label Finding 11 gives no direction. On uniform Möbius, uniform Klein and curved Klein
  the cell's non-seam label will be TOO_FEW_PAIRS whatever the model does (§2.8).

**Q4.**
- *Metric in the map:* relative to its uniform pair, the curved model stretches the rows with long edges and
  shrinks the rows with short ones: METRIC_CARRIED.
- *Connections only:* the curved and the uniform model place the squares alike, ρ is near 0, METRIC_NOT_CARRIED;
  the distances are computed or stored elsewhere.
- No expectation is stated, and Finding 11 does not bear on it. Between unrelated A0 models the statistic ranged
  from −0.44 to +0.34 (§2.8).

**Q5.**
- *Orientability is what matters:* the non-orientable boards differ from the orientable ones in every arm and both
  metrics, in SEAM_CLOSED and in LR_SEAM_MOVES_INFERRED.
- *Information is what matters:* the split is present in A0 and A1 and absent in A2.
- *Curvature interacts:* closure differs between the uniform and curved form of the same topology.
- Descriptive; no expectation is stated.

---

## 6. Known limits (stated in advance)

From the spec:
- **3 seeds** per cell.
- **One model size.**
- **The curved forms are grid approximations.** There are no poles, and distances run along grid routes, not along
  true geodesics of the surface.
- **Curved and uniform distances are highly correlated,** so RSA differences between them are small by
  construction.
- **Weak negative information in A1.** Excluding the held-out-dependent pairs from training still tells the model
  something about them: a pair that is never queried is one whose distance is not the short-cut-free one.
- **A distance table can be memorised.** Hence rule RV.

Further limits seen at drafting:
- **Thresholds fitted to A0.** The seam-closure measure and its 1.5 threshold were chosen after seeing A0 (status
  header). After each revision the rule was applied to A0 again (§2.8). No threshold in
  RV and Q1–Q4 has been piloted on a distance-supervised model.
- **In A2 the distance of each held-out seam pair is itself a trained target.** A held-out edge's own two squares
  are a `held_out_dependent` pair with a distance of one edge length. SEAM_CLOSED in A2 is then partly the direct
  effect of a trained target, not an inference. LR_SEAM_MOVES_INFERRED is the part that is not handed over.
- **Within one bin is a loose criterion.** It allows the predicted bin centre to be up to 0.5 edge units from the
  true bin's centre. On uniform boards, where true distances are whole edges, it accepts the two neighbouring half
  bins and nothing else. On curved boards the vertical edges are 0.63–0.67 long, so an answer can be wrong by most
  of one vertical edge and still count. Exact-bin accuracy is reported beside it.
- **Q3 uses a minority of the held-out-dependent pairs on curved boards.** The entry condition removes every pair
  whose true bin is within one bin of another reference: most pairs on curved boards (§2.8). The labels describe
  the pairs where the references are far apart, which are the pairs with the longest detours.
- **Some Q3 labels cannot be reached** (§2.8). The non-seam label is TOO_FEW_PAIRS by construction on uniform
  mobius (cell level), uniform klein_bottle and curved klein_bottle. On curved mobius (non-seam), curved torus
  (LR-seam) and curved klein_bottle (LR-seam) one seed is TOO_FEW_PAIRS, so the cell needs the other two to agree.
- **Curved klein_bottle is close to unmeasurable in Q3.** Its LR-seam label has exactly 20 entering predictions on
  seeds 0 and 1 and 10 on seed 2. A model with one AMBIGUOUS prediction, or with a one-bin-high error, is
  TOO_FEW_PAIRS there.
- **A one-bin-high VALID model can be TOO_FEW_PAIRS in other cells too** (listed in §2.8). It is never labelled
  DETOUR or TWIN. The mean signed bin error is printed beside the labels so that this case can be recognised.
- **A1 removes very different shares of pairs.** `held_out_dependent` is 2–10% of the pairs on the uniform boards
  and 12–29% on the curved ones (§2.8), because with unequal edge lengths a single held-out edge is the unique
  shortest route for many more pairs. A1 and A2 therefore differ more on the curved boards.
- **Few held-out left-right seam edges.** SEAM_CLOSED is a mean over 4 edges on mobius and over 2 or 3 on
  klein_bottle (and torus, in Q5). With 2 edges, LR_SEAM_MOVES_INFERRED needs both.
- **Flagged edges.** Dropping the flagged edges leaves criterion (ii) resting on a single edge for klein_bottle seed
  2 and torus seed 0.
- **Excluded models shrink the cells.** With one model that carries no label (excluded by RV, or UNPAIRED in Q4), a
  cell's label needs the two remaining models to agree; with two such models the cell is INSUFFICIENT.
- **Q1 has little room and little power.** A0's own-board ρ on these boards is already near ceiling (flat_grid
  0.90–0.93, cylinder 0.84–0.87, torus 0.97–0.98), and the sign test needs 8 of 9 pairs.
- **The pairing with A0 covers the data and the initial weights of the shared parameters, not the training
  dynamics.** The 33 new tokens add embedding rows and unembedding columns that A0 does not have, drawn from a new
  seed stream. A0's saved step-0 weights (CUDA) differ from the rebuilt initial values by at most 1.5e-7. From the
  first step on, the query rows change every update.
- **A1 and A2 differ from A0 in more than the queries' content.**
  - Each step is one forward pass of 160 rows instead of 128.
  - The loss is walk cross-entropy + 1.0 × query cross-entropy.
  - Gradient clipping at norm 1.0 acts on the summed gradient, so a walk update can be smaller than A0's on the
    same walk batch. A difference from A0 (Q1) can come from this smaller effective walk step as well as from
    what the queries teach.
- **Stage 1 is read before stage 2 runs.** No rule may change in between, but the curved runs are not blind to the
  uniform results. Q4 needs both stages.
- **The Q4 null is not tight.** Between unrelated A0 models the statistic reached −0.44 and +0.34 on klein_bottle
  (§2.8), against a threshold of 0.5. The 56 edges are not independent: they lie in 8 rows with 4 distinct lengths.
  No null value reached 0.5, but 12 dependent values cannot bound the false-positive rate. The paired models of
  the experiment share seed and walks, which should narrow the null; this is not measured.
- **Q4 depends on the uniform pair.** A curved model whose uniform pair is not VALID gets no label, so one failed
  uniform run removes a curved model from Q4.
- **Q4 looks only at horizontal edges inside the board.** It does not test the vertical / horizontal length ratio,
  and its 56 edges take only 4 distinct lengths.
- **The projective plane and the sphere with poles are not in this experiment** (§9). The test of Finding 11 that
  needs a third non-orientable board, and the sheared torus, are still open.
- **Everything in pre-registration 07 §7 that concerns the walks and the geometry applies unchanged** (toy models,
  one hyperparameter setting, RSA candidates that share most of their structure, 64 points for homology, CUDA not
  bitwise reproducible).

---

## 7. Compute and cost

All figures are the launcher's dry estimate (`modal_apps/run_board_distance_supervision_on_modal.py`,
`dry_estimate`). The typical figures rest on an **estimate** of 8.0 min per run, not on a measurement.

- **Runs:** 54, in two stages (30 uniform, then 24 curved).
- **Container:** one per run: Modal A100 + 2 cores + 8 GiB, at **$0.00062696 per second**.
- **Concurrency:** at most **8 containers at once**. The account allows 10 GPUs at once across all apps; the lead
  checks the account's running GPU containers before each launch. **The two stages are never run concurrently.**
- **Timeout:** **22 minutes per run**, inherited from pre-registration 07, whose slowest A0 run took 546 s. The
  worst case is every run reaching its timeout.
- **Budget item:** `board_distance` in `COMPUTE_LEDGER.md`: allocated about **$19**, hard cap **$45**, approved by
  David on 2026-12-02 (his approved estimate: $14–19 typical, about $45 worst case).

| launch | runs | typical | worst case |
|---|---|---|---|
| smoke test (2 tiny runs; budget item `smoke`) | 2 | $0.23 | $0.38 |
| stage 1: uniform boards | 30 | $9.03 | $24.83 |
| stage 2: curved boards | 24 | $7.22 | $19.86 |
| **stages 1 + 2** | **54** | **$16.25** | **$44.69** (cap $45) |

- **Reference cost.** The 15 pre-registration 07 runs cost **$3.92** actual, 5.2–9.3 min each. A run here has the
  same walks plus 32 query rows per step (160 rows instead of 128) and one extra evaluation of 4,032 pairs per
  checkpoint.
- **Timing run.** The smoke test uses a tiny model and cannot measure the time of a full run. So the **first
  registered run (klein_bottle, uniform, `all_pairs`, seed 0) is launched alone**, as a timing run.
  - Only its completion, its wall-clock time and its cost are read before the rest of stage 1 is launched.
  - If it takes more than 15 minutes, the timeout is raised, and the estimates are recomputed and shown to David,
    before the rest is launched.
  - It is a registered run and is part of the 54; it is not rerun.
- **A run that hits the timeout is not resumed mid-run.** It is rerun from step 0 with a longer timeout.
- **Budget.** At the freeze the account had spent **$131.52 of $250**. That is already past the $125 soft warning
  line, which is soft by David's decision of 2026-11-30. After this experiment about **$73.8** would be left in the
  worst case and about **$102** in the typical case.
- If a recomputed worst case exceeds the $45 cap, nothing further launches and David decides.
- **Storage.** As pre-registration 07: weights, evaluation record and representations at every checkpoint on the
  Modal Volume, committed after every checkpoint, plus the distance predictions of §2.7. Disk use was not
  estimated separately; pre-registration 07 used about 0.11 GB per run.

---

## 8. To do before the freeze

1. David reviews this document, and in particular §9.
2. Done 2026-12-02: the lead decided the rule questions raised at drafting and in two further reviews (Revisions
   1 to 4; see **Revisions before the freeze**).
3. Training code: done, and passed an independent review with no bug and no leak path found. Training, evaluation
   and analysis code, with tests, including:
   - the normalised edge lengths of §2.2 and the counts of §2.8;
   - every rule of §4 on hand-built cases, including the excluded-model, UNPAIRED, AMBIGUOUS, TOO_FEW_PAIRS, all-edges-flagged and
     equal-reference-bin cases; and the A0 values of §2.8 reproduced by the analysis code;
   - uniform weighted distance = the existing geodesic distance;
   - existing token ids unchanged;
   - the walks, masks and batch order of an A1 / A2 run are identical to A0's;
   - the new seed streams disturb no existing stream.
4. Smoke test on Modal (pipeline only; it cannot time a full run). The timing run of §7 follows the freeze.
5. A config with `preregistered: true`, set in the freeze commit together with this document; the full test suite
   exits with code 0 at that commit.
6. David's "go" for each launch's printed worst case.

---

## 9. Parameter choices not yet reviewed by David

David specified: train the model to output distances; use non-uniform distances for non-flat manifolds; run it within
the approved estimate. Every concrete parameter below remains open until David reviews it.

| # | choice | value | note |
|---|---|---|---|
| 1 | share of distance queries | 20% of the sequences, implemented as **32 queries added to the 128 walks** (160 per step) | the walks are not reduced, so the walk stream is identical to A0's |
| 2 | loss weight of the query term | **1.0** | walk mean + 1.0 × query mean |
| 3 | distance output | classification into bins: **bin width 0.5, 32 bins**, capped at bin 31, **round half up** | uniform boards use only even bins; the cap is never reached (§2.8) |
| 4 | pairs | **ordered**, A ≠ B (4,032); classes defined on unordered pairs | both orders of a held-out pair are held out |
| 5 | ordinary hold-out | **10%** of the non-dependent pairs, random, new seed stream | the same set in A1 and A2 |
| 6 | curved profile for cylinder and mobius | `sphere_band`, **latitude range ±67.5°** | no poles |
| 7 | curved profile for torus and klein_bottle | `doughnut`, **R = 2ρ** | longest / shortest horizontal edge 2.72 |
| 8 | normalisation | **mean edge length = 1.0** over the board's own edge list | makes bins comparable across boards |
| 9 | two arms | A1 `leak_free` and A2 `all_pairs`, as defined in §2.4 | |
| 10 | RV thresholds | walk accuracy ≥ **0.90** (from 07); **within-one-bin** accuracy on `ordinary_held_out` pairs ≥ **0.90** on every board; DISTANCE_MEMORIZED vs DISTANCE_NOT_LEARNED split at trained-pair accuracy **0.90** | Revisions 1 and 2 |
| 11 | cell aggregation (R0) | label shared by **2 of 3** seeds, else SEEDS_DISAGREE; denominator always 3; excluded models carry no label; fewer than 2 label-carrying models = INSUFFICIENT | Revisions 1, 2 and 4 |
| 12 | Q1 | boards (flat_grid, cylinder, torus), statistic (own-board ρ), two-sided sign test at **0.05**, ties dropped; run on all pairs and on VALID pairs | wording of 07's D4 |
| 13 | Q2 seam closure | (i) mean ratio_true ≤ **1.5**, normalised by the interior horizontal neighbours **of the edge's own rows**; (ii) smaller than mean ratio_other over the edges without an **adjacent-partner flag** | measure and threshold chosen after seeing A0; re-checked on A0 after each revision |
| 14 | Q2 behaviour | LR_SEAM_MOVES_INFERRED: **more than half** of the held-out **left-right** seam edges INFERRED | replaces 07's pooled seam class, which A0 Klein models passed on top-bottom edges alone |
| 15 | Q3 | entry: true bin at least **2 bins** from every other applicable reference, and detour bin ≠ twin bin on twisted boards; assignment to the **strictly nearest reference within one bin**, AMBIGUOUS on a tie, else OTHER; two labels per model at **> 50%**; at least **20 non-AMBIGUOUS ordered predictions**, else TOO_FEW_PAIRS; mean signed bin error printed beside the labels | Revisions 1 to 4. The first draft's tie order (TRUE, DETOUR, TWIN) is dropped |
| 16 | Q4 | paired log-ratio statistic against the uniform-form model; Spearman ρ ≥ **0.5**; UNPAIRED models get no label; row-permutation p-value (all 8! or **10,000** permutations, one-sided) as secondary, not a significance test | Revisions 2, 3 and 4; replaces the single-model statistic, which walks-only cylinder models already passed |
| 17 | staging | both stages frozen together; stage 1 may be read before stage 2; no rule change after; stage 2 runs unless stage 1 shows a pipeline fault (crashed run, failed provenance check or failed design-time test) | Revisions 1 and 2 |
| 18 | pairing and initial weights | data **and** the initial weights of every parameter shared with A0 (`walk_only_weights_plus_new_token_rows`); the 33 new tokens' rows and columns from a new seed stream (child 14) at the same scale, new biases 0 | chosen by the lead, 2026-12-02; replaces Revision 1's "data only" |
| 18b | batching and clipping | one forward pass of 160 rows; loss = walk CE + 1.0 × query CE; clip at norm 1.0 on the summed gradient | as implemented; a walk update can be smaller than A0's |
| 18c | timing run | the first registered run (klein_bottle, uniform, `all_pairs`, seed 0) is launched alone; timeout raised if it takes more than 15 min | §7 |
| 19 | not included | the **projective plane** and the **sphere with poles** | their curvature is concentrated at irregular corner squares (projective plane) or at the poles (sphere), not spread over the board as in the two profiles used here |
| 20 | stages | uniform boards first (30 runs), curved boards second (24 runs) | |
| 21 | what is saved | §2.7 | |

---

## Revisions before the freeze

**Revision 1 (2026-12-02).** Made after an internal review of this draft, by the lead, before any A1 or A2 model
existed. Reason for each change in brackets.

1. **Cell aggregation (R0).** Was: "a cell passes a per-model criterion if at least 2 of its 3 seeds do". Now: a
   label shared by 2 of 3 seeds, else MIXED; denominator always 3; INSUFFICIENT below 2 VALID models. [The old
   rule did not cover multi-class labels or excluded models.]
2. **Validity (RV).** Was: exact-bin accuracy ≥ 0.90 on every board; one failure label, DISTANCE_MEMORIZED, excluded
   from Q2–Q5. Now: within one bin on curved boards; DISTANCE_MEMORIZED only if trained pairs are right, else
   DISTANCE_NOT_LEARNED; WALK_INVALID excluded from every question. [About 20% of curved ordinary pairs lie within
   0.05 of a bin boundary; the old label also covered models that never learned the task.]
3. **Rounding.** Was: round(d / 0.5). Now: floor(d / 0.5 + 0.5). [Unambiguous at ties.]
4. **Q1.** Added the three outcome wordings of 07's D4, the tie rule, a second run on VALID pairs, and the ceiling
   statement. [The old rule named a test and no outcome.]
5. **Q2 seam closure.** Was: mean true-gluing distance ≤ 1.5 × the model's mean interior horizontal-neighbour
   distance over the whole board, and smaller than "the mean distance to the other-gluing partner". Now: each edge
   is normalised by the interior horizontal neighbours of its own rows; the other-gluing term is defined per edge
   from both endpoints; row-3/4 edges are flagged. [On a curved board a map that carries the metric puts a closed
   seam edge of doughnut row 0 or 7 at about 1.46 × the board mean; the other-gluing mean was not defined.]
6. **Q2 behaviour.** Was: 07's seam class INFERRED. Now: LR_SEAM_MOVES_INFERRED, over held-out left-right seam edges
   only. [07's class pools top-bottom seam edges; two A0 Klein models already passed it with no flipped-seam edge
   inferred.]
7. **Q2 outcome.** Was: a cell outcome from two criteria, each "passing". Now: a four-way outcome per model, and the
   cell by R0. [The old wording had two readings that could disagree.]
8. **Q2 secondary margin.** The candidate set on curved boards is now stated. [flat_grid has no curved form.]
9. **Q3.** Was: all `held_out_dependent` pairs "whose reference bins differ", ties resolved in the order TRUE,
   DETOUR, TWIN; fractions for seam-dependent and non-seam-dependent pairs; label at ≥ 50%. Now: pairs with
   bin(d_true) ≠ bin(d_train_graph), and on twisted boards three distinct reference bins; sub-labels LR-seam,
   TB-seam, non-seam; two labels per model at > 50%; no tie order. [With the tie order, a model that always
   answered the twin distance would have been labelled TRUE on uniform Klein seed 2 (42 of 70 pairs).]
10. **Q4.** Added METRIC_NOT_CARRIED as the name of the negative label, and the UNPAIRED rule. [The paired uniform
    model may itself be excluded.]
11. **Q5.** Uses the Q2 definitions, including LR_SEAM_MOVES_INFERRED.
12. **Staging and pairing** stated (§2.5, §2.6). [The spec had not said whether stage 1 may be read first, or
    whether the initial weights are paired.]

Points where Revision 1 was silent and the drafter's reading was written in (**accepted in Revision 2**):
- R0: an excluded model carries no label at all, so it cannot make up a pair of seeds sharing a negative label;
- RV: "trained pairs" are the pairs trained in the model's own arm; A0 models are judged on the walk part only;
- Q1: a pair with a WALK_INVALID model is dropped from the "all 9 pairs" run as well;
- Q2: on uniform boards the secondary margin uses 07's five uniform candidates;
- Q3: TB-seam-dependent pairs carry no label; flat_grid gets only the non-seam-dependent label;
- Q4: the negative label is named METRIC_NOT_CARRIED.

**Revision 2 (2026-12-02).** Made by the lead after a second internal review, before any A1 or A2 model existed.
It supersedes Revision 1 where they differ.

1. **RV.** Was (Revision 1): exact bin on uniform boards, within one bin on curved boards. Now: within one bin on
   every board, for `ordinary_held_out` pairs and for the trained-pair split; exact-bin reported alongside. [Two
   criteria made validity easier on curved boards and not comparable across metrics.]
2. **Q2 flag.** Was: edges joining rows 3 and 4 flagged, and kept in both criteria. Now: the adjacent-partner flag
   also covers straight-seam edges in row 3 or row 4; flagged edges are dropped from criterion (ii) and kept in
   (i); NOT_APPLICABLE if none is left. [On A0, closed straight-seam edges in row 4 had the other gluing as close
   as the true one.]
3. **Q2 behaviour.** Was: at least half of the held-out LR seam edges INFERRED. Now: more than half. [With 2 edges,
   one was enough.]
4. **Q3 assignment.** Was: the predicted bin equal to a reference bin. Now: within one bin of exactly one
   applicable reference; AMBIGUOUS if more than one; OTHER if none. [RV accepts one-bin misses, and exact matching
   counted them as OTHER.]
5. **Q3 minimum count.** New: at least 10 unordered pairs in the denominator, else TOO_FEW_PAIRS. [Some labels
   rested on 1 to 8 pairs.]
6. **Q4.** Was: the Spearman ρ between a model's own interior horizontal edge distances and the true lengths,
   ≥ 0.5 and above the paired uniform model's; UNPAIRED models judged on ρ ≥ 0.5 alone. Now: the paired log-ratio
   statistic of rule Q4, ρ ≥ 0.5; UNPAIRED models get no label; the old statistic is descriptive. [Walks-only
   cylinder models already scored 0.62–0.81 on the old statistic.]
7. **R0.** The cell-level label for seeds that share no label is SEEDS_DISAGREE; MIXED is kept for the model-level
   Q3 label. [MIXED had two meanings.]
8. **Staging.** "Pipeline fault" defined as a crashed run, a failed provenance check or a failed design-time test.
9. **A0 own-board ρ.** The measured values replace "about 0.87–0.98".

Points where Revision 2 was silent and the drafter's reading was written in (**accepted in Revision 3**):
- Q3: the conditions of Revision 1 on which pairs enter (bin(d_true) ≠ bin(d_train_graph); three distinct
  reference bins on twisted boards) still apply before the assignment;
- Q3: TOO_FEW_PAIRS is a model-level label like the others for R0;
- Q4: UNPAIRED models carry no label for R0, like excluded models.

**Revision 3 (2026-12-02).** Made by the lead after a third internal review, before any A1 or A2 model
existed. It supersedes Revision 2 where they differ.

1. **Q3 assignment.** Was (Revision 2): within one bin of exactly one applicable reference; AMBIGUOUS if within one
   bin of more than one. Now: the strictly nearest applicable reference, if within one bin; AMBIGUOUS only on an
   exact tie; OTHER if none is within one bin. [On curved boards two references are often one bin apart. An exact
   answer was then AMBIGUOUS and left the denominator, while a miss on the far side was assigned. On curved
   klein_bottle a model answering one reference exactly would have been TOO_FEW_PAIRS on every seed.]
2. **Q3 minimum.** Was: at least 10 unordered pairs in the denominator. Now: at least 20 non-AMBIGUOUS ordered
   predictions. [The denominator is counted in ordered predictions after AMBIGUOUS ones are removed.]
3. **Q4.** Rule unchanged. Added as secondary: a one-sided row-permutation p-value per model. [The 56 edges lie in
   8 rows, so the null of ρ is wider than 56 independent edges would give (§2.8).]

**Revision 4 (2026-12-02).** Made by the lead before any A1 or A2 model existed, to fix a wrong label found by
the analysis review. It supersedes the earlier revisions where they differ.

1. **Q3 entry condition.** Was (Revision 1, kept through Revision 3): bin(d_true) ≠ bin(d_train_graph); on twisted
   boards, three distinct reference bins. Now: bin(d_true) at least 2 bins from every other applicable reference
   bin; on twisted boards, bin(d_train_graph) ≠ bin(d_twin); pairs failing it reported with counts by reason. [On
   curved boards 39–76% of the entering pairs had bin(d_train_graph) = bin(d_true) + 1. A VALID model with a
   systematic +1-bin error answered the detour bin on those pairs and would have been labelled DETOUR.]
2. **Q3 extra report.** New, secondary: each model's mean signed bin error on `ordinary_held_out` pairs, printed
   next to its Q3 labels. [It shows whether a label could come from a systematic offset.]
3. **R0.** Was: a cell with fewer than 2 VALID models is INSUFFICIENT. Now: fewer than 2 label-carrying models.
   [In Q4 a VALID model can be UNPAIRED and carry no label.]
4. **Q4 secondary p-value.** Stated as not calibrated on the null and not a significance test. [An A0 null pair
   reached ρ = +0.34 with p = 0.004.]

Consequences recomputed at design time (§2.8): one-bin-off answer patterns are never labelled DETOUR or TWIN; more
Q3 labels are TOO_FEW_PAIRS by construction than under Revision 3.

**Design decision: model initialisation (2026-12-02, by the lead, before any A1 or A2 result).** Not a rule
change.
- Was (Revision 1): the pairing with A0 covers the data only; the initial weights differ because the vocabulary is
  larger (`fresh_with_extended_vocabulary`).
- Now: `walk_only_weights_plus_new_token_rows`. Every parameter shared with the A0 model of the same (topology,
  seed) starts at A0's initial value; the 33 new tokens' embedding rows and unembedding columns come from a new
  seed stream (child 14) at the same scale; new biases are 0 (§2.5).
- Reason: it removes initialisation noise from the paired comparisons, Q1 above all.

**Pre-freeze edits (2026-12-02; no rule changed).** §2.5 and §6 now state the single 160-row forward pass, the
summed loss and the clipping of the summed gradient. The status header discloses the unregistered CPU runs made
while the code was built and reviewed. §7 is filled from the launcher's dry estimate and adds the timing run.

## Decisions at freeze

(not frozen)

## Amendments

(none)
