# Pre-registration 15 (FROZEN 2026-12-03): Seam exposure on the twisted boards: share of seam-crossing moves and number of held-out seam edges (8×8)

**FREEZE COMMIT: git tag `prereg-15-frozen` (the commit that contains this line), 2026-12-03.**

**Status: FROZEN 2026-12-03 under David's "i want you to do the run" and "okay, you have
my permission to run" of 2026-12-03. Written and revised twice on 2026-12-03 (Revisions 1 and 2) before the freeze. David
chose the fixed bias weight himself (see below) but has not reviewed this document line by line; §9 lists every
parameter he did not specify. No registered run existed at the freeze. A Modal smoke test of the pipeline (2 tiny runs,
30 steps, about 20 s each; launch record `results/board_seam_exposure_launch_records/20261203T213544Z_SMOKE_TEST.json`)
completed before the freeze; only its completion was read. The data and training code passed an independent review
(no bug; no path by which a held-out edge reaches training). Known gap, left as a limit: if showing more of the seam
made a model lose edges it inferred at level 4, Q-examples reads NO_EFFECT (there is no EXAMPLES_HURT outcome); the
per-edge accuracies at every level would show it.**
- **Approval so far, in David's words (2026-12-03, typos corrected).**
  - The idea: "for each model, we should see a greater percentage of moves that cross the left-right seam, as that
    appears to be the only thing that dictates the geometry, other than distance".
  - The size and the second factor: "i think we should do seam share raised to like 25%, and then held-out increase
    as well".
  - Then: "maybe lets drop 25% to 20%. then, i want you to do the run". This followed a draft plan and an estimate of
    about $14 typical and about $42.70 worst case for 51 runs.
  - Then, after the design check below: "okay, you have my permission to run".
- **The seam share was changed before any run (Revision 1).** David first set the share to 20%. The design check
  (§2.7, table D) showed that 20% cannot be reached without the walker bouncing back and forth across one seam
  edge. Three options were put to him: a fixed weight of 8; exactly 20% with bouncing; a fixed share of 8%. On
  2026-12-03 he chose **"Fixed bias, ~9%"**: the fixed weight w = 8, with the no-reversal exception and no
  calibration. The condition is named `seam_biased_w8`.
- **David has not reviewed this document.** Every concrete parameter he did not specify himself is listed in §9.
- **Results of this experiment: not yet seen.** No model of this experiment exists.
- **Seen before this was written (stated plainly):**
  - all 15 models of pre-registration 07 (here **arm A0**, the walks-only models), with their outcome table, their
    held-out accuracies and their geometry;
  - Finding 11 and its exploratory seam analysis (addendum), and Finding 12 (pre-registration 14): on Möbius and
    Klein bottle no model, walks-only or distance-trained, inferred a single held-out flipped-seam move (0 in all
    30 twisted models), while cylinder and torus models inferred every held-out seam move;
  - the measured seam share of the pre-registration 07 training walks (seed 0): about 3.6% of moves cross the
    left-right seam on Möbius and cylinder, about 5.0% on Klein bottle; 4 of the 8 Möbius left-right seam edges
    are in training, each traversed about 58,000 times.
- **Design choices these influenced:**
  - **The whole experiment.** The question exists because A0 and pre-registration 14 never inferred a held-out
    flipped-seam move.
  - **The seam-closure measure and its 1.5 threshold** are those of pre-registration 14, which fitted them to A0.
    A0's own classification by these rules is not a test of anything.
  - **One cell, (mobius, `uniform`, level 4), is A0 itself,** already seen: NOT_INFERRED on all three seeds (0 of 4
    edges each).
  - **Q-shape part (ii) is "margin > 0"** and not pre-registration 07's full SELECTED criterion, because one
    working A0 cylinder model fails SELECTED (§2.7, table B).
  - The 0.90 validity threshold is copied from pre-registration 07.
- **Rules revised twice on 2026-12-03 (Revisions 1 and 2),** after internal reviews of the draft and before any run
  of this experiment. The list, with the old wording and the reason for each change, is in **Revisions before the
  freeze**, at the end.
- After the freeze, any change goes in **Amendments**, with a date and a reason, and must be made *before* the data
  it affects are examined.

Authors: David Cao, Sophie Chen.

Design context:
- pre-registration 07 (`07_board_map_forcing.md`, frozen; config `configs/board_map_forcing_8x8.yaml`; results
  `results/board_map_forcing_8x8/`): the model, schedule, walks, sparse observation, held-out tests and geometry
  saving that this experiment reuses;
- pre-registration 14 (`14_board_distance_supervision_flat_and_curved.md`, frozen, tag `prereg-14-frozen`) §3 and
  §4: the definitions of the left-right seam, seam closure, LR_SEAM_MOVES_INFERRED and cell aggregation, and their
  code (`src/analysis/board_distance_supervision_metrics.py`);
- Findings 11 and 12: the motivation.

---

## 0. Why this experiment

**What has been seen.** Möbius and Klein-bottle models learn the flipped-seam moves they are shown and never infer
one they were not shown. Cylinder and torus models infer every held-out straight-seam move. Distance supervision
(pre-registration 14) pulled the held-out flipped-seam squares together in the map and changed nothing in the
behaviour.

**David's hypothesis (2026-12-03).** "For each model, we should see a greater percentage of moves that cross the
left-right seam, as that appears to be the only thing that dictates the geometry, other than distance." Everywhere
but at the seam a Möbius walk looks like a cylinder walk, and in the pre-registration 07 walks only about 3.6% of
the moves cross the left-right seam.

**The second factor.** David: "and then held-out increase as well". The lead's reading and addition: the number of
*distinct* seam connections shown may matter more than the share of moves. On Möbius, 4 of the 8 flipped-seam
edges are held out, so the model sees only 4 examples of the flip (Finding 11, addendum: "the design itself hides
much of the twist"). The factor is therefore how many flipped-seam edges are held out, from 4 down to 0 (§9,
choice 1).

**Question.** Do the models fail to infer held-out flipped-seam moves because they see too little of the seam: too
small a share of seam-crossing moves, or too few distinct seam connections?

This is the data control named in Finding 11 ("raise the rate of seam-crossing walks on Möbius/Klein, to rule out
the data explanation"), with the number of shown seam edges added as a second factor.

---

## 1. Questions

All questions are read at the final checkpoint (step 20,000), with 3 seeds per cell. The exact rules are in §4.

- **Q-share. Does a larger share of seam-crossing moves make the model infer held-out flipped-seam moves?** Same
  board, same held-out edges, same seed; walks `uniform` against `seam_biased_w8`.
- **Q-examples. Does showing more of the distinct flipped-seam edges make the model infer the remaining ones?**
  Same board and share; 4, 2 or 1 of the 8 flipped-seam edges held out; judged on the same edges at each level.
- **Q-shape. Shown the whole flipped seam (level 0), does the model hold the twisted shape?** Geometry only: no
  flipped-seam edge is left to test behaviour on.
- **Q-control. Does the biased walk distribution itself damage the boards that work?** Cylinder (for Möbius) and
  torus (for Klein bottle) at `seam_biased_w8`.

Decided before this document:
- by David (2026-12-03): the hypothesis; a raised seam share, first 25%, then 20%, then, after the design check,
  the fixed weight ("Fixed bias, ~9%"); "held-out increase as well"; run it within the estimate;
- by the lead: the reading of the second factor as the number of distinct seam connections shown;
- remaining parameter choices: listed in §9, pending David's review.

---

## 2. Design

Walks only. **There are no distance queries** and no distance tokens; the vocabulary is pre-registration 07's 69
tokens. Everything not listed here is identical to pre-registration 07 (`configs/board_map_forcing_8x8.yaml`).

### 2.1 Factors, cells and runs

Two factors on the twisted boards:
- **Seam share:** `uniform` (walks as in pre-registration 07) or `seam_biased_w8` (seam-crossing moves weighted 8
  to 1, §2.3).
- **Hold-out level k:** the number of flipped (left-right) seam edges, of the 8, that are held out: 4, 2, 1 or 0.

| board | share | levels k | runs (seeds 0, 1, 2) |
|---|---|---|---|
| mobius | `uniform` | 2, 1, 0 (k = 4 is the existing A0 models: reused, **not rerun**) | 9 |
| mobius | `seam_biased_w8` | 4, 2, 1, 0 | 12 |
| klein_bottle | `uniform` | 4, 2, 1, 0 | 12 |
| klein_bottle | `seam_biased_w8` | 4, 2, 1, 0 | 12 |
| cylinder (control for mobius) | `seam_biased_w8` | the pre-registration 07 held-out set | 3 |
| torus (control for klein_bottle) | `seam_biased_w8` | the pre-registration 07 held-out set | 3 |

- **51 runs.**
- Run names: `<topology>__seam_biased_w8__heldout<k>__seed<s>`, `<topology>__uniform__heldout<k>__seed<s>`,
  `<topology>__seam_biased_w8__control__seed<s>`.
- The existing A0 cylinder and torus models are the `uniform` controls.
- The existing A0 mobius models are the (mobius, `uniform`, k = 4) cell.
- No existing Klein-bottle model is a cell of this design (§2.2).

### 2.2 Held-out sets

- **Non-seam held-out edges:** exactly the pre-registration 07 set of the same (topology, seed), in every cell
  (4 edges).
- **mobius.**
  - Level 4: exactly the pre-registration 07 set of that seed (4 left-right seam edges).
  - Order those 4 edges with a **new seed stream**. Then move every edge with the adjacent-partner flag (a flipped
    edge joining rows 3 and 4) to the **end** of the order.
  - Level 2 = the first two, level 1 = the first one, level 0 = none. The sets are nested.
- **klein_bottle.**
  - The top-bottom (straight) seam held-out edges stay exactly the pre-registration 07 set of that seed (2, 1, 2
    edges for seeds 0, 1, 2), at every level.
  - Level 4: the pre-registration 07 left-right held-out edges of that seed (2, 3, 2 of them), **extended to 4** by
    drawing further left-right seam edges with the new seed stream, **from the unflagged edges only**, subject to
    the existing validity rule: every held-out edge keeps a completing face, and the training graph stays
    connected.
  - Then order the 4 with the new stream (after the extension), move flagged edges to the end, and take nested
    subsets for levels 2, 1, 0 as on mobius.
- **cylinder and torus (controls):** the pre-registration 07 held-out set, unchanged.
- **The held-out set of a (topology, seed, level) is the same in the `uniform` and the `seam_biased_w8` cell.**
- **Why flagged edges go last:** levels 1 and 2 then never contain a flagged edge (every level-4 set has at least 3
  unflagged edges, §2.7), so criterion (ii) of seam closure always applies there.
- **Mirror pairs.** For each level-2 set the metadata records whether its two edges join the same two rows.
- Every held-out set must pass the existing validity checks of `src/data/generate_board_random_walks.py`. If a
  level-4 extension cannot be found, the pipeline stops and reports; the rule is not changed silently.
- New seed streams must not disturb existing ones: children 0–11 of the run seed belong to the walk pipeline,
  12–14 were used by pre-registration 14; this experiment uses children 15 and above.

### 2.3 Seam-biased walks (`seam_biased_w8`)

- **Training walks only.**
- **Rule.** At each step the walker picks among its allowed moves (held-out edges excluded, as now). A move that
  crosses the left-right seam has weight **w = 8**; every other move has weight 1.
- **No-reversal exception.** A move that exactly reverses the previous move always has weight 1.
  - Why: without it, the cheapest way to raise the share is to bounce across one seam edge. The model would then
    see the same crossing twice in a row, which teaches nothing new and makes the walks unlike any walk it is
    tested on. Without the exception, a 20% share on mobius makes 74% of the crossings immediate reversals (§2.7,
    table D).
- **The same w = 8 in every biased cell:** the twisted boards at every level, and the controls. **No
  calibration.**
- **The share is an outcome of the rule, not a target.** Expected (§2.7, table C): 8.4–9.2% on mobius at level 4,
  about 16% at level 0, 11–13% on the torus controls. Each trained seam edge is traversed about 2.3–2.7 times as
  often as in uniform walks, at every level.
- **Recorded in the dataset metadata:** w; the realised share; the share of seam crossings that immediately
  reverse the previous move; the visit share of the two edge columns; the traversal counts per edge.
- **`uniform` cells** use the unmodified pre-registration 07 walk generator. For an identical held-out set its
  output is identical to pre-registration 07's.
- On klein_bottle and torus only the left-right seam is biased; the top-bottom seam is not.

### 2.4 What stays uniform, and why

- **Validation walks, held-out-edge (final-move) test walks and mid-path test walks are generated uniformly,** as
  in pre-registration 07, in every cell.
  - Why: every measurement is then taken on the same kind of walk in every cell. A difference between a `uniform`
    and a `seam_biased_w8` cell cannot come from different test walks.
  - The square-token representations used for the geometry are extracted from the uniform validation walks, as in
    pre-registration 07.
- **A second validation set,** drawn from the cell's own training distribution, is also saved. Accuracy on it is
  reported (descriptive).
- The loss is unchanged: it is taken on the shown squares only. Direction tokens are never predicted, so the bias
  changes how often each move is seen, not what the model is asked to output.

### 2.5 Training and pairing

- Everything else is `configs/board_map_forcing_8x8.yaml`: the model (2 layers, d_model 128, 4 heads), 200,000
  training walks of 32 moves, observation probability 0.5, 20,000 steps, batch 128, the optimiser, the 54-checkpoint
  schedule, the geometry saving (square-token representations at every checkpoint), the seeds and their existing
  streams.
- **Requirement, to be proved by tests:**
  - with the new options absent, pre-registrations 02, 07 and 14 behave exactly as before;
  - for (mobius, `uniform`, k = 4) the generated dataset is identical to pre-registration 07's. These runs are
    not rerun.

### 2.6 What every run saves

Everything a pre-registration 07 run saves, and in addition:
- **In the dataset metadata:** the seam share condition; w; the realised left-right seam share; the reversal share;
  the edge-column visit share; traversal counts per edge; the hold-out level; the left-right seam, top-bottom seam
  and non-seam held-out edge lists, with the order and the flags; whether a level-2 set is a mirror pair; which
  left-right seam edges are trained; the pre-registration 07 set the held-out set derives from.
- **In the evaluation records:**
  - held-out accuracy per directed edge, as now;
  - **per held-out directed edge, the histogram of predicted squares on its final-move test walks** (rule M,
    item 6);
  - validation accuracy on the uniform and on the training-distribution validation sets.

### 2.7 Design-time numbers (no model of this experiment involved)

Computed from the design and from A0's `dataset_metadata.json`, node representations and per-model summaries.
Tables A, C and D describe the task. Table B uses the A0 models, which had already been seen. Scripts:
- `scripts/exploratory/board_seam_exposure_held_out_levels_and_a0_shape_design_check.py` (tables A and B);
- `scripts/exploratory/board_seam_biased_walk_exact_propagation_design_check.py` (tables C and D). It does not
  import the real generator, so the generator's recorded numbers can be compared with it.

Notation: a left-right seam edge is written with the two rows it joins (right-column row – left-column row). An
asterisk marks the adjacent-partner flag.

**Table A. The pre-registration 07 held-out edges by kind, and whether the levels can be built.**

| board, seed | left-right seam held out | top-bottom seam held out | non-seam held out | level-4 set |
|---|---|---|---|---|
| mobius 0 | (0,63) 7–0; (15,48) 1–6; (16,47) 5–2; (23,40) 2–5 | – | (2,3); (19,27); (31,39); (39,47) | the 07 set |
| mobius 1 | (7,56) 0–7; (8,55) 6–1; (23,40) 2–5; (24,39) 4–3* | – | (6,14); (30,38); (32,33); (34,42) | the 07 set |
| mobius 2 | (8,55) 6–1; (16,47) 5–2; (23,40) 2–5; (31,32) 3–4* | – | (0,1); (2,10); (48,56); (49,57) | the 07 set |
| klein_bottle 0 | (16,47) 5–2; (23,40) 2–5 | (2,58); (4,60) | (2,3); (25,26); (31,39); (48,49) | 2 more needed: **4 valid extensions** (of 15; none uses a flagged edge) |
| klein_bottle 1 | (8,55) 6–1; (23,40) 2–5; (24,39) 4–3* | (1,57) | (11,19); (29,30); (35,43); (41,49) | 1 more needed: **3 valid** (of 5; none flagged) |
| klein_bottle 2 | (8,55) 6–1; (31,32) 3–4* | (2,58); (4,60) | (2,10); (13,21); (27,28); (52,53) | 2 more needed: **7 valid from unflagged edges** (10 of 15 without that restriction) |

- **The Klein level-4 extension exists on every seed.** Valid extensions:
  - seed 0: {(0,63), (7,56)}, {(0,63), (15,48)}, {(7,56), (8,55)}, {(8,55), (15,48)};
  - seed 1: (0,63), (7,56) or (15,48);
  - seed 2: 7 pairs of unflagged edges.
- Drawing the extension one edge at a time did not dead-end without the unflagged restriction (on seeds 0 and 2
  every valid first edge had a valid second edge). With the restriction this is to be shown by the implementation's
  test.
- **Levels 2, 1 and 0 are valid automatically.** Removing an edge from a valid held-out set cannot disconnect the
  training graph and cannot take away a completing face. Checked by enumeration: all 15 nested subsets of each
  mobius set and all 255 subsets of the 17 valid Klein level-4 sets pass the validity rule.
- **Every level-4 set has 3 or 4 unflagged edges** (mobius 0: 4; mobius 1 and 2: 3; klein_bottle 0: 4;
  klein_bottle 1 and 2: 3). With flagged edges last, no level-1 or level-2 edge is flagged. Before Revision 1 the
  single level-1 edge would have been a flagged edge for 1 of 4 orders on mobius seeds 1 and 2, 3 of 12 on
  klein_bottle seed 1 and 13 of 40 on klein_bottle seed 2.
- **Mirror pairs are possible at level 2:** (16,47) with (23,40), rows 2 and 5, on mobius seeds 0 and 2 and on
  klein_bottle seed 0; further pairs can arise from the Klein extension.

**Table B. The Q-shape measures on A0, over all 8 left-right seam edges** (already-seen walks-only models; half or
more of these edges were trained and the rest held out, so this is a reference, not the level-0 condition).
Row-matched ratios as in pre-registration 14; "unflagged" = the 6 edges without the adjacent-partner flag. M, L, p
= the margin, its bootstrap lower bound and its permutation p-value at the primary site, from the pre-registration
07 summaries.

| A0 model | mean ratio_true, all 8 | unflagged: true vs other | part (i) | M, L, p | part (ii): M > 0 | secondary: SELECTED | trained edges only: mean ratio_true (unflagged true vs other) |
|---|---|---|---|---|---|---|---|
| cylinder 0 | 1.12 | 1.12 vs 1.65 | pass | 0.053, 0.012, 0.001 | pass | yes | 1.04 (1.04 vs 1.73) |
| cylinder 1 | 1.10 | 1.12 vs 1.78 | pass | 0.010, −0.014, 0.037 | pass | **no** | 1.02 (1.00 vs 2.04) |
| cylinder 2 | 1.15 | 1.15 vs 1.87 | pass | 0.041, 0.003, 0.001 | pass | yes | 1.03 (1.01 vs 1.90) |
| torus 0 | 1.03 | 1.02 vs 1.58 | pass | 0.128, 0.065, 0.001 | pass | yes | 0.99 (0.99 vs 1.53) |
| torus 1 | 1.07 | 1.09 vs 1.93 | pass | 0.130, 0.066, 0.001 | pass | yes | 1.01 (1.01 vs 1.58) |
| torus 2 | 0.98 | 0.99 vs 1.87 | pass | 0.136, 0.069, 0.001 | pass | yes | 0.96 (0.97 vs 1.95) |
| mobius 0 | 1.67 | 1.84 vs 1.92 | fail | −0.085, −0.159, 1.000 | fail | no | 1.21 (1.28 vs 1.94) |
| mobius 1 | 1.77 | 1.81 vs 1.95 | fail | −0.088, −0.148, 1.000 | fail | no | 1.45 (1.48 vs 1.95) |
| mobius 2 | 1.65 | 1.67 vs 2.04 | fail | −0.064, −0.140, 0.999 | fail | no | 1.22 (1.23 vs 2.14) |
| klein_bottle 0 | 1.53 | 1.61 vs 1.45 | fail | −0.075, −0.128, 1.000 | fail | no | 1.44 (1.52 vs 1.44) |
| klein_bottle 1 | 1.72 | 1.72 vs 1.70 | fail | −0.077, −0.125, 1.000 | fail | no | 1.53 (1.58 vs 1.66) |
| klein_bottle 2 | 1.66 | 1.63 vs 1.74 | fail | −0.055, −0.094, 0.986 | fail | no | 1.56 (1.58 vs 1.74) |

- **Both parts pass on all 6 models of the boards that work and fail on all 6 twisted A0 models.** Part (i):
  0.98–1.15 against 1.53–1.77. Part (ii): margins +0.010 to +0.136 against −0.055 to −0.088.
- **The full SELECTED criterion fails on one board that works** (cylinder seed 1: its bootstrap lower bound is
  below 0). That is why it is secondary.
- **Part (i) is close to given on mobius.** Over the 4 seam edges A0 was trained on, the mobius models already
  score 1.21–1.45, below 1.5 and below the other gluing. If the 8 trained edges of level 0 behave like the 4
  trained edges of A0, part (i) passes without anything new having happened, and SHAPE_HELD on mobius rests mainly
  on part (ii). On klein_bottle the trained edges of A0 are at 1.44–1.56, so part (i) is not given there.
- **The both-directions edge rule (rule M, item 1) on A0.** Every held-out left-right seam edge of the 6 cylinder
  and torus models is still INFERRED: the lowest single-direction accuracy is 0.984 (63 of 64 walks). Every such
  edge of the 6 mobius and klein_bottle models has accuracy 0.000 in both directions. No A0 label changes between
  the both-directions rule and pre-registration 07's mean rule.

**Table C. The `seam_biased_w8` walks, computed exactly** (no model; independent of the real generator). The walk
is a Markov chain over (previous square, current square); it is propagated for 32 moves from a uniform start
square. A simulation of 100,000 walks agrees (share 0.0362, 0.0873 and 0.1095 simulated against 0.0362, 0.0872 and
0.1095 exact, at w = 1, 8 and 1,000 on mobius seed 0 level 4). The uniform values reproduce the measured 3.6% and
about 58,000 traversals per trained seam edge.

Each entry is "uniform → `seam_biased_w8`". Counts are expected traversals in the 6.4 million training moves, both
directions summed, in thousands. "sets" = the number of held-out sets the rules allow for that cell; this script
does not know the new seed stream, so where there is more than one the entry is the range over all of them, and the
generator's value must lie inside it.

| cell | sets | LR-seam share | crossings reversing prev move | edge-column visit share | per trained seam edge, mean | min | per non-seam edge, mean | min | seam edge x uniform | least-used non-seam edge x uniform |
| mobius seed 0, level 4 | 1 | 3.6% → 8.7% | 30.2% → 30.1% | 21.8% → 25.3% | 57.9k → 139.5k | 56.9k → 130.1k | 57.1k → 54.1k | 55.4k → 44.8k | 2.41-2.41 | 0.81-0.81 |
| mobius seed 0, level 2 | 6 | 5.3% → 12.2%-12.6% | 28.2%-30.3% → 28.0%-30.2% | 23.0% → 27.9%-28.1% | 56.1k-56.8k → 130.0k-134.8k | 54.9k-55.9k → 119.9k-124.4k | 56.1k → 51.8k-52.0k | 54.6k-54.7k → 41.8k-43.0k | 2.29-2.40 | 0.77-0.79 |
| mobius seed 0, level 1 | 4 | 6.1% → 14.2%-14.4% | 28.2%-29.4% → 28.0%-29.2% | 23.6% → 29.3%-29.4% | 55.7k-56.1k → 129.4k-131.6k | 54.6k-55.5k → 119.0k-120.0k | 55.6k → 50.7k-50.9k | 54.3k → 40.8k-41.5k | 2.31-2.36 | 0.75-0.76 |
| mobius seed 0, level 0 | 1 | 6.9% → 16.0% | 28.8% → 28.5% | 24.2% → 30.6% | 55.4k → 127.8k | 54.4k → 117.3k | 55.2k → 49.8k | 54.0k → 40.2k | 2.31-2.31 | 0.75-0.75 |
| mobius seed 1, level 4 | 1 | 3.6% → 9.2% | 27.3% → 27.0% | 23.1% → 27.1% | 57.9k → 146.6k | 56.8k → 129.9k | 57.1k → 53.8k | 55.5k → 49.4k | 2.53-2.53 | 0.89-0.89 |
| mobius seed 1, level 2 | 3 | 5.3% → 12.9%-13.1% | 26.2%-27.6% → 26.0%-27.4% | 24.3% → 29.8%-29.9% | 56.1k-56.7k → 137.7k-139.9k | 54.9k-55.5k → 119.6k-126.1k | 56.1k → 51.5k-51.6k | 54.7k-54.8k → 45.9k-46.7k | 2.43-2.49 | 0.84-0.85 |
| mobius seed 1, level 1 | 3 | 6.1% → 14.7%-14.9% | 26.0%-27.2% → 25.8%-26.9% | 24.9% → 31.1%-31.2% | 55.6k-56.0k → 134.6k-136.6k | 54.5k-55.0k → 118.6k-121.7k | 55.6k-55.7k → 50.4k-50.5k | 54.4k → 44.8k-45.8k | 2.41-2.46 | 0.82-0.84 |
| mobius seed 1, level 0 | 1 | 6.9% → 16.5% | 26.8% → 26.5% | 25.5% → 32.3% | 55.4k → 132.3k | 54.3k → 117.9k | 55.2k → 49.5k | 54.1k → 44.1k | 2.39-2.39 | 0.82-0.82 |
| mobius seed 2, level 4 | 1 | 3.7% → 8.4% | 33.5% → 32.6% | 22.3% → 25.7% | 59.1k → 134.7k | 56.6k → 119.7k | 57.1k → 54.3k | 55.0k → 48.2k | 2.28-2.28 | 0.88-0.88 |
| mobius seed 2, level 2 | 3 | 5.3%-5.4% → 12.4%-12.6% | 30.5% → 29.6%-29.7% | 23.4%-23.5% → 28.6%-28.7% | 56.9k-57.2k → 132.2k-134.4k | 54.7k-55.1k → 112.0k-114.9k | 56.1k → 51.8k-51.9k | 54.3k → 45.1k-46.6k | 2.32-2.35 | 0.83-0.86 |
| mobius seed 2, level 1 | 3 | 6.1%-6.2% → 14.4% | 29.6%-29.7% → 28.8% | 24.0% → 30.0%-30.1% | 56.2k-56.4k → 131.2k-132.0k | 54.1k-54.3k → 107.7k-112.9k | 55.6k → 50.7k-50.8k | 53.9k → 44.7k-45.7k | 2.33-2.34 | 0.83-0.85 |
| mobius seed 2, level 0 | 1 | 7.0% → 16.2% | 29.0% → 28.2% | 24.6% → 31.3% | 55.6k → 129.7k | 53.7k → 106.8k | 55.1k → 49.7k | 53.5k → 44.3k | 2.33-2.33 | 0.83-0.83 |
| klein_bottle seed 0, level 4 | 4 | 3.4% → 8.7%-8.8% | 26.2%-27.2% → 26.2%-27.3% | 22.8% → 26.5% | 54.9k → 138.5k-141.0k | 54.6k-54.8k → 133.1k-134.3k | 54.2k → 51.2k-51.3k | 53.1k-53.2k → 44.7k-45.1k | 2.52-2.57 | 0.84-0.85 |
| klein_bottle seed 0, level 2 | 13 | 5.0% → 12.5%-12.7% | 25.6%-26.2% → 25.5%-26.2% | 23.9% → 29.1%-29.2% | 53.5k-53.6k → 132.8k-135.1k | 53.0k-53.5k → 124.2k-128.4k | 53.3k → 49.0k-49.1k | 52.5k-52.6k → 41.7k-43.1k | 2.48-2.52 | 0.79-0.82 |
| klein_bottle seed 0, level 1 | 6 | 5.8% → 14.3%-14.4% | 25.4%-26.0% → 25.3%-25.9% | 24.5% → 30.4%-30.5% | 53.0k → 130.5k-131.7k | 52.5k-52.8k → 121.9k-123.2k | 52.9k → 48.1k | 52.2k-52.3k → 40.9k-41.7k | 2.46-2.48 | 0.78-0.80 |
| klein_bottle seed 0, level 0 | 1 | 6.6% → 16.0% | 25.7% → 25.7% | 25.0% → 31.6% | 52.5k → 127.9k | 52.2k → 120.2k | 52.5k → 47.2k | 51.9k → 40.3k | 2.44-2.44 | 0.78-0.78 |
| klein_bottle seed 1, level 4 | 3 | 3.4% → 9.1% | 24.2% → 24.2% | 23.8% → 27.7%-27.8% | 54.1k-54.2k → 145.4k-146.0k | 53.8k-54.1k → 143.9k-145.4k | 53.8k → 50.6k | 52.9k-53.0k → 48.6k-49.5k | 2.69-2.70 | 0.92-0.93 |
| klein_bottle seed 1, level 2 | 7 | 4.9%-5.0% → 12.8%-12.9% | 24.2% → 24.2% | 24.8%-24.9% → 30.3%-30.4% | 52.7k-52.9k → 136.3k-137.3k | 52.3k-52.7k → 134.0k-136.4k | 52.9k → 48.5k | 52.2k-52.4k → 45.1k-46.1k | 2.58-2.59 | 0.86-0.88 |
| klein_bottle seed 1, level 1 | 5 | 5.7% → 14.6% | 24.2% → 24.2% | 25.4% → 31.6% | 52.3k-52.4k → 133.3k-133.4k | 51.9k-52.2k → 131.5k-132.2k | 52.5k → 47.5k | 51.8k-52.0k → 44.3k-44.5k | 2.55-2.55 | 0.85-0.86 |
| klein_bottle seed 1, level 0 | 1 | 6.5% → 16.3% | 24.2% → 24.2% | 25.9% → 32.7% | 51.8k → 130.1k | 51.6k → 129.6k | 52.0k → 46.6k | 51.5k → 43.6k | 2.51-2.51 | 0.85-0.85 |
| klein_bottle seed 2, level 4 | 7 | 3.4% → 9.1% | 24.2% → 24.2% | 23.8% → 27.8% | 54.1k-54.2k → 144.9k-145.8k | 53.7k-54.1k → 142.7k-144.9k | 54.2k → 51.0k-51.1k | 53.5k-53.6k → 48.3k-48.9k | 2.68-2.69 | 0.90-0.91 |
| klein_bottle seed 2, level 2 | 12 | 5.0% → 12.8%-12.9% | 24.2% → 24.2% | 24.9% → 30.4%-30.5% | 52.8k-53.0k → 136.7k-137.7k | 52.4k-52.9k → 134.4k-136.6k | 53.3k-53.4k → 48.9k | 52.5k-52.8k → 45.3k-46.2k | 2.59-2.60 | 0.86-0.88 |
| klein_bottle seed 2, level 1 | 6 | 5.7% → 14.6% | 24.2% → 24.2% | 25.4% → 31.7% | 52.4k → 133.8k-133.9k | 52.1k-52.2k → 132.0k-132.6k | 52.9k → 47.9k | 52.1k-52.2k → 44.5k-44.6k | 2.55-2.55 | 0.85-0.86 |
| klein_bottle seed 2, level 0 | 1 | 6.5% → 16.3% | 24.2% → 24.2% | 26.0% → 32.8% | 51.9k → 130.5k | 51.7k → 130.1k | 52.5k → 47.0k | 51.7k → 43.8k | 2.51-2.51 | 0.85-0.85 |
| cylinder seed 0, control (07 set) | 1 | 3.6% → 8.9% | 29.4% → 28.5% | 21.8% → 25.6% | 58.2k → 142.5k | 56.8k → 115.6k | 57.1k → 54.0k | 55.4k → 47.0k | 2.45-2.45 | 0.85-0.85 |
| cylinder seed 1, control (07 set) | 1 | 3.6% → 8.8% | 29.3% → 29.1% | 23.1% → 26.9% | 58.2k → 140.9k | 57.0k → 132.8k | 57.1k → 54.0k | 55.5k → 49.1k | 2.42-2.42 | 0.89-0.89 |
| cylinder seed 2, control (07 set) | 1 | 3.6% → 9.2% | 28.4% → 27.5% | 23.1% → 27.1% | 58.3k → 146.5k | 56.6k → 115.7k | 57.1k → 53.8k | 55.1k → 48.9k | 2.51-2.51 | 0.89-0.89 |
| torus seed 0, control (07 set) | 1 | 5.0% → 12.7% | 24.9% → 24.9% | 24.6% → 30.0% | 53.2k → 135.6k | 52.8k → 128.9k | 53.3k → 49.0k | 52.6k → 44.9k | 2.55-2.55 | 0.85-0.85 |
| torus seed 1, control (07 set) | 1 | 4.2% → 11.0% | 24.2% → 24.2% | 24.3% → 29.1% | 53.4k → 140.7k | 53.2k → 139.1k | 53.3k → 49.5k | 52.6k → 46.9k | 2.63-2.63 | 0.89-0.89 |
| torus seed 2, control (07 set) | 1 | 5.0% → 12.9% | 24.2% → 24.2% | 24.9% → 30.5% | 53.0k → 137.6k | 52.6k → 135.5k | 53.4k → 48.9k | 52.6k → 45.6k | 2.60-2.60 | 0.87-0.87 |

- **Share:** 8.4–9.2% at level 4, 12.2–13.1% at level 2, 14.2–14.9% at level 1, 16.0–16.5% at level 0; cylinder
  controls 8.8–9.2%; torus controls 11.0–12.9%.
- **Exposure per trained seam edge is about constant:** 2.28–2.70 times uniform in every cell (about 128,000–147,000
  traversals against 52,000–59,000).
- **Interior coverage is nearly kept:** a non-seam edge is traversed 0.90–0.95 times as often on average; the
  least-used one 0.75–0.93 times (never fewer than about 40,000 traversals).
- **No bouncing:** 24–33% of the crossings reverse the previous move, the same as in the uniform walks of the same
  cell.
- **The share by move position is nearly flat** (mobius seed 0 level 4: 9.7% at move 1, 8.7% at move 32). The
  final-move test scores move 32, where biased training walks cross the seam about as often as anywhere else.
- **The share rises as fewer edges are held out,** in both columns: 3.6% → 6.9% uniform and 8.7% → 16.0% biased on
  mobius seed 0. Q-examples therefore changes the share together with the number of examples (§6).

**Table D. Why the first design (a 20% share) was dropped.** Largest left-right seam share reachable under the
rule of §2.3 at any weight (computed at w = 100,000), seeds 0, 1, 2:

| cell | uniform share | largest reachable share | w for 20% |
|---|---|---|---|
| mobius, 07 set (level 4) | 3.6%, 3.6%, 3.7% | 11.0%, 11.8%, 10.4% | unreachable |
| mobius, level 0 | 6.9% | 19.7%, 20.7%, 20.2% | unreachable; 56; 178 |
| klein_bottle, 07 set (2, 3, 2 held out) | 5.0%, 4.2%, 5.0% | 16.0%, 14.4%, 16.7% | unreachable |
| klein_bottle, level 0 | 6.6%, 6.5%, 6.5% | 20.2%, 20.7%, 20.8% | 231; 61; 55 |
| cylinder control (4 held out) | 3.6% | 11.3%, 11.1%, 11.9% | unreachable |
| torus control (2, 3, 2 held out) | 5.0%, 4.2%, 5.0% | 16.4%, 14.3%, 16.7% | unreachable |

- **Why the share saturates.** After a crossing the walker stands on a square whose only seam move is the reversal,
  which has weight 1. It usually leaves by a non-seam move, and about a third of those go into the interior, from
  where it must wander back. A larger w cannot shorten that.
- **Share against weight** (mobius seed 0, level 4): w = 3 → 6.5%; 5.6 → 8.0%; **8 → 8.7%**; 10 → 9.1%; 21 →
  10.0%; 30 → 10.3%; 1,000 → 11.0%.
- **Without the no-reversal exception 20% is reachable, by bouncing.** Mobius seed 0, level 4: w = 7.7; **74% of the
  crossings reverse the previous move**; the share rises along the walk from 9.6% at move 1 to 22.0% at move 32. On
  the other boards at their pre-registration 07 sets: w = 5.3–8.1, 62–76% reversing.

---

## 3. Measures

As pre-registration 14 §3, except the edge rule:
- **Embedding distance.** Euclidean, full dimension, between square-token representations at
  `blocks.0.hook_resid_pre`, as saved in `node_representations/step_020000.npz` (key
  `site::blocks.0.hook_resid_pre`). Node index = row × 8 + col.
- **Primary site:** `blocks.0.hook_resid_pre`.
- **LR seam:** the left-right seam: the flipped one on mobius and klein_bottle, the straight one on cylinder and
  torus. **Held-out LR seam edges:** the held-out edges that cross it.
- **Interior horizontal neighbours:** pairs (r, c), (r, c + 1) with c = 0…6.
- **Other-gluing partner:** on mobius and klein_bottle the same-row partner; on cylinder and torus the flipped-row
  partner.
- **ratio_true, ratio_other, adjacent-partner flag:** pre-registration 14, rule Q2 items 1 and 2
  (`left_right_seam_closure`).
- **Directed accuracy of a held-out edge:** the share correct of the 64 uniform final-move test walks that end
  with that edge in that direction.
- **Margin:** own-board RSA ρ at the primary site minus the largest ρ of the other four of pre-registration 07's
  five uniform candidate boards (pre-registration 07 §4.1). **SELECTED:** margin > 0, bootstrap lower bound > 0 and
  permutation p ≤ 0.01.
- **Uniform-walk validation destination accuracy:** pre-registration 07 §4.6, on the uniform validation walks.

---

## 4. Pre-registered decision rules

Applied at the final checkpoint (step 20,000). A cell is one (board, share, level) with 3 seeds. The definitions
and code of pre-registration 14 §4 are reused wherever they apply. These are the rules after Revisions 1 and 2; the
wording they replace is in **Revisions before the freeze**.

### V. Validity
1. A model is **VALID** if its uniform-walk validation destination accuracy is ≥ 0.90.
2. Otherwise it is **WALK_INVALID** and excluded.

### R0. Cell aggregation
1. Each model gets a per-model label.
2. A cell's label is the label shared by at least 2 of its 3 seeds; otherwise the cell is **SEEDS_DISAGREE**.
3. A cell with fewer than 2 label-carrying models is **INSUFFICIENT**.
4. Excluded models carry no label.

### M. LR_SEAM_MOVES_INFERRED (levels 4, 2, 1 and the controls; per model)
1. **Edge INFERRED (in this experiment, at every level):** **both** directed accuracies of the edge on the uniform
   final-move test walks are ≥ 0.5.
2. The model is **INFERRED** if **more than half** of its held-out LR seam edges are INFERRED: 3 of 4, 2 of 3, 2 of
   2, 1 of 1. Otherwise it is **NOT_INFERRED**.
3. Cell label by R0.
4. The count of INFERRED edges is reported.
5. Secondary: the same with pre-registration 07's edge rule (the mean of the two directed accuracies ≥ 0.5).
6. **Prediction breakdown (secondary).** For each held-out LR seam directed edge, the predicted squares on its test
   walks are sorted into four categories, **assigned in this order** (a square that fits two categories goes to
   the first): the true square; the same-row partner (the untwisted answer); another left-right partner square
   whose seam edge is held out; anything else. The four fractions are reported.
7. **Level-1 caveat.** With 7 of the 8 "right" destinations known, the eighth can be found by elimination. INFERRED
   at level 1 alone does not show that the flip was extended. Level 2 is the cleaner test.

### S. SEAM_CLOSED_AT_HELD_OUT (levels 4, 2, 1 and the controls; secondary)
As pre-registration 14, rule Q2 items 1–3, over the held-out LR seam edges:
1. per held-out LR seam edge, ratio_true and ratio_other, row-matched;
2. the adjacent-partner flag;
3. SEAM_CLOSED iff (i) mean ratio_true ≤ 1.5 over all held-out LR seam edges, and (ii) mean ratio_true < mean
   ratio_other over the unflagged ones. If no unflagged edge remains, (ii) is NOT_APPLICABLE and SEAM_CLOSED rests
   on (i) alone, flagged.

### Q-share
For each twisted board and each level in 4, 2, 1, from the two cell labels of rule M:

| `uniform` cell | `seam_biased_w8` cell | outcome |
|---|---|---|
| NOT_INFERRED | INFERRED | **SHARE_MATTERS** |
| NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** |
| INFERRED | INFERRED | **ALREADY_INFERRED** |
| INFERRED | NOT_INFERRED | **SHARE_HURTS** |
| either cell SEEDS_DISAGREE or INSUFFICIENT | | **UNDETERMINED** |

### Q-examples
For each twisted board and each share, and for k in 2, 1. The comparison is edge-matched and per seed: the k edges
held out at level k are, by the nesting, also held out at level 4 of the same board, share and seed.
1. **Seeds that count.** A seed counts only if its level-k model and its level-4 model (same board, same share) are
   both VALID. An excluded (WALK_INVALID) level-k or level-4 model counts on neither side below.
2. **Majority-inferred at level 4.** In a seed's level-4 model, the k edges are *majority-inferred* if more than
   half of those k edges are INFERRED (rule M, item 1).
3. **Per seed:**
   - **GAINED:** the level-k model is INFERRED (rule M), and the same k edges are not majority-inferred in that
     seed's level-4 model;
   - **ALREADY:** the level-k model is INFERRED, and those edges are majority-inferred in that seed's level-4
     model.
4. **Outcome for (board, share, k),** the first line that applies:

| condition | outcome |
|---|---|
| at least 2 seeds GAINED | **EXAMPLES_MATTER** |
| the level-k cell (rule M, R0) is INFERRED, and at least 2 seeds are ALREADY | **ALREADY_INFERRED** |
| the level-k cell is INFERRED, otherwise | **UNDETERMINED** |
| the level-k cell is NOT_INFERRED | **NO_EFFECT** |
| the level-k cell is SEEDS_DISAGREE or INSUFFICIENT | **UNDETERMINED** |

5. The level-4 cell label (rule M) is printed beside every Q-examples outcome.
6. A non-monotone pattern (level 2 EXAMPLES_MATTER, level 1 NO_EFFECT) is reported as such.
7. Secondary: the accuracy of each nested edge, per direction, at every level.

### Q-shape (level 0; per model)
1. **Part (i):** over all 8 LR seam edges, the mean row-matched ratio_true is ≤ 1.5 and is below the mean
   ratio_other on the unflagged edges.
2. **Part (ii):** margin > 0 at the primary site.
3. **SHAPE_HELD** iff both; otherwise **SHAPE_NOT_HELD**. Cell label by R0.
4. Both parts are reported separately.
5. Secondary: pre-registration 07's full SELECTED criterion; persistent homology by field.
6. Descriptive: the same two parts at levels 4, 2 and 1.
7. Stated in advance: part (i) is close to given on mobius (A0 already scores 1.21–1.45 on its trained edges, §2.7,
   table B), so SHAPE_HELD there rests mainly on part (ii).

### Q-control
1. cylinder is the control for mobius; torus is the control for klein_bottle. Each at `seam_biased_w8`, by rule M.
2. Control cell INFERRED: no flag.
3. Control cell NOT_INFERRED: the `seam_biased_w8` cells of its twisted board are flagged **BIAS_DISTORTS**. Their
   labels are reported but not interpreted.
4. Control cell SEEDS_DISAGREE or INSUFFICIENT: **CONTROL_UNDETERMINED**. The twisted board's biased cells are
   interpreted with that caveat.
5. Seam closure of the controls (rule S) is reported and triggers no flag.

### Mid-path test (secondary)
Pre-registration 07's mid-path result (§4.8 there), for the held-out LR seam edges, in every cell.

### Side effects (descriptive)
Per cell, compared with the `uniform` cell of the same board and level: non-seam held-out edges inferred; own-board
RSA ρ; accuracy on the training-distribution validation set.

### Status of each analysis

| status | analyses |
|---|---|
| pre-registered, primary | V labels; rule M per model and per cell; Q-share; Q-examples; Q-shape per model and per cell; Q-control (BIAS_DISTORTS, CONTROL_UNDETERMINED) |
| pre-registered, secondary | rule S, with per-edge ratios and flags; the count of INFERRED edges; rule M under pre-registration 07's mean edge rule; the prediction breakdown; the accuracy of each nested edge at every level; the mid-path test on held-out LR seam edges; the two parts of Q-shape separately; the full SELECTED criterion; persistent homology by field |
| pre-registered, descriptive | the side effects; the Q-shape parts at levels 4, 2 and 1; seam closure of the controls; the WALK_INVALID models; the realised share, reversal share, edge-column visit share and traversal counts of every cell; whether a level-2 set is a mirror pair |
| exploratory | **everything not listed in this section.** It must be labelled exploratory wherever it is reported. This includes earlier checkpoints and other sites. |

Readings accepted in Revisions 1 and 2:
1. The cell label of rule M and of Q-shape is taken by R0.
2. Q-shape is computed from the same per-edge ratios as rule S, taken over all 8 LR seam edges (at level 0 all of
   them are trained).
3. The (mobius, `uniform`, k = 4) cell is read from the A0 models at their step-20,000 checkpoint with the same
   code as every other cell.
4. Rule M applies to the control models with their own number of held-out LR seam edges (4 on cylinder; 2, 3, 2 on
   torus), hence "2 of 3" on torus seed 1.
5. The mid-path test is reported under pre-registration 07's own edge rule (it is that experiment's result).

---

## 5. Outcome readings

No expected result is fixed. Each reading below is stated with what would produce it. Anything that Findings 11 and
12 suggest is a **post hoc expectation**, formed after seeing A0 and pre-registration 14.

**The readings.**
- **SHARE_MATTERS at some level:** the amount of seam data matters. This is David's hypothesis (2026-12-03).
- **EXAMPLES_MATTER at level 2:** in at least 2 seeds, edges that the level-4 model did not infer are inferred once
  more of the seam is shown: the number of distinct examples matters. EXAMPLES_MATTER at level 1 only is weaker:
  the last edge can be found by elimination (rule M, item 7), and the prediction breakdown is read beside it.
- **ALREADY_INFERRED (Q-examples):** the edges tested at the lower level were inferred at level 4 too; nothing is
  learned about the number of examples from them.
- **UNDETERMINED:** the seeds do not agree, or too few seeds have both models VALID.
- **NO_EFFECT everywhere, even with 7 of 8 shown and the seam weighted 8 to 1:** the failure is not a matter of data
  quantity at these sizes. It points to depth, or to the flip itself.
- **SHARE_HURTS:** more seam crossings make inference worse; neither hypothesis predicts it.
- **Level 0 SHAPE_HELD:** the model can build the twisted shape from walks when it is shown the whole seam.
- **BIAS_DISTORTS:** the biased walks damage a board that works; the biased cells of its twisted partner are not
  interpreted.

**The competing hypotheses and what each predicts.**
- *Too small a share* (David): SHARE_MATTERS, at level 4 already. More shown edges are not needed.
- *Too few distinct connections* (the lead): NO_EFFECT for Q-share at level 4; EXAMPLES_MATTER at level 2 or 1, in
  the `uniform` column already.
- *Both:* EXAMPLES_MATTER only, or first, in the `seam_biased_w8` column, and SHARE_MATTERS only at a lower level.
- *The direction-consistency mechanism of Finding 11* (no single displacement per direction token is consistent
  on a non-orientable board): NO_EFFECT in every comparison. At level 0 the seam may be closed at every edge (part
  (i)) while the margin stays negative (part (ii)): SHAPE_NOT_HELD.
- *A capacity or depth limit:* the same pattern as the previous one; this experiment cannot separate the two. It
  has one model size.

**Labels that cannot occur, known in advance.** The (mobius, `uniform`, level 4) cell is A0 and is NOT_INFERRED.
No held-out edge is inferred in it, in any direction. So Q-share on mobius at level 4 can only be SHARE_MATTERS,
NO_EFFECT or UNDETERMINED; and in the mobius `uniform` column of Q-examples no seed can be ALREADY, so the outcome
there cannot be ALREADY_INFERRED.

**Post hoc expectations (not predictions).**
- In 30 twisted models, with and without distance supervision, not one held-out flipped-seam edge was inferred.
  Finding 12's distance-trained models were given every distance across the seam and still inferred none. That
  suggests NOT_INFERRED is the more likely label in most cells here.
- Finding 11's addendum showed that A0 makes the flipped gluing at the edges it was trained on. That suggests part
  (i) of Q-shape is likely to pass on mobius at level 0. It says nothing about part (ii).
- Cylinder and torus inferred every held-out seam move in A0 and in all 24 distance-trained models. That suggests
  the controls stay INFERRED unless the biased walks do damage.

No outcome is predicted for Q-share or Q-examples.

---

## 6. Known limits (stated in advance)

- **3 seeds** per cell.
- **This is not the 20% David first asked for.** The biased share is 8.4–9.2% at level 4 (§2.7, table C), about 2.4
  times the uniform share. A NO_EFFECT here does not rule out an effect at a larger share, which this walk rule
  cannot produce without bouncing.
- **The share differs between cells.** With a fixed weight it rises from about 9% at level 4 to about 16% at level
  0, and the `uniform` share rises from 3.6% to 6.9%. In both columns Q-examples changes the share together with
  the number of examples. What is held about constant is the exposure per trained seam edge (2.3–2.7 times
  uniform).
- **Level 1 rests on one held-out seam edge per model,** and that edge can be found by elimination (rule M,
  item 7). Rule M cannot tell elimination from extending the flip; at level 1 both give the true square.
- **The bias raises visits to the two edge columns** (by 3.5–7 percentage points) **and lowers interior coverage**
  (least-used non-seam edge 0.75–0.93 times uniform).
- **Klein's level-4 set is an extension of the pre-registration 07 set,** so no existing Klein model is a cell of
  this design.
- **One cell is old.** The (mobius, `uniform`, k = 4) models were trained on 2026-11-29 at another commit. The
  dataset is proved identical (§2.5); CUDA training is not bitwise reproducible.
- **One model size.** A depth or width test is a separate, later experiment.
- **The A0 models and Findings 11 and 12 were seen before this was written.**
- **Thresholds fitted to A0.** The 1.5 seam-closure threshold comes from pre-registration 14, where it was placed
  between A0's two groups of held-out edges. In Q-shape it is applied to trained edges, which it was not fitted
  to. Part (ii) of Q-shape was changed to "margin > 0" after seeing that an A0 cylinder model fails SELECTED.
- **Q-shape has no behavioural part.** At level 0 no flipped-seam edge is held out.
- **The levels are not equally strict** in rule M (3 of 4 edges at level 4; every edge at levels 2 and 1).
  Q-examples is edge-matched for that reason.
- **Memorising more seam edges cannot score.** In every cell both directions of every held-out edge are absent
  from the training walks, biased or not: the weights apply to allowed moves only. A model that has stored the
  trained moves scores 0, or 1/64 by chance, on a held-out edge. The implementation must show by a replay test
  that no training walk of any cell traverses a held-out edge (as pre-registration 07 §8 did).
- **The controls are tested at their own held-out sets only** (4 LR edges on cylinder; 2, 3, 2 on torus), not at
  levels 2, 1 and 0. The weight is the same; the share is not (8.8–9.2% on cylinder, 11.0–12.9% on torus, up to
  16.5% on the twisted boards at level 0).
- **Excluded models shrink the cells.** With one WALK_INVALID model a cell's label needs the two others to agree.
- **Everything in pre-registration 07 §7 that concerns the walks and the geometry applies unchanged.**

---

## 7. Compute and cost

- **Runs:** 51 (§2.1).
- **Container:** one per run, the same as pre-registrations 07 and 14: Modal A100 + 2 cores + 8 GiB, at
  **$0.00062696 per second**.
- **Concurrency:** at most **8 containers at once**. The account allows 10 GPUs at once across all apps; the lead
  checks the account's running GPU containers before each launch. **Never two campaigns at once.**
- **Timeout:** **22 minutes per run**. Launching is detached (`--spawn-only`); a relaunch skips completed runs.
- **Budget item:** `board_seam_exposure` in `COMPUTE_LEDGER.md`: allocated about **$15**, hard cap **$43**,
  approved by David on 2026-12-03 ("i want you to do the run", after an estimate of about $14 typical and about
  $42.70 worst case for 51 runs; then "okay, you have my permission to run").

| | runs | per run | total |
|---|---|---|---|
| typical | 51 | 457 s (the mean of the 54 pre-registration 14 runs) = $0.29 | **about $14.6** |
| worst case: every run reaches its timeout | 51 | 22 min = $0.83 | **$42.21** (cap $43) |

- The figures David saw (about $14 and about $42.70) differ slightly from these; both are under the cap.
- **Reference cost.** The 15 pre-registration 07 runs cost **$3.92** actual, 5.2–9.3 min each. A run here has no
  query rows; it adds one validation set, the prediction histograms and, in the biased cells, the weighted walk
  generation on the CPU before training.
- **Timing run.** `mobius__seam_biased_w8__heldout4__seed0` is launched alone.
  - Only its completion, its wall-clock time and its cost are read before the rest is launched.
  - If it takes more than 15 minutes, the timeout is raised, and the new estimate is shown to David, before the
    rest is launched.
  - It is a registered run and is part of the 51; it is not rerun.
- **A run that hits the timeout is not resumed mid-run.** It is rerun from step 0 with a longer timeout.
- **Budget.** Before this experiment the account had spent about **$148.6 of $250**. That is past the $125 soft
  warning line, which is soft by David's decision of 2026-11-30. After this experiment about **$58** would be left
  if the whole cap were spent and about **$87** in the typical case.
- If a recomputed worst case exceeds the $43 cap, nothing further launches and David decides.
- **Storage.** As pre-registration 07: weights, evaluation record and representations at every checkpoint on the
  Modal Volume, committed after every checkpoint; about 0.11 GB per run.

---

## 8. To do before the freeze

1. David reviews this document, and in particular §9.
2. Done 2026-12-03: the lead and David decided the problems found in the first draft (Revision 1).
3. Done 2026-12-03: the three problems found when the revised rules were re-checked, and the two drafter's
   readings, were decided by the lead (Revision 2). No rule problem is open.
4. Code, with tests: the held-out levels, the ordering and the Klein extension (reproducing §2.7, table A); the
   biased generator (its recorded numbers compared with §2.7, table C); the replay test that no training walk
   traverses a held-out edge; the identity of the (mobius, `uniform`, k = 4) dataset with pre-registration 07's;
   pre-registrations 02, 07 and 14 unchanged with the new options absent; every rule of §4 on hand-built cases; the
   A0 values of §2.7, table B, reproduced by the analysis code.
5. Smoke test on Modal (pipeline only). The timing run of §7 follows the freeze.
6. A config with `preregistered: true`, set in the freeze commit together with this document; the full test suite
   exits with code 0 at that commit.
7. The `board_seam_exposure` item in `COMPUTE_LEDGER.md`; David's "go" for each launch's printed worst case.

---

## 9. Parameter choices not yet reviewed by David

David specified: that the models should see a greater percentage of moves crossing the left-right seam; a raised
share (25%, then 20%, then, shown that 20% needs bouncing, "Fixed bias, ~9%" from three options); "held-out
increase as well"; run it within the approved estimate. Every concrete parameter below remains
open until David reviews it.

| # | choice | value | note |
|---|---|---|---|
| 1 | the second factor | **hold-out levels 4, 2, 1, 0** of the 8 flipped-seam edges | David's "held-out increase as well" is read as *showing more of the seam*, that is, holding out fewer seam edges. If he meant holding out more, the factor is wrong |
| 2 | supervision | **walks only, no distance queries** | pre-registration 14's distance arms are not combined with this |
| 3 | how the share is raised | weight on moves that cross the left-right seam, 1 on all others; training walks only | David chose the size; the mechanism remains a parameter choice pending review |
| 4 | the weight | **w = 8**, the same in every biased cell, no calibration | David chose "Fixed bias, ~9%" from three proposed options, with the corresponding weight of 8 |
| 5 | no-reversal exception | a move that exactly reverses the previous move has weight 1 | prevents bouncing across one seam edge; it is the reason 20% is not reachable |
| 6 | what stays uniform | validation, final-move test and mid-path test walks, in every cell; a second validation set from the training distribution, descriptive | §2.4 |
| 7 | Klein extension | the 07 LR held-out edges (2, 3, 2) extended to 4 with a new seed stream, from unflagged edges, under the existing validity rule; top-bottom held-out edges unchanged | §2.2; 4, 3 and 7 valid extensions exist |
| 8 | nesting and order | the 4 edges ordered by a new seed stream, flagged edges moved last; level 2 = first two, level 1 = first one; mirror pairs recorded | the same held-out set at both shares |
| 9 | seed streams | children 15 and above of the run seed | 0–14 are in use |
| 10 | validity (V) | uniform-walk validation destination accuracy ≥ **0.90** | from pre-registration 07 |
| 11 | cell aggregation (R0) | label shared by **2 of 3** seeds, else SEEDS_DISAGREE; fewer than 2 label-carrying models = INSUFFICIENT | from pre-registration 14 |
| 12 | edge rule | edge INFERRED iff **both** directed accuracies ≥ **0.5** | stricter than pre-registration 07's mean rule, which is reported as secondary; no A0 label differs between the two |
| 13 | rule M | model INFERRED at **more than half** of its held-out LR seam edges; applied to the controls with their own edge counts | from pre-registration 14 |
| 14 | rule S | mean ratio_true ≤ **1.5**, and below the other gluing on unflagged edges; secondary | from pre-registration 14, fitted to A0 there |
| 15 | Q-share | the five outcomes of §4 | |
| 16 | Q-examples | edge-matched against level 4 and **per seed**: GAINED / ALREADY need both models VALID; "majority-inferred" = more than half of the k edges; EXAMPLES_MATTER at **2 seeds GAINED**; ALREADY_INFERRED at 2 seeds ALREADY; the level-4 cell label printed beside | Revisions 1 and 2 |
| 17 | level-1 caveat and prediction breakdown | four categories of predicted square, assigned in the listed order, per held-out LR seam directed edge; secondary | Revisions 1 and 2 |
| 18 | Q-shape | part (i) over all 8 LR seam edges with the **1.5** threshold; part (ii) **margin > 0**; SELECTED secondary | part (ii) chosen after seeing A0 |
| 19 | controls | cylinder for mobius, torus for klein_bottle, at `seam_biased_w8` on their 07 held-out sets; BIAS_DISTORTS if the control cell is NOT_INFERRED; CONTROL_UNDETERMINED if it has no label; closure triggers nothing | 6 runs |
| 20 | reuse | the A0 mobius models are the (mobius, `uniform`, k = 4) cell and are not rerun; the A0 cylinder and torus models are the uniform controls | saves 3 runs; that cell was trained earlier, at another commit |
| 21 | mid-path test | reported as secondary for held-out LR seam edges, under pre-registration 07's own edge rule | |
| 22 | side effects | non-seam held-out edges inferred, own-board ρ, training-distribution validation accuracy | descriptive |
| 23 | timing run | `mobius__seam_biased_w8__heldout4__seed0`, launched alone; only completion, time and cost are read; timeout raised above 15 min | §7 |
| 24 | compute | 51 runs, ≤ 8 at once, 22-minute timeout, cap $43 | David approved the totals, not the split |
| 25 | what is saved | §2.6 | |

---

## Revisions before the freeze

**Revision 1 (2026-12-03).** Made after an internal review of the first draft, before any run of this experiment.
The design change was decided by David; the rule changes by the lead. Reason for each change in brackets.

1. **Design: the biased condition.** Was: `seam_biased_20`, with w calibrated per (topology, level, seed) so that
   20% of the training moves cross the left-right seam, within ±0.005. Now: `seam_biased_w8`, a fixed weight
   w = 8 in every biased cell, no calibration; the realised share is recorded. [Under the no-reversal exception the
   share cannot exceed about 11% on mobius with 4 edges held out, and about 20% with none; without the exception,
   20% makes about 74% of the crossings immediate reversals (§2.7, table D). David chose "Fixed bias, ~9%" from
   three options: a fixed weight of 8; exactly 20% with bouncing; a fixed share of 8%.]
   - Limit removed: the exposure per trained seam edge is now about constant across levels.
   - Limit added: this is not the 20% first asked for, and the share differs between cells.
2. **Held-out order.** Was: the level-4 set ordered by the new seed stream. Now: flagged edges are moved to the end
   of that order; the Klein extension is drawn from unflagged edges only; mirror pairs are recorded. [The single
   level-1 edge could have been a flagged edge, leaving seam closure on criterion (i) alone.]
3. **Edge INFERRED.** Was: pre-registration 07's rule, accuracy ≥ 0.5 over the edge's 128 test walks. Now: both
   directed accuracies ≥ 0.5; the old rule is secondary. [At level 1 the model's label rests on one edge, and one
   direction fully right with the other fully wrong gave exactly 0.5.]
4. **Q-share.** Was: the share "matters" if the biased cell is INFERRED and the uniform cell is NOT_INFERRED. Now:
   five named outcomes. [The other combinations, and cells without a label, had no outcome.]
5. **Q-examples.** Was: the number of examples "matters" if some lower level is INFERRED while level 4 is
   NOT_INFERRED. Now: edge-matched against the same edges at level 4, with four named outcomes per level. [The
   levels test different edges under different strictness; a level-1 edge already inferred at level 4, in a model
   that was NOT_INFERRED on count, would have read as "examples matter".]
6. **Level-1 caveat and prediction breakdown.** New. [The last held-out edge can be found by elimination.]
7. **Q-shape.** Was: part (ii) = pre-registration 07's SELECTED; no name for the negative label; cell rule not
   stated. Now: part (ii) = margin > 0, SELECTED secondary; SHAPE_NOT_HELD; cell by R0; the two parts at levels 4,
   2, 1 as descriptive. [SELECTED fails on the working A0 cylinder seed 1.]
8. **Q-control.** Was: either control cell NOT_INFERRED flags the biased cells of both twisted boards. Now: paired
   controls; CONTROL_UNDETERMINED for a control cell without a label; closure triggers no flag. [The rule was
   silent for a control without a label, and a torus model in pre-registration 14 failed closure by 0.007 while
   inferring every move.]
9. **Mid-path test.** Was: generated, not reported by any rule. Now: secondary.
10. **Compute.** Worst case corrected from about $42.70 to $42.21, typical from about $14 to about $14.6; the
    timing run named.
11. **Readings accepted:** the three listed in §4.

Consequences recomputed at design time (§2.7): tables A (unflagged extensions, flags by level), B (part (ii) as
margin > 0; the both-directions rule on A0) and C (w = 8 in every cell).

**Revision 2 (2026-12-03).** Made by the lead after the revised rules were re-checked, before any run of this
experiment. It supersedes Revision 1 where they differ. It is the last rule revision before the freeze.

1. **Q-examples.** Was (Revision 1): EXAMPLES_MATTER iff the level-k cell is INFERRED and the same k edges are not
   majority-inferred at level 4 in at least 2 of 3 seeds; ALREADY_INFERRED if they are majority-inferred in at least
   2 seeds. Now: per seed, GAINED or ALREADY, only for seeds whose level-k and level-4 models are both VALID;
   EXAMPLES_MATTER iff at least 2 seeds GAINED; otherwise by the level-k cell label, with ALREADY_INFERRED needing
   2 seeds ALREADY and UNDETERMINED in between; the level-4 cell label printed beside every outcome. [The two
   conditions were counted over the seeds separately. With seed 0 inferring its edge at both levels, seed 1 only
   at the lower level and seed 2 at neither, the outcome was EXAMPLES_MATTER although only one seed had changed.
   With one level-4 model WALK_INVALID and the two others split, no outcome was defined.]
2. **Prediction breakdown.** The four categories are assigned in the listed order. [In a mirror pair the same-row
   partner is also the partner square of the other held-out edge.]
3. **Readings accepted:** rule M applies to the controls with their own edge counts (2 of 3 on torus seed 1); the
   mid-path test is reported under pre-registration 07's own edge rule.

Walk-throughs of the per-seed Q-examples rule (hypothetical seeds; G = GAINED, A = ALREADY, N = level-k model
NOT_INFERRED, X = a model of that seed WALK_INVALID):

| seeds | level-k cell | outcome |
|---|---|---|
| A, A, any (the level-1 edge was inferred at level 4, in a level-4 model that was NOT_INFERRED on count) | INFERRED | ALREADY_INFERRED |
| A, A, A (level 4 INFERRED on all 4 edges) | INFERRED | ALREADY_INFERRED |
| G, G, G (level 4 INFERRED on 3 of 4; the level-k edge is the fourth) | INFERRED | EXAMPLES_MATTER, with level-4 cell label INFERRED beside it |
| G, G, A | INFERRED | EXAMPLES_MATTER |
| G, A, N | INFERRED | UNDETERMINED |
| G, A, X (level-4 model invalid, level-k model INFERRED) | INFERRED | UNDETERMINED |
| G, G, X (level-k model invalid) | INFERRED | EXAMPLES_MATTER |
| G, N, X (level-k model invalid) | SEEDS_DISAGREE | UNDETERMINED |
| N, N, X | NOT_INFERRED | NO_EFFECT |
| G, N, N | NOT_INFERRED | NO_EFFECT |

## Decisions at freeze

(not frozen)

## Amendments

(none)
