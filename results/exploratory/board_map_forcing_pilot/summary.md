# Map-forcing pilot: summary (EXPLORATORY)

> **EXPLORATORY. Not pre-registered and not a result.** The pilot informs the design of pre-registration 07
> (`docs/preregistration/07_board_map_forcing.md`, DRAFT). The design was chosen after looking at these numbers,
> which is disclosed there. Every number below is copied from the generated `pilot_tables.md` and
> `pilot_metrics.json`, produced by `scripts/exploratory/summarize_board_map_forcing_pilot.py`.

## What was run

**Task.** Sparse-observation ("map-forcing") board walks.
- The walks, held-out edges, labels, initialization and batch order are the same as pre-registration 02's
  flat_grid and torus models at seed 0.
- Each intermediate square is shown with probability p, and the loss is on every shown square.
- The format code is in `src/data/generate_board_random_walks.py`, "sparse-observation format".

**Six runs**, 10,000 steps each, with pre-registration 02's optimizer and its 34 checkpoints up to step 10,000:

| run | p | layers | boards |
|---|---|---|---|
| p050_layers2 | 0.5 | 2 | flat_grid, torus |
| p025_layers2 | 0.25 | 2 | flat_grid, torus |
| p025_layers4 | 0.25 | 4 | flat_grid, torus |

At every checkpoint, the weights, the evaluation and the square-token and current-location representations were
saved locally (`*/checkpoints/`, `*/node_representations/`, gitignored).

**Dense baseline (p = 1).** The pre-registration 02 models with the same board and seed, at steps 0, 10,000 and
20,000 of their 20,000-step run, read from the campaign worktree. At step 10,000 their cosine schedule was only half
decayed, so the step-10,000 row is not a like-for-like 10,000-step run.

**How it was run.**
- Config: `configs/board_map_forcing_pilot_EXPLORATORY.yaml`, with `preregistered: false`.
- Driver: `scripts/exploratory/run_board_map_forcing_pilot.py`, which calls `scripts/run_board_walk_experiment.py
  --allow-unregistered-run`.
- Device: MPS (Apple M4), one run at a time.
- Commits: run 1 at 161f1ce, runs 2–6 at e07bf69. The training and evaluation code is identical at both commits;
  only the exploratory summary script and tests differ. Every run had a clean tree (`git_dirty: false`).
- One incident: the first attempt at torus p = 0.5 was refused at start because of an uncommitted edit to a
  tracked file. The run script's dirty-tree guard worked as designed. The run was restarted after the commit, and
  `pilot_run_timings.jsonl` records the refused attempt (return code 1, 3.5 s).
- Timing context: other jobs (other agents' video rendering and a modular-arithmetic job) were running on the
  laptop at the same time, so wall times are somewhat inflated.

**No leakage** (scratch check on the exact pilot datasets, both boards, both p):
- All 200,000 training walks and all 2,000 validation walks were replayed move by move: zero held-out crossings,
  and every shown square is consistent with the directions.
- Every test walk ends on the held-out destination.
- One model's held-out accuracy was recomputed on unpadded inputs and is identical to the recorded value.

## Headline (final checkpoint)

**Columns.**
- `emb` is the pre-registered primary site, `blocks.0.hook_resid_pre`.
- SELECTED is pre-registration 02's rule: margin > 0, node-bootstrap lower bound > 0 and node-permutation p ≤ 0.01,
  with 1000 + 1000 resamples. "(seam)" is torus vs Klein-bottle seam-pair SELECTED.
- INFERRED counts undirected held-out edges with ≥ 0.5 of their 128 test walks correct. Chance accuracy is 1/64.
- "nbr recall": chance is 0.06.

| run | board | p | layers | steps | train min | seen acc | held-out final-move acc (seam / non-seam) | final-move INFERRED | mid-path acc | mid-path INFERRED | emb rho own | emb margin | emb SELECTED (seam) | emb nbr recall | rho own after L1 / L2 / ... |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_p1_layers2_step0 | flat_grid | 1.00 | 2 | 0 | - | 0.014 | 0.033 (- / 0.033) | 0/8 non-seam | - | - | 0.01 | -0.012 | no (-) | 0.07 | 0.46 / 0.48 |
| dense_p1_layers2_step10000 | flat_grid | 1.00 | 2 | 10000 | - | 1.000 | 0.125 (- / 0.125) | 2/8 non-seam | - | - | 0.46 | 0.073 | yes (-) | 0.06 | 0.90 / 0.60 |
| dense_p1_layers2_step20000 | flat_grid | 1.00 | 2 | 20000 | - | 1.000 | 0.125 (- / 0.125) | 2/8 non-seam | - | - | 0.49 | 0.072 | yes (-) | 0.06 | 0.86 / 0.50 |
| p025_layers2 | flat_grid | 0.25 | 2 | 10000 | 10.6 | 1.000 | 1.000 (- / 1.000) | 8/8 non-seam | 1.000 | 8/8 non-seam | 0.87 | 0.158 | yes (-) | 0.48 | 0.95 / 0.94 |
| p025_layers4 | flat_grid | 0.25 | 4 | 10000 | 20.1 | 1.000 | 1.000 (- / 1.000) | 8/8 non-seam | 1.000 | 8/8 non-seam | 0.82 | 0.118 | yes (-) | 0.48 | 0.89 / 0.93 / 0.84 / 0.83 |
| p050_layers2 | flat_grid | 0.50 | 2 | 10000 | 11.2 | 1.000 | 1.000 (- / 1.000) | 8/8 non-seam | 1.000 | 8/8 non-seam | 0.89 | 0.173 | yes (-) | 0.45 | 0.88 / 0.86 |
| dense_p1_layers2_step0 | torus | 1.00 | 2 | 0 | - | 0.014 | 0.007 (0.000 / 0.014) | 0/4 non-seam, 0/4 seam | - | - | -0.01 | -0.029 | no (no) | 0.06 | 0.18 / 0.19 |
| dense_p1_layers2_step10000 | torus | 1.00 | 2 | 10000 | - | 1.000 | 0.000 (0.000 / 0.000) | 0/4 non-seam, 0/4 seam | - | - | 0.18 | -0.006 | no (no) | 0.06 | 0.42 / 0.27 |
| dense_p1_layers2_step20000 | torus | 1.00 | 2 | 20000 | - | 1.000 | 0.000 (0.000 / 0.000) | 0/4 non-seam, 0/4 seam | - | - | 0.19 | 0.006 | no (no) | 0.04 | 0.34 / 0.18 |
| p025_layers2 | torus | 0.25 | 2 | 10000 | 11.7 | 0.999 | 0.991 (0.992 / 0.990) | 4/4 non-seam, 4/4 seam | 0.995 | 4/4 non-seam, 4/4 seam | 0.98 | 0.128 | yes (yes) | 0.95 | 0.39 / 0.77 |
| p025_layers4 | torus | 0.25 | 4 | 10000 | 18.9 | 0.999 | 0.997 (0.996 / 0.998) | 4/4 non-seam, 4/4 seam | 0.997 | 4/4 non-seam, 4/4 seam | 0.98 | 0.128 | yes (yes) | 0.96 | 0.95 / 0.96 / 0.95 / 0.57 |
| p050_layers2 | torus | 0.50 | 2 | 10000 | 11.4 | 1.000 | 0.995 (0.996 / 0.994) | 4/4 non-seam, 4/4 seam | 0.999 | 4/4 non-seam, 4/4 seam | 0.97 | 0.131 | yes (yes) | 0.73 | 0.90 / 0.69 |

**By k** (moves since the last shown square; `pilot_tables.md`, "Behaviour"):
- Seen-move accuracy is ≥ 0.999 at both k = 1 and k ≥ 2 in all six runs.
- Held-out final-move accuracy at k = 1 / k ≥ 2: torus p = 0.5: 0.998 / 0.992; p = 0.25: 1.000 / 0.988; 4 layers:
  1.000 / 0.996; flat_grid: 1.000 / 1.000 everywhere.
- k = 1 is the case where the scored step is exactly pre-registration 02's test. There the dense model scored 0.125
  (flat_grid) and 0.000 (torus) walk accuracy.

## Timeline (pilot runs)

Persistent means at that checkpoint and every later one.
- Accuracy step: seen-move accuracy ≥ 0.90.
- Formation step: primary-site SELECTED.
- Inferred step: class INFERRED on the final-move test.

| run | topology | accuracy step | primary-site formation | location (last block) formation | final-move inferred steps | mid-path inferred steps |
|---|---|---|---|---|---|---|
| p025_layers2 | flat_grid | 2000 | 500 (any: yes) | 2000 (any: yes) | non_seam: 2000 | non_seam: 2000 |
| p025_layers4 | flat_grid | 2000 | 750 (any: yes) | None (any: yes) | non_seam: 1000 | non_seam: 300 |
| p050_layers2 | flat_grid | 400 | 500 (any: yes) | 2500 (any: yes) | non_seam: 750 | non_seam: 300 |
| p025_layers2 | torus | 1250 | 400 (any: yes) | None (any: yes) | non_seam: 1750, seam: 1500 | non_seam: 750, seam: 750 |
| p025_layers4 | torus | 1000 | 500 (any: yes) | None (any: yes) | non_seam: 750, seam: 750 | non_seam: 400, seam: 750 |
| p050_layers2 | torus | 500 | 400 (any: yes) | None (any: yes) | non_seam: 750, seam: 1000 | non_seam: 500, seam: 500 |

**Instability at p = 0.25.**
- Seen-move accuracy fell from 0.936 (step 750) to 0.635 (step 1750) on flat_grid at 2 layers, and from 0.92 to
  0.873 at 4 layers, then recovered.
- This is the loss spike near peak learning rate: training-log gradient norms before clipping reached about 120 at
  step 1300.
- Those dips are why the p = 0.25 accuracy steps are late (2000).
- At p = 0.5 the dips were smaller. The largest was torus held-out accuracy 0.851 → 0.83 at step 2000, with seen
  accuracy staying ≥ 0.975 after step 1000.

## Where the map is (exploratory reading)

**1. The embedding carries a board map** (`blocks.0.hook_resid_pre`, which is the token embedding W_E plus the mean
position embedding; the two give nearly the same numbers, see the "Weight geometry" table).
- Under map-forcing, own-board RSA is 0.82–0.89 on flat_grid and 0.97–0.98 on torus. The dense models had 0.46–0.49
  and 0.18–0.19.
- The torus beats its seam partner, the Klein bottle, in every run.
- Neighbour recall at the embedding is 0.45–0.96. The dense models were at chance, 0.04–0.07.
- The top-6-PC coordinate probe reaches R² 0.98–1.00. For torus, the probe fits (cos, sin) of row and column; the
  dense torus model got 0.21–0.22.
- At step 0 every embedding is structureless (RSA −0.01 to 0.01, recall at chance).
- So the lookup-table embedding of pre-registration 02 becomes a coordinate map when the task needs path
  integration.

**2. Current-location representations at direction positions are confounded.**
- After block 1 they are maps in every pilot run (RSA 0.89–0.98, recall 0.92–0.97).
- But the untrained model already shows structure there, from context mixing. On flat_grid it is already SELECTED at
  step 0 (RSA 0.70–0.81). On torus at step 0: RSA 0.29–0.43, recall 0.53–0.63. The dense model shows the same at step
  0.
- The last block output before the unembedding is not a map (RSA −0.05 to 0.39 on the 2-layer models' L2 and the
  4-layer models' L4). It behaves like a readout.
- Hence: location sites are secondary in pre-registration 07, reported against their step-0 values.

**3. W_U (the unembedding columns) is locally but not globally board-like.**
- Neighbour recall 0.80–1.00 vs 0.05–0.10 for the dense models.
- Own RSA −0.11 to 0.65: on flat_grid it is ≤ 0 under every condition; for the 2-layer torus models it is 0.45–0.65.

**4. Formation tends to precede the persistent accuracy step.**
- Primary-site formation at steps 400–750; persistent accuracy at 400–2000. flat_grid p = 0.5 is the one exception,
  with behaviour first: 400 vs 500.
- Held-out inference appears at 750–2000.
- Seed 0 only; one run per cell.

## Recommendation for the full campaign (pre-registration 07)

**p = 0.5, 2 layers, 20,000 steps**, 5 topologies × seeds 0, 1, 2, MPS, about 6 h (plan 7–9 h).

**2 layers.** 4 layers gave no gain:
- both depths are at ceiling on held-out accuracy;
- embedding RSA is the same on torus (0.98 vs 0.98) and slightly lower on flat_grid (0.82 vs 0.87);
- 4 layers cost 1.6–1.9× the time (18.9–20.1 vs 10.6–11.7 min) and showed the same p = 0.25 dip.

2 layers is exactly pre-registration 02's architecture, so every campaign model has a dense twin with the same
seed, data, initialization and schedule. That gives the paired contrast Q4.

**p = 0.5 rather than 0.25.** Both reach ceiling on flat_grid and torus. p = 0.5:
- learns faster and more smoothly (accuracy steps 400–500 vs 1250–2000, with no mid-run collapse);
- has twice the loss targets per walk (16.5 vs 8.75);
- keeps about half of the scored squares at k = 1, the step identical to pre-registration 02's test, which makes
  the like-for-like comparison larger;
- is safer for the untested flipped gluings. On Möbius and the Klein bottle, global direction labels make composed
  moves across the seam non-commutative, so long hidden runs are the likeliest cause of a validity failure (outcome
  E).

p = 0.25 gave somewhat higher torus neighbour recall at the embedding (0.95 vs 0.73), but the same RSA and selection.

**20,000 steps.** This is pre-registration 02's schedule, which the pairing needs. The pilot was at ceiling by
10,000 steps on these two boards, so the extra steps are margin for the boards the pilot did not cover. Halving to
10,000 steps would save about 3 h but break the identical schedule.

## Caveats
- **Scope.** One seed and two boards: no cylinder, Möbius or Klein bottle. One run per cell, so p and depth
  differences are anecdotal.
- **Selection is post hoc.** Choosing the design after seeing held-out accuracy and geometry is a researcher degree
  of freedom. Pre-registration 07 discloses it and copies every threshold from pre-registration 02.
- **Ceiling.** flat_grid and torus are at ceiling, so a campaign result on those two boards is nearly
  foreseeable. The informative boards are the ones not piloted.
- **Overlap with the campaign.** The campaign's flat_grid and torus seed-0 models share data, labels, held-out edges
  and initialization with the p = 0.5 pilot runs.

## Files
- `pilot_tables.md`: all generated tables (headline, behaviour by k, every site at the final checkpoint and step 0,
  location and weight geometry, timeline).
- `pilot_metrics.json`: everything above as JSON, including accuracy by k, per-edge accuracies and per-step
  accuracy curves.
- `pilot_run_timings.jsonl`, `pilot_driver.log`, `configs/` (resolved per-variant configs).
- `board_map_forcing_pilot_<variant>/<topology>_seed0/`: run summaries, evaluation records, geometry metrics,
  training logs and dataset metadata. Checkpoints and node representations are gitignored and stay local.
