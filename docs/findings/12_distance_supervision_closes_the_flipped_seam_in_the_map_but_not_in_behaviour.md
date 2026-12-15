# Finding 12: trained to output distances, the board models pull the flipped seam together in their map, still never make a held-out flipped move, and do not put curved distances into the map

**Pre-registered results** of pre-registration 14 (`docs/preregistration/14_board_distance_supervision_flat_and_curved.md`,
frozen 2026-12-02, tag `prereg-14-frozen`). 54 runs on Modal A100s, all completed, **$17.06** billed (timing run
$0.35, stage 1 $9.74, stage 2 $6.97). Summary: `results/board_distance_supervision_8x8/preregistered_summary/`
(`outcome_table.md`, `experiment_summary.json`, `per_model/`).

Design in one paragraph: the 2-layer board model of pre-registration 07 (walks with half the squares hidden) is also
trained to answer `[DIST, square A, square B] -> distance bin`. 9 boards: flat grid, cylinder, Mobius, torus, Klein with
uniform edges, and curved forms of the four glued boards (sphere-band or doughnut edge lengths, same connections).
Two arms: A1 leaves out every pair whose distance depends on a held-out edge; A2 trains all pairs. 10% of ordinary
pairs are never trained. 3 seeds. Each model is paired with the walks-only model (A0) of the same board and seed
(same walks, held-out edges, batch order and initial shared weights). The idea of training on distances, with
non-uniform distances for non-flat manifolds, is David's (2026-12-02).

## Results (final checkpoint; cell = 3 seeds; labels as pre-registered)

- **Validity (RV): 54 of 54 models VALID.** Held-out ordinary pairs are answered within one bin 97.0-100% of the time
  (exact bin 92.6-100%), so the distance task is learned as structure, not as a memorized table.
- **Q1, distances on boards that already form a map (flat, cylinder, torus; A1 vs A0): no consistent paired change**
  (5 up, 4 down of 9; mean difference -0.007). A0 was near ceiling, as stated in advance.
- **Q2, all distances given (A2), twisted boards:**

  | board | cell outcome | held-out flipped-seam edges, ratio to a neighbour (A0 before) | held-out flipped-seam moves inferred |
  |---|---|---|---|
  | Mobius, uniform | GEOMETRY_ONLY (3 of 3) | 1.25-1.48 (2.09-2.12) | 0 of 4 on every seed |
  | Klein, uniform | GEOMETRY_ONLY (2 of 3) | 1.38-1.52 (1.78-2.05) | 0 on every seed |
  | Mobius, curved | NOT_HELD | 1.53-1.67 | 0 of 4 on every seed |
  | Klein, curved | NOT_HELD (1 seed GEOMETRY_ONLY) | 1.44-1.56 | 0 on every seed |

  Limit stated in advance: in A2 each held-out seam pair's own distance is a trained target, so the closing of the
  seam is partly trained. The behaviour column is the informative one.
- **Q3, no leakage (A1), which distance for pairs that depend on a held-out left-right seam edge:**
  cylinder TRUE, torus TRUE (uniform and curved; 97-99% true on uniform cylinder); flat grid TRUE on its non-seam
  label. Uniform Mobius: OTHER (true answers 29%, 78%, 32% by seed). Uniform Klein: TRUE in 2 of 3 seeds (0%, 92%,
  83%). Curved Mobius and Klein: SEEDS_DISAGREE (and too few pairs on Klein, as foreseen). On the uniform twisted
  boards the untwisted twin's distance is almost never the answer (0-10%). On the curved ones the twin share varies by
  seed (Mobius 1%, 7%, 41%; Klein 0%, 30%, 60%) on few answers (10-79 each), so nothing is concluded there.
- **Q4, the metric on curved boards: METRIC_NOT_CARRIED in all 8 cells (24 of 24 models).** The paired statistic is
  between -0.64 and +0.29 (pass mark 0.5), although the same models output the curved distances correctly.
- **Q5, orientability x curvature (descriptive):** on cylinder and torus, uniform or curved, every held-out seam move
  is inferred in all 24 distance-trained models, and the seam is closed in 23 of 24 (the exception,
  `torus__uniform__all_pairs__seed1`, has ratio 1.010 against 1.003 for the other gluing and fails criterion (ii)). On
  Mobius and Klein, uniform or curved, no model infers a single held-out flipped-seam move: 0 in all 24
  distance-trained twisted models, the same as the 6 walks-only ones.

## What it means

- The orientability split of Finding 11 holds under distance supervision and on curved boards: the non-orientable
  boards are exactly the ones whose held-out seam moves are never inferred. Curvature makes no difference to that.
  (Corrected 2026-12-03: an earlier version of this file said "36 twisted models", "every arm closes the seam" and
  gave the twin share as 0-10% without limiting it to the uniform boards; the per-model summaries are as stated now.)
- It is not that the models cannot hold the twist. Given distances, the embedding brings the held-out flipped-seam
  squares together, and in some seeds the distance answers reflect the true twisted board without leakage. The walk
  behaviour does not follow: geometry without behaviour, again.
- The earlier guess that the models default to the untwisted twin is not supported by their distance answers on the
  uniform boards.
- The models answer curved distances correctly without laying the squares out to match them. At the embedding, the
  map encodes connections; the distances are computed elsewhere.

## Limits

- 3 seeds; one model size; the geometry is read at the embedding (`blocks.0.hook_resid_pre`), the pre-registered
  primary site. Whether later layers carry the metric was not tested.
- Q4's statistic has only 4 distinct edge lengths over 8 rows, and its null was widest on Klein.
- Q3 has few usable pairs on the curved twisted boards (stated at the freeze).
- Summary provenance note "runs from different commits": the timing run launched one commit before the others; the
  commit in between changed only the ledger.
- Rules were revised four times before any A1/A2 result existed; the walks-only models and Finding 11's exploratory
  seam analysis had been seen (all disclosed in the pre-registration).
