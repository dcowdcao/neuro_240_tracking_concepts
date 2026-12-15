# Finding 11 (hypothesis): the boards the models fail to map are exactly the non-orientable ones

**Status: hypothesis recorded after seeing the results. Not pre-registered, not yet tested.**
**Observation by David, 2026-12-02**.

## The observation (David)

Of the five boards, the two whose map the models do not learn are the Möbius strip and the Klein bottle. These are
exactly the two **non-orientable** surfaces. The three that are learned (flat grid, cylinder, torus) are the
**orientable** ones.

| board | orientable | map learned (own-board margin > 0) |
|---|---|---|
| flat grid | yes | yes |
| cylinder (S¹ × [0,1]) | yes | yes |
| torus (S¹ × S¹) | yes | yes |
| Möbius strip (ℝP² minus a disk) | **no** | **no** (cylinder fits better by RSA; see the addendum for the actual shape) |
| Klein bottle (ℝP² # ℝP²) | **no** | **no** (torus fits better by RSA; see the addendum) |

This holds in both settings that have been run:
- 2-layer transformers trained from scratch with half the squares hidden (pre-registration 07,
  `results/board_map_forcing_8x8/`, 3 seeds);
- GPT-2 small fine-tuned with LoRA rank 16 and with full fine-tuning (pre-registration 10, Finding 06,
  `results/board_lora_decision/`, 1 seed each).

In both, the Möbius and Klein representations fit their untwisted twins better than their own boards (negative
margin), and the held-out moves across the flipped seam are the ones not inferred.

Background David asked about: by the classification of closed surfaces, every closed non-orientable surface is a
connected sum of real projective planes (the Klein bottle is two; the Möbius strip is a projective plane with a disk
removed), and a surface is non-orientable exactly when it contains a Möbius strip.

## A possible mechanism (2026-12-02; untested)

The direction tokens are fixed labels in the grid's coordinates ("up" is always row − 1;
`src/data/board_topologies.py`, docstring "Direction labels across a flipped seam").
- On the orientable boards each direction can be one fixed displacement in activation space, the same everywhere, and
  the moves commute ("right then up" = "up then right"). Four vectors give the whole map.
- On the non-orientable boards, crossing the flipped seam reverses up and down, so the moves do not commute there: a
  small loop straddling the seam closes with (right, down, left, down), not (right, down, left, up). No single
  displacement per direction is consistent over the whole board.

The model would then learn the nearest map on which the direction tokens act consistently: the cylinder for the
Möbius strip and the torus for the Klein bottle. That is what was measured.

## What does not yet support it

- In these five boards "non-orientable" and "has a flipped seam" are the same thing, so the data cannot separate
  "fails on non-orientable surfaces" from "fails on any unusual seam".
- Competing explanation already written in Finding 06: the walks rarely disambiguate the flip, so the failure may come
  from the data and not from the model.
- GPT-2 boards are one seed each.

## How to test it (not run; each needs a pre-registration and a cost estimate)

- **Sheared torus:** glue left/right with a shift (row r → row r + k) instead of a flip. Unusual seam, still
  orientable, moves still commute. Prediction: the map IS learned.
- **Projective plane (ℝP²):** flip both seams. A third non-orientable board. Prediction: the map is NOT learned.
- Data control: raise the rate of seam-crossing walks on Möbius/Klein, to rule out the data explanation.

If the sheared torus is learned and the projective plane is not, the claim becomes: these models only build maps on
which the direction tokens act consistently (orientable surfaces).

## Addendum (2026-12-02, exploratory, not pre-registered): what the twisted boards actually look like

Script: `scripts/exploratory/board_seam_distances_trained_vs_held_out_edges.py`. From-scratch map-forcing models,
step 20,000, square embeddings (`blocks.0.hook_resid_pre`), full 128 dimensions, 3 seeds. Distances are in units of
the mean distance between horizontal neighbours inside the board (1.0 = "as close as a neighbour"; a random pair of
squares is about 1.7-2.0).

| board | left-right seam, TRUE gluing, trained edges | same, held-out edges | the OTHER gluing |
|---|---|---|---|
| cylinder | 1.00-1.03 | 1.20-1.27 | 1.48-1.69 |
| torus | 0.96-1.02 | 1.02-1.15 | 1.48-1.76 |
| Möbius | 1.18-1.45 | **2.08-2.15** | 1.79-1.91 |
| Klein | 1.46-1.57 | **1.73-2.01** | 1.42-1.74 |

- **Cylinder and torus:** the seam is closed everywhere, including at the held-out seam edges the model never saw.
- **Möbius: not a cylinder.** The same-row (cylinder) gluing is not made (1.8-1.9). The flipped gluing IS made, but
  only at the 4 seam edges seen in training (1.2-1.45); at the 4 held-out seam edges the band is left open (2.1).
  The shape is a band bent most of the way round (column centroids: the 7-to-0 gap is 1.5-1.8 steps), stitched with
  the twist only where it was trained.
- **Klein:** the straight (top-bottom) seam is closed cleanly (row-centroid gap 0.9-1.0). The flipped seam is loose:
  about 1.5 at trained edges, 1.7-2.0 at held-out edges, and no closer under the torus gluing.
- So "the twin fits better" (RSA margin) is true, but "represented as the untwisted twin" overstates it. The models
  do learn the flip where they are shown it. What they do not do is extend it to seam edges they were not shown,
  whereas a straight seam is extended for free. Held-out flipped-seam accuracy is exactly 0% (Möbius 0 of 4 on every
  seed), held-out straight-seam accuracy 99-100%.
- Half of the Möbius seam (4 of 8 edges) is held out, so the design itself hides much of the twist. This strengthens
  the data explanation in "What does not yet support it" above.
- Training longer in the same way does not help: the margin goes from about 0 at step 1,000 to -0.06 to -0.09 by
  step 10,000 and is flat to step 20,000 (all 6 Möbius/Klein models).

## Prior work (literature check, 2026-12-02)

Six reviewers found no sequence-model study that trains on walks over cylinder / Möbius / torus / Klein boards and
compares the learned geometry, and none reporting a failure tied to orientability. Closest: Park et al. 2025
(in-context grid and ring, no periodic or twisted boundaries); Reddy et al. 2026, arXiv 2611.38644 (memorization
without geometry on symmetric graphs). The search was by targeted queries, so absence is not proof.
