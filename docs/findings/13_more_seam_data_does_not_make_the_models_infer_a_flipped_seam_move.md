# Finding 13: more seam crossings and more seam examples do not make the board models infer a held-out flipped-seam move

**Pre-registered results** of pre-registration 15 (`docs/preregistration/15_board_seam_exposure_share_and_hold_out.md`,
frozen 2026-12-03, tag `prereg-15-frozen`). 51 runs on Modal A100s, all completed, **$14.32** billed (smoke $0.03,
timing run $0.35, campaign $13.94). Summary: `results/board_seam_exposure_8x8/preregistered_summary/`
(`outcome_table.md`, `experiment_summary.json`, `per_model/`).

The question is David's (2026-12-03): the seam crossings are the only part of the walk data that tells one board from
another, so the models should see more of them. He asked for a 20% share of seam-crossing moves; the design check showed
that 20% cannot be reached without the walker bouncing back and forth across the seam, and he chose a fixed bias instead.

Design: the walks-only board model of pre-registration 07 (2 layers, 20,000 steps, half the squares hidden), on the
Mobius strip and the Klein bottle, with two factors. Seam share: uniform walks, or `seam_biased_w8` (a move across the
left-right seam has weight 8, never when it reverses the previous move; realised share 8.4-9.2% with 4 held out, about
16% with none, against 3.4-3.7% and 6.5-7.0% for uniform walks; each trained seam edge is walked about 2.4 times as
often). Hold-out level: 4, 2, 1 or 0 of the 8 flipped-seam edges held out (nested sets). 3 seeds. Controls: cylinder
and torus with the same bias. The three existing Mobius models are the (uniform, 4 held out) cell.

## Results (final checkpoint; cell = 3 seeds; labels as pre-registered)

- **Validity:** 60 of 60 models VALID (51 new, 9 reused).
- **Controls:** cylinder and torus with biased walks still infer every held-out seam move (4/4, 4/4, 4/4 and 2/2, 3/3,
  2/2). No flag on the biased cells.
- **Held-out flipped-seam moves (primary): NOT_INFERRED in all 12 twisted cells**, at both shares and at 4, 2 and 1
  held out. No held-out flipped-seam edge is inferred in any of the 36 models (0 of 72 edges in the 33 new models and
  0 of 12 in the 3 reused ones).
- **Q-share: NO_EFFECT** at every level on both boards. **Q-examples: NO_EFFECT** in all 8 comparisons.
- **With 2 held out** (the cleaner test) the true square is essentially never predicted (0.00 in 11 of 12 models,
  0.04 in one).
- **With 1 held out** some models are right about half the time: true-square share 0.52 (Mobius, biased, seed 0), 0.50
  and 0.52 (Klein, biased, seeds 0 and 2), 0.29 and 0.33 (uniform, seed 0); 0.00-0.05 in the other seven. None passes
  the both-directions rule (lowest directed accuracy 0.375-0.453 in the best three); under pre-registration 07's
  mean rule (secondary) the Klein biased cell would read INFERRED. With one edge held out the answer can be found by
  elimination, as stated before the freeze, so this does not show the flip was extended.
- **What the models answer instead (secondary):** almost never the same-row square of an untwisted seam (0.00-0.01 in
  the Mobius cells with 4 held out; up to 0.20-0.64 in a few Klein models). With 4 held out about half the answers
  are the far-edge square of ANOTHER held-out edge (0.40-0.85 on Mobius), i.e. the model picks one of the unfilled
  far-edge squares, but the wrong one.
- **Whole seam shown (level 0, Q-shape): SHAPE_NOT_HELD in all 4 cells** by the two-part rule (3 of 12 models pass
  both parts). The parts separately: the own-board margin is positive in 9 of 12 models (all 6 Mobius, all 3 Klein
  biased, none of the 3 Klein uniform), against -0.06 to -0.09 in the existing models with 4 held out. The seam is
  drawn together (mean ratio 1.09-1.56 over all 8 edges, against about 2.1 at held-out edges before), but in 5 of the
  12 models the same-row partner is as close as the true one (for example 1.10 vs 1.04), so part (i) fails.
- **Side effects (descriptive):** biased walks do not harm the walk task (training-distribution accuracy 0.999-1.000)
  or interior held-out moves. Own-board RSA falls in one seed of each control (cylinder seed 0 by 0.14, torus seed 0
  by 0.16) while every held-out move is still inferred.

## What it means

- The failure to infer a held-out flipped-seam move is **not a shortage of seam data**, in share or in number of
  distinct examples, within the range tested: 2.4 times the exposure and up to 6 of 8 examples shown change nothing.
  David's hypothesis is not supported.
- The boards still split by orientability: with the same bias, the cylinder and torus infer everything and the Mobius
  strip and Klein bottle nothing.
- Shown the whole seam, the models do move toward the twisted shape (positive margin), more reliably on the Mobius
  strip, but the pre-registered shape test passes in only a quarter of the models.
- The models are not defaulting to an untwisted seam. On a held-out flipped move they mostly choose among the far-edge
  squares they have never been sent to, and choose wrongly. They treat the held-out destinations as a set to fill, not
  as the image of a rule.
- Remaining explanations, untested: the model is too shallow to compute the flip as a rule (depth/width test), or the
  failure is specific to a row-reversing seam as opposed to any seam that breaks "same row" (sheared torus, scrambled
  seam).

## Limits

- 3 seeds; with 1 held out each model rests on one edge; one model size.
- The bias is 8, not the 20% share first asked for; a stronger bias was not tested.
- Level 1 is confounded by elimination (stated before the freeze).
- Provenance note in the summary, "runs from different commits": the timing run launched one commit before the rest;
  the commit in between changed only the ledger.
- The existing models and Findings 11-12 were seen before the pre-registration was written; its rules were revised
  twice before any run of this experiment.
