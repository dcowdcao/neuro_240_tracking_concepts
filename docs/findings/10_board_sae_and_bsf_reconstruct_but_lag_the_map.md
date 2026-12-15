# Finding 10: on the map-forcing boards, the SAE and BSF reconstruct the squares but see the map form late

**Pre-registered result** (pre-registration 03, Amendment 2, frozen at tag `prereg-03-amendment-2-frozen`). Decided by
`scripts/decide_sae_vs_bsf_board_outcome.py`, output in `results/sae_vs_bsf_board_decision/` (commit 2579dc4, clean
tree).

**Setup:**
- **Models:** the 15 map-forcing board models of pre-registration 07 (5 boards × 3 seeds).
- **Featurizers:** a BatchTopK SAE and a vanilla BSF, each fitted from scratch at each of the 54 checkpoints of every
  model, at the embedding site, with the selected sparsity l = 8.
- **Fits:** 1,680 trajectory fits + 30 sweep fits on Modal A100s, $10.82.
- **Spaces compared:** raw activations; `sae_batchtopk`; `bsf_vanilla`.

## The question

Pre-registration 07's map-forcing models learn a map of their board at the embedding. Two questions:
- **RQ2:** do the SAE and BSF keep that map in the units selected for it, and which needs fewer?
- **RQ4:** does the map appear in featurizer space at the same checkpoint as in raw activations?

On the calendar (Finding 09), the BSF saw the swap start at the same checkpoint as the raw activations.

## Result

**RQ2: Q (quality failure), so no SAE-vs-BSF claim.**
- Reconstruction is near-perfect: median held-out FVU is 0.000 for the SAE and 0.001 for the BSF.
- But every decisive fit was flagged **under-trained** by the plateau check (15 of 15 per featurizer). Section 5.4
  therefore gives Q.
- The flag is very likely an **artifact**. With an FVU near zero, the relative-improvement plateau test is dominated
  by noise. The embedding site also has only 64 distinct vectors per checkpoint. We report it as pre-registered and
  do not override it.

**Descriptive only (cannot change the outcome):**
- **Compactness:** the BSF needs fewer units for 90% capture in all 15 models (sign test p = 6e-5).
- **Dimensions:** in dimensions (units × unit size), neither featurizer is consistently leaner (p = 0.06).
- **Preservation:** both featurizers keep the board in the same 8 models whose raw map is selected.

**RQ4: neither featurizer tracks formation; the SAE is closer (SAE_TRACKS_CLOSER, p = 0.008).** There are 8 models
whose raw map forms: the flat grid × 3, the cylinder seeds 0 and 2, and the torus × 3.

| | within 1 checkpoint of the raw formation step | otherwise |
|---|---|---|
| SAE (statistical support) | 3 of 8: torus seed 0 at the same checkpoint, flat grid seed 1 one later, cylinder seed 2 one earlier | 2–3 checkpoints later |
| BSF (statistical support) | 0 of 8 | 5–12 checkpoints later; 39 for cylinder seed 2 |

- Geometric support (secondary): neither tracks (0 of 8 each), and the SAE-vs-BSF difference is not significant.
- The twisted boards (Möbius strip, Klein bottle) have no raw map, and none appears in featurizer space either.

**Units over training (descriptive).** On the boards whose map forms, the number of units needed for 90% capture
falls as the raw map sharpens. Spearman ρ with the raw margin, from −0.16 to −0.94; the BSF's count falls further. On
the twisted boards, the count falls too, but the raw own-board margin falls with it (ρ ≈ +0.9): the selected
units concentrate on a structure that is not the model's own board.

## What this means

- **Opposite of the calendar, at an easy site.** On the calendar (Finding 09), the BSF saw the swap start at the same
  checkpoint and the SAE was mixed. On the boards, the SAE is closer and the BSF lags well behind.
- **Why, plausibly:** at the embedding, each square is one vector. A featurizer fitted from scratch at each checkpoint
  can reconstruct these with almost any units. Its selected units then reflect the board's structure only once that
  structure is strong. The BSF's blocks group units, which seems to need an even stronger map before the selection
  concentrates on it.

## Caveats

- RQ2 is Q, so the compactness pattern is descriptive.
- The under-trained flag is probably spurious at an FVU near zero, but the pre-registered rule stands.
- One site (the embedding) and one sparsity (l = 8).
- The models' checkpoints are spaced 250–500 steps apart after step 1,000, so a lag of "1 checkpoint" is not a
  fixed number of steps.

## Where to look

- **Explorer, "Map-forcing boards" tab, space "SAE" / "BSF":** each frame shows the 64 squares rebuilt from only that
  checkpoint's selected units.
  - The chart compares the own-board ρ in featurizer space with that in raw activations.
  - The values panel gives the units and the reconstruction error.
- **Decision report:** `results/sae_vs_bsf_board_decision/decision_report.md`.
