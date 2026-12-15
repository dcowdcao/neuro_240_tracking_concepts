# board_seam_exposure_8x8: pre-registered outcomes (pre-registration 15, final checkpoint)

- Runs present: 51 of 51
- Reused walks-only (pre-registration 07) models found: 9 of 9 (cells: cylinder__uniform__control, mobius__uniform__heldout4, torus__uniform__control); each one's held-out set was checked against the design
- Provenance problems: ['runs from different commits']
- A cell is one (board, seam share, hold-out level) with 3 seeds. NOT_YET_RUN = no run of the cell is present. A cell with missing runs is aggregated by R0 with the missing seeds carrying no label, and is marked incomplete.
- Edge INFERRED: both directed accuracies >= 0.5. Model INFERRED: more than half of its held-out LR seam edges INFERRED.

## V. Validity (pre-registered, primary)

Label counts: {'VALID': 60}
WALK_INVALID models (descriptive): none

## Q-control (pre-registered, primary)

| twisted board | control cell | control cell label (rule M) | complete | flag on the board's biased cells | reading | uniform control (walks-only) | control seam closure (descriptive, no flag) |
|---|---|---|---|---|---|---|---|
| mobius | cylinder__seam_biased_w8__control | **INFERRED** | yes | – | no flag | INFERRED | SEAM_CLOSED |
| klein_bottle | torus__seam_biased_w8__control | **INFERRED** | yes | – | no flag | INFERRED | SEAM_CLOSED |

## M. LR_SEAM_MOVES_INFERRED per cell (pre-registered, primary); S. SEAM_CLOSED_AT_HELD_OUT (pre-registered, secondary)

Per seed: validity, label, INFERRED edges / held-out LR seam edges, lowest directed accuracy; then secondary: the label under pre-registration 07's mean edge rule, seam closure with the mean ratio_true, the mid-path INFERRED edges (07's edge rule), and the prediction breakdown pooled over the model's held-out LR seam directed edges as fractions true / same-row partner / another held-out LR partner / anything else.

| cell | cell label | complete | control flag | per seed | mean-rule cell label (secondary) | seam-closure cell label (secondary) | mid-path level (secondary) |
|---|---|---|---|---|---|---|---|
| mobius__uniform__heldout2 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.940); mid-path 0/2; predictions 0.00/0.00/0.60/0.40; s1 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.091); mid-path 0/2; predictions 0.00/0.00/0.23/0.77; s2 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.024); mid-path 0/2; predictions 0.00/0.00/0.00/1.00 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| mobius__uniform__heldout1 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/1, 0.109; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.308); mid-path 0/1; predictions 0.29/0.00/0.00/0.71; s1 VALID, NOT_INFERRED, 0/1, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.164); mid-path 0/1; predictions 0.00/0.00/0.00/1.00; s2 VALID, NOT_INFERRED, 0/1, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.820); mid-path 0/1; predictions 0.00/0.00/0.00/1.00 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| mobius__seam_biased_w8__heldout4 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.981); mid-path 0/4; predictions 0.00/0.00/0.48/0.52; s1 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.735); mid-path 0/4; predictions 0.00/0.11/0.40/0.49; s2 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.891); mid-path 0/4; predictions 0.00/0.01/0.50/0.48 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| mobius__seam_biased_w8__heldout2 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.222); mid-path 0/2; predictions 0.00/0.00/0.98/0.01; s1 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.922); mid-path 0/2; predictions 0.00/0.00/0.34/0.66; s2 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.891); mid-path 0/2; predictions 0.00/0.00/0.00/1.00 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| mobius__seam_biased_w8__heldout1 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/1, 0.375; mean rule INFERRED; SEAM_NOT_CLOSED (1.200); mid-path 1/1; predictions 0.52/0.00/0.00/0.48; s1 VALID, NOT_INFERRED, 0/1, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.926); mid-path 0/1; predictions 0.00/0.00/0.00/1.00; s2 VALID, NOT_INFERRED, 0/1, 0.000; mean rule NOT_INFERRED; SEAM_CLOSED (1.485); mid-path 0/1; predictions 0.00/0.00/0.00/1.00 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| klein_bottle__uniform__heldout4 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.084); mid-path 0/4; predictions 0.00/0.00/0.52/0.48; s1 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.016); mid-path 0/4; predictions 0.00/0.00/0.98/0.02; s2 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.146); mid-path 0/4; predictions 0.00/0.07/0.00/0.92 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| klein_bottle__uniform__heldout2 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.217); mid-path 0/2; predictions 0.00/0.00/0.58/0.41; s1 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.917); mid-path 0/2; predictions 0.00/0.12/0.38/0.50; s2 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.832); mid-path 0/2; predictions 0.00/0.11/0.00/0.89 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| klein_bottle__uniform__heldout1 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/1, 0.031; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.261); mid-path 0/1; predictions 0.33/0.00/0.00/0.67; s1 VALID, NOT_INFERRED, 0/1, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.022); mid-path 0/1; predictions 0.00/0.64/0.00/0.36; s2 VALID, NOT_INFERRED, 0/1, 0.031; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.629); mid-path 0/1; predictions 0.05/0.00/0.00/0.95 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| klein_bottle__seam_biased_w8__heldout4 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.048); mid-path 0/4; predictions 0.00/0.00/0.56/0.44; s1 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.955); mid-path 0/4; predictions 0.00/0.02/0.83/0.15; s2 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.984); mid-path 0/4; predictions 0.00/0.20/0.00/0.80 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| klein_bottle__seam_biased_w8__heldout2 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/2, 0.016; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.273); mid-path 0/2; predictions 0.04/0.00/0.54/0.43; s1 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.822); mid-path 0/2; predictions 0.00/0.14/0.28/0.58; s2 VALID, NOT_INFERRED, 0/2, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.838); mid-path 0/2; predictions 0.00/0.41/0.00/0.59 | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| klein_bottle__seam_biased_w8__heldout1 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/1, 0.453; mean rule INFERRED; SEAM_NOT_CLOSED (1.159); mid-path 1/1; predictions 0.50/0.00/0.00/0.50; s1 VALID, NOT_INFERRED, 0/1, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (1.870); mid-path 0/1; predictions 0.00/0.44/0.00/0.56; s2 VALID, NOT_INFERRED, 0/1, 0.344; mean rule INFERRED; SEAM_NOT_CLOSED (1.237); mid-path 1/1; predictions 0.52/0.00/0.00/0.48 | INFERRED | SEAM_NOT_CLOSED | MAJORITY |
| cylinder__seam_biased_w8__control | **INFERRED** | yes | – | s0 VALID, INFERRED, 4/4, 0.984; mean rule INFERRED; SEAM_NOT_CLOSED (1.027); mid-path 4/4; predictions 1.00/0.00/0.00/0.00; s1 VALID, INFERRED, 4/4, 1.000; mean rule INFERRED; SEAM_CLOSED (1.102); mid-path 4/4; predictions 1.00/0.00/0.00/0.00; s2 VALID, INFERRED, 4/4, 0.984; mean rule INFERRED; SEAM_CLOSED (1.037); mid-path 4/4; predictions 1.00/0.00/0.00/0.00 | INFERRED | SEAM_CLOSED | ALL |
| torus__seam_biased_w8__control | **INFERRED** | yes | – | s0 VALID, INFERRED, 2/2, 1.000; mean rule INFERRED; SEAM_CLOSED (1.085); mid-path 2/2; predictions 1.00/0.00/0.00/0.00; s1 VALID, INFERRED, 3/3, 0.969; mean rule INFERRED; SEAM_CLOSED (1.083); mid-path 3/3; predictions 0.99/0.00/0.00/0.01; s2 VALID, INFERRED, 2/2, 0.984; mean rule INFERRED; SEAM_CLOSED (1.065); mid-path 2/2; predictions 1.00/0.00/0.00/0.00 | INFERRED | SEAM_CLOSED | ALL |
| mobius__uniform__heldout4 | **NOT_INFERRED** | yes | – | s0 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.121); mid-path 0/4; predictions 0.00/0.00/0.48/0.52 (recomputed from the saved checkpoint); s1 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.098); mid-path 0/4; predictions 0.00/0.00/0.85/0.15 (recomputed from the saved checkpoint); s2 VALID, NOT_INFERRED, 0/4, 0.000; mean rule NOT_INFERRED; SEAM_NOT_CLOSED (2.087); mid-path 0/4; predictions 0.00/0.01/0.50/0.50 (recomputed from the saved checkpoint) | NOT_INFERRED | SEAM_NOT_CLOSED | NONE |
| cylinder__uniform__control | **INFERRED** | yes | – | s0 VALID, INFERRED, 4/4, 0.984; mean rule INFERRED; SEAM_CLOSED (1.205); mid-path 4/4; predictions 1.00/0.00/0.00/0.00 (recomputed from the saved checkpoint); s1 VALID, INFERRED, 4/4, 1.000; mean rule INFERRED; SEAM_CLOSED (1.173); mid-path 4/4; predictions 1.00/0.00/0.00/0.00 (recomputed from the saved checkpoint); s2 VALID, INFERRED, 4/4, 0.984; mean rule INFERRED; SEAM_CLOSED (1.275); mid-path 4/4; predictions 1.00/0.00/0.00/0.00 (recomputed from the saved checkpoint) | INFERRED | SEAM_CLOSED | ALL |
| torus__uniform__control | **INFERRED** | yes | – | s0 VALID, INFERRED, 2/2, 1.000; mean rule INFERRED; SEAM_CLOSED (1.154); mid-path 2/2; predictions 1.00/0.00/0.00/0.00 (recomputed from the saved checkpoint); s1 VALID, INFERRED, 3/3, 0.984; mean rule INFERRED; SEAM_CLOSED (1.173); mid-path 3/3; predictions 1.00/0.00/0.00/0.00 (recomputed from the saved checkpoint); s2 VALID, INFERRED, 2/2, 0.984; mean rule INFERRED; SEAM_CLOSED (1.021); mid-path 2/2; predictions 1.00/0.00/0.00/0.00 (recomputed from the saved checkpoint) | INFERRED | SEAM_CLOSED | ALL |

Level-1 caveat: With 7 of the 8 'right' destinations known, the eighth can be found by elimination: INFERRED at level 1 alone does not show that the flip was extended; level 2 is the cleaner test (rule M, item 7).

## Q-share (pre-registered, primary)

| board, level | uniform cell | seam-biased cell | outcome | complete | control flag |
|---|---|---|---|---|---|
| mobius__heldout4 | NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** | yes | – |
| mobius__heldout2 | NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** | yes | – |
| mobius__heldout1 | NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** | yes | – |
| klein_bottle__heldout4 | NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** | yes | – |
| klein_bottle__heldout2 | NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** | yes | – |
| klein_bottle__heldout1 | NOT_INFERRED | NOT_INFERRED | **NO_EFFECT** | yes | – |

## Q-examples (pre-registered, primary; edge-matched against level 4, per seed)

Per seed: GAINED / ALREADY / – (counts on neither side), with the level-k model's label and how many of the same edges are INFERRED in that seed's level-4 model.

| board, share, level k | outcome | level-k cell | level-4 cell | seeds GAINED | seeds ALREADY | per seed | complete | control flag | note |
|---|---|---|---|---|---|---|---|---|---|
| mobius__uniform__heldout2 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/2); s1 – (VALID NOT_INFERRED; level 4 VALID 0/2); s2 – (VALID NOT_INFERRED; level 4 VALID 0/2) | yes | – | – |
| mobius__uniform__heldout1 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/1); s1 – (VALID NOT_INFERRED; level 4 VALID 0/1); s2 – (VALID NOT_INFERRED; level 4 VALID 0/1) | yes | – | level-1 caveat applies (elimination) |
| mobius__seam_biased_w8__heldout2 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/2); s1 – (VALID NOT_INFERRED; level 4 VALID 0/2); s2 – (VALID NOT_INFERRED; level 4 VALID 0/2) | yes | – | – |
| mobius__seam_biased_w8__heldout1 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/1); s1 – (VALID NOT_INFERRED; level 4 VALID 0/1); s2 – (VALID NOT_INFERRED; level 4 VALID 0/1) | yes | – | level-1 caveat applies (elimination) |
| klein_bottle__uniform__heldout2 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/2); s1 – (VALID NOT_INFERRED; level 4 VALID 0/2); s2 – (VALID NOT_INFERRED; level 4 VALID 0/2) | yes | – | – |
| klein_bottle__uniform__heldout1 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/1); s1 – (VALID NOT_INFERRED; level 4 VALID 0/1); s2 – (VALID NOT_INFERRED; level 4 VALID 0/1) | yes | – | level-1 caveat applies (elimination) |
| klein_bottle__seam_biased_w8__heldout2 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/2); s1 – (VALID NOT_INFERRED; level 4 VALID 0/2); s2 – (VALID NOT_INFERRED; level 4 VALID 0/2) | yes | – | – |
| klein_bottle__seam_biased_w8__heldout1 | **NO_EFFECT** | NOT_INFERRED | NOT_INFERRED | 0 | 0 | s0 – (VALID NOT_INFERRED; level 4 VALID 0/1); s1 – (VALID NOT_INFERRED; level 4 VALID 0/1); s2 – (VALID NOT_INFERRED; level 4 VALID 0/1) | yes | – | level-1 caveat applies (elimination) |

Accuracy of each nested edge at every level (pre-registered, secondary): experiment_summary.json, q_examples.secondary_nested_edge_accuracy.

## Q-shape, level 0 (pre-registered, primary)

Part (i) is close to given on mobius (the walks-only models already score 1.21-1.45 on their trained edges), so SHAPE_HELD there rests mainly on part (ii).

Per seed: validity, label, part (i) [mean ratio_true over all 8 edges; unflagged true vs other], part (ii) [margin]; then secondary: SELECTED, persistent homology matches in every field.

| cell | cell label | complete | control flag | per seed |
|---|---|---|---|---|
| mobius__uniform__heldout0 | **SHAPE_NOT_HELD** | yes | – | s0 VALID, SHAPE_NOT_HELD, (i) no [1.104; 1.109 vs 1.043], (ii) yes [0.012]; SELECTED no, homology no; s1 VALID, SHAPE_NOT_HELD, (i) no [1.510; 1.528 vs 2.066], (ii) yes [0.043]; SELECTED no, homology yes; s2 VALID, SHAPE_HELD, (i) yes [1.429; 1.435 vs 2.155], (ii) yes [0.064]; SELECTED no, homology yes |
| mobius__seam_biased_w8__heldout0 | **SHAPE_NOT_HELD** | yes | – | s0 VALID, SHAPE_NOT_HELD, (i) no [1.101; 1.107 vs 1.025], (ii) yes [0.035]; SELECTED no, homology yes; s1 VALID, SHAPE_HELD, (i) yes [1.280; 1.306 vs 2.127], (ii) yes [0.098]; SELECTED yes, homology yes; s2 VALID, SHAPE_NOT_HELD, (i) no [1.089; 1.080 vs 1.071], (ii) yes [0.038]; SELECTED no, homology yes |
| klein_bottle__uniform__heldout0 | **SHAPE_NOT_HELD** | yes | – | s0 VALID, SHAPE_NOT_HELD, (i) no [1.134; 1.139 vs 0.963], (ii) no [-0.016]; SELECTED no, homology no; s1 VALID, SHAPE_NOT_HELD, (i) no [1.556; 1.561 vs 1.753], (ii) no [-0.016]; SELECTED no, homology no; s2 VALID, SHAPE_NOT_HELD, (i) yes [1.485; 1.484 vs 1.602], (ii) no [-0.011]; SELECTED no, homology no |
| klein_bottle__seam_biased_w8__heldout0 | **SHAPE_NOT_HELD** | yes | – | s0 VALID, SHAPE_NOT_HELD, (i) no [1.122; 1.127 vs 0.962], (ii) yes [0.042]; SELECTED yes, homology no; s1 VALID, SHAPE_HELD, (i) yes [1.387; 1.394 vs 1.789], (ii) yes [0.060]; SELECTED yes, homology no; s2 VALID, SHAPE_NOT_HELD, (i) no [1.112; 1.114 vs 0.972], (ii) yes [0.051]; SELECTED yes, homology no |

### The two parts at levels 4, 2, 1 (pre-registered, descriptive; no label)

| cell | per seed |
|---|---|
| mobius__uniform__heldout2 | s0 VALID, no label, (i) no [1.515; 1.580 vs 1.953], (ii) no [-0.007]; SELECTED no, homology yes; s1 VALID, no label, (i) no [1.638; 1.707 vs 2.055], (ii) no [-0.023]; SELECTED no, homology yes; s2 VALID, no label, (i) no [1.557; 1.596 vs 2.174], (ii) no [-0.004]; SELECTED no, homology no |
| mobius__uniform__heldout1 | s0 VALID, no label, (i) no [1.114; 1.127 vs 1.059], (ii) yes [0.009]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.562; 1.609 vs 2.110], (ii) yes [0.017]; SELECTED no, homology yes; s2 VALID, no label, (i) yes [1.440; 1.444 vs 2.061], (ii) yes [0.022]; SELECTED no, homology no |
| mobius__seam_biased_w8__heldout4 | s0 VALID, no label, (i) no [1.521; 1.688 vs 1.797], (ii) no [-0.093]; SELECTED no, homology no; s1 VALID, no label, (i) yes [1.407; 1.428 vs 1.675], (ii) no [-0.061]; SELECTED no, homology yes; s2 VALID, no label, (i) yes [1.469; 1.487 vs 1.667], (ii) no [-0.132]; SELECTED no, homology no |
| mobius__seam_biased_w8__heldout2 | s0 VALID, no label, (i) no [1.124; 1.140 vs 1.061], (ii) yes [0.043]; SELECTED no, homology no; s1 VALID, no label, (i) yes [1.428; 1.494 vs 2.138], (ii) yes [0.057]; SELECTED no, homology yes; s2 VALID, no label, (i) yes [1.369; 1.416 vs 2.062], (ii) yes [0.043]; SELECTED no, homology no |
| mobius__seam_biased_w8__heldout1 | s0 VALID, no label, (i) no [1.114; 1.117 vs 1.012], (ii) yes [0.015]; SELECTED no, homology yes; s1 VALID, no label, (i) yes [1.383; 1.433 vs 2.121], (ii) yes [0.091]; SELECTED yes, homology yes; s2 VALID, no label, (i) yes [1.199; 1.211 vs 1.958], (ii) yes [0.064]; SELECTED yes, homology yes |
| klein_bottle__uniform__heldout4 | s0 VALID, no label, (i) no [1.754; 1.893 vs 1.949], (ii) no [-0.062]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.762; 1.784 vs 1.687], (ii) no [-0.081]; SELECTED no, homology no; s2 VALID, no label, (i) no [1.825; 1.862 vs 1.810], (ii) no [-0.092]; SELECTED no, homology no |
| klein_bottle__uniform__heldout2 | s0 VALID, no label, (i) no [1.127; 1.141 vs 0.935], (ii) no [-0.028]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.647; 1.697 vs 1.801], (ii) no [-0.056]; SELECTED no, homology no; s2 VALID, no label, (i) no [1.557; 1.579 vs 1.670], (ii) no [-0.040]; SELECTED no, homology no |
| klein_bottle__uniform__heldout1 | s0 VALID, no label, (i) no [1.148; 1.160 vs 0.986], (ii) no [-0.024]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.602; 1.624 vs 1.833], (ii) no [-0.028]; SELECTED no, homology no; s2 VALID, no label, (i) yes [1.447; 1.450 vs 1.510], (ii) no [-0.038]; SELECTED no, homology no |
| klein_bottle__seam_biased_w8__heldout4 | s0 VALID, no label, (i) no [1.631; 1.774 vs 1.925], (ii) no [-0.041]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.644; 1.621 vs 1.650], (ii) no [-0.053]; SELECTED no, homology no; s2 VALID, no label, (i) no [1.653; 1.668 vs 1.762], (ii) no [-0.065]; SELECTED no, homology no |
| klein_bottle__seam_biased_w8__heldout2 | s0 VALID, no label, (i) no [1.138; 1.162 vs 1.001], (ii) no [-0.002]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.532; 1.568 vs 1.854], (ii) no [-0.000]; SELECTED no, homology no; s2 VALID, no label, (i) yes [1.444; 1.494 vs 1.705], (ii) yes [0.008]; SELECTED no, homology no |
| klein_bottle__seam_biased_w8__heldout1 | s0 VALID, no label, (i) no [1.131; 1.144 vs 0.999], (ii) yes [0.023]; SELECTED no, homology no; s1 VALID, no label, (i) yes [1.479; 1.526 vs 1.904], (ii) yes [0.038]; SELECTED yes, homology no; s2 VALID, no label, (i) no [1.125; 1.127 vs 0.970], (ii) yes [0.022]; SELECTED no, homology no |
| mobius__uniform__heldout4 | s0 VALID, no label, (i) no [1.668; 1.842 vs 1.923], (ii) no [-0.085]; SELECTED no, homology no; s1 VALID, no label, (i) no [1.774; 1.807 vs 1.955], (ii) no [-0.088]; SELECTED no, homology yes; s2 VALID, no label, (i) no [1.653; 1.670 vs 2.039], (ii) no [-0.064]; SELECTED no, homology no |

## Side effects and training-walk statistics (pre-registered, descriptive)

Per seed: non-seam held-out edges INFERRED, own-board rho, accuracy on the training-distribution validation set (difference to the uniform cell of the same board and level in brackets); then the realised LR-seam share, the share of crossings that reverse the previous move, the edge-column visit share; for a level-2 cell whether its set is a mirror pair.

| cell | per seed |
|---|---|
| mobius__uniform__heldout2 | s0 4/4, rho 0.838, 1.000; share 0.053, reversing 0.283, edge columns 0.230; mirror pair no; s1 4/4, rho 0.853, 0.999; share 0.053, reversing 0.261, edge columns 0.243; mirror pair no; s2 2/4, rho 0.855, 0.999; share 0.053, reversing 0.306, edge columns 0.235; mirror pair no |
| mobius__uniform__heldout1 | s0 4/4, rho 0.709, 1.000; share 0.061, reversing 0.289, edge columns 0.236; s1 4/4, rho 0.870, 0.999; share 0.061, reversing 0.258, edge columns 0.249; s2 3/4, rho 0.868, 0.999; share 0.062, reversing 0.296, edge columns 0.241 |
| mobius__uniform__heldout0 | s0 4/4, rho 0.730, 1.000; share 0.069, reversing 0.288, edge columns 0.242; s1 4/4, rho 0.882, 0.999; share 0.069, reversing 0.267, edge columns 0.255; s2 2/4, rho 0.885, 0.999; share 0.070, reversing 0.290, edge columns 0.246 |
| mobius__seam_biased_w8__heldout4 | s0 4 [0]/4, rho 0.766 [-0.011], 1.000; share 0.087, reversing 0.301, edge columns 0.253; s1 4 [0]/4, rho 0.804 [0.001], 1.000; share 0.092, reversing 0.271, edge columns 0.271; s2 3 [0]/4, rho 0.758 [-0.047], 1.000; share 0.084, reversing 0.325, edge columns 0.257 |
| mobius__seam_biased_w8__heldout2 | s0 4 [0]/4, rho 0.701 [-0.136], 1.000 [0.000]; share 0.127, reversing 0.281, edge columns 0.282; mirror pair no; s1 4 [0]/4, rho 0.871 [0.018], 0.999 [-0.000]; share 0.131, reversing 0.261, edge columns 0.299; mirror pair no; s2 2 [0]/4, rho 0.860 [0.005], 0.999 [-0.000]; share 0.124, reversing 0.296, edge columns 0.285; mirror pair no |
| mobius__seam_biased_w8__heldout1 | s0 4 [0]/4, rho 0.666 [-0.043], 1.000 [-0.000]; share 0.144, reversing 0.287, edge columns 0.295; s1 4 [0]/4, rho 0.879 [0.009], 0.999 [0.000]; share 0.150, reversing 0.258, edge columns 0.312; s2 2 [-1]/4, rho 0.870 [0.002], 0.999 [0.000]; share 0.144, reversing 0.287, edge columns 0.300 |
| mobius__seam_biased_w8__heldout0 | s0 4 [0]/4, rho 0.695 [-0.034], 1.000 [-0.000]; share 0.160, reversing 0.286, edge columns 0.307; s1 4 [0]/4, rho 0.892 [0.011], 1.000 [0.000]; share 0.165, reversing 0.266, edge columns 0.324; s2 3 [1]/4, rho 0.698 [-0.188], 1.000 [0.001]; share 0.162, reversing 0.281, edge columns 0.312 |
| klein_bottle__uniform__heldout4 | s0 3/4, rho 0.882, 1.000; share 0.034, reversing 0.273, edge columns 0.228; s1 4/4, rho 0.876, 1.000; share 0.034, reversing 0.242, edge columns 0.237; s2 4/4, rho 0.848, 0.999; share 0.034, reversing 0.242, edge columns 0.238 |
| klein_bottle__uniform__heldout2 | s0 4/4, rho 0.697, 1.000; share 0.050, reversing 0.262, edge columns 0.239; mirror pair no; s1 4/4, rho 0.882, 0.999; share 0.049, reversing 0.241, edge columns 0.248; mirror pair no; s2 4/4, rho 0.876, 0.999; share 0.050, reversing 0.242, edge columns 0.249; mirror pair no |
| klein_bottle__uniform__heldout1 | s0 4/4, rho 0.791, 1.000; share 0.058, reversing 0.259, edge columns 0.244; s1 4/4, rho 0.898, 0.999; share 0.057, reversing 0.241, edge columns 0.253; s2 4/4, rho 0.886, 0.999; share 0.057, reversing 0.242, edge columns 0.255 |
| klein_bottle__uniform__heldout0 | s0 4/4, rho 0.782, 1.000; share 0.065, reversing 0.257, edge columns 0.250; s1 4/4, rho 0.902, 0.999; share 0.065, reversing 0.241, edge columns 0.259; s2 4/4, rho 0.894, 0.999; share 0.065, reversing 0.243, edge columns 0.260 |
| klein_bottle__seam_biased_w8__heldout4 | s0 4 [1]/4, rho 0.888 [0.006], 1.000 [0.000]; share 0.086, reversing 0.272, edge columns 0.264; s1 4 [0]/4, rho 0.882 [0.005], 1.000 [-0.000]; share 0.091, reversing 0.243, edge columns 0.278; s2 4 [0]/4, rho 0.860 [0.012], 0.999 [0.000]; share 0.091, reversing 0.242, edge columns 0.278 |
| klein_bottle__seam_biased_w8__heldout2 | s0 4 [0]/4, rho 0.786 [0.088], 1.000 [-0.000]; share 0.125, reversing 0.262, edge columns 0.292; mirror pair no; s1 4 [0]/4, rho 0.902 [0.020], 0.999 [-0.000]; share 0.129, reversing 0.242, edge columns 0.304; mirror pair no; s2 4 [0]/4, rho 0.896 [0.020], 0.999 [-0.000]; share 0.128, reversing 0.242, edge columns 0.304; mirror pair no |
| klein_bottle__seam_biased_w8__heldout1 | s0 4 [0]/4, rho 0.788 [-0.003], 1.000 [0.000]; share 0.143, reversing 0.259, edge columns 0.304; s1 4 [0]/4, rho 0.917 [0.019], 0.999 [-0.000]; share 0.146, reversing 0.242, edge columns 0.317; s2 4 [0]/4, rho 0.758 [-0.128], 1.000 [0.000]; share 0.146, reversing 0.242, edge columns 0.317 |
| klein_bottle__seam_biased_w8__heldout0 | s0 4 [0]/4, rho 0.773 [-0.008], 1.000 [0.000]; share 0.160, reversing 0.257, edge columns 0.316; s1 4 [0]/4, rho 0.919 [0.017], 0.999 [-0.000]; share 0.163, reversing 0.242, edge columns 0.328; s2 4 [0]/4, rho 0.757 [-0.137], 0.999 [0.001]; share 0.163, reversing 0.242, edge columns 0.328 |
| cylinder__seam_biased_w8__control | s0 4 [0]/4, rho 0.732 [-0.141], 1.000; share 0.089, reversing 0.286, edge columns 0.256; s1 4 [0]/4, rho 0.839 [-0.001], 1.000; share 0.088, reversing 0.292, edge columns 0.269; s2 4 [0]/4, rho 0.872 [0.005], 1.000; share 0.091, reversing 0.275, edge columns 0.271 |
| torus__seam_biased_w8__control | s0 4 [0]/4, rho 0.808 [-0.164], 1.000; share 0.127, reversing 0.248, edge columns 0.300; s1 4 [0]/4, rho 0.981 [-0.001], 1.000; share 0.110, reversing 0.242, edge columns 0.291; s2 4 [0]/4, rho 0.982 [-0.002], 1.000; share 0.129, reversing 0.242, edge columns 0.304 |
| mobius__uniform__heldout4 | s0 4/4, rho 0.777, –; share –, reversing –, edge columns –; s1 4/4, rho 0.803, –; share –, reversing –, edge columns –; s2 3/4, rho 0.805, –; share –, reversing –, edge columns – |
| cylinder__uniform__control | s0 4/4, rho 0.873, –; share –, reversing –, edge columns –; s1 4/4, rho 0.840, –; share –, reversing –, edge columns –; s2 4/4, rho 0.867, –; share –, reversing –, edge columns – |
| torus__uniform__control | s0 4/4, rho 0.972, –; share –, reversing –, edge columns –; s1 4/4, rho 0.982, –; share –, reversing –, edge columns –; s2 4/4, rho 0.984, –; share –, reversing –, edge columns – |

## Missing runs

none

Everything not listed in pre-registration 15, section 4 is exploratory and must be labelled so.
