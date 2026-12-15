# board_distance_supervision_8x8: pre-registered outcomes (pre-registration 14, final checkpoint)

- Runs present: 54 of 54; by stage: stage_1_uniform_boards 30/30, stage_2_curved_boards 24/24
- Walks-only (A0) models found: 15 of 15
- Provenance problems: ['runs from different commits']
- A cell is one (board, arm) with 3 seeds. NOT_YET_RUN = no run of the cell is present. A cell with missing runs is aggregated by R0 with the missing seeds carrying no label, and is marked incomplete.

## RV. Validity (pre-registered, primary)

Label counts: {'VALID': 54}

| run | label | walk accuracy | within-one-bin, ordinary held-out | within-one-bin, trained pairs | exact-bin, ordinary held-out (secondary) |
|---|---|---|---|---|---|
| flat_grid__uniform__leak_free__seed0 | VALID | 1.000 | 0.995 | 1.000 | 0.995 |
| flat_grid__uniform__all_pairs__seed0 | VALID | 1.000 | 0.987 | 1.000 | 0.987 |
| cylinder__uniform__leak_free__seed0 | VALID | 1.000 | 0.995 | 1.000 | 0.995 |
| cylinder__uniform__all_pairs__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__uniform__leak_free__seed0 | VALID | 1.000 | 0.976 | 1.000 | 0.976 |
| mobius__uniform__all_pairs__seed0 | VALID | 1.000 | 0.997 | 1.000 | 0.997 |
| torus__uniform__leak_free__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__uniform__all_pairs__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| klein_bottle__uniform__leak_free__seed0 | VALID | 0.999 | 0.990 | 1.000 | 0.990 |
| klein_bottle__uniform__all_pairs__seed0 | VALID | 0.999 | 0.997 | 1.000 | 0.997 |
| flat_grid__uniform__leak_free__seed1 | VALID | 1.000 | 0.989 | 1.000 | 0.989 |
| flat_grid__uniform__all_pairs__seed1 | VALID | 1.000 | 0.989 | 1.000 | 0.989 |
| cylinder__uniform__leak_free__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| cylinder__uniform__all_pairs__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__uniform__leak_free__seed1 | VALID | 1.000 | 0.995 | 1.000 | 0.995 |
| mobius__uniform__all_pairs__seed1 | VALID | 1.000 | 0.981 | 1.000 | 0.981 |
| torus__uniform__leak_free__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__uniform__all_pairs__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| klein_bottle__uniform__leak_free__seed1 | VALID | 1.000 | 0.987 | 1.000 | 0.987 |
| klein_bottle__uniform__all_pairs__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| flat_grid__uniform__leak_free__seed2 | VALID | 1.000 | 0.995 | 1.000 | 0.995 |
| flat_grid__uniform__all_pairs__seed2 | VALID | 1.000 | 0.987 | 1.000 | 0.987 |
| cylinder__uniform__leak_free__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| cylinder__uniform__all_pairs__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__uniform__leak_free__seed2 | VALID | 0.999 | 1.000 | 1.000 | 1.000 |
| mobius__uniform__all_pairs__seed2 | VALID | 1.000 | 0.989 | 1.000 | 0.989 |
| torus__uniform__leak_free__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__uniform__all_pairs__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| klein_bottle__uniform__leak_free__seed2 | VALID | 0.999 | 1.000 | 1.000 | 1.000 |
| klein_bottle__uniform__all_pairs__seed2 | VALID | 0.999 | 0.997 | 1.000 | 0.997 |
| cylinder__curved__leak_free__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| cylinder__curved__all_pairs__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__curved__leak_free__seed0 | VALID | 1.000 | 1.000 | 1.000 | 0.983 |
| mobius__curved__all_pairs__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__curved__leak_free__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__curved__all_pairs__seed0 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| klein_bottle__curved__leak_free__seed0 | VALID | 0.999 | 1.000 | 1.000 | 0.991 |
| klein_bottle__curved__all_pairs__seed0 | VALID | 0.999 | 1.000 | 1.000 | 1.000 |
| cylinder__curved__leak_free__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| cylinder__curved__all_pairs__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__curved__leak_free__seed1 | VALID | 1.000 | 0.997 | 1.000 | 0.987 |
| mobius__curved__all_pairs__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__curved__leak_free__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__curved__all_pairs__seed1 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| klein_bottle__curved__leak_free__seed1 | VALID | 1.000 | 0.970 | 1.000 | 0.926 |
| klein_bottle__curved__all_pairs__seed1 | VALID | 0.999 | 1.000 | 1.000 | 1.000 |
| cylinder__curved__leak_free__seed2 | VALID | 1.000 | 0.994 | 1.000 | 0.994 |
| cylinder__curved__all_pairs__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__curved__leak_free__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| mobius__curved__all_pairs__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__curved__leak_free__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| torus__curved__all_pairs__seed2 | VALID | 1.000 | 1.000 | 1.000 | 1.000 |
| klein_bottle__curved__leak_free__seed2 | VALID | 0.999 | 0.991 | 1.000 | 0.985 |
| klein_bottle__curved__all_pairs__seed2 | VALID | 0.998 | 1.000 | 1.000 | 1.000 |

## Q1. Distance supervision on boards that already form a map

Pairs present: 9 of 9

- All pairs (pre-registered, primary): **no consistent paired change** (n = 9, +5 / -4 / =0, p = 1.000; mean difference -0.007, secondary)
- Pairs whose A1 model is VALID (pre-registered, secondary): **no consistent paired change** (n = 9, +5 / -4 / =0, p = 1.000; mean difference -0.007, secondary)
- Stated in advance: A0 own-board rho is near ceiling (flat_grid 0.90-0.93, cylinder 0.84-0.87, torus 0.97-0.98); the test needs 8 of 9 differences of one sign.

## Q2. Holding the twisted boards with all distances given (arm A2; pre-registered, primary)

| board | cell outcome | complete | per seed: validity, outcome, mean ratio_true, criterion (ii), LR seam edges inferred | margin criterion (secondary) |
|---|---|---|---|---|
| mobius__uniform | **GEOMETRY_ONLY** | yes | s0 VALID, GEOMETRY_ONLY, 1.441, yes, 0/4; s1 VALID, GEOMETRY_ONLY, 1.252, yes, 0/4; s2 VALID, GEOMETRY_ONLY, 1.476, yes, 0/4 | s0 no (0.021); s1 no (-0.002); s2 yes (0.043) |
| klein_bottle__uniform | **GEOMETRY_ONLY** | yes | s0 VALID, GEOMETRY_ONLY, 1.384, yes, 0/2; s1 VALID, NOT_HELD, 1.523, yes, 0/3; s2 VALID, GEOMETRY_ONLY, 1.397, yes, 0/2 | s0 no (0.005); s1 no (0.001); s2 no (-0.007) |
| mobius__curved | **NOT_HELD** | yes | s0 VALID, NOT_HELD, 1.670, no, 0/4; s1 VALID, NOT_HELD, 1.593, yes, 0/4; s2 VALID, NOT_HELD, 1.527, no, 0/4 | s0 no (-0.054); s1 no (-0.056); s2 no (-0.033) |
| klein_bottle__curved | **NOT_HELD** | yes | s0 VALID, GEOMETRY_ONLY, 1.486, yes, 0/2; s1 VALID, NOT_HELD, 1.558, no, 0/3; s2 VALID, NOT_HELD, 1.439, no, 0/2 | s0 no (-0.011); s1 no (-0.026); s2 no (-0.012) |

## Q3. Which distance for held-out-dependent pairs, without leakage (arm A1; pre-registered, primary)

Per seed: validity, label (denominator, AMBIGUOUS), and the mean signed bin error on ordinary held-out pairs (secondary).

| board | LR-seam cell label | non-seam cell label | complete | per seed |
|---|---|---|---|---|
| flat_grid__uniform | – | **TRUE** | yes | s0 VALID: non_seam TRUE (228, 0); signed error -0.011; s1 VALID: non_seam TRUE (248, 0); signed error -0.032; s2 VALID: non_seam TRUE (242, 0); signed error 0.011 |
| cylinder__uniform | **TRUE** | **TRUE** | yes | s0 VALID: lr_seam TRUE (48, 0), non_seam TRUE (86, 0); signed error -0.010; s1 VALID: lr_seam TRUE (96, 0), non_seam TRUE (80, 0); signed error 0.000; s2 VALID: lr_seam TRUE (72, 0), non_seam TRUE (66, 0); signed error 0.000 |
| mobius__uniform | **OTHER** | **TOO_FEW_PAIRS** | yes | s0 VALID: lr_seam OTHER (140, 0), non_seam TOO_FEW_PAIRS (14, 0); signed error -0.005; s1 VALID: lr_seam TRUE (104, 0), non_seam TOO_FEW_PAIRS (6, 0); signed error 0.000; s2 VALID: lr_seam OTHER (146, 0), non_seam OTHER (36, 0); signed error 0.000 |
| torus__uniform | **TRUE** | **TRUE** | yes | s0 VALID: lr_seam TRUE (48, 0), non_seam TRUE (48, 0); signed error 0.000; s1 VALID: lr_seam TRUE (48, 0), non_seam TRUE (52, 0); signed error 0.000; s2 VALID: lr_seam TRUE (24, 0), non_seam TRUE (42, 0); signed error 0.000 |
| klein_bottle__uniform | **TRUE** | **TOO_FEW_PAIRS** | yes | s0 VALID: lr_seam OTHER (40, 0), non_seam TOO_FEW_PAIRS (16, 0); signed error 0.021; s1 VALID: lr_seam TRUE (52, 0), non_seam TOO_FEW_PAIRS (2, 0); signed error 0.026; s2 VALID: lr_seam TRUE (30, 0), non_seam TOO_FEW_PAIRS (6, 0); signed error 0.000 |
| cylinder__curved | **TRUE** | **TRUE** | yes | s0 VALID: lr_seam TRUE (94, 0), non_seam TRUE (210, 0); signed error 0.000; s1 VALID: lr_seam TRUE (34, 0), non_seam TRUE (144, 0); signed error 0.000; s2 VALID: lr_seam TRUE (84, 0), non_seam TRUE (132, 0); signed error -0.013 |
| mobius__curved | **SEEDS_DISAGREE** | **MIXED** | yes | s0 VALID: lr_seam TRUE (79, 7), non_seam MIXED (28, 0); signed error 0.003; s1 VALID: lr_seam DETOUR (74, 2), non_seam TOO_FEW_PAIRS (0, 0); signed error -0.003; s2 VALID: lr_seam MIXED (32, 0), non_seam MIXED (78, 2); signed error 0.000 |
| torus__curved | **TRUE** | **TRUE** | yes | s0 VALID: lr_seam TRUE (130, 0), non_seam TRUE (50, 0); signed error 0.000; s1 VALID: lr_seam TRUE (44, 0), non_seam TRUE (180, 0); signed error 0.000; s2 VALID: lr_seam TOO_FEW_PAIRS (16, 0), non_seam TRUE (136, 0); signed error 0.000 |
| klein_bottle__curved | **SEEDS_DISAGREE** | **TOO_FEW_PAIRS** | yes | s0 VALID: lr_seam TRUE (20, 0), non_seam TOO_FEW_PAIRS (6, 0); signed error -0.003; s1 VALID: lr_seam MIXED (20, 0), non_seam TOO_FEW_PAIRS (6, 0); signed error -0.091; s2 VALID: lr_seam TOO_FEW_PAIRS (10, 0), non_seam TOO_FEW_PAIRS (2, 0); signed error -0.018 |

## Q4. The metric on curved boards (pre-registered, primary)

Per seed: validity, label, paired rho; then secondary: row-permutation p (not calibrated on the null, not a significance test) and RSA(curved) - RSA(uniform); then descriptive: the old single-model rho.

| board, arm | cell label | complete | per seed |
|---|---|---|---|
| cylinder__curved__leak_free | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, 0.113; p 0.356, 0.105; old 0.660; s1 VALID, METRIC_NOT_CARRIED, -0.075; p 0.631, 0.075; old 0.399; s2 VALID, METRIC_NOT_CARRIED, -0.470; p 0.989, 0.049; old -0.332 |
| cylinder__curved__all_pairs | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, -0.140; p 0.705, 0.078; old 0.342; s1 VALID, METRIC_NOT_CARRIED, 0.059; p 0.371, 0.078; old 0.429; s2 VALID, METRIC_NOT_CARRIED, -0.210; p 0.860, 0.070; old 0.192 |
| mobius__curved__leak_free | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, -0.472; p 0.979, -0.055; old -0.018; s1 VALID, METRIC_NOT_CARRIED, 0.154; p 0.199, -0.066; old 0.506; s2 VALID, METRIC_NOT_CARRIED, -0.635; p 0.992, -0.037; old 0.207 |
| mobius__curved__all_pairs | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, -0.147; p 0.707, -0.015; old -0.027; s1 VALID, METRIC_NOT_CARRIED, -0.491; p 0.984, -0.038; old 0.153; s2 VALID, METRIC_NOT_CARRIED, -0.448; p 0.904, 0.010; old 0.166 |
| torus__curved__leak_free | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, 0.182; p 0.046, -0.204; old 0.187; s1 VALID, METRIC_NOT_CARRIED, 0.241; p 0.160, -0.193; old -0.059; s2 VALID, METRIC_NOT_CARRIED, 0.287; p 0.028, -0.184; old 0.254 |
| torus__curved__all_pairs | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, -0.109; p 0.740, -0.161; old -0.033; s1 VALID, METRIC_NOT_CARRIED, -0.498; p 1.000, -0.209; old -0.315; s2 VALID, METRIC_NOT_CARRIED, 0.045; p 0.356, -0.166; old 0.052 |
| klein_bottle__curved__leak_free | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, -0.098; p 0.672, -0.142; old -0.008; s1 VALID, METRIC_NOT_CARRIED, 0.065; p 0.256, -0.139; old 0.338; s2 VALID, METRIC_NOT_CARRIED, -0.429; p 0.981, -0.154; old -0.145 |
| klein_bottle__curved__all_pairs | **METRIC_NOT_CARRIED** | yes | s0 VALID, METRIC_NOT_CARRIED, 0.112; p 0.227, -0.147; old 0.145; s1 VALID, METRIC_NOT_CARRIED, 0.023; p 0.421, -0.144; old 0.176; s2 VALID, METRIC_NOT_CARRIED, -0.039; p 0.644, -0.114; old 0.093 |

Descriptive, walks-only (A0) models, old single-model statistic against the topology's curved lengths: cylinder__seed0 0.682, cylinder__seed1 0.811, cylinder__seed2 0.617, mobius__seed0 0.283, mobius__seed1 0.373, mobius__seed2 0.503, torus__seed0 0.190, torus__seed1 0.214, torus__seed2 0.131, klein_bottle__seed0 0.002, klein_bottle__seed1 0.496, klein_bottle__seed2 0.134

## Q5. Orientability x curvature (pre-registered, descriptive; no outcome label)

| board | arm | per seed: validity, SEAM_CLOSED, LR_SEAM_MOVES_INFERRED, mean ratio_true |
|---|---|---|
| cylinder, uniform | A0 | s0 VALID, yes, yes, 1.205; s1 VALID, yes, yes, 1.173; s2 VALID, yes, yes, 1.275 |
| cylinder, uniform | A1 | s0 VALID, yes, yes, 1.125; s1 VALID, yes, yes, 1.103; s2 VALID, yes, yes, 1.139 |
| cylinder, uniform | A2 | s0 VALID, yes, yes, 1.133; s1 VALID, yes, yes, 1.086; s2 VALID, yes, yes, 1.139 |
| mobius, uniform | A0 | s0 VALID, no, no, 2.121; s1 VALID, no, no, 2.098; s2 VALID, no, no, 2.087 |
| mobius, uniform | A1 | s0 VALID, yes, no, 1.426; s1 VALID, no, no, 1.610; s2 VALID, no, no, 1.605 |
| mobius, uniform | A2 | s0 VALID, yes, no, 1.441; s1 VALID, yes, no, 1.252; s2 VALID, yes, no, 1.476 |
| torus, uniform | A0 | s0 VALID, yes, yes, 1.154; s1 VALID, yes, yes, 1.173; s2 VALID, yes, yes, 1.021 |
| torus, uniform | A1 | s0 VALID, yes, yes, 1.081; s1 VALID, yes, yes, 1.096; s2 VALID, yes, yes, 1.042 |
| torus, uniform | A2 | s0 VALID, yes, yes, 1.067; s1 VALID, no, yes, 1.010; s2 VALID, yes, yes, 1.011 |
| klein_bottle, uniform | A0 | s0 VALID, no, no, 1.780; s1 VALID, no, no, 2.053; s2 VALID, no, no, 1.962 |
| klein_bottle, uniform | A1 | s0 VALID, yes, no, 1.442; s1 VALID, no, no, 1.586; s2 VALID, yes, no, 1.347 |
| klein_bottle, uniform | A2 | s0 VALID, yes, no, 1.384; s1 VALID, no, no, 1.523; s2 VALID, yes, no, 1.397 |
| cylinder, curved | A1 | s0 VALID, yes, yes, 1.123; s1 VALID, yes, yes, 1.154; s2 VALID, yes, yes, 1.171 |
| cylinder, curved | A2 | s0 VALID, yes, yes, 1.128; s1 VALID, yes, yes, 1.166; s2 VALID, yes, yes, 1.176 |
| mobius, curved | A1 | s0 VALID, no, no, 1.523; s1 VALID, no, no, 1.608; s2 VALID, no, no, 1.558 |
| mobius, curved | A2 | s0 VALID, no, no, 1.670; s1 VALID, no, no, 1.593; s2 VALID, no, no, 1.527 |
| torus, curved | A1 | s0 VALID, yes, yes, 1.161; s1 VALID, yes, yes, 1.042; s2 VALID, yes, yes, 1.057 |
| torus, curved | A2 | s0 VALID, yes, yes, 1.062; s1 VALID, yes, yes, 1.037; s2 VALID, yes, yes, 1.058 |
| klein_bottle, curved | A1 | s0 VALID, yes, no, 1.472; s1 VALID, no, no, 1.331; s2 VALID, no, no, 1.369 |
| klein_bottle, curved | A2 | s0 VALID, yes, no, 1.486; s1 VALID, no, no, 1.558; s2 VALID, no, no, 1.439 |

## Missing runs

none
