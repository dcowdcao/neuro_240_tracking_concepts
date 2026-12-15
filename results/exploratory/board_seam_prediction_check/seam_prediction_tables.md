# Seam-prediction check: generated tables (EXPLORATORY; from seam_prediction_counts.json)

## final_move, seam_flip_relevant, step 20000

| model | walks | correct | straight_gluing | reference_square | trained_neighbour | other_square | not_a_square |
|---|---|---|---|---|---|---|---|
| mobius_seed0 | 512 | 0 | 0 | 97 | 0 | 415 | 0 |
| mobius_seed1 | 512 | 0 | 0 | 20 | 0 | 492 | 0 |
| mobius_seed2 | 512 | 0 | 3 | 36 | 0 | 473 | 0 |
| klein_bottle_seed0 | 256 | 0 | 0 | 10 | 1 | 245 | 0 |
| klein_bottle_seed1 | 384 | 0 | 2 | 6 | 0 | 376 | 0 |
| klein_bottle_seed2 | 256 | 0 | 52 | 23 | 0 | 181 | 0 |

## final_move, seam_flip_irrelevant, step 20000

| model | walks | correct | straight_gluing | reference_square | trained_neighbour | other_square | not_a_square |
|---|---|---|---|---|---|---|---|
| mobius_seed0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mobius_seed1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mobius_seed2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| klein_bottle_seed0 | 256 | 255 | 0 | 1 | 0 | 0 | 0 |
| klein_bottle_seed1 | 128 | 128 | 0 | 0 | 0 | 0 | 0 |
| klein_bottle_seed2 | 256 | 254 | 0 | 0 | 0 | 2 | 0 |

## final_move, non_seam, step 20000

| model | walks | correct | straight_gluing | reference_square | trained_neighbour | other_square | not_a_square |
|---|---|---|---|---|---|---|---|
| mobius_seed0 | 512 | 495 | 0 | 0 | 0 | 17 | 0 |
| mobius_seed1 | 512 | 510 | 0 | 0 | 0 | 2 | 0 |
| mobius_seed2 | 512 | 366 | 0 | 93 | 0 | 53 | 0 |
| klein_bottle_seed0 | 512 | 497 | 0 | 2 | 0 | 13 | 0 |
| klein_bottle_seed1 | 512 | 510 | 0 | 1 | 0 | 1 | 0 |
| klein_bottle_seed2 | 512 | 509 | 0 | 2 | 0 | 1 | 0 |

## mid_path, seam_flip_relevant, step 20000

| model | walks | correct | straight_gluing | reference_square | trained_neighbour | other_square | not_a_square |
|---|---|---|---|---|---|---|---|
| mobius_seed0 | 512 | 0 | 0 | 21 | 102 | 389 | 0 |
| mobius_seed1 | 512 | 0 | 2 | 3 | 221 | 286 | 0 |
| mobius_seed2 | 512 | 0 | 0 | 4 | 162 | 346 | 0 |
| klein_bottle_seed0 | 256 | 1 | 0 | 83 | 55 | 117 | 0 |
| klein_bottle_seed1 | 384 | 0 | 0 | 12 | 184 | 188 | 0 |
| klein_bottle_seed2 | 256 | 0 | 27 | 43 | 71 | 115 | 0 |

## mid_path, seam_flip_irrelevant, step 20000

| model | walks | correct | straight_gluing | reference_square | trained_neighbour | other_square | not_a_square |
|---|---|---|---|---|---|---|---|
| mobius_seed0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mobius_seed1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mobius_seed2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| klein_bottle_seed0 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |
| klein_bottle_seed1 | 128 | 128 | 0 | 0 | 0 | 0 | 0 |
| klein_bottle_seed2 | 256 | 256 | 0 | 0 | 0 | 0 | 0 |

## mid_path, non_seam, step 20000

| model | walks | correct | straight_gluing | reference_square | trained_neighbour | other_square | not_a_square |
|---|---|---|---|---|---|---|---|
| mobius_seed0 | 512 | 478 | 4 | 1 | 0 | 29 | 0 |
| mobius_seed1 | 512 | 508 | 0 | 0 | 1 | 3 | 0 |
| mobius_seed2 | 512 | 380 | 0 | 0 | 0 | 132 | 0 |
| klein_bottle_seed0 | 512 | 485 | 4 | 3 | 0 | 20 | 0 |
| klein_bottle_seed1 | 512 | 510 | 0 | 1 | 0 | 1 | 0 |
| klein_bottle_seed2 | 512 | 511 | 0 | 0 | 0 | 1 | 0 |

## Over training: final_move, seam_flip_relevant (correct / straight_gluing / other classes)

| model | step 500 | step 1000 | step 2000 | step 5000 | step 10000 | step 20000 |
|---|---|---|---|---|---|---|
| mobius_seed0 | 0 / 0 / 512 | 0 / 0 / 512 | 0 / 0 / 512 | 0 / 0 / 512 | 0 / 0 / 512 | 0 / 0 / 512 |
| mobius_seed1 | 0 / 49 / 463 | 0 / 70 / 442 | 0 / 47 / 465 | 0 / 37 / 475 | 0 / 51 / 461 | 0 / 0 / 512 |
| mobius_seed2 | 0 / 62 / 450 | 0 / 12 / 500 | 0 / 38 / 474 | 0 / 1 / 511 | 0 / 10 / 502 | 0 / 3 / 509 |
| klein_bottle_seed0 | 0 / 0 / 256 | 0 / 0 / 256 | 0 / 0 / 256 | 8 / 0 / 248 | 2 / 0 / 254 | 0 / 0 / 256 |
| klein_bottle_seed1 | 0 / 38 / 346 | 0 / 15 / 369 | 0 / 11 / 373 | 0 / 4 / 380 | 0 / 9 / 375 | 0 / 2 / 382 |
| klein_bottle_seed2 | 0 / 43 / 213 | 0 / 45 / 211 | 0 / 2 / 254 | 0 / 11 / 245 | 0 / 49 / 207 | 0 / 52 / 204 |

## final_move, seam_flip_relevant, step 20000: where the wrong square predictions land

| model | num wrong square predictions | distance to correct 1 | distance to correct 2 | distance to correct 3 | distance to correct 4 | distance to correct 5+ | same column as correct | same row as correct | row strictly between correct and straight rows |
|---|---|---|---|---|---|---|---|---|---|
| mobius_seed0 | 512 | 208 | 301 | 3 | 0 | 0 | 415 | 0 | 208 |
| mobius_seed1 | 512 | 75 | 434 | 3 | 0 | 0 | 489 | 0 | 226 |
| mobius_seed2 | 512 | 200 | 306 | 3 | 3 | 0 | 476 | 0 | 128 |
| klein_bottle_seed0 | 256 | 137 | 118 | 0 | 0 | 1 | 244 | 0 | 140 |
| klein_bottle_seed1 | 384 | 90 | 294 | 0 | 0 | 0 | 378 | 0 | 166 |
| klein_bottle_seed2 | 256 | 189 | 67 | 0 | 0 | 0 | 233 | 0 | 61 |

## mid_path, seam_flip_relevant, step 20000: where the wrong square predictions land

| model | num wrong square predictions | distance to correct 1 | distance to correct 2 | distance to correct 3 | distance to correct 4 | distance to correct 5+ | same column as correct | same row as correct | row strictly between correct and straight rows |
|---|---|---|---|---|---|---|---|---|---|
| mobius_seed0 | 512 | 125 | 315 | 69 | 3 | 0 | 448 | 0 | 245 |
| mobius_seed1 | 512 | 23 | 488 | 1 | 0 | 0 | 509 | 0 | 223 |
| mobius_seed2 | 512 | 89 | 328 | 22 | 73 | 0 | 493 | 0 | 172 |
| klein_bottle_seed0 | 255 | 160 | 89 | 6 | 0 | 0 | 249 | 0 | 135 |
| klein_bottle_seed1 | 384 | 41 | 341 | 2 | 0 | 0 | 382 | 0 | 153 |
| klein_bottle_seed2 | 256 | 147 | 109 | 0 | 0 | 0 | 256 | 0 | 43 |

## CPU re-evaluation vs the recorded (CUDA) accuracy, step 20000

| model | final-move CPU | final-move recorded | mid-path CPU | mid-path recorded |
|---|---|---|---|---|
| mobius_seed0 | 0.4834 | 0.4834 | 0.4668 | 0.4668 |
| mobius_seed1 | 0.4980 | 0.4980 | 0.4961 | 0.4961 |
| mobius_seed2 | 0.3574 | 0.3574 | 0.3711 | 0.3711 |
| klein_bottle_seed0 | 0.7344 | 0.7344 | 0.7246 | 0.7246 |
| klein_bottle_seed1 | 0.6230 | 0.6230 | 0.6230 | 0.6230 |
| klein_bottle_seed2 | 0.7451 | 0.7451 | 0.7490 | 0.7490 |
