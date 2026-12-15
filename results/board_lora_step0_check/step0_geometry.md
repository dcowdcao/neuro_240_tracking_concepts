# Pre-registration 10 step-0 check: base GPT-2 + freshly initialised square tokens (no fine-tuning)

Selection test of pre-registration 02 (1,000 node permutations and bootstrap resamples, alpha 0.01) at every residual site. Primary site of pre-registration 10: L7 (blocks.6.hook_resid_post).

## walk context (pre-reg 02/07 definition) (`square_walk_context`): own-board rho (SELECTED marked *) per site

| board | seed | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | selected sites | seam-selected sites |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | 0 | 0.01 | 0.02 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.01 | 0.03 | 0.06 | 0.16 | 0.15 | - | - |
| cylinder | 0 | 0.02 | 0.06 | 0.05 | 0.06 | 0.06 | 0.05 | 0.04 | 0.03 | 0.02 | 0.03 | 0.05 | 0.13 | 0.11 | - | - |
| mobius | 0 | 0.02 | 0.06 | 0.05 | 0.06 | 0.06 | 0.06 | 0.05 | 0.05 | 0.04 | 0.04 | 0.06 | 0.14 | 0.09 | - | - |
| torus | 0 | -0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.00 | 0.00 | 0.02 | 0.07 | 0.06 | - | - |
| klein_bottle | 0 | -0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.03 | 0.08 | 0.06 | - | - |

## location at direction positions (`location_direction_positions`): own-board rho (SELECTED marked *) per site

| board | seed | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | selected sites | seam-selected sites |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | 0 | 0.33* | 0.38* | 0.37* | 0.38 | 0.39* | 0.39* | 0.39 | 0.40 | 0.47* | 0.56* | 0.72* | 0.82* | 0.88* | L0_embed, L1, L2, L4, L5, L8, L9, L10, L11, L12 | - |
| cylinder | 0 | 0.22 | 0.33 | 0.33 | 0.34 | 0.35 | 0.34 | 0.36 | 0.38 | 0.44 | 0.51 | 0.71 | 0.81* | 0.85* | L11, L12 | L9, L10, L11, L12 |
| mobius | 0 | 0.19 | 0.31 | 0.30 | 0.31 | 0.31 | 0.31 | 0.33 | 0.34 | 0.40 | 0.46 | 0.64 | 0.74 | 0.77 | - | - |
| torus | 0 | 0.06 | 0.21 | 0.21 | 0.21 | 0.21 | 0.19 | 0.21 | 0.22 | 0.28 | 0.36 | 0.60 | 0.71 | 0.73 | - | L10, L11, L12 |
| klein_bottle | 0 | 0.03 | 0.21 | 0.20 | 0.20 | 0.20 | 0.18 | 0.19 | 0.20 | 0.27 | 0.34 | 0.58 | 0.69 | 0.71 | - | - |

## isolated context (no other square) (`square_isolated_context`): own-board rho (SELECTED marked *) per site

| board | seed | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 | selected sites | seam-selected sites |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid | 0 | 0.01 | 0.01 | -0.02 | -0.01 | -0.01 | -0.02 | -0.02 | -0.02 | -0.01 | -0.01 | -0.00 | -0.03 | -0.03 | - | - |
| cylinder | 0 | 0.02 | 0.05 | 0.04 | 0.05 | 0.05 | 0.04 | 0.04 | 0.03 | 0.02 | 0.02 | 0.03 | -0.00 | -0.01 | - | - |
| mobius | 0 | 0.02 | 0.05 | 0.05 | 0.06 | 0.06 | 0.05 | 0.05 | 0.04 | 0.03 | 0.03 | 0.03 | 0.00 | -0.01 | - | - |
| torus | 0 | -0.00 | 0.00 | 0.00 | -0.00 | 0.00 | -0.00 | 0.00 | -0.00 | -0.00 | -0.00 | 0.00 | -0.00 | -0.00 | - | - |
| klein_bottle | 0 | -0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | -0.00 | -0.00 | - | - |

