# Map-forcing pilot: generated tables (EXPLORATORY; numbers from pilot_metrics.json)

## Headline (final checkpoint; emb = pre-registered primary site blocks.0.hook_resid_pre)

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

## Behaviour (final checkpoint)

| run | topology | p | layers | steps | train min | seen acc all | seen k=1 | seen k>=2 | held-out final-move acc | final-move k=1 / k>=2 | final-move INFERRED | mid-path acc | mid-path INFERRED |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_p1_layers2_step0 | flat_grid | 1.00 | 2 | 0 | - | 0.014 | - | - | 0.033 | - / - | 0/8 non-seam | - | - |
| dense_p1_layers2_step10000 | flat_grid | 1.00 | 2 | 10000 | - | 1.000 | - | - | 0.125 | - / - | 2/8 non-seam | - | - |
| dense_p1_layers2_step20000 | flat_grid | 1.00 | 2 | 20000 | - | 1.000 | - | - | 0.125 | - / - | 2/8 non-seam | - | - |
| p025_layers2 | flat_grid | 0.25 | 2 | 10000 | 10.6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 8/8 non-seam | 1.000 | 8/8 non-seam |
| p025_layers4 | flat_grid | 0.25 | 4 | 10000 | 20.1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 8/8 non-seam | 1.000 | 8/8 non-seam |
| p050_layers2 | flat_grid | 0.50 | 2 | 10000 | 11.2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 8/8 non-seam | 1.000 | 8/8 non-seam |
| dense_p1_layers2_step0 | torus | 1.00 | 2 | 0 | - | 0.014 | - | - | 0.007 | - / - | 0/4 non-seam, 0/4 seam | - | - |
| dense_p1_layers2_step10000 | torus | 1.00 | 2 | 10000 | - | 1.000 | - | - | 0.000 | - / - | 0/4 non-seam, 0/4 seam | - | - |
| dense_p1_layers2_step20000 | torus | 1.00 | 2 | 20000 | - | 1.000 | - | - | 0.000 | - / - | 0/4 non-seam, 0/4 seam | - | - |
| p025_layers2 | torus | 0.25 | 2 | 10000 | 11.7 | 0.999 | 1.000 | 0.999 | 0.991 | 1.000 / 0.988 | 4/4 non-seam, 4/4 seam | 0.995 | 4/4 non-seam, 4/4 seam |
| p025_layers4 | torus | 0.25 | 4 | 10000 | 18.9 | 0.999 | 1.000 | 0.999 | 0.997 | 1.000 / 0.996 | 4/4 non-seam, 4/4 seam | 0.997 | 4/4 non-seam, 4/4 seam |
| p050_layers2 | torus | 0.50 | 2 | 10000 | 11.4 | 1.000 | 1.000 | 0.999 | 0.995 | 0.998 / 0.992 | 4/4 non-seam, 4/4 seam | 0.999 | 4/4 non-seam, 4/4 seam |

## Square-token geometry (emb = blocks.0.hook_resid_pre = pre-registered primary site)

Final checkpoint of each run, then each pilot run at step 0 (untrained: the context-mixing baseline).

| run | topology | site | rho own | margin (vs) | SELECTED | seam SELECTED | nbr recall (chance) | mean abs cos | PR | Dirichlet | coord probe R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_p1_layers2_step0 | flat_grid | emb | 0.01 | -0.012 (cylinder) | no | - | 0.07 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| dense_p1_layers2_step0 | flat_grid | L1 | 0.46 | 0.070 (cylinder) | yes | - | 0.32 (0.06) | 0.15 | 20.4 | 0.78 | 0.79 |
| dense_p1_layers2_step0 | flat_grid | L2 | 0.48 | 0.054 (cylinder) | no | - | 0.34 (0.06) | 0.16 | 17.3 | 0.74 | 0.77 |
| dense_p1_layers2_step10000 | flat_grid | emb | 0.46 | 0.073 (cylinder) | yes | - | 0.06 (0.06) | 0.08 | 39.0 | 0.94 | 0.91 |
| dense_p1_layers2_step10000 | flat_grid | L1 | 0.90 | 0.159 (cylinder) | yes | - | 0.49 (0.06) | 0.37 | 4.6 | 0.31 | 0.97 |
| dense_p1_layers2_step10000 | flat_grid | L2 | 0.60 | 0.116 (cylinder) | yes | - | 0.40 (0.06) | 0.38 | 3.2 | 0.45 | 0.93 |
| dense_p1_layers2_step20000 | flat_grid | emb | 0.49 | 0.072 (cylinder) | yes | - | 0.06 (0.06) | 0.08 | 38.7 | 0.94 | 0.93 |
| dense_p1_layers2_step20000 | flat_grid | L1 | 0.86 | 0.162 (cylinder) | yes | - | 0.39 (0.06) | 0.32 | 5.9 | 0.42 | 0.95 |
| dense_p1_layers2_step20000 | flat_grid | L2 | 0.50 | 0.105 (cylinder) | yes | - | 0.26 (0.06) | 0.46 | 2.1 | 0.48 | 0.93 |
| p025_layers2 | flat_grid | emb | 0.87 | 0.158 (cylinder) | yes | - | 0.48 (0.06) | 0.26 | 9.0 | 0.57 | 0.99 |
| p025_layers2 | flat_grid | L1 | 0.95 | 0.210 (cylinder) | yes | - | 0.82 (0.06) | 0.49 | 2.9 | 0.10 | 1.00 |
| p025_layers2 | flat_grid | L2 | 0.94 | 0.225 (cylinder) | yes | - | 0.86 (0.06) | 0.49 | 2.8 | 0.09 | 1.00 |
| p025_layers4 | flat_grid | emb | 0.82 | 0.118 (cylinder) | yes | - | 0.48 (0.06) | 0.25 | 10.2 | 0.58 | 0.98 |
| p025_layers4 | flat_grid | L1 | 0.89 | 0.143 (cylinder) | yes | - | 0.74 (0.06) | 0.46 | 3.2 | 0.12 | 0.99 |
| p025_layers4 | flat_grid | L2 | 0.93 | 0.190 (cylinder) | yes | - | 0.84 (0.06) | 0.46 | 3.1 | 0.09 | 1.00 |
| p025_layers4 | flat_grid | L3 | 0.84 | 0.136 (cylinder) | yes | - | 0.82 (0.06) | 0.38 | 4.3 | 0.13 | 0.99 |
| p025_layers4 | flat_grid | L4 | 0.83 | 0.108 (cylinder) | yes | - | 0.77 (0.06) | 0.36 | 5.0 | 0.19 | 0.98 |
| p050_layers2 | flat_grid | emb | 0.89 | 0.173 (cylinder) | yes | - | 0.45 (0.06) | 0.23 | 10.4 | 0.61 | 0.99 |
| p050_layers2 | flat_grid | L1 | 0.88 | 0.166 (cylinder) | yes | - | 0.88 (0.06) | 0.43 | 3.7 | 0.10 | 0.99 |
| p050_layers2 | flat_grid | L2 | 0.86 | 0.166 (cylinder) | yes | - | 0.80 (0.06) | 0.43 | 3.5 | 0.11 | 0.97 |
| dense_p1_layers2_step0 | torus | emb | -0.01 | -0.029 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 42.1 | 1.00 | 0.07 |
| dense_p1_layers2_step0 | torus | L1 | 0.18 | -0.004 (cylinder) | no | no | 0.16 (0.06) | 0.13 | 24.1 | 0.88 | 0.34 |
| dense_p1_layers2_step0 | torus | L2 | 0.19 | 0.030 (cylinder) | no | no | 0.20 (0.06) | 0.14 | 22.0 | 0.86 | 0.33 |
| dense_p1_layers2_step10000 | torus | emb | 0.18 | -0.006 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 44.3 | 0.98 | 0.21 |
| dense_p1_layers2_step10000 | torus | L1 | 0.42 | 0.014 (cylinder) | no | yes | 0.23 (0.06) | 0.14 | 21.2 | 0.80 | 0.66 |
| dense_p1_layers2_step10000 | torus | L2 | 0.27 | 0.013 (cylinder) | no | no | 0.18 (0.06) | 0.17 | 13.7 | 0.83 | 0.52 |
| dense_p1_layers2_step20000 | torus | emb | 0.19 | 0.006 (cylinder) | no | no | 0.04 (0.06) | 0.06 | 45.1 | 0.98 | 0.22 |
| dense_p1_layers2_step20000 | torus | L1 | 0.34 | 0.018 (cylinder) | no | yes | 0.17 (0.06) | 0.13 | 24.3 | 0.85 | 0.59 |
| dense_p1_layers2_step20000 | torus | L2 | 0.18 | 0.023 (klein_bottle) | no | no | 0.13 (0.06) | 0.23 | 8.2 | 0.87 | 0.44 |
| p025_layers2 | torus | emb | 0.98 | 0.128 (klein_bottle) | yes | yes | 0.95 (0.06) | 0.30 | 6.8 | 0.35 | 1.00 |
| p025_layers2 | torus | L1 | 0.39 | 0.014 (klein_bottle) | no | no | 0.39 (0.06) | 0.60 | 1.3 | 0.28 | 0.98 |
| p025_layers2 | torus | L2 | 0.77 | 0.071 (klein_bottle) | yes | yes | 0.66 (0.06) | 0.42 | 3.4 | 0.22 | 0.96 |
| p025_layers4 | torus | emb | 0.98 | 0.128 (klein_bottle) | yes | yes | 0.96 (0.06) | 0.29 | 7.1 | 0.37 | 1.00 |
| p025_layers4 | torus | L1 | 0.95 | 0.134 (klein_bottle) | yes | yes | 0.94 (0.06) | 0.39 | 4.3 | 0.19 | 0.99 |
| p025_layers4 | torus | L2 | 0.96 | 0.142 (klein_bottle) | yes | yes | 0.95 (0.06) | 0.38 | 4.2 | 0.18 | 1.00 |
| p025_layers4 | torus | L3 | 0.95 | 0.132 (cylinder) | yes | yes | 0.96 (0.06) | 0.37 | 4.4 | 0.17 | 0.99 |
| p025_layers4 | torus | L4 | 0.57 | -0.005 (flat_grid) | no | no | 0.84 (0.06) | 0.27 | 7.5 | 0.31 | 0.82 |
| p050_layers2 | torus | emb | 0.97 | 0.131 (klein_bottle) | yes | yes | 0.73 (0.06) | 0.28 | 7.3 | 0.41 | 1.00 |
| p050_layers2 | torus | L1 | 0.90 | 0.114 (klein_bottle) | yes | yes | 0.75 (0.06) | 0.36 | 4.9 | 0.26 | 0.99 |
| p050_layers2 | torus | L2 | 0.69 | 0.092 (cylinder) | yes | yes | 0.85 (0.06) | 0.26 | 8.3 | 0.31 | 0.91 |
| p025_layers2 @ step 0 | flat_grid | emb | 0.01 | -0.013 (cylinder) | no | - | 0.05 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| p025_layers2 @ step 0 | flat_grid | L1 | 0.26 | 0.031 (cylinder) | no | - | 0.16 (0.06) | 0.14 | 22.0 | 0.87 | 0.50 |
| p025_layers2 @ step 0 | flat_grid | L2 | 0.24 | 0.011 (cylinder) | no | - | 0.21 (0.06) | 0.15 | 19.8 | 0.84 | 0.56 |
| p025_layers4 @ step 0 | flat_grid | emb | 0.01 | -0.013 (cylinder) | no | - | 0.05 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| p025_layers4 @ step 0 | flat_grid | L1 | 0.26 | 0.031 (cylinder) | no | - | 0.16 (0.06) | 0.14 | 22.0 | 0.87 | 0.50 |
| p025_layers4 @ step 0 | flat_grid | L2 | 0.24 | 0.011 (cylinder) | no | - | 0.21 (0.06) | 0.15 | 19.8 | 0.84 | 0.56 |
| p025_layers4 @ step 0 | flat_grid | L3 | 0.31 | 0.018 (cylinder) | no | - | 0.19 (0.06) | 0.16 | 18.1 | 0.83 | 0.60 |
| p025_layers4 @ step 0 | flat_grid | L4 | 0.36 | 0.048 (cylinder) | no | - | 0.23 (0.06) | 0.16 | 17.5 | 0.81 | 0.66 |
| p050_layers2 @ step 0 | flat_grid | emb | 0.01 | -0.012 (cylinder) | no | - | 0.06 (0.06) | 0.07 | 42.0 | 0.99 | 0.08 |
| p050_layers2 @ step 0 | flat_grid | L1 | 0.34 | 0.047 (cylinder) | no | - | 0.22 (0.06) | 0.14 | 21.4 | 0.83 | 0.64 |
| p050_layers2 @ step 0 | flat_grid | L2 | 0.34 | 0.033 (cylinder) | no | - | 0.27 (0.06) | 0.15 | 18.9 | 0.80 | 0.66 |
| p025_layers2 @ step 0 | torus | emb | -0.01 | -0.035 (cylinder) | no | no | 0.07 (0.06) | 0.07 | 42.0 | 1.00 | 0.07 |
| p025_layers2 @ step 0 | torus | L1 | 0.09 | -0.006 (cylinder) | no | no | 0.09 (0.06) | 0.13 | 23.0 | 0.93 | 0.19 |
| p025_layers2 @ step 0 | torus | L2 | 0.09 | 0.015 (klein_bottle) | no | no | 0.11 (0.06) | 0.14 | 21.4 | 0.92 | 0.19 |
| p025_layers4 @ step 0 | torus | emb | -0.01 | -0.035 (cylinder) | no | no | 0.07 (0.06) | 0.07 | 42.0 | 1.00 | 0.07 |
| p025_layers4 @ step 0 | torus | L1 | 0.09 | -0.006 (cylinder) | no | no | 0.09 (0.06) | 0.13 | 23.0 | 0.93 | 0.19 |
| p025_layers4 @ step 0 | torus | L2 | 0.09 | 0.015 (klein_bottle) | no | no | 0.11 (0.06) | 0.14 | 21.4 | 0.92 | 0.19 |
| p025_layers4 @ step 0 | torus | L3 | 0.09 | 0.003 (cylinder) | no | no | 0.11 (0.06) | 0.15 | 20.2 | 0.92 | 0.17 |
| p025_layers4 @ step 0 | torus | L4 | 0.10 | 0.000 (cylinder) | no | no | 0.13 (0.06) | 0.15 | 20.0 | 0.92 | 0.18 |
| p050_layers2 @ step 0 | torus | emb | -0.01 | -0.034 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 42.1 | 1.00 | 0.07 |
| p050_layers2 @ step 0 | torus | L1 | 0.12 | 0.001 (cylinder) | no | no | 0.11 (0.06) | 0.13 | 23.7 | 0.91 | 0.23 |
| p050_layers2 @ step 0 | torus | L2 | 0.13 | 0.022 (klein_bottle) | no | no | 0.16 (0.06) | 0.14 | 21.9 | 0.90 | 0.25 |

## Current-location geometry at direction positions (L<k> = after block k)

Final checkpoint of each run, then each pilot run at step 0 (untrained: the context-mixing baseline).

| run | topology | site | rho own | margin (vs) | SELECTED | seam SELECTED | nbr recall (chance) | mean abs cos | PR | Dirichlet | coord probe R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_p1_layers2_step0 | flat_grid | L1 | 0.83 | 0.163 (cylinder) | yes | - | 0.73 (0.06) | 0.35 | 4.9 | 0.25 | 0.98 |
| dense_p1_layers2_step0 | flat_grid | L2 | 0.86 | 0.157 (cylinder) | yes | - | 0.74 (0.06) | 0.37 | 4.6 | 0.22 | 0.98 |
| dense_p1_layers2_step10000 | flat_grid | L1 | 0.79 | 0.151 (cylinder) | yes | - | 0.08 (0.06) | 0.23 | 9.6 | 0.52 | 0.95 |
| dense_p1_layers2_step10000 | flat_grid | L2 | 0.26 | 0.041 (cylinder) | no | - | 0.11 (0.06) | 0.06 | 39.5 | 0.94 | 0.36 |
| dense_p1_layers2_step20000 | flat_grid | L1 | 0.76 | 0.139 (cylinder) | yes | - | 0.09 (0.06) | 0.21 | 11.1 | 0.56 | 0.95 |
| dense_p1_layers2_step20000 | flat_grid | L2 | 0.27 | 0.034 (cylinder) | no | - | 0.12 (0.06) | 0.10 | 24.5 | 0.91 | 0.43 |
| p025_layers2 | flat_grid | L1 | 0.96 | 0.144 (cylinder) | yes | - | 0.96 (0.06) | 0.41 | 4.1 | 0.10 | 0.99 |
| p025_layers2 | flat_grid | L2 | 0.30 | 0.120 (cylinder) | yes | - | 0.52 (0.06) | 0.20 | 12.3 | 0.55 | 0.03 |
| p025_layers4 | flat_grid | L1 | 0.97 | 0.193 (cylinder) | yes | - | 0.92 (0.06) | 0.50 | 2.7 | 0.07 | 1.00 |
| p025_layers4 | flat_grid | L2 | 0.93 | 0.182 (cylinder) | yes | - | 0.95 (0.06) | 0.37 | 4.8 | 0.11 | 0.99 |
| p025_layers4 | flat_grid | L3 | 0.61 | 0.062 (mobius) | no | - | 0.97 (0.06) | 0.21 | 10.7 | 0.27 | 0.65 |
| p025_layers4 | flat_grid | L4 | -0.03 | 0.003 (torus) | no | - | 0.50 (0.06) | 0.15 | 19.4 | 0.69 | 0.03 |
| p050_layers2 | flat_grid | L1 | 0.89 | 0.175 (cylinder) | yes | - | 0.97 (0.06) | 0.33 | 5.7 | 0.14 | 0.96 |
| p050_layers2 | flat_grid | L2 | 0.33 | 0.121 (cylinder) | yes | - | 0.52 (0.06) | 0.18 | 13.6 | 0.57 | 0.05 |
| dense_p1_layers2_step0 | torus | L1 | 0.55 | 0.051 (cylinder) | no | yes | 0.68 (0.06) | 0.27 | 7.9 | 0.47 | 0.86 |
| dense_p1_layers2_step0 | torus | L2 | 0.59 | 0.039 (cylinder) | no | no | 0.66 (0.06) | 0.28 | 7.6 | 0.43 | 0.84 |
| dense_p1_layers2_step10000 | torus | L1 | 0.59 | 0.059 (klein_bottle) | yes | yes | 0.08 (0.06) | 0.16 | 17.7 | 0.79 | 0.84 |
| dense_p1_layers2_step10000 | torus | L2 | 0.02 | -0.014 (klein_bottle) | no | no | 0.07 (0.06) | 0.06 | 40.9 | 0.98 | 0.13 |
| dense_p1_layers2_step20000 | torus | L1 | 0.59 | 0.058 (klein_bottle) | yes | yes | 0.08 (0.06) | 0.16 | 17.5 | 0.79 | 0.82 |
| dense_p1_layers2_step20000 | torus | L2 | 0.02 | -0.010 (klein_bottle) | no | no | 0.06 (0.06) | 0.09 | 26.6 | 0.98 | 0.11 |
| p025_layers2 | torus | L1 | 0.98 | 0.138 (klein_bottle) | yes | yes | 0.95 (0.06) | 0.39 | 4.2 | 0.16 | 1.00 |
| p025_layers2 | torus | L2 | 0.39 | -0.007 (cylinder) | no | no | 0.99 (0.06) | 0.25 | 9.5 | 0.39 | 0.50 |
| p025_layers4 | torus | L1 | 0.98 | 0.126 (klein_bottle) | yes | yes | 0.95 (0.06) | 0.39 | 4.1 | 0.16 | 1.00 |
| p025_layers4 | torus | L2 | 0.98 | 0.116 (klein_bottle) | yes | yes | 0.98 (0.06) | 0.39 | 4.1 | 0.15 | 1.00 |
| p025_layers4 | torus | L3 | 0.85 | 0.109 (klein_bottle) | yes | yes | 1.00 (0.06) | 0.27 | 8.3 | 0.27 | 1.00 |
| p025_layers4 | torus | L4 | -0.05 | -0.124 (flat_grid) | no | no | 0.38 (0.06) | 0.20 | 14.1 | 0.64 | 0.00 |
| p050_layers2 | torus | L1 | 0.98 | 0.138 (klein_bottle) | yes | yes | 0.97 (0.06) | 0.38 | 4.2 | 0.17 | 1.00 |
| p050_layers2 | torus | L2 | 0.26 | -0.068 (flat_grid) | no | no | 0.51 (0.06) | 0.22 | 11.3 | 0.54 | 0.24 |
| p025_layers2 @ step 0 | flat_grid | L1 | 0.70 | 0.146 (cylinder) | yes | - | 0.53 (0.06) | 0.38 | 3.8 | 0.31 | 0.97 |
| p025_layers2 @ step 0 | flat_grid | L2 | 0.75 | 0.147 (cylinder) | yes | - | 0.56 (0.06) | 0.38 | 3.9 | 0.29 | 0.98 |
| p025_layers4 @ step 0 | flat_grid | L1 | 0.70 | 0.146 (cylinder) | yes | - | 0.53 (0.06) | 0.38 | 3.8 | 0.31 | 0.97 |
| p025_layers4 @ step 0 | flat_grid | L2 | 0.75 | 0.147 (cylinder) | yes | - | 0.56 (0.06) | 0.38 | 3.9 | 0.29 | 0.98 |
| p025_layers4 @ step 0 | flat_grid | L3 | 0.79 | 0.155 (cylinder) | yes | - | 0.56 (0.06) | 0.39 | 3.7 | 0.27 | 0.98 |
| p025_layers4 @ step 0 | flat_grid | L4 | 0.81 | 0.151 (cylinder) | yes | - | 0.58 (0.06) | 0.40 | 3.6 | 0.25 | 0.98 |
| p050_layers2 @ step 0 | flat_grid | L1 | 0.77 | 0.156 (cylinder) | yes | - | 0.60 (0.06) | 0.37 | 4.3 | 0.28 | 0.98 |
| p050_layers2 @ step 0 | flat_grid | L2 | 0.81 | 0.157 (cylinder) | yes | - | 0.64 (0.06) | 0.38 | 4.2 | 0.25 | 0.98 |
| p025_layers2 @ step 0 | torus | L1 | 0.29 | 0.030 (klein_bottle) | no | no | 0.54 (0.06) | 0.25 | 5.8 | 0.73 | 0.70 |
| p025_layers2 @ step 0 | torus | L2 | 0.31 | 0.018 (flat_grid) | no | no | 0.54 (0.06) | 0.25 | 6.6 | 0.68 | 0.70 |
| p025_layers4 @ step 0 | torus | L1 | 0.29 | 0.030 (klein_bottle) | no | no | 0.54 (0.06) | 0.25 | 5.8 | 0.73 | 0.70 |
| p025_layers4 @ step 0 | torus | L2 | 0.31 | 0.018 (flat_grid) | no | no | 0.54 (0.06) | 0.25 | 6.6 | 0.68 | 0.70 |
| p025_layers4 @ step 0 | torus | L3 | 0.31 | 0.011 (flat_grid) | no | no | 0.54 (0.06) | 0.26 | 6.4 | 0.67 | 0.70 |
| p025_layers4 @ step 0 | torus | L4 | 0.34 | 0.007 (flat_grid) | no | no | 0.53 (0.06) | 0.26 | 6.8 | 0.64 | 0.71 |
| p050_layers2 @ step 0 | torus | L1 | 0.38 | 0.039 (cylinder) | no | no | 0.60 (0.06) | 0.25 | 7.4 | 0.59 | 0.76 |
| p050_layers2 @ step 0 | torus | L2 | 0.43 | 0.033 (cylinder) | no | no | 0.63 (0.06) | 0.26 | 7.8 | 0.54 | 0.79 |

## Weight geometry: token embedding rows W_E and unembedding columns W_U of the 64 squares

Final checkpoint of each run, then each pilot run at step 0 (untrained: the context-mixing baseline).

| run | topology | site | rho own | margin (vs) | SELECTED | seam SELECTED | nbr recall (chance) | mean abs cos | PR | Dirichlet | coord probe R2 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_p1_layers2_step0 | flat_grid | W_E | 0.01 | -0.013 (cylinder) | no | - | 0.06 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| dense_p1_layers2_step0 | flat_grid | W_U | 0.02 | 0.005 (torus) | no | - | 0.06 (0.06) | 0.07 | 41.0 | 1.01 | 0.10 |
| dense_p1_layers2_step10000 | flat_grid | W_E | 0.46 | 0.073 (cylinder) | yes | - | 0.07 (0.06) | 0.08 | 38.9 | 0.95 | 0.91 |
| dense_p1_layers2_step10000 | flat_grid | W_U | -0.19 | -0.212 (torus) | no | - | 0.05 (0.06) | 0.02 | 58.8 | 1.00 | 0.08 |
| dense_p1_layers2_step20000 | flat_grid | W_E | 0.49 | 0.072 (cylinder) | yes | - | 0.06 (0.06) | 0.08 | 38.6 | 0.94 | 0.93 |
| dense_p1_layers2_step20000 | flat_grid | W_U | -0.19 | -0.212 (torus) | no | - | 0.05 (0.06) | 0.03 | 58.9 | 1.00 | 0.09 |
| p025_layers2 | flat_grid | W_E | 0.87 | 0.158 (cylinder) | yes | - | 0.48 (0.06) | 0.26 | 8.9 | 0.57 | 0.99 |
| p025_layers2 | flat_grid | W_U | -0.11 | -0.189 (torus) | no | - | 0.81 (0.06) | 0.16 | 17.7 | 0.59 | 0.01 |
| p025_layers4 | flat_grid | W_E | 0.82 | 0.118 (cylinder) | yes | - | 0.49 (0.06) | 0.25 | 10.1 | 0.58 | 0.98 |
| p025_layers4 | flat_grid | W_U | -0.04 | -0.022 (mobius) | no | - | 0.80 (0.06) | 0.11 | 26.9 | 0.71 | 0.01 |
| p050_layers2 | flat_grid | W_E | 0.89 | 0.173 (cylinder) | yes | - | 0.44 (0.06) | 0.23 | 10.4 | 0.61 | 0.99 |
| p050_layers2 | flat_grid | W_U | -0.08 | -0.176 (torus) | no | - | 0.86 (0.06) | 0.13 | 22.1 | 0.63 | 0.02 |
| dense_p1_layers2_step0 | torus | W_E | -0.01 | -0.028 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 42.1 | 1.00 | 0.07 |
| dense_p1_layers2_step0 | torus | W_U | 0.01 | -0.005 (flat_grid) | no | no | 0.05 (0.06) | 0.07 | 41.0 | 1.01 | 0.10 |
| dense_p1_layers2_step10000 | torus | W_E | 0.18 | -0.006 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 44.2 | 0.98 | 0.21 |
| dense_p1_layers2_step10000 | torus | W_U | 0.07 | 0.014 (cylinder) | no | no | 0.10 (0.06) | 0.02 | 59.3 | 0.99 | 0.12 |
| dense_p1_layers2_step20000 | torus | W_E | 0.18 | 0.005 (cylinder) | no | no | 0.04 (0.06) | 0.06 | 45.0 | 0.98 | 0.21 |
| dense_p1_layers2_step20000 | torus | W_U | 0.06 | 0.011 (cylinder) | no | no | 0.10 (0.06) | 0.02 | 59.7 | 0.99 | 0.09 |
| p025_layers2 | torus | W_E | 0.98 | 0.128 (klein_bottle) | yes | yes | 0.93 (0.06) | 0.30 | 6.7 | 0.35 | 1.00 |
| p025_layers2 | torus | W_U | 0.65 | 0.052 (klein_bottle) | yes | no | 1.00 (0.06) | 0.21 | 12.2 | 0.38 | 0.81 |
| p025_layers4 | torus | W_E | 0.98 | 0.128 (klein_bottle) | yes | yes | 0.96 (0.06) | 0.29 | 7.0 | 0.37 | 1.00 |
| p025_layers4 | torus | W_U | 0.09 | -0.087 (flat_grid) | no | no | 0.99 (0.06) | 0.14 | 21.0 | 0.59 | 0.06 |
| p050_layers2 | torus | W_E | 0.97 | 0.131 (klein_bottle) | yes | yes | 0.74 (0.06) | 0.28 | 7.3 | 0.41 | 1.00 |
| p050_layers2 | torus | W_U | 0.45 | 0.012 (cylinder) | no | no | 1.00 (0.06) | 0.19 | 14.9 | 0.45 | 0.51 |
| p025_layers2 @ step 0 | flat_grid | W_E | 0.01 | -0.013 (cylinder) | no | - | 0.06 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| p025_layers2 @ step 0 | flat_grid | W_U | 0.02 | 0.005 (torus) | no | - | 0.06 (0.06) | 0.07 | 41.0 | 1.01 | 0.10 |
| p025_layers4 @ step 0 | flat_grid | W_E | 0.01 | -0.013 (cylinder) | no | - | 0.06 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| p025_layers4 @ step 0 | flat_grid | W_U | -0.02 | -0.011 (klein_bottle) | no | - | 0.05 (0.06) | 0.07 | 42.5 | 1.01 | 0.05 |
| p050_layers2 @ step 0 | flat_grid | W_E | 0.01 | -0.013 (cylinder) | no | - | 0.06 (0.06) | 0.07 | 42.1 | 0.99 | 0.08 |
| p050_layers2 @ step 0 | flat_grid | W_U | 0.02 | 0.005 (torus) | no | - | 0.06 (0.06) | 0.07 | 41.0 | 1.01 | 0.10 |
| p025_layers2 @ step 0 | torus | W_E | -0.01 | -0.028 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 42.1 | 1.00 | 0.07 |
| p025_layers2 @ step 0 | torus | W_U | 0.01 | -0.005 (flat_grid) | no | no | 0.05 (0.06) | 0.07 | 41.0 | 1.01 | 0.10 |
| p025_layers4 @ step 0 | torus | W_E | -0.01 | -0.028 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 42.1 | 1.00 | 0.07 |
| p025_layers4 @ step 0 | torus | W_U | -0.02 | -0.007 (klein_bottle) | no | no | 0.05 (0.06) | 0.07 | 42.5 | 1.01 | 0.05 |
| p050_layers2 @ step 0 | torus | W_E | -0.01 | -0.028 (cylinder) | no | no | 0.06 (0.06) | 0.07 | 42.1 | 1.00 | 0.07 |
| p050_layers2 @ step 0 | torus | W_U | 0.01 | -0.005 (flat_grid) | no | no | 0.05 (0.06) | 0.07 | 41.0 | 1.01 | 0.10 |

## Timeline (pilot runs; persistent = at that checkpoint and every later one)

| run | topology | accuracy step | primary-site formation | location (last block) formation | final-move inferred steps | mid-path inferred steps |
|---|---|---|---|---|---|---|
| p025_layers2 | flat_grid | 2000 | 500 (any: yes) | 2000 (any: yes) | non_seam: 2000 | non_seam: 2000 |
| p025_layers4 | flat_grid | 2000 | 750 (any: yes) | None (any: yes) | non_seam: 1000 | non_seam: 300 |
| p050_layers2 | flat_grid | 400 | 500 (any: yes) | 2500 (any: yes) | non_seam: 750 | non_seam: 300 |
| p025_layers2 | torus | 1250 | 400 (any: yes) | None (any: yes) | non_seam: 1750, seam: 1500 | non_seam: 750, seam: 750 |
| p025_layers4 | torus | 1000 | 500 (any: yes) | None (any: yes) | non_seam: 750, seam: 750 | non_seam: 400, seam: 750 |
| p050_layers2 | torus | 500 | 400 (any: yes) | None (any: yes) | non_seam: 750, seam: 1000 | non_seam: 500, seam: 500 |
