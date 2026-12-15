# Pre-registration 03 decision: SAE vs BSF on the map-forcing board models (Amendment 2)

Pre-registration: docs/preregistration/03_sae_vs_bsf_concept_manifolds.md (FROZEN, tag prereg-03-frozen; Decisions at freeze; Amendment 2: boards on the map-forcing models of pre-registration 07). Representation spaces (decision 10): `raw_activations`, `sae_batchtopk`, `bsf_vanilla`.

Commit 2579dc4f93e39d4be44724c934e0cb50a63e8fee, dirty tree: False. Featurizer root: `/Users/dcao/Downloads/neuro_240/results/featurizers_board/board_map_forcing_8x8`.

## RQ2 (boards): outcome

**Q**: quality failure: no RQ2 claim; reconstruction and capture are reported descriptively. (statistical capture; geometric capture (secondary): Q; without the pilot-overlap models: Q; models with raw geometry only: Q; featurizer seeds 1 / 2 (descriptive): Q / Q).

### Sparsity sweep (B1, final checkpoint, featurizer seed 0) and selection (B2)

| model | l | space | held-out FVU | dead fraction | under-trained |
|---|---|---|---|---|---|
| flat_grid_seed0 | 2 | sae_batchtopk | 0.000 | 0.682 | yes |
| flat_grid_seed0 | 2 | bsf_vanilla | 0.021 | 0.672 | yes |
| flat_grid_seed0 | 4 | sae_batchtopk | 0.000 | 0.438 | yes |
| flat_grid_seed0 | 4 | bsf_vanilla | 0.001 | 0.273 | yes |
| flat_grid_seed0 | 8 | sae_batchtopk | 0.000 | 0.287 | yes |
| flat_grid_seed0 | 8 | bsf_vanilla | 0.001 | 0.059 | yes |
| cylinder_seed0 | 2 | sae_batchtopk | 0.000 | 0.829 | yes |
| cylinder_seed0 | 2 | bsf_vanilla | 0.049 | 0.642 | yes |
| cylinder_seed0 | 4 | sae_batchtopk | 0.000 | 0.521 | yes |
| cylinder_seed0 | 4 | bsf_vanilla | 0.003 | 0.663 | yes |
| cylinder_seed0 | 8 | sae_batchtopk | 0.000 | 0.238 | yes |
| cylinder_seed0 | 8 | bsf_vanilla | 0.001 | 0.232 | yes |
| mobius_seed0 | 2 | sae_batchtopk | 0.000 | 0.688 | yes |
| mobius_seed0 | 2 | bsf_vanilla | 0.018 | 0.587 | yes |
| mobius_seed0 | 4 | sae_batchtopk | 0.000 | 0.481 | yes |
| mobius_seed0 | 4 | bsf_vanilla | 0.003 | 0.677 | yes |
| mobius_seed0 | 8 | sae_batchtopk | 0.000 | 0.241 | yes |
| mobius_seed0 | 8 | bsf_vanilla | 0.001 | 0.103 | yes |
| torus_seed0 | 2 | sae_batchtopk | 0.000 | 0.749 | yes |
| torus_seed0 | 2 | bsf_vanilla | 0.045 | 0.589 | yes |
| torus_seed0 | 4 | sae_batchtopk | 0.000 | 0.450 | yes |
| torus_seed0 | 4 | bsf_vanilla | 0.004 | 0.751 | yes |
| torus_seed0 | 8 | sae_batchtopk | 0.000 | 0.239 | yes |
| torus_seed0 | 8 | bsf_vanilla | 0.001 | 0.361 | yes |
| klein_bottle_seed0 | 2 | sae_batchtopk | 0.000 | 0.748 | yes |
| klein_bottle_seed0 | 2 | bsf_vanilla | 0.025 | 0.551 | yes |
| klein_bottle_seed0 | 4 | sae_batchtopk | 0.000 | 0.467 | yes |
| klein_bottle_seed0 | 4 | bsf_vanilla | 0.002 | 0.660 | yes |
| klein_bottle_seed0 | 8 | sae_batchtopk | 0.000 | 0.243 | yes |
| klein_bottle_seed0 | 8 | bsf_vanilla | 0.001 | 0.305 | yes |

Selected l = 8 (1: smallest l meeting both bars for both featurizers; tau_FVU 0.1, tau_dead 0.5).

### Quality (row Q)

| space | decisive fits | median held-out FVU | > tau | under-trained | majority |
|---|---|---|---|---|---|
| sae_batchtopk | 15 | 0.000 | no | 15 | yes |
| bsf_vanilla | 15 | 0.001 | no | 15 | yes |

### Decision table: statistical capture -> **Q**

| model | valid | raw SELECTED | U90 sae_batchtopk | U90 bsf_vanilla | D90 sae_batchtopk | D90 bsf_vanilla | PCA dims | compactness | dimensions | sae_batchtopk preserves | bsf_vanilla preserves |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid_seed0 | yes | yes | 65 | 39 | 65 | 117 | 25 | BSF_FEWER | SAE_LEANER | yes | yes |
| cylinder_seed0 | yes | yes | 38 | 16 | 38 | 48 | 10 | BSF_FEWER | SAE_LEANER | yes | yes |
| mobius_seed0 | yes | no | 42 | 15 | 42 | 45 | 9 | BSF_FEWER | SAE_LEANER | no | no |
| torus_seed0 | yes | yes | 30 | 6 | 30 | 18 | 5 | BSF_FEWER | BSF_LEANER | yes | yes |
| klein_bottle_seed0 | yes | no | 30 | 15 | 30 | 45 | 8 | BSF_FEWER | SAE_LEANER | no | no |
| flat_grid_seed1 | yes | yes | 64 | 37 | 64 | 111 | 26 | BSF_FEWER | SAE_LEANER | yes | yes |
| cylinder_seed1 | yes | no | 43 | 22 | 43 | 66 | 13 | BSF_FEWER | SAE_LEANER | yes | no |
| mobius_seed1 | yes | no | 44 | 20 | 44 | 60 | 12 | BSF_FEWER | SAE_LEANER | no | no |
| torus_seed1 | yes | yes | 32 | 4 | 32 | 12 | 4 | BSF_FEWER | BSF_LEANER | yes | yes |
| klein_bottle_seed1 | yes | no | 39 | 13 | 39 | 39 | 7 | BSF_FEWER | TIE | no | no |
| flat_grid_seed2 | yes | yes | 61 | 37 | 61 | 111 | 25 | BSF_FEWER | SAE_LEANER | yes | yes |
| cylinder_seed2 | yes | yes | 36 | 16 | 36 | 48 | 11 | BSF_FEWER | SAE_LEANER | yes | yes |
| mobius_seed2 | yes | no | 42 | 23 | 42 | 69 | 12 | BSF_FEWER | SAE_LEANER | no | no |
| torus_seed2 | yes | yes | 30 | 8 | 30 | 24 | 4 | BSF_FEWER | BSF_LEANER | yes | yes |
| klein_bottle_seed2 | yes | no | 38 | 14 | 38 | 42 | 8 | BSF_FEWER | SAE_LEANER | no | no |

Compactness sign test: {'counts': {'BSF_FEWER': 15, 'SAE_FEWER': 0, 'TIE': 0}, 'untied': 15, 'p_value': 6.103515625e-05, 'favours': 'BSF_FEWER'}. D90 sign test: {'counts': {'BSF_LEANER': 3, 'SAE_LEANER': 11, 'TIE': 1}, 'untied': 14, 'p_value': 0.057373046875, 'favours': None}. PRESERVES over models with raw geometry: {'batchtopk_sae': 8, 'vanilla_bsf': 8}. Qualifiers: {'preserves_only_in': {}}.

### Decision table: geometric capture -> **Q**

| model | valid | raw SELECTED | U90 sae_batchtopk | U90 bsf_vanilla | D90 sae_batchtopk | D90 bsf_vanilla | PCA dims | compactness | dimensions | sae_batchtopk preserves | bsf_vanilla preserves |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flat_grid_seed0 | yes | yes | 46 | 20 | 46 | 60 | 25 | BSF_FEWER | SAE_LEANER | no | yes |
| cylinder_seed0 | yes | yes | 28 | 8 | 28 | 24 | 10 | BSF_FEWER | BSF_LEANER | yes | yes |
| mobius_seed0 | yes | no | 28 | 10 | 28 | 30 | 9 | BSF_FEWER | SAE_LEANER | no | no |
| torus_seed0 | yes | yes | 18 | 4 | 18 | 12 | 5 | BSF_FEWER | BSF_LEANER | yes | yes |
| klein_bottle_seed0 | yes | no | 22 | 9 | 22 | 27 | 8 | BSF_FEWER | SAE_LEANER | no | no |
| flat_grid_seed1 | yes | yes | 46 | 20 | 46 | 60 | 26 | BSF_FEWER | SAE_LEANER | no | no |
| cylinder_seed1 | yes | no | 27 | 9 | 27 | 27 | 13 | BSF_FEWER | TIE | yes | no |
| mobius_seed1 | yes | no | 31 | 10 | 31 | 30 | 12 | BSF_FEWER | BSF_LEANER | no | no |
| torus_seed1 | yes | yes | 20 | 4 | 20 | 12 | 4 | BSF_FEWER | BSF_LEANER | yes | yes |
| klein_bottle_seed1 | yes | no | 27 | 9 | 27 | 27 | 7 | BSF_FEWER | TIE | no | no |
| flat_grid_seed2 | yes | yes | 41 | 22 | 41 | 66 | 25 | BSF_FEWER | SAE_LEANER | yes | no |
| cylinder_seed2 | yes | yes | 27 | 9 | 27 | 27 | 11 | BSF_FEWER | TIE | no | no |
| mobius_seed2 | yes | no | 31 | 11 | 31 | 33 | 12 | BSF_FEWER | SAE_LEANER | no | no |
| torus_seed2 | yes | yes | 20 | 5 | 20 | 15 | 4 | BSF_FEWER | BSF_LEANER | yes | yes |
| klein_bottle_seed2 | yes | no | 28 | 10 | 28 | 30 | 8 | BSF_FEWER | SAE_LEANER | no | no |

Compactness sign test: {'counts': {'BSF_FEWER': 15, 'SAE_FEWER': 0, 'TIE': 0}, 'untied': 15, 'p_value': 6.103515625e-05, 'favours': 'BSF_FEWER'}. D90 sign test: {'counts': {'BSF_LEANER': 5, 'SAE_LEANER': 7, 'TIE': 3}, 'untied': 12, 'p_value': 0.7744140625, 'favours': None}. PRESERVES over models with raw geometry: {'batchtopk_sae': 5, 'vanilla_bsf': 5}. Qualifiers: {'preserves_only_in': {'flat_grid_seed0': 'bsf', 'flat_grid_seed2': 'sae'}}.

### Featurizer-seed variability (B4; descriptive)

| model | space | fseed | held-out FVU | U90 stat | U90 geom | preserves stat | preserves geom |
|---|---|---|---|---|---|---|---|
| flat_grid_seed0 | sae_batchtopk | 0 | 0.000 | 65 | 46 | yes | no |
| flat_grid_seed0 | sae_batchtopk | 1 | 0.000 | 65 | 43 | yes | yes |
| flat_grid_seed0 | sae_batchtopk | 2 | 0.000 | 65 | 44 | yes | no |
| flat_grid_seed0 | bsf_vanilla | 0 | 0.001 | 39 | 20 | yes | yes |
| flat_grid_seed0 | bsf_vanilla | 1 | 0.000 | 40 | 20 | yes | yes |
| flat_grid_seed0 | bsf_vanilla | 2 | 0.000 | 38 | 19 | yes | yes |
| cylinder_seed0 | sae_batchtopk | 0 | 0.000 | 38 | 28 | yes | yes |
| cylinder_seed0 | sae_batchtopk | 1 | 0.000 | 34 | 25 | yes | yes |
| cylinder_seed0 | sae_batchtopk | 2 | 0.000 | 40 | 28 | yes | yes |
| cylinder_seed0 | bsf_vanilla | 0 | 0.001 | 16 | 8 | yes | yes |
| cylinder_seed0 | bsf_vanilla | 1 | 0.001 | 18 | 8 | yes | no |
| cylinder_seed0 | bsf_vanilla | 2 | 0.001 | 17 | 8 | yes | yes |
| mobius_seed0 | sae_batchtopk | 0 | 0.000 | 42 | 28 | no | no |
| mobius_seed0 | sae_batchtopk | 1 | 0.000 | 40 | 27 | no | no |
| mobius_seed0 | sae_batchtopk | 2 | 0.000 | 42 | 27 | no | no |
| mobius_seed0 | bsf_vanilla | 0 | 0.001 | 15 | 10 | no | no |
| mobius_seed0 | bsf_vanilla | 1 | 0.001 | 14 | 10 | no | no |
| mobius_seed0 | bsf_vanilla | 2 | 0.001 | 14 | 9 | no | no |
| torus_seed0 | sae_batchtopk | 0 | 0.000 | 30 | 18 | yes | yes |
| torus_seed0 | sae_batchtopk | 1 | 0.000 | 26 | 17 | yes | yes |
| torus_seed0 | sae_batchtopk | 2 | 0.000 | 27 | 18 | yes | yes |
| torus_seed0 | bsf_vanilla | 0 | 0.001 | 6 | 4 | yes | yes |
| torus_seed0 | bsf_vanilla | 1 | 0.001 | 3 | 3 | yes | yes |
| torus_seed0 | bsf_vanilla | 2 | 0.001 | 5 | 4 | yes | yes |
| klein_bottle_seed0 | sae_batchtopk | 0 | 0.000 | 30 | 22 | no | no |
| klein_bottle_seed0 | sae_batchtopk | 1 | 0.000 | 33 | 22 | no | no |
| klein_bottle_seed0 | sae_batchtopk | 2 | 0.000 | 35 | 24 | no | no |
| klein_bottle_seed0 | bsf_vanilla | 0 | 0.001 | 15 | 9 | no | no |
| klein_bottle_seed0 | bsf_vanilla | 1 | 0.001 | 15 | 8 | no | no |
| klein_bottle_seed0 | bsf_vanilla | 2 | 0.001 | 12 | 7 | no | no |
| flat_grid_seed1 | sae_batchtopk | 0 | 0.000 | 64 | 46 | yes | no |
| flat_grid_seed1 | sae_batchtopk | 1 | 0.000 | 65 | 43 | yes | no |
| flat_grid_seed1 | sae_batchtopk | 2 | 0.000 | 64 | 43 | yes | yes |
| flat_grid_seed1 | bsf_vanilla | 0 | 0.001 | 37 | 20 | yes | no |
| flat_grid_seed1 | bsf_vanilla | 1 | 0.000 | 36 | 19 | yes | yes |
| flat_grid_seed1 | bsf_vanilla | 2 | 0.001 | 37 | 19 | yes | no |
| cylinder_seed1 | sae_batchtopk | 0 | 0.000 | 43 | 27 | yes | yes |
| cylinder_seed1 | sae_batchtopk | 1 | 0.000 | 40 | 27 | no | no |
| cylinder_seed1 | sae_batchtopk | 2 | 0.000 | 37 | 28 | yes | yes |
| cylinder_seed1 | bsf_vanilla | 0 | 0.001 | 22 | 9 | no | no |
| cylinder_seed1 | bsf_vanilla | 1 | 0.001 | 23 | 10 | no | no |
| cylinder_seed1 | bsf_vanilla | 2 | 0.001 | 20 | 9 | no | yes |
| mobius_seed1 | sae_batchtopk | 0 | 0.000 | 44 | 31 | no | no |
| mobius_seed1 | sae_batchtopk | 1 | 0.000 | 45 | 31 | no | no |
| mobius_seed1 | sae_batchtopk | 2 | 0.000 | 39 | 30 | no | no |
| mobius_seed1 | bsf_vanilla | 0 | 0.001 | 20 | 10 | no | no |
| mobius_seed1 | bsf_vanilla | 1 | 0.001 | 20 | 12 | no | no |
| mobius_seed1 | bsf_vanilla | 2 | 0.001 | 17 | 10 | no | no |
| torus_seed1 | sae_batchtopk | 0 | 0.000 | 32 | 20 | yes | yes |
| torus_seed1 | sae_batchtopk | 1 | 0.000 | 28 | 19 | yes | no |
| torus_seed1 | sae_batchtopk | 2 | 0.000 | 33 | 21 | yes | no |
| torus_seed1 | bsf_vanilla | 0 | 0.001 | 4 | 4 | yes | yes |
| torus_seed1 | bsf_vanilla | 1 | 0.001 | 5 | 4 | yes | yes |
| torus_seed1 | bsf_vanilla | 2 | 0.001 | 9 | 6 | yes | yes |
| klein_bottle_seed1 | sae_batchtopk | 0 | 0.000 | 39 | 27 | no | no |
| klein_bottle_seed1 | sae_batchtopk | 1 | 0.000 | 38 | 27 | no | no |
| klein_bottle_seed1 | sae_batchtopk | 2 | 0.000 | 38 | 25 | no | no |
| klein_bottle_seed1 | bsf_vanilla | 0 | 0.001 | 13 | 9 | no | no |
| klein_bottle_seed1 | bsf_vanilla | 1 | 0.001 | 13 | 9 | no | no |
| klein_bottle_seed1 | bsf_vanilla | 2 | 0.001 | 13 | 9 | no | no |
| flat_grid_seed2 | sae_batchtopk | 0 | 0.000 | 61 | 41 | yes | yes |
| flat_grid_seed2 | sae_batchtopk | 1 | 0.000 | 62 | 42 | yes | no |
| flat_grid_seed2 | sae_batchtopk | 2 | 0.000 | 65 | 46 | yes | no |
| flat_grid_seed2 | bsf_vanilla | 0 | 0.000 | 37 | 22 | yes | no |
| flat_grid_seed2 | bsf_vanilla | 1 | 0.001 | 35 | 20 | yes | no |
| flat_grid_seed2 | bsf_vanilla | 2 | 0.001 | 30 | 18 | yes | no |
| cylinder_seed2 | sae_batchtopk | 0 | 0.000 | 36 | 27 | yes | no |
| cylinder_seed2 | sae_batchtopk | 1 | 0.000 | 38 | 26 | yes | no |
| cylinder_seed2 | sae_batchtopk | 2 | 0.000 | 39 | 29 | yes | no |
| cylinder_seed2 | bsf_vanilla | 0 | 0.001 | 16 | 9 | yes | no |
| cylinder_seed2 | bsf_vanilla | 1 | 0.001 | 18 | 10 | no | no |
| cylinder_seed2 | bsf_vanilla | 2 | 0.001 | 21 | 9 | no | no |
| mobius_seed2 | sae_batchtopk | 0 | 0.000 | 42 | 31 | no | no |
| mobius_seed2 | sae_batchtopk | 1 | 0.000 | 37 | 29 | no | no |
| mobius_seed2 | sae_batchtopk | 2 | 0.000 | 42 | 31 | no | no |
| mobius_seed2 | bsf_vanilla | 0 | 0.001 | 23 | 11 | no | no |
| mobius_seed2 | bsf_vanilla | 1 | 0.001 | 19 | 10 | no | no |
| mobius_seed2 | bsf_vanilla | 2 | 0.001 | 16 | 9 | no | no |
| torus_seed2 | sae_batchtopk | 0 | 0.000 | 30 | 20 | yes | yes |
| torus_seed2 | sae_batchtopk | 1 | 0.000 | 30 | 20 | yes | yes |
| torus_seed2 | sae_batchtopk | 2 | 0.000 | 30 | 20 | yes | yes |
| torus_seed2 | bsf_vanilla | 0 | 0.001 | 8 | 5 | yes | yes |
| torus_seed2 | bsf_vanilla | 1 | 0.001 | 5 | 4 | yes | yes |
| torus_seed2 | bsf_vanilla | 2 | 0.001 | 4 | 4 | yes | yes |
| klein_bottle_seed2 | sae_batchtopk | 0 | 0.000 | 38 | 28 | no | no |
| klein_bottle_seed2 | sae_batchtopk | 1 | 0.000 | 40 | 28 | no | no |
| klein_bottle_seed2 | sae_batchtopk | 2 | 0.000 | 43 | 28 | no | no |
| klein_bottle_seed2 | bsf_vanilla | 0 | 0.001 | 14 | 10 | no | no |
| klein_bottle_seed2 | bsf_vanilla | 1 | 0.001 | 13 | 8 | no | no |
| klein_bottle_seed2 | bsf_vanilla | 2 | 0.001 | 13 | 8 | no | no |

## RQ4 (boards): formation in featurizer space

**statistical support (decides)**: `sae_batchtopk` tracks formation: no (3/8 within 1 checkpoint; {'SAME': 1, 'LATER': 6, 'EARLIER': 1, 'NEVER': 0}); `bsf_vanilla` tracks formation: no (0/8 within 1 checkpoint; {'SAME': 0, 'LATER': 8, 'EARLIER': 0, 'NEVER': 0}). SAE vs BSF on |lag|: **SAE_TRACKS_CLOSER** (BSF closer [], SAE closer ['flat_grid_seed0', 'cylinder_seed0', 'torus_seed0', 'flat_grid_seed1', 'torus_seed1', 'flat_grid_seed2', 'cylinder_seed2', 'torus_seed2'], p = 0.008).

**geometric support (secondary)**: `sae_batchtopk` tracks formation: no (0/8 within 1 checkpoint; {'SAME': 0, 'LATER': 5, 'EARLIER': 0, 'NEVER': 3}); `bsf_vanilla` tracks formation: no (0/8 within 1 checkpoint; {'SAME': 0, 'LATER': 5, 'EARLIER': 0, 'NEVER': 3}). SAE vs BSF on |lag|: **NO_SIGNIFICANT_DIFFERENCE** (BSF closer ['flat_grid_seed0', 'torus_seed0', 'torus_seed1', 'torus_seed2'], SAE closer ['cylinder_seed0', 'flat_grid_seed2'], p = 0.688).

| model | F_raw | space | F_feat stat | lag stat | class stat | F_feat geom | lag geom | class geom |
|---|---|---|---|---|---|---|---|---|
| flat_grid_seed0 | 500 | sae_batchtopk | 1000 | 2 | LATER | – | – | NEVER |
| flat_grid_seed0 | 500 | bsf_vanilla | 5000 | 12 | LATER | 20000 | 42 | LATER |
| cylinder_seed0 | 1000 | sae_batchtopk | 1500 | 2 | LATER | 19000 | 38 | LATER |
| cylinder_seed0 | 1000 | bsf_vanilla | 4000 | 8 | LATER | 20000 | 40 | LATER |
| mobius_seed0 | – | sae_batchtopk | – | – | – | – | – | – |
| mobius_seed0 | – | bsf_vanilla | – | – | – | – | – | – |
| torus_seed0 | 400 | sae_batchtopk | 400 | 0 | SAME | 14500 | 32 | LATER |
| torus_seed0 | 400 | bsf_vanilla | 2000 | 7 | LATER | 7500 | 18 | LATER |
| klein_bottle_seed0 | – | sae_batchtopk | – | – | – | – | – | – |
| klein_bottle_seed0 | – | bsf_vanilla | – | – | – | – | – | – |
| flat_grid_seed1 | 750 | sae_batchtopk | 1000 | 1 | LATER | – | – | NEVER |
| flat_grid_seed1 | 750 | bsf_vanilla | 2500 | 6 | LATER | – | – | NEVER |
| cylinder_seed1 | – | sae_batchtopk | 16000 | – | – | 20000 | – | – |
| cylinder_seed1 | – | bsf_vanilla | – | – | – | – | – | – |
| mobius_seed1 | – | sae_batchtopk | – | – | – | – | – | – |
| mobius_seed1 | – | bsf_vanilla | – | – | – | – | – | – |
| torus_seed1 | 750 | sae_batchtopk | 1250 | 2 | LATER | 19500 | 40 | LATER |
| torus_seed1 | 750 | bsf_vanilla | 2000 | 5 | LATER | 9000 | 19 | LATER |
| klein_bottle_seed1 | – | sae_batchtopk | – | – | – | – | – | – |
| klein_bottle_seed1 | – | bsf_vanilla | – | – | – | – | – | – |
| flat_grid_seed2 | 500 | sae_batchtopk | 1250 | 3 | LATER | 20000 | 42 | LATER |
| flat_grid_seed2 | 500 | bsf_vanilla | 5000 | 12 | LATER | – | – | NEVER |
| cylinder_seed2 | 1000 | sae_batchtopk | 750 | -1 | EARLIER | – | – | NEVER |
| cylinder_seed2 | 1000 | bsf_vanilla | 19500 | 39 | LATER | – | – | NEVER |
| mobius_seed2 | – | sae_batchtopk | – | – | – | – | – | – |
| mobius_seed2 | – | bsf_vanilla | – | – | – | – | – | – |
| torus_seed2 | 400 | sae_batchtopk | 750 | 2 | LATER | 14500 | 32 | LATER |
| torus_seed2 | 400 | bsf_vanilla | 2500 | 8 | LATER | 8000 | 19 | LATER |
| klein_bottle_seed2 | – | sae_batchtopk | – | – | – | – | – | – |
| klein_bottle_seed2 | – | bsf_vanilla | – | – | – | – | – | – |

Without the pilot-overlap models: statistical: SAE_TRACKS_CLOSER, tracks sae_batchtopk no, bsf_vanilla no; geometric: INSUFFICIENT, tracks sae_batchtopk no, bsf_vanilla no.

### Trajectories (descriptive)

- flat_grid_seed0 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.441; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 64, 62, 65, 62, 62, 64, 62, 65, 62, 64, 65, 64, 61, 62, 65, 63, 65, 63, 65, 65, 64, 65, 64, 65, 65]; SELECTED restricted stat(t) = 000000000000011111111111111111111111111111111111111111; device ['cuda']
- flat_grid_seed0 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.843; U90_stat(t) = [62, 63, 63, 63, 64, 64, 65, 65, 65, 65, 65, 65, 65, 65, 65, 64, 63, 60, 63, 62, 59, 58, 54, 54, 56, 49, 50, 48, 47, 43, 44, 47, 44, 46, 45, 41, 41, 40, 36, 40, 38, 37, 40, 37, 37, 37, 38, 37, 39, 40, 41, 38, 40, 39]; SELECTED restricted stat(t) = 000000000000001000110101111111111111111111111111111111; device ['cuda']
- cylinder_seed0 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.329; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 64, 60, 60, 58, 53, 52, 53, 50, 49, 48, 50, 49, 46, 48, 46, 43, 43, 40, 42, 42, 39, 40, 39, 38, 41, 40, 41, 35, 38, 39, 37, 36, 36, 39, 38]; SELECTED restricted stat(t) = 000000000000100111111111111111111111111111111111111111; device ['cuda']
- cylinder_seed0 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.377; U90_stat(t) = [65, 65, 62, 65, 65, 64, 65, 65, 65, 63, 65, 65, 63, 63, 60, 54, 55, 58, 57, 54, 47, 43, 44, 43, 39, 33, 33, 33, 33, 31, 28, 26, 26, 20, 24, 23, 23, 19, 20, 23, 19, 19, 20, 19, 19, 19, 20, 16, 18, 18, 17, 19, 18, 16]; SELECTED restricted stat(t) = 000000000000000000010111111111111111111111111111111111; device ['cuda']
- mobius_seed0 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.875; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 63, 63, 58, 62, 58, 58, 60, 54, 55, 53, 55, 52, 49, 54, 52, 50, 48, 49, 47, 47, 47, 47, 41, 43, 44, 45, 42, 46, 42, 44, 42, 44, 44, 42, 42, 42]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- mobius_seed0 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.845; U90_stat(t) = [65, 65, 65, 65, 64, 64, 64, 65, 65, 65, 65, 65, 65, 63, 62, 60, 58, 55, 52, 48, 46, 41, 37, 38, 37, 30, 26, 28, 22, 21, 19, 19, 18, 18, 15, 15, 15, 17, 14, 15, 15, 14, 14, 14, 15, 14, 14, 14, 14, 14, 14, 15, 14, 15]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- torus_seed0 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.687; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 62, 56, 53, 53, 51, 51, 50, 49, 46, 44, 41, 39, 40, 36, 36, 34, 35, 38, 35, 32, 32, 30, 28, 31, 30, 26, 32, 32, 30, 29, 25, 28, 29, 29, 32, 30]; SELECTED restricted stat(t) = 000000000011111111111111111111111111111111111111111111; device ['cuda']
- torus_seed0 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.689; U90_stat(t) = [63, 63, 63, 63, 65, 64, 65, 65, 61, 65, 65, 64, 65, 65, 63, 62, 63, 56, 54, 48, 44, 41, 38, 33, 34, 27, 24, 22, 22, 20, 20, 16, 14, 13, 14, 15, 14, 11, 9, 7, 9, 8, 6, 6, 6, 8, 4, 10, 6, 7, 7, 9, 4, 6]; SELECTED restricted stat(t) = 000000000000000001111111111111111111111111111111111111; device ['cuda']
- klein_bottle_seed0 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.957; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 63, 61, 50, 50, 50, 48, 44, 46, 45, 44, 39, 38, 38, 36, 40, 35, 34, 34, 35, 34, 32, 33, 30, 30, 32, 31, 32, 29, 32, 32, 30, 32, 27, 30, 30, 30]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- klein_bottle_seed0 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.959; U90_stat(t) = [57, 58, 62, 60, 61, 62, 62, 63, 64, 65, 65, 63, 65, 64, 61, 59, 59, 59, 53, 48, 47, 45, 42, 36, 35, 30, 28, 27, 26, 24, 24, 21, 21, 19, 17, 18, 19, 16, 15, 15, 14, 14, 14, 16, 15, 17, 12, 12, 15, 16, 15, 14, 14, 15]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- flat_grid_seed1 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.162; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 62, 64, 65, 65, 63, 61, 65, 65, 65, 62, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 64]; SELECTED restricted stat(t) = 000000000000011111111111111111111111111111111111111111; device ['cuda']
- flat_grid_seed1 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.374; U90_stat(t) = [64, 64, 62, 63, 63, 63, 60, 62, 60, 61, 59, 61, 65, 63, 62, 65, 65, 65, 63, 58, 61, 57, 58, 58, 57, 58, 50, 48, 50, 51, 47, 46, 48, 42, 40, 37, 40, 41, 38, 39, 37, 39, 38, 37, 37, 39, 40, 38, 37, 39, 40, 38, 38, 37]; SELECTED restricted stat(t) = 000000000000000000111111111111111111111111111111111111; device ['cuda']
- cylinder_seed1 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.238; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 63, 62, 57, 60, 54, 58, 54, 55, 52, 48, 50, 49, 45, 45, 44, 44, 39, 45, 45, 42, 40, 39, 39, 40, 41, 41, 42, 40, 43, 41, 39, 41, 43, 43]; SELECTED restricted stat(t) = 000000000000001000100111111111111101111111010111111111; device ['cuda']
- cylinder_seed1 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.248; U90_stat(t) = [64, 65, 64, 60, 64, 61, 64, 61, 61, 61, 65, 59, 65, 60, 60, 60, 62, 62, 61, 59, 55, 54, 50, 53, 46, 40, 37, 37, 37, 34, 33, 30, 29, 28, 28, 28, 25, 25, 26, 25, 24, 23, 20, 25, 24, 23, 20, 25, 23, 25, 23, 24, 24, 22]; SELECTED restricted stat(t) = 000000000000001000000000000000000000010101000000000000; device ['cuda']
- mobius_seed1 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.927; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 62, 60, 60, 58, 52, 51, 53, 51, 47, 49, 48, 46, 47, 48, 45, 43, 44, 47, 45, 46, 44, 43, 42, 44, 43, 43, 43, 43, 42, 43, 43, 43, 42, 42, 44]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- mobius_seed1 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.886; U90_stat(t) = [65, 65, 64, 65, 61, 62, 60, 62, 62, 65, 64, 65, 63, 61, 62, 61, 61, 59, 58, 56, 51, 47, 50, 43, 45, 39, 35, 34, 36, 35, 28, 28, 31, 26, 29, 25, 27, 22, 22, 23, 23, 20, 23, 22, 20, 20, 18, 24, 22, 22, 23, 22, 21, 20]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- torus_seed1 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.895; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 62, 60, 63, 64, 64, 60, 56, 54, 54, 51, 49, 51, 47, 45, 46, 45, 45, 44, 38, 38, 41, 42, 40, 39, 37, 36, 35, 33, 34, 33, 34, 34, 34, 34, 35, 33, 34, 31, 31, 32]; SELECTED restricted stat(t) = 000000000000101111111111111111111111111111111111111111; device ['cuda']
- torus_seed1 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.862; U90_stat(t) = [61, 64, 63, 61, 64, 57, 62, 65, 65, 65, 65, 65, 65, 64, 65, 63, 60, 60, 54, 45, 43, 38, 34, 35, 33, 33, 30, 24, 20, 17, 18, 15, 16, 15, 13, 12, 9, 10, 10, 10, 7, 7, 8, 6, 5, 7, 5, 6, 5, 5, 5, 5, 5, 4]; SELECTED restricted stat(t) = 000000000000000001111111111111111111111111111111111111; device ['cuda']
- klein_bottle_seed1 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.387; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 64, 60, 58, 54, 51, 51, 51, 50, 48, 49, 48, 43, 45, 45, 46, 43, 42, 41, 40, 41, 40, 37, 42, 37, 40, 38, 41, 38, 41, 39, 37, 39, 41, 39, 39, 39, 39]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- klein_bottle_seed1 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.480; U90_stat(t) = [59, 61, 60, 61, 60, 62, 59, 63, 65, 65, 65, 65, 65, 65, 64, 58, 58, 57, 53, 48, 49, 45, 36, 35, 32, 29, 29, 24, 23, 21, 20, 22, 17, 16, 17, 16, 14, 13, 15, 15, 16, 14, 14, 13, 14, 14, 13, 13, 14, 13, 12, 12, 13, 13]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- flat_grid_seed2 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.235; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 64, 65, 65, 65, 65, 65, 63, 63, 63, 63, 64, 59, 63, 61, 61, 60, 65, 60, 64, 63, 65, 64, 62, 65, 61, 61, 64, 61]; SELECTED restricted stat(t) = 000000000000001111111111111111111111111111111111111111; device ['cuda']
- flat_grid_seed2 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.450; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 64, 63, 62, 64, 65, 65, 62, 62, 65, 62, 59, 60, 61, 58, 58, 52, 53, 51, 45, 46, 46, 44, 42, 44, 43, 39, 38, 42, 40, 39, 41, 35, 33, 36, 36, 35, 35, 36, 33, 35, 37, 38, 37, 40, 37]; SELECTED restricted stat(t) = 000000000000000000100101111111111111111111111111111111; device ['cuda']
- cylinder_seed2 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.331; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 62, 57, 57, 57, 57, 56, 55, 53, 54, 53, 50, 49, 47, 50, 48, 46, 48, 50, 46, 45, 44, 47, 44, 43, 41, 41, 41, 43, 38, 37, 38, 37, 37, 41, 36]; SELECTED restricted stat(t) = 000000000000111111111111111111111111111111111111111111; device ['cuda']
- cylinder_seed2 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.403; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 63, 61, 64, 62, 62, 62, 56, 57, 53, 52, 56, 51, 47, 45, 40, 38, 35, 33, 34, 28, 28, 28, 25, 26, 23, 21, 22, 21, 17, 17, 17, 17, 19, 17, 19, 16, 16, 16, 16, 17, 15, 15, 15, 16]; SELECTED restricted stat(t) = 000000000000000010001000101111111111010110011010100011; device ['cuda']
- mobius_seed2 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.951; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 63, 60, 58, 55, 52, 50, 49, 50, 46, 45, 46, 47, 45, 43, 41, 43, 42, 39, 40, 42, 40, 40, 36, 38, 40, 40, 38, 41, 41, 42, 42, 40, 40, 42]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- mobius_seed2 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.921; U90_stat(t) = [65, 65, 65, 65, 64, 65, 65, 65, 65, 63, 62, 65, 65, 61, 63, 59, 60, 58, 53, 51, 53, 53, 50, 45, 44, 40, 42, 39, 35, 30, 29, 33, 28, 24, 24, 25, 24, 23, 22, 23, 23, 23, 24, 23, 22, 21, 20, 21, 20, 20, 19, 19, 24, 23]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- torus_seed2 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = -0.938; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 61, 58, 57, 56, 55, 54, 52, 49, 51, 49, 46, 46, 44, 42, 41, 39, 40, 40, 37, 35, 36, 35, 32, 31, 32, 33, 32, 30, 34, 34, 31, 29, 28, 30, 30, 30]; SELECTED restricted stat(t) = 000000000000111111111111111111111111111111111111111111; device ['cuda']
- torus_seed2 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = -0.936; U90_stat(t) = [65, 65, 65, 64, 63, 65, 64, 65, 65, 59, 65, 62, 65, 65, 61, 58, 60, 56, 54, 51, 45, 40, 39, 36, 33, 30, 24, 21, 20, 23, 13, 15, 10, 10, 10, 9, 9, 8, 8, 8, 6, 8, 5, 7, 7, 6, 7, 6, 7, 8, 7, 6, 5, 8]; SELECTED restricted stat(t) = 000000000000000000111111111111111111111111111111111111; device ['cuda']
- klein_bottle_seed2 `sae_batchtopk`: Spearman(U90_stat(t), raw margin(t)) = 0.899; U90_stat(t) = [65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 65, 62, 58, 55, 55, 53, 51, 51, 49, 46, 43, 43, 43, 42, 42, 42, 41, 43, 40, 42, 40, 39, 39, 39, 37, 39, 40, 39, 38, 37, 38, 36, 36, 39, 37, 38, 38]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']
- klein_bottle_seed2 `bsf_vanilla`: Spearman(U90_stat(t), raw margin(t)) = 0.889; U90_stat(t) = [65, 65, 64, 65, 65, 63, 64, 65, 64, 65, 63, 65, 65, 64, 64, 63, 54, 56, 54, 47, 51, 44, 41, 38, 33, 29, 25, 23, 21, 19, 17, 17, 16, 16, 14, 15, 15, 13, 14, 14, 15, 14, 14, 14, 14, 14, 13, 14, 14, 14, 14, 15, 14, 14]; SELECTED restricted stat(t) = 000000000000000000000000000000000000000000000000000000; device ['cuda']

## Flags

- **under_trained_fits**: 1710 fit(s) flagged under-trained (section 4.1)

## Interpretation choices (literal readings; flagged)

1. U90 is the number of units at which the greedy curve first reaches 90%, or 65 if it is not reached within 64 units (section 4.2); D90 = U90 x unit size also when not reached (65 for the SAE, 195 for the BSF).
2. RQ2 replicates (5.1): every behaviourally valid model (pre-registration 07 summary field 'valid') enters the compactness and D90 sign tests; only those whose raw own topology is SELECTED at the final checkpoint (pre-registration 07 summary q1.selected, i.e. pre-registration 02's analysis) count for 'PRESERVES in at least as many / more replicates'. Models with raw geometry absent are reported.
3. PRESERVES for a glued board (5.2) requires own topology SELECTED and own gluing (seam pair) SELECTED on the restricted reconstruction, literally, even where the raw seam pair is not SELECTED; a restricted test skipped for an empty support counts as not preserving.
4. Board aggregation (5.3): a direction 'favours' a featurizer iff the two-sided exact binomial sign test over untied models has p < 0.05 and that featurizer wins more models; fewer than 6 untied models is INSUFFICIENT and counts as 'TIE/not significant' in the decision table.
5. Quality failure Q (5.4): the decisive fits of a featurizer are its 15 final-checkpoint fits at the selected l with featurizer seed 0 (B3, behaviourally valid models); 'median held-out FVU' is over those fits and 'a majority flagged under-trained' is more than half of them. A plateau check that could not be computed counts as not flagged.
6. RQ4 (4.5, 5.5): SELECTED on the restricted reconstruction means own topology SELECTED by pre-registration 02 section 4.1 (global RSA), as for the raw formation step; statistical support primary, geometric secondary. F_raw is pre-registration 07's summary q2.formation_step. A skipped restricted test (empty support) counts as not SELECTED.
7. Lag is counted in positions of the model's sorted 54-checkpoint grid. NEVER (F_raw defined, F_feat undefined) is not within 1 checkpoint. In the SAE-vs-BSF sign test on |lag|, NEVER is larger than any finite |lag| and two NEVERs tie.
8. The raw RSA margin(t) of the descriptive Spearman correlation is the margin of geometry.raw in the featurizer files (the same node representations as pre-registration 07's; the point estimate is deterministic).
9. Featurizer seeds 1-2 (B4) are descriptive: the RQ2 table is recomputed with each of them in place of seed 0 and reported, never decisive.
10. Every outcome is also reported without the pre-registration 07 pilot-overlap models (flat_grid seed 0, torus seed 0); descriptive.
11. The RQ2 table is also reported over the models whose raw own topology is SELECTED only (compactness and D90 sign tests over those models); descriptive.
