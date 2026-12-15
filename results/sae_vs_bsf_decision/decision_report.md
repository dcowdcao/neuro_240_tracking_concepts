# Pre-registration 03 decision: SAE vs BSF (GPT-2 small, L7)

Pre-registration: docs/preregistration/03_sae_vs_bsf_concept_manifolds.md (FROZEN, tag prereg-03-frozen; Decisions at freeze; Amendment 1). Representation spaces (decision 10): `raw_activations`, `sae_batchtopk`, `bsf_vanilla`, `sae_pretrained_jb`.

Commit cf77302fd5361e42573f494be19fe8c84faad3ec, dirty tree: False. Metrics root: `results/featurizers_gpt2`. Text sources of the fits: {'openwebtext': 10, 'None': 98}.

## RQ2 (GPT-2): outcome

**E**: equivalent: no difference resolvable with these replicates. (decided by months, statistical capture; days replication: S; geometric capture (secondary): B2).

Boards: not run: deferred (decision 3 at freeze; pre-registration 05/07 map-forcing).

### Sparsity sweep (G1, featurizer seed 0) and selection

| l | space | held-out FVU | dead fraction | active dims | under-trained |
|---|---|---|---|---|---|
| 8 | sae_batchtopk | 0.190 | 0.004 | 23.996 | no |
| 8 | bsf_vanilla | 0.276 | 0.212 | 24.000 | no |
| 16 | sae_batchtopk | 0.151 | 0.003 | 47.974 | no |
| 16 | bsf_vanilla | 0.213 | 0.005 | 48.000 | no |
| 32 | sae_batchtopk | 0.116 | 0.004 | 95.866 | no |
| 32 | bsf_vanilla | 0.169 | 0.000 | 96.000 | no |

Selected l = 32 (1: smallest l meeting both bars for both featurizers; tau_FVU 0.2, tau_dead 0.1).

### Quality (row Q)

| space | held-out FVU per seed | median | > tau | under-trained per seed | majority |
|---|---|---|---|---|---|
| sae_batchtopk | 0.116, 0.116, 0.116 | 0.116 | no | no, no, no | no |
| bsf_vanilla | 0.169, 0.169, 0.169 | 0.169 | no | no, no, no | no |

### Decision table: months, statistical capture -> **E**

| seed | U90 SAE | U90 BSF | D90 SAE | D90 BSF | compactness | dimensions | raw circle | SAE preserves | BSF preserves |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 65 | 65 | 65 | 195 | TIE | SAE_LEANER | yes | no | yes |
| 1 | 65 | 65 | 65 | 195 | TIE | SAE_LEANER | yes | yes | yes |
| 2 | 65 | 65 | 65 | 195 | TIE | SAE_LEANER | yes | yes | no |

Aggregation: BSF_FEWER: 0/3 (–); SAE_FEWER: 0/3 (–); TIE: 3/3 (ALL); BSF_LEANER: 0/3 (–); SAE_LEANER: 3/3 (ALL); TIE: 0/3 (–). PRESERVES over valid replicates: {'batchtopk_sae': 2, 'vanilla_bsf': 2}. Qualifiers: {'majority_only_patterns': [], 'preserves_only_in': {'0': 'bsf', '2': 'sae'}}.

### Decision table: months, geometric capture -> **B2**

| seed | U90 SAE | U90 BSF | D90 SAE | D90 BSF | compactness | dimensions | raw circle | SAE preserves | BSF preserves |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 65 | 44 | 65 | 132 | BSF_FEWER | SAE_LEANER | yes | yes | yes |
| 1 | 65 | 44 | 65 | 132 | BSF_FEWER | SAE_LEANER | yes | yes | yes |
| 2 | 65 | 41 | 65 | 123 | BSF_FEWER | SAE_LEANER | yes | yes | no |

Aggregation: BSF_FEWER: 3/3 (ALL); SAE_FEWER: 0/3 (–); TIE: 0/3 (–); BSF_LEANER: 0/3 (–); SAE_LEANER: 3/3 (ALL); TIE: 0/3 (–). PRESERVES over valid replicates: {'batchtopk_sae': 3, 'vanilla_bsf': 2}. Qualifiers: {'majority_only_patterns': [], 'preserves_only_in': {'2': 'sae'}}.

### Decision table: days_of_week, statistical capture -> **S**

| seed | U90 SAE | U90 BSF | D90 SAE | D90 BSF | compactness | dimensions | raw circle | SAE preserves | BSF preserves |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 65 | 65 | 65 | 195 | TIE | SAE_LEANER | yes | yes | no |
| 1 | 65 | 65 | 65 | 195 | TIE | SAE_LEANER | yes | yes | yes |
| 2 | 65 | 65 | 65 | 195 | TIE | SAE_LEANER | yes | yes | yes |

Aggregation: BSF_FEWER: 0/3 (–); SAE_FEWER: 0/3 (–); TIE: 3/3 (ALL); BSF_LEANER: 0/3 (–); SAE_LEANER: 3/3 (ALL); TIE: 0/3 (–). PRESERVES over valid replicates: {'batchtopk_sae': 3, 'vanilla_bsf': 2}. Qualifiers: {'majority_only_patterns': [], 'preserves_only_in': {'0': 'sae'}}.

### Decision table: days_of_week, geometric capture -> **B2**

| seed | U90 SAE | U90 BSF | D90 SAE | D90 BSF | compactness | dimensions | raw circle | SAE preserves | BSF preserves |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 54 | 45 | 54 | 135 | BSF_FEWER | SAE_LEANER | yes | yes | no |
| 1 | 65 | 40 | 65 | 120 | BSF_FEWER | SAE_LEANER | yes | yes | yes |
| 2 | 65 | 46 | 65 | 138 | BSF_FEWER | SAE_LEANER | yes | yes | yes |

Aggregation: BSF_FEWER: 3/3 (ALL); SAE_FEWER: 0/3 (–); TIE: 0/3 (–); BSF_LEANER: 0/3 (–); SAE_LEANER: 3/3 (ALL); TIE: 0/3 (–). PRESERVES over valid replicates: {'batchtopk_sae': 3, 'vanilla_bsf': 2}. Qualifiers: {'majority_only_patterns': [], 'preserves_only_in': {'0': 'sae'}}.

### Base-model metrics per featurizer and seed (every number)


**batchtopk_sae|seed0 (`sae_batchtopk`), months**: FVU on concept prompts 0.311; U90 stat –, geom –; PCA dims 8; random dictionary mean U90 –; stat curve [0.097, 0.172, 0.229, 0.279, 0.322, 0.358, 0.396, 0.429, 0.458, 0.486, 0.51, 0.535, 0.557, 0.574, 0.589, 0.603, 0.616, 0.629, 0.64, 0.652, 0.662, 0.672, 0.682, 0.69, 0.698, 0.706, 0.713, 0.72, 0.726, 0.731, 0.737, 0.742, 0.748, 0.753, 0.758, 0.762, 0.767, 0.771, 0.775, 0.778, 0.782, 0.785, 0.788, 0.792, 0.795, 0.797, 0.8, 0.802, 0.804, 0.806, 0.808, 0.81, 0.812, 0.814, 0.816, 0.817, 0.819, 0.82, 0.822, 0.823, 0.824, 0.826, 0.827, 0.828]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| full_reconstruction | 0.711 | 0.000 | -0.034 | 0.012 | 10.396 | 0.001 | no | yes/no/yes |
| restricted_to_geometric_support | 0.718 | 0.000 | 0.019 | 0.063 | 10.499 | 0.001 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.726 | 0.000 | -0.003 | 0.048 | 11.300 | 0.001 | no | yes/no/yes |

theta_max (deg): probe_plane__statistical_support: 51.878, probe_plane__geometric_support: 51.878, encoding_plane__statistical_support: 47.448, encoding_plane__geometric_support: 47.448; ridge alpha 1000.0

**batchtopk_sae|seed0 (`sae_batchtopk`), days_of_week**: FVU on concept prompts 0.345; U90 stat –, geom 54; PCA dims 5; random dictionary mean U90 –; stat curve [0.153, 0.302, 0.408, 0.482, 0.524, 0.56, 0.587, 0.611, 0.634, 0.655, 0.673, 0.692, 0.704, 0.716, 0.725, 0.735, 0.743, 0.75, 0.757, 0.763, 0.769, 0.775, 0.781, 0.786, 0.791, 0.795, 0.799, 0.802, 0.806, 0.809, 0.812, 0.815, 0.818, 0.82, 0.823, 0.825, 0.827, 0.829, 0.831, 0.832, 0.834, 0.836, 0.837, 0.838, 0.84, 0.841, 0.842, 0.844, 0.845, 0.846, 0.847, 0.848, 0.849, 0.85, 0.851, 0.851, 0.852, 0.853, 0.854, 0.854, 0.855, 0.855, 0.856, 0.856]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| full_reconstruction | 0.857 | 0.003 | 0.097 | 0.156 | 6.674 | 0.003 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.867 | 0.003 | 0.120 | 0.155 | 5.981 | 0.003 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.848 | 0.003 | 0.117 | 0.160 | 4.149 | 0.003 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 59.952, probe_plane__geometric_support: 59.952, encoding_plane__statistical_support: 40.216, encoding_plane__geometric_support: 40.216; ridge alpha 0.1

**vanilla_bsf|seed0 (`bsf_vanilla`), months**: FVU on concept prompts 0.420; U90 stat –, geom 44; PCA dims 8; random dictionary mean U90 –; stat curve [0.117, 0.206, 0.276, 0.337, 0.386, 0.428, 0.464, 0.493, 0.52, 0.547, 0.57, 0.592, 0.607, 0.621, 0.634, 0.646, 0.658, 0.668, 0.677, 0.684, 0.692, 0.699, 0.706, 0.712, 0.716, 0.721, 0.725, 0.729, 0.734, 0.738, 0.741, 0.745, 0.749, 0.752, 0.755, 0.757, 0.759, 0.761, 0.763, 0.764, 0.765, 0.766, 0.767, 0.768, 0.769, 0.77, 0.771, 0.772, 0.773, 0.773, 0.774, 0.775, 0.776, 0.776, 0.777, 0.778, 0.778, 0.779, 0.78, 0.78, 0.781, 0.781, 0.782, 0.783]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| full_reconstruction | 0.729 | 0.000 | 0.040 | 0.110 | 10.046 | 0.001 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.721 | 0.000 | 0.036 | 0.093 | 8.974 | 0.001 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.743 | 0.000 | 0.066 | 0.123 | 9.348 | 0.001 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 84.212, probe_plane__geometric_support: 84.212, encoding_plane__statistical_support: 81.915, encoding_plane__geometric_support: 81.915; ridge alpha 1000.0

**vanilla_bsf|seed0 (`bsf_vanilla`), days_of_week**: FVU on concept prompts 0.501; U90 stat –, geom 45; PCA dims 5; random dictionary mean U90 –; stat curve [0.184, 0.257, 0.319, 0.377, 0.429, 0.466, 0.491, 0.51, 0.529, 0.546, 0.562, 0.576, 0.59, 0.602, 0.612, 0.622, 0.63, 0.637, 0.644, 0.651, 0.657, 0.663, 0.668, 0.672, 0.676, 0.68, 0.683, 0.686, 0.689, 0.692, 0.694, 0.697, 0.699, 0.701, 0.703, 0.705, 0.707, 0.708, 0.71, 0.712, 0.713, 0.715, 0.716, 0.718, 0.719, 0.72, 0.721, 0.723, 0.724, 0.725, 0.726, 0.727, 0.728, 0.729, 0.73, 0.73, 0.731, 0.732, 0.733, 0.734, 0.734, 0.735, 0.736, 0.736]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| full_reconstruction | 0.751 | 0.003 | -0.054 | 0.098 | 14.550 | 0.003 | no | yes/no/yes |
| restricted_to_geometric_support | 0.771 | 0.003 | -0.048 | 0.091 | 12.283 | 0.003 | no | yes/no/yes |
| restricted_to_statistical_support | 0.732 | 0.003 | -0.073 | 0.050 | 11.177 | 0.003 | no | yes/no/yes |

theta_max (deg): probe_plane__statistical_support: 69.703, probe_plane__geometric_support: 69.703, encoding_plane__statistical_support: 60.310, encoding_plane__geometric_support: 60.310; ridge alpha 0.1

**batchtopk_sae|seed1 (`sae_batchtopk`), months**: FVU on concept prompts 0.308; U90 stat –, geom –; PCA dims 8; random dictionary mean U90 –; stat curve [0.057, 0.115, 0.164, 0.204, 0.242, 0.277, 0.312, 0.343, 0.37, 0.397, 0.42, 0.442, 0.462, 0.481, 0.5, 0.516, 0.53, 0.544, 0.558, 0.571, 0.584, 0.596, 0.608, 0.619, 0.63, 0.639, 0.648, 0.656, 0.664, 0.671, 0.678, 0.684, 0.69, 0.696, 0.702, 0.708, 0.713, 0.719, 0.724, 0.729, 0.735, 0.739, 0.744, 0.748, 0.753, 0.757, 0.761, 0.764, 0.767, 0.771, 0.774, 0.777, 0.78, 0.783, 0.786, 0.789, 0.792, 0.795, 0.798, 0.8, 0.803, 0.805, 0.808, 0.81]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| full_reconstruction | 0.741 | 0.000 | -0.027 | 0.020 | 11.093 | 0.001 | no | yes/no/yes |
| restricted_to_geometric_support | 0.761 | 0.000 | 0.010 | 0.050 | 9.622 | 0.001 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.768 | 0.000 | 0.034 | 0.077 | 9.758 | 0.001 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 59.395, probe_plane__geometric_support: 59.395, encoding_plane__statistical_support: 57.789, encoding_plane__geometric_support: 57.789; ridge alpha 1000.0

**batchtopk_sae|seed1 (`sae_batchtopk`), days_of_week**: FVU on concept prompts 0.353; U90 stat –, geom –; PCA dims 5; random dictionary mean U90 –; stat curve [0.073, 0.137, 0.192, 0.24, 0.283, 0.318, 0.354, 0.386, 0.417, 0.448, 0.478, 0.509, 0.529, 0.547, 0.562, 0.574, 0.587, 0.599, 0.61, 0.621, 0.632, 0.644, 0.656, 0.665, 0.675, 0.685, 0.692, 0.698, 0.705, 0.712, 0.717, 0.723, 0.728, 0.733, 0.738, 0.742, 0.747, 0.751, 0.755, 0.759, 0.762, 0.765, 0.769, 0.772, 0.774, 0.777, 0.78, 0.782, 0.785, 0.787, 0.789, 0.791, 0.792, 0.793, 0.795, 0.796, 0.797, 0.799, 0.8, 0.801, 0.802, 0.803, 0.804, 0.805]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| full_reconstruction | 0.761 | 0.003 | 0.059 | 0.124 | 11.350 | 0.003 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.838 | 0.003 | 0.115 | 0.171 | 13.359 | 0.003 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.809 | 0.003 | 0.122 | 0.181 | 11.756 | 0.003 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 74.467, probe_plane__geometric_support: 74.467, encoding_plane__statistical_support: 64.401, encoding_plane__geometric_support: 64.401; ridge alpha 0.1

**vanilla_bsf|seed1 (`bsf_vanilla`), months**: FVU on concept prompts 0.426; U90 stat –, geom 44; PCA dims 8; random dictionary mean U90 –; stat curve [0.151, 0.234, 0.288, 0.333, 0.371, 0.405, 0.435, 0.461, 0.486, 0.51, 0.532, 0.554, 0.574, 0.592, 0.611, 0.629, 0.646, 0.659, 0.667, 0.675, 0.682, 0.689, 0.695, 0.701, 0.707, 0.711, 0.715, 0.72, 0.723, 0.726, 0.729, 0.732, 0.734, 0.737, 0.739, 0.741, 0.743, 0.745, 0.747, 0.748, 0.75, 0.751, 0.752, 0.754, 0.755, 0.756, 0.757, 0.758, 0.759, 0.76, 0.761, 0.762, 0.763, 0.764, 0.765, 0.766, 0.766, 0.767, 0.768, 0.769, 0.769, 0.77, 0.771, 0.771]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| full_reconstruction | 0.710 | 0.000 | 0.043 | 0.112 | 9.943 | 0.001 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.665 | 0.000 | 0.121 | 0.156 | 10.063 | 0.001 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.704 | 0.000 | 0.068 | 0.121 | 9.607 | 0.001 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 57.384, probe_plane__geometric_support: 57.384, encoding_plane__statistical_support: 58.190, encoding_plane__geometric_support: 58.190; ridge alpha 1000.0

**vanilla_bsf|seed1 (`bsf_vanilla`), days_of_week**: FVU on concept prompts 0.493; U90 stat –, geom 40; PCA dims 5; random dictionary mean U90 –; stat curve [0.22, 0.297, 0.354, 0.402, 0.442, 0.48, 0.514, 0.542, 0.563, 0.582, 0.601, 0.619, 0.634, 0.648, 0.661, 0.673, 0.683, 0.688, 0.692, 0.696, 0.699, 0.702, 0.705, 0.707, 0.709, 0.712, 0.714, 0.716, 0.718, 0.72, 0.722, 0.723, 0.725, 0.726, 0.728, 0.729, 0.73, 0.731, 0.733, 0.734, 0.735, 0.736, 0.737, 0.738, 0.739, 0.74, 0.741, 0.741, 0.742, 0.743, 0.744, 0.745, 0.745, 0.746, 0.747, 0.747, 0.748, 0.748, 0.749, 0.75, 0.75, 0.751, 0.751, 0.752]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| full_reconstruction | 0.819 | 0.003 | 0.132 | 0.165 | 13.857 | 0.003 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.848 | 0.003 | 0.127 | 0.183 | 15.598 | 0.003 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.838 | 0.003 | 0.121 | 0.147 | 12.744 | 0.003 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 71.549, probe_plane__geometric_support: 71.549, encoding_plane__statistical_support: 65.438, encoding_plane__geometric_support: 65.438; ridge alpha 0.1

**batchtopk_sae|seed2 (`sae_batchtopk`), months**: FVU on concept prompts 0.306; U90 stat –, geom –; PCA dims 8; random dictionary mean U90 –; stat curve [0.093, 0.171, 0.233, 0.292, 0.336, 0.374, 0.406, 0.434, 0.462, 0.485, 0.508, 0.528, 0.547, 0.564, 0.581, 0.598, 0.614, 0.629, 0.643, 0.656, 0.668, 0.678, 0.688, 0.696, 0.704, 0.712, 0.72, 0.725, 0.73, 0.735, 0.74, 0.744, 0.749, 0.754, 0.758, 0.762, 0.766, 0.77, 0.774, 0.778, 0.781, 0.785, 0.788, 0.791, 0.794, 0.798, 0.801, 0.804, 0.806, 0.809, 0.812, 0.814, 0.816, 0.819, 0.821, 0.823, 0.826, 0.828, 0.83, 0.832, 0.834, 0.835, 0.837, 0.838]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| full_reconstruction | 0.707 | 0.000 | -0.007 | 0.063 | 11.974 | 0.001 | no | yes/no/yes |
| restricted_to_geometric_support | 0.697 | 0.000 | 0.031 | 0.076 | 12.719 | 0.001 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.717 | 0.000 | 0.039 | 0.087 | 11.559 | 0.001 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 53.183, probe_plane__geometric_support: 53.078, encoding_plane__statistical_support: 51.668, encoding_plane__geometric_support: 50.481; ridge alpha 1000.0

**batchtopk_sae|seed2 (`sae_batchtopk`), days_of_week**: FVU on concept prompts 0.351; U90 stat –, geom –; PCA dims 5; random dictionary mean U90 –; stat curve [0.154, 0.284, 0.357, 0.391, 0.42, 0.444, 0.469, 0.491, 0.511, 0.53, 0.549, 0.566, 0.581, 0.596, 0.61, 0.623, 0.636, 0.649, 0.658, 0.667, 0.675, 0.684, 0.691, 0.698, 0.705, 0.711, 0.717, 0.723, 0.727, 0.732, 0.737, 0.741, 0.745, 0.75, 0.754, 0.758, 0.761, 0.765, 0.768, 0.772, 0.775, 0.778, 0.781, 0.784, 0.787, 0.789, 0.791, 0.793, 0.795, 0.797, 0.799, 0.8, 0.802, 0.804, 0.805, 0.807, 0.808, 0.81, 0.811, 0.812, 0.813, 0.814, 0.815, 0.816]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| full_reconstruction | 0.780 | 0.003 | 0.077 | 0.124 | 14.125 | 0.003 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.790 | 0.003 | 0.094 | 0.142 | 16.577 | 0.003 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.809 | 0.003 | 0.122 | 0.141 | 10.651 | 0.003 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 70.970, probe_plane__geometric_support: 70.970, encoding_plane__statistical_support: 55.066, encoding_plane__geometric_support: 55.066; ridge alpha 0.1

**vanilla_bsf|seed2 (`bsf_vanilla`), months**: FVU on concept prompts 0.407; U90 stat –, geom 41; PCA dims 8; random dictionary mean U90 –; stat curve [0.128, 0.246, 0.309, 0.361, 0.406, 0.447, 0.485, 0.516, 0.542, 0.565, 0.583, 0.6, 0.615, 0.629, 0.644, 0.657, 0.669, 0.679, 0.689, 0.698, 0.706, 0.713, 0.72, 0.726, 0.73, 0.733, 0.736, 0.74, 0.742, 0.745, 0.747, 0.749, 0.751, 0.753, 0.755, 0.756, 0.758, 0.759, 0.761, 0.762, 0.763, 0.765, 0.766, 0.767, 0.768, 0.769, 0.77, 0.772, 0.773, 0.774, 0.775, 0.776, 0.777, 0.777, 0.778, 0.779, 0.78, 0.78, 0.781, 0.782, 0.782, 0.783, 0.784, 0.784]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| full_reconstruction | 0.662 | 0.000 | -0.066 | 0.001 | 8.795 | 0.001 | no | yes/no/yes |
| restricted_to_geometric_support | 0.611 | 0.000 | -0.088 | -0.033 | 9.158 | 0.001 | no | yes/no/yes |
| restricted_to_statistical_support | 0.658 | 0.000 | -0.064 | 0.000 | 7.405 | 0.001 | no | yes/no/yes |

theta_max (deg): probe_plane__statistical_support: 78.552, probe_plane__geometric_support: 78.552, encoding_plane__statistical_support: 79.583, encoding_plane__geometric_support: 79.583; ridge alpha 1000.0

**vanilla_bsf|seed2 (`bsf_vanilla`), days_of_week**: FVU on concept prompts 0.488; U90 stat –, geom 46; PCA dims 5; random dictionary mean U90 –; stat curve [0.104, 0.186, 0.262, 0.336, 0.391, 0.433, 0.472, 0.509, 0.529, 0.549, 0.568, 0.585, 0.602, 0.617, 0.632, 0.644, 0.651, 0.657, 0.662, 0.666, 0.67, 0.674, 0.677, 0.68, 0.682, 0.685, 0.687, 0.69, 0.692, 0.694, 0.696, 0.697, 0.699, 0.701, 0.703, 0.705, 0.706, 0.708, 0.71, 0.711, 0.713, 0.714, 0.716, 0.717, 0.719, 0.72, 0.721, 0.722, 0.724, 0.725, 0.726, 0.727, 0.728, 0.729, 0.73, 0.731, 0.732, 0.732, 0.733, 0.734, 0.735, 0.736, 0.736, 0.737]

| variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|
| raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| full_reconstruction | 0.790 | 0.003 | 0.147 | 0.227 | 6.898 | 0.003 | yes | yes/yes/yes |
| restricted_to_geometric_support | 0.838 | 0.003 | 0.185 | 0.250 | 10.074 | 0.003 | yes | yes/yes/yes |
| restricted_to_statistical_support | 0.799 | 0.003 | 0.135 | 0.226 | 12.091 | 0.003 | yes | yes/yes/yes |

theta_max (deg): probe_plane__statistical_support: 80.458, probe_plane__geometric_support: 80.458, encoding_plane__statistical_support: 75.479, encoding_plane__geometric_support: 75.479; ridge alpha 0.1

## Pretrained reference `sae_pretrained_jb` (descriptive (decision 9))

| concept | U90 stat | U90 geom | preserves stat | preserves geom | raw circle | PCA dims |
|---|---|---|---|---|---|---|
| months | 12 | 13 | no | no | yes | 8 |
| days_of_week | 65 | 6 | no | yes | yes | 5 |

## RQ4 (GPT-2 fine-tuning trajectories)

Rule applies: no (moved gate conditions under Amendment 3: none). TRACKS labels: not assigned: decision 6 fits seed 0 only (5.5 needs 3 seeds). Featurizer-space swap metrics computed: yes. B_feat: {'batchtopk_sae|statistical|april_august': -0.008051884650599899, 'batchtopk_sae|statistical|tuesday_friday': 0.04147072652618708, 'batchtopk_sae|geometric|april_august': 0.01112533865806951, 'batchtopk_sae|geometric|tuesday_friday': 0.001963600379986537, 'vanilla_bsf|statistical|april_august': 0.01883242506083349, 'vanilla_bsf|statistical|tuesday_friday': 0.04634356557823446, 'vanilla_bsf|geometric|april_august': 0.03336287449140564, 'vanilla_bsf|geometric|tuesday_friday': 0.007589086890593169}. Boards: not run: deferred (decision 3 at freeze).

### Noise bands (pooled controls, decision 7 | null chain, decision 8)

| space | concept | metric | controls pooled | month controls | day controls | null chain |
|---|---|---|---|---|---|---|
| sae_batchtopk | months | heldout_fvu | [0.102, 0.114] | [0.102, 0.114] | [0.104, 0.112] | [0.109, 0.115] |
| sae_batchtopk | months | dead_fraction | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |
| sae_batchtopk | months | U90_statistical | [52.000, 65.000] | [52.000, 65.000] | [65.000, 65.000] | [65.000, 65.000] |
| sae_batchtopk | months | D90_statistical | [52.000, 65.000] | [52.000, 65.000] | [65.000, 65.000] | [65.000, 65.000] |
| sae_batchtopk | months | U90_geometric | [35.000, 64.000] | [35.000, 57.000] | [44.000, 64.000] | [51.000, 65.000] |
| sae_batchtopk | months | D90_geometric | [35.000, 64.000] | [35.000, 57.000] | [44.000, 64.000] | [51.000, 65.000] |
| sae_batchtopk | months | support_stability_statistical | [0.611, 0.882] | [0.611, 0.882] | [0.662, 0.882] | [0.620, 0.882] |
| sae_batchtopk | months | support_stability_geometric | [0.500, 0.806] | [0.500, 0.806] | [0.588, 0.778] | [0.554, 0.803] |
| sae_batchtopk | months | theta_max_probe_plane_statistical | [48.964, 71.263] | [48.964, 71.263] | [49.281, 66.507] | [50.045, 52.059] |
| sae_batchtopk | months | theta_max_encoding_plane_statistical | [43.809, 47.353] | [43.809, 47.353] | [44.546, 46.848] | [46.429, 47.433] |
| sae_batchtopk | months | theta_max_probe_plane_geometric | [48.964, 74.096] | [48.964, 71.263] | [49.281, 74.096] | [50.045, 52.059] |
| sae_batchtopk | months | theta_max_encoding_plane_geometric | [43.809, 59.728] | [43.809, 47.353] | [44.546, 59.728] | [46.429, 47.433] |
| sae_batchtopk | months | S_feat_statistical | [-0.039, 0.022] | [-0.039, 0.017] | [-0.029, 0.022] | [-0.052, -0.021] |
| sae_batchtopk | months | S_feat_geometric | [-0.049, 0.022] | [-0.049, 0.022] | [-0.017, 0.020] | [-0.033, -0.015] |
| sae_batchtopk | months | max_per_month_fraction_statistical | [-0.016, 0.123] | [0.055, 0.123] | [-0.016, 0.044] | [-0.026, -0.008] |
| sae_batchtopk | months | max_per_month_fraction_geometric | [-0.000, 0.138] | [0.041, 0.138] | [-0.000, 0.050] | [-0.019, 0.011] |
| sae_batchtopk | months | circle_present_restricted_statistical | [False, True] | [False, True] | [False, True] | [True] |
| sae_batchtopk | months | circle_present_restricted_geometric | [True] | [True] | [True] | [True] |
| sae_batchtopk | months | circle_present_full_reconstruction | [False, True] | [False, True] | [False] | [False, True] |
| sae_batchtopk | months | circle_present_raw | [False, True] | [False, True] | [False, True] | [True] |
| sae_batchtopk | days_of_week | heldout_fvu | [0.102, 0.114] | [0.102, 0.114] | [0.104, 0.112] | [0.109, 0.115] |
| sae_batchtopk | days_of_week | dead_fraction | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |
| sae_batchtopk | days_of_week | U90_statistical | [58.000, 65.000] | [65.000, 65.000] | [58.000, 65.000] | [65.000, 65.000] |
| sae_batchtopk | days_of_week | D90_statistical | [58.000, 65.000] | [65.000, 65.000] | [58.000, 65.000] | [65.000, 65.000] |
| sae_batchtopk | days_of_week | U90_geometric | [34.000, 52.000] | [34.000, 50.000] | [34.000, 52.000] | [37.000, 46.000] |
| sae_batchtopk | days_of_week | D90_geometric | [34.000, 52.000] | [34.000, 50.000] | [34.000, 52.000] | [37.000, 46.000] |
| sae_batchtopk | days_of_week | support_stability_statistical | [0.455, 0.829] | [0.620, 0.829] | [0.455, 0.753] | [0.662, 0.829] |
| sae_batchtopk | days_of_week | support_stability_geometric | [0.413, 0.705] | [0.525, 0.705] | [0.413, 0.635] | [0.559, 0.667] |
| sae_batchtopk | days_of_week | theta_max_probe_plane_statistical | [43.412, 71.492] | [43.412, 60.218] | [44.562, 71.492] | [59.392, 59.792] |
| sae_batchtopk | days_of_week | theta_max_encoding_plane_statistical | [36.632, 64.171] | [36.632, 39.560] | [39.934, 64.171] | [36.268, 38.992] |
| sae_batchtopk | days_of_week | theta_max_probe_plane_geometric | [43.412, 71.492] | [43.412, 60.218] | [44.562, 71.492] | [59.392, 59.792] |
| sae_batchtopk | days_of_week | theta_max_encoding_plane_geometric | [36.632, 64.171] | [36.632, 39.560] | [39.934, 64.171] | [36.268, 38.992] |
| sae_batchtopk | days_of_week | S_feat_statistical | [-0.041, 0.019] | [-0.021, 0.013] | [-0.041, 0.019] | [0.011, 0.018] |
| sae_batchtopk | days_of_week | S_feat_geometric | [-0.036, 0.022] | [-0.020, 0.012] | [-0.036, 0.022] | [-0.018, -0.003] |
| sae_batchtopk | days_of_week | max_per_month_fraction_statistical | [-0.024, 0.042] | [0.005, 0.042] | [-0.024, 0.020] | [0.030, 0.041] |
| sae_batchtopk | days_of_week | max_per_month_fraction_geometric | [-0.028, 0.037] | [-0.009, 0.037] | [-0.028, 0.033] | [-0.017, 0.002] |
| sae_batchtopk | days_of_week | circle_present_restricted_statistical | [True] | [True] | [True] | [True] |
| sae_batchtopk | days_of_week | circle_present_restricted_geometric | [False, True] | [True] | [False, True] | [True] |
| sae_batchtopk | days_of_week | circle_present_full_reconstruction | [True] | [True] | [True] | [True] |
| sae_batchtopk | days_of_week | circle_present_raw | [False, True] | [True] | [False, True] | [True] |
| bsf_vanilla | months | heldout_fvu | [0.157, 0.167] | [0.157, 0.167] | [0.158, 0.165] | [0.165, 0.168] |
| bsf_vanilla | months | dead_fraction | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |
| bsf_vanilla | months | U90_statistical | [65.000, 65.000] | [65.000, 65.000] | [65.000, 65.000] | [65.000, 65.000] |
| bsf_vanilla | months | D90_statistical | [195.000, 195.000] | [195.000, 195.000] | [195.000, 195.000] | [195.000, 195.000] |
| bsf_vanilla | months | U90_geometric | [22.000, 41.000] | [22.000, 35.000] | [28.000, 41.000] | [35.000, 43.000] |
| bsf_vanilla | months | D90_geometric | [66.000, 123.000] | [66.000, 105.000] | [84.000, 123.000] | [105.000, 129.000] |
| bsf_vanilla | months | support_stability_statistical | [0.620, 0.803] | [0.620, 0.778] | [0.684, 0.803] | [0.600, 0.803] |
| bsf_vanilla | months | support_stability_geometric | [0.435, 0.756] | [0.435, 0.756] | [0.531, 0.700] | [0.463, 0.642] |
| bsf_vanilla | months | theta_max_probe_plane_statistical | [64.233, 82.415] | [64.233, 80.511] | [67.443, 82.415] | [64.841, 79.576] |
| bsf_vanilla | months | theta_max_encoding_plane_statistical | [61.682, 78.040] | [61.682, 77.446] | [66.075, 78.040] | [62.907, 77.754] |
| bsf_vanilla | months | theta_max_probe_plane_geometric | [64.233, 82.415] | [64.233, 80.511] | [67.443, 82.415] | [64.841, 79.576] |
| bsf_vanilla | months | theta_max_encoding_plane_geometric | [61.682, 78.040] | [61.682, 77.446] | [66.075, 78.040] | [62.907, 77.754] |
| bsf_vanilla | months | S_feat_statistical | [-0.085, 0.017] | [-0.085, -0.016] | [-0.015, 0.017] | [-0.013, -0.004] |
| bsf_vanilla | months | S_feat_geometric | [-0.081, 0.081] | [-0.081, 0.022] | [-0.014, 0.081] | [-0.019, 0.011] |
| bsf_vanilla | months | max_per_month_fraction_statistical | [-0.000, 0.082] | [-0.000, 0.082] | [0.004, 0.031] | [-0.005, 0.019] |
| bsf_vanilla | months | max_per_month_fraction_geometric | [-0.009, 0.180] | [0.026, 0.168] | [-0.009, 0.180] | [0.005, 0.033] |
| bsf_vanilla | months | circle_present_restricted_statistical | [False, True] | [False, True] | [False, True] | [True] |
| bsf_vanilla | months | circle_present_restricted_geometric | [False, True] | [False, True] | [True] | [True] |
| bsf_vanilla | months | circle_present_full_reconstruction | [False, True] | [False, True] | [False, True] | [True] |
| bsf_vanilla | months | circle_present_raw | [False, True] | [False, True] | [False, True] | [True] |
| bsf_vanilla | days_of_week | heldout_fvu | [0.157, 0.167] | [0.157, 0.167] | [0.158, 0.165] | [0.165, 0.168] |
| bsf_vanilla | days_of_week | dead_fraction | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] | [0.000, 0.000] |
| bsf_vanilla | days_of_week | U90_statistical | [47.000, 65.000] | [65.000, 65.000] | [47.000, 65.000] | [65.000, 65.000] |
| bsf_vanilla | days_of_week | D90_statistical | [141.000, 195.000] | [195.000, 195.000] | [141.000, 195.000] | [195.000, 195.000] |
| bsf_vanilla | days_of_week | U90_geometric | [18.000, 42.000] | [30.000, 41.000] | [18.000, 42.000] | [37.000, 42.000] |
| bsf_vanilla | days_of_week | D90_geometric | [54.000, 126.000] | [90.000, 123.000] | [54.000, 126.000] | [111.000, 126.000] |
| bsf_vanilla | days_of_week | support_stability_statistical | [0.438, 0.730] | [0.471, 0.730] | [0.438, 0.662] | [0.506, 0.829] |
| bsf_vanilla | days_of_week | support_stability_geometric | [0.382, 0.700] | [0.382, 0.700] | [0.400, 0.642] | [0.431, 0.776] |
| bsf_vanilla | days_of_week | theta_max_probe_plane_statistical | [60.019, 74.176] | [60.019, 73.861] | [61.888, 74.176] | [69.032, 78.624] |
| bsf_vanilla | days_of_week | theta_max_encoding_plane_statistical | [59.254, 73.765] | [59.254, 73.765] | [61.736, 66.848] | [60.397, 75.872] |
| bsf_vanilla | days_of_week | theta_max_probe_plane_geometric | [60.019, 74.176] | [60.019, 73.861] | [61.888, 74.176] | [69.032, 78.624] |
| bsf_vanilla | days_of_week | theta_max_encoding_plane_geometric | [59.254, 73.765] | [59.254, 73.765] | [61.736, 66.848] | [60.397, 75.872] |
| bsf_vanilla | days_of_week | S_feat_statistical | [-0.078, 0.090] | [-0.078, 0.044] | [-0.004, 0.090] | [0.001, 0.028] |
| bsf_vanilla | days_of_week | S_feat_geometric | [-0.111, 0.041] | [-0.111, 0.031] | [-0.034, 0.041] | [-0.281, -0.018] |
| bsf_vanilla | days_of_week | max_per_month_fraction_statistical | [-0.074, 0.118] | [-0.074, 0.052] | [0.000, 0.118] | [0.005, 0.046] |
| bsf_vanilla | days_of_week | max_per_month_fraction_geometric | [-0.110, 0.066] | [-0.110, 0.062] | [-0.032, 0.066] | [-0.142, 0.008] |
| bsf_vanilla | days_of_week | circle_present_restricted_statistical | [False, True] | [False, True] | [True] | [False, True] |
| bsf_vanilla | days_of_week | circle_present_restricted_geometric | [True] | [True] | [True] | [False, True] |
| bsf_vanilla | days_of_week | circle_present_full_reconstruction | [True] | [True] | [True] | [True] |
| bsf_vanilla | days_of_week | circle_present_raw | [False, True] | [True] | [False, True] | [True] |

### G5_chain__T-lora4__april_august (treatment (decision 6)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.111 | 0.000 | 65 | 65 | 65 | 65 | 0.803 | 0.684 | 69.478 | 42.813 | 69.478 | 42.813 | 0.226 | 0.224 | 0.301 | 0.279 | yes | yes | yes | yes | U90_geometric, D90_geometric, theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.106 | 0.000 | 65 | 65 | 62 | 62 | 0.641 | 0.575 | 67.268 | 43.087 | 67.268 | 43.087 | 0.350 | 0.345 | 0.415 | 0.418 | no | yes | yes | yes | theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 57 | 57 | 0.620 | 0.551 | 67.396 | 45.238 | 80.359 | 63.380 | 0.362 | 0.373 | 0.371 | 0.381 | yes | yes | yes | yes | theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.648 | 0.000 | 0.072 | 0.099 | 12.679 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.619 | 0.000 | 0.035 | 0.056 | 23.332 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.630 | 0.000 | 0.095 | 0.138 | 23.758 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.619 | 0.000 | 0.035 | 0.055 | 25.916 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.397 | 0.001 | 0.143 | 0.167 | 23.857 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.417 | 0.001 | 0.130 | 0.160 | 30.111 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.389 | 0.000 | 0.136 | 0.154 | 40.979 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.414 | 0.001 | 0.160 | 0.185 | 47.212 | 0.003 | no | yes/yes/no |
| 3 | raw | 0.345 | 0.002 | 0.137 | 0.168 | 26.870 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.379 | 0.001 | 0.111 | 0.145 | 35.237 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.322 | 0.001 | 0.098 | 0.122 | 41.248 | 0.002 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.363 | 0.001 | 0.128 | 0.151 | 43.569 | 0.005 | yes | yes/yes/yes |

### G5_chain__T-lora4__april_august (treatment (decision 6)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.111 | 0.000 | 65 | 65 | 54 | 54 | 0.753 | 0.662 | 44.572 | 39.923 | 44.572 | 39.923 | -0.031 | -0.015 | -0.028 | -0.011 | yes | yes | yes | yes | U90_geometric, D90_geometric, max_per_month_fraction_statistical |
| 2 | 200 | no | 0.106 | 0.000 | 65 | 65 | 54 | 54 | 0.730 | 0.565 | 43.540 | 38.234 | 43.540 | 38.234 | -0.032 | -0.027 | -0.021 | -0.022 | yes | yes | yes | no | U90_geometric, D90_geometric |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 46 | 46 | 0.684 | 0.538 | 58.476 | 38.216 | 58.476 | 38.216 | -0.024 | -0.019 | -0.006 | -0.006 | yes | yes | yes | no | – |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.828 | 0.003 | 0.074 | 0.086 | 5.091 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.876 | 0.003 | 0.090 | 0.141 | 3.966 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.867 | 0.003 | 0.054 | 0.110 | 7.713 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.876 | 0.003 | 0.118 | 0.154 | 4.031 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.771 | 0.003 | -0.019 | 0.017 | 6.316 | 0.003 | no | yes/no/yes |
| 2 | full_reconstruction | 0.819 | 0.003 | 0.026 | 0.097 | 6.495 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.838 | 0.003 | 0.020 | 0.042 | 6.443 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.838 | 0.003 | 0.064 | 0.143 | 7.225 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.761 | 0.003 | -0.024 | 0.061 | 6.414 | 0.003 | no | yes/no/yes |
| 3 | full_reconstruction | 0.828 | 0.003 | 0.049 | 0.114 | 7.018 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.838 | 0.003 | 0.042 | 0.074 | 9.233 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.828 | 0.003 | 0.085 | 0.157 | 8.547 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-lora4__april_august (treatment (decision 6)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.163 | 0.000 | 65 | 195 | 38 | 114 | 0.580 | 0.640 | 83.432 | 78.623 | 83.432 | 78.623 | 0.251 | 0.237 | 0.317 | 0.312 | yes | yes | yes | yes | support_stability_statistical, theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.159 | 0.000 | 65 | 195 | 35 | 105 | 0.561 | 0.646 | 80.589 | 74.669 | 80.589 | 74.669 | 0.357 | 0.356 | 0.440 | 0.447 | yes | yes | yes | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 3 | 300 | no | 0.159 | 0.000 | 65 | 195 | 30 | 90 | 0.561 | 0.574 | 80.262 | 70.903 | 80.262 | 70.903 | 0.359 | 0.369 | 0.377 | 0.393 | yes | yes | yes | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.648 | 0.000 | 0.072 | 0.099 | 12.679 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.607 | 0.000 | 0.025 | 0.070 | 17.280 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.612 | 0.000 | 0.062 | 0.097 | 18.738 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.604 | 0.000 | 0.048 | 0.080 | 18.291 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.397 | 0.001 | 0.143 | 0.167 | 23.857 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.428 | 0.000 | 0.118 | 0.158 | 34.743 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.423 | 0.000 | 0.112 | 0.147 | 34.406 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.409 | 0.001 | 0.124 | 0.148 | 33.544 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.345 | 0.002 | 0.137 | 0.168 | 26.870 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.368 | 0.002 | 0.104 | 0.155 | 32.295 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.340 | 0.002 | 0.190 | 0.212 | 31.913 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.362 | 0.002 | 0.130 | 0.172 | 31.905 | 0.001 | yes | yes/yes/yes |

### G5_chain__T-lora4__april_august (treatment (decision 6)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.163 | 0.000 | 65 | 195 | 43 | 129 | 0.600 | 0.571 | 61.904 | 60.923 | 61.904 | 60.923 | 0.019 | 0.040 | 0.026 | 0.064 | yes | yes | yes | yes | U90_geometric, D90_geometric |
| 2 | 200 | no | 0.159 | 0.000 | 65 | 195 | 38 | 114 | 0.600 | 0.509 | 61.035 | 59.856 | 61.035 | 59.856 | -0.005 | -0.056 | 0.018 | -0.048 | no | yes | yes | no | – |
| 3 | 300 | no | 0.159 | 0.000 | 65 | 195 | 32 | 96 | 0.524 | 0.481 | 70.298 | 62.934 | 70.298 | 62.934 | -0.016 | -0.171 | 0.002 | -0.146 | yes | yes | yes | no | S_feat_geometric, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.828 | 0.003 | 0.074 | 0.086 | 5.091 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.799 | 0.003 | 0.080 | 0.201 | 11.449 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.857 | 0.003 | 0.147 | 0.248 | 15.151 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.780 | 0.003 | 0.028 | 0.115 | 15.842 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.771 | 0.003 | -0.019 | 0.017 | 6.316 | 0.003 | no | yes/no/yes |
| 2 | full_reconstruction | 0.771 | 0.003 | 0.070 | 0.109 | 10.230 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.780 | 0.003 | 0.102 | 0.116 | 9.876 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.761 | 0.003 | -0.018 | 0.073 | 13.380 | 0.003 | no | yes/no/yes |
| 3 | raw | 0.761 | 0.003 | -0.024 | 0.061 | 6.414 | 0.003 | no | yes/no/yes |
| 3 | full_reconstruction | 0.771 | 0.003 | 0.049 | 0.139 | 10.591 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.828 | 0.003 | 0.116 | 0.204 | 9.750 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.761 | 0.003 | 0.020 | 0.084 | 10.034 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-lora16__april_august (treatment (decision 6)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.109 | 0.000 | 65 | 65 | 65 | 65 | 0.753 | 0.641 | 69.925 | 43.153 | 69.925 | 43.153 | 0.162 | 0.153 | 0.179 | 0.175 | yes | yes | yes | yes | U90_geometric, D90_geometric, theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.104 | 0.000 | 65 | 65 | 65 | 65 | 0.620 | 0.542 | 72.117 | 67.441 | 72.117 | 67.441 | 0.303 | 0.285 | 0.324 | 0.287 | yes | yes | yes | yes | U90_geometric, D90_geometric, theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.760 | 0.000 | 0.191 | 0.217 | 15.212 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.736 | 0.000 | 0.150 | 0.176 | 20.613 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.729 | 0.000 | 0.174 | 0.204 | 28.682 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.749 | 0.000 | 0.175 | 0.199 | 19.473 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.344 | 0.001 | 0.188 | 0.210 | 22.842 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.363 | 0.000 | 0.159 | 0.189 | 31.054 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.352 | 0.000 | 0.205 | 0.237 | 33.261 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.363 | 0.000 | 0.194 | 0.225 | 32.458 | 0.001 | yes | yes/yes/yes |

### G5_chain__T-lora16__april_august (treatment (decision 6)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.109 | 0.000 | 65 | 65 | 50 | 50 | 0.730 | 0.677 | 45.771 | 39.813 | 45.771 | 39.813 | -0.038 | -0.026 | -0.022 | -0.010 | yes | yes | yes | yes | – |
| 2 | 200 | no | 0.104 | 0.000 | 65 | 65 | 48 | 48 | 0.730 | 0.569 | 44.197 | 38.294 | 44.197 | 38.294 | -0.038 | -0.027 | -0.015 | -0.008 | yes | yes | yes | yes | – |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.780 | 0.003 | 0.026 | 0.097 | 4.617 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.848 | 0.003 | 0.090 | 0.142 | 5.764 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.876 | 0.003 | 0.062 | 0.176 | 6.849 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.857 | 0.003 | 0.104 | 0.137 | 5.594 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.838 | 0.003 | 0.052 | 0.104 | 5.035 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.857 | 0.003 | 0.103 | 0.132 | 5.949 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.876 | 0.003 | 0.079 | 0.124 | 5.553 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.857 | 0.003 | 0.111 | 0.142 | 5.023 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-lora16__april_august (treatment (decision 6)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.160 | 0.000 | 65 | 195 | 35 | 105 | 0.684 | 0.756 | 83.496 | 77.190 | 83.496 | 77.190 | 0.213 | 0.188 | 0.251 | 0.227 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.156 | 0.000 | 65 | 195 | 30 | 90 | 0.600 | 0.609 | 77.091 | 71.299 | 77.091 | 71.299 | 0.309 | 0.307 | 0.330 | 0.335 | yes | yes | yes | yes | heldout_fvu, support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.760 | 0.000 | 0.191 | 0.217 | 15.212 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.721 | 0.000 | 0.134 | 0.173 | 24.298 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.702 | 0.000 | 0.126 | 0.147 | 19.162 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.719 | 0.000 | 0.105 | 0.147 | 16.578 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.344 | 0.001 | 0.188 | 0.210 | 22.842 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.345 | 0.001 | 0.156 | 0.196 | 30.043 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.323 | 0.001 | 0.126 | 0.155 | 28.493 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.348 | 0.001 | 0.152 | 0.186 | 32.046 | 0.001 | yes | yes/yes/yes |

### G5_chain__T-lora16__april_august (treatment (decision 6)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.160 | 0.000 | 65 | 195 | 41 | 123 | 0.684 | 0.564 | 60.003 | 60.005 | 60.003 | 60.005 | -0.017 | -0.058 | -0.012 | -0.057 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric |
| 2 | 200 | no | 0.156 | 0.000 | 65 | 195 | 34 | 102 | 0.542 | 0.519 | 60.339 | 60.491 | 60.339 | 60.491 | -0.021 | -0.037 | -0.021 | -0.029 | no | yes | yes | yes | heldout_fvu |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.780 | 0.003 | 0.026 | 0.097 | 4.617 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.838 | 0.003 | 0.083 | 0.155 | 12.044 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.828 | 0.003 | 0.063 | 0.176 | 13.802 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.799 | 0.003 | 0.009 | 0.129 | 11.456 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.838 | 0.003 | 0.052 | 0.104 | 5.035 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.799 | 0.003 | 0.029 | 0.155 | 12.839 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.828 | 0.003 | 0.064 | 0.110 | 9.139 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.790 | 0.003 | -0.019 | 0.068 | 12.342 | 0.003 | no | yes/no/yes |

### G5_chain__T-lora64__april_august (treatment (decision 6)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.111 | 0.000 | 65 | 65 | 63 | 63 | 0.803 | 0.671 | 71.095 | 43.087 | 71.095 | 43.087 | 0.241 | 0.234 | 0.337 | 0.334 | yes | yes | yes | yes | theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.106 | 0.000 | 65 | 65 | 65 | 65 | 0.580 | 0.524 | 70.522 | 44.875 | 70.522 | 44.875 | 0.337 | 0.332 | 0.376 | 0.368 | no | no | yes | yes | U90_geometric, D90_geometric, support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 58 | 58 | 0.662 | 0.564 | 66.941 | 46.375 | 66.941 | 46.375 | 0.304 | 0.288 | 0.328 | 0.333 | no | no | no | yes | S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 4 | 400 | no | 0.105 | 0.000 | 65 | 65 | 53 | 53 | 0.620 | 0.539 | 71.336 | 47.085 | 81.131 | 61.460 | 0.310 | 0.339 | 0.328 | 0.349 | no | no | no | no | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 5 | 500 | no | 0.106 | 0.000 | 65 | 65 | 54 | 54 | 0.561 | 0.513 | 70.718 | 46.640 | 70.718 | 46.640 | 0.335 | 0.364 | 0.433 | 0.459 | no | no | yes | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.652 | 0.000 | 0.040 | 0.075 | 12.864 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.649 | 0.000 | 0.028 | 0.046 | 23.515 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.679 | 0.000 | 0.108 | 0.142 | 26.348 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.649 | 0.000 | 0.042 | 0.059 | 25.356 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.336 | 0.002 | 0.136 | 0.175 | 44.971 | 0.004 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.368 | 0.001 | 0.129 | 0.175 | 32.249 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.349 | 0.001 | 0.202 | 0.224 | 58.701 | 0.026 | no | yes/yes/no |
| 2 | restricted_to_statistical_support | 0.376 | 0.000 | 0.195 | 0.214 | 61.118 | 0.036 | no | yes/yes/no |
| 3 | raw | 0.405 | 0.001 | 0.001 | 0.038 | 35.547 | 0.002 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.447 | 0.001 | -0.003 | 0.036 | 40.660 | 0.003 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.416 | 0.000 | 0.092 | 0.116 | 52.265 | 0.015 | no | yes/yes/no |
| 3 | restricted_to_statistical_support | 0.419 | 0.000 | 0.079 | 0.105 | 57.286 | 0.024 | no | yes/yes/no |
| 4 | raw | 0.362 | 0.001 | -0.060 | -0.000 | 34.765 | 0.002 | no | yes/no/yes |
| 4 | full_reconstruction | 0.393 | 0.001 | -0.074 | -0.026 | 37.844 | 0.002 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.379 | 0.001 | 0.046 | 0.072 | 53.144 | 0.017 | no | yes/yes/no |
| 4 | restricted_to_statistical_support | 0.389 | 0.001 | -0.009 | 0.026 | 53.199 | 0.011 | no | yes/no/no |
| 5 | raw | 0.306 | 0.002 | 0.037 | 0.078 | 41.992 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.337 | 0.001 | 0.018 | 0.062 | 35.163 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.344 | 0.000 | 0.101 | 0.123 | 50.063 | 0.009 | no | yes/yes/no |
| 5 | restricted_to_statistical_support | 0.341 | 0.001 | 0.084 | 0.109 | 47.844 | 0.007 | no | yes/yes/no |

### G5_chain__T-lora64__april_august (treatment (decision 6)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.111 | 0.000 | 65 | 65 | 50 | 50 | 0.778 | 0.677 | 44.594 | 39.796 | 44.594 | 39.796 | -0.013 | 0.001 | -0.004 | 0.012 | yes | yes | yes | yes | – |
| 2 | 200 | no | 0.106 | 0.000 | 65 | 65 | 51 | 51 | 0.707 | 0.591 | 43.664 | 39.016 | 43.664 | 39.016 | -0.016 | -0.001 | -0.003 | 0.008 | yes | yes | yes | yes | – |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 42 | 42 | 0.730 | 0.655 | 42.935 | 39.001 | 42.935 | 39.001 | -0.018 | -0.007 | -0.004 | -0.004 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric |
| 4 | 400 | no | 0.105 | 0.000 | 65 | 65 | 40 | 40 | 0.662 | 0.567 | 43.137 | 38.801 | 43.137 | 38.801 | -0.006 | -0.008 | 0.018 | 0.001 | yes | yes | yes | no | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric |
| 5 | 500 | no | 0.106 | 0.000 | 65 | 65 | 42 | 42 | 0.662 | 0.574 | 42.841 | 38.826 | 42.841 | 38.826 | -0.028 | -0.015 | -0.015 | -0.004 | yes | yes | yes | no | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.828 | 0.003 | 0.062 | 0.087 | 4.691 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.886 | 0.003 | 0.108 | 0.154 | 4.781 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.867 | 0.003 | 0.050 | 0.136 | 7.029 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.886 | 0.003 | 0.123 | 0.167 | 5.744 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.799 | 0.003 | 0.082 | 0.125 | 4.758 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.857 | 0.003 | 0.111 | 0.148 | 6.039 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.886 | 0.003 | 0.077 | 0.123 | 6.474 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.867 | 0.003 | 0.125 | 0.160 | 5.931 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.790 | 0.003 | 0.048 | 0.103 | 4.907 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.857 | 0.003 | 0.075 | 0.140 | 5.865 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.857 | 0.003 | 0.016 | 0.074 | 6.122 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.857 | 0.003 | 0.099 | 0.156 | 5.662 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.732 | 0.003 | -0.037 | 0.014 | 5.241 | 0.003 | no | yes/no/yes |
| 4 | full_reconstruction | 0.819 | 0.003 | 0.002 | 0.089 | 6.331 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.828 | 0.003 | 0.016 | 0.027 | 7.386 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.828 | 0.003 | 0.071 | 0.114 | 7.535 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.751 | 0.003 | -0.033 | 0.047 | 5.305 | 0.003 | no | yes/no/yes |
| 5 | full_reconstruction | 0.838 | 0.003 | 0.057 | 0.077 | 7.013 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.828 | 0.003 | 0.015 | 0.024 | 7.536 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.838 | 0.003 | 0.070 | 0.117 | 5.437 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-lora64__april_august (treatment (decision 6)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.163 | 0.000 | 65 | 195 | 36 | 108 | 0.662 | 0.702 | 84.331 | 79.988 | 84.331 | 79.988 | 0.248 | 0.252 | 0.344 | 0.361 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.159 | 0.000 | 65 | 195 | 34 | 102 | 0.580 | 0.625 | 82.408 | 74.271 | 82.408 | 74.271 | 0.451 | 0.437 | 0.518 | 0.479 | yes | yes | yes | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 29 | 87 | 0.600 | 0.587 | 78.337 | 72.480 | 78.337 | 72.480 | 0.377 | 0.378 | 0.391 | 0.390 | no | yes | no | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 4 | 400 | no | 0.159 | 0.000 | 65 | 195 | 28 | 84 | 0.620 | 0.600 | 78.599 | 70.505 | 78.599 | 70.505 | 0.404 | 0.403 | 0.410 | 0.404 | no | yes | no | no | S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 5 | 500 | no | 0.160 | 0.000 | 65 | 195 | 28 | 84 | 0.600 | 0.600 | 77.206 | 67.884 | 77.206 | 67.884 | 0.440 | 0.447 | 0.530 | 0.526 | yes | yes | no | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.652 | 0.000 | 0.040 | 0.075 | 12.864 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.635 | 0.000 | 0.039 | 0.066 | 16.639 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.626 | 0.000 | 0.051 | 0.070 | 15.865 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.643 | 0.000 | 0.041 | 0.068 | 17.060 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.336 | 0.002 | 0.136 | 0.175 | 44.971 | 0.004 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.356 | 0.001 | 0.091 | 0.133 | 43.197 | 0.004 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.349 | 0.001 | 0.119 | 0.163 | 41.722 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.371 | 0.000 | 0.099 | 0.132 | 43.848 | 0.004 | yes | yes/yes/yes |
| 3 | raw | 0.405 | 0.001 | 0.001 | 0.038 | 35.547 | 0.002 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.401 | 0.001 | -0.037 | 0.007 | 41.647 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.376 | 0.002 | 0.085 | 0.121 | 38.443 | 0.002 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.424 | 0.000 | -0.019 | 0.030 | 48.277 | 0.006 | no | yes/no/no |
| 4 | raw | 0.362 | 0.001 | -0.060 | -0.000 | 34.765 | 0.002 | no | yes/no/yes |
| 4 | full_reconstruction | 0.349 | 0.002 | -0.091 | -0.036 | 42.133 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.312 | 0.003 | 0.001 | 0.040 | 38.406 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.374 | 0.001 | -0.068 | -0.012 | 38.195 | 0.001 | no | yes/no/yes |
| 5 | raw | 0.306 | 0.002 | 0.037 | 0.078 | 41.992 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.321 | 0.002 | 0.008 | 0.059 | 47.887 | 0.005 | no | yes/yes/no |
| 5 | restricted_to_geometric_support | 0.280 | 0.001 | 0.041 | 0.089 | 38.218 | 0.002 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.339 | 0.001 | 0.032 | 0.077 | 43.308 | 0.002 | yes | yes/yes/yes |

### G5_chain__T-lora64__april_august (treatment (decision 6)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.163 | 0.000 | 65 | 195 | 42 | 126 | 0.641 | 0.673 | 61.598 | 60.388 | 61.598 | 60.388 | 0.021 | 0.041 | 0.023 | 0.052 | yes | yes | yes | yes | – |
| 2 | 200 | no | 0.159 | 0.000 | 65 | 195 | 36 | 108 | 0.561 | 0.500 | 59.586 | 59.279 | 59.586 | 59.279 | -0.018 | -0.112 | -0.005 | -0.094 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_geometric |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 31 | 93 | 0.561 | 0.490 | 61.074 | 62.348 | 61.074 | 62.348 | -0.009 | -0.162 | 0.013 | -0.125 | yes | yes | yes | yes | S_feat_geometric, max_per_month_fraction_geometric |
| 4 | 400 | no | 0.159 | 0.000 | 65 | 195 | 31 | 93 | 0.580 | 0.462 | 63.159 | 64.852 | 63.159 | 64.852 | 0.019 | -0.155 | 0.037 | -0.121 | no | yes | yes | no | S_feat_geometric, max_per_month_fraction_geometric |
| 5 | 500 | no | 0.160 | 0.000 | 65 | 195 | 31 | 93 | 0.524 | 0.462 | 66.260 | 67.341 | 66.260 | 67.341 | -0.041 | -0.192 | -0.032 | -0.137 | yes | yes | yes | no | S_feat_geometric, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.828 | 0.003 | 0.062 | 0.087 | 4.691 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.857 | 0.003 | 0.116 | 0.228 | 11.806 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.857 | 0.003 | 0.079 | 0.192 | 18.070 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.809 | 0.003 | 0.049 | 0.176 | 15.057 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.799 | 0.003 | 0.082 | 0.125 | 4.758 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.819 | 0.003 | 0.117 | 0.212 | 10.640 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.867 | 0.003 | 0.158 | 0.231 | 10.738 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.809 | 0.003 | 0.071 | 0.164 | 8.972 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.790 | 0.003 | 0.048 | 0.103 | 4.907 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.799 | 0.003 | 0.049 | 0.122 | 10.843 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.857 | 0.003 | 0.119 | 0.195 | 10.681 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.761 | 0.003 | 0.019 | 0.086 | 14.709 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.732 | 0.003 | -0.037 | 0.014 | 5.241 | 0.003 | no | yes/no/yes |
| 4 | full_reconstruction | 0.771 | 0.003 | 0.022 | 0.109 | 10.798 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.828 | 0.003 | 0.034 | 0.145 | 9.040 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.742 | 0.003 | -0.028 | 0.053 | 10.183 | 0.003 | no | yes/no/yes |
| 5 | raw | 0.751 | 0.003 | -0.033 | 0.047 | 5.305 | 0.003 | no | yes/no/yes |
| 5 | full_reconstruction | 0.771 | 0.003 | 0.022 | 0.112 | 11.485 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.790 | 0.003 | 0.030 | 0.141 | 8.549 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.761 | 0.003 | 0.002 | 0.056 | 10.598 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-full__april_august (treatment (decision 6)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.112 | 0.000 | 65 | 65 | 63 | 63 | 0.882 | 0.789 | 66.043 | 45.002 | 66.043 | 45.002 | 0.060 | 0.092 | 0.102 | 0.129 | yes | yes | no | yes | S_feat_statistical, S_feat_geometric |
| 2 | 200 | no | 0.109 | 0.000 | 65 | 65 | 61 | 61 | 0.753 | 0.667 | 67.206 | 43.617 | 67.206 | 43.617 | 0.209 | 0.206 | 0.236 | 0.227 | yes | yes | yes | yes | theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 3 | 300 | no | 0.104 | 0.000 | 65 | 65 | 56 | 56 | 0.730 | 0.600 | 61.868 | 44.281 | 61.868 | 44.281 | 0.200 | 0.201 | 0.248 | 0.244 | yes | no | yes | yes | S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 4 | 400 | no | 0.104 | 0.000 | 65 | 65 | 54 | 54 | 0.707 | 0.639 | 62.188 | 45.317 | 76.356 | 64.284 | 0.257 | 0.273 | 0.304 | 0.309 | no | no | yes | yes | theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 5 | 500 | no | 0.104 | 0.000 | 65 | 65 | 51 | 51 | 0.707 | 0.575 | 70.725 | 57.999 | 70.725 | 57.999 | 0.251 | 0.262 | 0.292 | 0.293 | no | no | no | no | theta_max_encoding_plane_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 6 | 600 | no | 0.103 | 0.000 | 65 | 65 | 48 | 48 | 0.662 | 0.577 | 74.369 | 57.613 | 74.369 | 57.613 | 0.249 | 0.259 | 0.263 | 0.271 | no | no | no | no | theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |
| 7 | 700 | no | 0.102 | 0.000 | 65 | 65 | 45 | 45 | 0.641 | 0.580 | 74.495 | 56.975 | 74.495 | 56.975 | 0.268 | 0.302 | 0.274 | 0.323 | no | no | no | no | theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.695 | 0.000 | 0.014 | 0.037 | 8.220 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.670 | 0.000 | -0.019 | 0.011 | 14.976 | 0.001 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.661 | 0.000 | 0.009 | 0.032 | 16.628 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.686 | 0.000 | 0.001 | 0.025 | 16.191 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.628 | 0.000 | 0.042 | 0.072 | 19.803 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.611 | 0.000 | 0.017 | 0.052 | 25.483 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.612 | 0.000 | 0.095 | 0.120 | 28.865 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.617 | 0.000 | 0.058 | 0.079 | 33.268 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.500 | 0.000 | 0.047 | 0.083 | 24.491 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.542 | 0.000 | 0.036 | 0.068 | 30.776 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.469 | 0.000 | 0.101 | 0.123 | 48.710 | 0.010 | no | yes/yes/no |
| 3 | restricted_to_statistical_support | 0.526 | 0.000 | 0.078 | 0.095 | 34.413 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.491 | 0.000 | 0.033 | 0.076 | 26.395 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.517 | 0.000 | 0.034 | 0.067 | 42.857 | 0.004 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.469 | 0.000 | 0.083 | 0.104 | 52.001 | 0.013 | no | yes/yes/no |
| 4 | restricted_to_statistical_support | 0.508 | 0.000 | 0.048 | 0.072 | 46.535 | 0.003 | no | yes/yes/no |
| 5 | raw | 0.492 | 0.000 | -0.020 | 0.018 | 27.659 | 0.001 | no | yes/no/yes |
| 5 | full_reconstruction | 0.522 | 0.000 | -0.024 | 0.022 | 37.917 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.475 | 0.000 | 0.072 | 0.094 | 48.881 | 0.005 | no | yes/yes/no |
| 5 | restricted_to_statistical_support | 0.512 | 0.000 | -0.007 | 0.019 | 47.049 | 0.003 | no | yes/no/no |
| 6 | raw | 0.498 | 0.000 | -0.013 | 0.038 | 27.044 | 0.001 | no | yes/no/yes |
| 6 | full_reconstruction | 0.512 | 0.000 | -0.029 | 0.017 | 33.422 | 0.001 | no | yes/no/yes |
| 6 | restricted_to_geometric_support | 0.476 | 0.000 | 0.097 | 0.117 | 48.601 | 0.009 | no | yes/yes/no |
| 6 | restricted_to_statistical_support | 0.503 | 0.000 | 0.014 | 0.042 | 49.191 | 0.011 | no | yes/yes/no |
| 7 | raw | 0.486 | 0.000 | -0.039 | -0.003 | 24.599 | 0.001 | no | yes/no/yes |
| 7 | full_reconstruction | 0.504 | 0.000 | -0.051 | -0.023 | 32.078 | 0.001 | no | yes/no/yes |
| 7 | restricted_to_geometric_support | 0.479 | 0.000 | 0.058 | 0.089 | 49.530 | 0.009 | no | yes/yes/no |
| 7 | restricted_to_statistical_support | 0.522 | 0.000 | -0.015 | 0.017 | 34.693 | 0.001 | no | yes/no/yes |

### G5_chain__T-full__april_august (treatment (decision 6)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.112 | 0.000 | 65 | 65 | 47 | 47 | 0.882 | 0.629 | 44.551 | 39.443 | 44.551 | 39.443 | -0.005 | -0.002 | 0.006 | 0.001 | yes | yes | yes | yes | support_stability_statistical |
| 2 | 200 | no | 0.109 | 0.000 | 65 | 65 | 48 | 48 | 0.707 | 0.619 | 44.041 | 38.620 | 44.041 | 38.620 | -0.025 | -0.030 | -0.013 | -0.029 | yes | yes | yes | no | max_per_month_fraction_geometric |
| 3 | 300 | no | 0.104 | 0.000 | 65 | 65 | 43 | 43 | 0.707 | 0.590 | 43.067 | 38.259 | 43.067 | 38.259 | -0.005 | -0.013 | 0.011 | -0.012 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric |
| 4 | 400 | no | 0.104 | 0.000 | 65 | 65 | 42 | 42 | 0.662 | 0.500 | 43.231 | 38.153 | 43.231 | 38.153 | -0.023 | -0.033 | -0.002 | -0.027 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric |
| 5 | 500 | no | 0.104 | 0.000 | 65 | 65 | 41 | 41 | 0.662 | 0.508 | 43.566 | 37.726 | 43.566 | 37.726 | -0.020 | -0.027 | -0.002 | -0.023 | yes | yes | yes | yes | – |
| 6 | 600 | no | 0.103 | 0.000 | 65 | 65 | 40 | 40 | 0.662 | 0.469 | 42.904 | 37.109 | 42.904 | 37.109 | -0.014 | -0.048 | 0.004 | -0.046 | yes | yes | yes | no | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_geometric, max_per_month_fraction_geometric |
| 7 | 700 | no | 0.102 | 0.000 | 65 | 65 | 38 | 38 | 0.620 | 0.484 | 42.761 | 36.727 | 42.761 | 36.727 | -0.010 | -0.049 | 0.009 | -0.047 | yes | yes | yes | yes | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_geometric, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.799 | 0.003 | 0.019 | 0.087 | 3.799 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.857 | 0.003 | 0.104 | 0.142 | 5.391 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.886 | 0.003 | 0.147 | 0.173 | 6.544 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.867 | 0.003 | 0.130 | 0.155 | 4.595 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.809 | 0.003 | -0.003 | 0.107 | 4.155 | 0.003 | no | yes/no/yes |
| 2 | full_reconstruction | 0.848 | 0.003 | 0.062 | 0.144 | 6.676 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.867 | 0.003 | 0.060 | 0.116 | 7.867 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.857 | 0.003 | 0.099 | 0.140 | 6.399 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.809 | 0.003 | 0.086 | 0.115 | 4.845 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.848 | 0.003 | 0.139 | 0.158 | 7.752 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.876 | 0.003 | 0.099 | 0.107 | 8.430 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.848 | 0.003 | 0.126 | 0.156 | 7.102 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.809 | 0.003 | 0.008 | 0.107 | 5.358 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.838 | 0.003 | 0.062 | 0.140 | 7.476 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.857 | 0.003 | 0.041 | 0.116 | 9.776 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.867 | 0.003 | 0.106 | 0.174 | 7.248 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.809 | 0.003 | 0.019 | 0.107 | 4.901 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.857 | 0.003 | 0.088 | 0.156 | 6.211 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.848 | 0.003 | 0.041 | 0.085 | 10.220 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.867 | 0.003 | 0.113 | 0.174 | 6.724 | 0.003 | yes | yes/yes/yes |
| 6 | raw | 0.780 | 0.003 | -0.006 | 0.103 | 5.130 | 0.003 | no | yes/no/yes |
| 6 | full_reconstruction | 0.857 | 0.003 | 0.062 | 0.156 | 5.869 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.848 | 0.003 | 0.041 | 0.069 | 9.384 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.867 | 0.003 | 0.113 | 0.174 | 6.355 | 0.003 | yes | yes/yes/yes |
| 7 | raw | 0.809 | 0.003 | 0.019 | 0.107 | 4.311 | 0.003 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.857 | 0.003 | 0.113 | 0.157 | 5.863 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.848 | 0.003 | 0.053 | 0.095 | 9.131 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.857 | 0.003 | 0.139 | 0.174 | 5.656 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-full__april_august (treatment (decision 6)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.165 | 0.000 | 65 | 195 | 40 | 120 | 0.803 | 0.647 | 81.328 | 78.605 | 81.328 | 78.605 | 0.112 | 0.111 | 0.147 | 0.173 | yes | yes | yes | yes | theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical |
| 2 | 200 | no | 0.163 | 0.000 | 65 | 195 | 36 | 108 | 0.641 | 0.569 | 80.579 | 77.362 | 80.579 | 77.362 | 0.236 | 0.244 | 0.284 | 0.333 | yes | yes | yes | yes | S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 32 | 96 | 0.542 | 0.551 | 77.344 | 72.185 | 77.344 | 72.185 | 0.228 | 0.251 | 0.257 | 0.324 | yes | yes | yes | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 4 | 400 | no | 0.158 | 0.000 | 65 | 195 | 31 | 93 | 0.561 | 0.562 | 75.395 | 70.157 | 75.395 | 70.157 | 0.279 | 0.307 | 0.294 | 0.363 | yes | yes | yes | yes | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 29 | 87 | 0.542 | 0.553 | 70.632 | 68.338 | 70.632 | 68.338 | 0.271 | 0.310 | 0.278 | 0.377 | no | yes | no | no | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 6 | 600 | no | 0.158 | 0.000 | 65 | 195 | 28 | 84 | 0.561 | 0.565 | 74.268 | 66.864 | 74.268 | 66.864 | 0.256 | 0.305 | 0.274 | 0.395 | no | yes | no | no | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 7 | 700 | no | 0.157 | 0.000 | 65 | 195 | 27 | 81 | 0.561 | 0.543 | 74.425 | 64.981 | 74.425 | 64.981 | 0.280 | 0.309 | 0.305 | 0.366 | no | yes | no | no | support_stability_statistical, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.695 | 0.000 | 0.014 | 0.037 | 8.220 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.671 | 0.000 | 0.032 | 0.083 | 12.112 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.679 | 0.000 | 0.067 | 0.105 | 12.223 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.693 | 0.000 | 0.050 | 0.098 | 10.628 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.628 | 0.000 | 0.042 | 0.072 | 19.803 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.617 | 0.000 | 0.021 | 0.066 | 26.194 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.603 | 0.000 | 0.030 | 0.074 | 26.778 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.627 | 0.000 | 0.029 | 0.062 | 28.430 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.500 | 0.000 | 0.047 | 0.083 | 24.491 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.489 | 0.000 | 0.018 | 0.062 | 30.936 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.487 | 0.000 | 0.054 | 0.100 | 31.661 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.511 | 0.000 | 0.018 | 0.051 | 30.420 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.491 | 0.000 | 0.033 | 0.076 | 26.395 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.478 | 0.000 | 0.021 | 0.071 | 30.981 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.489 | 0.000 | 0.073 | 0.111 | 33.903 | 0.002 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.489 | 0.000 | 0.029 | 0.069 | 30.825 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.492 | 0.000 | -0.020 | 0.018 | 27.659 | 0.001 | no | yes/no/yes |
| 5 | full_reconstruction | 0.483 | 0.000 | -0.019 | 0.030 | 33.228 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.493 | 0.000 | 0.070 | 0.095 | 30.277 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.504 | 0.000 | -0.019 | 0.021 | 30.752 | 0.001 | no | yes/no/yes |
| 6 | raw | 0.498 | 0.000 | -0.013 | 0.038 | 27.044 | 0.001 | no | yes/no/yes |
| 6 | full_reconstruction | 0.485 | 0.000 | -0.012 | 0.041 | 34.330 | 0.001 | no | yes/no/yes |
| 6 | restricted_to_geometric_support | 0.484 | 0.000 | 0.087 | 0.114 | 33.710 | 0.002 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.511 | 0.000 | -0.014 | 0.029 | 33.371 | 0.001 | no | yes/no/yes |
| 7 | raw | 0.486 | 0.000 | -0.039 | -0.003 | 24.599 | 0.001 | no | yes/no/yes |
| 7 | full_reconstruction | 0.486 | 0.000 | -0.022 | 0.033 | 32.372 | 0.001 | no | yes/no/yes |
| 7 | restricted_to_geometric_support | 0.476 | 0.000 | 0.060 | 0.096 | 35.053 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.501 | 0.000 | -0.041 | 0.003 | 38.868 | 0.001 | no | yes/no/yes |

### G5_chain__T-full__april_august (treatment (decision 6)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.165 | 0.000 | 65 | 195 | 42 | 126 | 0.730 | 0.611 | 60.612 | 60.477 | 60.612 | 60.477 | 0.037 | 0.018 | 0.043 | 0.026 | yes | yes | yes | yes | – |
| 2 | 200 | no | 0.163 | 0.000 | 65 | 195 | 40 | 120 | 0.600 | 0.518 | 60.560 | 61.068 | 60.560 | 61.068 | -0.018 | 0.006 | -0.016 | 0.028 | no | yes | yes | no | – |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 36 | 108 | 0.580 | 0.528 | 62.096 | 63.247 | 62.096 | 63.247 | 0.008 | -0.006 | 0.021 | 0.020 | yes | yes | yes | yes | – |
| 4 | 400 | no | 0.158 | 0.000 | 65 | 195 | 35 | 105 | 0.561 | 0.429 | 64.390 | 65.977 | 64.390 | 65.977 | 0.001 | -0.123 | 0.002 | -0.095 | no | yes | yes | yes | S_feat_geometric |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 34 | 102 | 0.524 | 0.436 | 67.667 | 69.232 | 67.667 | 69.232 | 0.011 | -0.108 | 0.011 | -0.080 | no | yes | yes | yes | – |
| 6 | 600 | no | 0.158 | 0.000 | 65 | 195 | 33 | 99 | 0.488 | 0.444 | 70.290 | 72.082 | 70.290 | 72.082 | 0.021 | -0.100 | 0.033 | -0.061 | no | yes | yes | no | – |
| 7 | 700 | no | 0.157 | 0.000 | 65 | 195 | 32 | 96 | 0.471 | 0.400 | 72.881 | 73.959 | 72.881 | 73.959 | 0.021 | -0.105 | 0.027 | -0.067 | yes | yes | yes | yes | theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.799 | 0.003 | 0.019 | 0.087 | 3.799 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.799 | 0.003 | 0.080 | 0.198 | 15.004 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.867 | 0.003 | 0.136 | 0.234 | 15.457 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.809 | 0.003 | 0.006 | 0.119 | 17.207 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.809 | 0.003 | -0.003 | 0.107 | 4.155 | 0.003 | no | yes/no/yes |
| 2 | full_reconstruction | 0.819 | 0.003 | 0.057 | 0.147 | 10.532 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.838 | 0.003 | 0.101 | 0.177 | 10.832 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.771 | 0.003 | -0.005 | 0.079 | 13.232 | 0.003 | no | yes/no/yes |
| 3 | raw | 0.809 | 0.003 | 0.086 | 0.115 | 4.845 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.799 | 0.003 | 0.083 | 0.171 | 11.797 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.809 | 0.003 | 0.153 | 0.209 | 9.203 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.751 | 0.003 | 0.022 | 0.094 | 11.332 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.809 | 0.003 | 0.008 | 0.107 | 5.358 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.780 | 0.003 | 0.026 | 0.111 | 13.379 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.809 | 0.003 | 0.072 | 0.185 | 10.179 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.732 | 0.003 | -0.006 | 0.064 | 11.304 | 0.003 | no | yes/no/yes |
| 5 | raw | 0.809 | 0.003 | 0.019 | 0.107 | 4.901 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.780 | 0.003 | 0.026 | 0.109 | 11.871 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.799 | 0.003 | 0.047 | 0.125 | 13.328 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.761 | 0.003 | -0.006 | 0.068 | 12.862 | 0.003 | no | yes/no/yes |
| 6 | raw | 0.780 | 0.003 | -0.006 | 0.103 | 5.130 | 0.003 | no | yes/no/yes |
| 6 | full_reconstruction | 0.780 | 0.003 | 0.026 | 0.111 | 13.938 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.780 | 0.003 | 0.047 | 0.160 | 12.241 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.751 | 0.003 | -0.019 | 0.059 | 14.195 | 0.003 | no | yes/no/yes |
| 7 | raw | 0.809 | 0.003 | 0.019 | 0.107 | 4.311 | 0.003 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.790 | 0.003 | 0.030 | 0.156 | 10.237 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.780 | 0.003 | 0.026 | 0.101 | 9.807 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.790 | 0.003 | 0.002 | 0.086 | 11.811 | 0.003 | yes | yes/yes/yes |

### G5_chain__T-lora16__tuesday_friday (treatment (decision 6)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.110 | 0.000 | 65 | 65 | 63 | 63 | 0.855 | 0.740 | 65.148 | 46.620 | 65.148 | 46.620 | -0.043 | -0.029 | -0.032 | -0.017 | yes | yes | no | yes | dead_fraction, S_feat_statistical, max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.107 | 0.000 | 65 | 65 | 57 | 57 | 0.803 | 0.729 | 64.435 | 46.442 | 64.435 | 46.442 | 0.002 | -0.009 | 0.009 | 0.010 | yes | yes | no | no | – |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 51 | 51 | 0.803 | 0.667 | 63.902 | 46.641 | 63.902 | 46.641 | -0.020 | -0.012 | -0.017 | -0.007 | yes | yes | no | yes | max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 4 | 400 | no | 0.104 | 0.000 | 65 | 65 | 48 | 48 | 0.778 | 0.647 | 64.085 | 46.103 | 64.085 | 46.103 | -0.027 | 0.001 | -0.018 | 0.016 | no | no | no | no | max_per_month_fraction_statistical, circle_present_restricted_geometric |
| 5 | 500 | no | 0.105 | 0.000 | 65 | 65 | 45 | 45 | 0.730 | 0.580 | 62.766 | 45.730 | 62.766 | 45.730 | -0.012 | 0.015 | 0.006 | 0.026 | no | yes | no | no | – |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.725 | 0.000 | 0.009 | 0.065 | 7.502 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.697 | 0.000 | -0.030 | 0.013 | 9.738 | 0.001 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.704 | 0.000 | 0.038 | 0.077 | 12.143 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.714 | 0.000 | 0.004 | 0.051 | 11.190 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.698 | 0.000 | -0.013 | 0.050 | 6.719 | 0.001 | no | yes/no/yes |
| 2 | full_reconstruction | 0.692 | 0.000 | -0.044 | 0.003 | 11.509 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.714 | 0.000 | 0.051 | 0.090 | 11.513 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.727 | 0.000 | 0.022 | 0.067 | 10.345 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.688 | 0.000 | 0.019 | 0.069 | 4.297 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.690 | 0.000 | -0.023 | 0.014 | 13.815 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.697 | 0.000 | 0.076 | 0.105 | 15.553 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.708 | 0.000 | 0.013 | 0.044 | 12.135 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.668 | 0.000 | -0.042 | 0.006 | 6.875 | 0.001 | no | yes/no/yes |
| 4 | full_reconstruction | 0.669 | 0.000 | -0.073 | -0.039 | 14.340 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.685 | 0.000 | -0.005 | 0.037 | 15.516 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_statistical_support | 0.710 | 0.000 | -0.032 | -0.001 | 12.314 | 0.001 | no | yes/no/yes |
| 5 | raw | 0.667 | 0.000 | -0.035 | 0.005 | 6.273 | 0.001 | no | yes/no/yes |
| 5 | full_reconstruction | 0.669 | 0.000 | -0.076 | -0.037 | 13.580 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.700 | 0.000 | 0.011 | 0.047 | 16.233 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.688 | 0.000 | -0.039 | -0.011 | 11.785 | 0.001 | no | yes/no/yes |

### G5_chain__T-lora16__tuesday_friday (treatment (decision 6)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.110 | 0.000 | 65 | 65 | 50 | 50 | 0.684 | 0.600 | 46.359 | 40.375 | 46.359 | 40.375 | 0.038 | 0.047 | 0.074 | 0.085 | yes | no | no | no | dead_fraction, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_full_reconstruction |
| 2 | 200 | no | 0.107 | 0.000 | 65 | 65 | 65 | 65 | 0.455 | 0.439 | 70.572 | 64.419 | 70.572 | 64.419 | -0.049 | -0.089 | -0.029 | -0.072 | no | no | no | no | U90_geometric, D90_geometric, theta_max_encoding_plane_statistical, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_statistical, circle_present_full_reconstruction |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 65 | 65 | 0.376 | 0.388 | 71.689 | 65.711 | 71.689 | 65.711 | -0.049 | -0.090 | -0.028 | -0.072 | no | no | no | no | U90_geometric, D90_geometric, support_stability_statistical, support_stability_geometric, theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_statistical, circle_present_full_reconstruction |
| 4 | 400 | no | 0.104 | 0.000 | 65 | 65 | 65 | 65 | 0.320 | 0.372 | 72.294 | 66.843 | 72.294 | 66.843 | -0.067 | -0.090 | -0.062 | -0.085 | no | no | no | no | U90_geometric, D90_geometric, support_stability_statistical, support_stability_geometric, theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_statistical, circle_present_full_reconstruction |
| 5 | 500 | no | 0.105 | 0.000 | 65 | 65 | 64 | 64 | 0.306 | 0.341 | 72.066 | 65.751 | 72.066 | 65.751 | -0.056 | -0.074 | -0.044 | -0.074 | no | no | no | no | U90_geometric, D90_geometric, support_stability_statistical, support_stability_geometric, theta_max_probe_plane_statistical, theta_max_encoding_plane_statistical, theta_max_probe_plane_geometric, theta_max_encoding_plane_geometric, S_feat_statistical, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_restricted_statistical, circle_present_full_reconstruction |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.751 | 0.003 | -0.035 | -0.022 | 6.316 | 0.003 | no | yes/no/yes |
| 1 | full_reconstruction | 0.771 | 0.003 | -0.009 | 0.089 | 4.912 | 0.003 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.799 | 0.003 | -0.027 | 0.007 | 7.638 | 0.003 | no | yes/no/yes |
| 1 | restricted_to_statistical_support | 0.819 | 0.003 | 0.024 | 0.111 | 5.477 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.289 | 0.092 | -0.230 | -0.193 | 10.126 | 0.003 | no | no/no/yes |
| 2 | full_reconstruction | 0.395 | 0.033 | -0.158 | -0.123 | 9.851 | 0.003 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.453 | 0.017 | -0.272 | -0.191 | 10.047 | 0.003 | no | yes/no/yes |
| 2 | restricted_to_statistical_support | 0.414 | 0.028 | -0.121 | -0.072 | 9.448 | 0.003 | no | yes/no/yes |
| 3 | raw | 0.299 | 0.131 | -0.097 | -0.038 | 12.925 | 0.006 | no | no/no/yes |
| 3 | full_reconstruction | 0.376 | 0.075 | -0.035 | 0.017 | 13.935 | 0.006 | no | no/no/yes |
| 3 | restricted_to_geometric_support | 0.395 | 0.042 | -0.110 | -0.055 | 15.506 | 0.006 | no | yes/no/yes |
| 3 | restricted_to_statistical_support | 0.376 | 0.058 | -0.041 | -0.007 | 12.442 | 0.006 | no | no/no/yes |
| 4 | raw | 0.327 | 0.078 | -0.157 | -0.094 | 10.549 | 0.003 | no | no/no/yes |
| 4 | full_reconstruction | 0.395 | 0.047 | -0.127 | -0.044 | 12.056 | 0.006 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.356 | 0.050 | -0.278 | -0.227 | 11.417 | 0.003 | no | no/no/yes |
| 4 | restricted_to_statistical_support | 0.385 | 0.047 | -0.085 | -0.053 | 12.604 | 0.006 | no | yes/no/yes |
| 5 | raw | 0.279 | 0.119 | -0.169 | -0.149 | 7.212 | 0.003 | no | no/no/yes |
| 5 | full_reconstruction | 0.318 | 0.097 | -0.143 | -0.063 | 9.783 | 0.003 | no | no/no/yes |
| 5 | restricted_to_geometric_support | 0.279 | 0.103 | -0.267 | -0.250 | 10.937 | 0.003 | no | no/no/yes |
| 5 | restricted_to_statistical_support | 0.347 | 0.069 | -0.134 | -0.084 | 12.363 | 0.003 | no | no/no/yes |

### G5_chain__T-lora16__tuesday_friday (treatment (decision 6)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.162 | 0.000 | 65 | 195 | 40 | 120 | 0.753 | 0.714 | 81.561 | 76.653 | 81.561 | 76.653 | -0.034 | -0.049 | -0.013 | -0.048 | yes | yes | yes | yes | max_per_month_fraction_statistical, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.160 | 0.000 | 65 | 195 | 36 | 108 | 0.662 | 0.667 | 79.755 | 70.801 | 79.755 | 70.801 | 0.005 | -0.005 | 0.057 | 0.022 | no | no | no | no | – |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 32 | 96 | 0.662 | 0.583 | 77.815 | 67.051 | 77.815 | 67.051 | -0.012 | 0.024 | 0.033 | 0.057 | no | yes | no | yes | – |
| 4 | 400 | no | 0.158 | 0.000 | 65 | 195 | 31 | 93 | 0.684 | 0.562 | 75.470 | 64.745 | 75.470 | 64.745 | -0.020 | 0.025 | 0.013 | 0.079 | no | yes | no | no | – |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 31 | 93 | 0.684 | 0.562 | 73.135 | 62.644 | 73.135 | 62.644 | -0.017 | -0.006 | 0.015 | 0.024 | no | yes | no | no | – |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.725 | 0.000 | 0.009 | 0.065 | 7.502 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.698 | 0.000 | 0.012 | 0.099 | 12.090 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.690 | 0.000 | 0.052 | 0.103 | 10.204 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.715 | 0.000 | 0.031 | 0.105 | 11.761 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.698 | 0.000 | -0.013 | 0.050 | 6.719 | 0.001 | no | yes/no/yes |
| 2 | full_reconstruction | 0.686 | 0.000 | -0.024 | 0.062 | 12.905 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.668 | 0.000 | -0.017 | 0.029 | 11.439 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_statistical_support | 0.699 | 0.000 | -0.007 | 0.061 | 12.206 | 0.001 | no | yes/no/yes |
| 3 | raw | 0.688 | 0.000 | 0.019 | 0.069 | 4.297 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.673 | 0.000 | -0.017 | 0.068 | 10.996 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.682 | 0.000 | 0.029 | 0.092 | 10.241 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.684 | 0.000 | -0.014 | 0.047 | 9.550 | 0.001 | no | yes/no/yes |
| 4 | raw | 0.668 | 0.000 | -0.042 | 0.006 | 6.875 | 0.001 | no | yes/no/yes |
| 4 | full_reconstruction | 0.656 | 0.000 | -0.061 | 0.018 | 11.248 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.680 | 0.000 | 0.025 | 0.074 | 13.607 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.690 | 0.000 | -0.048 | 0.004 | 9.260 | 0.001 | no | yes/no/yes |
| 5 | raw | 0.667 | 0.000 | -0.035 | 0.005 | 6.273 | 0.001 | no | yes/no/yes |
| 5 | full_reconstruction | 0.659 | 0.000 | -0.055 | 0.007 | 9.020 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.691 | 0.000 | 0.076 | 0.114 | 11.954 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.684 | 0.000 | -0.053 | -0.010 | 8.321 | 0.001 | no | yes/no/yes |

### G5_chain__T-lora16__tuesday_friday (treatment (decision 6)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.162 | 0.000 | 65 | 195 | 43 | 129 | 0.620 | 0.660 | 62.278 | 61.753 | 62.278 | 61.753 | 0.069 | 0.083 | 0.069 | 0.096 | no | yes | yes | no | U90_geometric, D90_geometric, S_feat_geometric, max_per_month_fraction_geometric |
| 2 | 200 | no | 0.160 | 0.000 | 65 | 195 | 44 | 132 | 0.422 | 0.459 | 73.817 | 64.626 | 73.817 | 64.626 | 0.012 | -0.026 | 0.049 | 0.055 | no | no | no | no | U90_geometric, D90_geometric, support_stability_statistical, circle_present_restricted_geometric, circle_present_full_reconstruction |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 33 | 99 | 0.422 | 0.472 | 76.218 | 66.861 | 76.218 | 66.861 | -0.054 | -0.252 | -0.044 | -0.039 | no | no | no | no | support_stability_statistical, theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_geometric, circle_present_restricted_geometric, circle_present_full_reconstruction |
| 4 | 400 | no | 0.158 | 0.000 | 65 | 195 | 30 | 90 | 0.455 | 0.442 | 77.965 | 70.674 | 77.965 | 70.674 | -0.071 | -0.266 | -0.070 | -0.082 | no | no | no | no | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_geometric, circle_present_restricted_geometric, circle_present_full_reconstruction |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 28 | 84 | 0.438 | 0.460 | 78.147 | 72.011 | 78.147 | 72.011 | -0.075 | -0.283 | -0.074 | -0.147 | no | yes | no | no | theta_max_probe_plane_statistical, theta_max_probe_plane_geometric, S_feat_geometric, max_per_month_fraction_statistical, max_per_month_fraction_geometric, circle_present_full_reconstruction |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.751 | 0.003 | -0.035 | -0.022 | 6.316 | 0.003 | no | yes/no/yes |
| 1 | full_reconstruction | 0.751 | 0.003 | 0.038 | 0.154 | 12.201 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.819 | 0.003 | 0.057 | 0.201 | 16.434 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.771 | 0.003 | -0.013 | 0.100 | 13.198 | 0.003 | no | yes/no/yes |
| 2 | raw | 0.289 | 0.092 | -0.230 | -0.193 | 10.126 | 0.003 | no | no/no/yes |
| 2 | full_reconstruction | 0.366 | 0.042 | -0.149 | -0.060 | 9.831 | 0.003 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.337 | 0.053 | -0.169 | -0.082 | 11.279 | 0.003 | no | no/no/yes |
| 2 | restricted_to_statistical_support | 0.327 | 0.053 | -0.225 | -0.127 | 16.368 | 0.003 | no | no/no/yes |
| 3 | raw | 0.299 | 0.131 | -0.097 | -0.038 | 12.925 | 0.006 | no | no/no/yes |
| 3 | full_reconstruction | 0.347 | 0.089 | -0.055 | 0.018 | 11.953 | 0.003 | no | no/no/yes |
| 3 | restricted_to_geometric_support | 0.424 | 0.036 | -0.027 | 0.089 | 8.452 | 0.003 | no | yes/no/yes |
| 3 | restricted_to_statistical_support | 0.385 | 0.056 | -0.080 | 0.020 | 11.560 | 0.003 | no | no/no/yes |
| 4 | raw | 0.327 | 0.078 | -0.157 | -0.094 | 10.549 | 0.003 | no | no/no/yes |
| 4 | full_reconstruction | 0.376 | 0.067 | -0.094 | -0.044 | 9.051 | 0.003 | no | no/no/yes |
| 4 | restricted_to_geometric_support | 0.472 | 0.003 | -0.070 | 0.015 | 11.281 | 0.003 | no | yes/no/yes |
| 4 | restricted_to_statistical_support | 0.433 | 0.022 | -0.106 | -0.056 | 13.153 | 0.006 | no | yes/no/yes |
| 5 | raw | 0.279 | 0.119 | -0.169 | -0.149 | 7.212 | 0.003 | no | no/no/yes |
| 5 | full_reconstruction | 0.405 | 0.047 | -0.089 | -0.029 | 7.621 | 0.003 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.424 | 0.017 | 0.009 | 0.036 | 15.743 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.424 | 0.031 | -0.094 | -0.016 | 10.786 | 0.003 | no | yes/no/yes |

### NC_chain__NC-true-full__months (real-calendar control (decision 7)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.114 | 0.000 | 65 | 65 | 57 | 57 | 0.882 | 0.806 | 66.931 | 44.897 | 66.931 | 44.897 | -0.013 | -0.020 | 0.055 | 0.041 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.108 | 0.000 | 65 | 65 | 46 | 46 | 0.803 | 0.642 | 71.263 | 44.533 | 71.263 | 44.533 | -0.039 | -0.041 | 0.070 | 0.066 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 41 | 41 | 0.778 | 0.591 | 57.967 | 45.141 | 57.967 | 45.141 | -0.009 | 0.005 | 0.101 | 0.119 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.105 | 0.000 | 65 | 65 | 40 | 40 | 0.753 | 0.576 | 66.268 | 45.157 | 66.268 | 45.157 | -0.030 | -0.009 | 0.090 | 0.113 | yes | yes | yes | yes | n/a |
| 5 | 500 | no | 0.104 | 0.000 | 59 | 59 | 38 | 38 | 0.708 | 0.545 | 49.023 | 45.101 | 49.023 | 45.101 | 0.006 | 0.013 | 0.122 | 0.127 | yes | yes | yes | yes | n/a |
| 6 | 600 | no | 0.103 | 0.000 | 56 | 56 | 36 | 36 | 0.667 | 0.515 | 48.964 | 45.444 | 48.964 | 45.444 | 0.009 | 0.012 | 0.123 | 0.128 | yes | yes | yes | yes | n/a |
| 7 | 700 | no | 0.102 | 0.000 | 52 | 52 | 35 | 35 | 0.611 | 0.500 | 65.651 | 45.537 | 65.651 | 45.537 | 0.009 | 0.014 | 0.116 | 0.122 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.852 | 0.000 | 0.093 | 0.124 | 7.111 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.834 | 0.000 | 0.061 | 0.101 | 9.226 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.830 | 0.000 | 0.093 | 0.111 | 8.780 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.836 | 0.000 | 0.080 | 0.104 | 8.770 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.859 | 0.000 | 0.118 | 0.148 | 6.824 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.857 | 0.000 | 0.100 | 0.142 | 6.914 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.843 | 0.000 | 0.168 | 0.185 | 7.422 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.845 | 0.000 | 0.128 | 0.149 | 6.512 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.818 | 0.000 | 0.108 | 0.140 | 6.302 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.834 | 0.000 | 0.105 | 0.145 | 9.079 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.803 | 0.000 | 0.168 | 0.185 | 11.992 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.823 | 0.000 | 0.138 | 0.162 | 7.947 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.802 | 0.000 | 0.090 | 0.124 | 6.902 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.813 | 0.000 | 0.079 | 0.109 | 9.544 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.806 | 0.000 | 0.196 | 0.217 | 9.562 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.811 | 0.000 | 0.121 | 0.142 | 8.374 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.776 | 0.000 | 0.035 | 0.076 | 7.081 | 0.001 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.781 | 0.000 | 0.025 | 0.064 | 9.407 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.774 | 0.000 | 0.124 | 0.144 | 9.097 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.787 | 0.000 | 0.066 | 0.101 | 8.372 | 0.001 | yes | yes/yes/yes |
| 6 | raw | 0.766 | 0.000 | 0.033 | 0.075 | 6.220 | 0.001 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.768 | 0.000 | 0.008 | 0.049 | 9.047 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.756 | 0.000 | 0.119 | 0.135 | 9.868 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.775 | 0.000 | 0.075 | 0.102 | 8.129 | 0.001 | yes | yes/yes/yes |
| 7 | raw | 0.765 | 0.000 | 0.031 | 0.077 | 6.845 | 0.001 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.756 | 0.000 | 0.007 | 0.044 | 11.319 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.748 | 0.000 | 0.113 | 0.131 | 8.918 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.771 | 0.000 | 0.073 | 0.096 | 7.974 | 0.001 | yes | yes/yes/yes |

### NC_chain__NC-true-full__months (real-calendar control (decision 7)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.114 | 0.000 | 65 | 65 | 46 | 46 | 0.829 | 0.639 | 44.472 | 39.010 | 44.472 | 39.010 | 0.001 | 0.006 | 0.014 | 0.014 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.108 | 0.000 | 65 | 65 | 41 | 41 | 0.730 | 0.610 | 44.183 | 38.248 | 44.183 | 38.248 | -0.000 | 0.001 | 0.016 | 0.007 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 40 | 40 | 0.753 | 0.593 | 44.276 | 38.754 | 44.276 | 38.754 | 0.011 | 0.000 | 0.025 | 0.006 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.105 | 0.000 | 65 | 65 | 38 | 38 | 0.707 | 0.533 | 44.491 | 38.499 | 44.491 | 38.499 | 0.007 | -0.006 | 0.025 | 0.002 | yes | yes | yes | yes | n/a |
| 5 | 500 | no | 0.104 | 0.000 | 65 | 65 | 37 | 37 | 0.684 | 0.542 | 44.868 | 38.094 | 44.868 | 38.094 | -0.005 | -0.020 | 0.016 | -0.009 | yes | yes | yes | yes | n/a |
| 6 | 600 | no | 0.103 | 0.000 | 65 | 65 | 35 | 35 | 0.641 | 0.534 | 44.417 | 37.762 | 44.417 | 37.762 | -0.004 | -0.014 | 0.016 | -0.005 | yes | yes | yes | yes | n/a |
| 7 | 700 | no | 0.102 | 0.000 | 65 | 65 | 34 | 34 | 0.641 | 0.544 | 43.601 | 36.632 | 43.601 | 36.632 | -0.004 | -0.013 | 0.019 | -0.002 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.799 | 0.003 | 0.051 | 0.117 | 3.896 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.867 | 0.003 | 0.108 | 0.160 | 5.466 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.886 | 0.003 | 0.168 | 0.178 | 6.869 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.857 | 0.003 | 0.125 | 0.155 | 5.845 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.799 | 0.003 | 0.064 | 0.100 | 4.420 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.848 | 0.003 | 0.120 | 0.181 | 6.541 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.905 | 0.003 | 0.186 | 0.219 | 7.320 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.857 | 0.003 | 0.140 | 0.176 | 5.465 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.799 | 0.003 | 0.074 | 0.113 | 5.697 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.876 | 0.003 | 0.137 | 0.181 | 5.646 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.886 | 0.003 | 0.081 | 0.120 | 8.031 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.867 | 0.003 | 0.157 | 0.181 | 5.720 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.809 | 0.003 | 0.085 | 0.115 | 4.639 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.876 | 0.003 | 0.148 | 0.189 | 6.674 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.886 | 0.003 | 0.094 | 0.120 | 8.597 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.896 | 0.003 | 0.174 | 0.185 | 6.223 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.819 | 0.003 | 0.045 | 0.113 | 5.113 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.876 | 0.003 | 0.135 | 0.180 | 6.119 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.886 | 0.003 | 0.086 | 0.120 | 8.364 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.876 | 0.003 | 0.174 | 0.181 | 9.167 | 0.003 | yes | yes/yes/yes |
| 6 | raw | 0.809 | 0.003 | 0.053 | 0.112 | 5.471 | 0.003 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.876 | 0.003 | 0.138 | 0.193 | 6.539 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.886 | 0.003 | 0.078 | 0.120 | 7.928 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.876 | 0.003 | 0.152 | 0.192 | 8.844 | 0.003 | yes | yes/yes/yes |
| 7 | raw | 0.809 | 0.003 | 0.039 | 0.109 | 5.620 | 0.003 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.876 | 0.003 | 0.126 | 0.181 | 6.360 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.876 | 0.003 | 0.073 | 0.120 | 7.719 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.876 | 0.003 | 0.174 | 0.192 | 5.765 | 0.003 | yes | yes/yes/yes |

### NC_chain__NC-true-full__months (real-calendar control (decision 7)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.167 | 0.000 | 65 | 195 | 35 | 105 | 0.778 | 0.756 | 80.511 | 77.446 | 80.511 | 77.446 | -0.040 | -0.027 | -0.000 | 0.026 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.162 | 0.000 | 65 | 195 | 27 | 81 | 0.620 | 0.614 | 80.198 | 72.878 | 80.198 | 72.878 | -0.085 | -0.058 | 0.012 | 0.044 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.160 | 0.000 | 65 | 195 | 25 | 75 | 0.620 | 0.533 | 71.875 | 68.969 | 71.875 | 68.969 | -0.049 | -0.018 | 0.062 | 0.096 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.160 | 0.000 | 65 | 195 | 24 | 72 | 0.662 | 0.478 | 74.714 | 66.530 | 74.714 | 66.530 | -0.060 | -0.010 | 0.051 | 0.138 | yes | yes | yes | yes | n/a |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 23 | 69 | 0.620 | 0.457 | 65.747 | 64.602 | 65.747 | 64.602 | -0.034 | 0.013 | 0.065 | 0.157 | yes | yes | yes | yes | n/a |
| 6 | 600 | no | 0.158 | 0.000 | 65 | 195 | 23 | 69 | 0.641 | 0.457 | 64.233 | 62.618 | 64.233 | 62.618 | -0.031 | 0.014 | 0.082 | 0.168 | yes | yes | yes | yes | n/a |
| 7 | 700 | no | 0.157 | 0.000 | 65 | 195 | 22 | 66 | 0.620 | 0.435 | 73.477 | 61.682 | 73.477 | 61.682 | -0.029 | 0.013 | 0.074 | 0.160 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.852 | 0.000 | 0.093 | 0.124 | 7.111 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.839 | 0.000 | 0.089 | 0.137 | 7.498 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.829 | 0.000 | 0.084 | 0.118 | 7.434 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.841 | 0.000 | 0.099 | 0.139 | 6.511 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.859 | 0.000 | 0.118 | 0.148 | 6.824 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.856 | 0.000 | 0.101 | 0.149 | 6.566 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.837 | 0.000 | 0.087 | 0.119 | 8.011 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.850 | 0.000 | 0.088 | 0.141 | 6.743 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.818 | 0.000 | 0.108 | 0.140 | 6.302 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.827 | 0.000 | 0.109 | 0.159 | 6.456 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.791 | 0.000 | 0.093 | 0.118 | 6.340 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.823 | 0.000 | 0.091 | 0.135 | 6.294 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.802 | 0.000 | 0.090 | 0.124 | 6.902 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.809 | 0.000 | 0.096 | 0.142 | 6.037 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.790 | 0.000 | 0.111 | 0.139 | 8.894 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.814 | 0.000 | 0.102 | 0.134 | 6.013 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.776 | 0.000 | 0.035 | 0.076 | 7.081 | 0.001 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.794 | 0.000 | 0.046 | 0.099 | 6.097 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.775 | 0.000 | 0.068 | 0.093 | 9.512 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.789 | 0.000 | 0.055 | 0.094 | 5.645 | 0.001 | yes | yes/yes/yes |
| 6 | raw | 0.766 | 0.000 | 0.033 | 0.075 | 6.220 | 0.001 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.784 | 0.000 | 0.032 | 0.093 | 6.956 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.768 | 0.000 | 0.058 | 0.088 | 9.849 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.780 | 0.000 | 0.025 | 0.077 | 5.916 | 0.001 | yes | yes/yes/yes |
| 7 | raw | 0.765 | 0.000 | 0.031 | 0.077 | 6.845 | 0.001 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.779 | 0.000 | 0.043 | 0.098 | 6.699 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.770 | 0.000 | 0.109 | 0.130 | 10.656 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.783 | 0.000 | 0.044 | 0.086 | 6.025 | 0.001 | yes | yes/yes/yes |

### NC_chain__NC-true-full__months (real-calendar control (decision 7)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.167 | 0.000 | 65 | 195 | 40 | 120 | 0.730 | 0.700 | 60.473 | 60.172 | 60.473 | 60.172 | 0.039 | 0.031 | 0.046 | 0.062 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.162 | 0.000 | 65 | 195 | 37 | 111 | 0.662 | 0.577 | 60.730 | 60.826 | 60.730 | 60.826 | 0.026 | 0.019 | 0.027 | 0.051 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.160 | 0.000 | 65 | 195 | 34 | 102 | 0.580 | 0.519 | 62.699 | 62.749 | 62.699 | 62.749 | 0.041 | -0.020 | 0.049 | -0.017 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.160 | 0.000 | 65 | 195 | 33 | 99 | 0.600 | 0.418 | 65.011 | 65.134 | 65.011 | 65.134 | 0.044 | -0.051 | 0.050 | -0.047 | yes | yes | yes | yes | n/a |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 32 | 96 | 0.561 | 0.426 | 68.325 | 68.654 | 68.325 | 68.654 | 0.036 | -0.061 | 0.052 | -0.053 | yes | yes | yes | yes | n/a |
| 6 | 600 | no | 0.158 | 0.000 | 65 | 195 | 31 | 93 | 0.471 | 0.434 | 71.106 | 71.406 | 71.106 | 71.406 | 0.027 | -0.070 | 0.037 | -0.059 | yes | yes | yes | yes | n/a |
| 7 | 700 | no | 0.157 | 0.000 | 65 | 195 | 31 | 93 | 0.506 | 0.382 | 73.861 | 73.765 | 73.861 | 73.765 | 0.037 | -0.087 | 0.037 | -0.071 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.799 | 0.003 | 0.051 | 0.117 | 3.896 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.828 | 0.003 | 0.083 | 0.218 | 15.688 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.848 | 0.003 | 0.129 | 0.194 | 14.160 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.819 | 0.003 | 0.023 | 0.146 | 18.742 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.799 | 0.003 | 0.064 | 0.100 | 4.420 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.848 | 0.003 | 0.124 | 0.221 | 11.863 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.838 | 0.003 | 0.137 | 0.191 | 10.984 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.799 | 0.003 | 0.052 | 0.150 | 12.599 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.799 | 0.003 | 0.074 | 0.113 | 5.697 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.819 | 0.003 | 0.126 | 0.215 | 12.888 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.819 | 0.003 | 0.157 | 0.203 | 10.850 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.790 | 0.003 | 0.043 | 0.138 | 14.618 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.809 | 0.003 | 0.085 | 0.115 | 4.639 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.828 | 0.003 | 0.116 | 0.228 | 15.552 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.809 | 0.003 | 0.126 | 0.202 | 10.032 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.790 | 0.003 | 0.058 | 0.155 | 14.790 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.819 | 0.003 | 0.045 | 0.113 | 5.113 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.819 | 0.003 | 0.091 | 0.198 | 10.662 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.809 | 0.003 | 0.086 | 0.164 | 9.087 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.790 | 0.003 | 0.030 | 0.120 | 11.645 | 0.003 | yes | yes/yes/yes |
| 6 | raw | 0.809 | 0.003 | 0.053 | 0.112 | 5.471 | 0.003 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.838 | 0.003 | 0.115 | 0.209 | 12.221 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.809 | 0.003 | 0.127 | 0.176 | 8.963 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.799 | 0.003 | 0.056 | 0.117 | 11.932 | 0.003 | yes | yes/yes/yes |
| 7 | raw | 0.809 | 0.003 | 0.039 | 0.109 | 5.620 | 0.003 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.809 | 0.003 | 0.111 | 0.198 | 8.050 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.799 | 0.003 | 0.133 | 0.177 | 9.651 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.790 | 0.003 | 0.045 | 0.131 | 8.888 | 0.003 | yes | yes/yes/yes |

### NC_chain__NC-true-lora64__months (real-calendar control (decision 7)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.108 | 0.000 | 65 | 65 | 51 | 51 | 0.829 | 0.742 | 52.497 | 43.809 | 52.497 | 43.809 | -0.034 | -0.049 | 0.092 | 0.075 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.107 | 0.000 | 65 | 65 | 47 | 47 | 0.803 | 0.657 | 50.648 | 46.030 | 50.648 | 46.030 | -0.024 | -0.026 | 0.090 | 0.097 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 43 | 43 | 0.753 | 0.597 | 50.202 | 46.668 | 50.202 | 46.668 | 0.004 | 0.016 | 0.106 | 0.129 | yes | yes | no | yes | n/a |
| 4 | 400 | no | 0.105 | 0.000 | 62 | 62 | 41 | 41 | 0.703 | 0.567 | 51.356 | 47.191 | 51.356 | 47.191 | -0.011 | -0.004 | 0.106 | 0.121 | yes | yes | no | yes | n/a |
| 5 | 500 | no | 0.105 | 0.000 | 58 | 58 | 39 | 39 | 0.649 | 0.515 | 51.235 | 47.353 | 51.235 | 47.353 | 0.017 | 0.022 | 0.123 | 0.138 | no | yes | no | no | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.855 | 0.000 | 0.063 | 0.091 | 7.773 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.841 | 0.000 | 0.042 | 0.069 | 7.731 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.847 | 0.000 | 0.135 | 0.164 | 7.782 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.848 | 0.000 | 0.075 | 0.105 | 7.820 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.793 | 0.000 | 0.062 | 0.091 | 6.250 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.791 | 0.000 | 0.031 | 0.064 | 7.460 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.777 | 0.000 | 0.132 | 0.153 | 8.073 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.795 | 0.000 | 0.098 | 0.123 | 6.929 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.743 | 0.000 | 0.026 | 0.056 | 6.390 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.747 | 0.000 | -0.010 | 0.022 | 8.087 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.766 | 0.000 | 0.140 | 0.168 | 9.550 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.768 | 0.000 | 0.068 | 0.104 | 7.387 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.713 | 0.000 | 0.016 | 0.049 | 7.103 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.721 | 0.000 | -0.034 | 0.005 | 9.901 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.754 | 0.000 | 0.134 | 0.164 | 9.379 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.731 | 0.000 | 0.027 | 0.062 | 8.427 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.688 | 0.000 | -0.053 | -0.020 | 7.460 | 0.001 | no | yes/no/yes |
| 5 | full_reconstruction | 0.686 | 0.000 | -0.111 | -0.074 | 8.639 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.742 | 0.000 | 0.061 | 0.112 | 9.341 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.708 | 0.000 | -0.060 | -0.026 | 8.489 | 0.001 | no | yes/no/yes |

### NC_chain__NC-true-lora64__months (real-calendar control (decision 7)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.108 | 0.000 | 65 | 65 | 50 | 50 | 0.730 | 0.705 | 44.636 | 39.560 | 44.636 | 39.560 | -0.021 | -0.019 | 0.005 | 0.005 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.107 | 0.000 | 65 | 65 | 41 | 41 | 0.730 | 0.638 | 43.412 | 38.844 | 43.412 | 38.844 | 0.010 | 0.012 | 0.041 | 0.037 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 38 | 38 | 0.730 | 0.586 | 60.218 | 39.340 | 60.218 | 39.340 | 0.007 | 0.004 | 0.032 | 0.016 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.105 | 0.000 | 65 | 65 | 36 | 36 | 0.684 | 0.552 | 44.348 | 38.868 | 44.348 | 38.868 | -0.007 | -0.008 | 0.017 | 0.003 | yes | yes | yes | yes | n/a |
| 5 | 500 | no | 0.105 | 0.000 | 65 | 65 | 36 | 36 | 0.620 | 0.525 | 44.348 | 38.409 | 44.348 | 38.409 | 0.013 | 0.011 | 0.042 | 0.023 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.780 | 0.003 | 0.031 | 0.090 | 4.367 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.857 | 0.003 | 0.099 | 0.161 | 6.136 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.857 | 0.003 | 0.063 | 0.132 | 6.905 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.876 | 0.003 | 0.139 | 0.164 | 9.092 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.790 | 0.003 | 0.027 | 0.094 | 7.287 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.857 | 0.003 | 0.114 | 0.161 | 9.455 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.876 | 0.003 | 0.112 | 0.151 | 9.269 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.876 | 0.003 | 0.153 | 0.160 | 13.583 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.790 | 0.003 | 0.061 | 0.130 | 8.367 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.867 | 0.003 | 0.117 | 0.175 | 8.122 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.886 | 0.003 | 0.101 | 0.154 | 10.237 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.876 | 0.003 | 0.131 | 0.192 | 9.933 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.790 | 0.003 | 0.035 | 0.065 | 7.491 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.848 | 0.003 | 0.062 | 0.142 | 9.913 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.876 | 0.003 | 0.033 | 0.090 | 10.024 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.867 | 0.003 | 0.091 | 0.174 | 8.975 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.790 | 0.003 | 0.035 | 0.115 | 6.922 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.867 | 0.003 | 0.102 | 0.192 | 8.593 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.886 | 0.003 | 0.072 | 0.115 | 8.332 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.886 | 0.003 | 0.131 | 0.195 | 7.223 | 0.003 | yes | yes/yes/yes |

### NC_chain__NC-true-lora64__months (real-calendar control (decision 7)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.161 | 0.000 | 65 | 195 | 29 | 87 | 0.662 | 0.622 | 78.600 | 77.289 | 78.600 | 77.289 | -0.079 | -0.081 | 0.042 | 0.052 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.160 | 0.000 | 65 | 195 | 26 | 78 | 0.620 | 0.591 | 73.866 | 73.146 | 73.866 | 73.146 | -0.062 | -0.036 | 0.043 | 0.071 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.159 | 0.000 | 65 | 195 | 23 | 69 | 0.662 | 0.489 | 70.372 | 69.349 | 70.372 | 69.349 | -0.017 | -0.016 | 0.071 | 0.099 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.159 | 0.000 | 65 | 195 | 22 | 66 | 0.684 | 0.467 | 68.920 | 67.626 | 68.920 | 67.626 | -0.050 | -0.007 | 0.056 | 0.142 | yes | yes | yes | yes | n/a |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 22 | 66 | 0.707 | 0.467 | 66.946 | 67.026 | 66.946 | 67.026 | -0.016 | 0.022 | 0.075 | 0.156 | no | no | no | no | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.855 | 0.000 | 0.063 | 0.091 | 7.773 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.852 | 0.000 | 0.035 | 0.073 | 7.460 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.813 | 0.000 | 0.026 | 0.056 | 7.348 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.854 | 0.000 | 0.033 | 0.067 | 7.508 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.793 | 0.000 | 0.062 | 0.091 | 6.250 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.811 | 0.000 | 0.056 | 0.102 | 6.582 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.773 | 0.000 | 0.039 | 0.086 | 6.836 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.812 | 0.000 | 0.050 | 0.091 | 6.377 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.743 | 0.000 | 0.026 | 0.056 | 6.390 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.782 | 0.000 | 0.027 | 0.080 | 6.828 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.760 | 0.000 | 0.086 | 0.109 | 8.281 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.777 | 0.000 | 0.018 | 0.051 | 6.083 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.713 | 0.000 | 0.016 | 0.049 | 7.103 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.739 | 0.000 | 0.008 | 0.072 | 6.804 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.727 | 0.000 | 0.067 | 0.094 | 10.462 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.734 | 0.000 | 0.004 | 0.043 | 6.656 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.688 | 0.000 | -0.053 | -0.020 | 7.460 | 0.001 | no | yes/no/yes |
| 5 | full_reconstruction | 0.720 | 0.000 | -0.049 | 0.002 | 7.179 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.708 | 0.000 | -0.001 | 0.033 | 10.558 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_statistical_support | 0.729 | 0.000 | -0.050 | -0.005 | 6.885 | 0.001 | no | yes/no/yes |

### NC_chain__NC-true-lora64__months (real-calendar control (decision 7)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.161 | 0.000 | 65 | 195 | 41 | 123 | 0.684 | 0.536 | 60.410 | 59.254 | 60.410 | 59.254 | -0.078 | -0.031 | -0.074 | -0.031 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.160 | 0.000 | 65 | 195 | 35 | 105 | 0.620 | 0.569 | 60.019 | 60.246 | 60.019 | 60.246 | 0.024 | 0.019 | 0.027 | 0.023 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.159 | 0.000 | 65 | 195 | 33 | 99 | 0.542 | 0.500 | 71.037 | 61.990 | 71.037 | 61.990 | 0.023 | -0.086 | 0.025 | -0.082 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.159 | 0.000 | 65 | 195 | 31 | 93 | 0.506 | 0.462 | 63.495 | 63.722 | 63.495 | 63.722 | 0.020 | -0.107 | 0.025 | -0.105 | no | yes | yes | yes | n/a |
| 5 | 500 | no | 0.159 | 0.000 | 65 | 195 | 30 | 90 | 0.488 | 0.442 | 65.981 | 66.030 | 65.981 | 66.030 | 0.035 | -0.111 | 0.050 | -0.110 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.780 | 0.003 | 0.031 | 0.090 | 4.367 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.819 | 0.003 | 0.090 | 0.185 | 12.268 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.848 | 0.003 | 0.115 | 0.183 | 12.079 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.799 | 0.003 | 0.017 | 0.116 | 14.302 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.790 | 0.003 | 0.027 | 0.094 | 7.287 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.838 | 0.003 | 0.114 | 0.219 | 13.566 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.838 | 0.003 | 0.151 | 0.205 | 13.939 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.790 | 0.003 | 0.027 | 0.093 | 14.813 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.790 | 0.003 | 0.061 | 0.130 | 8.367 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.828 | 0.003 | 0.135 | 0.220 | 14.406 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.848 | 0.003 | 0.185 | 0.218 | 13.174 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.790 | 0.003 | 0.040 | 0.115 | 14.313 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.790 | 0.003 | 0.035 | 0.065 | 7.491 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.819 | 0.003 | 0.026 | 0.122 | 15.008 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.876 | 0.003 | 0.077 | 0.206 | 12.339 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.790 | 0.003 | -0.017 | 0.081 | 12.778 | 0.003 | no | yes/no/yes |
| 5 | raw | 0.790 | 0.003 | 0.035 | 0.115 | 6.922 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.809 | 0.003 | 0.057 | 0.143 | 13.744 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.819 | 0.003 | 0.123 | 0.201 | 9.982 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.771 | 0.003 | 0.001 | 0.072 | 11.912 | 0.003 | yes | yes/yes/yes |

### NC_chain__NC-true-full__days_of_week (real-calendar control (decision 7)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.112 | 0.000 | 65 | 65 | 64 | 64 | 0.882 | 0.778 | 66.507 | 46.757 | 66.507 | 46.757 | -0.029 | -0.017 | -0.016 | -0.000 | yes | yes | no | yes | n/a |
| 2 | 200 | no | 0.108 | 0.000 | 65 | 65 | 57 | 57 | 0.803 | 0.681 | 64.709 | 45.912 | 64.709 | 45.912 | -0.006 | 0.001 | 0.022 | 0.028 | no | yes | no | no | n/a |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 50 | 50 | 0.803 | 0.676 | 64.587 | 45.343 | 64.587 | 45.343 | -0.010 | 0.010 | 0.009 | 0.029 | no | yes | no | no | n/a |
| 4 | 400 | no | 0.105 | 0.000 | 65 | 65 | 46 | 46 | 0.707 | 0.618 | 64.236 | 44.546 | 64.236 | 44.546 | -0.008 | 0.020 | 0.027 | 0.050 | no | yes | no | no | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.732 | 0.000 | 0.003 | 0.052 | 8.872 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.725 | 0.000 | -0.015 | 0.044 | 10.581 | 0.001 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.721 | 0.000 | 0.043 | 0.091 | 10.382 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.733 | 0.000 | 0.009 | 0.059 | 12.513 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.710 | 0.000 | -0.023 | 0.014 | 6.570 | 0.001 | no | yes/no/yes |
| 2 | full_reconstruction | 0.703 | 0.000 | -0.050 | -0.009 | 11.472 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.730 | 0.000 | 0.052 | 0.089 | 10.384 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.730 | 0.000 | -0.007 | 0.038 | 10.334 | 0.001 | no | yes/no/yes |
| 3 | raw | 0.709 | 0.000 | -0.028 | 0.014 | 6.660 | 0.001 | no | yes/no/yes |
| 3 | full_reconstruction | 0.708 | 0.000 | -0.055 | -0.012 | 11.795 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.700 | 0.000 | 0.040 | 0.075 | 12.909 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.727 | 0.000 | -0.016 | 0.029 | 12.285 | 0.001 | no | yes/no/yes |
| 4 | raw | 0.701 | 0.000 | -0.035 | 0.010 | 6.691 | 0.001 | no | yes/no/yes |
| 4 | full_reconstruction | 0.700 | 0.000 | -0.062 | -0.022 | 12.550 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.699 | 0.000 | 0.046 | 0.085 | 13.013 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.721 | 0.000 | -0.018 | 0.026 | 11.332 | 0.001 | no | yes/no/yes |

### NC_chain__NC-true-full__days_of_week (real-calendar control (decision 7)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.112 | 0.000 | 65 | 65 | 49 | 49 | 0.753 | 0.635 | 44.562 | 39.934 | 44.562 | 39.934 | -0.030 | -0.020 | -0.013 | 0.004 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.108 | 0.000 | 65 | 65 | 39 | 39 | 0.561 | 0.453 | 70.258 | 59.625 | 70.258 | 59.625 | -0.014 | -0.025 | -0.012 | -0.020 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.105 | 0.000 | 65 | 65 | 35 | 35 | 0.524 | 0.413 | 63.512 | 60.891 | 63.512 | 60.891 | -0.017 | -0.021 | -0.010 | -0.007 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.105 | 0.000 | 62 | 62 | 34 | 34 | 0.518 | 0.419 | 64.346 | 61.631 | 64.346 | 61.631 | 0.011 | 0.003 | 0.015 | 0.016 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.761 | 0.003 | 0.053 | 0.125 | 4.889 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.809 | 0.003 | 0.109 | 0.173 | 5.938 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.867 | 0.003 | 0.061 | 0.178 | 7.954 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.848 | 0.003 | 0.145 | 0.205 | 5.892 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.751 | 0.003 | 0.154 | 0.182 | 5.914 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.790 | 0.003 | 0.150 | 0.187 | 5.667 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.790 | 0.003 | 0.164 | 0.231 | 9.463 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.809 | 0.003 | 0.154 | 0.199 | 4.830 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.722 | 0.003 | 0.158 | 0.213 | 5.607 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.790 | 0.003 | 0.165 | 0.234 | 4.841 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.799 | 0.003 | 0.193 | 0.241 | 7.123 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.771 | 0.003 | 0.206 | 0.222 | 4.599 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.742 | 0.003 | 0.129 | 0.171 | 8.022 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.790 | 0.003 | 0.151 | 0.178 | 6.368 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.790 | 0.003 | 0.176 | 0.206 | 10.190 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.790 | 0.003 | 0.191 | 0.207 | 6.091 | 0.003 | yes | yes/yes/yes |

### NC_chain__NC-true-full__days_of_week (real-calendar control (decision 7)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.165 | 0.000 | 65 | 195 | 41 | 123 | 0.803 | 0.700 | 81.657 | 77.582 | 81.657 | 77.582 | -0.015 | -0.014 | 0.004 | -0.009 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.162 | 0.000 | 65 | 195 | 35 | 105 | 0.707 | 0.612 | 78.554 | 73.150 | 78.554 | 73.150 | 0.006 | 0.068 | 0.017 | 0.155 | yes | yes | no | no | n/a |
| 3 | 300 | no | 0.159 | 0.000 | 65 | 195 | 33 | 99 | 0.707 | 0.571 | 76.136 | 69.296 | 76.136 | 69.296 | 0.007 | 0.061 | 0.026 | 0.139 | no | yes | no | no | n/a |
| 4 | 400 | no | 0.159 | 0.000 | 65 | 195 | 31 | 93 | 0.684 | 0.531 | 74.372 | 66.315 | 74.372 | 66.315 | 0.017 | 0.081 | 0.028 | 0.180 | no | yes | no | no | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.732 | 0.000 | 0.003 | 0.052 | 8.872 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.730 | 0.000 | 0.033 | 0.115 | 11.292 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.688 | 0.000 | 0.011 | 0.082 | 11.122 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.743 | 0.000 | 0.059 | 0.120 | 9.498 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.710 | 0.000 | -0.023 | 0.014 | 6.570 | 0.001 | no | yes/no/yes |
| 2 | full_reconstruction | 0.707 | 0.000 | -0.012 | 0.080 | 10.805 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.726 | 0.000 | 0.027 | 0.091 | 10.510 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.737 | 0.000 | 0.025 | 0.102 | 11.958 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.709 | 0.000 | -0.028 | 0.014 | 6.660 | 0.001 | no | yes/no/yes |
| 3 | full_reconstruction | 0.710 | 0.000 | -0.033 | 0.061 | 10.080 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.715 | 0.000 | 0.044 | 0.113 | 10.459 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.721 | 0.000 | -0.008 | 0.060 | 11.173 | 0.001 | no | yes/no/yes |
| 4 | raw | 0.701 | 0.000 | -0.035 | 0.010 | 6.691 | 0.001 | no | yes/no/yes |
| 4 | full_reconstruction | 0.700 | 0.000 | -0.048 | 0.049 | 10.439 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.736 | 0.000 | 0.068 | 0.121 | 9.198 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.715 | 0.000 | -0.022 | 0.039 | 10.023 | 0.001 | no | yes/no/yes |

### NC_chain__NC-true-full__days_of_week (real-calendar control (decision 7)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.165 | 0.000 | 65 | 195 | 42 | 126 | 0.662 | 0.642 | 61.888 | 61.736 | 61.888 | 61.736 | 0.006 | 0.014 | 0.007 | 0.025 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.162 | 0.000 | 65 | 195 | 29 | 87 | 0.506 | 0.542 | 70.339 | 61.942 | 70.339 | 61.942 | 0.052 | 0.022 | 0.070 | 0.033 | yes | yes | yes | yes | n/a |
| 3 | 300 | no | 0.159 | 0.000 | 65 | 195 | 24 | 72 | 0.488 | 0.468 | 66.794 | 63.429 | 66.794 | 63.429 | 0.062 | 0.028 | 0.094 | 0.030 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.159 | 0.000 | 65 | 195 | 22 | 66 | 0.438 | 0.426 | 69.356 | 66.186 | 69.356 | 66.186 | 0.084 | 0.039 | 0.105 | 0.046 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.761 | 0.003 | 0.053 | 0.125 | 4.889 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.799 | 0.003 | 0.148 | 0.250 | 13.105 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.828 | 0.003 | 0.134 | 0.243 | 12.859 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.771 | 0.003 | 0.077 | 0.168 | 15.449 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.751 | 0.003 | 0.154 | 0.182 | 5.914 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.771 | 0.003 | 0.215 | 0.271 | 14.356 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.828 | 0.003 | 0.236 | 0.305 | 13.637 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.771 | 0.003 | 0.204 | 0.258 | 16.606 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.722 | 0.003 | 0.158 | 0.213 | 5.607 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.761 | 0.003 | 0.207 | 0.287 | 10.618 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.809 | 0.003 | 0.252 | 0.317 | 10.564 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.761 | 0.003 | 0.182 | 0.241 | 11.993 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.742 | 0.003 | 0.129 | 0.171 | 8.022 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.761 | 0.003 | 0.193 | 0.251 | 12.839 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.799 | 0.003 | 0.234 | 0.277 | 10.092 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.751 | 0.003 | 0.156 | 0.218 | 17.718 | 0.006 | yes | yes/yes/yes |

### NC_chain__NC-true-lora64__days_of_week (real-calendar control (decision 7)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.112 | 0.000 | 65 | 65 | 64 | 64 | 0.855 | 0.707 | 63.725 | 46.397 | 63.725 | 46.397 | 0.022 | 0.006 | 0.044 | 0.013 | yes | yes | no | yes | n/a |
| 2 | 200 | no | 0.106 | 0.000 | 65 | 65 | 52 | 52 | 0.778 | 0.731 | 64.332 | 46.848 | 74.096 | 59.728 | 0.013 | 0.008 | 0.044 | 0.030 | no | yes | no | no | n/a |
| 3 | 300 | no | 0.104 | 0.000 | 65 | 65 | 47 | 47 | 0.753 | 0.609 | 64.379 | 46.462 | 64.379 | 46.462 | 0.007 | 0.009 | 0.026 | 0.027 | no | yes | no | no | n/a |
| 4 | 400 | no | 0.104 | 0.000 | 65 | 65 | 44 | 44 | 0.662 | 0.588 | 49.281 | 45.867 | 49.281 | 45.867 | -0.014 | 0.005 | 0.014 | 0.028 | yes | yes | no | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.731 | 0.000 | 0.012 | 0.050 | 8.063 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.719 | 0.000 | -0.025 | 0.025 | 11.160 | 0.001 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.728 | 0.000 | 0.003 | 0.045 | 12.590 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.743 | 0.000 | 0.034 | 0.079 | 10.653 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.688 | 0.000 | -0.028 | 0.021 | 8.344 | 0.001 | no | yes/no/yes |
| 2 | full_reconstruction | 0.707 | 0.000 | -0.062 | -0.019 | 11.622 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.723 | 0.000 | 0.055 | 0.093 | 11.496 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.733 | 0.000 | -0.008 | 0.030 | 11.553 | 0.001 | no | yes/no/yes |
| 3 | raw | 0.717 | 0.000 | -0.010 | 0.035 | 9.359 | 0.001 | no | yes/no/yes |
| 3 | full_reconstruction | 0.702 | 0.000 | -0.059 | -0.010 | 12.299 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.715 | 0.000 | 0.044 | 0.087 | 12.007 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.726 | 0.000 | -0.015 | 0.023 | 11.530 | 0.001 | no | yes/no/yes |
| 4 | raw | 0.715 | 0.000 | 0.010 | 0.045 | 9.984 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.711 | 0.000 | -0.053 | -0.004 | 12.381 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.714 | 0.000 | 0.051 | 0.088 | 11.630 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.738 | 0.000 | 0.005 | 0.039 | 11.029 | 0.001 | yes | yes/yes/yes |

### NC_chain__NC-true-lora64__days_of_week (real-calendar control (decision 7)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.112 | 0.000 | 65 | 65 | 52 | 52 | 0.542 | 0.472 | 69.529 | 59.390 | 69.529 | 59.390 | -0.041 | -0.036 | -0.024 | -0.009 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.106 | 0.000 | 65 | 65 | 38 | 38 | 0.506 | 0.508 | 71.343 | 61.612 | 71.343 | 61.612 | 0.000 | -0.030 | 0.007 | -0.028 | yes | no | yes | no | n/a |
| 3 | 300 | no | 0.104 | 0.000 | 65 | 65 | 40 | 40 | 0.455 | 0.446 | 71.492 | 62.584 | 71.492 | 62.584 | 0.019 | -0.015 | 0.019 | -0.011 | yes | no | yes | yes | n/a |
| 4 | 400 | no | 0.104 | 0.000 | 58 | 58 | 38 | 38 | 0.470 | 0.438 | 64.111 | 64.171 | 64.111 | 64.171 | 0.011 | 0.022 | 0.020 | 0.033 | yes | no | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.665 | 0.003 | 0.141 | 0.188 | 11.153 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.761 | 0.003 | 0.172 | 0.229 | 9.298 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.819 | 0.003 | 0.173 | 0.212 | 19.416 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.780 | 0.003 | 0.209 | 0.258 | 15.528 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.713 | 0.003 | -0.001 | 0.059 | 10.137 | 0.003 | no | yes/no/yes |
| 2 | full_reconstruction | 0.732 | 0.003 | 0.050 | 0.100 | 8.550 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.703 | 0.003 | -0.047 | 0.016 | 10.059 | 0.003 | no | yes/no/yes |
| 2 | restricted_to_statistical_support | 0.742 | 0.003 | 0.068 | 0.101 | 9.666 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.693 | 0.003 | 0.024 | 0.043 | 9.248 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.722 | 0.003 | 0.030 | 0.080 | 10.941 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.703 | 0.003 | -0.004 | -0.004 | 17.619 | 0.006 | no | yes/no/yes |
| 3 | restricted_to_statistical_support | 0.722 | 0.003 | 0.045 | 0.103 | 11.134 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.713 | 0.003 | 0.021 | 0.066 | 7.559 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.742 | 0.003 | 0.045 | 0.082 | 8.489 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.722 | 0.003 | -0.051 | 0.022 | 8.408 | 0.003 | no | yes/no/yes |
| 4 | restricted_to_statistical_support | 0.732 | 0.003 | 0.032 | 0.061 | 7.025 | 0.003 | yes | yes/yes/yes |

### NC_chain__NC-true-lora64__days_of_week (real-calendar control (decision 7)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.165 | 0.000 | 65 | 195 | 38 | 114 | 0.707 | 0.640 | 82.415 | 78.040 | 82.415 | 78.040 | 0.008 | 0.058 | 0.031 | 0.107 | yes | yes | no | yes | n/a |
| 2 | 200 | no | 0.158 | 0.000 | 65 | 195 | 31 | 93 | 0.684 | 0.630 | 79.003 | 73.410 | 79.003 | 73.410 | 0.004 | 0.044 | 0.024 | 0.082 | no | yes | no | no | n/a |
| 3 | 300 | no | 0.158 | 0.000 | 65 | 195 | 29 | 87 | 0.684 | 0.587 | 76.950 | 68.874 | 76.950 | 68.874 | 0.001 | 0.052 | 0.026 | 0.102 | no | yes | no | no | n/a |
| 4 | 400 | no | 0.158 | 0.000 | 65 | 195 | 28 | 84 | 0.684 | 0.600 | 67.443 | 66.075 | 67.443 | 66.075 | 0.001 | 0.048 | 0.019 | 0.101 | no | yes | no | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.731 | 0.000 | 0.012 | 0.050 | 8.063 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.697 | 0.000 | -0.005 | 0.088 | 11.102 | 0.001 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.702 | 0.000 | 0.013 | 0.059 | 9.805 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.725 | 0.000 | 0.034 | 0.107 | 10.634 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.688 | 0.000 | -0.028 | 0.021 | 8.344 | 0.001 | no | yes/no/yes |
| 2 | full_reconstruction | 0.687 | 0.000 | -0.029 | 0.071 | 10.619 | 0.001 | no | yes/no/yes |
| 2 | restricted_to_geometric_support | 0.702 | 0.000 | 0.004 | 0.068 | 10.824 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.715 | 0.000 | -0.010 | 0.078 | 9.577 | 0.001 | no | yes/no/yes |
| 3 | raw | 0.717 | 0.000 | -0.010 | 0.035 | 9.359 | 0.001 | no | yes/no/yes |
| 3 | full_reconstruction | 0.699 | 0.000 | -0.014 | 0.082 | 11.878 | 0.001 | no | yes/no/yes |
| 3 | restricted_to_geometric_support | 0.704 | 0.000 | 0.024 | 0.085 | 9.698 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.722 | 0.000 | -0.002 | 0.072 | 10.155 | 0.001 | no | yes/no/yes |
| 4 | raw | 0.715 | 0.000 | 0.010 | 0.045 | 9.984 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.681 | 0.000 | -0.032 | 0.070 | 10.640 | 0.001 | no | yes/no/yes |
| 4 | restricted_to_geometric_support | 0.724 | 0.000 | 0.063 | 0.110 | 9.225 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.708 | 0.000 | -0.006 | 0.065 | 10.462 | 0.001 | no | yes/no/yes |

### NC_chain__NC-true-lora64__days_of_week (real-calendar control (decision 7)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 100 | no | 0.165 | 0.000 | 65 | 195 | 36 | 108 | 0.524 | 0.528 | 72.167 | 63.134 | 72.167 | 63.134 | -0.004 | -0.034 | 0.000 | -0.032 | yes | yes | yes | yes | n/a |
| 2 | 200 | no | 0.158 | 0.000 | 65 | 195 | 21 | 63 | 0.488 | 0.435 | 72.183 | 62.311 | 72.183 | 62.311 | 0.061 | 0.007 | 0.083 | 0.012 | yes | yes | yes | no | n/a |
| 3 | 300 | no | 0.158 | 0.000 | 54 | 162 | 20 | 60 | 0.439 | 0.413 | 74.176 | 65.057 | 74.176 | 65.057 | 0.085 | 0.041 | 0.118 | 0.066 | yes | yes | yes | yes | n/a |
| 4 | 400 | no | 0.158 | 0.000 | 47 | 141 | 18 | 54 | 0.480 | 0.400 | 66.321 | 66.848 | 66.321 | 66.848 | 0.090 | 0.011 | 0.102 | 0.034 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.665 | 0.003 | 0.141 | 0.188 | 11.153 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.722 | 0.003 | 0.216 | 0.301 | 13.733 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.809 | 0.003 | 0.284 | 0.332 | 13.318 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.780 | 0.003 | 0.193 | 0.287 | 15.092 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.713 | 0.003 | -0.001 | 0.059 | 10.137 | 0.003 | no | yes/no/yes |
| 2 | full_reconstruction | 0.684 | 0.003 | 0.067 | 0.117 | 13.841 | 0.006 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.732 | 0.003 | 0.063 | 0.120 | 11.953 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.722 | 0.003 | 0.025 | 0.090 | 15.216 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.693 | 0.003 | 0.024 | 0.043 | 9.248 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.722 | 0.003 | 0.047 | 0.125 | 14.579 | 0.006 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.751 | 0.003 | 0.128 | 0.163 | 9.715 | 0.006 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.722 | 0.003 | 0.037 | 0.079 | 13.788 | 0.006 | yes | yes/yes/yes |
| 4 | raw | 0.713 | 0.003 | 0.021 | 0.066 | 7.559 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.713 | 0.003 | 0.049 | 0.098 | 12.039 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.771 | 0.003 | 0.115 | 0.207 | 9.516 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.693 | 0.003 | 0.025 | 0.073 | 15.898 | 0.003 | yes | yes/yes/yes |

### G6_chain__base_null (base-model null chain (decision 8)), `sae_batchtopk`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | – | no | 0.115 | 0.000 | 65 | 65 | 65 | 65 | 0.882 | 0.803 | 52.039 | 47.433 | 52.039 | 47.433 | -0.021 | -0.026 | -0.009 | -0.013 | yes | yes | no | yes | n/a |
| 2 | – | no | 0.113 | 0.000 | 65 | 65 | 65 | 65 | 0.855 | 0.707 | 52.059 | 47.254 | 52.059 | 47.254 | -0.025 | -0.019 | -0.008 | 0.002 | yes | yes | yes | yes | n/a |
| 3 | – | no | 0.112 | 0.000 | 65 | 65 | 61 | 61 | 0.829 | 0.645 | 51.775 | 47.039 | 51.775 | 47.039 | -0.044 | -0.019 | -0.026 | 0.004 | yes | yes | yes | yes | n/a |
| 4 | – | no | 0.111 | 0.000 | 65 | 65 | 58 | 58 | 0.753 | 0.649 | 51.346 | 46.827 | 51.346 | 46.827 | -0.045 | -0.033 | -0.025 | -0.019 | yes | yes | yes | yes | n/a |
| 5 | – | no | 0.110 | 0.000 | 65 | 65 | 55 | 55 | 0.707 | 0.653 | 50.868 | 46.572 | 50.868 | 46.572 | -0.045 | -0.015 | -0.020 | 0.011 | yes | yes | no | yes | n/a |
| 6 | – | no | 0.110 | 0.000 | 65 | 65 | 53 | 53 | 0.641 | 0.560 | 50.382 | 46.437 | 50.382 | 46.437 | -0.049 | -0.018 | -0.015 | 0.010 | yes | yes | no | yes | n/a |
| 7 | – | no | 0.109 | 0.000 | 65 | 65 | 51 | 51 | 0.620 | 0.554 | 50.045 | 46.429 | 50.045 | 46.429 | -0.052 | -0.020 | -0.017 | 0.010 | yes | yes | no | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.727 | 0.000 | -0.008 | 0.039 | 9.968 | 0.001 | no | yes/no/yes |
| 1 | restricted_to_geometric_support | 0.743 | 0.000 | 0.061 | 0.098 | 10.615 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.743 | 0.000 | 0.016 | 0.061 | 11.663 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.724 | 0.000 | 0.001 | 0.049 | 11.284 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.743 | 0.000 | 0.054 | 0.099 | 11.954 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.747 | 0.000 | 0.024 | 0.068 | 12.178 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.724 | 0.000 | 0.006 | 0.052 | 10.630 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.743 | 0.000 | 0.045 | 0.079 | 11.470 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.747 | 0.000 | 0.027 | 0.072 | 11.993 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.725 | 0.000 | 0.004 | 0.049 | 10.703 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.744 | 0.000 | 0.051 | 0.087 | 11.999 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.747 | 0.000 | 0.031 | 0.073 | 11.245 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.724 | 0.000 | -0.004 | 0.041 | 11.280 | 0.001 | no | yes/no/yes |
| 5 | restricted_to_geometric_support | 0.745 | 0.000 | 0.032 | 0.068 | 12.490 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.748 | 0.000 | 0.028 | 0.069 | 11.173 | 0.001 | yes | yes/yes/yes |
| 6 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.727 | 0.000 | -0.015 | 0.040 | 10.476 | 0.001 | no | yes/no/yes |
| 6 | restricted_to_geometric_support | 0.741 | 0.000 | 0.043 | 0.078 | 12.409 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.753 | 0.000 | 0.034 | 0.077 | 11.420 | 0.001 | yes | yes/yes/yes |
| 7 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.733 | 0.000 | -0.011 | 0.036 | 11.429 | 0.001 | no | yes/no/yes |
| 7 | restricted_to_geometric_support | 0.748 | 0.000 | 0.041 | 0.074 | 12.303 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.752 | 0.000 | 0.032 | 0.069 | 12.597 | 0.001 | yes | yes/yes/yes |

### G6_chain__base_null (base-model null chain (decision 8)), `sae_batchtopk`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | – | no | 0.115 | 0.000 | 65 | 65 | 46 | 46 | 0.829 | 0.667 | 59.557 | 38.992 | 59.557 | 38.992 | 0.012 | -0.003 | 0.030 | 0.002 | yes | yes | yes | yes | n/a |
| 2 | – | no | 0.113 | 0.000 | 65 | 65 | 42 | 42 | 0.829 | 0.655 | 59.622 | 38.413 | 59.622 | 38.413 | 0.011 | -0.010 | 0.031 | -0.008 | yes | yes | yes | yes | n/a |
| 3 | – | no | 0.112 | 0.000 | 65 | 65 | 40 | 40 | 0.778 | 0.649 | 59.752 | 38.157 | 59.752 | 38.157 | 0.012 | -0.014 | 0.032 | -0.012 | yes | yes | yes | yes | n/a |
| 4 | – | no | 0.111 | 0.000 | 65 | 65 | 38 | 38 | 0.778 | 0.559 | 59.792 | 37.961 | 59.792 | 37.961 | 0.014 | -0.018 | 0.037 | -0.015 | yes | yes | yes | yes | n/a |
| 5 | – | no | 0.110 | 0.000 | 65 | 65 | 38 | 38 | 0.753 | 0.614 | 59.755 | 37.506 | 59.755 | 37.506 | 0.014 | -0.017 | 0.038 | -0.017 | yes | yes | yes | yes | n/a |
| 6 | – | no | 0.110 | 0.000 | 65 | 65 | 37 | 37 | 0.730 | 0.569 | 59.569 | 36.845 | 59.569 | 36.845 | 0.014 | -0.016 | 0.038 | -0.015 | yes | yes | yes | yes | n/a |
| 7 | – | no | 0.109 | 0.000 | 65 | 65 | 37 | 37 | 0.662 | 0.596 | 59.392 | 36.268 | 59.392 | 36.268 | 0.018 | -0.016 | 0.041 | -0.014 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.848 | 0.003 | 0.093 | 0.156 | 8.185 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.857 | 0.003 | 0.100 | 0.168 | 6.417 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.848 | 0.003 | 0.122 | 0.160 | 6.434 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.848 | 0.003 | 0.067 | 0.149 | 7.385 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.857 | 0.003 | 0.055 | 0.142 | 9.123 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.848 | 0.003 | 0.109 | 0.156 | 7.010 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.838 | 0.003 | 0.067 | 0.149 | 7.324 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.857 | 0.003 | 0.055 | 0.142 | 9.805 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.857 | 0.003 | 0.109 | 0.156 | 7.952 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.838 | 0.003 | 0.080 | 0.149 | 7.452 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.848 | 0.003 | 0.055 | 0.142 | 9.739 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.857 | 0.003 | 0.109 | 0.156 | 8.192 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.838 | 0.003 | 0.080 | 0.153 | 7.623 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.857 | 0.003 | 0.055 | 0.142 | 8.857 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.857 | 0.003 | 0.109 | 0.167 | 7.435 | 0.003 | yes | yes/yes/yes |
| 6 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.838 | 0.003 | 0.080 | 0.149 | 7.028 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.876 | 0.003 | 0.073 | 0.156 | 9.514 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.857 | 0.003 | 0.109 | 0.167 | 6.588 | 0.003 | yes | yes/yes/yes |
| 7 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.838 | 0.003 | 0.080 | 0.163 | 6.197 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.867 | 0.003 | 0.073 | 0.156 | 9.368 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.857 | 0.003 | 0.133 | 0.181 | 6.783 | 0.003 | yes | yes/yes/yes |

### G6_chain__base_null (base-model null chain (decision 8)), `bsf_vanilla`, months

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | – | no | 0.168 | 0.000 | 65 | 195 | 43 | 129 | 0.803 | 0.642 | 79.576 | 77.754 | 79.576 | 77.754 | -0.008 | 0.001 | 0.012 | 0.005 | yes | yes | yes | yes | n/a |
| 2 | – | no | 0.167 | 0.000 | 65 | 195 | 41 | 123 | 0.707 | 0.604 | 75.567 | 73.911 | 75.567 | 73.911 | -0.009 | -0.002 | -0.001 | 0.024 | yes | yes | yes | yes | n/a |
| 3 | – | no | 0.167 | 0.000 | 65 | 195 | 40 | 120 | 0.753 | 0.615 | 72.344 | 70.644 | 72.344 | 70.644 | -0.013 | -0.007 | -0.004 | 0.018 | yes | yes | yes | yes | n/a |
| 4 | – | no | 0.166 | 0.000 | 65 | 195 | 38 | 114 | 0.707 | 0.577 | 69.731 | 67.948 | 69.731 | 67.948 | -0.013 | -0.019 | -0.005 | 0.007 | yes | yes | yes | yes | n/a |
| 5 | – | no | 0.166 | 0.000 | 65 | 195 | 37 | 111 | 0.684 | 0.588 | 67.686 | 65.804 | 67.686 | 65.804 | -0.004 | -0.013 | 0.006 | 0.006 | yes | yes | yes | yes | n/a |
| 6 | – | no | 0.165 | 0.000 | 65 | 195 | 36 | 108 | 0.662 | 0.538 | 66.083 | 64.074 | 66.083 | 64.074 | -0.006 | -0.001 | 0.005 | 0.016 | yes | yes | yes | yes | n/a |
| 7 | – | no | 0.165 | 0.000 | 65 | 195 | 35 | 105 | 0.600 | 0.463 | 64.841 | 62.907 | 64.841 | 62.907 | -0.013 | 0.011 | 0.019 | 0.033 | yes | yes | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.726 | 0.000 | 0.062 | 0.124 | 10.103 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.696 | 0.000 | 0.026 | 0.088 | 9.775 | 0.001 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.733 | 0.000 | 0.066 | 0.131 | 10.625 | 0.001 | yes | yes/yes/yes |
| 2 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.725 | 0.000 | 0.072 | 0.134 | 9.637 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.726 | 0.000 | 0.082 | 0.117 | 8.835 | 0.001 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.741 | 0.000 | 0.073 | 0.132 | 9.697 | 0.001 | yes | yes/yes/yes |
| 3 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.737 | 0.000 | 0.071 | 0.142 | 10.267 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.726 | 0.000 | 0.040 | 0.104 | 10.782 | 0.001 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.752 | 0.000 | 0.073 | 0.135 | 10.825 | 0.001 | yes | yes/yes/yes |
| 4 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.734 | 0.000 | 0.062 | 0.129 | 8.676 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.743 | 0.000 | 0.128 | 0.164 | 11.056 | 0.001 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.748 | 0.000 | 0.072 | 0.131 | 9.762 | 0.001 | yes | yes/yes/yes |
| 5 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.746 | 0.000 | 0.042 | 0.092 | 10.849 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.754 | 0.000 | 0.116 | 0.155 | 9.819 | 0.001 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.760 | 0.000 | 0.049 | 0.110 | 10.558 | 0.001 | yes | yes/yes/yes |
| 6 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.748 | 0.000 | 0.014 | 0.081 | 10.374 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.748 | 0.000 | 0.040 | 0.093 | 9.788 | 0.001 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.757 | 0.000 | 0.014 | 0.089 | 10.711 | 0.001 | yes | yes/yes/yes |
| 7 | raw | 0.731 | 0.000 | 0.006 | 0.053 | 9.131 | 0.001 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.755 | 0.000 | 0.025 | 0.083 | 9.820 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.740 | 0.000 | 0.058 | 0.107 | 10.013 | 0.001 | yes | yes/yes/yes |
| 7 | restricted_to_statistical_support | 0.757 | 0.000 | 0.026 | 0.087 | 9.663 | 0.001 | yes | yes/yes/yes |

### G6_chain__base_null (base-model null chain (decision 8)), `bsf_vanilla`, days_of_week

| link | step | under_trained | heldout_fvu | dead_fraction | U90_statistical | D90_statistical | U90_geometric | D90_geometric | support_stability_statistical | support_stability_geometric | theta_max_probe_plane_statistical | theta_max_encoding_plane_statistical | theta_max_probe_plane_geometric | theta_max_encoding_plane_geometric | S_feat_statistical | S_feat_geometric | max_per_month_fraction_statistical | max_per_month_fraction_geometric | circle_present_restricted_statistical | circle_present_restricted_geometric | circle_present_full_reconstruction | circle_present_raw | outside pooled control band |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | – | no | 0.168 | 0.000 | 65 | 195 | 42 | 126 | 0.829 | 0.776 | 69.032 | 60.397 | 69.032 | 60.397 | 0.001 | -0.049 | 0.005 | -0.029 | yes | yes | yes | yes | n/a |
| 2 | – | no | 0.167 | 0.000 | 65 | 195 | 40 | 120 | 0.753 | 0.574 | 69.699 | 61.812 | 69.699 | 61.812 | 0.008 | -0.026 | 0.014 | -0.001 | yes | yes | yes | yes | n/a |
| 3 | – | no | 0.167 | 0.000 | 65 | 195 | 39 | 117 | 0.662 | 0.615 | 70.876 | 63.667 | 70.876 | 63.667 | 0.013 | -0.018 | 0.021 | 0.008 | yes | yes | yes | yes | n/a |
| 4 | – | no | 0.166 | 0.000 | 65 | 195 | 37 | 111 | 0.620 | 0.439 | 72.662 | 66.607 | 72.662 | 66.607 | 0.019 | -0.250 | 0.030 | -0.098 | yes | yes | yes | yes | n/a |
| 5 | – | no | 0.166 | 0.000 | 65 | 195 | 37 | 111 | 0.542 | 0.464 | 74.591 | 69.636 | 74.591 | 69.636 | 0.023 | -0.281 | 0.031 | -0.099 | yes | yes | yes | yes | n/a |
| 6 | – | no | 0.165 | 0.000 | 65 | 195 | 38 | 114 | 0.506 | 0.431 | 76.619 | 72.833 | 76.619 | 72.833 | 0.028 | -0.219 | 0.042 | -0.142 | yes | yes | yes | yes | n/a |
| 7 | – | no | 0.165 | 0.000 | 65 | 195 | 38 | 114 | 0.524 | 0.431 | 78.624 | 75.872 | 78.624 | 75.872 | 0.027 | -0.223 | 0.046 | -0.135 | no | no | yes | yes | n/a |

Circle criteria per link (C1-C3 of pre-registration 01 A.4):

| link | variant | rho_cyc | C1 p | C2 low | C2 high | C3 error | C3 p | circle | C1/C2/C3 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 1 | full_reconstruction | 0.819 | 0.003 | 0.095 | 0.178 | 15.660 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_geometric_support | 0.876 | 0.003 | 0.156 | 0.244 | 18.906 | 0.003 | yes | yes/yes/yes |
| 1 | restricted_to_statistical_support | 0.819 | 0.003 | 0.032 | 0.152 | 13.894 | 0.003 | yes | yes/yes/yes |
| 2 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 2 | full_reconstruction | 0.799 | 0.003 | 0.085 | 0.160 | 14.399 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_geometric_support | 0.828 | 0.003 | 0.121 | 0.186 | 13.713 | 0.003 | yes | yes/yes/yes |
| 2 | restricted_to_statistical_support | 0.780 | 0.003 | 0.059 | 0.132 | 12.291 | 0.003 | yes | yes/yes/yes |
| 3 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 3 | full_reconstruction | 0.799 | 0.003 | 0.084 | 0.178 | 13.427 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_geometric_support | 0.828 | 0.003 | 0.108 | 0.198 | 10.530 | 0.003 | yes | yes/yes/yes |
| 3 | restricted_to_statistical_support | 0.790 | 0.003 | 0.060 | 0.157 | 10.713 | 0.003 | yes | yes/yes/yes |
| 4 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 4 | full_reconstruction | 0.799 | 0.003 | 0.084 | 0.160 | 9.579 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_geometric_support | 0.819 | 0.003 | 0.122 | 0.183 | 13.087 | 0.003 | yes | yes/yes/yes |
| 4 | restricted_to_statistical_support | 0.809 | 0.003 | 0.069 | 0.145 | 8.671 | 0.003 | yes | yes/yes/yes |
| 5 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 5 | full_reconstruction | 0.809 | 0.003 | 0.066 | 0.155 | 10.843 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_geometric_support | 0.838 | 0.003 | 0.112 | 0.180 | 10.410 | 0.003 | yes | yes/yes/yes |
| 5 | restricted_to_statistical_support | 0.809 | 0.003 | 0.058 | 0.155 | 8.998 | 0.003 | yes | yes/yes/yes |
| 6 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 6 | full_reconstruction | 0.799 | 0.003 | 0.056 | 0.155 | 10.475 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_geometric_support | 0.790 | 0.003 | 0.004 | 0.113 | 9.267 | 0.003 | yes | yes/yes/yes |
| 6 | restricted_to_statistical_support | 0.790 | 0.003 | 0.008 | 0.137 | 9.719 | 0.003 | yes | yes/yes/yes |
| 7 | raw | 0.790 | 0.003 | 0.021 | 0.090 | 4.820 | 0.003 | yes | yes/yes/yes |
| 7 | full_reconstruction | 0.819 | 0.003 | 0.070 | 0.144 | 10.556 | 0.003 | yes | yes/yes/yes |
| 7 | restricted_to_geometric_support | 0.790 | 0.003 | -0.019 | 0.100 | 10.641 | 0.003 | no | yes/no/yes |
| 7 | restricted_to_statistical_support | 0.819 | 0.003 | -0.005 | 0.116 | 10.802 | 0.003 | no | yes/no/yes |

### Best-step featurizer-space class vs raw class (seed 0)

| chain | space | step | raw class (A3 / 1c) | featurizer-space statistical | geometric |
|---|---|---|---|---|---|
| G5_chain__T-lora4__april_august | sae_batchtopk | 300 | PARTIAL / PARTIAL | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-lora4__april_august | bsf_vanilla | 300 | PARTIAL / PARTIAL | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-lora16__april_august | sae_batchtopk | 200 | ONE_SIDED / PARTIAL | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-lora16__april_august | bsf_vanilla | 200 | ONE_SIDED / PARTIAL | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-lora64__april_august | sae_batchtopk | 500 | ONE_SIDED / PARTIAL | {'amendment3': 'ONE_SIDED', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-lora64__april_august | bsf_vanilla | 500 | ONE_SIDED / PARTIAL | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-full__april_august | sae_batchtopk | 700 | NONE / NONE | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-full__april_august | bsf_vanilla | 700 | NONE / NONE | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'PARTIAL', 'amendment1c': 'PARTIAL', 'B_m_featurizer': 0.11929692094181465} |
| G5_chain__T-lora16__tuesday_friday | sae_batchtopk | 500 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} |
| G5_chain__T-lora16__tuesday_friday | bsf_vanilla | 500 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} |
| NC_chain__NC-true-full__months | sae_batchtopk | 700 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} |
| NC_chain__NC-true-full__months | bsf_vanilla | 700 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} |
| NC_chain__NC-true-lora64__months | sae_batchtopk | 500 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} |
| NC_chain__NC-true-lora64__months | bsf_vanilla | 500 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.11929692094181465} |
| NC_chain__NC-true-full__days_of_week | sae_batchtopk | 400 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} |
| NC_chain__NC-true-full__days_of_week | bsf_vanilla | 400 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} |
| NC_chain__NC-true-lora64__days_of_week | sae_batchtopk | 400 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} |
| NC_chain__NC-true-lora64__days_of_week | bsf_vanilla | 400 | NONE / NONE | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} | {'amendment3': 'NONE', 'amendment1c': 'NONE', 'B_m_featurizer': 0.055823746649657474} |

## Flags

- **days_disagree_with_months**: RQ2 days outcome S differs from the deciding months outcome E
- **geometric_capture_differs**: geometric capture (secondary) gives B2
- **rq4_gpt2_descriptive**: no gate condition with a G5 chain is SWAP or PARTIAL under the adopted Amendment 3 rule: the section 5.5 TRACKS/MISSES rule does not apply; RQ4 GPT-2 is descriptive.

## Interpretation choices (literal readings; flagged)

1. U90 is the number of units at which the greedy curve first reaches 90%, or 65 if it is not reached within 64 units (section 4.2); D90 = U90 x unit size also when not reached (65 for the SAE, 195 for the BSF).
2. GPT-2 aggregation (5.3): 'compactness favours X' (rows B1, B2, S) means the direction holds in ALL 3 seeds; 'compactness TIE/not significant' (row S) means no direction holds in all 3 seeds; 'D90 favours the SAE' means SAE_LEANER in all 3 seeds, and 'D90 does not favour the SAE' its negation. Directions holding in exactly 2 of 3 seeds are reported as MAJORITY-only qualifiers.
3. 'PRESERVES in at least as many / more replicates' counts only VALID replicates, i.e. seeds whose raw geometry is present (section 5.1: replicates whose raw geometry is absent 'cannot support preserves geometry'); invalid replicates are reported.
4. Raw geometry presence is read from geometry.raw.circle_present of the metrics files. SAE and BSF of one seed were measured on the same raw activations; if their raw verdicts differ the replicate counts as valid only if both say present, and a flag is raised.
5. A restricted reconstruction that was skipped because the support is empty counts as NOT preserving.
6. Quality failure Q: the decisive fits of a featurizer are its 3 base-model fits at the selected l (G1 seed 0, G3 seeds 1-2); 'median held-out FVU' is over those 3; 'a majority flagged under-trained' is >= 2 of 3. A plateau check that could not be computed (under_trained null) counts as not flagged and is reported.
7. The decision table is applied separately to months (deciding) and days (replication), and to statistical (primary) and geometric (secondary) capture; only months + statistical gives the RQ2 outcome for GPT-2.
8. RQ4 GPT-2 (5.5) applies 'only if some condition moved'. A gate condition moved iff its condition-level class under the adopted Amendment 3 rule of pre-registration 01 is SWAP or PARTIAL (read from the gate decision record). If no condition with a G5 chain moved, the rule does not apply and every RQ4 GPT-2 result is descriptive (as for gate outcome D in 5.5).
9. TRACKS / PARTIALLY TRACKS / MISSES compare classes in 3 seeds; decision 6 fits seed 0 only, so these labels are never assigned. The seed-0 featurizer-space class at best_step is reported next to the raw seed-0 class.
10. Noise bands (decision 7): per featurizer, concept and metric, [min, max] over all links of the four control chains (pooled); the same-concept control band (the two control chains of the chain's concept) and the null-chain band (decision 8, 7 links) are reported alongside. Boolean metrics: the set of values seen. A G5 value is 'outside' a band if it is below its min or above its max (not in the set).
11. Featurizer-space swap metrics (4.5): base plane = C3 probe plane (Amendment 1f alpha) of the G1 seed-0 fit's restricted reconstruction at the base model; base angles and centroids are that reconstruction's; checkpoint centroids are each link's own restricted reconstruction. Statistical support primary, geometric secondary.
12. B_feat (4.5) = the largest per-month fraction max(S_a, S_b) of the arm's swapped pair over the 7 null-chain links. The featurizer-space Amendment 3 class uses B_m -> max(B_m, B_feat) with the gate's S_min and R_min; the Amendment 1c class, reported alongside, keeps the gate's B_S (only B_m is named as replaced).
13. Support stability: Jaccard of S90 at the checkpoint (the units up to the 90% crossing; all selected units if never crossed) with S90 of the G1 seed-0 base fit of the same kind at the selected l, for the same concept and method.
14. RQ4 'at best_step' = the last link of each chain (G5: best_step; controls: final step = the matched treatment's best_step; null chain: link 7).
15. The pretrained gpt2-small-res-jb reference (decision 9) is descriptive only: no row of the decision table uses it.
16. Representation-space labels (decision 10) are read from each file's representation_space field when present, else derived from the featurizer kind (batchtopk_sae -> sae_batchtopk, vanilla_bsf -> bsf_vanilla).

## Inputs (sha256)

- `results/featurizers_gpt2/sparsity_selection.json` 1928e3f4fbe89bc9bd4c0394fc1ab4d35f55810fc31cc4854a10999f75d48d7e
- `results/featurizers_gpt2/fits/base__batchtopk_sae__l8__seed0.json` 177004cacd806fa53c112266cdf2afd7082ed6a9428c6f1bbaf31556204058c2
- `results/featurizers_gpt2/fits/base__vanilla_bsf__l8__seed0.json` 85afa576d06608b79029f4f70d0f13abdeb93dcd94f758a7fe6021989d6d4893
- `results/featurizers_gpt2/fits/base__batchtopk_sae__l16__seed0.json` 0005f7cd9a7b7afb2dd1b709f4c6b806cdc7b16c7e2806c826e30eabe62dbd52
- `results/featurizers_gpt2/fits/base__vanilla_bsf__l16__seed0.json` ab04817e09cfc8e9abf190e6caec269cf122543a4b7204991df0feb9cebbe9d0
- `results/featurizers_gpt2/fits/base__batchtopk_sae__l32__seed0.json` b277fd001dd3e49b193c3c80999733a851abdd8fdab770eb4d6970cef8656c08
- `results/featurizers_gpt2/fits/base__vanilla_bsf__l32__seed0.json` 7e7d3f6da93ff1b140128a04405da51092a7e729126e731f39221dfdb62c5e78
- `results/featurizers_gpt2/fits/base__batchtopk_sae__l32__seed1.json` f03513f29dee09ee0322a3748bd1e54a0f2430992cd07efa73305848db8f3faf
- `results/featurizers_gpt2/fits/base__vanilla_bsf__l32__seed1.json` f63ce850d4bf6738879055ef2126e398f377585f135b404c5171a7e4f97cacac
- `results/featurizers_gpt2/fits/base__batchtopk_sae__l32__seed2.json` e26c00cadfa2664f4d1cf9b3340bb8a07b909f7fed14563a16e1570878af6f38
- `results/featurizers_gpt2/fits/base__vanilla_bsf__l32__seed2.json` 40d3b17722e62471130ddd6720e24095134b011702bcbf1b2632e25a7a3a4ffb
- `results/featurizers_gpt2/fits/g5__seeds__T-lora4__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` 1a733885b6d35c6450c2f441e26b27a4f6b04fb6f35650b9bba79250a9c079ff
- `results/featurizers_gpt2/fits/g5__seeds__T-lora4__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` f768005e223e30b7328cacbb89a9cde4de09503c85e6a756ed7bf7a505ff6b2b
- `results/featurizers_gpt2/fits/g5__seeds__T-lora4__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` b76cf5209ad6657e999d16f16f917f9015474dec532329c0ecde44f66308bc2a
- `results/featurizers_gpt2/fits/g5__seeds__T-lora4__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` 5b86590a0d85b30fc0a59fadfb0f8a15a63815dae21617686409b1ab317b6a25
- `results/featurizers_gpt2/fits/g5__seeds__T-lora4__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.json` 89a07b02f18f1dc70cbf9a7ddfc77d20c797f0d565ba7d6ac959c539a0bd040e
- `results/featurizers_gpt2/fits/g5__seeds__T-lora4__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.json` 201ef13a9226c8666e41b3ce86c1577f83b7855ed2c2e33c727cac69dfe861a4
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` 1049cc96c65ecf91e35172579d5f408f9107d670e12c16fb20ce2cd8e818a5d1
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` b885e0bf7f40ab2e5b032a2e7a12be00f78b18b4dc7f583f3307d1d680beca66
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` a4a74692112e090914b534015f98f8b75c5f8be9ce8ff85ed5f6c9965ce6be4f
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` def90bc2f29d2c0be3829155d82e8d6c40b0f528a51512e43c37e3b313bebc8e
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` d2d4372b88a335105952f81a8304f5c6b65baa13846a33fe6f3054b0bb64d16b
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` 96b3823a0645729034810cef3c4d8dd90199ae22c915a2ddd4a153793aac94af
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` 8be581133598891f785623fd651aa991a128e21428cdbb2ec79455b5ad006561
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` d007c54c2d988d00b0d3bccc8f48936024af483d1869e5fedf790f4a91144c90
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.json` 017c3149072cdddb098a03d340f7612627229e43a32f1df246686af31a34ffb6
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.json` 0c8a126dbd90e88db4856a505fa66ce2273c539e8659ea1f8f34eb6baebc48f4
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00400__l32__fseed0__batchtopk_sae.json` 8494dcea830714406bcb77ceb40282986e1567f94baf3c9447d9d16a79745b7b
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00400__l32__fseed0__vanilla_bsf.json` 40c22571c5c501175060cbe10e0615cf86414bae1890c1fc80cea153d61f8479
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00500__l32__fseed0__batchtopk_sae.json` 3fd00eb83e4cd30926f953fc0ebdbc972c6e625fff9fc36cebb7d6d244b6aa5c
- `results/featurizers_gpt2/fits/g5__seeds__T-lora64__april_august__seed0__step00500__l32__fseed0__vanilla_bsf.json` 1bc9df8af095505e6e0ba8c09119917f2529305e95ec860d0437f9eae5c1fa61
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` 2f886e897b5780c2d30503f8234160cffb11c1770bedf109adf286b1f5a117f5
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` 013340abb6bba2d21445f4d49f1726ee2640a52500520037ceea42714eca7310
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` 7781cf3614d8f3ff6d2298f2520b8f385ad8ac1301a6a36897aa8efb2c795958
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` 96c2f97daca628746f3071b9d75c3d37e22759b18f121e4765031fa428739185
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.json` f4982113199d63bf72b61215d021e595cb07a820ee22554ac3e8b8d59f8a274c
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.json` 166598e1f4fde63e3a569f80943f98e1279de9d29bfd79982ac2e18ecb0b5e1a
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00400__l32__fseed0__batchtopk_sae.json` 347986c87ae8e66540ea1afdbad28343f01e398c4ab403d70860c2c0fad82613
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00400__l32__fseed0__vanilla_bsf.json` a32cd5cea02746806e76b2c061462402fb34f03d34952c4f92c473aa924029a7
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00500__l32__fseed0__batchtopk_sae.json` bc454c3b315fa1a7a69075c833173798e6e6c496ca6f1ae23fe682275082ff65
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00500__l32__fseed0__vanilla_bsf.json` eed395cce3df54208fa309561e605456c36b554d5ca71987f2bfccf169e7c751
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00600__l32__fseed0__batchtopk_sae.json` 88a7370b895c9b1f15058e53b3417615e08efc3a4a4e5326534469d2c25ab434
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00600__l32__fseed0__vanilla_bsf.json` f9c45de6d9d57cbf39daf9f9f45e63b747fe3cdd2a08950a8f8d335ded45fb13
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00700__l32__fseed0__batchtopk_sae.json` f9372b606c9d995316de76d4287c2af08f19880f53414e77a6500285fafe9c73
- `results/featurizers_gpt2/fits/g5__seeds__T-full__april_august__seed0__step00700__l32__fseed0__vanilla_bsf.json` 718a1e9647624f26242462917717858498c06524ff4e2918e8fdd5eb8bb93077
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00100__l32__fseed0__batchtopk_sae.json` 999e2648a04fcddff940413518a0179b069e586ef4e3e3a4040982231e1b8101
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00100__l32__fseed0__vanilla_bsf.json` 98083c6f0f1b142543f2610a88caaffecf0014912fd622fe42a4066278c823b9
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00200__l32__fseed0__batchtopk_sae.json` 4b8ddaa46c70c798b01928fa83a8ec78893e2fc1fd2a12dfd188d6d4f6d3873e
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00200__l32__fseed0__vanilla_bsf.json` eacdb5b510d7654e3418656fb838dfaf613a084188097ac44624c7b6488daf26
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00300__l32__fseed0__batchtopk_sae.json` f4766c5f37573abdd179710399bd48727f01e51c7504bc6e56aaee19f8d8f2b1
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00300__l32__fseed0__vanilla_bsf.json` ad0056528e82ed4b32e6770d30ae72552f68c164cfbf075f81776c7db631763e
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00400__l32__fseed0__batchtopk_sae.json` 1c63f3d19c41f4191673a017e934b60dbee977efaf0f7740059257dbd3fa0a33
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00400__l32__fseed0__vanilla_bsf.json` f45ac7e68aa56dde4a78430a0162740a26ca8a2b25b4299e66d44b0d5f1dc104
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00500__l32__fseed0__batchtopk_sae.json` c726b7b5d097588d425881fa98314a941b25a5b8832012c88efd1c31ee1999d8
- `results/featurizers_gpt2/fits/g5__seeds__T-lora16__tuesday_friday__seed0__step00500__l32__fseed0__vanilla_bsf.json` 6750a7ae76f0a0430b926993d0df36de8f9262183e7a22da0bb4f39f7721609b
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00100__l32__fseed0__batchtopk_sae.json` b6ef2815667ee8ce03d52c2199be60b71b76f7c4f303b22c9adf77c7693b506d
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00100__l32__fseed0__vanilla_bsf.json` ea12dc8caae11f7cfac1d48a99b5fba9d1fefc8b26f99b582d10e05632ff7684
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00200__l32__fseed0__batchtopk_sae.json` c5902fad416d5f2ceb169cdd5b14723bee188936a51a89db760992860b69cad6
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00200__l32__fseed0__vanilla_bsf.json` 052aaef99125e27a7c9b8a83d593a4c2ceb494581c4335cb8c72e8593c26c168
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00300__l32__fseed0__batchtopk_sae.json` 4d69ad9e366bb9660cccf678758a1f1fd9b6a36a33eea64ff21b50e30f9c5005
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00300__l32__fseed0__vanilla_bsf.json` 0810c1591d90f9e80b333c9eb11e12cd871afd05ddc78a374a45e4210b597120
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00400__l32__fseed0__batchtopk_sae.json` 5402de63cad3a4b9538f6dd81a989be7490e285e3b0842f759a41ad95db2e1ca
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00400__l32__fseed0__vanilla_bsf.json` b6eccdaf834909fae1616a9b6318acf9383f1f74a538076324f46c0b57bec064
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00500__l32__fseed0__batchtopk_sae.json` 2309ed19c3724f09128295d1fdcad5aac754d81e082d29d07f6349643531f319
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00500__l32__fseed0__vanilla_bsf.json` 376ae201bd2b588dfbf77286bf41b81cdc9a136bc0da53a7623f61cfb438a278
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00600__l32__fseed0__batchtopk_sae.json` 2082884ef69067a2d6dc481fa88254afcb01f700dba1254a44929861ce42e19c
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00600__l32__fseed0__vanilla_bsf.json` cc3907deda6073c641d9ede3982b3469517e645766efb5dac3657ec6ca04c1af
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00700__l32__fseed0__batchtopk_sae.json` 43b9eb1ef57283ab0ffe578e4b03ef813fab9a4736ac88a6c0fdf9f4f9f4bdac
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__months__seed0__step00700__l32__fseed0__vanilla_bsf.json` abd88577a76c2831052fc5a29188558397252b8a60cb5f34df5aaf025758f9e1
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00100__l32__fseed0__batchtopk_sae.json` 989ee824e1b5b09ef7e4d1f03544e032a655d60011a2279b06e23032bb948853
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00100__l32__fseed0__vanilla_bsf.json` 22b2684dc15852b59d57959dc5d40c98cd76e4e473c829db943e424f7e2927b3
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00200__l32__fseed0__batchtopk_sae.json` df44d360e83ea6ac4bf1945917b160081f0122f8d8fd42b17de7e95566d08203
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00200__l32__fseed0__vanilla_bsf.json` 90773da0670a31fb5da5d54e2fd30647213f403716d52cd30ae012ac407575b1
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00300__l32__fseed0__batchtopk_sae.json` 13d1be8d19f66e44f3755511eb0076bfccd9ba3dc52b0d2d527875db449e1244
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00300__l32__fseed0__vanilla_bsf.json` 281096841ecd81c2344f4244d50ca23a0068c65ab4ad1e69652bb0c3458712ac
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00400__l32__fseed0__batchtopk_sae.json` 969364704579e962ab28dc024e45c5fee7f04abae9742693a12eb67e861febd7
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00400__l32__fseed0__vanilla_bsf.json` 1b0f4489655b9bca01688d1f33acddd2ff42f481937cae8a12d9a22a0706ed9b
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00500__l32__fseed0__batchtopk_sae.json` 800ad1f7ff41c4dc1a4d5fcd320eb4e3e47b1c7d4acddb669051fe6e2c6a87d8
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__months__seed0__step00500__l32__fseed0__vanilla_bsf.json` 4606a9a3bafc5aeeb845405960a2fda30ca8ab93d47d0c425af7724330ee28e2
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00100__l32__fseed0__batchtopk_sae.json` 5289113d498bf88957a4588f6025aedbd647405874de51828a0963fcbe5715dc
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00100__l32__fseed0__vanilla_bsf.json` 5a8f6e53294265114aa6727a97c1918ef27deec47bf4884c37bd0be27de52313
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00200__l32__fseed0__batchtopk_sae.json` b0b2857ea1d80ac94c193319bb2b33f6e338c0c1b9af42198561e5a63e906d60
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00200__l32__fseed0__vanilla_bsf.json` f017033b9334e3785d8ba231282fba8acc279b1e4800a7f89224ad3ff525773a
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00300__l32__fseed0__batchtopk_sae.json` 201ccc1ca80a9cc114465711f1bb63026cd6482398198c26ca8b2aa3a86cc3ca
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00300__l32__fseed0__vanilla_bsf.json` 5e37ce68e8107fa27f5f48e486967f8fef437d74660c0d58fb32fd15fb0eca1f
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00400__l32__fseed0__batchtopk_sae.json` 990b7d50677156fc679a5bcea0361110b147e4cee12a59f5b1907849d49cf68f
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-full__days_of_week__seed0__step00400__l32__fseed0__vanilla_bsf.json` b8ead5eca0344459f09ca86efdda85eade48674932e0757f70fe4b138a2524b8
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00100__l32__fseed0__batchtopk_sae.json` d0b0e2658950038cb27a3046d30adc34cd2903f0a9bd507441bb2f2616be647c
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00100__l32__fseed0__vanilla_bsf.json` 800d3e670268ee0595a44cf13756fa0fb40f546ab139f804179cf1c19379f8d1
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00200__l32__fseed0__batchtopk_sae.json` a9204e68a5cd15e045c117c21002856ddff7a291b84d3e802b3cb57d8184d039
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00200__l32__fseed0__vanilla_bsf.json` 0484079d512ad47d755d157bf73e0d7e6af1d36387b8baecb076b56da6defb9c
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00300__l32__fseed0__batchtopk_sae.json` 9ed89a3b80c4c8c3a80d9ddf112ccd6cf1c25bcfe0cc9e00c3a32af66a2f356a
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00300__l32__fseed0__vanilla_bsf.json` 492aba6cc59d389267f10f01fc62826e560157b511e6fd5c565c3cc5797f8524
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00400__l32__fseed0__batchtopk_sae.json` de65de2d134fdefd2a86f823ddda55825fec94009c4164b91db4f9ce1f759362
- `results/featurizers_gpt2/fits/nc__seeds__NC-true-lora64__days_of_week__seed0__step00400__l32__fseed0__vanilla_bsf.json` 9b135b4fdc8e88aa11e23c5c3e9fca979fb4f264a849068c22b7c31927c219dc
- `results/featurizers_gpt2/fits/g6__base_null_chain__link01__l32__fseed0__batchtopk_sae.json` 36ad8debd87cc4e809881842f5e4e1bf09808ffb421101c12e19ef311b8277c1
- `results/featurizers_gpt2/fits/g6__base_null_chain__link01__l32__fseed0__vanilla_bsf.json` 4543dd04894a76072e600d37bbb095feb278ac2127ed3405a5c2511ec0136832
- `results/featurizers_gpt2/fits/g6__base_null_chain__link02__l32__fseed0__batchtopk_sae.json` ac1f47327d586f0473f55f0138be7c55003551ec6b4fd3708c87a4641354619c
- `results/featurizers_gpt2/fits/g6__base_null_chain__link02__l32__fseed0__vanilla_bsf.json` 7fa047825394cfdad0a6ac69d4570399d74edfb059acecb1e5fbb56a6f445dfe
- `results/featurizers_gpt2/fits/g6__base_null_chain__link03__l32__fseed0__batchtopk_sae.json` 4e6016c3762b8a5826c06d65d21c2cfa19d805afb025f5cfa9b5e7c33bf664af
- `results/featurizers_gpt2/fits/g6__base_null_chain__link03__l32__fseed0__vanilla_bsf.json` bda94f2b86aa9056b3b3f5734147f3c504ebbe351f0af1643771c879a1bdc22b
- `results/featurizers_gpt2/fits/g6__base_null_chain__link04__l32__fseed0__batchtopk_sae.json` a1c4f6e95bc4a23ba5792c18a43bbdab83eb8439cd1d4762d7550b8fafb56d27
- `results/featurizers_gpt2/fits/g6__base_null_chain__link04__l32__fseed0__vanilla_bsf.json` 5fa50192df378568294a8fc94fcd076633854157b42d84158377d924bb2ab427
- `results/featurizers_gpt2/fits/g6__base_null_chain__link05__l32__fseed0__batchtopk_sae.json` e371d3baae51412ef9a0848960a75fcc7b75b1535518cbc1d561e414676d509f
- `results/featurizers_gpt2/fits/g6__base_null_chain__link05__l32__fseed0__vanilla_bsf.json` d05951c2892fb93ab9ac2dc4d709a93785ee5de3b0259f1cd326a88ff6e5992f
- `results/featurizers_gpt2/fits/g6__base_null_chain__link06__l32__fseed0__batchtopk_sae.json` cccb65a6143d96b82e40d1304a2107a54d5463f741a228a873c08ebb7960bbb0
- `results/featurizers_gpt2/fits/g6__base_null_chain__link06__l32__fseed0__vanilla_bsf.json` 586ebf25734b2d58df08d73ce891dfe776544761bc69d082e24703dc42e13ef4
- `results/featurizers_gpt2/fits/g6__base_null_chain__link07__l32__fseed0__batchtopk_sae.json` a075976fa79ee52f8bfe8236f1a4b612d56707a308a2e0c9d38b09285a259ba6
- `results/featurizers_gpt2/fits/g6__base_null_chain__link07__l32__fseed0__vanilla_bsf.json` ceb1ce7f575809cd0359dca3d8f13afe668e65e289cbefa3c3607186c6a0741d
- `results/featurizers_gpt2/manifold_metrics/base__batchtopk_sae__l32__seed0.json` 82ff30ace7d0ad41fc754e3328a06d543e6aa34c2aefe216a273dace3a77fb4c
- `results/featurizers_gpt2/manifold_metrics/base__vanilla_bsf__l32__seed0.json` b80f7482a8358c8dcb14442cc9b21f39257d99c99787aea05bc58b134cd02760
- `results/featurizers_gpt2/manifold_metrics/base__batchtopk_sae__l32__seed1.json` f1afc377be83b4b834dc013b93d4725f5f0dcee7ddd0bb15067f0a2f472c88e4
- `results/featurizers_gpt2/manifold_metrics/base__vanilla_bsf__l32__seed1.json` 2817f9bcd1f4c2e504bfe589fb8938bad41e283380368936394fb2dba5e88263
- `results/featurizers_gpt2/manifold_metrics/base__batchtopk_sae__l32__seed2.json` 29fb5134c78acf28cc3e5e1159495a712b8d851b9d4f58662a39391505d4dbb0
- `results/featurizers_gpt2/manifold_metrics/base__vanilla_bsf__l32__seed2.json` 8c761135c583926e1084e1eecb03148e857160f144e6f4f995f912b1314b9318
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora4__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` 96893d0aac976e380f15ed4df2938860803e10d430decb1641d755cfb1a5df7f
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora4__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` f511f35f315dee56f217c747fb980bd9dadfb521efbb45748fd124d91422ae5b
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora4__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` 91ff7b0e16595ce00a5ef1d59281c9a53503ae354ac16b99dbba5334508d6144
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora4__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` ae5bf65c5c63c4fffa6037bbe62619c86fb33ea0c720196df9cc3a5a36c4167e
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora4__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.json` b57b929c0cf9555c48fbd71fa1330bba2f055bd781bfe1cd60ee7fd5a1918861
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora4__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.json` b168583e46ad3f370f0e43259c2974c6eb6e503a915ed62650bebc637b61f589
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` d0d1db5020c9a9403b02ca5aa5b4f6e2b276c63431344e95d9de2b58a00cc0c9
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` ab728d63e4a4e8b28d126ebd19319f166b79be541dfed3f50f6788b66cc717f9
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` 7ed43f652527fb62a584da327410494b7323fc2360e3407e03c1805f2e5bcf81
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` 0e515176438911be258fc1671c92e2da84df3f72eecdef1455c618d355a635b0
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` c3759ef44cb0fd7ff344fefb3205470803b4287ff888e7e5c50834b2019d443f
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` 6ed1da2c639021a430ea339300934e30f37109e24dc835b1653506d3f6e13598
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` 97f70e5781bb8d9e1697184e0b93f10a293ab45461c8fb7860456ac9a596afcc
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` e47650d25772874b8a9477bbf9cce146a48abdeb5c504993ac2c60b420fda13b
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.json` 2c7c418b823e79a265e717ba61cea74ea8ebcc463c9dbe629ec737ac21298b87
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.json` 38b00747e7c6509ffc37d61f3f1e7384631a5529c2f5dcf64f3dfa9c6ac6b6c1
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00400__l32__fseed0__batchtopk_sae.json` 9a2dad8be7634e3c29cd84bcb756c1580e57dd8314cdadd2ad91df2af236a192
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00400__l32__fseed0__vanilla_bsf.json` f52b66863fdd98ec0d13f84996584aa4c626826151c9a8639cd5407cfde524a6
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00500__l32__fseed0__batchtopk_sae.json` 5318e72407305ae87d8acb3bc9a87864efe7ea0c18ead29620b7f2ef22ef41be
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora64__april_august__seed0__step00500__l32__fseed0__vanilla_bsf.json` 4878f0f1ff971cb47dfb159848d975260616310ccc2c18cb7dbc74df14383b29
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.json` c19ce78a2b1d5eb3603198464e3cd99ad61b9a6f67fe1840ec5a96569a84dafd
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.json` 574724e2ea8fe04f339f5c46188b1182bbb84c52f300c0872a12d3284862da0b
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.json` e0a3acb6da4efeffb4c7aa86b99941ac99ff0730a114d87f55b378b5b7227580
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.json` 03c01856d2c6dcde631a91dbceb50f7cd4e2c1951e927893b6ccc1d49382e2c2
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.json` 18c2c08f3c3f049fc8b6070f76cac4dc36316dc7f0fe3de4d5385e45e4e62a8e
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.json` 68247cd478194508e55b8bbfd4bb2b60f9ae23609b6e65b5887f0bb25049a828
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00400__l32__fseed0__batchtopk_sae.json` 6c5d026eff91e47e516e5d51153d20a19cdbe10c26821dea1a28f2c8bca95bf9
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00400__l32__fseed0__vanilla_bsf.json` 870729f964801b4328dd6dbc2394a359ee4a6624899bba6ac298c1270d6b9447
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00500__l32__fseed0__batchtopk_sae.json` 6785b6ce6055680a2631b9eac7423e622019492a8bbb6e898cf94bc008fc078a
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00500__l32__fseed0__vanilla_bsf.json` 6a750d787e95673145eafeb0514584a73f7e062d2c19401798b2b80bec827442
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00600__l32__fseed0__batchtopk_sae.json` c6cfc3ac4aa934e1c3c0d63e8b51b27d7b024105c3ff9fb9569d741bc6a30136
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00600__l32__fseed0__vanilla_bsf.json` f2b22681844fce4d49437078d68b2c4447ffc2b1a6126dcc46a3c3c1e6ec7388
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00700__l32__fseed0__batchtopk_sae.json` 4a4dbb4b2b2dba75c0b539851532c5f7cf0b157f315e2fafb2faa28c9725af94
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-full__april_august__seed0__step00700__l32__fseed0__vanilla_bsf.json` d712068296138e19711437bff018b97c48f5beb13f2429d5004edb6f093ad0ab
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00100__l32__fseed0__batchtopk_sae.json` fe0b6ef00e3518b665cdf66c3f936860ee3cc7d5256982c4851ebae15042be23
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00100__l32__fseed0__vanilla_bsf.json` 1bf05fcf203c648ea3c5b183467e7c20b44e5c225df5c9c4c89872b52eb94e0e
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00200__l32__fseed0__batchtopk_sae.json` 6df71627b4c841b1c3ff7d5d37aa0e1defc8695f79e7bfd48cff07acd57998ca
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00200__l32__fseed0__vanilla_bsf.json` 109fa1d0fb78d5d183928dd013d2073678f877185e1229d69fbb837c4af0117d
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00300__l32__fseed0__batchtopk_sae.json` 3216e46be8a53428c027c67388877ff74f65230eec8d7e22e079da9400a2d014
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00300__l32__fseed0__vanilla_bsf.json` 4ff08ab95001db6c3d64425e0be6b3e21e6fbef01170699993487dbe6900afcf
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00400__l32__fseed0__batchtopk_sae.json` 6c5c39433c5f1132781f36c213885cf5e38131639b1b1f3ad11af026f6843698
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00400__l32__fseed0__vanilla_bsf.json` d4715cd43b43bff37c08f6416fd1ec87bf735079eb18bd4c3b6048ea31e824d7
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00500__l32__fseed0__batchtopk_sae.json` 690e57b4d7ac1bc38118390128a662daeab601a6c8da9ac90c8e702a205a401a
- `results/featurizers_gpt2/manifold_metrics/g5__seeds__T-lora16__tuesday_friday__seed0__step00500__l32__fseed0__vanilla_bsf.json` 92d8fe51b5544e64c5511fbe70be1eea14edca9622d36ce867d6ff9f94b4b1cc
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00100__l32__fseed0__batchtopk_sae.json` 2dffd903f73bb6ad725ea5cc37701f059416bc95b29390138633c16d8f01733a
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00100__l32__fseed0__vanilla_bsf.json` a0ed7b66431b3051fcbe6a800b513119991c6f9fc2abca6980c68a2d5ea6bc2f
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00200__l32__fseed0__batchtopk_sae.json` 90a9b04401fae3c423f68ec8a7019b3e174380b3e3a5236be2cfbd09d0320a54
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00200__l32__fseed0__vanilla_bsf.json` 1b8b6db25ee88df8b9018102207d6884e3414c9e7b443da79bdf3cd4ea39d09d
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00300__l32__fseed0__batchtopk_sae.json` 6b4502ec4542f91148487bc360aa517334a0822b10c4e780ac929b4f070480c7
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00300__l32__fseed0__vanilla_bsf.json` dcab2027b0482af253f61636aa00c3420ee93a6ac5964d28ea7319f116e254c4
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00400__l32__fseed0__batchtopk_sae.json` fe293af4fbe59c1e550780cd32370abd50ae1e431fe9042726058bce7d04715e
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00400__l32__fseed0__vanilla_bsf.json` 2467d306d1eab710b2e9daf8b45c72ebb4b25f1e52ed067fd2f5490c7366c237
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00500__l32__fseed0__batchtopk_sae.json` 4f52a0d50cc555b17499aec0981b8c3cce5c369657a9746f5090f542b47bef12
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00500__l32__fseed0__vanilla_bsf.json` 127b24a9c9b2cf7ae5d8a5ca69cc132a1e6dab3cdaf09ff405ffb33b47b98c82
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00600__l32__fseed0__batchtopk_sae.json` acb8b762f76db13a9a1a3f1cc65a68f1cc7df8e6e321ce99e76885aa22791e52
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00600__l32__fseed0__vanilla_bsf.json` 805d34a9112cc66c24401b17b4b0d9e2f4d71fdb6dd71c0aed1e8471eab8e081
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00700__l32__fseed0__batchtopk_sae.json` 8d64dc66732ef59e0829e8158f72498babcd16ea91d68a3a7d55f504a849016f
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__months__seed0__step00700__l32__fseed0__vanilla_bsf.json` 97b75c36ffb8fa2c8724e790f97045b4b1666d3d33cfea1a172fdbb552cd8e03
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00100__l32__fseed0__batchtopk_sae.json` f16e2172aff3a22012c6b8cd3fe9e4686a6a52bf3fb441267071f067d92e7bb3
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00100__l32__fseed0__vanilla_bsf.json` 303f1adc6826e0d156d023adc784290aed38f40d7acaac1609a3f6bfc54584f8
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00200__l32__fseed0__batchtopk_sae.json` 88fa7899cc927732ec91a5b3325d7b02e3943171ae7068f4548e85f16024a318
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00200__l32__fseed0__vanilla_bsf.json` 0ce919d39a72d6e0991339cb2f3e8eaed9675ae31c15723cabd6dafac4fc85a1
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00300__l32__fseed0__batchtopk_sae.json` bfba0ab8892977604b18c77b6755907f2f72346eb7e4e3dd7112f6b027a61437
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00300__l32__fseed0__vanilla_bsf.json` b175e67c169831749e1e0d0448e4566c0df1ceeaf7f59580cc0ca1ef0b740bee
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00400__l32__fseed0__batchtopk_sae.json` 6737019ca010bd6f335b5d9908eeab64f62b021cf325befd6e4018e5c40772e7
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00400__l32__fseed0__vanilla_bsf.json` b2371d46e410b5e668d0540684d0facd2aa47657baec0de6e3592df4a2101bd2
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00500__l32__fseed0__batchtopk_sae.json` cb3221c3668921132a1b310142c9b0426396341b0e1cd18af77f824d781180ea
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__months__seed0__step00500__l32__fseed0__vanilla_bsf.json` aae84ec5ee4eed112a18ec7b7d7425036a57a98780a8c6457de7b86a5db4efe0
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00100__l32__fseed0__batchtopk_sae.json` 392f8903d7027a0d0fdd480eb04f270cb17ef0dc4b308bb5520442107a1235fe
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00100__l32__fseed0__vanilla_bsf.json` 0f4b456bd494129412fc40c78deba7b4edf4c07c54b18d12879231b9887b0241
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00200__l32__fseed0__batchtopk_sae.json` 3c11c501b0a3561705eb4885258638fb571762e0493a8fe983f9201db174c6f1
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00200__l32__fseed0__vanilla_bsf.json` 3436ecdc61244ee8d4a183c6c32b4d687bff814f936c60ecc2adf26642627174
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00300__l32__fseed0__batchtopk_sae.json` 10778c8b3a306aadb054900ff12727475ebc76235ed7a20c0cb849ef061a9985
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00300__l32__fseed0__vanilla_bsf.json` 8f49c140067af0c477005116d0c8d72334f03b28889e7f7bb47184edfc4e627b
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00400__l32__fseed0__batchtopk_sae.json` 0e602245bcc83dc9fc65c931fb5d7247b655fb4b0b0062f8d8bb35956b0136df
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-full__days_of_week__seed0__step00400__l32__fseed0__vanilla_bsf.json` a99b40088b4b6f83a8ca8158098f9229178b8617992775cc9b9f09a7327ebff2
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00100__l32__fseed0__batchtopk_sae.json` b9ac6a8ef7ad3a4cee8f55ae222209af4ca6ece33aebc213d86514622ee76795
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00100__l32__fseed0__vanilla_bsf.json` 4e56d3e660a327f456de54a69f2981192442e9018db28a77a12f486bbaa4b412
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00200__l32__fseed0__batchtopk_sae.json` b937e5cf56c91659c94372fedccc360893d0c5bdfb32ebde6156eee4f3fe9980
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00200__l32__fseed0__vanilla_bsf.json` e5dc7307bb13e6a9c4aeda274f6e8c67a9cdd07d8ed26f4b24f0f2eaada4fe11
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00300__l32__fseed0__batchtopk_sae.json` 5bfc0eea619444b91b5b4ab9f9eed9d557b53789317116d2762c530712aeb7da
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00300__l32__fseed0__vanilla_bsf.json` ace51bbec91430a20dd9f99f96cc2ee109ca101d6a348edac438d63b5d5c09bb
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00400__l32__fseed0__batchtopk_sae.json` 8a69105682d0dc02442e6b9c5032271561992eea310dfc9c131d9d15b4c9ca61
- `results/featurizers_gpt2/manifold_metrics/nc__seeds__NC-true-lora64__days_of_week__seed0__step00400__l32__fseed0__vanilla_bsf.json` 557dbc9db8efa4825ca70457abf7159f4c2d7a0d07a5a7cb7a7fb129ffbc513f
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link01__l32__fseed0__batchtopk_sae.json` 344f5abd3ffa5aa2542e1f752657ee23b707dffd7c7d6add74b9555e5ded066b
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link01__l32__fseed0__vanilla_bsf.json` f14a098b0b06bcf8b6fe56bd530fa03ec45d7cf713480806ed26f0d4af4b50e0
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link02__l32__fseed0__batchtopk_sae.json` 997e6621238f4aa55795eaf609c54fa02124ec9353f91d1ef63fd971909c00c6
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link02__l32__fseed0__vanilla_bsf.json` 55b8aea13d07a234f192097b2583dbcef4cfda4135dd62189c4c8b277be08c18
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link03__l32__fseed0__batchtopk_sae.json` 2953f3b5f75b86addc02db632c9ced84b59faccc1766bdb94cdea4104292176f
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link03__l32__fseed0__vanilla_bsf.json` 3951e784ae2cc41718fb3d45d67a31b76baf7ab2c9c8e137aebcf304d7ecd5b3
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link04__l32__fseed0__batchtopk_sae.json` f842aa397545f2d8131d76ccb65248606177ebf8c92d73c58b8c44d5194fdd73
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link04__l32__fseed0__vanilla_bsf.json` 27d441c2545b7e911cccac8ca3c319c667bab371cb2ff37ade07435c84f76799
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link05__l32__fseed0__batchtopk_sae.json` 85a3a52d7f364871fbe4bf3f03517932f8a4dcdae2565412769eccbc861a339f
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link05__l32__fseed0__vanilla_bsf.json` ad85cf0601bdc1d9c159c6a12484f7f3e8809ec5563c274945d267028cf6019a
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link06__l32__fseed0__batchtopk_sae.json` 5c6d7316ffebf63859ed8e143d148d0681a21aba3d87f422c6c9936bb7df2c97
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link06__l32__fseed0__vanilla_bsf.json` e418bc26a08f4b5f60e611d548c2b4a1cf0231bf0950d00bdbc2a8f5242cb33a
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link07__l32__fseed0__batchtopk_sae.json` e5f736f3565a7030e22cc31c25abf2c7a33212464882ad87e5ecd9e1e8bb7892
- `results/featurizers_gpt2/manifold_metrics/g6__base_null_chain__link07__l32__fseed0__vanilla_bsf.json` 99364fc42234f21dc5411fdc3cb00da14d0fd044f706e12ef235122987550d4f
- `results/featurizers_gpt2/manifold_metrics/sae_pretrained_jb.json` dd9bce2c7838bf6398c785e03aff110a4153ec80a79f6fc79eebb356c050bda6
- `/Users/dcao/Downloads/neuro_240/results/gate_decision/decision.json` 9606d6565d31a46f7924c43989ec2ae39774ac637bb4f5319f20f926385b0cbb
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora4__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` 63980e03c30dfd744263bb275b914dabebd6cf52d130f13752476dc26f3049e2
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora16__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` aa9227ff3ff39edb3a8f18c5b61ba9ad66223f5cfb204154b4bfb949e58459de
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora64__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` c4dbb20ea79d239fa2dfad6c33f59c51fba6207f94ad0e1c18255412ad593459
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-full__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` c7077033262c3e470ecd46eea45e9fc3c6b7b436b07bb8c5a71171accbc03cc2
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora16__tuesday_friday__seed0/geometry_metrics_by_checkpoint.jsonl` 5104322a6ce055f502c6a4677b637da3d8ad6b9800b7d72356c178280da67c55
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__NC-true-full__months__seed0/geometry_metrics_by_checkpoint.jsonl` 9f5d7f06b26b3ee7ad2c5f8cdb5a97e00b0319c6bedd8e38fdd45a41b7e9c075
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__NC-true-lora64__months__seed0/geometry_metrics_by_checkpoint.jsonl` 2ea03e115e280b133fc24c72dd56648a2b681f5e4c2d217bf9faaf8f208242b3
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__NC-true-full__days_of_week__seed0/geometry_metrics_by_checkpoint.jsonl` 7616e9793df97ea95beaa279f8dc49244e61de1e798257f2b3a7da2e6b512d3f
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__NC-true-lora64__days_of_week__seed0/geometry_metrics_by_checkpoint.jsonl` 6498c247df921706ddede201bb68bf683fdf7a108ef74b8398da32718467452c
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora4__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 3d71bc2b21a777a5e595b8539092d5fdc1ef8de01dcf402e492ba4d9180976bc
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora4__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.npz` 3bb865d077accdc8a24dd9ad36e72463b7be0249bbc52096e09e31f1fe324205
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora4__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 8020a341b119a222bc083032a8e1131891bd994e9e3945699578263f7d200712
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora4__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.npz` d200fd838f9919103b14df5b3a2a5867e27971637c022b8733d069c2b124c802
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora4__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.npz` f960483f22660ec7d6c239f84a380298c42f58568d838cfa21a6e7c9173bd8fc
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora4__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.npz` ab18af04506fb9c6b1008e8eb76d6663456f25f25a5701b7513c71daa7aac293
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 8427d852337d49454e2635cfe01e2250508bf4ed5555f3902943efc671ea6686
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.npz` 9bcc7d38b08ee3a0181fb6b7cd180e2022faa236efe49093a2c0502e111f1bfa
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 4afb69ef97e723b9ad31dec9d3dc1f809492801f11a1a570b3dd3696ac2eb00d
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.npz` 189c5fca7516a7460939e54ab105c5c59124a7c7061454e1b0c4a9aad66a92c1
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 8b1033f31b37b66cb533767db8797e436a3b59c9397941bc9a46df0c4229e08d
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.npz` 6426d1ddce20cc5816b7f44792806da821d245c5290c5c3e669ae1c997eef509
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 0fc2b0b5d9da55385adc13e9f08a8b1e1b3a3298418abfe6d9ec42a0a660aa84
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.npz` 3b546d86e6dd933543718dec460e70646ebc503b4c5a42b6d4f40146a959c101
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.npz` 34eca8dae769ade4ece993ffac0a6ce7e3ba3daf908b7a5089fbb434bc5e0748
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.npz` ca357f45b6b784ec2d423fd627556f291781cf6cbf9038f96fe81ab8ac4097a9
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00400__l32__fseed0__batchtopk_sae.npz` 51f7b8b6d5f98ff018471c95727c4b537506f8bed33a5d3e6e92d7f98562be75
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00400__l32__fseed0__vanilla_bsf.npz` c1e61034d6251c74b3aced2a0fb712ff362a7bc4e8ffffcd214fb8b4ce004968
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00500__l32__fseed0__batchtopk_sae.npz` 9426a188fab8ff92c0afff824701bbc595ada8f2690238add36f98a56168ef76
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora64__april_august__seed0__step00500__l32__fseed0__vanilla_bsf.npz` f2932dbe2979562ad4f6a64e92d06aa395bc5ec10db729cc2f87326559884156
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 3e2f4f94c083ca41ab64ca2e47fe3aaf66a2e61f86df584a773993570f15c8a0
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00100__l32__fseed0__vanilla_bsf.npz` 02105b63dfc704ef1c893fbc74674e2bd06d7ed01fca3040f27be40622262507
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 2affa7bf2669a40ae69daa0a9994feba0f1db5e1342e82666840b77e0ded1bef
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00200__l32__fseed0__vanilla_bsf.npz` b89491606989cee9b1c5efb37c7459c5ca4161d29f278b64b1d58dd973f7d534
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00300__l32__fseed0__batchtopk_sae.npz` 1dcb293f4094e0ee1ddc1f15b26dcaaf869a9035220499766f7948cdee009763
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00300__l32__fseed0__vanilla_bsf.npz` 80857b2e52249f3b30a9f10a58c9dc24cccba80904dffc0c0126db1ae6c785ad
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00400__l32__fseed0__batchtopk_sae.npz` c0b4177270d626511c67afa99c6f25a1fc9df81deb58e6e52f85c30ff0020b14
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00400__l32__fseed0__vanilla_bsf.npz` 43416c8dbfd00f928c2225e999d4a40456c285ae5846fbf2c0b6fbcecf409c59
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00500__l32__fseed0__batchtopk_sae.npz` e2f2171154b0694b51089b84f5cc873c1b30ff3e98d1691cc8b9b8d0dd7af9fe
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00500__l32__fseed0__vanilla_bsf.npz` 6e9b40992a2fb426d2ecaa8841e6dc3b6772aa47270d9109715747bbff33031f
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00600__l32__fseed0__batchtopk_sae.npz` 063f9bcd2f6874769778860428a364a0ff1bb13db4fd1beb1759e45904fb482a
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00600__l32__fseed0__vanilla_bsf.npz` 30a17d0bc10f3b22b258fa5cb357b3be5bb4fda4e9c91ed71169b976f34c4737
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00700__l32__fseed0__batchtopk_sae.npz` dbe85357b4ee020ad9db13e701cca5e522321de0c4628f5cfba08f2e96b4f92f
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-full__april_august__seed0__step00700__l32__fseed0__vanilla_bsf.npz` a7e4e7382e647851cf05a7d3c0f0e38d5ebb1099e5d44807520b29bb9d23ddef
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 31f7c7f284582c1d6d31d550da556c2a562f05e6b77d8604920e355c3822d04a
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00100__l32__fseed0__vanilla_bsf.npz` 16b3fb3100596c064341a2f90e6d543f0a7c3b99b50cd5c5359d3db35d285bf2
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 4a82533b51c6719cda4cbbba3245bb46344b548a63857c8c80a3e27eaa1b7ecb
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00200__l32__fseed0__vanilla_bsf.npz` e6ac3d6c8aa9e7da6a654ed7145c43ceb94e775d8b2cefca41f3ea0814beae82
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00300__l32__fseed0__batchtopk_sae.npz` dc9b74516af117c012bf504d5b3c5531c0727aa9ae455af18150561f44f9f8be
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00300__l32__fseed0__vanilla_bsf.npz` 78789c011625818c4e6f2b44d5d18125bbebdbc5b1115adfae336d38fb0486db
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00400__l32__fseed0__batchtopk_sae.npz` 7e482cca84b406e875802c4e6e3a6ec80d21802231ef78496bbc8f9249002fc5
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00400__l32__fseed0__vanilla_bsf.npz` 46f01f9b6cf84656c902ffa188d12056f6a687425d50d450b5636f37dad0d2b0
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00500__l32__fseed0__batchtopk_sae.npz` 4f82509f8ee7929a47e43c24b66e27abfd6352a9f46b2c23be564bd24f69f74c
- `results/featurizers_gpt2/featurizer_space_geometry/g5__seeds__T-lora16__tuesday_friday__seed0__step00500__l32__fseed0__vanilla_bsf.npz` 32c90d5e5988e41ef07a01fea0601e4f8bcd014b1de2001c5e2a9d2f0218f4ca
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00100__l32__fseed0__batchtopk_sae.npz` d5e95d026d0a97abf4b7b7b2ba0485ea61f2a8dbd5fd191e2f36e172c8e353de
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00100__l32__fseed0__vanilla_bsf.npz` 3fcae4d5fcfc7f702eef9b9857b923139ec11d703cde6846c3a677213b71f138
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 167de21224a6a195799787d1339ee453a95badea77413e56f97e31795716d7df
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00200__l32__fseed0__vanilla_bsf.npz` 464655150f91c50949b0645716225ac3fab141e358d20859a4548a4c89791c6a
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00300__l32__fseed0__batchtopk_sae.npz` f9f35e46d5275e20a017bf382864d9ab4ed47ab027d3f8763cdaa1a3e34bbad7
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00300__l32__fseed0__vanilla_bsf.npz` c2da79a87a6c55fbd137c9ad6f32e624f0339d801235c829d6ae5b96f8a231fa
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00400__l32__fseed0__batchtopk_sae.npz` cc8b2d229a7cd044a727ccfe30c77bbe667ad8b35e6f16afb0363e9f430d699e
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00400__l32__fseed0__vanilla_bsf.npz` 9151fb7f60e55ed100c958427a40a0a46b5f891e029cb749dc94d7179d7f409a
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00500__l32__fseed0__batchtopk_sae.npz` c0caab410f01a8f2600508f5b2fb095401328252cedaaf36f753fa8e2c8cb424
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00500__l32__fseed0__vanilla_bsf.npz` 21192da12b78baf8f3a15d4bf34c29722978470615374aa3abf96dd26391aa76
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00600__l32__fseed0__batchtopk_sae.npz` 296734e2625a47055d5a2530761c5ce60402bf762b1b1385f69324df6351f56c
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00600__l32__fseed0__vanilla_bsf.npz` 2b291e613a03f14ba36e444bd279c5a6303c2b5afb3000fd63007f34fcdbc4c5
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00700__l32__fseed0__batchtopk_sae.npz` 997d5e9b634195fbc0b56b113f66b81b77aa54eae7f3b442739b883289b07ecb
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__months__seed0__step00700__l32__fseed0__vanilla_bsf.npz` ae28bdc66867ffbaee173da8e6349b64b147b7a22e0bd65218cd289e3a08c546
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 1653fffcf32f33fe2378582c134f4e931481d91d48662e81ef35bc6337eaba76
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00100__l32__fseed0__vanilla_bsf.npz` df7db9510231d25d741152785972d80ff152cc28dc64c7d2d3431f4680f0be87
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 7acd58699338c0ea695bf2ec5e43fe76b33b01f7f4d8025b711c7045d0d3a987
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00200__l32__fseed0__vanilla_bsf.npz` 297fae2a60f3df725012cdfe3ab53f0464ee1f663aba7f99736c4f5b4f09326d
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00300__l32__fseed0__batchtopk_sae.npz` 496d6bb0a4b5b51b7832c9d47ecb6e31d0d75a71c7429d7cac71379283cc8e2f
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00300__l32__fseed0__vanilla_bsf.npz` 9433ef73261aeb10a483f410e5cce6ac9a43999ea0db67171d1ffa137cb6ebb6
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00400__l32__fseed0__batchtopk_sae.npz` 13d72897f9a7e50652bce75e1b8374ea2d8947cfcc99dfdb27fab4b316d0d95d
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00400__l32__fseed0__vanilla_bsf.npz` de87ef0351b17995dbd47570c5a6441814dfa1c08d55754b3cae7df74c7f4f56
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00500__l32__fseed0__batchtopk_sae.npz` 8a70bc4ebffaa8f83b3ddb73c175b3f85228b5d0edbc3ec0f7667685a24ac568
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__months__seed0__step00500__l32__fseed0__vanilla_bsf.npz` ae9336818f7eaa3c7d25b65e460d7ce82baacbf0ec71fde5bfc05505f617a2a9
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 7d033af5fe48e00a72fd40a3666a94fda6d06b6a708c5929ac5b7a253038b72e
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00100__l32__fseed0__vanilla_bsf.npz` fa65f566a2c962a785669a209e5e35d4c38b4291a92922d392904a22ce51fc06
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00200__l32__fseed0__batchtopk_sae.npz` ab9f9183d7d79caa941aad9d97fc72c3fe06b516d0488a8bba289c40f6aa61af
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00200__l32__fseed0__vanilla_bsf.npz` 44f3fbdfaf9e907ab7e3a91692bb76fd4edcc7160f978aeb6ba2931956355a1d
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00300__l32__fseed0__batchtopk_sae.npz` acbeb43098bf7988ff6199b777dc6320d470e1c0d54b8e8ee04d405007f5eb64
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00300__l32__fseed0__vanilla_bsf.npz` e138339caa0c9d11f55bfff7107c2af1b7e766c138e51d33c27c65b9ddc9c18c
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00400__l32__fseed0__batchtopk_sae.npz` eec911cc8dd4f5fc1a481a1056c3f8086e8bb3ebb1787dc8b1e9f8bd066af26c
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-full__days_of_week__seed0__step00400__l32__fseed0__vanilla_bsf.npz` 589f56227b17d59c68b51b0474509c87cfa64682ce692a72a930f1462e607e01
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00100__l32__fseed0__batchtopk_sae.npz` 27d78c754519657500e4016090b2635917d393f1b2d73abd453886abc119061f
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00100__l32__fseed0__vanilla_bsf.npz` d0a7a641c381b9fb819d619ce83ccbecdf34e4a11b2a38b2784f7402d07aa90a
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00200__l32__fseed0__batchtopk_sae.npz` 0d72218a09a9c9a0b7aef2e6d89d9fd99b1a30524b454a37cd7b9fe8c157b334
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00200__l32__fseed0__vanilla_bsf.npz` e358f1852dc9b3106ff8a5adc71fd4fbb08acf9060962c06bd22ec6e3c9f7669
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00300__l32__fseed0__batchtopk_sae.npz` 39abd18eb53f10eb86d42a3b3a523136f35f5294ea4cb2d0d63567467feded4b
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00300__l32__fseed0__vanilla_bsf.npz` 79d6b25b505551f21e6eca92103a32946821825cfc763f31410ff754fd086b5f
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00400__l32__fseed0__batchtopk_sae.npz` acec522f44949956e0941b1983868987c14013c94eedc2dfaea416c576f56b9d
- `results/featurizers_gpt2/featurizer_space_geometry/nc__seeds__NC-true-lora64__days_of_week__seed0__step00400__l32__fseed0__vanilla_bsf.npz` 8fe0d06b0a69ae708ad552db2132c3133fac3a5210b8a14794cb70c05f120c93
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link01__l32__fseed0__batchtopk_sae.npz` baaea8355de6e232b6b61004711ca6f186376fe92d1ae7d3322060d2498f4f82
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link01__l32__fseed0__vanilla_bsf.npz` ded53a6d0965812458cf93d29359fb55544d076dfad2876d9a946c42fa0c0cc1
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link02__l32__fseed0__batchtopk_sae.npz` 6e054d1b5e24b51e27c2deff572fd963071fdd6314ff64c1f3a9feab76c1fb30
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link02__l32__fseed0__vanilla_bsf.npz` 7bf99b6885362d55a9c6f5f21d394cf85c7b6fbf9414b56d3891e1c287e0bfc8
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link03__l32__fseed0__batchtopk_sae.npz` 7df3ac6df13b9b66a7cadb6670a1cac052e5581a4fa48754e8ac7bfe780974b3
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link03__l32__fseed0__vanilla_bsf.npz` 95c8e54ad30b0c6f1bdb3154b02e62e0794a3e0f5235a020ae19d4a0c4b2d028
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link04__l32__fseed0__batchtopk_sae.npz` 24572c0f8a91e37e0e2dfc28e104cea9bdc0ef17471ba85f8390c532d19926e6
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link04__l32__fseed0__vanilla_bsf.npz` 01aeef05bf3518e8679859c1ccadbeb866fb30e0972953b7eb647e03f027fbaa
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link05__l32__fseed0__batchtopk_sae.npz` 9cb19dd451d2bdd2db926cac0ae6bbee458108b777feea7463b2fcf536dbad93
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link05__l32__fseed0__vanilla_bsf.npz` 02af66e7a81f91c02241d387a9e92775491c07c93119c1d8e2d8ee53f832fffd
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link06__l32__fseed0__batchtopk_sae.npz` 9bcc72158f240f3d4272b88ba4a84ca9fbbcff71d4b73b5239be381cb1e055f9
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link06__l32__fseed0__vanilla_bsf.npz` f055871308969e67108fa7fa5ac99408c15ca91f3c448ad5a5c1299a1b8e6aea
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link07__l32__fseed0__batchtopk_sae.npz` c6269c4d33dcd92d5be175371dcfeaae58e6a93f906c9b456f667b71332083fa
- `results/featurizers_gpt2/featurizer_space_geometry/g6__base_null_chain__link07__l32__fseed0__vanilla_bsf.npz` 9c2464514186b4b416f8ff01683fd08d0e2506bafec76649841167a6059cf085
- `results/featurizers_gpt2/featurizer_space_geometry/base__batchtopk_sae__l32__seed0.npz` 2702dba79cf0a390ad15983a0cd17740736dd4a90d8d123d2d33cb168787e190
- `results/featurizers_gpt2/featurizer_space_geometry/base__vanilla_bsf__l32__seed0.npz` 2f9225d6855d11f413da95d8f1f615c30b3294edd73b7e1b30b41408d3b080b9
