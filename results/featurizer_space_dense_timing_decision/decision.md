# Pre-registration 11: SAE / BSF at the dense calendar checkpoints (decision)

Pre-registration: `docs/preregistration/11_featurizer_space_dense_timing.md`. Window: steps 0–200. Bands of pre-registration 09 (April↔August): B_S = 0.041, B_EM = 0.026.

## Primary (statistical support)

| featurizer | space | Q1 (onset) | Q2 (tracking) |
|---|---|---|---|
| `sae_k48_owt` | sae_batchtopk | **MIXED** | **TRACKS** |
| `bsf3_l16_owt` | bsf_vanilla | **SAME_ONSET** | **TRACKS** |

## sae_k48_owt (sae_batchtopk), statistical support

B_feat = 0.065 (42 control values); W = 0.100. Q1 MIXED {'same': 2, 'featurizer_later': 1, 'featurizer_earlier': 1, 'misses': 0, 'raw_undefined': 0}; Q2 TRACKS (80/80 links, max |S_feat − S_raw| 0.082).

| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |
|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 40 | 60 | 60 | 60 | featurizer_earlier | featurizer_earlier | 0.057 |
| dense_timing__T-lora16__april_august__seed0 | 60 | 60 | 50 | 60 | same | same | 0.082 |
| dense_timing__T-lora64__april_august__seed0 | 50 | 60 | 60 | 60 | same | same | 0.054 |
| dense_timing__T-full__april_august__seed0 | 70 | 40 | 70 | 40 | featurizer_later | same | 0.058 |

## sae_k48_owt (sae_batchtopk), geometric support

B_feat = 0.045 (42 control values); W = 0.100. Q1 MIXED {'same': 2, 'featurizer_later': 0, 'featurizer_earlier': 2, 'misses': 0, 'raw_undefined': 0}; Q2 TRACKS (80/80 links, max |S_feat − S_raw| 0.060).

| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |
|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.029 |
| dense_timing__T-lora16__april_august__seed0 | 40 | 60 | 50 | 60 | featurizer_earlier | same | 0.060 |
| dense_timing__T-lora64__april_august__seed0 | 30 | 60 | 60 | 60 | featurizer_earlier | featurizer_earlier | 0.057 |
| dense_timing__T-full__april_august__seed0 | 40 | 40 | 70 | 40 | same | featurizer_earlier | 0.041 |

## sae_k48_owt (sae_batchtopk), full_reconstruction support

B_feat = 0.051 (42 control values); W = 0.100. Q1 MIXED {'same': 2, 'featurizer_later': 0, 'featurizer_earlier': 2, 'misses': 0, 'raw_undefined': 0}; Q2 TRACKS (80/80 links, max |S_feat − S_raw| 0.066).

| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |
|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.049 |
| dense_timing__T-lora16__april_august__seed0 | 30 | 60 | 50 | 60 | featurizer_earlier | featurizer_earlier | 0.066 |
| dense_timing__T-lora64__april_august__seed0 | 30 | 60 | 60 | 60 | featurizer_earlier | featurizer_earlier | 0.058 |
| dense_timing__T-full__april_august__seed0 | 40 | 40 | 70 | 40 | same | featurizer_earlier | 0.041 |

## bsf3_l16_owt (bsf_vanilla), statistical support

B_feat = 0.048 (42 control values); W = 0.100. Q1 SAME_ONSET {'same': 4, 'featurizer_later': 0, 'featurizer_earlier': 0, 'misses': 0, 'raw_undefined': 0}; Q2 TRACKS (80/80 links, max |S_feat − S_raw| 0.054).

| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |
|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.041 |
| dense_timing__T-lora16__april_august__seed0 | 60 | 60 | 50 | 60 | same | same | 0.054 |
| dense_timing__T-lora64__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.040 |
| dense_timing__T-full__april_august__seed0 | 40 | 40 | 70 | 40 | same | featurizer_earlier | 0.014 |

## bsf3_l16_owt (bsf_vanilla), geometric support

B_feat = 0.036 (42 control values); W = 0.100. Q1 SAME_ONSET {'same': 4, 'featurizer_later': 0, 'featurizer_earlier': 0, 'misses': 0, 'raw_undefined': 0}; Q2 TRACKS (80/80 links, max |S_feat − S_raw| 0.052).

| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |
|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.046 |
| dense_timing__T-lora16__april_august__seed0 | 60 | 60 | 50 | 60 | same | same | 0.051 |
| dense_timing__T-lora64__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.052 |
| dense_timing__T-full__april_august__seed0 | 40 | 40 | 70 | 40 | same | featurizer_earlier | 0.047 |

## bsf3_l16_owt (bsf_vanilla), full_reconstruction support

B_feat = 0.046 (42 control values); W = 0.100. Q1 SAME_ONSET {'same': 4, 'featurizer_later': 0, 'featurizer_earlier': 0, 'misses': 0, 'raw_undefined': 0}; Q2 TRACKS (80/80 links, max |S_feat − S_raw| 0.050).

| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |
|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.040 |
| dense_timing__T-lora16__april_august__seed0 | 60 | 60 | 50 | 60 | same | same | 0.050 |
| dense_timing__T-lora64__april_august__seed0 | 60 | 60 | 60 | 60 | same | same | 0.041 |
| dense_timing__T-full__april_august__seed0 | 40 | 40 | 70 | 40 | same | featurizer_earlier | 0.012 |

Interpretation choices: see the header of `src/analysis/featurizer_space_dense_timing_decision.py`.
