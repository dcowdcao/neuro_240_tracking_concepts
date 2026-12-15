# Pre-registration 08 decision: featurizer training improvements (GPT-2 small, L7)

Pre-registration: docs/preregistration/08_featurizer_training_improvements.md. Commit 2b2f7ac91944f4f6387a631bb3953b7a09480d21.

## Best configuration per family (candidates; lexicographic key of section 5)

| family | best | preserves | tracks | ranking |
|---|---|---|---|---|
| sae | sae_k48_owt | yes | yes | sae_k48_owt, sae_k24_owt, sae_k48_cal5, msae_k48_owt, sae_k24_cal5 |
| bsf | bsf3_l16_owt | yes | yes | bsf3_l16_owt, bsf2_l24_cal5, bsf3_l16_cal5, bsf2_l12_cal5, bsf3_l8_cal5, bsf2_l24_owt, bsf2_l12_owt, bsf3_l8_owt |

Stage 2 (100M tokens): **sae_k48_owt** (the better family winner by the same lexicographic key); run: yes.

## Readouts per configuration (months)


### months

| config | space | role | dims | data | tokens | held-out FVU | plateau_statistical | concept_prompt_fvu | U90_statistical | D90_statistical | plateau_geometric | U90_geometric | circle_raw | circle_full_reconstruction | circle_restricted_to_statistical_support | circle_restricted_to_geometric_support | selectivity_median_statistical | selectivity_distinct_top_values_statistical | tracks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sae_k24_owt | sae_batchtopk | candidate | 24 | owt | 30000000 | 0.190 | 0.797 | 0.475 | 257 | 257 | 0.964 | 71 | yes | yes | yes | yes | 0.751 | 11 | yes |
| sae_k24_cal5 | sae_batchtopk | candidate | 24 | cal5 | 30000000 | 0.191 | 0.920 | 0.375 | 19 | 19 | 0.985 | 18 | yes | no | no | no | 0.590 | 11 | no |
| sae_k48_owt | sae_batchtopk | candidate | 48 | owt | 30000000 | 0.151 | 0.842 | 0.372 | 257 | 257 | 0.964 | 76 | yes | yes | yes | no | 0.181 | 9 | yes |
| sae_k48_cal5 | sae_batchtopk | candidate | 48 | cal5 | 30000000 | 0.152 | 0.950 | 0.303 | 25 | 25 | 0.987 | 23 | yes | no | no | no | 0.470 | 10 | yes |
| sae_k96_owt | sae_batchtopk | reference | 96 | owt | 30000000 | 0.116 | 0.867 | 0.311 | 257 | 257 | 0.966 | 77 | yes | no | no | no | 0.328 | 9 | – |
| msae_k48_owt | sae_matryoshka_batchtopk | candidate | 48 | owt | 30000000 | 0.183 | 0.766 | 0.472 | 257 | 257 | 0.954 | 125 | yes | no | no | no | 0.414 | 9 | yes |
| bsf3_l8_owt | bsf_vanilla | candidate | 24 | owt | 30000000 | 0.276 | 0.665 | 0.694 | 257 | 771 | 1.000 | 59 | yes | no | no | no | 0.926 | 10 | yes |
| bsf3_l8_cal5 | bsf_vanilla | candidate | 24 | cal5 | 30000000 | 0.276 | 0.866 | 0.487 | 257 | 771 | 1.000 | 12 | yes | no | no | no | 0.639 | 9 | yes |
| bsf3_l16_owt | bsf_vanilla | candidate | 48 | owt | 30000000 | 0.213 | 0.804 | 0.503 | 257 | 771 | 1.000 | 36 | yes | yes | yes | yes | 0.596 | 9 | yes |
| bsf3_l16_cal5 | bsf_vanilla | candidate | 48 | cal5 | 30000000 | 0.214 | 0.898 | 0.367 | 257 | 771 | 1.000 | 13 | yes | no | no | yes | 0.320 | 9 | yes |
| bsf3_l32_owt | bsf_vanilla | reference | 96 | owt | 30000000 | 0.169 | 0.819 | 0.420 | 257 | 771 | 1.000 | 44 | yes | yes | yes | yes | 0.393 | 8 | – |
| bsf2_l12_owt | bsf_vanilla | candidate | 24 | owt | 30000000 | 0.251 | 0.762 | 0.612 | 257 | 514 | 0.986 | 56 | yes | no | no | no | 0.748 | 10 | yes |
| bsf2_l12_cal5 | bsf_vanilla | candidate | 24 | cal5 | 30000000 | 0.251 | 0.883 | 0.446 | 257 | 514 | 0.994 | 15 | yes | no | no | no | 0.809 | 11 | yes |
| bsf2_l24_owt | bsf_vanilla | candidate | 48 | owt | 30000000 | 0.198 | 0.791 | 0.500 | 257 | 514 | 0.986 | 53 | yes | no | no | no | 0.499 | 10 | yes |
| bsf2_l24_cal5 | bsf_vanilla | candidate | 48 | cal5 | 30000000 | 0.200 | 0.912 | 0.341 | 53 | 106 | 0.994 | 20 | yes | yes | no | no | 0.477 | 11 | yes |
| sae_k48_owt_t100m | sae_batchtopk | candidate | 48 | owt | 100000000 | 0.139 | 0.897 | 0.339 | 257 | 257 | 0.975 | 34 | yes | no | no | no | 0.270 | 9 | yes |

### days_of_week

| config | space | role | dims | data | tokens | held-out FVU | plateau_statistical | concept_prompt_fvu | U90_statistical | D90_statistical | plateau_geometric | U90_geometric | circle_raw | circle_full_reconstruction | circle_restricted_to_statistical_support | circle_restricted_to_geometric_support | selectivity_median_statistical | selectivity_distinct_top_values_statistical | tracks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sae_k24_owt | sae_batchtopk | candidate | 24 | owt | 30000000 | 0.190 | 0.762 | 0.549 | 257 | 257 | 0.971 | 72 | yes | yes | yes | yes | 0.531 | 5 | yes |
| sae_k24_cal5 | sae_batchtopk | candidate | 24 | cal5 | 30000000 | 0.191 | 0.963 | 0.408 | 8 | 8 | 0.994 | 8 | yes | yes | yes | yes | 0.370 | 5 | no |
| sae_k48_owt | sae_batchtopk | candidate | 48 | owt | 30000000 | 0.151 | 0.804 | 0.438 | 257 | 257 | 0.972 | 74 | yes | no | yes | yes | 0.391 | 6 | yes |
| sae_k48_cal5 | sae_batchtopk | candidate | 48 | cal5 | 30000000 | 0.152 | 0.965 | 0.335 | 12 | 12 | 0.993 | 11 | yes | yes | yes | yes | 0.246 | 6 | yes |
| sae_k96_owt | sae_batchtopk | reference | 96 | owt | 30000000 | 0.116 | 0.885 | 0.345 | 257 | 257 | 0.976 | 54 | yes | yes | yes | yes | 0.485 | 5 | – |
| msae_k48_owt | sae_matryoshka_batchtopk | candidate | 48 | owt | 30000000 | 0.183 | 0.811 | 0.509 | 257 | 257 | 0.972 | 76 | yes | yes | yes | yes | 0.484 | 5 | yes |
| bsf3_l8_owt | bsf_vanilla | candidate | 24 | owt | 30000000 | 0.276 | 0.587 | 0.807 | 257 | 771 | 1.000 | 59 | yes | yes | no | yes | 0.478 | 5 | yes |
| bsf3_l8_cal5 | bsf_vanilla | candidate | 24 | cal5 | 30000000 | 0.276 | 0.904 | 0.507 | 26 | 78 | 1.000 | 5 | yes | yes | yes | yes | 0.197 | 7 | yes |
| bsf3_l16_owt | bsf_vanilla | candidate | 48 | owt | 30000000 | 0.213 | 0.753 | 0.620 | 257 | 771 | 1.000 | 37 | yes | yes | yes | yes | 0.366 | 5 | yes |
| bsf3_l16_cal5 | bsf_vanilla | candidate | 48 | cal5 | 30000000 | 0.214 | 0.953 | 0.386 | 6 | 18 | 1.000 | 6 | yes | yes | yes | yes | 0.399 | 6 | yes |
| bsf3_l32_owt | bsf_vanilla | reference | 96 | owt | 30000000 | 0.169 | 0.787 | 0.501 | 257 | 771 | 1.000 | 45 | yes | no | no | no | 0.395 | 5 | – |
| bsf2_l12_owt | bsf_vanilla | candidate | 24 | owt | 30000000 | 0.251 | 0.623 | 0.750 | 257 | 514 | 0.990 | 55 | yes | no | no | no | 0.349 | 4 | yes |
| bsf2_l12_cal5 | bsf_vanilla | candidate | 24 | cal5 | 30000000 | 0.251 | 0.930 | 0.451 | 6 | 12 | 0.998 | 5 | yes | yes | yes | yes | 0.240 | 5 | yes |
| bsf2_l24_owt | bsf_vanilla | candidate | 48 | owt | 30000000 | 0.198 | 0.777 | 0.547 | 257 | 514 | 0.993 | 44 | yes | yes | yes | yes | 0.438 | 6 | yes |
| bsf2_l24_cal5 | bsf_vanilla | candidate | 48 | cal5 | 30000000 | 0.200 | 0.943 | 0.368 | 13 | 26 | 0.997 | 10 | yes | yes | yes | yes | 0.193 | 5 | yes |
| sae_k48_owt_t100m | sae_batchtopk | candidate | 48 | owt | 100000000 | 0.139 | 0.873 | 0.400 | 257 | 257 | 0.979 | 38 | yes | yes | yes | yes | 0.366 | 6 | yes |

## Swap tracking (statistical S90; geometric and full in decision.json)

| config | run | step | role | S_feat | S_raw | |error| | control band W | status |
|---|---|---|---|---|---|---|---|---|
| sae_k24_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.385 | 0.336 | 0.049 | 0.100 | – |
| sae_k24_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.285 | 0.260 | 0.026 | 0.100 | – |
| sae_k24_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.396 | 0.361 | 0.035 | 0.100 | – |
| sae_k24_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.221 | 0.232 | 0.011 | 0.100 | – |
| sae_k24_owt | seeds__NC-true-full__months__seed0 | 700 | control | -0.010 | -0.008 | 0.002 | 0.100 | – |
| sae_k24_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.020 | 0.005 | 0.024 | 0.100 | – |
| sae_k24_cal5 | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.224 | 0.336 | 0.111 | 0.176 | – |
| sae_k24_cal5 | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.323 | 0.260 | 0.063 | 0.176 | – |
| sae_k24_cal5 | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.370 | 0.361 | 0.009 | 0.176 | – |
| sae_k24_cal5 | seeds__T-full__april_august__seed0 | 700 | treatment | -0.049 | 0.232 | 0.281 | 0.176 | – |
| sae_k24_cal5 | seeds__NC-true-full__months__seed0 | 700 | control | -0.184 | -0.008 | 0.176 | 0.176 | – |
| sae_k24_cal5 | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.162 | 0.005 | 0.167 | 0.176 | – |
| sae_k48_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.340 | 0.336 | 0.005 | 0.100 | – |
| sae_k48_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.279 | 0.260 | 0.019 | 0.100 | – |
| sae_k48_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.389 | 0.361 | 0.028 | 0.100 | – |
| sae_k48_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.280 | 0.232 | 0.048 | 0.100 | – |
| sae_k48_owt | seeds__NC-true-full__months__seed0 | 700 | control | 0.049 | -0.008 | 0.057 | 0.100 | – |
| sae_k48_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | 0.050 | 0.005 | 0.046 | 0.100 | – |
| sae_k48_cal5 | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.301 | 0.336 | 0.035 | 0.100 | – |
| sae_k48_cal5 | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.307 | 0.260 | 0.048 | 0.100 | – |
| sae_k48_cal5 | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.331 | 0.361 | 0.029 | 0.100 | – |
| sae_k48_cal5 | seeds__T-full__april_august__seed0 | 700 | treatment | 0.237 | 0.232 | 0.005 | 0.100 | – |
| sae_k48_cal5 | seeds__NC-true-full__months__seed0 | 700 | control | 0.016 | -0.008 | 0.024 | 0.100 | – |
| sae_k48_cal5 | seeds__NC-true-lora64__months__seed0 | 500 | control | 0.035 | 0.005 | 0.030 | 0.100 | – |
| msae_k48_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.348 | 0.336 | 0.012 | 0.100 | – |
| msae_k48_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.260 | 0.260 | 0.000 | 0.100 | – |
| msae_k48_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.354 | 0.361 | 0.007 | 0.100 | – |
| msae_k48_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.186 | 0.232 | 0.046 | 0.100 | – |
| msae_k48_owt | seeds__NC-true-full__months__seed0 | 700 | control | -0.074 | -0.008 | 0.066 | 0.100 | – |
| msae_k48_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.054 | 0.005 | 0.058 | 0.100 | – |
| bsf3_l8_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.385 | 0.336 | 0.049 | 0.100 | – |
| bsf3_l8_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.319 | 0.260 | 0.060 | 0.100 | – |
| bsf3_l8_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.431 | 0.361 | 0.070 | 0.100 | – |
| bsf3_l8_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.277 | 0.232 | 0.045 | 0.100 | – |
| bsf3_l8_owt | seeds__NC-true-full__months__seed0 | 700 | control | -0.026 | -0.008 | 0.018 | 0.100 | – |
| bsf3_l8_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.024 | 0.005 | 0.028 | 0.100 | – |
| bsf3_l8_cal5 | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.341 | 0.336 | 0.005 | 0.100 | – |
| bsf3_l8_cal5 | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.251 | 0.260 | 0.009 | 0.100 | – |
| bsf3_l8_cal5 | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.347 | 0.361 | 0.014 | 0.100 | – |
| bsf3_l8_cal5 | seeds__T-full__april_august__seed0 | 700 | treatment | 0.222 | 0.232 | 0.010 | 0.100 | – |
| bsf3_l8_cal5 | seeds__NC-true-full__months__seed0 | 700 | control | -0.045 | -0.008 | 0.037 | 0.100 | – |
| bsf3_l8_cal5 | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.036 | 0.005 | 0.041 | 0.100 | – |
| bsf3_l16_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.316 | 0.336 | 0.020 | 0.100 | – |
| bsf3_l16_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.275 | 0.260 | 0.015 | 0.100 | – |
| bsf3_l16_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.364 | 0.361 | 0.003 | 0.100 | – |
| bsf3_l16_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.242 | 0.232 | 0.010 | 0.100 | – |
| bsf3_l16_owt | seeds__NC-true-full__months__seed0 | 700 | control | -0.005 | -0.008 | 0.003 | 0.100 | – |
| bsf3_l16_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.000 | 0.005 | 0.005 | 0.100 | – |
| bsf3_l16_cal5 | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.343 | 0.336 | 0.008 | 0.100 | – |
| bsf3_l16_cal5 | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.286 | 0.260 | 0.026 | 0.100 | – |
| bsf3_l16_cal5 | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.372 | 0.361 | 0.011 | 0.100 | – |
| bsf3_l16_cal5 | seeds__T-full__april_august__seed0 | 700 | treatment | 0.234 | 0.232 | 0.002 | 0.100 | – |
| bsf3_l16_cal5 | seeds__NC-true-full__months__seed0 | 700 | control | -0.021 | -0.008 | 0.013 | 0.100 | – |
| bsf3_l16_cal5 | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.004 | 0.005 | 0.009 | 0.100 | – |
| bsf2_l12_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.382 | 0.336 | 0.046 | 0.100 | – |
| bsf2_l12_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.318 | 0.260 | 0.058 | 0.100 | – |
| bsf2_l12_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.389 | 0.361 | 0.028 | 0.100 | – |
| bsf2_l12_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.248 | 0.232 | 0.016 | 0.100 | – |
| bsf2_l12_owt | seeds__NC-true-full__months__seed0 | 700 | control | -0.016 | -0.008 | 0.008 | 0.100 | – |
| bsf2_l12_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | 0.005 | 0.005 | 0.000 | 0.100 | – |
| bsf2_l12_cal5 | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.337 | 0.336 | 0.002 | 0.100 | – |
| bsf2_l12_cal5 | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.295 | 0.260 | 0.036 | 0.100 | – |
| bsf2_l12_cal5 | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.373 | 0.361 | 0.012 | 0.100 | – |
| bsf2_l12_cal5 | seeds__T-full__april_august__seed0 | 700 | treatment | 0.243 | 0.232 | 0.011 | 0.100 | – |
| bsf2_l12_cal5 | seeds__NC-true-full__months__seed0 | 700 | control | -0.004 | -0.008 | 0.004 | 0.100 | – |
| bsf2_l12_cal5 | seeds__NC-true-lora64__months__seed0 | 500 | control | 0.010 | 0.005 | 0.005 | 0.100 | – |
| bsf2_l24_owt | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.356 | 0.336 | 0.020 | 0.100 | – |
| bsf2_l24_owt | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.285 | 0.260 | 0.026 | 0.100 | – |
| bsf2_l24_owt | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.388 | 0.361 | 0.027 | 0.100 | – |
| bsf2_l24_owt | seeds__T-full__april_august__seed0 | 700 | treatment | 0.259 | 0.232 | 0.027 | 0.100 | – |
| bsf2_l24_owt | seeds__NC-true-full__months__seed0 | 700 | control | -0.017 | -0.008 | 0.009 | 0.100 | – |
| bsf2_l24_owt | seeds__NC-true-lora64__months__seed0 | 500 | control | -0.011 | 0.005 | 0.016 | 0.100 | – |
| bsf2_l24_cal5 | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.359 | 0.336 | 0.024 | 0.100 | – |
| bsf2_l24_cal5 | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.307 | 0.260 | 0.047 | 0.100 | – |
| bsf2_l24_cal5 | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.368 | 0.361 | 0.007 | 0.100 | – |
| bsf2_l24_cal5 | seeds__T-full__april_august__seed0 | 700 | treatment | 0.275 | 0.232 | 0.043 | 0.100 | – |
| bsf2_l24_cal5 | seeds__NC-true-full__months__seed0 | 700 | control | 0.044 | -0.008 | 0.052 | 0.100 | – |
| bsf2_l24_cal5 | seeds__NC-true-lora64__months__seed0 | 500 | control | 0.063 | 0.005 | 0.058 | 0.100 | – |
| sae_k48_owt_t100m | seeds__T-lora4__april_august__seed0 | 300 | treatment | 0.339 | 0.336 | 0.003 | 0.100 | – |
| sae_k48_owt_t100m | seeds__T-lora16__april_august__seed0 | 200 | treatment | 0.282 | 0.260 | 0.023 | 0.100 | – |
| sae_k48_owt_t100m | seeds__T-lora64__april_august__seed0 | 500 | treatment | 0.358 | 0.361 | 0.003 | 0.100 | – |
| sae_k48_owt_t100m | seeds__T-full__april_august__seed0 | 700 | treatment | 0.233 | 0.232 | 0.001 | 0.100 | – |
| sae_k48_owt_t100m | seeds__NC-true-full__months__seed0 | 700 | control | -0.008 | -0.008 | 0.000 | 0.100 | – |
| sae_k48_owt_t100m | seeds__NC-true-lora64__months__seed0 | 500 | control | 0.004 | 0.005 | 0.001 | 0.100 | – |

## Factor contrasts (descriptive, months)

| factor | a | b | plateau b - a | concept FVU b - a | preserves a/b | tracks a/b |
|---|---|---|---|---|---|---|
| block size 3 -> 2 (24 dims, owt) | bsf3_l8_owt | bsf2_l12_owt | 0.097 | -0.082 | no/no | yes/yes |
| block size 3 -> 2 (48 dims, owt) | bsf3_l16_owt | bsf2_l24_owt | -0.013 | -0.004 | yes/no | yes/yes |
| block size 3 -> 2 (24 dims, cal5) | bsf3_l8_cal5 | bsf2_l12_cal5 | 0.017 | -0.041 | no/no | yes/yes |
| block size 3 -> 2 (48 dims, cal5) | bsf3_l16_cal5 | bsf2_l24_cal5 | 0.014 | -0.026 | no/no | yes/yes |
| data owt -> cal5 (sae_k24) | sae_k24_owt | sae_k24_cal5 | 0.123 | -0.100 | yes/no | yes/no |
| data owt -> cal5 (sae_k48) | sae_k48_owt | sae_k48_cal5 | 0.109 | -0.068 | yes/no | yes/yes |
| data owt -> cal5 (bsf3_l8) | bsf3_l8_owt | bsf3_l8_cal5 | 0.201 | -0.207 | no/no | yes/yes |
| data owt -> cal5 (bsf3_l16) | bsf3_l16_owt | bsf3_l16_cal5 | 0.094 | -0.136 | yes/no | yes/yes |
| data owt -> cal5 (bsf2_l12) | bsf2_l12_owt | bsf2_l12_cal5 | 0.121 | -0.166 | no/no | yes/yes |
| data owt -> cal5 (bsf2_l24) | bsf2_l24_owt | bsf2_l24_cal5 | 0.121 | -0.158 | no/no | yes/yes |
| active dims 24 -> 48 (sae, owt) | sae_k24_owt | sae_k48_owt | 0.045 | -0.103 | yes/yes | yes/yes |
| active dims 24 -> 48 (bsf3, owt) | bsf3_l8_owt | bsf3_l16_owt | 0.139 | -0.191 | no/yes | yes/yes |
| active dims 24 -> 48 (bsf2, owt) | bsf2_l12_owt | bsf2_l24_owt | 0.029 | -0.112 | no/no | yes/yes |
| active dims 24 -> 48 (sae, cal5) | sae_k24_cal5 | sae_k48_cal5 | 0.031 | -0.071 | no/no | no/yes |
| active dims 24 -> 48 (bsf3, cal5) | bsf3_l8_cal5 | bsf3_l16_cal5 | 0.032 | -0.119 | no/no | yes/yes |
| active dims 24 -> 48 (bsf2, cal5) | bsf2_l12_cal5 | bsf2_l24_cal5 | 0.029 | -0.105 | no/no | yes/yes |
| BatchTopK -> Matryoshka (k = 48, owt) | sae_k48_owt | msae_k48_owt | -0.076 | 0.100 | yes/no | yes/yes |
| tokens 30M -> 100M | sae_k48_owt | sae_k48_owt_t100m | 0.056 | -0.033 | yes/no | yes/yes |

## Flags

- none

## Interpretation choices

1. U90 is 257 when the greedy curve does not reach 90% within 256 units; D90 = U90 x unit size also when censored. Because U90 is censored for most featurizers (the curve plateaus), the capture plateau and the concept-prompt FVU rank before D90.
2. PRESERVES uses the reconstruction restricted to the statistical S90 (the units up to the 90% crossing, or all 256 selected units when it is not crossed), as in pre-registration 03; a skipped (empty) support does not preserve.
3. TRACKS: every one of the four treatment checkpoints has |S_feat - S_raw| <= W, with W = max(TRACK_FLOOR, the largest |S_feat - S_raw| over the two month controls). A readout that could not be computed (empty support, no base plane) counts as not tracking.
4. S_raw is the gate's raw S at L7 for the april_august pair at the same checkpoint (geometry_metrics_by_checkpoint.jsonl).
5. Only the 13 candidates (24 or 48 active dimensions) are ranked; the two 96-dimension references are reported.
6. Family = SAE (BatchTopK and Matryoshka) or BSF (block size 2 and 3). Stage 2 compares the two family winners with the same key.
7. Single featurizer seed (0): 'preserves in >= 2/3 seeds' becomes 'preserves in the single seed'; seeds 1-2 are not in the budget.

## Inputs (sha256)

- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora4__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` 63980e03c30dfd744263bb275b914dabebd6cf52d130f13752476dc26f3049e2
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora16__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` aa9227ff3ff39edb3a8f18c5b61ba9ad66223f5cfb204154b4bfb949e58459de
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-lora64__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` c4dbb20ea79d239fa2dfad6c33f59c51fba6207f94ad0e1c18255412ad593459
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__T-full__april_august__seed0/geometry_metrics_by_checkpoint.jsonl` c7077033262c3e470ecd46eea45e9fc3c6b7b436b07bb8c5a71171accbc03cc2
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__NC-true-full__months__seed0/geometry_metrics_by_checkpoint.jsonl` 9f5d7f06b26b3ee7ad2c5f8cdb5a97e00b0319c6bedd8e38fdd45a41b7e9c075
- `/Users/dcao/Downloads/neuro_240/data/gate_runs/seeds__NC-true-lora64__months__seed0/geometry_metrics_by_checkpoint.jsonl` 2ea03e115e280b133fc24c72dd56648a2b681f5e4c2d217bf9faaf8f208242b3
- `/Users/dcao/Downloads/neuro_240/results/featurizers_gpt2/fits/base__batchtopk_sae__l8__seed0.json` 177004cacd806fa53c112266cdf2afd7082ed6a9428c6f1bbaf31556204058c2
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__sae_k24_owt__seed0.json` 0dd4f87d21b22474abaab8d70442566727c2360f4f5c7017b89a528324eb81e7
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 6a4e039b1163d56fae4d3f910b4892eb8a2626ef7466e6ee1d8151cf5097880f
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 7c516a5b5be85dc0ad286dbfc28296e36501e303b1767353173b1c545e53ad24
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 92b8c07ee480cd99b3bd66a03f1b43aa2cf6ca6f4b9d2f280dfe74374058bfd3
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` 8172257446a4bc36bf0f620f7a50aa1498fbb101fc018d8a747cac00ee2e2fe1
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` 67aee9f49c10741937636bbdfab2a948db74744cebeffdfe5966232c52603e8c
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 40531cae0e1ea90b14ddda7277deb89a8800bdeecc40bd91a9e7667dccc00fa3
- `results/featurizers_gpt2_prereg08/fits/p08__sae_k24_cal5__seed0.json` 84169134a5627a0d376b4379afe1fdea363861b9c1252f3c369413a8be95d0f0
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__sae_k24_cal5__seed0.json` eba23c425c7f51bc31f1b7eb2907e9de776c77ba7cb92410a3c3d06bc085b1ba
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_cal5__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 0d88bbd4e372ddf9d81102327ce0fed45c2154ee68a0f0a6b689e06efa878063
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_cal5__seed0__seeds__T-lora16__april_august__seed0__step00200.json` b1defe41ea26c62f5475dce0f056d06adad5910def6bdaf0835d95470cf16ed6
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_cal5__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 7fe3ee8ffeecaa5246ca96a0be4528ad47ade59be9f9c9a0c1d12c4e51cd74b8
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_cal5__seed0__seeds__T-full__april_august__seed0__step00700.json` 33376171fc209d6f85558980e38e05743fd03ae47a0a52f12864c5f2da8eff96
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_cal5__seed0__seeds__NC-true-full__months__seed0__step00700.json` 02b5cb0a0fc521042cab096fb27a7aab118484340563c615d158ec62a759c9bc
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k24_cal5__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 75a2ae4d772d82681961a25dd334a60006660c9c725a74545bdaab22f94a6842
- `/Users/dcao/Downloads/neuro_240/results/featurizers_gpt2/fits/base__batchtopk_sae__l16__seed0.json` 0005f7cd9a7b7afb2dd1b709f4c6b806cdc7b16c7e2806c826e30eabe62dbd52
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__sae_k48_owt__seed0.json` d25d8374292d5174128f6d7e0e1e06fa234d435470ead6e4b49ecc8007ef7105
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 06c6b025cb8a388942db6fc4af51be2d9de43168d6631da32e482f579c203ef9
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 19c64d6beb4d3a0855ebc246236427334c660433ed314a796e93832c886f3385
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` d2097a8f37cebfbb4d1f21fd4b3493d5f83a9573d13e710b607e09f953dbfb48
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` e646b3e9f236883b14f35f32a751228c70d8ea05ffee07094e1de4c32674c2c0
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` 072804a404432d083846cb255ea301763cdcf80ce5c04c8a1579b7f0fe4e590e
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 240405a33b9f9e364acb24bec7e5c6aed7524b5cab5999de4aa241918c611e96
- `results/featurizers_gpt2_prereg08/fits/p08__sae_k48_cal5__seed0.json` add0ecb5d12b93ef6ca4c41a42b204fc0ca57309b9b1941a299f889aedb794b2
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__sae_k48_cal5__seed0.json` ecd38dc813554789f36199e3044ef34b8bc7d50c7a3a33552e86ff3b4ca0b2a4
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_cal5__seed0__seeds__T-lora4__april_august__seed0__step00300.json` f0a78654058c6dfe14f3365513359c5aa88016a2c4df8c6ea9341665a1c5de20
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_cal5__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 60f3c79dd324d9c5c1183e253838dc68c34df8ff5490f162762ede6a5b92363b
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_cal5__seed0__seeds__T-lora64__april_august__seed0__step00500.json` c0d1ec026d7fc80cc9cf611386a38f4e43ce6a124bb6a320745b694e199200cf
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_cal5__seed0__seeds__T-full__april_august__seed0__step00700.json` 653221f4a89113a3731b200b1da7aae73bab1e51b3f18f848871f78169d38b89
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_cal5__seed0__seeds__NC-true-full__months__seed0__step00700.json` d5f52cc8f57601ad9df682151c096668141c8004849eb93be78894de24e6b0a1
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_cal5__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` dc0df619d094938408b29ed803a0ff4be9dbfe537ecb1408ca6bf5e898e372b4
- `/Users/dcao/Downloads/neuro_240/results/featurizers_gpt2/fits/base__batchtopk_sae__l32__seed0.json` b277fd001dd3e49b193c3c80999733a851abdd8fdab770eb4d6970cef8656c08
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__sae_k96_owt__seed0.json` d186fa061fb6cfc9050ef162f54c2bb02e5a710613d5ed4f7e806d0f47be5930
- `results/featurizers_gpt2_prereg08/fits/p08__msae_k48_owt__seed0.json` f60312ff5935f02c77d329b2da0543b57c3d88e332273b6c63daa93da2c6a050
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__msae_k48_owt__seed0.json` 25096f40eda592dc9fac1c5ca450c5070fe8717f859c2c7533753038987a2b2d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__msae_k48_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` f5b27e6f9651926d17ca2b4b059fb2b7cb65784c91acb41d25d1ffdba0dc3c23
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__msae_k48_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` bab0aaf27927df1c93e01a5bce20d3b181de751f8c25f88dad937cd63ec361d6
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__msae_k48_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 042a27c335e859fc62683863d1dc9671a31c36a82f4baa2fe1405c8963be92bd
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__msae_k48_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` 814b609e7f290675bc1d5ba78329f814551b118dd13d8217211d3dadebcc95a9
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__msae_k48_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` 481f1f88d48c7aa6eaee9de54c500f1685bee2477750d8126ccaab68538ac747
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__msae_k48_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 47243ac9a2433e9fb4aa6652ff157fbad5cccbcba56460c2d69a0b737555800d
- `/Users/dcao/Downloads/neuro_240/results/featurizers_gpt2/fits/base__vanilla_bsf__l8__seed0.json` 85afa576d06608b79029f4f70d0f13abdeb93dcd94f758a7fe6021989d6d4893
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf3_l8_owt__seed0.json` 705210307c0076ff15d0c6967f113b14c1cbe3822dda03f294a0706b82ea3b77
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` ca355686ed4dd3d510723a870080c8e203dfc3039332d9d619fc0eec528721aa
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 2148a6316a07cdc1a3ff1bf0532dd75628b41a262fb05d4223efcba295ced0cf
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 7ebfc127deb275d4172b0ff54d9d26c0c04e44be4ace4249b19c2d700e28af0d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` a3a75c3f5fb4329129e7f83baf42ffc4cf8d51d73ed36458231a159303c1a307
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` f98a396c918839e611827cfd3339018b51ff3739630156f91ab57b9fc92d1c2e
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` f80ece5104221f6ad6d3c417ef24876e65d5d904c0774d60fbed7aee63711c6b
- `results/featurizers_gpt2_prereg08/fits/p08__bsf3_l8_cal5__seed0.json` 80cb6ab8f32e1ded123717944b3fa0530e0fe966ac81c7a47e8b4773a3cd094d
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf3_l8_cal5__seed0.json` 28f221f3361588909786f5dd13b24f0b1ecbbd05391e2e3b9e4364986c9eff2e
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_cal5__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 479fd9c2c3a7b21e7ebe74eba21f4c0454b4007fe0476b853f0592adce3a09fc
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_cal5__seed0__seeds__T-lora16__april_august__seed0__step00200.json` ce2c5e53b1d89117faeea59c1a4b2a4a31fdc07225dc4340167ae138e4d07fde
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_cal5__seed0__seeds__T-lora64__april_august__seed0__step00500.json` b846b6ff43b0cfea5d48822155112e46a7eed1b57600b7236c17abb76ae3db4b
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_cal5__seed0__seeds__T-full__april_august__seed0__step00700.json` b1cb40cd01c7f49c437b40c5f80ff12c3ffe943f3cb62d35f7f2b353465562d7
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_cal5__seed0__seeds__NC-true-full__months__seed0__step00700.json` ac85fbb33b6d45f44a44b8acef15c6b4165b5beff545da38eeea3f531fd2916c
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l8_cal5__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` c104207cc6456f90121dbf9e6bbe5380b14b907006dae20ba1e5ad55f2a54155
- `/Users/dcao/Downloads/neuro_240/results/featurizers_gpt2/fits/base__vanilla_bsf__l16__seed0.json` ab04817e09cfc8e9abf190e6caec269cf122543a4b7204991df0feb9cebbe9d0
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf3_l16_owt__seed0.json` ee128336f18f50739b22f15c164330fe668e642433751583171f6a596bbf0498
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` c3306ad00296ba16b7afc16d773e8ed51aae343cc8f8bf4767b3df6bd9bfaa6d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 1857d45cea8b8914d199ca833caa921ca9481efd0275ce4bfe3d82e2e7325a5d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 4d077ff573581ab7e131a5361bf350bfea27c938bafbec5c725a586e321093e2
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` dc5022908cdffdefa70dc3ae0a89ad57cf21b5625b494c7d391269ba26b2bd75
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` b0baff2e34b803f81c6d46bb7fae37e8c6dade9d229c07109706036c2740ec01
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 1ee48357f8b18e714de225a487a8e7a769698f3fd053281979a5e5c93014394f
- `results/featurizers_gpt2_prereg08/fits/p08__bsf3_l16_cal5__seed0.json` 44e97223067445e3c5b33832f2ce847abfa6110fe6f89ac9c39a519956452cc0
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf3_l16_cal5__seed0.json` f8d8b82ae013ec1d8739fab18dc9f322c2f7efe729ad7d46b4efccb61530ad32
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_cal5__seed0__seeds__T-lora4__april_august__seed0__step00300.json` b268cb6db80af4ca925b184d9bc4e2a0c1e58b26aafd8eb0e97d8fc108edd9b2
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_cal5__seed0__seeds__T-lora16__april_august__seed0__step00200.json` d283d62e526ae7a53cc1fe31df282816d80c903c10c0d06488c68ae29812d799
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_cal5__seed0__seeds__T-lora64__april_august__seed0__step00500.json` bf1a371c4c12ce7e92f5b130a1d043c1c239ec13f0847a138731e3eabea29a44
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_cal5__seed0__seeds__T-full__april_august__seed0__step00700.json` 63c0f10df8958c4e4318fc1c3524a03e534bada6dcdc801780553959feb4c6e1
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_cal5__seed0__seeds__NC-true-full__months__seed0__step00700.json` 62138fb2e037213515846a5fde1675122a481c9d9484c307c792fe1c990dee3b
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf3_l16_cal5__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 4edb8f91bd545f42242bf7d945ae71194e5ead0a9be2a67ac4deca2c4412482e
- `/Users/dcao/Downloads/neuro_240/results/featurizers_gpt2/fits/base__vanilla_bsf__l32__seed0.json` 7e7d3f6da93ff1b140128a04405da51092a7e729126e731f39221dfdb62c5e78
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf3_l32_owt__seed0.json` ab6c61cd2f88bf89845c4fd3d142100ba52f3a4862230e743ac6a59e2c21d678
- `results/featurizers_gpt2_prereg08/fits/p08__bsf2_l12_owt__seed0.json` f04b6ea6720612f5932142ffca4c3fbc6fdd4a7b681ebd735c80048713df4337
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf2_l12_owt__seed0.json` 0d95aeacc6ac90af2dd0d13f56799d042d22c618a3e8f07bf7e795a23e807309
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 44b5944a0996d0676b93c7f95e0b9dc4757da29e038d7bc19e454600ebe130a2
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 4dd4c21021da3ed2db845991ddb323344fb2662ac6f77b96f9f4b4c6baa3a905
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` cc9d2bacef185fb6ac7e5b2475e68bc052f1e1f2415e5660dfecee01a73168e8
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` e56f5a43fa9392ec870be1961f6c73e9dddfb6fe60dd8d1a9fdc090204ec1be4
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` deb84d2b7991637e2007c7bcb6d5bd19694da1e7d11bfe9ad6269da216b7591d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` ad4a90205fd3dedcc9058cde19bd0764c76d242d4c6d4c5828a15733ba5e6939
- `results/featurizers_gpt2_prereg08/fits/p08__bsf2_l12_cal5__seed0.json` 79d4a5283a78a1307b9dc35ad3f464950bda5fbb9a9c1ef693514225017ea3f9
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf2_l12_cal5__seed0.json` e1b0152aa031a1f5c61f01b2bbd08371fd1746e76cb3c39259f3c50fa98db267
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_cal5__seed0__seeds__T-lora4__april_august__seed0__step00300.json` d7af4125b7d4fe802a997f614834e16a514a252034b2bee587a0e6a97f9467fa
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_cal5__seed0__seeds__T-lora16__april_august__seed0__step00200.json` bee81c99d3a89ce46d6165ae26879e97d6ba540f272ce412354baa13307c28e6
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_cal5__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 6fc9f0a9c93c8ab688d0dc8f94d2087ad4843116f38355ca8de57c34f06d0c2c
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_cal5__seed0__seeds__T-full__april_august__seed0__step00700.json` 9cc2571cd2f950eaf31c834776d5d3e8a7d7a5939254eee7328ff5471e7f46aa
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_cal5__seed0__seeds__NC-true-full__months__seed0__step00700.json` e1c0298a52f15c703158e10bf81f561356e6eaa26129059a9fcf7c9e993ab28b
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l12_cal5__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 6452c125176351060372a798ffdd1edb8169505d02cf245c705e6bfa69fa8f6b
- `results/featurizers_gpt2_prereg08/fits/p08__bsf2_l24_owt__seed0.json` f171d7911f103a1266cbdb4c2377f06080a011397abbe259c6c16d73545bb88a
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf2_l24_owt__seed0.json` 3bf8443af1c8e340404aabcfcbc75dcd8d4ed60385507ecacd6b5589a9a9342e
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_owt__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 3b3daa760a5f3890c175b02dc895cbb0ef8c17e21bb7b2e7e3093bda7fab2df9
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_owt__seed0__seeds__T-lora16__april_august__seed0__step00200.json` d4c9ec86061a58f32c39f82402a8744b2c04528da04059862d8293f46c891e97
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_owt__seed0__seeds__T-lora64__april_august__seed0__step00500.json` aa4ab43758eb0e5873d562507d64c5c95e1ddcd4b2d4394b255d853e04555f10
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_owt__seed0__seeds__T-full__april_august__seed0__step00700.json` d499e83bc1859510fc6f1aad2e143982a1a6114948716278cb942d1cf3517188
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_owt__seed0__seeds__NC-true-full__months__seed0__step00700.json` 14ad5ca9df0cc709820428b258cfb60c860c36da6cb896afa35f23bdc9bacf18
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_owt__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 3bbbdc2cf86961ccb47b969d7a38521567fed3c88ecb0418d4386d877814fa16
- `results/featurizers_gpt2_prereg08/fits/p08__bsf2_l24_cal5__seed0.json` 8f7470caeafa5a0389dc6f9e6f215e90d507a8ebc9fd64fb4bd5f65db54a5f72
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__bsf2_l24_cal5__seed0.json` b1691eb72af07f5bc7ef20860cdab6d78967079c17c66a4c2373660c7741fd28
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_cal5__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 2235b1ef76a846b448d4d6f1df4fa0a4389ef02475befd9d6d9b6df1e2ca4958
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_cal5__seed0__seeds__T-lora16__april_august__seed0__step00200.json` 1cc8ee0d9c52463ddbddeb2799d9984d4def40176834e8dbfa1a8af1d9455eb4
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_cal5__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 66a8ecd4637bb975e5cd5122cfa51add438f5627f361d740dc9f14d8a231992c
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_cal5__seed0__seeds__T-full__april_august__seed0__step00700.json` b503d5a8df08e5766cb144d6df9be52704863e30835180f94c2c6cfb3a7eb12d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_cal5__seed0__seeds__NC-true-full__months__seed0__step00700.json` e6f8b40fc5b35a035ad98324136c2b38ab30aff0994777f830f219473761813d
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__bsf2_l24_cal5__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 454957624d150ffc040849015ce81f68b518f008318090c9a70925b6e22a75d8
- `results/featurizers_gpt2_prereg08/fits/p08__sae_k48_owt_t100m__seed0.json` 6ac3026748a0c6b713f1eb9b29578e7a8659b9b27cdcdd79e8a9258f7dd70d84
- `results/featurizers_gpt2_prereg08/manifold_metrics/p08__sae_k48_owt_t100m__seed0.json` 723f902a1fee9bfba2bcaf8ead094cd114b461a76c389844102bd5beb958cf5b
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt_t100m__seed0__seeds__T-lora4__april_august__seed0__step00300.json` 5ce0ef5aef93692250c38b163d59bcfe58957388b734cec348a74e6079264405
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt_t100m__seed0__seeds__T-lora16__april_august__seed0__step00200.json` a960d599b217f0e5fab968e0f4d9dfa65fa415deb93d9085c2d2cf08039145e6
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt_t100m__seed0__seeds__T-lora64__april_august__seed0__step00500.json` 91a540a47b0a82922cbe27453bc72d1ca2e602a6b428c4be99a3b19634222547
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt_t100m__seed0__seeds__T-full__april_august__seed0__step00700.json` 913b21179e2eec1ffacb5ce332068ce91b3bebccb146067ba08fe21c7ef375e8
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt_t100m__seed0__seeds__NC-true-full__months__seed0__step00700.json` 2d88b85715dfa35a9cd49fb4e349495d5230c612414f10d658b5b053913bdc77
- `results/featurizers_gpt2_prereg08/swap_metrics/p08__sae_k48_owt_t100m__seed0__seeds__NC-true-lora64__months__seed0__step00500.json` 8b590c9fb9e289eb039efc99c245bbf167a9b42187b3058a35d56f0c5f8f6969
