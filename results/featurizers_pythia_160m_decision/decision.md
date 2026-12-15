# Pre-registration 06: SAE vs BSF across Pythia-160m pretraining checkpoints (L7)

154 checkpoints; sparsity level l = 16; formation = the first of 5 consecutive CIRCLE checkpoints.

## Q1: when does each featurizer hold the circle, compared with the raw activations?

| concept | featurizer | F raw | F featurizer | lag (checkpoints) | outcome | tracks formation | F featurizer, validity ignored | valid fits | invalid share from F raw |
|---|---|---|---|---|---|---|---|---|---|
| months | SAE | 1000 | 1000 | 0 | SAME | yes | 1000 | 154 / 154 | 0.00 |
| months | BSF | 1000 | 4000 | 3 | LATER | no | 1000 | 151 / 154 | 0.02 |
| days of the week | SAE | – | – | – | RAW_UNDEFINED | – | – | 154 / 154 | – |
| days of the week | BSF | – | – | – | RAW_UNDEFINED | – | – | 151 / 154 | – |

## Q2: SAE vs BSF at the final checkpoint (step 143000), 3 featurizer seeds

**Outcome (months decide): S** – SAE better: dilution is not evident at this width; the SAE is at least as compact.

Days of the week (replication): E (disagrees with months).

| concept | capture | seed | U90 SAE | U90 BSF | D90 SAE | D90 BSF | units | dimensions | SAE keeps circle | BSF keeps circle | raw circle | table row |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| months | statistical | 0 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | yes | no | yes | S |
| months | statistical | 1 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | yes | yes | yes | S |
| months | statistical | 2 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | yes | S |
| months | geometric | 0 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | yes | no | yes | S |
| months | geometric | 1 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | yes | yes | yes | S |
| months | geometric | 2 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | yes | S |
| days of the week | statistical | 0 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | no | E |
| days of the week | statistical | 1 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | no | E |
| days of the week | statistical | 2 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | no | E |
| days of the week | geometric | 0 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | no | E |
| days of the week | geometric | 1 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | no | E |
| days of the week | geometric | 2 | not reached | not reached | 65 | 195 | TIE | SAE_LEANER | no | no | no | E |

Held-out FVU per seed: SAE 0.031, 0.031, 0.031; BSF 0.038, 0.038, 0.038.

## Across training (descriptive)

**Months**: 128 raw-CIRCLE checkpoints. Units: {'BSF_FEWER': 0, 'SAE_FEWER': 0, 'TIE': 128}. Dimensions: {'BSF_LEANER': 0, 'SAE_LEANER': 128, 'TIE': 0}. Neither featurizer reached 90% at 128 of them. F raw recomputed from these files: 1000.

| step | held-out FVU SAE | held-out FVU BSF | prompt FVU SAE | prompt FVU BSF | U90 SAE | U90 BSF | share in best 64 SAE | share in best 64 BSF | support overlap SAE | support overlap BSF | raw circle | SAE circle | BSF circle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.102 | 0.173 | 0.171 | 0.243 | not reached | 22 | 0.88 | 0.91 | 0.05 | 0.06 | no | no | no |
| 64 | 0.053 | 0.074 | 0.164 | 0.213 | not reached | 25 | 0.82 | 0.93 | 0.07 | 0.06 | no | no | no |
| 512 | 0.121 | 0.154 | 0.471 | 0.630 | not reached | not reached | 0.58 | 0.50 | 0.08 | 0.07 | no | no | no |
| 1000 | 0.150 | 0.208 | 0.505 | 0.623 | not reached | not reached | 0.50 | 0.42 | 0.11 | 0.12 | yes | yes | yes |
| 2000 | 0.174 | 0.239 | 0.488 | 0.643 | not reached | not reached | 0.59 | 0.44 | 0.20 | 0.14 | yes | yes | yes |
| 4000 | 0.147 | 0.199 | 0.478 | 0.641 | not reached | not reached | 0.66 | 0.48 | 0.19 | 0.16 | yes | yes | yes |
| 10000 | 0.071 | 0.097 | 0.463 | 0.626 | not reached | not reached | 0.70 | 0.52 | 0.25 | 0.20 | yes | yes | yes |
| 30000 | 0.031 | 0.043 | 0.434 | 0.629 | not reached | not reached | 0.75 | 0.57 | 0.35 | 0.15 | yes | yes | yes |
| 70000 | 0.028 | 0.038 | 0.435 | 0.595 | not reached | not reached | 0.74 | 0.60 | 0.41 | 0.27 | yes | yes | yes |
| 143000 | 0.031 | 0.038 | 0.471 | 0.572 | not reached | not reached | 0.58 | 0.50 | 1.00 | 1.00 | yes | yes | no |

**Days of the week**: 1 raw-CIRCLE checkpoints. Units: {'BSF_FEWER': 0, 'SAE_FEWER': 0, 'TIE': 1}. Dimensions: {'BSF_LEANER': 0, 'SAE_LEANER': 1, 'TIE': 0}. Neither featurizer reached 90% at 1 of them. F raw recomputed from these files: –.

| step | held-out FVU SAE | held-out FVU BSF | prompt FVU SAE | prompt FVU BSF | U90 SAE | U90 BSF | share in best 64 SAE | share in best 64 BSF | support overlap SAE | support overlap BSF | raw circle | SAE circle | BSF circle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.102 | 0.173 | 0.180 | 0.261 | not reached | 22 | 0.90 | 0.91 | 0.06 | 0.05 | no | no | no |
| 64 | 0.053 | 0.074 | 0.177 | 0.233 | not reached | 16 | 0.83 | 0.92 | 0.05 | 0.05 | no | no | no |
| 512 | 0.121 | 0.154 | 0.446 | 0.665 | not reached | not reached | 0.63 | 0.47 | 0.07 | 0.06 | no | no | no |
| 1000 | 0.150 | 0.208 | 0.541 | 0.667 | not reached | not reached | 0.41 | 0.30 | 0.08 | 0.08 | no | no | no |
| 2000 | 0.174 | 0.239 | 0.515 | 0.693 | not reached | not reached | 0.50 | 0.33 | 0.10 | 0.11 | no | no | no |
| 4000 | 0.147 | 0.199 | 0.512 | 0.688 | not reached | not reached | 0.58 | 0.43 | 0.11 | 0.15 | no | no | no |
| 10000 | 0.071 | 0.097 | 0.496 | 0.685 | not reached | not reached | 0.61 | 0.40 | 0.16 | 0.17 | no | no | no |
| 30000 | 0.031 | 0.043 | 0.513 | 0.731 | not reached | not reached | 0.64 | 0.43 | 0.20 | 0.16 | no | no | no |
| 70000 | 0.028 | 0.038 | 0.493 | 0.712 | not reached | not reached | 0.63 | 0.37 | 0.22 | 0.25 | no | no | no |
| 143000 | 0.031 | 0.038 | 0.530 | 0.638 | not reached | not reached | 0.49 | 0.40 | 1.00 | 1.00 | no | no | no |

## P5: warm-started chain fit vs cold-started fit at the same checkpoint

| step | featurizer | FVU warm | FVU cold | warm flagged under-trained | U90 months warm | U90 months cold | U90 days warm | U90 days cold | months circle warm | months circle cold |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | SAE | 0.102 | 0.106 | no | not reached | not reached | not reached | not reached | no | no |
| 0 | BSF | 0.173 | 0.169 | no | 22 | not reached | 22 | 54 | no | no |
| 512 | SAE | 0.121 | 0.101 | no | not reached | not reached | not reached | not reached | no | no |
| 512 | BSF | 0.154 | 0.135 | no | not reached | not reached | not reached | not reached | no | no |
| 4000 | SAE | 0.147 | 0.153 | no | not reached | not reached | not reached | not reached | yes | yes |
| 4000 | BSF | 0.199 | 0.200 | no | not reached | not reached | not reached | not reached | yes | yes |
| 10000 | SAE | 0.071 | 0.078 | no | not reached | not reached | not reached | not reached | yes | no |
| 10000 | BSF | 0.097 | 0.098 | no | not reached | not reached | not reached | not reached | yes | yes |

## P6: null chain (10 refits on the unchanged step-143000 model): range of each number

| featurizer | concept | held-out FVU | U90 | D90 | support overlap with the start | θ max (probe plane) | circle on restricted |
|---|---|---|---|---|---|---|---|
| SAE | months | 0.028 to 0.030 | 65.000 to 65.000 | 65.000 to 65.000 | 0.580 to 0.803 | 55.503 to 58.731 | [True] |
| SAE | days of the week | 0.028 to 0.030 | 65.000 to 65.000 | 65.000 to 65.000 | 0.422 to 0.684 | 71.339 to 80.208 | [False] |
| BSF | months | 0.037 to 0.038 | 65.000 to 65.000 | 195.000 to 195.000 | 0.407 to 0.730 | 85.600 to 86.127 | [False, True] |
| BSF | days of the week | 0.037 to 0.038 | 65.000 to 65.000 | 195.000 to 195.000 | 0.347 to 0.561 | 83.932 to 86.990 | [False] |

## Reading notes

- **U90 hit its ceiling.** From step 512 on, neither featurizer holds 90% of the month or day variance in 64 units, so U90 is 65 (not reached) for both at every such checkpoint. Every units comparison is therefore a TIE, and every "SAE_LEANER" is 65 x 1 against 65 x 3 dimensions, i.e. the cap times the unit size, not a measured difference. The pre-registered table row above follows the rule as written; the share of variance in the best 64 units (descriptive, not pre-registered) is the number that separates the two featurizers.
- **The step-143000 point is a different kind of fit** (30M tokens from a fresh start) from the chain links (5M tokens, warm-started). The null chain shows the share in the best 64 units rising with every refit on an unchanged model, so part of any change along the chain near the end of training is refit drift, not a change in the model.
- **Step 19000, days:** a few day prompts have outlier activation norms (up to 230 against about 50), which makes the prompt FVU dip at that one checkpoint.

## Choices fixed before the trajectories were read

- F_feat (primary): a checkpoint passes only if its restricted reconstruction is CIRCLE and its fit is valid (held-out FVU <= 0.20 and not flagged under-trained), because 06 section 4 says an invalid checkpoint's result does not count. F_feat ignoring validity is reported as a secondary number.
- When the 90% threshold is not reached within 64 units, U90 = 65 and S90 = the 64 selected units (the convention of pre-registration 03's decision code).
- The lag is counted in positions on the grid of all 154 saved checkpoints.
- The step-143000 point of each trajectory is the seed-0 fit at the selected sparsity level (the chain's start).

Code: commit 532c35b1bd6f4f1da1cacfa43d7d07f73f87ae6d (dirty tree: False). Pre-registration: `docs/preregistration/06_pythia_sae_vs_bsf_across_pretraining_checkpoints.md`.
