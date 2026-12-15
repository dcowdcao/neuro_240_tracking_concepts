# GPT-2 LoRA gate: pre-registered decision

Pre-registration: docs/preregistration/01_step0_baseline_circles_and_lora_gate.md (B.5, B.6; Amendments 1, 3 [ADOPTED 2026-11-29: the deciding rule; 1c reported alongside], 4, 5, 6, 7, 9, 10, 11).
Git commit `a680f4596e7a34619bcb290f50a4270d86b0b565`; dirty tracked tree: no; generated 2026-11-29T08:22:02+00:00.
Analysis runs: 54 `seeds`-phase runs from `data/gate_runs` (lr_sweep_v2 and diagnostic runs are not part of the analysis). Primary site: L7 = `blocks.6.hook_resid_post`. Treatments are analysed at `best_step`, controls at their `final_step` (Amendment 9).

**Rules.** Amendment 3 (both months must move) was ADOPTED on 2026-11-29 before any main-experiment run existed and is the PRIMARY, deciding rule. The original Amendment 1c rule is reported alongside.

## Outcome

| arm | role | use | gap criterion | S/flip classes | Amendment 1c (original rule) | Amendment 3 (ADOPTED, deciding) |
|---|---|---|---|---|---|---|
| april_august | primary | **decides** | yes | interpretable | **A** | **F** (sub_case_not_pre_specified) |
| july_august | secondary | reported | no | DESCRIPTIVE ONLY | **A** | **F** (full_ft_also_collapses_act_as_D) |
| tuesday_friday | replication | replication | yes | interpretable | **D** | **D** |

**Deciding rule (Amendment 3, adopted), deciding arm april_august: outcome F (collapse), sub_case_not_pre_specified.** Pre-registered interpretation: The best LoRA rank is F-class but T-full is neither SWAP/PARTIAL nor F-class; Amendment 1c does not pre-specify the action. Report to the user.

**Original rule (Amendment 1c, reported alongside), deciding arm april_august: outcome A (LoRA works).** Pre-registered interpretation: Use LoRA for all later pretrained-model experiments, at the smallest rank that satisfies this.

Original (1c) and adopted (3) rules agree on the deciding arm: no. Replication (tuesday_friday) agrees with the deciding arm: amendment1c no, amendment3 no. The replication never overrides the primary.

## Behavioural validity (test exact match on counterfactual-critical items at the analysis step; bar: 3-seed mean >= 0.90)

| arm | condition | seed 0 | seed 1 | seed 2 | mean | validity | analysis steps (best_step) |
|---|---|---|---|---|---|---|---|
| april_august | T-lora4 | 0.896 | 0.992 | 1.000 | 0.963 | valid | 300, 700, 300 |
| april_august | T-lora16 | 0.995 | 0.987 | 1.000 | 0.994 | valid | 200, 700, 300 |
| april_august | T-lora64 | 0.987 | 1.000 | 0.987 | 0.991 | valid | 500, 400, 200 |
| april_august | T-full | 1.000 | 0.982 | 1.000 | 0.994 | valid | 700, 400, 700 |
| july_august | T-lora4 | 1.000 | 1.000 | 0.997 | 0.999 | valid | 500, 500, 700 |
| july_august | T-lora16 | 1.000 | 0.997 | 0.878 | 0.958 | valid | 200, 200, 200 |
| july_august | T-lora64 | 0.988 | 0.985 | 0.857 | 0.943 | valid | 200, 200, 200 |
| july_august | T-full | 0.952 | 0.991 | 0.982 | 0.975 | valid | 300, 300, 300 |
| tuesday_friday | T-lora4 | 1.000 | 1.000 | 0.984 | 0.995 | valid | 600, 700, 700 |
| tuesday_friday | T-lora16 | 1.000 | 1.000 | 1.000 | 1.000 | valid | 500, 500, 500 |
| tuesday_friday | T-lora64 | 1.000 | 1.000 | 1.000 | 1.000 | valid | 400, 300, 300 |
| tuesday_friday | T-full | 1.000 | 0.987 | 0.984 | 0.990 | valid | 400, 400, 500 |

## Thresholds per arm (L7)

| arm | B_S (max NC S) | B_m (max NC per-value S; A3) | S_min | R_min = min(cap, NC min R, noise 2.5%) | max NC delta_rho_local | baseline gap G | passes gap |
|---|---|---|---|---|---|---|---|
| april_august | 0.006 | 0.119 | 0.250 = max(0.25, 0.00337) | 0.500 = min(0.50, 1.061, 0.972) | -0.862 | 119.29 deg (sd 0.3738) | yes |
| july_august | 0.165 | 0.496 | 0.250 = max(0.25, 0.01234) | 0.500 = min(0.50, 1.063, 0.972) | -0.011 | 28.69 deg (sd 0.3100) | no |
| tuesday_friday | 0.048 | 0.056 | 0.250 = max(0.25, 0.00003) | 0.500 = min(0.50, 1.077, 0.980) | -0.948 | 154.29 deg (sd 0.0037) | yes |

## Per-run metrics at L7: april_august (primary)

| run | condition | seed | step | S | (S_a, S_b) | flip | R | delta_rho_local | class 1c | class A3 |
|---|---|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__months__seed0 | NC-true-full | 0 | 700 | -0.008 | (-0.132, 0.116) | no | 1.649 | -0.955 | NONE | NONE |
| seeds__NC-true-full__months__seed1 | NC-true-full | 1 | 400 | -0.044 | (-0.169, 0.082) | no | 1.511 | -0.883 | NONE | NONE |
| seeds__NC-true-full__months__seed2 | NC-true-full | 2 | 700 | -0.048 | (-0.177, 0.081) | no | 1.518 | -0.920 | NONE | NONE |
| seeds__NC-true-lora64__months__seed0 | NC-true-lora64 | 0 | 500 | 0.005 | (-0.110, 0.119) | no | 1.691 | -0.867 | NONE | NONE |
| seeds__NC-true-lora64__months__seed1 | NC-true-lora64 | 1 | 400 | -0.062 | (-0.196, 0.072) | no | 1.692 | -0.862 | NONE | NONE |
| seeds__NC-true-lora64__months__seed2 | NC-true-lora64 | 2 | 200 | -0.048 | (-0.195, 0.100) | no | 1.833 | -0.926 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed0 | NC-unrel-full | 0 | 700 | 0.006 | (0.007, 0.005) | no | 1.076 | -0.945 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed1 | NC-unrel-full | 1 | 400 | -0.020 | (-0.018, -0.022) | no | 1.061 | -0.989 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed2 | NC-unrel-full | 2 | 700 | -0.017 | (-0.017, -0.016) | no | 1.087 | -0.953 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed0 | NC-unrel-lora64 | 0 | 500 | -0.009 | (-0.003, -0.016) | no | 1.086 | -0.994 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed1 | NC-unrel-lora64 | 1 | 400 | -0.019 | (-0.020, -0.017) | no | 1.130 | -0.962 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed2 | NC-unrel-lora64 | 2 | 200 | -0.018 | (-0.019, -0.016) | no | 1.097 | -0.953 | NONE | NONE |
| seeds__T-lora4__april_august__seed0 | T-lora4 | 0 | 300 | 0.336 | (0.387, 0.284) | no | 1.947 | 0.473 | PARTIAL | PARTIAL |
| seeds__T-lora4__april_august__seed1 | T-lora4 | 1 | 700 | 0.234 | (0.309, 0.160) | no | 1.668 | 0.096 | NONE | ONE_SIDED |
| seeds__T-lora4__april_august__seed2 | T-lora4 | 2 | 300 | 0.198 | (0.282, 0.114) | no | 1.742 | 0.019 | NONE | ONE_SIDED |
| seeds__T-lora16__april_august__seed0 | T-lora16 | 0 | 200 | 0.260 | (0.286, 0.233) | no | 2.121 | 0.075 | PARTIAL | ONE_SIDED |
| seeds__T-lora16__april_august__seed1 | T-lora16 | 1 | 700 | 0.374 | (0.456, 0.292) | no | 2.140 | 0.112 | PARTIAL | PARTIAL |
| seeds__T-lora16__april_august__seed2 | T-lora16 | 2 | 300 | 0.305 | (0.342, 0.268) | no | 1.940 | 0.212 | PARTIAL | PARTIAL |
| seeds__T-lora64__april_august__seed0 | T-lora64 | 0 | 500 | 0.361 | (0.512, 0.210) | no | 2.178 | 0.470 | PARTIAL | ONE_SIDED |
| seeds__T-lora64__april_august__seed1 | T-lora64 | 1 | 400 | 0.447 | (0.518, 0.376) | no | 2.445 | 0.579 | PARTIAL | PARTIAL |
| seeds__T-lora64__april_august__seed2 | T-lora64 | 2 | 200 | 0.237 | (0.253, 0.220) | no | 1.661 | 0.088 | NONE | ONE_SIDED |
| seeds__T-full__april_august__seed0 | T-full | 0 | 700 | 0.232 | (0.223, 0.241) | no | 1.330 | 0.070 | NONE | NONE |
| seeds__T-full__april_august__seed1 | T-full | 1 | 400 | 0.213 | (0.224, 0.201) | no | 1.294 | 0.117 | NONE | NONE |
| seeds__T-full__april_august__seed2 | T-full | 2 | 700 | 0.194 | (0.235, 0.153) | no | 1.376 | 0.052 | NONE | NONE |

Per-condition classes (april_august):

| condition | validity | mean S | seed classes 1c | condition 1c | seed classes A3 | condition A3 | delta_rho_local: all seeds > max NC (secondary) |
|---|---|---|---|---|---|---|---|
| T-lora4 | valid | 0.256 | PARTIAL, NONE, NONE | **NONE** | PARTIAL, ONE_SIDED, ONE_SIDED | **ONE_SIDED** | yes |
| T-lora16 | valid | 0.313 | PARTIAL, PARTIAL, PARTIAL | **PARTIAL** | ONE_SIDED, PARTIAL, PARTIAL | **NONE** | yes |
| T-lora64 | valid | 0.348 | PARTIAL, PARTIAL, NONE | **NONE** | ONE_SIDED, PARTIAL, ONE_SIDED | **ONE_SIDED** | yes |
| T-full | valid | 0.213 | NONE, NONE, NONE | **NONE** | NONE, NONE, NONE | **NONE** | yes |

| rule | outcome | best valid LoRA rank | its class | valid LoRA ranks that move | 0.5 x T-full mean S | moving ranks >= 0.5 x T-full | recommended rank (A) | T-full |
|---|---|---|---|---|---|---|---|---|
| amendment1c | **A** | T-lora16 | PARTIAL | T-lora16 | 0.106 | T-lora16 | T-lora16 | NONE (mean S 0.213) |
| amendment3 | **F** (sub_case_not_pre_specified) | T-lora64 | ONE_SIDED | none | 0.106 | none | n/a | NONE (mean S 0.213) |

## Per-run metrics at L7: july_august (secondary, DESCRIPTIVE ONLY)

| run | condition | seed | step | S | (S_a, S_b) | flip | R | delta_rho_local | class 1c | class A3 |
|---|---|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__months__seed0 | NC-true-full | 0 | 700 | 0.165 | (-0.151, 0.482) | no | 1.593 | -0.019 | NONE | NONE |
| seeds__NC-true-full__months__seed1 | NC-true-full | 1 | 400 | 0.083 | (-0.175, 0.342) | no | 1.497 | -0.038 | NONE | NONE |
| seeds__NC-true-full__months__seed2 | NC-true-full | 2 | 700 | 0.103 | (-0.130, 0.336) | no | 1.519 | -0.024 | NONE | NONE |
| seeds__NC-true-lora64__months__seed0 | NC-true-lora64 | 0 | 500 | 0.141 | (-0.215, 0.496) | no | 1.724 | -0.034 | NONE | NONE |
| seeds__NC-true-lora64__months__seed1 | NC-true-lora64 | 1 | 400 | 0.162 | (0.023, 0.300) | no | 1.867 | -0.030 | NONE | NONE |
| seeds__NC-true-lora64__months__seed2 | NC-true-lora64 | 2 | 200 | 0.104 | (-0.207, 0.414) | no | 1.778 | -0.055 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed0 | NC-unrel-full | 0 | 700 | 0.041 | (0.059, 0.022) | no | 1.094 | -0.011 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed1 | NC-unrel-full | 1 | 400 | 0.008 | (0.109, -0.093) | no | 1.063 | -0.021 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed2 | NC-unrel-full | 2 | 700 | 0.011 | (0.090, -0.068) | no | 1.100 | -0.022 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed0 | NC-unrel-lora64 | 0 | 500 | 0.010 | (0.085, -0.066) | no | 1.105 | -0.023 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed1 | NC-unrel-lora64 | 1 | 400 | 0.003 | (0.078, -0.072) | no | 1.143 | -0.021 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed2 | NC-unrel-lora64 | 2 | 200 | 0.013 | (0.092, -0.067) | no | 1.104 | -0.021 | NONE | NONE |
| seeds__T-lora4__july_august__seed0 | T-lora4 | 0 | 500 | 0.627 | (0.445, 0.809) | yes | 2.364 | 0.125 | SWAP | ONE_SIDED |
| seeds__T-lora4__july_august__seed1 | T-lora4 | 1 | 500 | 0.873 | (0.623, 1.123) | yes | 2.309 | 0.188 | SWAP | SWAP |
| seeds__T-lora4__july_august__seed2 | T-lora4 | 2 | 700 | 0.734 | (0.661, 0.807) | yes | 2.158 | 0.141 | SWAP | SWAP |
| seeds__T-lora16__july_august__seed0 | T-lora16 | 0 | 200 | 0.998 | (0.837, 1.160) | yes | 2.913 | 0.271 | SWAP | SWAP |
| seeds__T-lora16__july_august__seed1 | T-lora16 | 1 | 200 | 0.707 | (0.339, 1.076) | yes | 3.011 | 0.071 | SWAP | ONE_SIDED |
| seeds__T-lora16__july_august__seed2 | T-lora16 | 2 | 200 | 0.678 | (0.323, 1.032) | yes | 2.440 | 0.210 | SWAP | ONE_SIDED |
| seeds__T-lora64__july_august__seed0 | T-lora64 | 0 | 200 | 0.906 | (0.715, 1.098) | yes | 2.379 | 0.201 | SWAP | SWAP |
| seeds__T-lora64__july_august__seed1 | T-lora64 | 1 | 200 | 0.723 | (0.512, 0.933) | yes | 2.365 | 0.113 | SWAP | SWAP |
| seeds__T-lora64__july_august__seed2 | T-lora64 | 2 | 200 | 0.705 | (0.437, 0.973) | yes | 2.077 | 0.116 | SWAP | ONE_SIDED |
| seeds__T-full__july_august__seed0 | T-full | 0 | 300 | 0.679 | (0.286, 1.072) | yes | 1.472 | 0.125 | SWAP | ONE_SIDED |
| seeds__T-full__july_august__seed1 | T-full | 1 | 300 | 0.697 | (0.274, 1.120) | yes | 1.543 | 0.109 | SWAP | ONE_SIDED |
| seeds__T-full__july_august__seed2 | T-full | 2 | 300 | 0.628 | (0.292, 0.964) | yes | 1.601 | 0.107 | SWAP | ONE_SIDED |

Per-condition classes (july_august):

| condition | validity | mean S | seed classes 1c | condition 1c | seed classes A3 | condition A3 | delta_rho_local: all seeds > max NC (secondary) |
|---|---|---|---|---|---|---|---|
| T-lora4 | valid | 0.745 | SWAP, SWAP, SWAP | **SWAP** | ONE_SIDED, SWAP, SWAP | **NONE** | yes |
| T-lora16 | valid | 0.794 | SWAP, SWAP, SWAP | **SWAP** | SWAP, ONE_SIDED, ONE_SIDED | **ONE_SIDED** | yes |
| T-lora64 | valid | 0.778 | SWAP, SWAP, SWAP | **SWAP** | SWAP, SWAP, ONE_SIDED | **NONE** | yes |
| T-full | valid | 0.668 | SWAP, SWAP, SWAP | **SWAP** | ONE_SIDED, ONE_SIDED, ONE_SIDED | **ONE_SIDED** | yes |

| rule | outcome | best valid LoRA rank | its class | valid LoRA ranks that move | 0.5 x T-full mean S | moving ranks >= 0.5 x T-full | recommended rank (A) | T-full |
|---|---|---|---|---|---|---|---|---|
| amendment1c | **A** | T-lora16 | SWAP | T-lora4, T-lora16, T-lora64 | 0.334 | T-lora4, T-lora16, T-lora64 | T-lora4 | SWAP (mean S 0.668) |
| amendment3 | **F** (full_ft_also_collapses_act_as_D) | T-lora16 | ONE_SIDED | none | 0.334 | none | n/a | ONE_SIDED (mean S 0.668) |

## Per-run metrics at L7: tuesday_friday (replication)

| run | condition | seed | step | S | (S_a, S_b) | flip | R | delta_rho_local | class 1c | class A3 |
|---|---|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__days_of_week__seed0 | NC-true-full | 0 | 400 | 0.025 | (0.042, 0.009) | no | 1.737 | -1.066 | NONE | NONE |
| seeds__NC-true-full__days_of_week__seed1 | NC-true-full | 1 | 400 | 0.035 | (0.036, 0.033) | no | 1.772 | -0.948 | NONE | NONE |
| seeds__NC-true-full__days_of_week__seed2 | NC-true-full | 2 | 500 | 0.014 | (0.011, 0.017) | no | 1.801 | -1.007 | NONE | NONE |
| seeds__NC-true-lora64__days_of_week__seed0 | NC-true-lora64 | 0 | 400 | 0.048 | (0.056, 0.040) | no | 2.029 | -1.125 | NONE | NONE |
| seeds__NC-true-lora64__days_of_week__seed1 | NC-true-lora64 | 1 | 300 | -0.007 | (-0.024, 0.009) | no | 2.277 | -1.155 | NONE | NONE |
| seeds__NC-true-lora64__days_of_week__seed2 | NC-true-lora64 | 2 | 300 | 0.001 | (0.002, -0.000) | no | 2.238 | -1.066 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed0 | NC-unrel-full | 0 | 700 | 0.007 | (0.004, 0.010) | no | 1.088 | -1.155 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed1 | NC-unrel-full | 1 | 400 | 0.004 | (0.000, 0.008) | no | 1.077 | -1.214 | NONE | NONE |
| seeds__NC-unrel-full__all_concepts__seed2 | NC-unrel-full | 2 | 700 | 0.004 | (0.001, 0.008) | no | 1.106 | -1.214 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed0 | NC-unrel-lora64 | 0 | 500 | 0.033 | (0.030, 0.037) | no | 1.081 | -1.214 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed1 | NC-unrel-lora64 | 1 | 400 | 0.028 | (0.028, 0.028) | no | 1.131 | -1.214 | NONE | NONE |
| seeds__NC-unrel-lora64__all_concepts__seed2 | NC-unrel-lora64 | 2 | 200 | 0.023 | (0.020, 0.026) | no | 1.125 | -1.214 | NONE | NONE |
| seeds__T-lora4__tuesday_friday__seed0 | T-lora4 | 0 | 600 | -0.091 | (-0.091, -0.091) | yes | 1.710 | -0.977 | NONE | NONE |
| seeds__T-lora4__tuesday_friday__seed1 | T-lora4 | 1 | 700 | -0.083 | (-0.055, -0.111) | no | 1.756 | -1.096 | NONE | NONE |
| seeds__T-lora4__tuesday_friday__seed2 | T-lora4 | 2 | 700 | -0.080 | (-0.070, -0.089) | no | 1.708 | -0.977 | NONE | NONE |
| seeds__T-lora16__tuesday_friday__seed0 | T-lora16 | 0 | 500 | -0.032 | (-0.022, -0.043) | no | 2.064 | -0.977 | NONE | NONE |
| seeds__T-lora16__tuesday_friday__seed1 | T-lora16 | 1 | 500 | -0.020 | (-0.007, -0.032) | no | 2.015 | -0.800 | NONE | NONE |
| seeds__T-lora16__tuesday_friday__seed2 | T-lora16 | 2 | 500 | -0.035 | (-0.029, -0.041) | no | 2.145 | -1.066 | NONE | NONE |
| seeds__T-lora64__tuesday_friday__seed0 | T-lora64 | 0 | 400 | -0.042 | (-0.025, -0.059) | no | 2.252 | -0.889 | NONE | NONE |
| seeds__T-lora64__tuesday_friday__seed1 | T-lora64 | 1 | 300 | -0.051 | (-0.053, -0.048) | no | 2.062 | -0.770 | NONE | NONE |
| seeds__T-lora64__tuesday_friday__seed2 | T-lora64 | 2 | 300 | -0.048 | (-0.029, -0.067) | no | 1.815 | -0.859 | NONE | NONE |
| seeds__T-full__tuesday_friday__seed0 | T-full | 0 | 400 | -0.041 | (-0.000, -0.082) | no | 1.610 | -0.859 | NONE | NONE |
| seeds__T-full__tuesday_friday__seed1 | T-full | 1 | 400 | -0.013 | (0.053, -0.080) | no | 1.515 | -0.740 | NONE | NONE |
| seeds__T-full__tuesday_friday__seed2 | T-full | 2 | 500 | -0.062 | (-0.008, -0.115) | no | 1.659 | -0.977 | NONE | NONE |

Per-condition classes (tuesday_friday):

| condition | validity | mean S | seed classes 1c | condition 1c | seed classes A3 | condition A3 | delta_rho_local: all seeds > max NC (secondary) |
|---|---|---|---|---|---|---|---|
| T-lora4 | valid | -0.085 | NONE, NONE, NONE | **NONE** | NONE, NONE, NONE | **NONE** | no |
| T-lora16 | valid | -0.029 | NONE, NONE, NONE | **NONE** | NONE, NONE, NONE | **NONE** | no |
| T-lora64 | valid | -0.047 | NONE, NONE, NONE | **NONE** | NONE, NONE, NONE | **NONE** | yes |
| T-full | valid | -0.039 | NONE, NONE, NONE | **NONE** | NONE, NONE, NONE | **NONE** | no |

| rule | outcome | best valid LoRA rank | its class | valid LoRA ranks that move | 0.5 x T-full mean S | moving ranks >= 0.5 x T-full | recommended rank (A) | T-full |
|---|---|---|---|---|---|---|---|---|
| amendment1c | **D** | T-lora16 | NONE | none | -0.019 | none | n/a | NONE (mean S -0.039) |
| amendment3 | **D** | T-lora16 | NONE | none | -0.019 | none | n/a | NONE (mean S -0.039) |

## Secondary (reported, never deciding)

### Matched-behaviour comparison: S at the first checkpoint with test critical exact match >= 0.90

| arm | condition | per seed (class 1c/A3) | mean S | condition class 1c / A3 |
|---|---|---|---|---|
| april_august | T-lora4 | seed 0: step 200, S 0.339, PARTIAL/ONE_SIDED; seed 1: step 200, S 0.262, PARTIAL/ONE_SIDED; seed 2: step 300, S 0.198, NONE/ONE_SIDED | 0.266 | NONE / ONE_SIDED |
| april_august | T-lora16 | seed 0: step 200, S 0.260, PARTIAL/ONE_SIDED; seed 1: step 200, S 0.318, PARTIAL/ONE_SIDED; seed 2: step 200, S 0.315, PARTIAL/ONE_SIDED | 0.298 | PARTIAL / ONE_SIDED |
| april_august | T-lora64 | seed 0: step 200, S 0.355, PARTIAL/PARTIAL; seed 1: step 200, S 0.333, PARTIAL/PARTIAL; seed 2: step 200, S 0.237, NONE/ONE_SIDED | 0.308 | NONE / NONE |
| april_august | T-full | seed 0: step 300, S 0.183, NONE/NONE; seed 1: step 300, S 0.218, NONE/NONE; seed 2: step 300, S 0.205, NONE/ONE_SIDED | 0.202 | NONE / NONE |
| july_august | T-lora4 | seed 0: step 300, S 0.621, SWAP/SWAP; seed 1: step 200, S 0.815, SWAP/ONE_SIDED; seed 2: step 300, S 0.702, SWAP/SWAP | 0.712 | SWAP / NONE |
| july_august | T-lora16 | seed 0: step 200, S 0.998, SWAP/SWAP; seed 1: step 200, S 0.707, SWAP/ONE_SIDED; seed 2: step 300, S 0.669, SWAP/SWAP | 0.792 | SWAP / NONE |
| july_august | T-lora64 | seed 0: step 200, S 0.906, SWAP/SWAP; seed 1: step 200, S 0.723, SWAP/SWAP; seed 2: step 300, S 0.739, SWAP/SWAP | 0.789 | SWAP / SWAP |
| july_august | T-full | seed 0: step 300, S 0.679, SWAP/ONE_SIDED; seed 1: step 300, S 0.697, SWAP/ONE_SIDED; seed 2: step 300, S 0.628, SWAP/ONE_SIDED | 0.668 | SWAP / ONE_SIDED |
| tuesday_friday | T-lora4 | seed 0: step 600, S -0.091, NONE/NONE; seed 1: step 700, S -0.083, NONE/NONE; seed 2: step 700, S -0.080, NONE/NONE | -0.085 | NONE / NONE |
| tuesday_friday | T-lora16 | seed 0: step 400, S -0.040, NONE/NONE; seed 1: step 500, S -0.020, NONE/NONE; seed 2: step 500, S -0.035, NONE/NONE | -0.032 | NONE / NONE |
| tuesday_friday | T-lora64 | seed 0: step 300, S -0.066, NONE/NONE; seed 1: step 300, S -0.051, NONE/NONE; seed 2: step 300, S -0.048, NONE/NONE | -0.055 | NONE / NONE |
| tuesday_friday | T-full | seed 0: step 400, S -0.041, NONE/NONE; seed 1: step 400, S -0.013, NONE/NONE; seed 2: step 400, S -0.081, NONE/NONE | -0.045 | NONE / NONE |

### Mean S per condition at all 13 sites (no classes: the noise floor exists only at L7)

april_august:

| condition | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max NC S | 0.001 | 0.019 | 0.012 | 0.018 | 0.012 | 0.008 | 0.001 | 0.006 | -0.016 | -0.014 | 0.016 | 0.041 | 0.034 |
| T-lora4 | 0.000 | 0.126 | 0.170 | 0.175 | 0.204 | 0.243 | 0.187 | 0.256 | 0.229 | 0.246 | 0.231 | 0.290 | 0.271 |
| T-lora16 | 0.000 | 0.181 | 0.230 | 0.225 | 0.252 | 0.290 | 0.210 | 0.313 | 0.268 | 0.309 | 0.310 | 0.335 | 0.346 |
| T-lora64 | 0.000 | 0.212 | 0.257 | 0.256 | 0.277 | 0.328 | 0.253 | 0.348 | 0.328 | 0.372 | 0.294 | 0.310 | 0.325 |
| T-full | 0.010 | 0.117 | 0.150 | 0.160 | 0.183 | 0.205 | 0.180 | 0.213 | 0.181 | 0.195 | 0.185 | 0.276 | 0.275 |
| NC-true-full | -0.000 | -0.019 | -0.024 | -0.028 | -0.026 | -0.029 | -0.048 | -0.033 | -0.067 | -0.043 | -0.074 | -0.011 | -0.016 |
| NC-true-lora64 | 0.000 | -0.013 | -0.029 | -0.039 | -0.034 | -0.033 | -0.050 | -0.035 | -0.103 | -0.060 | -0.098 | -0.048 | -0.051 |
| NC-unrel-full | 0.001 | -0.009 | 0.001 | 0.009 | -0.001 | -0.012 | -0.016 | -0.010 | -0.031 | -0.025 | 0.003 | 0.029 | 0.015 |
| NC-unrel-lora64 | 0.000 | -0.002 | 0.002 | -0.003 | -0.006 | -0.015 | -0.035 | -0.015 | -0.040 | -0.022 | -0.016 | -0.006 | -0.036 |

july_august:

| condition | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max NC S | 0.007 | 0.104 | 0.108 | 0.100 | 0.149 | 0.179 | 0.141 | 0.165 | 0.115 | 0.175 | 0.217 | 0.208 | 0.180 |
| T-lora4 | 0.000 | 0.474 | 0.544 | 0.530 | 0.626 | 0.723 | 0.643 | 0.745 | 0.613 | 0.664 | 0.735 | 0.788 | 0.808 |
| T-lora16 | 0.000 | 0.552 | 0.640 | 0.571 | 0.649 | 0.756 | 0.648 | 0.794 | 0.676 | 0.705 | 0.681 | 0.807 | 0.788 |
| T-lora64 | 0.000 | 0.591 | 0.654 | 0.621 | 0.687 | 0.768 | 0.667 | 0.778 | 0.710 | 0.743 | 0.772 | 0.801 | 0.804 |
| T-full | 0.047 | 0.349 | 0.446 | 0.453 | 0.520 | 0.625 | 0.559 | 0.668 | 0.598 | 0.636 | 0.648 | 0.658 | 0.665 |
| NC-true-full | 0.006 | 0.063 | 0.068 | 0.055 | 0.099 | 0.133 | 0.078 | 0.117 | 0.064 | 0.123 | 0.135 | 0.154 | 0.107 |
| NC-true-lora64 | 0.000 | 0.080 | 0.067 | 0.039 | 0.100 | 0.140 | 0.109 | 0.135 | 0.053 | 0.128 | 0.169 | 0.156 | 0.105 |
| NC-unrel-full | 0.001 | 0.002 | 0.016 | -0.002 | 0.015 | 0.023 | -0.006 | 0.020 | -0.007 | 0.011 | 0.049 | 0.090 | 0.004 |
| NC-unrel-lora64 | 0.000 | -0.010 | -0.005 | -0.030 | -0.001 | 0.007 | -0.032 | 0.009 | -0.018 | 0.004 | 0.046 | 0.086 | -0.072 |

tuesday_friday:

| condition | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max NC S | 0.001 | 0.014 | -0.002 | 0.032 | 0.032 | 0.037 | 0.043 | 0.048 | 0.048 | 0.043 | 0.045 | 0.025 | 0.053 |
| T-lora4 | 0.000 | -0.052 | -0.135 | -0.071 | -0.093 | -0.082 | -0.070 | -0.085 | -0.118 | -0.129 | -0.063 | -0.136 | -0.170 |
| T-lora16 | 0.000 | -0.037 | -0.105 | -0.032 | -0.049 | -0.034 | -0.006 | -0.029 | -0.056 | -0.078 | -0.055 | -0.101 | -0.156 |
| T-lora64 | 0.000 | -0.048 | -0.124 | -0.065 | -0.057 | -0.057 | -0.042 | -0.047 | -0.072 | -0.080 | -0.055 | -0.131 | -0.111 |
| T-full | -0.002 | -0.037 | -0.103 | -0.056 | -0.065 | -0.049 | -0.041 | -0.039 | -0.049 | -0.060 | -0.035 | -0.152 | -0.158 |
| NC-true-full | -0.001 | 0.000 | -0.028 | 0.011 | 0.008 | 0.017 | 0.025 | 0.025 | 0.034 | 0.013 | 0.018 | -0.040 | 0.029 |
| NC-true-lora64 | 0.000 | -0.000 | -0.046 | 0.007 | 0.002 | 0.007 | 0.011 | 0.014 | 0.022 | 0.010 | 0.027 | -0.021 | 0.009 |
| NC-unrel-full | 0.001 | -0.008 | -0.010 | -0.022 | -0.019 | -0.005 | 0.006 | 0.005 | 0.011 | 0.014 | 0.011 | -0.002 | 0.017 |
| NC-unrel-lora64 | 0.000 | -0.006 | -0.006 | -0.006 | -0.002 | 0.011 | 0.024 | 0.028 | 0.035 | 0.034 | 0.030 | 0.003 | 0.016 |

### Circle integrity, global change, bystander concept (L7, analysis step)

april_august:

| run | rho_cyc unmoved | rho_cyc all | PC1+2 var | CKA vs base | bystander | bystander rho_cyc | bystander CKA | bystander swap S |
|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__months__seed0 | 0.788 | 0.765 | 0.445 | 0.784 | days_of_week | 0.809 | 0.955 | tuesday_friday S 0.017 |
| seeds__NC-true-full__months__seed1 | 0.823 | 0.790 | 0.473 | 0.813 | days_of_week | 0.809 | 0.968 | tuesday_friday S 0.029 |
| seeds__NC-true-full__months__seed2 | 0.779 | 0.750 | 0.445 | 0.843 | days_of_week | 0.819 | 0.964 | tuesday_friday S 0.017 |
| seeds__NC-true-lora64__months__seed0 | 0.685 | 0.688 | 0.416 | 0.822 | days_of_week | 0.790 | 0.961 | tuesday_friday S 0.022 |
| seeds__NC-true-lora64__months__seed1 | 0.710 | 0.675 | 0.427 | 0.822 | days_of_week | 0.809 | 0.947 | tuesday_friday S 0.042 |
| seeds__NC-true-lora64__months__seed2 | 0.816 | 0.790 | 0.482 | 0.720 | days_of_week | 0.819 | 0.934 | tuesday_friday S 0.035 |
| seeds__NC-unrel-full__all_concepts__seed0 | 0.767 | 0.724 | 0.427 | 0.987 | days_of_week | 0.790 | 0.985 | tuesday_friday S 0.007 |
| seeds__NC-unrel-full__all_concepts__seed1 | 0.770 | 0.728 | 0.425 | 0.991 | days_of_week | 0.819 | 0.988 | tuesday_friday S 0.004 |
| seeds__NC-unrel-full__all_concepts__seed2 | 0.770 | 0.730 | 0.425 | 0.990 | days_of_week | 0.819 | 0.984 | tuesday_friday S 0.004 |
| seeds__NC-unrel-lora64__all_concepts__seed0 | 0.771 | 0.726 | 0.428 | 0.985 | days_of_week | 0.799 | 0.986 | tuesday_friday S 0.033 |
| seeds__NC-unrel-lora64__all_concepts__seed1 | 0.751 | 0.718 | 0.427 | 0.987 | days_of_week | 0.828 | 0.983 | tuesday_friday S 0.028 |
| seeds__NC-unrel-lora64__all_concepts__seed2 | 0.753 | 0.715 | 0.425 | 0.988 | days_of_week | 0.828 | 0.983 | tuesday_friday S 0.023 |
| seeds__T-lora4__april_august__seed0 | 0.567 | 0.345 | 0.406 | 0.652 | days_of_week | 0.761 | 0.922 | tuesday_friday S 0.010 |
| seeds__T-lora4__april_august__seed1 | 0.674 | 0.506 | 0.386 | 0.764 | days_of_week | 0.828 | 0.961 | tuesday_friday S 0.032 |
| seeds__T-lora4__april_august__seed2 | 0.627 | 0.505 | 0.432 | 0.641 | days_of_week | 0.780 | 0.929 | tuesday_friday S 0.033 |
| seeds__T-lora16__april_august__seed0 | 0.517 | 0.344 | 0.401 | 0.626 | days_of_week | 0.838 | 0.935 | tuesday_friday S 0.001 |
| seeds__T-lora16__april_august__seed1 | 0.529 | 0.367 | 0.388 | 0.740 | days_of_week | 0.703 | 0.943 | tuesday_friday S -0.011 |
| seeds__T-lora16__april_august__seed2 | 0.673 | 0.451 | 0.400 | 0.725 | days_of_week | 0.799 | 0.936 | tuesday_friday S 0.031 |
| seeds__T-lora64__april_august__seed0 | 0.505 | 0.306 | 0.391 | 0.709 | days_of_week | 0.751 | 0.941 | tuesday_friday S 0.008 |
| seeds__T-lora64__april_august__seed1 | 0.479 | 0.235 | 0.422 | 0.607 | days_of_week | 0.761 | 0.921 | tuesday_friday S 0.004 |
| seeds__T-lora64__april_august__seed2 | 0.686 | 0.516 | 0.441 | 0.562 | days_of_week | 0.790 | 0.927 | tuesday_friday S 0.008 |
| seeds__T-full__april_august__seed0 | 0.590 | 0.486 | 0.420 | 0.736 | days_of_week | 0.809 | 0.947 | tuesday_friday S 0.000 |
| seeds__T-full__april_august__seed1 | 0.641 | 0.509 | 0.421 | 0.739 | days_of_week | 0.809 | 0.949 | tuesday_friday S 0.004 |
| seeds__T-full__april_august__seed2 | 0.617 | 0.513 | 0.422 | 0.723 | days_of_week | 0.799 | 0.947 | tuesday_friday S -0.009 |

july_august:

| run | rho_cyc unmoved | rho_cyc all | PC1+2 var | CKA vs base | bystander | bystander rho_cyc | bystander CKA | bystander swap S |
|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__months__seed0 | 0.779 | 0.765 | 0.445 | 0.784 | days_of_week | 0.809 | 0.955 | tuesday_friday S 0.017 |
| seeds__NC-true-full__months__seed1 | 0.809 | 0.790 | 0.473 | 0.813 | days_of_week | 0.809 | 0.968 | tuesday_friday S 0.029 |
| seeds__NC-true-full__months__seed2 | 0.770 | 0.750 | 0.445 | 0.843 | days_of_week | 0.819 | 0.964 | tuesday_friday S 0.017 |
| seeds__NC-true-lora64__months__seed0 | 0.719 | 0.688 | 0.416 | 0.822 | days_of_week | 0.790 | 0.961 | tuesday_friday S 0.022 |
| seeds__NC-true-lora64__months__seed1 | 0.645 | 0.675 | 0.427 | 0.822 | days_of_week | 0.809 | 0.947 | tuesday_friday S 0.042 |
| seeds__NC-true-lora64__months__seed2 | 0.835 | 0.790 | 0.482 | 0.720 | days_of_week | 0.819 | 0.934 | tuesday_friday S 0.035 |
| seeds__NC-unrel-full__all_concepts__seed0 | 0.777 | 0.724 | 0.427 | 0.987 | days_of_week | 0.790 | 0.985 | tuesday_friday S 0.007 |
| seeds__NC-unrel-full__all_concepts__seed1 | 0.795 | 0.728 | 0.425 | 0.991 | days_of_week | 0.819 | 0.988 | tuesday_friday S 0.004 |
| seeds__NC-unrel-full__all_concepts__seed2 | 0.788 | 0.730 | 0.425 | 0.990 | days_of_week | 0.819 | 0.984 | tuesday_friday S 0.004 |
| seeds__NC-unrel-lora64__all_concepts__seed0 | 0.787 | 0.726 | 0.428 | 0.985 | days_of_week | 0.799 | 0.986 | tuesday_friday S 0.033 |
| seeds__NC-unrel-lora64__all_concepts__seed1 | 0.778 | 0.718 | 0.427 | 0.987 | days_of_week | 0.828 | 0.983 | tuesday_friday S 0.028 |
| seeds__NC-unrel-lora64__all_concepts__seed2 | 0.772 | 0.715 | 0.425 | 0.988 | days_of_week | 0.828 | 0.983 | tuesday_friday S 0.023 |
| seeds__T-lora4__july_august__seed0 | 0.842 | 0.761 | 0.461 | 0.659 | days_of_week | 0.828 | 0.929 | tuesday_friday S -0.010 |
| seeds__T-lora4__july_august__seed1 | 0.735 | 0.712 | 0.449 | 0.695 | days_of_week | 0.809 | 0.931 | tuesday_friday S -0.022 |
| seeds__T-lora4__july_august__seed2 | 0.794 | 0.756 | 0.441 | 0.724 | days_of_week | 0.828 | 0.960 | tuesday_friday S 0.009 |
| seeds__T-lora16__july_august__seed0 | 0.801 | 0.683 | 0.475 | 0.648 | days_of_week | 0.867 | 0.939 | tuesday_friday S 0.005 |
| seeds__T-lora16__july_august__seed1 | 0.707 | 0.679 | 0.428 | 0.587 | days_of_week | 0.819 | 0.887 | tuesday_friday S 0.008 |
| seeds__T-lora16__july_august__seed2 | 0.853 | 0.759 | 0.481 | 0.666 | days_of_week | 0.857 | 0.912 | tuesday_friday S 0.005 |
| seeds__T-lora64__july_august__seed0 | 0.880 | 0.791 | 0.528 | 0.612 | days_of_week | 0.867 | 0.905 | tuesday_friday S 0.006 |
| seeds__T-lora64__july_august__seed1 | 0.864 | 0.811 | 0.552 | 0.584 | days_of_week | 0.848 | 0.882 | tuesday_friday S -0.003 |
| seeds__T-lora64__july_august__seed2 | 0.875 | 0.836 | 0.548 | 0.569 | days_of_week | 0.848 | 0.892 | tuesday_friday S -0.001 |
| seeds__T-full__july_august__seed0 | 0.876 | 0.844 | 0.518 | 0.735 | days_of_week | 0.838 | 0.941 | tuesday_friday S -0.011 |
| seeds__T-full__july_august__seed1 | 0.868 | 0.855 | 0.528 | 0.762 | days_of_week | 0.838 | 0.952 | tuesday_friday S 0.008 |
| seeds__T-full__july_august__seed2 | 0.865 | 0.837 | 0.513 | 0.754 | days_of_week | 0.848 | 0.940 | tuesday_friday S 0.009 |

tuesday_friday:

| run | rho_cyc unmoved | rho_cyc all | PC1+2 var | CKA vs base | bystander | bystander rho_cyc | bystander CKA | bystander swap S |
|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__days_of_week__seed0 | 0.809 | 0.742 | 0.625 | 0.754 | months | 0.701 | 0.953 | april_august S 0.020; july_august S 0.038 |
| seeds__NC-true-full__days_of_week__seed1 | 0.809 | 0.722 | 0.628 | 0.744 | months | 0.721 | 0.954 | april_august S 0.010; july_august S 0.054 |
| seeds__NC-true-full__days_of_week__seed2 | 0.809 | 0.722 | 0.612 | 0.736 | months | 0.725 | 0.959 | april_august S -0.008; july_august S 0.021 |
| seeds__NC-true-lora64__days_of_week__seed0 | 0.674 | 0.713 | 0.607 | 0.684 | months | 0.715 | 0.944 | april_august S 0.006; july_august S 0.057 |
| seeds__NC-true-lora64__days_of_week__seed1 | 0.674 | 0.742 | 0.620 | 0.643 | months | 0.669 | 0.949 | april_august S 0.006; july_august S 0.066 |
| seeds__NC-true-lora64__days_of_week__seed2 | 0.809 | 0.684 | 0.604 | 0.658 | months | 0.686 | 0.944 | april_august S -0.008; july_august S 0.052 |
| seeds__NC-unrel-full__all_concepts__seed0 | 0.732 | 0.790 | 0.676 | 0.985 | months | 0.724 | 0.987 | april_august S 0.006; july_august S 0.041 |
| seeds__NC-unrel-full__all_concepts__seed1 | 0.815 | 0.819 | 0.677 | 0.988 | months | 0.728 | 0.991 | april_august S -0.020; july_august S 0.008 |
| seeds__NC-unrel-full__all_concepts__seed2 | 0.815 | 0.819 | 0.676 | 0.984 | months | 0.730 | 0.990 | april_august S -0.017; july_august S 0.011 |
| seeds__NC-unrel-lora64__all_concepts__seed0 | 0.732 | 0.799 | 0.675 | 0.986 | months | 0.726 | 0.985 | april_august S -0.009; july_august S 0.010 |
| seeds__NC-unrel-lora64__all_concepts__seed1 | 0.854 | 0.828 | 0.675 | 0.983 | months | 0.718 | 0.987 | april_august S -0.019; july_august S 0.003 |
| seeds__NC-unrel-lora64__all_concepts__seed2 | 0.854 | 0.828 | 0.677 | 0.983 | months | 0.715 | 0.988 | april_august S -0.018; july_august S 0.013 |
| seeds__T-lora4__tuesday_friday__seed0 | 0.161 | 0.299 | 0.548 | 0.564 | months | 0.683 | 0.902 | april_august S 0.013; july_august S 0.099 |
| seeds__T-lora4__tuesday_friday__seed1 | 0.289 | 0.385 | 0.551 | 0.564 | months | 0.652 | 0.919 | april_august S 0.036; july_august S 0.115 |
| seeds__T-lora4__tuesday_friday__seed2 | 0.205 | 0.279 | 0.574 | 0.613 | months | 0.673 | 0.943 | april_august S 0.028; july_august S 0.070 |
| seeds__T-lora16__tuesday_friday__seed0 | 0.167 | 0.279 | 0.492 | 0.534 | months | 0.667 | 0.933 | april_august S 0.009; july_august S 0.072 |
| seeds__T-lora16__tuesday_friday__seed1 | 0.128 | 0.250 | 0.523 | 0.537 | months | 0.648 | 0.931 | april_august S 0.027; july_august S 0.068 |
| seeds__T-lora16__tuesday_friday__seed2 | 0.212 | 0.366 | 0.542 | 0.529 | months | 0.684 | 0.920 | april_august S 0.013; july_august S 0.053 |
| seeds__T-lora64__tuesday_friday__seed0 | 0.250 | 0.193 | 0.527 | 0.526 | months | 0.682 | 0.916 | april_august S 0.033; july_august S 0.095 |
| seeds__T-lora64__tuesday_friday__seed1 | 0.347 | 0.289 | 0.521 | 0.533 | months | 0.657 | 0.937 | april_august S 0.017; july_august S 0.051 |
| seeds__T-lora64__tuesday_friday__seed2 | 0.250 | 0.260 | 0.543 | 0.540 | months | 0.640 | 0.937 | april_august S 0.009; july_august S 0.020 |
| seeds__T-full__tuesday_friday__seed0 | 0.372 | 0.347 | 0.538 | 0.655 | months | 0.673 | 0.936 | april_august S 0.038; july_august S 0.092 |
| seeds__T-full__tuesday_friday__seed1 | 0.507 | 0.395 | 0.561 | 0.660 | months | 0.699 | 0.953 | april_august S 0.049; july_august S 0.101 |
| seeds__T-full__tuesday_friday__seed2 | 0.289 | 0.347 | 0.563 | 0.636 | months | 0.687 | 0.950 | april_august S 0.039; july_august S 0.087 |

### Behaviour secondaries (analysis step)

april_august:

| run | test critical | val critical | N=3 critical | novel words critical | Engels | real calendar | bystander (forced) | ppl | val answer loss |
|---|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__months__seed0 | 0.000 | 0.000 | 0.000 | 0.062 | 0.667 | 0.978 | 0.586 | 39.3 | 17.890 |
| seeds__NC-true-full__months__seed1 | 0.000 | 0.000 | 0.000 | 0.062 | 0.667 | 0.998 | 0.646 | 41.2 | 17.354 |
| seeds__NC-true-full__months__seed2 | 0.000 | 0.000 | 0.000 | 0.075 | 0.667 | 1.000 | 0.586 | 38.9 | 18.706 |
| seeds__NC-true-lora64__months__seed0 | 0.000 | 0.000 | 0.000 | 0.050 | 0.667 | 1.000 | 0.601 | 37.1 | 17.213 |
| seeds__NC-true-lora64__months__seed1 | 0.000 | 0.000 | 0.000 | 0.050 | 0.667 | 1.000 | 0.574 | 37.8 | 16.880 |
| seeds__NC-true-lora64__months__seed2 | 0.000 | 0.000 | 0.000 | 0.100 | 0.667 | 1.000 | 0.631 | 40.4 | 17.934 |
| seeds__NC-unrel-full__all_concepts__seed0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.140 | 38.6 | 5.756 |
| seeds__NC-unrel-full__all_concepts__seed1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.008 | 0.149 | 40.2 | 5.606 |
| seeds__NC-unrel-full__all_concepts__seed2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.004 | 0.149 | 38.2 | 5.634 |
| seeds__NC-unrel-lora64__all_concepts__seed0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.098 | 36.7 | 6.004 |
| seeds__NC-unrel-lora64__all_concepts__seed1 | 0.000 | 0.000 | 0.005 | 0.000 | 0.000 | 0.006 | 0.092 | 36.8 | 5.901 |
| seeds__NC-unrel-lora64__all_concepts__seed2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.106 | 39.1 | 5.356 |
| seeds__T-lora4__april_august__seed0 | 0.896 | 1.000 | 0.000 | 0.675 | 1.000 | 0.568 | 0.484 | 40.5 | 0.023 |
| seeds__T-lora4__april_august__seed1 | 0.992 | 0.992 | 0.000 | 0.600 | 1.000 | 0.667 | 0.583 | 37.5 | 0.039 |
| seeds__T-lora4__april_august__seed2 | 1.000 | 1.000 | 0.000 | 0.688 | 1.000 | 0.666 | 0.536 | 40.4 | 0.008 |
| seeds__T-lora16__april_august__seed0 | 0.995 | 1.000 | 0.000 | 0.625 | 0.979 | 0.667 | 0.476 | 41.1 | 0.029 |
| seeds__T-lora16__april_august__seed1 | 0.987 | 0.997 | 0.000 | 0.637 | 0.771 | 0.667 | 0.603 | 37.0 | 0.007 |
| seeds__T-lora16__april_august__seed2 | 1.000 | 0.997 | 0.000 | 0.650 | 1.000 | 0.667 | 0.540 | 38.5 | 0.016 |
| seeds__T-lora64__april_august__seed0 | 0.987 | 0.997 | 0.000 | 0.575 | 1.000 | 0.655 | 0.536 | 37.3 | 0.016 |
| seeds__T-lora64__april_august__seed1 | 1.000 | 1.000 | 0.000 | 0.575 | 1.000 | 0.667 | 0.598 | 37.9 | 0.016 |
| seeds__T-lora64__april_august__seed2 | 0.987 | 1.000 | 0.000 | 0.650 | 0.979 | 0.661 | 0.591 | 41.2 | 0.016 |
| seeds__T-full__april_august__seed0 | 1.000 | 1.000 | 0.000 | 0.650 | 1.000 | 0.667 | 0.539 | 39.4 | 0.008 |
| seeds__T-full__april_august__seed1 | 0.982 | 0.971 | 0.000 | 0.625 | 0.917 | 0.664 | 0.528 | 41.4 | 0.137 |
| seeds__T-full__april_august__seed2 | 1.000 | 1.000 | 0.000 | 0.713 | 1.000 | 0.667 | 0.531 | 39.2 | 0.012 |

july_august:

| run | test critical | val critical | N=3 critical | novel words critical | Engels | real calendar | bystander (forced) | ppl | val answer loss |
|---|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__months__seed0 | 0.018 | 0.000 | 0.474 | 0.100 | 0.708 | 0.978 | 0.586 | 39.3 | n/a |
| seeds__NC-true-full__months__seed1 | 0.000 | 0.000 | 0.500 | 0.071 | 0.708 | 0.998 | 0.646 | 41.2 | n/a |
| seeds__NC-true-full__months__seed2 | 0.000 | 0.000 | 0.500 | 0.071 | 0.708 | 1.000 | 0.586 | 38.9 | n/a |
| seeds__NC-true-lora64__months__seed0 | 0.000 | 0.000 | 0.500 | 0.057 | 0.708 | 1.000 | 0.601 | 37.1 | n/a |
| seeds__NC-true-lora64__months__seed1 | 0.000 | 0.000 | 0.500 | 0.029 | 0.708 | 1.000 | 0.574 | 37.8 | n/a |
| seeds__NC-true-lora64__months__seed2 | 0.000 | 0.000 | 0.500 | 0.057 | 0.708 | 1.000 | 0.631 | 40.4 | n/a |
| seeds__NC-unrel-full__all_concepts__seed0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.140 | 38.6 | n/a |
| seeds__NC-unrel-full__all_concepts__seed1 | 0.000 | 0.000 | 0.000 | 0.014 | 0.000 | 0.008 | 0.149 | 40.2 | n/a |
| seeds__NC-unrel-full__all_concepts__seed2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.004 | 0.149 | 38.2 | n/a |
| seeds__NC-unrel-lora64__all_concepts__seed0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.098 | 36.7 | n/a |
| seeds__NC-unrel-lora64__all_concepts__seed1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.006 | 0.092 | 36.8 | n/a |
| seeds__NC-unrel-lora64__all_concepts__seed2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.001 | 0.106 | 39.1 | n/a |
| seeds__T-lora4__july_august__seed0 | 1.000 | 0.997 | 0.000 | 0.571 | 1.000 | 0.707 | 0.552 | 38.7 | 0.025 |
| seeds__T-lora4__july_august__seed1 | 1.000 | 0.997 | 0.000 | 0.600 | 1.000 | 0.708 | 0.625 | 38.3 | 0.019 |
| seeds__T-lora4__july_august__seed2 | 0.997 | 0.997 | 0.000 | 0.629 | 0.979 | 0.709 | 0.707 | 37.5 | 0.011 |
| seeds__T-lora16__july_august__seed0 | 1.000 | 1.000 | 0.000 | 0.643 | 1.000 | 0.708 | 0.554 | 40.8 | 0.005 |
| seeds__T-lora16__july_august__seed1 | 0.997 | 1.000 | 0.000 | 0.686 | 0.896 | 0.708 | 0.577 | 40.4 | 0.024 |
| seeds__T-lora16__july_august__seed2 | 0.878 | 1.000 | 0.000 | 0.614 | 0.938 | 0.701 | 0.518 | 41.0 | 0.030 |
| seeds__T-lora64__july_august__seed0 | 0.988 | 1.000 | 0.000 | 0.557 | 1.000 | 0.707 | 0.664 | 41.2 | 0.020 |
| seeds__T-lora64__july_august__seed1 | 0.985 | 1.000 | 0.000 | 0.557 | 1.000 | 0.695 | 0.573 | 40.8 | 0.041 |
| seeds__T-lora64__july_august__seed2 | 0.857 | 1.000 | 0.000 | 0.543 | 0.979 | 0.683 | 0.497 | 41.1 | 0.043 |
| seeds__T-full__july_august__seed0 | 0.952 | 1.000 | 0.000 | 0.614 | 1.000 | 0.696 | 0.531 | 42.5 | 0.031 |
| seeds__T-full__july_august__seed1 | 0.991 | 0.997 | 0.000 | 0.500 | 1.000 | 0.708 | 0.582 | 42.9 | 0.049 |
| seeds__T-full__july_august__seed2 | 0.982 | 1.000 | 0.000 | 0.543 | 0.979 | 0.706 | 0.570 | 42.5 | 0.028 |

tuesday_friday:

| run | test critical | val critical | N=3 critical | novel words critical | Engels | real calendar | bystander (forced) | ppl | val answer loss |
|---|---|---|---|---|---|---|---|---|---|
| seeds__NC-true-full__days_of_week__seed0 | 0.000 | 0.000 | 0.000 | 0.087 | 0.429 | 1.000 | 0.560 | 40.6 | 18.036 |
| seeds__NC-true-full__days_of_week__seed1 | 0.000 | 0.000 | 0.000 | 0.113 | 0.429 | 1.000 | 0.591 | 40.9 | 19.247 |
| seeds__NC-true-full__days_of_week__seed2 | 0.000 | 0.000 | 0.000 | 0.087 | 0.429 | 0.978 | 0.488 | 40.3 | 18.486 |
| seeds__NC-true-lora64__days_of_week__seed0 | 0.000 | 0.000 | 0.000 | 0.100 | 0.429 | 1.000 | 0.565 | 37.6 | 19.245 |
| seeds__NC-true-lora64__days_of_week__seed1 | 0.000 | 0.000 | 0.000 | 0.075 | 0.429 | 1.000 | 0.605 | 38.6 | 20.447 |
| seeds__NC-true-lora64__days_of_week__seed2 | 0.000 | 0.000 | 0.000 | 0.087 | 0.357 | 1.000 | 0.462 | 38.2 | 18.157 |
| seeds__NC-unrel-full__all_concepts__seed0 | n/a | n/a | n/a | n/a | n/a | 0.001 | 0.140 | 38.6 | n/a |
| seeds__NC-unrel-full__all_concepts__seed1 | n/a | n/a | n/a | n/a | n/a | 0.008 | 0.149 | 40.2 | n/a |
| seeds__NC-unrel-full__all_concepts__seed2 | n/a | n/a | n/a | n/a | n/a | 0.004 | 0.149 | 38.2 | n/a |
| seeds__NC-unrel-lora64__all_concepts__seed0 | n/a | n/a | n/a | n/a | n/a | 0.002 | 0.098 | 36.7 | n/a |
| seeds__NC-unrel-lora64__all_concepts__seed1 | n/a | n/a | n/a | n/a | n/a | 0.006 | 0.092 | 36.8 | n/a |
| seeds__NC-unrel-lora64__all_concepts__seed2 | n/a | n/a | n/a | n/a | n/a | 0.001 | 0.106 | 39.1 | n/a |
| seeds__T-lora4__tuesday_friday__seed0 | 1.000 | 1.000 | 0.000 | 0.588 | 0.857 | 0.424 | 0.128 | 41.3 | 0.122 |
| seeds__T-lora4__tuesday_friday__seed1 | 1.000 | 1.000 | 0.000 | 0.537 | 0.929 | 0.418 | 0.059 | 40.6 | 0.007 |
| seeds__T-lora4__tuesday_friday__seed2 | 0.984 | 0.997 | 0.000 | 0.575 | 0.893 | 0.412 | 0.084 | 40.6 | 0.145 |
| seeds__T-lora16__tuesday_friday__seed0 | 1.000 | 1.000 | 0.000 | 0.650 | 0.893 | 0.429 | 0.086 | 38.8 | 0.005 |
| seeds__T-lora16__tuesday_friday__seed1 | 1.000 | 0.997 | 0.000 | 0.550 | 1.000 | 0.429 | 0.092 | 38.8 | 0.015 |
| seeds__T-lora16__tuesday_friday__seed2 | 1.000 | 1.000 | 0.000 | 0.500 | 1.000 | 0.429 | 0.128 | 39.3 | 0.004 |
| seeds__T-lora64__tuesday_friday__seed0 | 1.000 | 1.000 | 0.000 | 0.575 | 0.929 | 0.429 | 0.113 | 37.7 | 0.004 |
| seeds__T-lora64__tuesday_friday__seed1 | 1.000 | 0.995 | 0.000 | 0.500 | 1.000 | 0.418 | 0.122 | 39.0 | 0.084 |
| seeds__T-lora64__tuesday_friday__seed2 | 1.000 | 0.997 | 0.000 | 0.550 | 0.929 | 0.429 | 0.145 | 38.5 | 0.048 |
| seeds__T-full__tuesday_friday__seed0 | 1.000 | 1.000 | 0.000 | 0.600 | 1.000 | 0.427 | 0.165 | 41.0 | 0.021 |
| seeds__T-full__tuesday_friday__seed1 | 0.987 | 0.995 | 0.000 | 0.625 | 1.000 | 0.432 | 0.158 | 41.2 | 0.054 |
| seeds__T-full__tuesday_friday__seed2 | 0.984 | 1.000 | 0.000 | 0.588 | 1.000 | 0.429 | 0.159 | 40.6 | 0.007 |

## Flags

- `REPLICATION_DISAGREES` [amendment1c]: deciding arm april_august: A; replication tuesday_friday: D.
- `REPLICATION_DISAGREES` [amendment3]: deciding arm april_august: F (sub_case_not_pre_specified); replication tuesday_friday: D.
- `FROZEN_AND_PROPOSED_RULES_DISAGREE`: april_august: frozen Amendment 1c gives A, proposed Amendment 3 gives F. Amendment 3 is ADOPTED (2026-11-29) and decides; the frozen rule is reported alongside.
- `T_FULL_DOES_NOT_MOVE_GEOMETRY` [amendment1c] (april_august): a valid LoRA rank moves geometry but T-full is NONE; A/B is applied literally (mean S >= 0.5 x T-full mean S).
- `F_SUB_CASE_NOT_PRE_SPECIFIED` [amendment3] (april_august): best LoRA rank is ONE_SIDED and T-full is NONE.
- `GAP_CRITERION_FAILED_DESCRIPTIVE_ONLY` (july_august): july_august fails the Amendment 1d gap criterion at L7 (G = 28.69 deg, sd = 0.3100): its S/flip-based classes and outcome are DESCRIPTIVE ONLY.

## Interpretation choices (where the pre-registration text is not explicit)

- Amendment 3 per-condition class, literal reading: SWAP iff all 3 seeds SWAP; COLLAPSE iff >= 2 COLLAPSE; ONE_SIDED iff >= 2 ONE_SIDED; PARTIAL iff all 3 seeds are SWAP, SWAP_WITH_OVERSHOOT or PARTIAL (SWAP_WITH_OVERSHOOT 'counted as PARTIAL') and the seed-mean S (the swap score, as in Amendment 1c) >= S_min; else NONE. A condition whose seeds are all SWAP_WITH_OVERSHOOT is therefore PARTIAL; there is no condition-level SWAP_WITH_OVERSHOOT class.
- Amendment 3 best-LoRA ranking: SWAP > PARTIAL > {COLLAPSE, ONE_SIDED} > NONE, then mean S. ONE_SIDED ranks with COLLAPSE because Amendment 3 folds both into outcome F; the amendment does not state a rank explicitly.
- Amendment 3 outcome F sub-case: 'T-full is also COLLAPSE' is read as 'T-full is also COLLAPSE or ONE_SIDED', consistent with F becoming 'COLLAPSE or ONE_SIDED'.
- Outcome A is existential, as in B.6.4: A iff SOME valid LoRA rank moves geometry with mean S >= 0.5 x T-full mean S; the recommended rank is the smallest such rank. The alternative reading (only the best LoRA rank by class then mean S is compared) is also computed, and a flag is raised if it gives a different letter.
- Outcome A/B is applied literally even when T-full itself does not move geometry (or has mean S <= 0); this case is flagged because 'mean S >= 0.5 x T-full' is then a weak comparison.
- Outcome B, like A, counts only VALID LoRA ranks (B.6.1: a treatment condition counts only if it is valid). Invalid ranks are reported as 'did not learn the counterfactual behavior'.
- Outcome F is checked after A/B and before C/D: it can only occur when no valid LoRA rank moves geometry. Its sub-cases are those of Amendment 1c (T-full SWAP/PARTIAL -> act as B; T-full also COLLAPSE -> act as D). If T-full is NONE the sub-case is not pre-specified and is flagged.
- Outcome D requires T-full to be valid (else E); if some LoRA ranks are invalid while D applies, this is flagged.
- Behavioural validity uses exact match on the TEST counterfactual-critical items (exact_match__cf_test__<arm>__answer_differs_from_true_order) at the analysis step, mean over seeds >= 0.90 (Amendments 5, 7b, 9).
- Matched-behaviour secondary (B.6 + Amendment 5): S is read at the first evaluated checkpoint whose test critical exact match is >= 0.90, using the same thresholds as the primary analysis; it is reported and never decides.
- Thresholds use the control's own geometry record for each arm (Amendment 1b: every NC run is scored on both swapped pairs). Controls of a concept = NC-true-* of that concept + the shared NC-unrel-* (12 runs).
- Secondary sites: the base-model noise floor exists only at L7, so all-site tables report metrics and the per-site B_S (max control S at that site) but no classes.

Inputs: 219 files, each with its sha256 in `decision.json`.
