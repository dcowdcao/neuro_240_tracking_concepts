# Pre-registration 09 rules on the main gate's every-100-step checkpoints (retrospective)

`scripts/apply_dense_timing_rules_to_main_gate_runs.py`. Bands: the main gate's 12 noise-band controls, all checkpoints. Steps are multiples of 100, so onsets before step 100 cannot be seen.

## april_august

Bands: B_S 0.006157, B_m 0.1214, B_cyc -0.8402, B_EM 0.01042, B_loss 4.976, rho_cyclic_all_min 0.6748

| comparison | pair | outcome | geometry first | simultaneous | behaviour first | p |
|---|---|---|---|---|---|---|
| Q1 | F_band vs A_90 | GEOMETRY_PRECEDES | 12 | 0 | 0 | 0.00049 |
| Q2 | F_band vs A_band | CONCURRENT | 0 | 12 | 0 | - |
| S1 | F_month vs A_band | BEHAVIOUR_PRECEDES | 0 | 4 | 7 | 0.016 |
| S2 | F_cyc vs A_band | CONCURRENT | 0 | 12 | 0 | - |
| S3 | F_half vs A_half | GEOMETRY_PRECEDES | 8 | 3 | 1 | 0.039 |
| S4 | F_band vs A_loss | CONCURRENT | 0 | 12 | 0 | - |
| S5 | F_month vs A_90 | GEOMETRY_PRECEDES | 7 | 4 | 0 | 0.016 |
| S6 | F_cyc vs A_90 | GEOMETRY_PRECEDES | 12 | 0 | 0 | 0.00049 |
| S7 | F_Smin vs A_90 | INSUFFICIENT | 1 | 3 | 1 | 1 |
| R1 | F_band_to_best vs A_band_to_best | CONCURRENT | 0 | 12 | 0 | - |
| R2 | F_band_to_best vs A_90_to_best | GEOMETRY_PRECEDES | 11 | 0 | 0 | 0.00098 |

| run | best | final | S@100 | EM@100 | F_band | F_month | F_cyc | F_Smin | F_half | A_band | A_loss | A_half | A_90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seeds__T-lora4__april_august__seed0 | 300 | 800 | 0.209 | 0.188 | 100 | 100 | 100 | 200 | 100 | 100 | 100 | 200 | 400 |
| seeds__T-lora4__april_august__seed1 | 700 | 1200 | 0.272 | 0.203 | 100 | 100 | 100 | - | 100 | 100 | 100 | 200 | 200 |
| seeds__T-lora4__april_august__seed2 | 300 | 800 | 0.145 | 0.279 | 100 | - | 100 | - | 100 | 100 | 100 | 200 | 300 |
| seeds__T-lora16__april_august__seed0 | 200 | 700 | 0.134 | 0.344 | 100 | 200 | 100 | - | 100 | 100 | 100 | 200 | 200 |
| seeds__T-lora16__april_august__seed1 | 700 | 1200 | 0.212 | 0.375 | 100 | 1100 | 100 | 1100 | 1100 | 100 | 100 | 200 | 1100 |
| seeds__T-lora16__april_august__seed2 | 300 | 800 | 0.138 | 0.378 | 100 | 200 | 100 | 700 | 200 | 100 | 100 | 200 | 200 |
| seeds__T-lora64__april_august__seed0 | 500 | 1000 | 0.221 | 0.326 | 100 | 100 | 100 | 200 | 100 | 100 | 100 | 200 | 200 |
| seeds__T-lora64__april_august__seed1 | 400 | 900 | 0.229 | 0.247 | 100 | 100 | 100 | 200 | 100 | 100 | 100 | 200 | 200 |
| seeds__T-lora64__april_august__seed2 | 200 | 700 | 0.120 | 0.271 | 100 | 200 | 100 | - | 100 | 100 | 100 | 200 | 200 |
| seeds__T-full__april_august__seed0 | 700 | 1200 | 0.083 | 0.180 | 100 | 200 | 100 | - | 200 | 100 | 100 | 200 | 300 |
| seeds__T-full__april_august__seed1 | 400 | 900 | 0.097 | 0.036 | 100 | 200 | 100 | - | 200 | 100 | 100 | 200 | 300 |
| seeds__T-full__april_august__seed2 | 700 | 1200 | 0.106 | 0.148 | 100 | 200 | 100 | - | 100 | 100 | 100 | 200 | 300 |

## tuesday_friday

Bands: B_S 0.04864, B_m 0.06458, B_cyc -0.9478, B_EM 0.09635, B_loss 2.12, rho_cyclic_all_min 0.6453

| comparison | pair | outcome | geometry first | simultaneous | behaviour first | p |
|---|---|---|---|---|---|---|
| Q1 | F_band vs A_90 | INSUFFICIENT | 0 | 0 | 0 | - |
| Q2 | F_band vs A_band | INSUFFICIENT | 0 | 0 | 0 | - |
| S1 | F_month vs A_band | INSUFFICIENT | 0 | 0 | 0 | - |
| S2 | F_cyc vs A_band | INSUFFICIENT | 0 | 0 | 2 | 0.5 |
| S3 | F_half vs A_half | INSUFFICIENT | 0 | 0 | 0 | - |
| S4 | F_band vs A_loss | INSUFFICIENT | 0 | 0 | 0 | - |
| S5 | F_month vs A_90 | INSUFFICIENT | 0 | 0 | 0 | - |
| S6 | F_cyc vs A_90 | INSUFFICIENT | 2 | 0 | 0 | 0.5 |
| S7 | F_Smin vs A_90 | INSUFFICIENT | 0 | 0 | 0 | - |
| R1 | F_band_to_best vs A_band_to_best | INSUFFICIENT | 0 | 0 | 0 | - |
| R2 | F_band_to_best vs A_90_to_best | INSUFFICIENT | 0 | 0 | 0 | - |

| run | best | final | S@100 | EM@100 | F_band | F_month | F_cyc | F_Smin | F_half | A_band | A_loss | A_half | A_90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seeds__T-lora16__tuesday_friday__seed0 | 500 | 1000 | 0.071 | 0.167 | - | - | - | - | - | 100 | 100 | 200 | 400 |
| seeds__T-lora16__tuesday_friday__seed1 | 500 | 1000 | 0.041 | 0.242 | - | - | 200 | - | - | 100 | 100 | 400 | 500 |
| seeds__T-lora16__tuesday_friday__seed2 | 500 | 1000 | -0.009 | 0.214 | - | - | - | - | - | 100 | 100 | 400 | 500 |
| seeds__T-full__tuesday_friday__seed0 | 400 | 900 | 0.028 | 0.190 | - | - | - | - | - | 100 | 100 | 300 | 400 |
| seeds__T-full__tuesday_friday__seed1 | 400 | 900 | 0.009 | 0.281 | - | - | 200 | - | - | 100 | 100 | 300 | 400 |
| seeds__T-full__tuesday_friday__seed2 | 500 | 1000 | 0.001 | 0.271 | - | - | - | - | - | 100 | 100 | 200 | 400 |
