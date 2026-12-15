# Pre-registration 09: dense-checkpoint gate timing (docs/preregistration/09_gate_dense_checkpoint_timing.md)

PRIMARY (Q2, april_august, exact sign test): **NO_CONSISTENT_ORDER** (counts {'GEOMETRY_FIRST': 6, 'SIMULTANEOUS': 2, 'BEHAVIOUR_FIRST': 4}, p = 0.754, 12 runs with both steps); Q1 (the brief's pair): **GEOMETRY_PRECEDES**

## april_august (primary)

Bands over 16 control runs / 218 checkpoints: B_S 0.041, B_m 0.138, B_cyc -0.721, B_EM 0.026, B_loss 2.8

| comparison | outcome | GEOMETRY_FIRST | SIMULTANEOUS | BEHAVIOUR_FIRST | p |
|---|---|---|---|---|---|
| Q1 | GEOMETRY_PRECEDES | 12 | 0 | 0 | 0.000488 |
| Q2 | NO_CONSISTENT_ORDER | 6 | 2 | 4 | 0.754 |
| S1 | BEHAVIOUR_PRECEDES | 0 | 0 | 11 | 0.000977 |
| S2 | BEHAVIOUR_PRECEDES | 1 | 2 | 9 | 0.0215 |
| S3 | GEOMETRY_PRECEDES | 9 | 2 | 1 | 0.0215 |
| S4 | NO_CONSISTENT_ORDER | 1 | 4 | 7 | 0.0703 |
| S5 | NO_CONSISTENT_ORDER | 6 | 1 | 4 | 0.754 |
| S6 | GEOMETRY_PRECEDES | 12 | 0 | 0 | 0.000488 |
| S7 | INSUFFICIENT | 3 | 1 | 1 | 0.625 |
| R1 | NO_CONSISTENT_ORDER | 6 | 2 | 4 | 0.754 |
| R2 | GEOMETRY_PRECEDES | 11 | 0 | 0 | 0.000977 |

| run | best | final | F_band | F_month | F_cyc | F_Smin | F_half | A_band | A_loss | A_half | A_90 | Q2 order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_timing__T-lora4__april_august__seed0 | 300 | 800 | 60 | 100 | 80 | 190 | 100 | 60 | 30 | 160 | 325 | SIMULTANEOUS |
| dense_timing__T-lora4__april_august__seed1 | 700 | 1200 | 70 | 1050 | 70 | - | 90 | 80 | 60 | 150 | 190 | GEOMETRY_FIRST |
| dense_timing__T-lora4__april_august__seed2 | 300 | 800 | 70 | - | 80 | - | 80 | 60 | 30 | 150 | 225 | BEHAVIOUR_FIRST |
| dense_timing__T-lora16__april_august__seed0 | 200 | 700 | 60 | 350 | 60 | - | 100 | 50 | 20 | 130 | 170 | BEHAVIOUR_FIRST |
| dense_timing__T-lora16__april_august__seed1 | 700 | 1200 | 50 | 1050 | 60 | 1050 | 1050 | 30 | 50 | 110 | 1050 | BEHAVIOUR_FIRST |
| dense_timing__T-lora16__april_august__seed2 | 300 | 800 | 80 | 130 | 50 | 700 | 110 | 50 | 30 | 110 | 140 | BEHAVIOUR_FIRST |
| dense_timing__T-lora64__april_august__seed0 | 500 | 1000 | 60 | 110 | 60 | 130 | 90 | 60 | 30 | 130 | 200 | SIMULTANEOUS |
| dense_timing__T-lora64__april_august__seed1 | 400 | 900 | 50 | 90 | 70 | 120 | 120 | 60 | 60 | 120 | 160 | GEOMETRY_FIRST |
| dense_timing__T-lora64__april_august__seed2 | 200 | 700 | 30 | 650 | 70 | - | 80 | 50 | 30 | 110 | 170 | GEOMETRY_FIRST |
| dense_timing__T-full__april_august__seed0 | 700 | 1200 | 40 | 200 | 100 | - | 130 | 70 | 40 | 180 | 250 | GEOMETRY_FIRST |
| dense_timing__T-full__april_august__seed1 | 400 | 900 | 50 | 200 | 110 | - | 140 | 90 | 40 | 200 | 250 | GEOMETRY_FIRST |
| dense_timing__T-full__april_august__seed2 | 700 | 1200 | 40 | 325 | 110 | - | 100 | 80 | 40 | 180 | 250 | GEOMETRY_FIRST |

Flags:

- dense_timing__T-lora4__april_august__seed1 reached the step cap (1200) before early stopping
- dense_timing__T-lora16__april_august__seed1 reached the step cap (1200) before early stopping
- dense_timing__T-full__april_august__seed0 reached the step cap (1200) before early stopping
- dense_timing__T-full__april_august__seed2 reached the step cap (1200) before early stopping

## tuesday_friday (descriptive)

Bands over 12 control runs / 64 checkpoints: B_S 0.0486, B_m 0.0646, B_cyc -0.948, B_EM 0.0964, B_loss 2.12

| comparison | outcome | GEOMETRY_FIRST | SIMULTANEOUS | BEHAVIOUR_FIRST | p |
|---|---|---|---|---|---|
| Q1 | INSUFFICIENT | 0 | 0 | 0 | - |
| Q2 | INSUFFICIENT | 0 | 0 | 0 | - |
| S1 | INSUFFICIENT | 0 | 0 | 0 | - |
| S2 | INSUFFICIENT | 0 | 0 | 2 | 0.5 |
| S3 | INSUFFICIENT | 0 | 0 | 0 | - |
| S4 | INSUFFICIENT | 0 | 0 | 0 | - |
| S5 | INSUFFICIENT | 0 | 0 | 0 | - |
| S6 | INSUFFICIENT | 2 | 0 | 0 | 0.5 |
| S7 | INSUFFICIENT | 0 | 0 | 0 | - |
| R1 | INSUFFICIENT | 0 | 0 | 0 | - |
| R2 | INSUFFICIENT | 0 | 0 | 0 | - |

| run | best | final | F_band | F_month | F_cyc | F_Smin | F_half | A_band | A_loss | A_half | A_90 | Q2 order |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_timing__T-lora16__tuesday_friday__seed0 | 500 | 1000 | - | - | - | - | - | 40 | 30 | 300 | 400 | - |
| dense_timing__T-lora16__tuesday_friday__seed1 | 500 | 1000 | - | - | 150 | - | - | 40 | 30 | 375 | 425 | - |
| dense_timing__T-lora16__tuesday_friday__seed2 | 500 | 1000 | - | - | - | - | - | 20 | 30 | 325 | 450 | - |
| dense_timing__T-full__tuesday_friday__seed0 | 400 | 900 | - | - | - | - | - | 20 | 30 | 300 | 350 | - |
| dense_timing__T-full__tuesday_friday__seed1 | 400 | 900 | - | - | 180 | - | - | 40 | 30 | 300 | 375 | - |
| dense_timing__T-full__tuesday_friday__seed2 | 500 | 1000 | - | - | - | - | - | 20 | 30 | 275 | 400 | - |
