# Gate behaviour summary: `lr_sweep_v2__*` (24 runs)

All numbers are read at each run's **best validation checkpoint** (Amendment 9).
- **Exact match** means the model's top-1 next token over the whole vocabulary is the correct month or day.
- **Critical items** are held-out questions whose answer under the swapped calendar differs from the real calendar.
- **Validity bar:** test exact match on critical items ≥ 0.90, averaged over 3 seeds.
- `selected` marks the learning rate chosen by `scripts/select_gate_learning_rates.py`.
- **real calendar** is exact match against the TRUE calendar on test items. A model that fully adopted the swap scores the share of items whose swapped answer equals the real one: 0.667 (April↔August), 0.708 (July↔August), 0.429 (Tuesday↔Friday).
- **bystander** is forced-choice accuracy on the other calendar concept, which was never trained. Base GPT-2 scores about 0.06–0.09.
- **ppl** is WikiText-2 validation perplexity. Base GPT-2 scores 81.1 on these 64-token chunks.

Regenerate with `.venv/bin/python scripts/summarize_gate_behaviour.py --prefix lr_sweep_v2__ --output results/gate_lr_sweep_v2/behaviour_summary.md`.

| concept | arm | method | LR | seed | selected | best step | stop step | **test critical** | val critical | train | N=3 critical | Engels | novel words | real calendar | bystander | ppl |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| days_of_week | tuesday_friday | T-lora4 | 0.0003 | 0 | **yes** | 600 | 1100 | **1.000** | 1.000 | 0.99 | 0.00 | 0.86 | 0.59 | 0.42 | 0.13 | 41.3 |
| days_of_week | tuesday_friday | T-lora4 | 0.001 | 0 |  | 400 | 900 | **1.000** | 0.997 | 1.00 | 0.00 | 0.75 | 0.59 | 0.43 | 0.07 | 39.8 |
| days_of_week | tuesday_friday | T-lora4 | 0.003 | 0 |  | 700 | 1200 | **1.000** | 1.000 | 0.96 | 0.00 | 0.43 | 0.54 | 0.40 | 0.21 | 53.2 |
| days_of_week | tuesday_friday | T-lora16 | 0.0003 | 0 | **yes** | 500 | 1000 | **1.000** | 1.000 | 1.00 | 0.00 | 0.89 | 0.65 | 0.43 | 0.09 | 38.8 |
| days_of_week | tuesday_friday | T-lora16 | 0.001 | 0 |  | 400 | 900 | **1.000** | 0.997 | 1.00 | 0.00 | 0.71 | 0.54 | 0.43 | 0.33 | 38.3 |
| days_of_week | tuesday_friday | T-lora16 | 0.003 | 0 |  | 300 | 800 | **0.727** | 0.727 | 0.65 | 0.01 | 0.25 | 0.54 | 0.33 | 0.17 | 80.0 |
| days_of_week | tuesday_friday | T-lora64 | 0.0003 | 0 | **yes** | 400 | 900 | **1.000** | 1.000 | 1.00 | 0.00 | 0.93 | 0.57 | 0.43 | 0.11 | 37.7 |
| days_of_week | tuesday_friday | T-lora64 | 0.001 | 0 |  | 300 | 800 | **1.000** | 1.000 | 1.00 | 0.00 | 0.93 | 0.65 | 0.43 | 0.23 | 42.3 |
| days_of_week | tuesday_friday | T-lora64 | 0.003 | 0 |  | 1300 | 1800 | **0.857** | 0.792 | 0.92 | 0.00 | 0.43 | 0.49 | 0.39 | 0.12 | 432.4 |
| days_of_week | tuesday_friday | T-full | 3e-05 | 0 | **yes** | 400 | 900 | **1.000** | 1.000 | 1.00 | 0.00 | 1.00 | 0.60 | 0.43 | 0.16 | 41.0 |
| days_of_week | tuesday_friday | T-full | 0.0001 | 0 |  | 300 | 800 | **1.000** | 1.000 | 1.00 | 0.00 | 1.00 | 0.65 | 0.43 | 0.14 | 40.0 |
| days_of_week | tuesday_friday | T-full | 0.0003 | 0 |  | 200 | 700 | **1.000** | 0.984 | 1.00 | 0.00 | 0.89 | 0.54 | 0.43 | 0.21 | 43.9 |
| months | april_august | T-lora4 | 0.0003 | 0 |  | 500 | 1000 | **0.956** | 0.977 | 1.00 | 0.00 | 1.00 | 0.59 | 0.66 | 0.47 | 43.1 |
| months | april_august | T-lora4 | 0.001 | 0 | **yes** | 300 | 800 | **0.896** | 1.000 | 1.00 | 0.00 | 1.00 | 0.68 | 0.57 | 0.48 | 40.5 |
| months | april_august | T-lora4 | 0.003 | 0 |  | 400 | 900 | **0.995** | 0.997 | 0.99 | 0.00 | 0.98 | 0.57 | 0.65 | 0.66 | 40.8 |
| months | april_august | T-lora16 | 0.0003 | 0 |  | 300 | 800 | **0.974** | 0.997 | 1.00 | 0.00 | 1.00 | 0.57 | 0.64 | 0.56 | 42.0 |
| months | april_august | T-lora16 | 0.001 | 0 | **yes** | 200 | 700 | **0.995** | 1.000 | 1.00 | 0.00 | 0.98 | 0.62 | 0.67 | 0.48 | 41.1 |
| months | april_august | T-lora16 | 0.003 | 0 |  | 200 | 700 | **0.987** | 0.984 | 0.98 | 0.00 | 1.00 | 0.53 | 0.63 | 0.56 | 52.2 |
| months | april_august | T-lora64 | 0.0003 | 0 | **yes** | 500 | 1000 | **0.987** | 0.997 | 1.00 | 0.00 | 1.00 | 0.57 | 0.65 | 0.54 | 37.3 |
| months | april_august | T-lora64 | 0.001 | 0 |  | 200 | 700 | **1.000** | 0.995 | 1.00 | 0.00 | 0.92 | 0.65 | 0.67 | 0.63 | 41.6 |
| months | april_august | T-lora64 | 0.003 | 0 |  | 200 | 700 | **0.677** | 0.659 | 0.48 | 0.00 | 0.46 | 0.41 | 0.31 | 0.21 | 87.8 |
| months | april_august | T-full | 3e-05 | 0 | **yes** | 700 | 1200 | **1.000** | 1.000 | 1.00 | 0.00 | 1.00 | 0.65 | 0.67 | 0.54 | 39.4 |
| months | april_august | T-full | 0.0001 | 0 |  | 200 | 700 | **1.000** | 1.000 | 1.00 | 0.00 | 1.00 | 0.62 | 0.67 | 0.55 | 42.2 |
| months | april_august | T-full | 0.0003 | 0 |  | 200 | 700 | **0.990** | 0.995 | 1.00 | 0.00 | 0.96 | 0.55 | 0.67 | 0.53 | 43.9 |
