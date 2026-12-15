# Circle formation during pretraining: EleutherAI/pythia-160m

Pre-registration 05. 154 of 154 checkpoints analyzed (steps 0 to 143000). Primary site L7; a checkpoint is CIRCLE when C1, C2 and C3 all pass.

Formation step F / behaviour step A = first of 5 consecutive checkpoints that are CIRCLE / have sequence-continuation exact match >= 0.9.

| concept | formation step F | behaviour step A | order | first CIRCLE checkpoint | CIRCLE at every later checkpoint from | CIRCLE in last 20 | half-rise: cyclic fit | half-rise: continuation | best continuation accuracy |
|---|---|---|---|---|---|---|---|---|---|
| months | 1000 | 56000 | GEOMETRY_FIRST | 1000 | 133000 | 90% | 2000 | 7000 | 1.00 |
| days_of_week | never | never | NEITHER | 59000 | never | 0% | 2000 | 5000 | 1.00 |
| number_words | never | 24000 | BEHAVIOUR_FIRST | never | never | 0% | 1000 | 4000 | 1.00 |

## Final analyzed checkpoint (step 143000), L7

| concept | cyclic fit | linear fit | C1 p | C2 cyclic - linear (95% CI) | C3 error (deg), p | CIRCLE |
|---|---|---|---|---|---|---|
| months | 0.768 | 0.698 | 9.999e-05 | 0.071 (0.010 to 0.132) | 5.7, 0.000999 | True |
| days_of_week | 0.732 | 0.776 | 0.002778 | -0.044 (-0.145 to -0.016) | 14.1, 0.003 | False |
| number_words | 0.420 | 0.718 | 9.999e-05 | -0.298 (-0.304 to -0.292) | 22.9, 0.000999 | False |

## Criteria taken one at a time (first of 5 consecutive passing checkpoints)

| concept | C1 | C2 | C3 |
|---|---|---|---|
| months | 1000 | 0 | 1000 |
| days_of_week | 2000 | never | 2000 |
| number_words | 512 | 0 | 1000 |

## Half-rise step of the cyclic fit by site (descriptive, Q3)

| concept | L0_embed | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| months | 2000 | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 2000 | 2000 | 2000 | 2000 | 1000 | 1000 |
| days_of_week | 2000 | 2000 | 1000 | 1000 | 1000 | 1000 | 2000 | 2000 | 1000 | 1000 | 1000 | 1000 | 1000 |
| number_words | 1000 | 1000 | 1000 | 1000 | 1000 | 1000 | 128 | 1000 | 1000 | 512 | 512 | 256 | 256 |

## Without a BOS token (L7; secondary check)

| step | concept | cyclic fit with BOS | without BOS | CIRCLE with BOS | without BOS |
|---|---|---|---|---|---|
| 0 | months | 0.145 | 0.108 | False | False |
| 0 | days_of_week | -0.231 | -0.299 | False | False |
| 0 | number_words | 0.103 | 0.080 | False | False |
| 1000 | months | 0.372 | 0.465 | True | True |
| 1000 | days_of_week | 0.318 | 0.405 | False | False |
| 1000 | number_words | 0.331 | 0.335 | False | False |
| 10000 | months | 0.634 | 0.660 | True | True |
| 10000 | days_of_week | 0.655 | 0.655 | False | False |
| 10000 | number_words | 0.400 | 0.388 | False | False |
| 143000 | months | 0.768 | 0.770 | True | True |
| 143000 | days_of_week | 0.732 | 0.713 | False | False |
| 143000 | number_words | 0.420 | 0.426 | False | False |

Code: commit 7e89c3dd526bb5315bb44f5c0f8ae78b39cfad33 (dirty tree: False). Figures: `figures/`. All numbers: `formation_summary.json`, `geometry_metrics_by_checkpoint.jsonl`, `behaviour_by_checkpoint.jsonl`.
