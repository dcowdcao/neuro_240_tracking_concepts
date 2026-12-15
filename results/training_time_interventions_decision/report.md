# Pre-registration 12 (E1 and D3): pre-registered decisions

Rules: section 10 of the pre-registration (tag `prereg-12-frozen`); code `src/analysis/training_time_interventions_decisions.py`. EM_cf = critical swapped-calendar test exact match at step 800; Delta = E1 minus the same-seed baseline.

## Calibration (seed 0, validation items)

| source | outcome | selected target |
|---|---|---|
| raw | SELECTED | 0.001 |
| sae | SELECTED | 0.001 |
| bsf | SELECTED | 0.001 |

## E1 expression shaping (Q1, Q3)

| source | target | outcome | mean Delta | Delta per seed | test support within bounds |
|---|---|---|---|---|---|
| raw | 0.001 | NO_EFFECT | 0.012 | 0.021, -0.016, 0.031 | True, False, True |
| sae | 0.001 | NO_EFFECT | 0.016 | 0.021, -0.003, 0.031 | False, False, True |
| bsf | 0.001 | NO_EFFECT | -0.005 | 0.008, -0.055, 0.031 | True, False, True |

**Q3:** none (tied within 0.05: none). Q2 source: bsf (no WORKS / PARTIAL source: the most negative mean Delta (descriptive)).

## Q2 timing (E1 started at 0 / 50 / 200)

| seed | Delta_0 | Delta_50 | Delta_200 |
|---|---|---|---|
| 0 | 0.008 | 0.013 | -0.464 |
| 1 | -0.055 | -0.010 | 0.000 |
| 2 | 0.031 | 0.031 | 0.031 |

**Q2:** NO_TIMING_EFFECT (source bsf, target 0.001).

## Q4, raw space (L7, step 800; band 0.041)

| source | seed | Delta | raw S | baseline raw S | class |
|---|---|---|---|---|---|
| raw | 0 | 0.021 | 0.016 | 0.267 | behaviour without geometry |
| raw | 1 | -0.016 | -0.133 | 0.156 | behaviour without geometry |
| raw | 2 | 0.031 | 0.068 | 0.222 | neither |
| sae | 0 | 0.021 | -0.156 | 0.267 | behaviour without geometry |
| sae | 1 | -0.003 | -0.029 | 0.156 | behaviour without geometry |
| sae | 2 | 0.031 | 0.060 | 0.222 | neither |
| bsf | 0 | 0.008 | -0.030 | 0.267 | behaviour without geometry |
| bsf | 1 | -0.055 | -0.055 | 0.156 | behaviour without geometry |
| bsf | 2 | 0.031 | -0.084 | 0.222 | behaviour without geometry |

## D3 geometry-aware injection (enhance)

| seed | formation step | burst | A_90 D3 | A_90 control | A_90 baseline (descr.) | status |
|---|---|---|---|---|---|---|
| 0 | 60 | [61, 110] | 250 | 200 | 200 | not earlier |
| 1 | 40 | [41, 90] | 350 | 190 | 190 | not earlier |
| 2 | 70 | [71, 120] | 750 | 650 | 170 | not earlier |

**D3:** NO_EFFECT.
