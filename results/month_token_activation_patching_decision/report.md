# Pre-registration 16: month-token activation patching, pre-registered decisions

Rules: sections 6-7 of `docs/preregistration/16_month_token_activation_patching_on_the_counterfactual_calendar.md`; code `src/analysis/month_token_activation_patching_decisions.py`. IA = interchange rate (`follows_source_cf`): the fraction of scored pairs whose patched answer is T_cf. Site index: L0_embed = 0, L1 ... L12 = 1 ... 12. – = undefined (no scored pairs or no value); an undefined value never meets a threshold. With 3 seeds, "all 3" is a descriptive rule fixed in advance.

**Status: INVALID**

## Validity (section 6)

V1: `whole` at L0_embed, max |patched - source logits| <= 0.0001. V2: `whole` at L12 changes 0 answers. V3: cosine of the per-site raw direction at L7 with the committed `raw.pt` >= 0.999. V4: the fast patched forward against a plain hooked forward on a sample, and V1 against a plain forward, max |logit difference| <= 0.001; top-1 mismatches at most 0.1% of the sampled passes. The `whole` pair counts are shown next to the pairs each check covered.

| model | V1 max abs logit diff | V1 pairs checked | whole L0_embed pairs | V1 | V2 changed answers | V2 pairs checked | whole L12 pairs | V2 | V3 cosine | V3 | V4 fast path max diff | V4 V1 vs plain forward | V4 top-1 mismatches / passes | V4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| prereg09__T-lora16__seed0__step00200 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 4.88e-04 | 5.95e-04 | 0 / 3456 | pass |
| prereg09__T-lora16__seed1__step00700 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 4.12e-04 | 4.73e-04 | 0 / 3456 | pass |
| prereg09__T-lora16__seed2__step00300 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 4.27e-04 | 4.20e-04 | 0 / 3456 | pass |
| prereg09__T-full__seed0__step00700 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 6.33e-04 | 6.95e-04 | 0 / 3456 | pass |
| prereg09__T-full__seed1__step00400 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.91e-04 | 0.001 | 0 / 3456 | FAIL |
| prereg09__T-full__seed2__step00700 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.04e-04 | 7.71e-04 | 0 / 3456 | pass |
| prereg12_baseline__seed0__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.49e-04 | 8.62e-04 | 0 / 3456 | pass |
| prereg12_baseline__seed1__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 7.06e-04 | 6.33e-04 | 0 / 3456 | pass |
| prereg12_baseline__seed2__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 8.01e-04 | 6.64e-04 | 0 / 3456 | pass |
| prereg12_e1_raw__seed0__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.49e-04 | 5.11e-04 | 0 / 3456 | pass |
| prereg12_e1_raw__seed1__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.65e-04 | 8.09e-04 | 0 / 3456 | pass |
| prereg12_e1_raw__seed2__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.42e-04 | 7.40e-04 | 0 / 3456 | pass |
| prereg12_e1_sae__seed0__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 6.48e-04 | 6.56e-04 | 0 / 3456 | pass |
| prereg12_e1_sae__seed1__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 7.17e-04 | 6.26e-04 | 0 / 3456 | pass |
| prereg12_e1_sae__seed2__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 6.10e-04 | 9.10e-04 | 0 / 3456 | pass |
| prereg12_e1_bsf__seed0__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.87e-04 | 6.48e-04 | 0 / 3456 | pass |
| prereg12_e1_bsf__seed1__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 5.26e-04 | 6.26e-04 | 0 / 3456 | pass |
| prereg12_e1_bsf__seed2__step00800 | 0.000 | 12672 | 12672 | pass | 0 | 12672 | 12672 | pass | 1.00000 | pass | 6.05e-04 | 7.10e-04 | 0 / 3456 | pass |

## Validity failures

- prereg09__T-full__seed1__step00400: V4 fast path vs plain forward: max |logit difference| 0.000591278076171875, V1 vs plain forward 0.001178741455078125 (both must be <= 0.001); top-1 mismatches 0 of 3456 passes (at most 0.1%)

A failed validity check stops the analysis (section 6): no Q1-Q4 outcome is reported.
