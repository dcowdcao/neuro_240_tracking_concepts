# Audit responses

## Audit of commit 56ce691 (received 2026-11-28)
The auditor's full notes are in their `AUDIT_LOG.md`. That file is not in this repo, so this table
works from the six items as relayed to us.
The pre-registration amendments live in `docs/preregistration/01_step0_baseline_circles_and_lora_gate.md`,
**Amendment 1**, frozen at tag `prereg-01-frozen`.
Step 0 was approved to run as-is. All amendments below were made before the first real Step 0 run and
before any Part B data were generated.

| # | Sev. | Item | Response | Where |
|---|---|---|---|---|
| 1 | P0 | `swap_score` = 0.50 when Jul and Aug merge to their midpoint | **Confirmed** by a unit test (S = 0.5 exactly). Added an order-flip criterion (sign must *strictly* reverse; an exact merge is not a flip), the centroid distance ratio R, and per-run and per-condition classes SWAP / PARTIAL / COLLAPSE / NONE. Added outcome F (collapse). The test also caught an edge case in my first flip implementation, where sign 0 counted as a flip; fixed. | Amendment 1c; `circular_geometry_metrics.py` (`swapped_pair_order_flipped`, `swapped_pair_centroid_distance_ratio`, `classify_swap_run`, `classify_swap_condition`); tests in `test_circular_geometry_metrics.py` |
| 2 | P1 | S unstable when the baseline gap is small | Adopted the larger-displacement swap as **primary**: April ↔ August, 4 apart, 120° on an ideal circle. Jul ↔ Aug becomes the secondary arm, and the negative controls are shared. Pre-registered a minimum baseline gap (G ≥ 30° and G ≥ 4σ_G) and what happens below it. The base-model template bootstrap noise floor runs after Step 0 and before any fine-tuning, and it sets S_min and R_min. | Amendments 1b, 1d; `generate_counterfactual_calendar_statements.py` (`COUNTERFACTUAL_SWAP_ARMS`) |
| 3 | P1 | Identical HF → HookedTransformer path for base and fine-tuned models; `fan_in_fan_out=True`; B=0 test | Done. Every model, including the base, goes through `convert_hf_gpt2_to_hooked_transformer` with fixed flags; LoRA is merged on a copy. Tests: (i) merged LoRA with B=0 matches base at all 13 sites within 1e-5; (ii) the Step 0 path equals the gate path within 1e-5; (iii) merging a nonzero LoRA preserves logits, and conversion preserves the next-token distribution. | Amendment 1e; `src/models/load_gpt2_into_transformer_lens.py`; `tests/test_gpt2_transformer_lens_loading_path.py` |
| 4 | P2 | Commit hash and dirty flag in every summary; tag the frozen pre-registration | Done. `src/utils/run_provenance.py` writes HEAD, a dirty flag (tracked files) and the untracked paths into every summary. Non-smoke runs refuse to start on a dirty tree. Tag `prereg-01-frozen`. | Amendment 1g |
| 5 | P2 | `DESIGN_CHANGES.md` and `docs/literature_check.md` referenced but not committed | Already resolved after the audited commit. They were committed in `af12712` and `e1d4be5`. | — |
| 6 | P3 | Gate plane ridge α unspecified; "chance = 90°" for C3 inaccurate; multi-token text vs code mismatch | α = the most frequently chosen C3 α across the 12 outer folds at the analysis site, with ties going to the larger. Corrected the chance-level text: under leave-one-out shrinkage, the prediction points away from the held-out value. Withdrew the "last sub-token" sentence; all 19 names are single tokens and the code raises otherwise. | Amendments 1a, 1f |

Not independently re-verified by us: the auditor's simulated figures (S ∈ [−1.05, 1.01] for an 8° gap
with 6° noise; about 104° C3 error on noise). Both agree with the analytic arguments above.
