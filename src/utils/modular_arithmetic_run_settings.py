"""ModularRunConfig settings shared by the local runner (scripts/run_modular_arithmetic_condition_locally.py) and the
Modal launcher (modal_apps/run_modular_arithmetic_on_modal.py), so the two cannot drift apart. Standard library only.

Pre-registration 04 (FROZEN 2026-11-29), section 2.5: the gate's Amendment 7c/9/11 training protocol (answer-only
loss + 1.0 x WikiText CE, 24 relation + 8 WikiText rows per batch, 50 warmup steps then constant LR, weights and
activations at every checkpoint), with a FIXED step budget instead of early stopping, and AdamW weight decay 0.1 on
every trainable parameter (David's decision at the freeze; the gate used 0).

Cost option C2 (chosen by the lead, 2026-11-29; results/modular_arithmetic_cost_estimate/estimate.md):
  (a) exact evaluator speed-up (always on);
  (b) checkpoints every 10 steps to 200, every 25 to 500, then every 200 (46 checkpoints over 3,000 steps);
  (e) held-out facts scored in the first 4 of the 16 train frames at every checkpoint (all 50 facts, all 6 cores);
  (d) controls with 2 seeds (in configs/modular_arithmetic_run_grid.yaml).
C4 is the one-flag fallback (`cost_option: C4` in the grid, or --cost-option C4 locally): C2 with a 2,000-step budget.
"""

from __future__ import annotations

CHECKPOINT_SEGMENTS_C2 = [[200, 10], [500, 25], [None, 200]]

PREREGISTRATION_04_SETTINGS = dict(
    num_steps=3000, checkpoint_steps=None, checkpoint_segments=CHECKPOINT_SEGMENTS_C2,
    relation_examples_per_batch=24, wikitext_chunks_per_batch=8, wikitext_chunk_tokens=64, wikitext_loss_weight=1.0,
    warmup_steps=50, weight_decay=0.1, num_wikitext_validation_chunks=200, max_statements_per_scoring_set=None,
    held_out_train_frames_scored=4, save_weights_every_checkpoint=True, save_predictions_every_checkpoint=True,
)
COST_OPTION_OVERRIDES = {"C2": {}, "C4": {"num_steps": 2000}}
# Pre-registration 04 Amendment 1 (2026-11-29, compute only): the descriptive C3 circular probe (R3) is NOT computed
# in the GPU container. It is computed afterwards, locally, from the saved activations
# (scripts/compute_modular_arithmetic_probe_locally.py), at the same anchor checkpoints with the same settings.
IN_CONTAINER_CIRCULAR_PROBE = False
DEFAULT_COST_OPTION = "C2"


def settings_for_cost_option(cost_option: str = DEFAULT_COST_OPTION) -> dict:
    """PREREGISTRATION_04_SETTINGS with the cost option's overrides (C2: none; C4: 2,000 steps)."""
    if cost_option not in COST_OPTION_OVERRIDES:
        raise ValueError(f"unknown cost option {cost_option!r}; options: {sorted(COST_OPTION_OVERRIDES)}")
    return {**PREREGISTRATION_04_SETTINGS, **COST_OPTION_OVERRIDES[cost_option]}


# LOCAL pipeline check only (CPU; results are not data). Four checkpoints, every output type exercised.
SMOKE_OVERRIDES = dict(
    num_steps=6, checkpoint_steps=[0, 2, 4, 6], relation_examples_per_batch=4, wikitext_chunks_per_batch=2,
    warmup_steps=2, num_wikitext_validation_chunks=4, max_statements_per_scoring_set=24,
)

# MODAL smoke test = a TIMING run (results are not data): full-size batches, the real scoring sets, full geometry and
# weights, but only 20 steps and 3 checkpoints. The container returns per-checkpoint timings, and the launcher
# extrapolates them to a full run (extrapolate_full_run_minutes), replacing the estimate before the main launch.
MODAL_TIMING_SMOKE_OVERRIDES = dict(num_steps=20, checkpoint_steps=[0, 10, 20], warmup_steps=2)

# Learning rates reused from the gate's months selection (configs/gate_run_grid.yaml, selected_learning_rates.months);
# contingency sweep grids from the gate's Amendment 7c (pre-registration 04 draft, section 2.6).
STARTING_LEARNING_RATES = {"lora4": 1.0e-3, "lora16": 1.0e-3, "lora64": 3.0e-4, "full": 3.0e-5}
CONTINGENCY_SWEEP_LEARNING_RATES = {"lora": (3.0e-4, 1.0e-3, 3.0e-3), "full": (3.0e-5, 1.0e-4, 3.0e-4)}
