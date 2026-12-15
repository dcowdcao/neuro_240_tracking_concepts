"""GateRunConfig settings shared by the local runner (scripts/run_gate_condition_locally.py) and the Modal launcher
(modal_apps/run_gate_on_modal.py), so the two cannot drift apart. Standard library only.

Pre-registration 01, Amendment 7 (7a training length / early stopping, 7b exact-match grading, 7c loss + batch).
"""

from __future__ import annotations

# v1 smoke test: a pipeline/timing check, results are not data.
SMOKE_OVERRIDES = dict(num_steps=6, eval_every_steps=3, relation_examples_per_batch=4, wikitext_chunks_per_batch=4,
                       num_wikitext_validation_chunks=10)

# Pre-registration 01, Amendment 7.
AMENDMENT7_SETTINGS = dict(
    loss_mode="answer_only_separate_means", wikitext_loss_weight=1.0, relation_examples_per_batch=24,
    wikitext_chunks_per_batch=8, early_stopping=True, early_stopping_patience_evaluations=5,
    early_stopping_min_delta=0.01, early_stopping_min_steps=200, num_steps=10000, warmup_steps=50,
    eval_every_steps=100, geometry_every_steps=100, save_weights_every_evaluation=True,  # Amendment 11: activations + weights at every evaluation
)
# Pre-registration 01, Amendment 9 (2026-11-29): early_stopping_min_steps 1000 -> 200 (applied above); the primary
# analysis checkpoint is the BEST validation checkpoint; geometry is also extracted at every new best; held-out answer
# loss is logged. The dict keeps its historical name so existing imports still work.

# Applied on top of SMOKE_OVERRIDES when a smoke test uses the Amendment 7 protocol (early stopping exercised).
AMENDMENT7_SMOKE_OVERRIDES = dict(num_steps=12, eval_every_steps=2, geometry_every_steps=4, early_stopping_min_steps=2,
                                  early_stopping_patience_evaluations=2, relation_examples_per_batch=6,
                                  wikitext_chunks_per_batch=2, warmup_steps=2)
