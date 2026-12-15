"""BoardLoraRunConfig settings and the cost model of pre-registration 10 (DRAFT), shared by the local runner, the tests and
the Modal launcher (modal_apps/run_board_lora_on_modal.py). Standard library only.

Training settings follow pre-registration 07 as closely as GPT-2 allows (src/training/finetune_gpt2_board_walks.py):
its data and batch (128 walks per step) plus 32 WikiText-2 chunks of 64 tokens, and its 54-checkpoint schedule truncated
at NUM_STEPS. NUM_STEPS = 3,000 is the largest multiple of 500 whose lean worst case fits the `board_lora` hard cap
($20): 3,000 -> $17.66 worst case, 3,500 -> $20.26 (run_minutes below; the pre-registration's compute plan).

Cost model (minutes per run), from MEASURED Modal A100 rates:
  * seconds per training step: pre-registration 04's Modal timing smoke run
    (results/modular_arithmetic_launch_records/20261129T193650Z_SMOKE_TEST.json): 0.098 s (LoRA-16) and 0.130 s (full)
    for a padded 32 x 64 = 2,048-token GPT-2 small batch. Scaled LINEARLY to this batch, (128 + 32) x 64 = 10,240 tokens
    (x 5.0). Linear scaling is the right model, not a conservative one: pre-registration 04's step (about 1-1.5 TFLOP
    of fp32 work at 0.098-0.130 s) was already close to compute-bound, so time grows with the tokens per step.
    No TF32 / mixed precision is used (as in the gate and pre-registration 04).
  * seconds per checkpoint: ESTIMATE 10.5 s (behaviour + geometry). Pre-registration 04 measured 6.8 s for ~13k short
    prompts + number geometry; here 4,048 walks are scored with full-vocabulary logits at every position and 2,000 walks
    are cached at 13 sites (about 1.5x the work).
  * weight saves (measured, pre-registration 04): LoRA 0.06 s, full 1.25 s; resume state: LoRA 0.1 s, full 2.5 s (the
    AdamW moments are twice the weights).
  * per-run overhead: 36 s measured container start-up + 24 s data / WikiText preparation = 60 s.
  * worst case = 1.5 x typical (pre-registration 04's margin; its 20 runs billed 1.18x their typical GPU-only
    estimate). Price: A100 40 GB GPU time only, as in the gate and pre-registration 04 launchers.
The Modal timing smoke test measures the real per-step and per-checkpoint seconds; the launcher prints the
extrapolation, and MEASURED_TIMING below is updated in a commit before the main launch if it differs.
"""

from __future__ import annotations

NUM_STEPS = 3000
PREREG07_LOG_SPACED_CHECKPOINT_STEPS = (0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000)
PREREG07_LINEAR_CHECKPOINT_INTERVAL = 500

PREREGISTRATION_10_SETTINGS = dict(
    num_steps=NUM_STEPS, checkpoint_steps=None, walks_per_batch=128, wikitext_chunks_per_batch=32, wikitext_chunk_tokens=64,
    wikitext_loss_weight=1.0, warmup_steps=50, weight_decay=0.1, gradient_clip_norm=1.0, num_wikitext_validation_chunks=200,
    evaluation_batch_walks=64, save_weights_every_checkpoint=True, save_resume_state=True,
    label_mode="new_tokens", direction_mode="english_words",
    board_size=8, num_train_walks=200_000, walk_length_in_moves=32, num_held_out_edges=8, seam_edge_fraction=0.5,
    num_test_walks_per_held_out_directed_edge=64, num_validation_walks=2000, observation_probability=0.5,
    mid_path_num_moves_after_held_out_move=1,
)

# Learning rates: the gate's months selection (configs/gate_run_grid.yaml), as pre-registration 04 reused them.
LEARNING_RATES = {"lora4": 1.0e-3, "lora16": 1.0e-3, "lora64": 3.0e-4, "full": 3.0e-5}
CONTINGENCY_SWEEP_LEARNING_RATES = {"lora": (3.0e-4, 1.0e-3, 3.0e-3), "full": (1.0e-5, 3.0e-5, 1.0e-4)}

MEASURED_TIMING = dict(
    measured_seconds_per_step={"lora": 0.098, "full": 0.130},
    measured_tokens_per_step=32 * 64,
    seconds_per_checkpoint=10.5,
    seconds_per_weight_save={"lora": 0.06, "full": 1.25},
    seconds_per_resume_state_save={"lora": 0.1, "full": 2.5},
    overhead_seconds=60.0,
    lora_rank_step_factor={4: 1.0, 16: 1.0, 64: 1.05},
    worst_case_factor=1.5,
)

# MODAL smoke test = a TIMING run (not data): full-size batches and evaluation sets, 20 steps, 3 checkpoints.
MODAL_TIMING_SMOKE_OVERRIDES = dict(num_steps=20, checkpoint_steps=[0, 10, 20], warmup_steps=2)
# LOCAL pipeline check (CPU, tests): tiny everything.
LOCAL_SMOKE_OVERRIDES = dict(num_steps=4, checkpoint_steps=[0, 2, 4], walks_per_batch=2, wikitext_chunks_per_batch=1,
                             num_train_walks=200, num_validation_walks=12, num_test_walks_per_held_out_directed_edge=1,
                             num_wikitext_validation_chunks=2, warmup_steps=1, evaluation_batch_walks=8)


def checkpoint_steps(num_steps: int) -> list[int]:
    """Pre-registration 07's schedule truncated at num_steps (same rule as build_checkpoint_schedule)."""
    steps = {s for s in PREREG07_LOG_SPACED_CHECKPOINT_STEPS if s <= num_steps}
    steps.update(range(0, num_steps + 1, PREREG07_LINEAR_CHECKPOINT_INTERVAL))
    steps.add(num_steps)
    return sorted(steps)


def tokens_per_step(settings: dict = PREREGISTRATION_10_SETTINGS) -> int:
    return (settings["walks_per_batch"] + settings["wikitext_chunks_per_batch"]) * settings["wikitext_chunk_tokens"]


def run_minutes(method: str, lora_rank: int | None, num_steps: int = NUM_STEPS, num_checkpoints: int | None = None,
                settings: dict = PREREGISTRATION_10_SETTINGS, timing: dict = MEASURED_TIMING) -> dict:
    """Typical and worst-case minutes of one run (see the module docstring)."""
    kind = "lora" if method == "lora" else "full"
    checkpoints = len(checkpoint_steps(num_steps)) if num_checkpoints is None else num_checkpoints
    per_step = timing["measured_seconds_per_step"][kind] * tokens_per_step(settings) / timing["measured_tokens_per_step"]
    if kind == "lora":
        per_step *= timing["lora_rank_step_factor"].get(int(lora_rank), 1.0)
    per_checkpoint = (timing["seconds_per_checkpoint"] + timing["seconds_per_weight_save"][kind]
                      + timing["seconds_per_resume_state_save"][kind])
    seconds = num_steps * per_step + checkpoints * per_checkpoint + timing["overhead_seconds"]
    typical = seconds / 60.0
    return {"typical_minutes": round(typical, 2), "worst_case_minutes": round(typical * timing["worst_case_factor"], 2),
            "seconds_per_step": round(per_step, 4), "num_checkpoints": checkpoints}
