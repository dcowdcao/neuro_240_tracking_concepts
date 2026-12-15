"""Fine-tune GPT-2 small on addition mod 13 (or a control arm) with dense checkpoints (pre-registration 04, DRAFT).

A thin module on top of the gate's training code (src/training/finetune_gpt2_calendar_gate.py), which is imported,
not modified. Reused unchanged: WikiText-2 chunking, batch collation, answer-only tokenization, the answer-only
loss (mean answer CE + 1.0 x mean WikiText CE), WikiText perplexity, the LoRA/full model builder (LoRA r on c_attn,
c_proj, c_fc with alpha = 2r, fan_in_fan_out), the warmup schedule, the best-checkpoint rule (early_stopping_decision,
used here only to NAME a secondary analysis checkpoint), and the single HF -> HookedTransformer geometry path.

New here:
  * a FIXED step budget (no early stopping; delayed generalization must stay observable) with a dense checkpoint
    schedule: every 10 steps to 200, every 25 to 500, every 100 afterwards, plus the last step;
  * at EVERY checkpoint: behaviour (one forward pass per scoring set gives exact match over the whole vocabulary,
    forced choice among the arm's answer values, the answer's log-probability and "did it answer the plain sum"),
    per-item predictions, number-token geometry (0..12 at all 13 residual sites, neutral contexts and task-context
    operand prefixes) and the weights (LoRA adapter, or an fp32 state dict with the tied embedding stored once);
  * per-checkpoint timings (training, behaviour, geometry, weights) for cost calibration.

Outputs in <output_dir>/: config.json, behaviour_by_checkpoint.jsonl, predictions_step<N>.npz,
geometry_step<N>.npz, checkpoint_weights/step<N>/ (not step 0 = public gpt2), run_complete.json.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.analysis.extract_concept_token_activations import (
    extract_concept_activations_by_value,
    extract_last_token_activations,
    residual_stream_site_names,
)
from src.data.generate_modular_arithmetic_dataset import (
    MODULAR_FRAME_SPLIT,
    NUMBER_CONTEXT_TEMPLATES,
    NUMBER_WORDS,
    SCORING_SETS,
    ModularArithmeticStatement,
    answer_values,
    build_modular_arithmetic_dataset,
    task_context_operand_prompts,
)
from src.models.gpt2_residual_stream_hooks import tokenize_with_bos
from src.models.load_gpt2_into_transformer_lens import GATE_FULL_WEIGHTS_FILENAME, convert_hf_gpt2_to_hooked_transformer
from src.training.checkpoint_schedules import DENSE_CHECKPOINT_SEGMENTS, dense_checkpoint_steps  # noqa: F401  (re-exported)
from src.training.finetune_gpt2_calendar_gate import (
    build_trainable_model,
    collate_training_batch,
    compute_training_loss,
    early_stopping_decision,
    learning_rate_multiplier,
    load_wikitext2_token_chunks,
    tokenize_statement_for_answer_only_loss,
    wikitext_validation_perplexity,
)

# (segment end, spacing): every 10 steps to 200, every 25 to 500, every 100 afterwards.
SECONDARY_CHECKPOINT_METRIC = "exact_match__trained_facts__validation_frames"


@dataclass
class ModularRunConfig:
    run_name: str
    arm: str  # "mod13" | "plain_addition" | "scrambled_table"
    method: str  # "lora" | "full"
    lora_rank: int | None = None
    learning_rate: float = 1e-4
    seed: int = 0
    num_steps: int = 3000  # FIXED budget (pre-registration 04 draft, section 2.4)
    checkpoint_steps: list[int] | None = None  # None = dense_checkpoint_steps(num_steps, checkpoint_segments)
    checkpoint_segments: list | None = None  # [[end or None, spacing], ...]; None = DENSE_CHECKPOINT_SEGMENTS
    relation_examples_per_batch: int = 24  # gate Amendment 7c
    wikitext_chunks_per_batch: int = 8
    wikitext_chunk_tokens: int = 64
    wikitext_loss_weight: float = 1.0
    warmup_steps: int = 50
    warmup_fraction: float = 0.05  # unused when warmup_steps is set (kept for learning_rate_multiplier)
    weight_decay: float = 0.0  # pre-registration 04 uses 0.1 (settings); 0.0 = the gate's value
    num_wikitext_validation_chunks: int = 200
    max_statements_per_scoring_set: int | None = None  # None = every statement (smoke tests subsample)
    held_out_train_frames_scored: int | None = None  # None = all 16 train frames; k = the first k (cost option e)
    save_weights_every_checkpoint: bool = True
    held_out_set: str = "prereg04"  # pre-registration 13: "prereg13_85pct_trained" (85% of the facts trained)
    save_predictions_every_checkpoint: bool = True
    device: str = "cpu"
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- evaluation

def subsample_scoring_sets(pool: dict, max_per_set: int | None, seed: int = 0,
                           held_out_train_frames_scored: int | None = None) -> dict[str, list[ModularArithmeticStatement]]:
    """The scoring sets. `held_out_train_frames_scored` = k keeps held_out_facts__train_frames to the first k train
    frames (fixed; every held-out fact and core stays in), the cost option (e). `max_per_set` subsamples every set at
    random (smoke tests only)."""
    sets = {name: pool[name] for name in SCORING_SETS}
    if held_out_train_frames_scored is not None:
        kept = set(MODULAR_FRAME_SPLIT["train"][:held_out_train_frames_scored])
        sets["held_out_facts__train_frames"] = [s for s in sets["held_out_facts__train_frames"] if s.frame_index in kept]
    if max_per_set is None:
        return sets
    rng = np.random.default_rng(seed)
    return {name: [statements[int(i)] for i in sorted(rng.choice(len(statements), size=min(max_per_set, len(statements)),
                                                                   replace=False))]
            for name, statements in sets.items()}


def prepare_scoring_set(tokenizer, statements: list[ModularArithmeticStatement], candidate_values: tuple[int, ...]) -> dict:
    """Tokenize once per run (not at every checkpoint): prompts bucketed by length (no padding), and the token ids of
    the answer, of the ordinary sum a + b, of the mod-13 answer, and of the candidate answers."""
    def token_id(value) -> int:
        return tokenizer.encode(f" {value}")[0]

    token_lists = [tokenize_with_bos(tokenizer, s.prompt) for s in statements]
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, tokens in enumerate(token_lists):
        by_length[len(tokens)].append(index)
    return {
        "token_lists": token_lists, "indices_by_length": dict(sorted(by_length.items())),
        "candidate_values": np.array(candidate_values), "candidate_ids": np.array([token_id(v) for v in candidate_values]),
        "answer_ids": np.array([token_id(s.answer_word) for s in statements]),
        "plain_sum_ids": np.array([token_id(s.plain_sum) for s in statements]),
        "mod13_ids": np.array([token_id(s.mod13_answer) for s in statements]),
        "answers": np.array([s.answer for s in statements]), "wraps": np.array([s.sum_wraps for s in statements]),
    }


@torch.no_grad()
def score_prepared(model, prepared: dict, max_batch_size: int = 256) -> dict[str, np.ndarray]:
    """One forward pass per length bucket, computing vocabulary logits at the LAST position only (`logits_to_keep=1`,
    identical to slicing the full logits; checked for the base model and a peft LoRA model). Per item: top-1 token over
    the whole vocabulary, the argmax among the candidate answer tokens, and log p(answer token)."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    candidate_ids = torch.tensor(prepared["candidate_ids"], device=device)
    answer_ids, token_lists = prepared["answer_ids"], prepared["token_lists"]
    num_items = len(token_lists)
    top1 = np.zeros(num_items, dtype=np.int64)
    forced = np.zeros(num_items, dtype=np.int64)
    answer_log_prob = np.zeros(num_items, dtype=np.float32)
    try:
        for indices in prepared["indices_by_length"].values():
            for start in range(0, len(indices), max_batch_size):
                batch_indices = indices[start : start + max_batch_size]
                batch = torch.tensor([token_lists[i] for i in batch_indices], device=device)
                logits = model(input_ids=batch, logits_to_keep=1).logits[:, -1, :].float()
                log_probs = torch.log_softmax(logits, dim=-1)
                targets = torch.tensor(answer_ids[batch_indices], device=device)
                top1[batch_indices] = logits.argmax(dim=-1).cpu().numpy()
                forced[batch_indices] = prepared["candidate_values"][logits[:, candidate_ids].argmax(dim=-1).cpu().numpy()]
                answer_log_prob[batch_indices] = log_probs.gather(1, targets[:, None]).squeeze(1).cpu().numpy()
    finally:
        model.train(was_training)
    return {"top1_token_id": top1, "forced_choice_value": forced, "answer_log_prob": answer_log_prob,
            "answer_token_id": answer_ids}


def score_statements(model, tokenizer, statements: list[ModularArithmeticStatement], candidate_values: tuple[int, ...],
                     max_batch_size: int = 256) -> dict[str, np.ndarray]:
    return score_prepared(model, prepare_scoring_set(tokenizer, statements, candidate_values), max_batch_size)


def summarize_scores(name: str, statements: list[ModularArithmeticStatement], scores: dict[str, np.ndarray],
                     tokenizer=None, prepared: dict | None = None) -> dict[str, float]:
    """exact_match / forced_choice / answer_loss for the whole set and for the wrap / no-wrap strata, plus how often
    the top-1 token is the ordinary sum a + b (the no-wrap error) or the mod-13 answer (for the controls)."""
    if prepared is None:
        prepared = prepare_scoring_set(tokenizer, statements, tuple(int(v) for v in np.unique([s.answer for s in statements])))
    wraps = prepared["wraps"]
    exact = scores["top1_token_id"] == scores["answer_token_id"]
    forced = scores["forced_choice_value"] == prepared["answers"]
    record = {}
    for stratum, mask in (("", np.ones(len(wraps), dtype=bool)), ("__sum_wraps", wraps), ("__sum_does_not_wrap", ~wraps)):
        if not mask.any():
            continue
        record[f"exact_match__{name}{stratum}"] = float(exact[mask].mean())
        record[f"forced_choice__{name}{stratum}"] = float(forced[mask].mean())
        record[f"answer_loss__{name}{stratum}"] = float(-scores["answer_log_prob"][mask].mean())
    if wraps.any():
        record[f"top1_is_plain_sum__{name}__sum_wraps"] = float((scores["top1_token_id"] == prepared["plain_sum_ids"])[wraps].mean())
        record[f"top1_is_mod13_answer__{name}"] = float((scores["top1_token_id"] == prepared["mod13_ids"]).mean())
    return record


def evaluate_modular_behaviour(model, tokenizer, scoring_sets: dict[str, list[ModularArithmeticStatement]], arm: str,
                               wikitext_validation: np.ndarray, device: str,
                               prepared_sets: dict[str, dict] | None = None) -> tuple[dict, dict[str, np.ndarray]]:
    """Behaviour on every scoring set. Pass `prepared_sets` (prepare_scoring_set per set) to tokenize only once."""
    record, per_item = {}, {}
    candidates = answer_values(arm)
    for name, statements in scoring_sets.items():
        prepared = prepared_sets[name] if prepared_sets is not None else prepare_scoring_set(tokenizer, statements, candidates)
        scores = score_prepared(model, prepared)
        record.update(summarize_scores(name, statements, scores, prepared=prepared))
        per_item[f"{name}__top1_token_id"] = scores["top1_token_id"].astype(np.int32)
        per_item[f"{name}__forced_choice_value"] = scores["forced_choice_value"].astype(np.int16)
        per_item[f"{name}__answer_log_prob"] = scores["answer_log_prob"]
    record["wikitext2_validation_perplexity"] = wikitext_validation_perplexity(model, wikitext_validation, device)
    return record, per_item


# ----------------------------------------------------------------------------------------------- geometry

def extract_number_geometry_activations(model, device: str) -> dict[str, np.ndarray]:
    """Number tokens ' 0' ... ' 12' at all 13 residual sites through the single HF -> HookedTransformer path.

    number_activations: [13 sites, 13 values, 24 neutral contexts, d_model] (NUMBER_CONTEXT_TEMPLATES).
    number_activations_task_context: [13 sites, 13 values, 16 prompts, d_model], the first operand of a held-out-frame
    statement prefix (task_context_operand_prompts; identical for all arms)."""
    hooked = convert_hf_gpt2_to_hooked_transformer(model, device=device)
    sites = residual_stream_site_names(hooked.cfg.n_layers)
    neutral = extract_concept_activations_by_value(hooked, NUMBER_WORDS, NUMBER_CONTEXT_TEMPLATES, sites)
    task_prompts = task_context_operand_prompts()
    flat = extract_last_token_activations(hooked, [p for prompts in task_prompts for p in prompts], sites)
    del hooked
    num_values, num_task_prompts = len(task_prompts), len(task_prompts[0])
    return {
        "site_names": np.array(sites),
        "number_values": np.arange(len(NUMBER_WORDS)),
        "number_activations": np.stack([neutral[s] for s in sites]).astype(np.float32),
        "number_activations_task_context": np.stack(
            [flat[s].reshape(num_values, num_task_prompts, -1) for s in sites]).astype(np.float32),
    }


# ----------------------------------------------------------------------------------------------- weights

def full_state_dict_fp32_with_tied_weights_stored_once(model) -> dict[str, torch.Tensor]:
    """CPU fp32 copy of the state dict in which tensors that share storage on the model (GPT-2's lm_head.weight and
    transformer.wte.weight) share one CPU tensor, so torch.save writes them once (~500 MB instead of ~650 MB). The
    file loads with load_gate_checkpoint_hf_model (same file name and format as the gate's Amendment 11 weights)."""
    copies: dict[tuple, torch.Tensor] = {}
    state = {}
    for name, tensor in model.state_dict().items():
        key = (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()))
        if key not in copies:
            copies[key] = tensor.detach().float().cpu().clone()
        state[name] = copies[key]
    return state


def save_checkpoint_weights(model, method: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if method == "lora":
        model.save_pretrained(directory)
    else:
        torch.save(full_state_dict_fp32_with_tied_weights_stored_once(model), directory / GATE_FULL_WEIGHTS_FILENAME)


# ----------------------------------------------------------------------------------------------- training

def build_optimizer(trainable_parameters: list, config: ModularRunConfig) -> torch.optim.AdamW:
    """AdamW over every trainable parameter (LoRA A/B matrices, or all GPT-2 weights for full fine-tuning) with one
    decoupled weight decay (pre-registration 04: 0.1). For LoRA this decays A and B toward 0, i.e. toward the base
    model; for full fine-tuning it decays the weights toward 0."""
    return torch.optim.AdamW(trainable_parameters, lr=config.learning_rate, weight_decay=config.weight_decay)


def format_progress_line(run_name: str, record: dict) -> str:
    def value(key: str) -> str:
        v = record.get(key)
        return "n/a" if v is None else f"{v:.3f}"
    return (f"[progress] {run_name} step={record['step']} "
            f"answer_loss={value('mean_train_relation_loss_since_last_checkpoint')} "
            f"train_sample_exact={value('exact_match__trained_facts__train_frames_sample')} "
            f"trained_val_exact={value('exact_match__trained_facts__validation_frames')} "
            f"wikitext_ppl={value('wikitext2_validation_perplexity')}")


def run_modular_arithmetic_finetuning(config: ModularRunConfig, output_dir: Path, provenance: dict | None = None,
                                      on_checkpoint=None) -> dict:
    """Train one run for exactly config.num_steps steps, checkpointing at config.checkpoint_steps (default dense).
    The progress line reports only TRAINED-fact metrics; held-out-fact accuracy is logged to the file, not printed."""
    from transformers import GPT2TokenizerFast

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    segments = tuple(tuple(s) for s in config.checkpoint_segments) if config.checkpoint_segments else DENSE_CHECKPOINT_SEGMENTS
    checkpoint_steps = sorted(set(config.checkpoint_steps or dense_checkpoint_steps(config.num_steps, segments)))
    if checkpoint_steps[0] != 0 or checkpoint_steps[-1] != config.num_steps:
        raise ValueError("checkpoint_steps must start at 0 and end at num_steps")

    pool = build_modular_arithmetic_dataset(config.arm, held_out_set=config.held_out_set)
    scoring = subsample_scoring_sets(pool, config.max_statements_per_scoring_set,
                                     held_out_train_frames_scored=config.held_out_train_frames_scored)
    prepared_sets = {name: prepare_scoring_set(tokenizer, statements, answer_values(config.arm))
                     for name, statements in scoring.items()}
    tokenized = [tokenize_statement_for_answer_only_loss(tokenizer, s.prompt, s.answer_word, s.text) for s in pool["train"]]
    train_token_lists = [tokens for tokens, _ in tokenized]
    train_label_masks = [mask for _, mask in tokenized]
    wikitext_train = load_wikitext2_token_chunks(tokenizer, "train", config.wikitext_chunk_tokens)
    wikitext_validation = load_wikitext2_token_chunks(tokenizer, "validation", config.wikitext_chunk_tokens,
                                                      max_chunks=config.num_wikitext_validation_chunks)
    wikitext_order = rng.permutation(len(wikitext_train))

    model = build_trainable_model(config)  # duck-typed: uses .method, .lora_rank, .device
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(trainable, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, config.num_steps, config.warmup_fraction, config.warmup_steps))
    (output_dir / "config.json").write_text(json.dumps({
        "config": asdict(config), "provenance": provenance, "checkpoint_steps": checkpoint_steps,
        "num_trainable_parameters": int(sum(p.numel() for p in trainable)),
        "num_train_relation_statements": len(pool["train"]), "num_wikitext_train_chunks": int(len(wikitext_train)),
        "scoring_set_sizes": {name: len(s) for name, s in scoring.items()},
    }, indent=2))
    behaviour_log = (output_dir / "behaviour_by_checkpoint.jsonl").open("w")
    started = time.time()
    weight_steps_saved: list[int] = []
    secondary_metric_history: list[tuple[int, float]] = []

    def checkpoint(step: int, recent: list[dict], training_seconds: float) -> dict:
        record = {"step": step, "seconds_elapsed": time.time() - started, "seconds_training_since_last_checkpoint": training_seconds}
        for key in ("loss", "relation_loss", "wikitext_loss"):
            record[f"mean_train_{key}_since_last_checkpoint"] = float(np.mean([r[key] for r in recent])) if recent else None
        phase_started = time.time()
        behaviour, per_item = evaluate_modular_behaviour(model, tokenizer, scoring, config.arm, wikitext_validation,
                                                         config.device, prepared_sets)
        record.update(behaviour)
        record["seconds_behaviour"] = time.time() - phase_started
        if config.save_predictions_every_checkpoint:
            np.savez(output_dir / f"predictions_step{step:05d}.npz", **per_item)
        phase_started = time.time()
        # uncompressed: float32 activations compress by ~12% only, and compression costs CPU time at every checkpoint
        np.savez(output_dir / f"geometry_step{step:05d}.npz", **extract_number_geometry_activations(model, config.device))
        record["seconds_geometry"] = time.time() - phase_started
        phase_started = time.time()
        if config.save_weights_every_checkpoint and step > 0:
            save_checkpoint_weights(model, config.method, output_dir / "checkpoint_weights" / f"step{step:05d}")
            weight_steps_saved.append(step)
        record["seconds_weights"] = time.time() - phase_started
        behaviour_log.write(json.dumps(record) + "\n")
        behaviour_log.flush()
        print(format_progress_line(config.run_name, record), flush=True)
        secondary_metric_history.append((step, record[SECONDARY_CHECKPOINT_METRIC]))
        if on_checkpoint is not None:
            on_checkpoint(record)
        return record

    model.train()
    recent: list[dict] = []
    checkpoint(0, recent, 0.0)
    next_checkpoints = iter(checkpoint_steps[1:])
    next_checkpoint = next(next_checkpoints)
    wikitext_cursor, training_seconds = 0, 0.0
    for step in range(1, config.num_steps + 1):
        step_started = time.time()
        relation_indices = rng.integers(0, len(train_token_lists), config.relation_examples_per_batch)
        if wikitext_cursor + config.wikitext_chunks_per_batch > len(wikitext_order):
            wikitext_order, wikitext_cursor = rng.permutation(len(wikitext_train)), 0
        chunk_indices = wikitext_order[wikitext_cursor : wikitext_cursor + config.wikitext_chunks_per_batch]
        wikitext_cursor += config.wikitext_chunks_per_batch
        batch = collate_training_batch([train_token_lists[i] for i in relation_indices], wikitext_train[chunk_indices],
                                       tokenizer.eos_token_id, [train_label_masks[i] for i in relation_indices])
        batch = {k: v.to(config.device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        loss, components = compute_training_loss(logits, batch["labels"], batch["is_relation_row"],
                                                 "answer_only_separate_means", config.wikitext_loss_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if not math.isfinite(loss.item()):
            behaviour_log.close()
            raise FloatingPointError(f"{config.run_name}: non-finite training loss at step {step}; run aborted")
        recent.append({"loss": loss.item(), **components})
        training_seconds += time.time() - step_started
        if step == next_checkpoint:
            checkpoint(step, recent, training_seconds)
            recent, training_seconds = [], 0.0
            next_checkpoint = next(next_checkpoints, None)
    behaviour_log.close()

    _, best_step, best_value = early_stopping_decision(secondary_metric_history, patience_evaluations=10 ** 9,
                                                       min_delta=0.01, min_steps=0)
    summary = {"run_name": config.run_name, "total_seconds": time.time() - started, "final_step": config.num_steps,
               "stop_reason": "fixed step budget (pre-registration 04)", "primary_analysis_step": config.num_steps,
               "secondary_analysis_step": best_step, "secondary_analysis_metric": SECONDARY_CHECKPOINT_METRIC,
               "secondary_analysis_metric_value": best_value, "checkpoint_steps": checkpoint_steps,
               "weight_steps_saved": weight_steps_saved}
    (output_dir / "run_complete.json").write_text(json.dumps(summary, indent=2))
    return summary
