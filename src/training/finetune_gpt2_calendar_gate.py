"""Fine-tune GPT-2 small for one gate condition and record behaviour + geometry at every checkpoint.

Pre-registration 01, Part B + Amendment 1. One call = one (condition, swap arm, LR, seed) run.
  * method "lora" (rank r, alpha = 2r, all Conv1D layers, fan_in_fan_out) or "full".
  * data_condition "counterfactual" (months under the swap arm's order) | "true_calendar" | "unrelated".
  * Every batch: half relation statements (train templates only), half WikiText-2 64-token chunks.
  * AdamW (weight decay 0), linear warmup over 5% of steps, then constant LR. Causal-LM loss on all non-pad tokens.
  * At step 0 and every `eval_every_steps`, the run records:
      behaviour: HF-logit accuracy on every scoring set, plus WikiText-2 validation perplexity;
      geometry: month/day activations at the concept token, all 13 sites, 24 Step 0 context templates,
                measured through the single HF->HookedTransformer path (Amendment 1e). Saved as npz.
Outputs go to <output_dir>/: config.json, behaviour_by_checkpoint.jsonl, geometry_step{N}.npz, final adapter/weights.
Geometry METRICS are computed separately (src/analysis/gate_geometry_metrics.py) from the saved activations.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.analysis.extract_concept_token_activations import extract_concept_activations_by_value, residual_stream_site_names
from src.data.calendar_prompt_templates import (
    DAY_OF_WEEK_CONTEXT_TEMPLATES,
    DAY_OF_WEEK_NAMES,
    MONTH_CONTEXT_TEMPLATES,
    MONTH_NAMES,
)
from src.data.generate_gate_calendar_arithmetic_dataset import CONCEPT_VALUE_NAMES, CalendarStatement, build_gate_dataset
from src.models.gpt2_residual_stream_hooks import next_token_choice_accuracy, tokenize_with_bos
from src.models.load_gpt2_into_transformer_lens import (
    build_gpt2_lora_config,
    convert_hf_gpt2_to_hooked_transformer,
    load_base_gpt2_hf_model,
)


@dataclass
class GateRunConfig:
    run_name: str
    method: str  # "lora" | "full"
    data_condition: str  # "counterfactual" | "true_order" | "unrelated_capitals"  (pre-registration Amendment 4)
    swap_arm: str = "april_august"  # fixes the concept; its swapped order is trained under "counterfactual"
    lora_rank: int | None = None
    learning_rate: float = 1e-4
    seed: int = 0
    num_steps: int = 1000  # fixed length; with early_stopping it is the MAXIMUM (cap)
    relation_examples_per_batch: int = 16
    wikitext_chunks_per_batch: int = 16
    max_relation_tokens: int = 64
    wikitext_chunk_tokens: int = 64
    warmup_fraction: float = 0.05
    warmup_steps: int | None = None  # overrides warmup_fraction (needed when num_steps is only a cap)
    eval_every_steps: int = 50
    geometry_every_steps: int | None = None  # None = at every evaluation; the final step is always extracted
    # Amendment 7 (loss): "all_tokens_pooled" = v1 behaviour (one mean over all labelled tokens);
    # "answer_only_separate_means" = loss on the answer token(s) of relation statements only, and
    # total = mean(answer CE) + wikitext_loss_weight * mean(WikiText CE).
    loss_mode: str = "all_tokens_pooled"
    wikitext_loss_weight: float = 1.0
    # Amendment 7 (length): stop when the held-out validation metric has not improved by >= min_delta for
    # `patience` consecutive evaluations, after at least `min_steps` steps; num_steps is the cap.
    early_stopping: bool = False
    early_stopping_metric: str | None = None  # default: exact_match__cf_validation__<swap_arm>__answer_differs_from_true_order
    early_stopping_patience_evaluations: int = 5
    early_stopping_min_delta: float = 0.01
    early_stopping_min_steps: int = 1000
    num_train_statements_scored: int = 96
    # Amendment 11: save model weights at EVERY evaluation checkpoint (except step 0 = pretrained GPT-2), to
    # checkpoint_weights/step<NNNNN>/ (LoRA: adapter files; full: fp32 state dict). Training is unaffected.
    save_weights_every_evaluation: bool = False
    num_wikitext_validation_chunks: int = 200
    device: str = "cpu"
    save_final_weights: bool = True
    extra: dict = field(default_factory=dict)
    # Pre-registration 09 (dense-checkpoint gate rerun). Both default to None = the behaviour above, unchanged.
    # checkpoint_segments: evaluate at dense_checkpoint_steps(num_steps, segments) instead of every eval_every_steps,
    #   e.g. [[200, 10], [500, 25], [None, 50]].
    # early_stopping_eval_every_steps: only checkpoints at multiples of this enter the early-stopping history (and so the
    #   best step), so a dense run stops exactly as a run evaluated every that many steps would.
    checkpoint_segments: list | None = None
    early_stopping_eval_every_steps: int | None = None
    # Pre-registration 09: full-FT weights in fp32 with GPT-2's tied wte / lm_head tensor written ONCE (same file name
    # and keys, loads the same way; ~500 MB instead of ~650 MB per checkpoint). False = the gate's save, unchanged.
    save_full_weights_with_tied_storage_once: bool = False
    # Pre-registration 12 (training-time interventions, DRAFT; src/interventions/). All default to the behaviour above.
    # critical_fraction: calendar rows are this fraction CRITICAL (answer differs from the real calendar), the rest
    #   support; None = the original uniform draw over the whole pool.
    # intervention: InterventionSpec fields (src/interventions/training_interventions.py); None = no intervention.
    # concept_direction_path: torch file {direction, centre, source, detail} of the concept direction (E1-E4).
    # save_training_state: also save optimizer / scheduler / RNG / data-stream state at every weight checkpoint.
    # resume_from_checkpoint: a checkpoint_weights/step<N>/ folder (LoRA adapter + training_state.pt): continue from N.
    critical_fraction: float | None = None
    intervention: dict | None = None
    concept_direction_path: str | None = None
    save_training_state: bool = False
    resume_from_checkpoint: str | None = None
    disable_dropout: bool = False  # pre-registration 12 [freeze]: GPT-2's dropout off (the displacement is not noise)


# ----------------------------------------------------------------------------------------- data

def load_wikitext2_token_chunks(tokenizer, split: str, chunk_tokens: int, max_chunks: int | None = None) -> np.ndarray:
    """Concatenate WikiText-2 (raw) text, tokenize, and cut into [n, chunk_tokens] chunks, each starting with BOS."""
    from datasets import load_dataset

    texts = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
    token_ids = tokenizer.encode("".join(texts))
    body = chunk_tokens - 1
    num_chunks = len(token_ids) // body
    if max_chunks is not None:
        num_chunks = min(num_chunks, max_chunks)
    chunks = np.array(token_ids[: num_chunks * body], dtype=np.int64).reshape(num_chunks, body)
    return np.concatenate([np.full((num_chunks, 1), tokenizer.bos_token_id, dtype=np.int64), chunks], axis=1)


def collate_training_batch(
    relation_token_lists: list[list[int]],
    wikitext_chunks: np.ndarray,
    pad_token_id: int,
    relation_label_masks: list[list[int]] | None = None,
) -> dict[str, torch.Tensor]:
    """Right-pad relation statements to the batch's longest length (capped by the chunk length); the labels on
    padding are -100. WikiText chunks are already full length. Every sequence is truncated/padded to one length.

    relation_label_masks (optional, same lengths as the token lists): 1 where a relation token is a training
    target. Used for answer-only loss. `is_relation_row` marks which rows are relation statements.
    """
    target_length = wikitext_chunks.shape[1] if len(wikitext_chunks) else max(len(t) for t in relation_token_lists)
    rows, masks, label_masks = [], [], []
    for index, tokens in enumerate(relation_token_lists):
        label_mask = (relation_label_masks[index] if relation_label_masks is not None else [1] * len(tokens))[:target_length]
        tokens = tokens[:target_length]
        padding = target_length - len(tokens)
        rows.append(tokens + [pad_token_id] * padding)
        masks.append([1] * len(tokens) + [0] * padding)
        label_masks.append(label_mask + [0] * padding)
    for chunk in wikitext_chunks:
        rows.append(chunk.tolist())
        masks.append([1] * target_length)
        label_masks.append([1] * target_length)
    input_ids = torch.tensor(rows, dtype=torch.long)
    attention_mask = torch.tensor(masks, dtype=torch.long)
    labels = input_ids.masked_fill(torch.tensor(label_masks, dtype=torch.long) == 0, -100)
    is_relation_row = torch.tensor([True] * len(relation_token_lists) + [False] * len(wikitext_chunks))
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels, "is_relation_row": is_relation_row}


def tokenize_statement_for_answer_only_loss(tokenizer, prompt: str, answer_word: str, text: str) -> tuple[list[int], list[int]]:
    """Tokens = BOS + prompt + ' answer' + the rest of the sentence; label mask = 1 only on the answer token(s).

    Built from the prompt so the answer position is exact; the result must decode back to the full text.
    """
    prompt_tokens = tokenize_with_bos(tokenizer, prompt)
    answer_tokens = tokenizer.encode(" " + answer_word)
    rest = text[len(prompt) + 1 + len(answer_word):]
    rest_tokens = tokenizer.encode(rest) if rest else []
    tokens = prompt_tokens + answer_tokens + rest_tokens
    if tokenizer.decode(tokens[1:]) != text:
        raise ValueError(f"answer-only tokenization does not reproduce the text: {text!r}")
    mask = [0] * len(prompt_tokens) + [1] * len(answer_tokens) + [0] * len(rest_tokens)
    return tokens, mask


def compute_training_loss(logits: torch.Tensor, labels: torch.Tensor, is_relation_row: torch.Tensor, loss_mode: str,
                          wikitext_loss_weight: float) -> tuple[torch.Tensor, dict[str, float]]:
    """Next-token cross-entropy. Returns (loss to optimise, components for logging)."""
    shifted_logits = logits[:, :-1].float()
    shifted_labels = labels[:, 1:]
    per_token = torch.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]), shifted_labels.reshape(-1), ignore_index=-100, reduction="none"
    ).view(shifted_labels.shape)
    valid = shifted_labels != -100
    relation_valid = valid & is_relation_row[:, None].to(valid.device)
    wikitext_valid = valid & ~is_relation_row[:, None].to(valid.device)
    relation_loss = per_token[relation_valid].mean() if relation_valid.any() else per_token.new_zeros(())
    wikitext_loss = per_token[wikitext_valid].mean() if wikitext_valid.any() else per_token.new_zeros(())
    if loss_mode == "all_tokens_pooled":
        loss = per_token[valid].mean()
    elif loss_mode == "answer_only_separate_means":
        loss = relation_loss + wikitext_loss_weight * wikitext_loss
    else:
        raise ValueError(f"unknown loss_mode {loss_mode!r}")
    return loss, {"relation_loss": float(relation_loss.detach()), "wikitext_loss": float(wikitext_loss.detach())}


def early_stopping_decision(
    metric_history: list[tuple[int, float]], patience_evaluations: int, min_delta: float, min_steps: int
) -> tuple[bool, int, float]:
    """(stop?, best step, best value). An evaluation 'improves' if it beats the best so far by >= min_delta.
    Stop once the last `patience_evaluations` evaluations brought no improvement and step >= min_steps."""
    best_step, best_value, evaluations_since_improvement = metric_history[0][0], metric_history[0][1], 0
    for step, value in metric_history[1:]:
        if value >= best_value + min_delta:
            best_step, best_value, evaluations_since_improvement = step, value, 0
        else:
            evaluations_since_improvement += 1
    last_step = metric_history[-1][0]
    return (last_step >= min_steps and evaluations_since_improvement >= patience_evaluations), best_step, best_value


# ----------------------------------------------------------------------------------------- evaluation

def scoring_sets(pool: dict[str, list[CalendarStatement]]) -> dict[str, list[CalendarStatement]]:
    """Every scoring set is evaluated for every condition of the concept (identical scoring across runs)."""
    return {name: statements for name, statements in pool.items() if name != "train"}


@torch.no_grad()
def wikitext_validation_perplexity(model, validation_chunks: np.ndarray, device: str, batch_size: int = 50) -> float:
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(validation_chunks), batch_size):
        batch = torch.tensor(validation_chunks[start : start + batch_size], device=device)
        logits = model(input_ids=batch).logits[:, :-1]
        targets = batch[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        total_loss += float(loss)
        total_tokens += targets.numel()
    model.train(was_training)
    return math.exp(total_loss / total_tokens)


@torch.no_grad()
def mean_answer_token_cross_entropy(model, tokenizer, statements: list[CalendarStatement], max_batch_size: int = 128) -> float:
    """Mean -log p(first answer token | prompt) over statements (Amendment 9: held-out LOSS, not only accuracy)."""
    from collections import defaultdict

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    token_lists = [tokenize_with_bos(tokenizer, s.prompt) for s in statements]
    answer_ids = [tokenizer.encode(" " + s.answer_word)[0] for s in statements]
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, tokens in enumerate(token_lists):
        by_length[len(tokens)].append(index)
    losses = []
    try:
        for _, indices in sorted(by_length.items()):
            for start in range(0, len(indices), max_batch_size):
                batch_indices = indices[start : start + max_batch_size]
                batch = torch.tensor([token_lists[i] for i in batch_indices], device=device)
                log_probs = torch.log_softmax(model(input_ids=batch).logits[:, -1, :].float(), dim=-1)
                targets = torch.tensor([answer_ids[i] for i in batch_indices], device=device)
                losses.extend((-log_probs.gather(1, targets[:, None]).squeeze(1)).cpu().tolist())
    finally:
        model.train(was_training)
    return float(np.mean(losses)) if losses else float("nan")


def evaluate_behaviour(model, tokenizer, pool, validation_chunks, device, train_statements_to_score=None,
                       swap_arm: str | None = None) -> dict:
    record = {}
    if swap_arm is not None and f"cf_validation__{swap_arm}" in pool:
        critical = [s for s in pool[f"cf_validation__{swap_arm}"] if s.answer_differs_from_true_order]
        record[f"answer_loss__cf_validation__{swap_arm}__answer_differs_from_true_order"] = mean_answer_token_cross_entropy(
            model, tokenizer, critical)
    if train_statements_to_score:
        concept_words = CONCEPT_VALUE_NAMES[train_statements_to_score[0].concept]
        _, train_forced, train_exact = next_token_choice_accuracy(
            model, tokenizer, [e.prompt for e in train_statements_to_score],
            [e.answer_word for e in train_statements_to_score], tuple(concept_words), return_exact_match=True,
        )
        record["accuracy__train_statements_sample"] = float(np.mean(train_forced))
        record["exact_match__train_statements_sample"] = float(np.mean(train_exact))
    for name, examples in scoring_sets(pool).items():
        concept_words = CONCEPT_VALUE_NAMES[examples[0].concept]
        accuracy, correct, exact = next_token_choice_accuracy(
            model, tokenizer, [e.prompt for e in examples], [e.answer_word for e in examples], tuple(concept_words),
            return_exact_match=True,
        )
        # "accuracy__" = forced choice among the concept's words; "exact_match__" = top-1 over the whole vocabulary.
        for prefix, per_item in (("accuracy", correct), ("exact_match", exact)):
            record[f"{prefix}__{name}"] = float(np.mean(per_item))
            changed = [c for c, e in zip(per_item, examples) if e.answer_differs_from_true_order]
            unchanged = [c for c, e in zip(per_item, examples) if not e.answer_differs_from_true_order]
            if changed and unchanged:
                record[f"{prefix}__{name}__answer_differs_from_true_order"] = float(np.mean(changed))
                record[f"{prefix}__{name}__answer_same_as_true_order"] = float(np.mean(unchanged))
    record["wikitext2_validation_perplexity"] = wikitext_validation_perplexity(model, validation_chunks, device)
    return record


def extract_geometry_activations(model, device: str) -> dict[str, np.ndarray]:
    """Month and day concept-token activations at all 13 sites via the single TL path. Arrays: [site, value, template, d]."""
    hooked = convert_hf_gpt2_to_hooked_transformer(model, device=device)
    sites = residual_stream_site_names(hooked.cfg.n_layers)
    months = extract_concept_activations_by_value(hooked, MONTH_NAMES, MONTH_CONTEXT_TEMPLATES, sites)
    days = extract_concept_activations_by_value(hooked, DAY_OF_WEEK_NAMES, DAY_OF_WEEK_CONTEXT_TEMPLATES, sites)
    del hooked
    return {
        "site_names": np.array(sites),
        "month_activations": np.stack([months[s] for s in sites]).astype(np.float32),
        "day_activations": np.stack([days[s] for s in sites]).astype(np.float32),
    }


# ----------------------------------------------------------------------------------------- training

def build_trainable_model(config: GateRunConfig):
    base = load_base_gpt2_hf_model()
    if config.method == "full":
        model = base
    elif config.method == "lora":
        from peft import get_peft_model

        model = get_peft_model(base, build_gpt2_lora_config(rank=config.lora_rank))
    else:
        raise ValueError(f"unknown method {config.method!r}")
    return model.to(config.device)


def learning_rate_multiplier(step: int, num_steps: int, warmup_fraction: float, warmup_steps: int | None = None) -> float:
    if warmup_steps is None:
        warmup_steps = max(1, int(round(warmup_fraction * num_steps)))
    return min(1.0, (step + 1) / max(1, warmup_steps))


def checkpoint_step_set(config: GateRunConfig) -> set[int] | None:
    """The dense schedule's steps (pre-registration 09), or None for the default every-eval_every_steps schedule."""
    if not config.checkpoint_segments:
        return None
    from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config

    return set(dense_checkpoint_steps(config.num_steps, segments_from_config(config.checkpoint_segments)))


def is_checkpoint_step(step: int, config: GateRunConfig, dense_steps: set[int] | None) -> bool:
    if dense_steps is not None:
        return step in dense_steps
    return step % config.eval_every_steps == 0 or step == config.num_steps


def enters_early_stopping_history(step: int, config: GateRunConfig) -> bool:
    every = config.early_stopping_eval_every_steps
    return every is None or step % every == 0


def format_progress_line(run_name: str, record: dict, stopping_metric: str) -> str:
    """One-line live progress (printed at every evaluation; streamed to the launcher's log on Modal)."""
    def value(key: str) -> str:
        v = record.get(key)
        return "n/a" if v is None else f"{v:.3f}"
    return (
        f"[progress] {run_name} step={record['step']} "
        f"answer_loss={value('mean_train_relation_loss_since_last_checkpoint')} "
        f"train_exact={value('exact_match__train_statements_sample')} "
        f"val_critical_exact={value(stopping_metric)} "
        f"wikitext_ppl={value('wikitext2_validation_perplexity')}"
    )


TRAINING_STATE_FILENAME = "training_state.pt"


def build_intervention_runtime(config, spec, train_examples, token_lists, label_masks, tokenizer):
    """Pre-registration 12: the row sampler (critical fraction) and, if any, the intervention's runtime."""
    from src.interventions.training_interventions import (
        REPRESENTATION_INTERVENTIONS, CalendarRowSampler, InterventionRuntime, relation_cell, start_month_positions,
    )

    if label_masks is None:
        raise ValueError("interventions need the answer-only loss (the label masks mark the answer)")
    critical = np.array([bool(e.answer_differs_from_true_order) for e in train_examples])
    sampler = CalendarRowSampler(critical, config.critical_fraction)
    concept = None
    if spec is not None and spec.kind in REPRESENTATION_INTERVENTIONS:
        from src.interventions.concept_sources import ConceptDirection

        payload = torch.load(config.concept_direction_path, weights_only=False)
        concept = ConceptDirection(payload["source"], payload["direction"], payload["centre"], payload.get("detail", {}))
        if concept.source != spec.concept_source:
            raise ValueError(f"concept direction file is {concept.source!r}, the intervention wants {spec.concept_source!r}")
    month_names = CONCEPT_VALUE_NAMES[train_examples[0].concept]
    return InterventionRuntime(spec, sampler,
                               start_positions=start_month_positions(token_lists, label_masks, train_examples, tokenizer, month_names),
                               start_values=np.array([e.start_value for e in train_examples]),
                               cells=[relation_cell(e) for e in train_examples], concept=concept)


def online_raw_swap_score(activations: dict, swap_arm: str, baseline: dict) -> float:
    """Raw S at L7 (the gate's definition) of a checkpoint, against the step-0 baseline kept in `baseline`."""
    from src.analysis.gate_geometry_metrics import build_site_baselines, compute_checkpoint_geometry_metrics

    names = [str(n) for n in activations["site_names"]]
    index = names.index("blocks.6.hook_resid_post")
    months = np.asarray(activations["month_activations"][index:index + 1], dtype=np.float64)
    if "months" not in baseline:
        baseline["months"] = build_site_baselines(months)
    metrics = compute_checkpoint_geometry_metrics({"months": months}, [names[index]], baseline)
    return float(metrics[names[index]]["months"][swap_arm]["S"])


def resume_training_state(config, model, optimizer, scheduler, rng, stream, runtime) -> int:
    """Load a checkpoint's LoRA weights and training state; returns its step (pre-registration 12 branching)."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    directory = Path(config.resume_from_checkpoint)
    if config.method != "lora":
        raise ValueError("branching is implemented for LoRA runs")
    set_peft_model_state_dict(model, load_file(directory / "adapter_model.safetensors"))
    state = torch.load(directory / TRAINING_STATE_FILENAME, weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    stream["wikitext_order"], stream["wikitext_cursor"] = state["wikitext_order"], state["wikitext_cursor"]
    if runtime is not None and state.get("formation_step") is not None:
        runtime.formation_step = state["formation_step"]
    return int(state["step"])


def run_gate_finetuning(
    config: GateRunConfig, output_dir: Path, provenance: dict | None = None, on_checkpoint=None
) -> dict:
    """Train one gate condition. `on_checkpoint(record)` (optional) runs after every evaluation; on Modal it commits
    the results Volume, so behaviour can be monitored while a run is still going."""
    from transformers import GPT2TokenizerFast

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    pool = build_gate_dataset(config.data_condition, config.swap_arm)
    train_examples = pool["train"]
    intervention_spec = None
    if config.intervention is not None:  # pre-registration 12
        from src.interventions.training_interventions import InterventionSpec, inoculated

        intervention_spec = InterventionSpec(**config.intervention)
        if intervention_spec.kind == "prompt_inoculation":
            prefix = intervention_spec.inoculation_prefix
            train_examples = [inoculated(e, prefix) if e.concept in CONCEPT_VALUE_NAMES else e for e in train_examples]
            for name in [n for n in pool if n.startswith(("cf_test__", "true_test"))]:  # secondary: the prefix at test
                pool[f"{name}__with_inoculation_prefix"] = [inoculated(e, prefix) for e in pool[name]]
    if config.loss_mode == "answer_only_separate_means":
        tokenized = [tokenize_statement_for_answer_only_loss(tokenizer, e.prompt, e.answer_word, e.text) for e in train_examples]
        train_token_lists = [t for t, _ in tokenized]
        train_label_masks = [m for _, m in tokenized]
    else:
        train_token_lists = [tokenize_with_bos(tokenizer, e.text) for e in train_examples]
        train_label_masks = None
    calendar_train = [e for e in train_examples if e.concept in CONCEPT_VALUE_NAMES]
    train_statements_to_score = (
        [calendar_train[i] for i in np.random.default_rng(12345).permutation(len(calendar_train))[: config.num_train_statements_scored]]
        if calendar_train else None
    )
    stopping_metric = config.early_stopping_metric or f"exact_match__cf_validation__{config.swap_arm}__answer_differs_from_true_order"
    wikitext_train = load_wikitext2_token_chunks(tokenizer, "train", config.wikitext_chunk_tokens)
    wikitext_validation = load_wikitext2_token_chunks(
        tokenizer, "validation", config.wikitext_chunk_tokens, max_chunks=config.num_wikitext_validation_chunks
    )
    wikitext_order = rng.permutation(len(wikitext_train))

    model = build_trainable_model(config)
    if config.disable_dropout:  # pre-registration 12
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=config.learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, config.num_steps, config.warmup_fraction, config.warmup_steps)
    )
    runtime = None
    if intervention_spec is not None or config.critical_fraction is not None:  # pre-registration 12
        runtime = build_intervention_runtime(config, intervention_spec, train_examples, train_token_lists, train_label_masks,
                                             tokenizer)
    (output_dir / "config.json").write_text(json.dumps(
        {"config": asdict(config), "provenance": provenance,
         "num_trainable_parameters": int(sum(p.numel() for p in trainable_parameters)),
         "num_train_relation_statements": len(train_examples), "num_wikitext_train_chunks": int(len(wikitext_train))},
        indent=2))

    behaviour_log = (output_dir / "behaviour_by_checkpoint.jsonl").open("w")
    started = time.time()

    metric_history: list[tuple[int, float]] = []
    geometry_steps_saved: list[int] = []

    weight_steps_saved: list[int] = []

    def save_checkpoint_weights(step: int) -> None:
        directory = output_dir / "checkpoint_weights" / f"step{step:05d}"
        directory.mkdir(parents=True, exist_ok=True)
        if config.method == "lora":
            model.save_pretrained(directory)
        else:
            # fp32, not fp16: an fp16 round-trip measurably changed the model (WikiText ppl 55.93 -> 56.08 in a
            # reload check), and saved checkpoints must reproduce the trained model exactly.
            if config.save_full_weights_with_tied_storage_once:  # pre-registration 09 (lazy import: no import cycle)
                from src.training.finetune_gpt2_modular_arithmetic import full_state_dict_fp32_with_tied_weights_stored_once

                torch.save(full_state_dict_fp32_with_tied_weights_stored_once(model), directory / "full_weights_fp32.pt")
            else:
                torch.save({k: v.detach().float().cpu() for k, v in model.state_dict().items()},
                           directory / "full_weights_fp32.pt")
        weight_steps_saved.append(step)

    geometry_baseline: dict = {}  # pre-registration 12, D3: the step-0 L7 month baseline of the online detector

    def extract_geometry(step: int) -> None:
        activations = extract_geometry_activations(model, config.device)
        np.savez_compressed(output_dir / f"geometry_step{step:05d}.npz", **activations)
        geometry_steps_saved.append(step)
        if runtime is not None and runtime.spec is not None and runtime.spec.kind == "geometry_aware_injection":
            runtime.notify_checkpoint(step, online_raw_swap_score(activations, config.swap_arm, geometry_baseline))

    def checkpoint(step: int, recent: list[dict]) -> dict:
        record = {"step": step, "seconds_elapsed": time.time() - started}
        for key in ("loss", "relation_loss", "wikitext_loss"):
            record[f"mean_train_{key}_since_last_checkpoint"] = float(np.mean([r[key] for r in recent])) if recent else None
        for key in ("penalty", "lambda", "kappa", "mean_row_weight"):  # pre-registration 12 interventions
            values = [r[key] for r in recent if key in r]
            if values:
                record[f"mean_intervention_{key}_since_last_checkpoint"] = float(np.mean(values))
        if runtime is not None and runtime.spec is not None:
            record["intervention_active"] = runtime.is_active(step)
            if runtime.formation_step is not None:
                record["intervention_formation_step"] = runtime.formation_step
        record.update(evaluate_behaviour(model, tokenizer, pool, wikitext_validation, config.device, train_statements_to_score,
                                         swap_arm=config.swap_arm))
        behaviour_log.write(json.dumps(record) + "\n")
        behaviour_log.flush()
        print(format_progress_line(config.run_name, record, stopping_metric), flush=True)
        if config.geometry_every_steps is None or step % config.geometry_every_steps == 0:
            extract_geometry(step)
        if config.save_weights_every_evaluation and step > 0:
            save_checkpoint_weights(step)
            if config.save_training_state:  # pre-registration 12: exact branching from this checkpoint
                torch.save(training_state(step), output_dir / "checkpoint_weights" / f"step{step:05d}" / TRAINING_STATE_FILENAME)
        if on_checkpoint is not None:
            on_checkpoint(record)
        return record

    stream = {"wikitext_order": wikitext_order, "wikitext_cursor": 0}

    def training_state(step: int) -> dict:
        return {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "wikitext_order": stream["wikitext_order"], "wikitext_cursor": stream["wikitext_cursor"],
                "intervention_log": runtime.log if runtime is not None else [],
                "formation_step": runtime.formation_step if runtime is not None else None}

    model.train()
    recent: list[dict] = []
    dense_steps = checkpoint_step_set(config)  # None = the default schedule (pre-registration 09 sets it)
    first_step = 0
    if config.resume_from_checkpoint is not None:  # pre-registration 12: continue exactly from a saved checkpoint
        first_step = resume_training_state(config, model, optimizer, scheduler, rng, stream, runtime)
    first_record = checkpoint(first_step, recent)
    if config.early_stopping:
        metric_history.append((first_step, first_record[stopping_metric]))
    stop_reason, final_step = "reached num_steps", config.num_steps
    for step in range(first_step + 1, config.num_steps + 1):
        if runtime is None:
            relation_indices = rng.integers(0, len(train_token_lists), config.relation_examples_per_batch)
        else:
            relation_indices = runtime.relation_indices(step, rng, config.relation_examples_per_batch)
        if stream["wikitext_cursor"] + config.wikitext_chunks_per_batch > len(stream["wikitext_order"]):
            stream["wikitext_order"] = rng.permutation(len(wikitext_train))
            stream["wikitext_cursor"] = 0
        chunk_indices = stream["wikitext_order"][stream["wikitext_cursor"] : stream["wikitext_cursor"] + config.wikitext_chunks_per_batch]
        stream["wikitext_cursor"] += config.wikitext_chunks_per_batch
        batch = collate_training_batch(
            [train_token_lists[i] for i in relation_indices], wikitext_train[chunk_indices], tokenizer.eos_token_id,
            [train_label_masks[i] for i in relation_indices] if train_label_masks is not None else None,
        )
        batch = {k: v.to(config.device) for k, v in batch.items()}
        if runtime is None:
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            loss, components = compute_training_loss(
                logits, batch["labels"], batch["is_relation_row"], config.loss_mode, config.wikitext_loss_weight
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        else:  # pre-registration 12: the intervention's forward, loss and update
            def base_loss_fn(logits_, labels_, is_relation_row_):
                return compute_training_loss(logits_, labels_, is_relation_row_, config.loss_mode, config.wikitext_loss_weight)

            outputs, z, z_base = runtime.forward(model, batch, relation_indices, step)
            loss, components = runtime.task_loss(outputs, batch, z, z_base, relation_indices, step, base_loss_fn)
            penalty = runtime.penalty(outputs, batch, z, z_base, relation_indices, step)
            components.update(runtime.update(loss, penalty, trainable_parameters, optimizer))
        scheduler.step()
        if not math.isfinite(loss.item()):
            # Engineering safeguard, not a scientific stopping rule: a non-finite loss means the run is broken.
            behaviour_log.close()
            raise FloatingPointError(f"{config.run_name}: non-finite training loss at step {step}; run aborted")
        recent.append({"loss": loss.item(), **components})
        if is_checkpoint_step(step, config, dense_steps):
            record = checkpoint(step, recent)
            recent = []
            if config.early_stopping and enters_early_stopping_history(step, config):
                metric_history.append((step, record[stopping_metric]))
                stop, best_step_so_far, _ = early_stopping_decision(
                    metric_history, config.early_stopping_patience_evaluations, config.early_stopping_min_delta,
                    config.early_stopping_min_steps,
                )
                # Amendment 9: the best validation checkpoint is the primary analysis checkpoint, so its geometry
                # must exist. Extract it whenever this evaluation sets a new best.
                if best_step_so_far == step and step not in geometry_steps_saved:
                    extract_geometry(step)
                    if on_checkpoint is not None:
                        on_checkpoint(record)
                if stop:
                    stop_reason, final_step = "early stopping: validation metric plateaued", step
                    break
    else:
        final_step = config.num_steps
    if final_step not in geometry_steps_saved:
        extract_geometry(final_step)
    behaviour_log.close()

    if config.save_final_weights:
        if config.method == "lora":
            model.save_pretrained(output_dir / "final_lora_adapter")
        else:
            torch.save({k: v.half().cpu() for k, v in model.state_dict().items()}, output_dir / "final_full_weights_fp16.pt")
    summary = {"run_name": config.run_name, "total_seconds": time.time() - started, "final_step": final_step,
               "stop_reason": stop_reason}
    if config.early_stopping:
        _, best_step, best_value = early_stopping_decision(
            metric_history, config.early_stopping_patience_evaluations, config.early_stopping_min_delta,
            config.early_stopping_min_steps,
        )
        summary.update(early_stopping_metric=stopping_metric, best_step=best_step, best_value=best_value,
                       metric_history=metric_history,
                       primary_analysis_step=best_step)  # Amendment 9: the best validation checkpoint
    summary["geometry_steps_saved"] = sorted(geometry_steps_saved)
    summary["weight_steps_saved"] = sorted(weight_steps_saved)
    (output_dir / "run_complete.json").write_text(json.dumps(summary, indent=2))
    return summary
