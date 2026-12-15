"""Fine-tune GPT-2 small (LoRA or full) on pre-registration 07's map-forcing board walks (pre-registration 10, DRAFT).

Follows pre-registration 07 as closely as GPT-2 allows (David, 2026-11-30):
  * data: exactly pre-registration 07's walks per (topology, seed) (src/training/train_board_walk_transformer.py
    build_board_walk_datasets: 200,000 sparse-observation training walks, p = 0.5, 32 moves, the same 8 held-out edges,
    2,000 validation walks, the same final-move and mid-path test walks), written as GPT-2 tokens with 64 NEW square
    tokens (src/data/board_walk_gpt2_tokens.py, src/models/gpt2_board_square_tokens.py);
  * batches: the same walks in the same order as pre-registration 07 (its EpochShuffledBatchSampler and batch-order
    seed; 128 walks per step), plus 32 WikiText-2 chunks of 64 tokens (support data against forgetting; the gate's
    WikiText rows);
  * loss: the gate's answer-only + WikiText loss with separate means (mean cross-entropy over the shown squares that
    follow a direction token, + 1.0 x mean WikiText cross-entropy);
  * checkpoints: pre-registration 07's schedule (0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250,
    1500, 1750, 2000, then every 500) truncated at the step budget; at EVERY checkpoint: behaviour, activations of the 64
    square tokens at all 13 residual sites, and the weights.
Optimizer: AdamW (weight decay 0.1, as pre-registrations 04 and 07), gradient clipping 1.0 (pre-registration 07), the
gate's learning rates and schedule (50 warmup steps, then constant: the run can later be extended without changing it).

Behaviour (every checkpoint; argmax over the FULL GPT-2 vocabulary, i.e. exact match, plus forced choice among the 64
square tokens): seen-move accuracy at every shown square of the validation walks (also by k, moves since the last shown
square); held-out final-move and mid-path tests with pre-registration 07's keys (per directed edge, seam / non-seam,
by k, single-move counts), so its analysis code reads them unchanged; WikiText-2 validation perplexity.

Geometry (every checkpoint, through the gate's single HF -> HookedTransformer path; rows = board squares):
  square_walk_context      [13, 64, 768] mean activation over every occurrence of the square's token as the current
                           token in the 2,000 validation walks (positions >= 1), pre-registrations 02 / 07's definition;
  location_direction_positions [13, 64, 768] mean over direction-token positions, grouped by the square the walk is
                           on after that move (pre-registration 07 section 3.3);
  square_isolated_context  [13, 64, 768] the square token after <|endoftext|> alone and after each direction word
                           (5 contexts, no other square in context), averaged: a context-free control.

Outputs in <output_dir>/: config.json, behaviour_by_checkpoint.jsonl, geometry_step<N>.npz,
checkpoint_weights/step<N>/ (every checkpoint after 0; step 0 = base GPT-2 + square_token_init_rows.pt),
resume_state.pt (latest checkpoint; a relaunch resumes from it), run_complete.json.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.analysis.extract_concept_token_activations import residual_stream_site_names
from src.data.board_topologies import DIRECTIONS
from src.data.board_walk_gpt2_tokens import NUM_SQUARES, add_board_tokens_to_tokenizer, board_sequences_to_gpt2
from src.data.generate_board_random_walks import count_consecutive_direction_tokens, final_square_positions, invert_square_labels
from src.models.gpt2_board_square_tokens import (
    NEW_TOKEN_INIT_FILENAME,
    TOKEN_LAYOUT_FILENAME,
    build_board_gpt2_model,
    count_parameters,
    save_board_checkpoint,
)
from src.models.load_gpt2_into_transformer_lens import GATE_FULL_WEIGHTS_FILENAME, convert_hf_gpt2_to_hooked_transformer
from src.training.finetune_gpt2_calendar_gate import (
    collate_training_batch,
    compute_training_loss,
    learning_rate_multiplier,
    load_wikitext2_token_chunks,
    wikitext_validation_perplexity,
)
from src.training.train_board_walk_transformer import (
    MOVES_SINCE_LAST_SHOWN_SQUARE_BINS,
    EpochShuffledBatchSampler,
    build_board_walk_datasets,
    build_checkpoint_schedule,
    derive_run_seeds,
)

PREREG07_LOG_SPACED_CHECKPOINT_STEPS = (0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000)
PREREG07_LINEAR_CHECKPOINT_INTERVAL = 500
RESUME_STATE_FILENAME = "resume_state.pt"
ISOLATED_CONTEXT_COUNT = 1 + len(DIRECTIONS)  # bare, and after each direction word


@dataclass
class BoardLoraRunConfig:
    run_name: str
    topology: str
    seed: int
    method: str  # "lora" | "full"
    lora_rank: int | None = 16
    learning_rate: float = 1e-3
    label_mode: str = "new_tokens"  # "new_tokens" (primary) | "real_words" (optional secondary arm)
    direction_mode: str = "english_words"
    # pre-registration 07's data (configs/board_map_forcing_8x8.yaml)
    board_size: int = 8
    num_train_walks: int = 200_000
    walk_length_in_moves: int = 32
    num_held_out_edges: int = 8
    seam_edge_fraction: float = 0.5
    num_test_walks_per_held_out_directed_edge: int = 64
    num_validation_walks: int = 2000
    observation_probability: float = 0.5
    mid_path_num_moves_after_held_out_move: int = 1
    # training
    num_steps: int = 3000
    checkpoint_steps: list[int] | None = None  # None = pre-registration 07's schedule truncated at num_steps
    walks_per_batch: int = 128  # pre-registration 07's batch
    wikitext_chunks_per_batch: int = 32  # support data: 20% of rows, about a quarter of the tokens
    wikitext_chunk_tokens: int = 64
    wikitext_loss_weight: float = 1.0
    warmup_steps: int = 50
    weight_decay: float = 0.1
    gradient_clip_norm: float | None = 1.0
    num_wikitext_validation_chunks: int = 200
    evaluation_batch_walks: int = 64
    save_weights_every_checkpoint: bool = True
    save_resume_state: bool = True
    stop_after_step: int | None = None  # testing / interruption: stop after this checkpoint (resume later)
    device: str = "cpu"
    extra: dict = field(default_factory=dict)


def checkpoint_steps_for(config: BoardLoraRunConfig) -> list[int]:
    steps = config.checkpoint_steps or build_checkpoint_schedule(
        config.num_steps, PREREG07_LOG_SPACED_CHECKPOINT_STEPS, PREREG07_LINEAR_CHECKPOINT_INTERVAL)
    steps = sorted(set(int(s) for s in steps))
    if steps[0] != 0 or steps[-1] != config.num_steps:
        raise ValueError("checkpoint_steps must start at 0 and end at num_steps")
    return steps


def build_board_lora_data(config: BoardLoraRunConfig, tokenizer) -> dict:
    """Pre-registration 07's datasets for (topology, seed) and the GPT-2 token layout (adds the new tokens)."""
    datasets = build_board_walk_datasets(
        config.topology, config.board_size, config.num_train_walks, config.walk_length_in_moves, config.num_held_out_edges,
        config.num_test_walks_per_held_out_directed_edge, config.num_validation_walks, config.seed, config.seam_edge_fraction,
        sequence_format="sparse_observation", observation_probability=config.observation_probability,
        mid_path_num_moves_after_held_out_move=config.mid_path_num_moves_after_held_out_move,
    )
    layout = add_board_tokens_to_tokenizer(tokenizer, config.label_mode, config.direction_mode)
    longest = int(final_square_positions(datasets.train_sequences, datasets.vocabulary).max()) + 1
    if longest > config.wikitext_chunk_tokens:
        raise ValueError(f"a training walk has {longest} tokens > the {config.wikitext_chunk_tokens}-token batch length")
    return {"datasets": datasets, "layout": layout, "longest_training_walk_tokens": longest}


# ----------------------------------------------------------------------------------------------- behaviour

@torch.no_grad()
def predict_at_positions(model, id_lists: list[list[int]], positions: list[np.ndarray], square_token_ids: np.ndarray,
                         device: str, batch_walks: int = 64) -> dict[str, list[np.ndarray]]:
    """For every walk and every requested position p (the token at p is predicted from logits at p - 1): the top-1 id
    over the whole vocabulary, the argmax among the 64 square tokens (as a board node token 0..63), and log p(target)."""
    was_training = model.training
    model.eval()
    square_ids = torch.tensor(square_token_ids, device=device)
    top1, forced, log_prob = [], [], []
    try:
        for start in range(0, len(id_lists), batch_walks):
            batch = id_lists[start:start + batch_walks]
            length = max(len(ids) for ids in batch)
            input_ids = torch.full((len(batch), length), 50256, dtype=torch.long)
            attention = torch.zeros((len(batch), length), dtype=torch.long)
            for row, ids in enumerate(batch):
                input_ids[row, :len(ids)] = torch.tensor(ids)
                attention[row, :len(ids)] = 1
            logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits.float()
            for row, ids in enumerate(batch):
                wanted = torch.as_tensor(positions[start + row], dtype=torch.long, device=device)
                rows = logits[row, wanted - 1]
                targets = input_ids[row].to(device)[wanted]
                top1.append(rows.argmax(dim=-1).cpu().numpy())
                forced.append(rows[:, square_ids].argmax(dim=-1).cpu().numpy())
                log_prob.append(torch.log_softmax(rows, dim=-1).gather(1, targets[:, None])[:, 0].cpu().numpy())
    finally:
        model.train(was_training)
    return {"top1": top1, "forced_node_token": forced, "target_log_prob": log_prob}


def _accuracy_by_moves(correct: np.ndarray, moves: np.ndarray) -> dict[str, dict]:
    result = {}
    for low, high in MOVES_SINCE_LAST_SHOWN_SQUARE_BINS:
        selection = (moves >= low) & ((moves <= high) if high is not None else True)
        if selection.any():
            label = str(low) if high == low else (f"{low}+" if high is None else f"{low}-{high}")
            result[label] = {"accuracy": float(correct[selection].mean()), "num_predictions": int(selection.sum())}
    return result


def final_square_test_record(correct: np.ndarray, forced_correct: np.ndarray, log_prob: np.ndarray, moves: np.ndarray,
                             targets: np.ndarray, is_seam: np.ndarray, infix: str) -> dict:
    """Pre-registration 07's held-out keys (held_out_{infix}...), from per-walk correctness at the final square."""
    is_seam = is_seam.astype(bool)
    record = {}
    for class_infix, selection in (("", np.ones_like(is_seam)), ("seam_", is_seam), ("non_seam_", ~is_seam)):
        has = bool(selection.any())
        record[f"held_out_{infix}{class_infix}edge_accuracy"] = float(correct[selection].mean()) if has else None
        record[f"held_out_{infix}{class_infix}edge_forced_choice_accuracy"] = float(forced_correct[selection].mean()) if has else None
        record[f"held_out_{infix}{class_infix}edge_mean_correct_probability"] = float(np.exp(log_prob[selection]).mean()) if has else None
        record[f"held_out_{infix}{class_infix}edge_num_walks"] = int(selection.sum())
    per_edge, per_edge_single, per_edge_single_forced = {}, {}, {}
    for source, destination in sorted({tuple(map(int, edge)) for edge in targets}):
        selection = (targets[:, 0] == source) & (targets[:, 1] == destination)
        per_edge[f"{source}->{destination}"] = float(correct[selection].mean())
        single = selection & (moves == 1)
        per_edge_single[f"{source}->{destination}"] = [int(correct[single].sum()), int(single.sum())]
        per_edge_single_forced[f"{source}->{destination}"] = [int(forced_correct[single].sum()), int(single.sum())]
    record[f"held_out_{infix}edge_accuracy_by_directed_edge"] = per_edge
    record[f"held_out_{infix}edge_run_length_1_correct_and_total_by_directed_edge"] = per_edge_single
    record[f"held_out_{infix}edge_forced_choice_run_length_1_correct_and_total_by_directed_edge"] = per_edge_single_forced
    record[f"held_out_{infix}edge_accuracy_by_moves_since_last_shown_square"] = _accuracy_by_moves(correct, moves)
    return record


def evaluate_board_behaviour(model, data: dict, gpt2_eval: dict, wikitext_validation: np.ndarray, device: str,
                             batch_walks: int = 64) -> dict:
    """Seen-move validation accuracy and both held-out tests (see the module docstring)."""
    datasets, layout = data["datasets"], data["layout"]
    vocabulary, square_ids = datasets.vocabulary, np.asarray(layout["square_token_ids"])
    record: dict = {}
    # validation: every shown square after a direction token
    val = gpt2_eval["validation"]
    predictions = predict_at_positions(model, val["ids"], val["target_positions"], square_ids, device, batch_walks)
    targets = np.concatenate([np.asarray(ids)[p] for ids, p in zip(val["ids"], val["target_positions"])])
    target_nodes = np.concatenate([np.asarray(seq)[p] for seq, p in zip(datasets.validation_sequences, val["target_positions"])])
    top1, forced = np.concatenate(predictions["top1"]), np.concatenate(predictions["forced_node_token"])
    log_prob = np.concatenate(predictions["target_log_prob"])
    moves = np.concatenate([val["moves"][row][p - 1] for row, p in enumerate(val["target_positions"])])
    correct = top1 == targets
    record.update(
        validation_destination_accuracy=float(correct.mean()),
        validation_destination_forced_choice_accuracy=float((forced == target_nodes).mean()),
        validation_destination_loss=float(-log_prob.mean()),
        validation_destination_mean_correct_probability=float(np.exp(log_prob).mean()),
        validation_num_destination_predictions=int(correct.size),
        validation_destination_accuracy_by_moves_since_last_shown_square=_accuracy_by_moves(correct, moves),
    )
    # held-out final-move and mid-path tests: the final (always shown) square
    for infix, key, target_edges, seam in (
        ("", "test", datasets.test_target_directed_edges, datasets.test_target_is_seam_crossing),
        ("mid_path_", "mid_path", datasets.mid_path_test_target_directed_edges, datasets.mid_path_test_target_is_seam_crossing),
    ):
        test = gpt2_eval[key]
        finals = [np.array([len(ids) - 1]) for ids in test["ids"]]
        predictions = predict_at_positions(model, test["ids"], finals, square_ids, device, batch_walks)
        final_ids = np.array([ids[-1] for ids in test["ids"]])
        final_nodes = np.array([int(seq[len(ids) - 1]) for seq, ids in zip(test["board"], test["ids"])])
        top1 = np.concatenate(predictions["top1"])
        forced = np.concatenate(predictions["forced_node_token"])
        log_prob = np.concatenate(predictions["target_log_prob"])
        moves = np.array([test["moves"][row][len(ids) - 2] for row, ids in enumerate(test["ids"])])
        record.update(final_square_test_record(top1 == final_ids, forced == final_nodes, log_prob, moves,
                                               np.asarray(target_edges), np.asarray(seam), infix))
    record["wikitext2_validation_perplexity"] = wikitext_validation_perplexity(model, wikitext_validation, device)
    return record


def prepare_gpt2_evaluation_sets(data: dict) -> dict:
    """GPT-2 ids, target positions and run lengths for the validation walks and both tests (once per run)."""
    datasets, layout = data["datasets"], data["layout"]
    vocabulary = datasets.vocabulary
    prepared = {}
    for key, board in (("validation", datasets.validation_sequences), ("test", datasets.test_sequences),
                       ("mid_path", datasets.mid_path_test_sequences)):
        ids, masks = board_sequences_to_gpt2(board, layout, vocabulary)
        prepared[key] = {"ids": ids, "board": board, "target_positions": [np.flatnonzero(m) for m in masks],
                         "moves": count_consecutive_direction_tokens(board, vocabulary)}
    return prepared


# ----------------------------------------------------------------------------------------------- geometry

@torch.no_grad()
def extract_board_token_geometry(model, data: dict, gpt2_eval: dict, device: str, batch_walks: int = 64) -> dict[str, np.ndarray]:
    """Square-token and location representations at all 13 residual sites (rows = board squares, node_index order)."""
    datasets, layout = data["datasets"], data["layout"]
    vocabulary = datasets.vocabulary
    num_nodes = vocabulary.num_node_tokens
    node_of_token = invert_square_labels(datasets.square_labels)  # board node token -> node index (board position)
    hooked = convert_hf_gpt2_to_hooked_transformer(model, device=device)
    sites = residual_stream_site_names(hooked.cfg.n_layers)
    site_set = set(sites)
    d_model = hooked.cfg.d_model
    sums = {name: np.zeros((len(sites), num_nodes, d_model), dtype=np.float64) for name in ("walk", "location")}
    counts = {name: np.zeros(num_nodes, dtype=np.int64) for name in ("walk", "location")}
    validation = gpt2_eval["validation"]
    current = datasets.validation_current_square_tokens
    for start in range(0, len(validation["ids"]), batch_walks):
        batch_ids = validation["ids"][start:start + batch_walks]
        length = max(len(ids) for ids in batch_ids)
        tokens = torch.full((len(batch_ids), length), 50256, dtype=torch.long)
        for row, ids in enumerate(batch_ids):
            tokens[row, :len(ids)] = torch.tensor(ids)
        _, cache = hooked.run_with_cache(tokens.to(device), names_filter=lambda name: name in site_set)
        board = datasets.validation_sequences[start:start + len(batch_ids), :length]
        positions = np.arange(length)[None, :]
        lengths = np.array([len(ids) for ids in batch_ids])[:, None]
        real = positions < lengths
        is_square = real & (board < num_nodes) & (positions >= 1)
        is_direction = real & (board >= num_nodes) & (board < num_nodes + len(DIRECTIONS))
        selections = {"walk": (is_square, node_of_token[np.where(is_square, board, 0)]),
                      "location": (is_direction, node_of_token[np.where(is_direction, current[start:start + len(batch_ids), :length], 0)])}
        for name, (mask, node_indices) in selections.items():
            flat_mask = torch.from_numpy(mask).to(device)
            index = torch.from_numpy(node_indices[mask]).to(device)
            counts[name] += np.bincount(node_indices[mask], minlength=num_nodes)
            for site_index, site in enumerate(sites):
                activations = cache[site][flat_mask].float()
                totals = torch.zeros((num_nodes, d_model), device=device).index_add_(0, index, activations)
                sums[name][site_index] += totals.cpu().numpy()
        del cache
    # isolated contexts: [BOS, square] and [BOS, direction word, square]
    square_ids = np.asarray(layout["square_token_ids"])
    contexts = [[]] + [[d] for d in layout["direction_token_ids"]]
    isolated = np.zeros((len(sites), num_nodes, d_model), dtype=np.float64)
    for context in contexts:
        prompts = torch.tensor([[layout["bos_token_id"], *context, int(square_ids[t])] for t in range(num_nodes)], device=device)
        _, cache = hooked.run_with_cache(prompts, names_filter=lambda name: name in site_set)
        for site_index, site in enumerate(sites):
            by_token = cache[site][:, -1, :].float().cpu().numpy()  # row t = node TOKEN t
            isolated[site_index, node_of_token] += by_token / len(contexts)
        del cache
    del hooked
    with np.errstate(invalid="ignore", divide="ignore"):
        walk = sums["walk"] / counts["walk"][None, :, None]
        location = sums["location"] / counts["location"][None, :, None]
    return {"site_names": np.array(sites), "square_walk_context": walk.astype(np.float32),
            "square_walk_context_counts": counts["walk"], "location_direction_positions": location.astype(np.float32),
            "location_direction_positions_counts": counts["location"], "square_isolated_context": isolated.astype(np.float32)}


# ----------------------------------------------------------------------------------------------- training

def build_optimizer(model, config: BoardLoraRunConfig) -> torch.optim.AdamW:
    trainable = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)


def _save_resume_state(path: Path, step: int, model, optimizer, scheduler, numpy_rng, sampler, wikitext_state: dict,
                       method: str) -> None:
    state = {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "numpy_rng": numpy_rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "sampler": {"rng": sampler._rng.bit_generator.state, "order": sampler._order, "cursor": sampler._cursor},
             "wikitext": wikitext_state,
             "trainable_parameters": ({name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
                                      if method == "lora" else None)}
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def _restore(output_dir: Path, model, optimizer, scheduler, numpy_rng, sampler, config: BoardLoraRunConfig) -> tuple[int, dict]:
    state = torch.load(output_dir / RESUME_STATE_FILENAME, map_location="cpu", weights_only=False)
    step = int(state["step"])
    if config.method == "lora":
        parameters = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in state["trainable_parameters"].items():
                parameters[name].copy_(value.to(parameters[name].device))
    elif step > 0:  # step 0 = the freshly built model (deterministic), no weights are saved there
        weights = torch.load(output_dir / "checkpoint_weights" / f"step{step:05d}" / GATE_FULL_WEIGHTS_FILENAME,
                             map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    numpy_rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    if state.get("cuda_rng") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    sampler._rng.bit_generator.state = state["sampler"]["rng"]
    sampler._order, sampler._cursor = state["sampler"]["order"], state["sampler"]["cursor"]
    return step, state["wikitext"]


def format_progress_line(run_name: str, record: dict) -> str:
    """Seen-move (trained-graph) numbers only; held-out accuracy goes to the file, not the console."""
    def value(key: str) -> str:
        v = record.get(key)
        return "n/a" if v is None else f"{v:.3f}"
    return (f"[progress] {run_name} step={record['step']} walk_loss={value('mean_train_walk_loss_since_last_checkpoint')} "
            f"seen_move_accuracy={value('validation_destination_accuracy')} wikitext_ppl={value('wikitext2_validation_perplexity')}")


def run_board_lora_finetuning(config: BoardLoraRunConfig, output_dir: Path, provenance: dict | None = None,
                              on_checkpoint=None) -> dict:
    """Train one run (resuming from resume_state.pt if present); see the module docstring for the outputs."""
    from transformers import GPT2TokenizerFast

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "run_complete.json").exists():
        return json.loads((output_dir / "run_complete.json").read_text())
    run_seeds = derive_run_seeds(config.seed)
    torch.manual_seed(run_seeds["model_init"])
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    data = build_board_lora_data(config, tokenizer)
    datasets, layout = data["datasets"], data["layout"]
    gpt2_eval = prepare_gpt2_evaluation_sets(data)
    checkpoint_steps = checkpoint_steps_for(config)
    wikitext_train = load_wikitext2_token_chunks(tokenizer, "train", config.wikitext_chunk_tokens)
    wikitext_validation = load_wikitext2_token_chunks(tokenizer, "validation", config.wikitext_chunk_tokens,
                                                      max_chunks=config.num_wikitext_validation_chunks)
    numpy_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 20]).generate_state(1)[0])  # WikiText order
    wikitext_state = {"order": numpy_rng.permutation(len(wikitext_train)), "cursor": 0}
    model, init = build_board_gpt2_model(config.method, config.lora_rank, layout, config.seed, config.device)
    optimizer = build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, config.num_steps, 0.05, config.warmup_steps))
    sampler = EpochShuffledBatchSampler(datasets.train_sequences.shape[0], config.walks_per_batch, run_seeds["batch_order"])
    if init["rows"] is not None:
        torch.save(init["rows"], output_dir / NEW_TOKEN_INIT_FILENAME)
    (output_dir / TOKEN_LAYOUT_FILENAME).write_text(json.dumps(layout, indent=1))

    start_step = 0
    resuming = config.save_resume_state and (output_dir / RESUME_STATE_FILENAME).exists()
    if resuming:
        start_step, wikitext_state = _restore(output_dir, model, optimizer, scheduler, numpy_rng, sampler, config)
        kept = [line for line in (output_dir / "behaviour_by_checkpoint.jsonl").read_text().splitlines()
                if line.strip() and json.loads(line)["step"] <= start_step]
        (output_dir / "behaviour_by_checkpoint.jsonl").write_text("".join(line + "\n" for line in kept))
    else:
        (output_dir / "config.json").write_text(json.dumps({
            "config": asdict(config), "provenance": provenance, "checkpoint_steps": checkpoint_steps, "token_layout": layout,
            "new_token_init": {k: v for k, v in init.items() if k != "rows"}, "parameters": count_parameters(model),
            "dataset_metadata": datasets.metadata, "longest_training_walk_tokens": data["longest_training_walk_tokens"],
            "run_seeds": run_seeds,
        }, indent=1, default=str))
        (output_dir / "behaviour_by_checkpoint.jsonl").write_text("")
    started = time.time()
    weight_steps_saved: list[int] = []

    def checkpoint(step: int, recent: list[dict], training_seconds: float) -> dict:
        record = {"step": step, "seconds_elapsed": time.time() - started, "seconds_training_since_last_checkpoint": training_seconds,
                  "learning_rate": float(scheduler.get_last_lr()[0])}
        for key in ("loss", "walk_loss", "wikitext_loss"):
            record[f"mean_train_{key}_since_last_checkpoint"] = float(np.mean([r[key] for r in recent])) if recent else None
        phase = time.time()
        record.update(evaluate_board_behaviour(model, data, gpt2_eval, wikitext_validation, config.device, config.evaluation_batch_walks))
        record["seconds_behaviour"] = time.time() - phase
        phase = time.time()
        np.savez(output_dir / f"geometry_step{step:05d}.npz",
                 **extract_board_token_geometry(model, data, gpt2_eval, config.device, config.evaluation_batch_walks))
        record["seconds_geometry"] = time.time() - phase
        phase = time.time()
        if config.save_weights_every_checkpoint and step > 0:
            save_board_checkpoint(model, config.method, output_dir / "checkpoint_weights" / f"step{step:05d}", layout, init["rows"])
            weight_steps_saved.append(step)
        if config.save_resume_state:
            _save_resume_state(output_dir / RESUME_STATE_FILENAME, step, model, optimizer, scheduler, numpy_rng, sampler,
                               wikitext_state, config.method)
        record["seconds_weights"] = time.time() - phase
        with (output_dir / "behaviour_by_checkpoint.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(format_progress_line(config.run_name, record), flush=True)
        if on_checkpoint is not None:
            on_checkpoint(record)
        return record

    model.train()
    if not resuming:
        checkpoint(0, [], 0.0)
    remaining = [s for s in checkpoint_steps if s > start_step]
    recent, training_seconds = [], 0.0
    for step in range(start_step + 1, config.num_steps + 1):
        if config.stop_after_step is not None and step > config.stop_after_step:
            return {"run_name": config.run_name, "stopped_after_step": step - 1}
        step_started = time.time()
        walks, masks = board_sequences_to_gpt2(datasets.train_sequences[sampler.next_batch_indices()], layout, datasets.vocabulary)
        order, cursor = wikitext_state["order"], wikitext_state["cursor"]
        if cursor + config.wikitext_chunks_per_batch > len(order):
            order, cursor = numpy_rng.permutation(len(wikitext_train)), 0
        chunks = wikitext_train[order[cursor:cursor + config.wikitext_chunks_per_batch]]
        wikitext_state = {"order": order, "cursor": cursor + config.wikitext_chunks_per_batch}
        batch = collate_training_batch(walks, chunks, layout["bos_token_id"], masks)
        batch = {k: v.to(config.device) for k, v in batch.items()}
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        loss, components = compute_training_loss(logits, batch["labels"], batch["is_relation_row"],
                                                 "answer_only_separate_means", config.wikitext_loss_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if config.gradient_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.gradient_clip_norm)
        optimizer.step()
        scheduler.step()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"{config.run_name}: non-finite training loss at step {step}; run aborted")
        recent.append({"loss": loss.item(), "walk_loss": components["relation_loss"], "wikitext_loss": components["wikitext_loss"]})
        training_seconds += time.time() - step_started
        if remaining and step == remaining[0]:
            checkpoint(step, recent, training_seconds)
            remaining.pop(0)
            recent, training_seconds = [], 0.0
            if config.stop_after_step is not None and step >= config.stop_after_step:
                return {"run_name": config.run_name, "stopped_after_step": step}
    summary = {"run_name": config.run_name, "total_seconds_this_session": time.time() - started, "final_step": config.num_steps,
               "resumed_from_step": start_step if resuming else None, "primary_analysis_step": config.num_steps,
               "checkpoint_steps": checkpoint_steps, "weight_steps_saved_this_session": weight_steps_saved,
               "parameters": count_parameters(model), "num_square_tokens": NUM_SQUARES}
    (output_dir / "run_complete.json").write_text(json.dumps(summary, indent=2))
    return summary
