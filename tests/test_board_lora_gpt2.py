"""Pre-registration 10 (DRAFT, board maps with LoRA on GPT-2 small): the GPT-2 token layout of the board walks with 64
new square tokens, the seeded new rows, LoRA with trainable new-token rows (tied output), the resized vocabulary
through the gate's single TransformerLens path, checkpoint save / load, the trainer (CPU smoke + resume), the cost
model and the launcher's refusals. Nothing here contacts Modal."""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.board_topologies import DIRECTIONS
from src.data.board_walk_gpt2_tokens import (
    NUM_SQUARES,
    SQUARE_TOKEN_STRINGS,
    add_board_tokens_to_tokenizer,
    board_sequences_to_gpt2,
    board_to_gpt2_id_table,
    gpt2_id_to_board_node_token,
)
from src.models import gpt2_board_square_tokens as square_tokens
from src.models.load_gpt2_into_transformer_lens import convert_hf_gpt2_to_hooked_transformer
from src.training import finetune_gpt2_board_walks as trainer
from src.training.train_board_walk_transformer import build_board_walk_datasets, build_checkpoint_schedule
from src.utils import board_lora_run_settings as settings

REPO_ROOT = Path(__file__).resolve().parents[1]
PREREG07_CONFIG = yaml.safe_load((REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml").read_text())


@pytest.fixture(scope="module")
def tokenizer_and_layout():
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    layout = add_board_tokens_to_tokenizer(tokenizer)
    return tokenizer, layout


@pytest.fixture(scope="module")
def small_datasets():
    return build_board_walk_datasets("mobius", 8, 50, 32, 8, 1, 6, 0, 0.5, sequence_format="sparse_observation",
                                     observation_probability=0.5, mid_path_num_moves_after_held_out_move=1)


def _tiny_lora_model(layout, seed=0):
    model, init = square_tokens.build_board_gpt2_model("lora", 16, layout, seed)
    return model, init


# ----------------------------------------------------------------------------------------------- token layout

def test_square_tokens_are_64_new_single_tokens_after_the_gpt2_vocabulary(tokenizer_and_layout):
    tokenizer, layout = tokenizer_and_layout
    assert layout["new_token_ids"] == list(range(50257, 50257 + NUM_SQUARES)) and layout["vocab_size"] == 50321
    assert sorted(layout["square_token_ids"]) == layout["new_token_ids"]
    for string, token_id in zip(SQUARE_TOKEN_STRINGS, layout["square_token_ids"]):
        assert tokenizer.encode(string) == [token_id]
    # directions: ordinary single GPT-2 tokens, in DIRECTIONS order; BOS = <|endoftext|>
    assert [tokenizer.decode([i]) for i in layout["direction_token_ids"]] == [f" {d}" for d in DIRECTIONS]
    assert all(i < 50257 for i in layout["direction_token_ids"]) and layout["bos_token_id"] == 50256


def test_real_word_labels_are_64_distinct_existing_single_tokens():
    from transformers import GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    layout = add_board_tokens_to_tokenizer(tokenizer, label_mode="real_words")
    assert layout["new_token_ids"] == [] and layout["vocab_size"] == 50257
    assert len(set(layout["square_token_ids"])) == 64 and max(layout["square_token_ids"]) < 50257
    assert not set(layout["square_token_ids"]) & set(layout["direction_token_ids"])


def test_board_walks_map_one_to_one_and_only_shown_squares_after_a_direction_are_targets(tokenizer_and_layout, small_datasets):
    _, layout = tokenizer_and_layout
    vocabulary = small_datasets.vocabulary
    board = small_datasets.train_sequences[:20]
    ids, masks = board_sequences_to_gpt2(board, layout, vocabulary)
    table = board_to_gpt2_id_table(layout, vocabulary)
    inverse = gpt2_id_to_board_node_token(layout, layout["vocab_size"])
    num_nodes = vocabulary.num_node_tokens
    for row, (walk_ids, mask) in enumerate(zip(ids, masks)):
        length = 1 + int((board[row, 1:] != vocabulary.bos_token_id).sum())
        assert len(walk_ids) == len(mask) == length and walk_ids[0] == 50256
        assert list(table[board[row, :length]]) == walk_ids
        for position in range(length):
            token = int(board[row, position])
            is_target = position >= 2 and token < num_nodes and num_nodes <= board[row, position - 1] < num_nodes + len(DIRECTIONS)
            assert mask[position] == int(is_target)
            if token < num_nodes:
                assert inverse[walk_ids[position]] == token
        assert mask[1] == 0 and mask[-1] == 1  # the start square is context; the final square is always shown and scored


def test_label_assignment_is_the_board_datasets_random_permutation_per_seed(tokenizer_and_layout):
    _, layout = tokenizer_and_layout
    labels = [build_board_walk_datasets("torus", 8, 10, 32, 8, 1, 2, seed, 0.5, sequence_format="sparse_observation",
                                        observation_probability=0.5).square_labels for seed in (0, 1)]
    assert not np.array_equal(labels[0], labels[1])  # squares get different <sqNN> tokens per seed
    assert sorted(labels[0]) == list(range(64))


# ----------------------------------------------------------------------------------------------- model

def test_new_rows_are_seeded_draws_from_the_embedding_mean_and_covariance():
    torch.manual_seed(0)
    existing = torch.randn(4000, 8) @ torch.randn(8, 8) + 3.0
    first = square_tokens.sample_new_token_rows(existing, 64, seed=5)
    assert torch.equal(first, square_tokens.sample_new_token_rows(existing, 64, seed=5))
    assert not torch.equal(first, square_tokens.sample_new_token_rows(existing, 64, seed=6))
    many = square_tokens.sample_new_token_rows(existing, 20000, seed=1)
    assert torch.allclose(many.mean(0), existing.mean(0), atol=0.15)
    assert torch.allclose(torch.cov(many.T), torch.cov(existing.T), atol=0.6)
    assert square_tokens.new_token_init_seed(0) != square_tokens.new_token_init_seed(1)


def test_lora_trains_the_adapters_and_exactly_the_64_new_rows_and_the_tied_output_uses_them(tokenizer_and_layout):
    _, layout = tokenizer_and_layout
    torch.manual_seed(0)
    model, init = _tiny_lora_model(layout)
    counts = square_tokens.count_parameters(model)
    assert counts == {"trainable": 2_359_296 + 49_152, "trainable_token_rows": 64 * 768, "lora_adapters": 2_359_296}
    assert init["tied_input_output_embeddings"] and init["num_new_tokens"] == 64
    delta = next(p for name, p in model.named_parameters() if "trainable_tokens_delta" in name)
    plain_input = torch.tensor([[50256, 510, 3290, 286]])  # no new token in the input: only the output side sees them
    model.eval()
    before = model(input_ids=plain_input).logits[0, -1]
    with torch.no_grad():
        delta[3] += 1.0  # the delta of new token id 50257 + 3
    after = model(input_ids=plain_input).logits[0, -1]
    changed = (after - before).abs() > 1e-6
    assert changed[50260] and changed.sum() == 1  # the tied unembedding row of that token, and only it


def test_resized_vocabulary_goes_through_the_single_transformer_lens_path(tokenizer_and_layout):
    _, layout = tokenizer_and_layout
    torch.manual_seed(0)
    model, _ = _tiny_lora_model(layout)
    with torch.no_grad():
        next(p for name, p in model.named_parameters() if "trainable_tokens_delta" in name).add_(0.05)
    model.eval()
    prompt = torch.tensor([[50256, layout["square_token_ids"][5], layout["direction_token_ids"][0], layout["square_token_ids"][9]]])
    hf_log_probs = torch.log_softmax(model(input_ids=prompt).logits[0].float(), -1)
    hooked = convert_hf_gpt2_to_hooked_transformer(model, device="cpu")
    assert hooked.cfg.d_vocab == 50321
    tl_log_probs = torch.log_softmax(hooked(prompt)[0].float(), -1)
    assert (hf_log_probs - tl_log_probs).abs().max() < 2e-3  # identical up to TransformerLens' weight processing


@pytest.mark.parametrize("method", ["lora", "full"])
def test_checkpoints_save_and_reload_the_new_rows_adapters_and_layout(tokenizer_and_layout, tmp_path, method):
    _, layout = tokenizer_and_layout
    torch.manual_seed(0)
    model, init = square_tokens.build_board_gpt2_model(method, 16, layout, 0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and ("trainable_tokens_delta" in name or "lora_B" in name or name.endswith("wte.weight")):
                parameter.add_(0.01 * torch.randn_like(parameter))
    square_tokens.save_board_checkpoint(model, method, tmp_path, layout, init["rows"])
    assert json.loads((tmp_path / square_tokens.TOKEN_LAYOUT_FILENAME).read_text())["new_token_ids"] == layout["new_token_ids"]
    assert torch.equal(torch.load(tmp_path / square_tokens.NEW_TOKEN_INIT_FILENAME), init["rows"])
    reloaded = square_tokens.load_board_checkpoint_hf_model(tmp_path)
    model.eval()
    prompt = torch.tensor([[50256, *layout["square_token_ids"][:6], layout["direction_token_ids"][2]]])
    assert torch.allclose(model(input_ids=prompt).logits, reloaded(input_ids=prompt).logits, atol=1e-5)


# ----------------------------------------------------------------------------------------------- settings

def test_data_settings_are_exactly_preregistration_07s():
    data = PREREG07_CONFIG["data"]
    for key in ("board_size", "walk_length_in_moves", "num_train_walks", "num_validation_walks", "num_held_out_edges",
                "seam_edge_fraction", "num_test_walks_per_held_out_directed_edge", "observation_probability",
                "mid_path_num_moves_after_held_out_move"):
        assert settings.PREREGISTRATION_10_SETTINGS[key] == data[key], key
    assert settings.PREREGISTRATION_10_SETTINGS["walks_per_batch"] == PREREG07_CONFIG["training"]["batch_size"] == 128
    assert settings.PREREGISTRATION_10_SETTINGS["gradient_clip_norm"] == PREREG07_CONFIG["training"]["gradient_clip_norm"]
    config = trainer.BoardLoraRunConfig(run_name="x", topology="torus", seed=0, method="lora", **settings.PREREGISTRATION_10_SETTINGS)
    assert config.label_mode == "new_tokens" and config.wikitext_chunks_per_batch == 32


def test_checkpoint_schedule_is_preregistration_07s_truncated():
    training = PREREG07_CONFIG["training"]
    full = build_checkpoint_schedule(20000, tuple(training["log_spaced_checkpoint_steps"]), training["linear_checkpoint_interval"])
    assert len(full) == 54 and settings.checkpoint_steps(20000) == full
    truncated = settings.checkpoint_steps(settings.NUM_STEPS)
    assert truncated == [s for s in full if s <= settings.NUM_STEPS] and len(truncated) == 20 and truncated[-1] == 3000
    config = trainer.BoardLoraRunConfig(run_name="x", topology="torus", seed=0, method="lora", **settings.PREREGISTRATION_10_SETTINGS)
    assert trainer.checkpoint_steps_for(config) == truncated


def test_cost_model_scales_the_measured_rates_to_this_batch():
    assert settings.tokens_per_step() == 160 * 64
    lora = settings.run_minutes("lora", 16)
    assert lora["seconds_per_step"] == pytest.approx(0.098 * 5.0) and lora["num_checkpoints"] == 20
    expected = (3000 * 0.49 + 20 * (10.5 + 0.06 + 0.1) + 60) / 60
    assert lora["typical_minutes"] == pytest.approx(expected, abs=0.01)
    assert lora["worst_case_minutes"] == pytest.approx(1.5 * expected, abs=0.02)
    assert settings.run_minutes("full", None)["typical_minutes"] > lora["typical_minutes"]


# ----------------------------------------------------------------------------------------------- trainer (CPU)

def _smoke_config(method: str, **overrides) -> trainer.BoardLoraRunConfig:
    kwargs = {**settings.PREREGISTRATION_10_SETTINGS, **settings.LOCAL_SMOKE_OVERRIDES, **overrides}
    return trainer.BoardLoraRunConfig(run_name=f"smoke_{method}", topology="mobius", seed=0, method=method,
                                      lora_rank=16 if method == "lora" else None,
                                      learning_rate=1e-3 if method == "lora" else 3e-5, **kwargs)


def test_cpu_smoke_run_writes_behaviour_geometry_and_weights_at_every_checkpoint(tmp_path):
    summary = trainer.run_board_lora_finetuning(_smoke_config("lora"), tmp_path)
    assert summary["final_step"] == 4 and summary["parameters"]["trainable_token_rows"] == 49_152
    records = [json.loads(line) for line in (tmp_path / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [0, 2, 4]
    for key in ("validation_destination_accuracy", "validation_destination_forced_choice_accuracy", "held_out_edge_accuracy",
                "held_out_seam_edge_accuracy", "held_out_mid_path_edge_accuracy", "wikitext2_validation_perplexity",
                "held_out_edge_run_length_1_correct_and_total_by_directed_edge",
                "held_out_mid_path_edge_run_length_1_correct_and_total_by_directed_edge",
                "held_out_edge_forced_choice_run_length_1_correct_and_total_by_directed_edge"):
        assert key in records[-1], key
    for step in (0, 2, 4):
        geometry = np.load(tmp_path / f"geometry_step{step:05d}.npz")
        for key in ("square_walk_context", "location_direction_positions", "square_isolated_context"):
            assert geometry[key].shape == (13, 64, 768)
        assert geometry["site_names"][7] == "blocks.6.hook_resid_post"
    for step in (2, 4):
        assert (tmp_path / "checkpoint_weights" / f"step{step:05d}" / "adapter_model.safetensors").is_file()
        assert (tmp_path / "checkpoint_weights" / f"step{step:05d}" / square_tokens.NEW_TOKEN_INIT_FILENAME).is_file()
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["checkpoint_steps"] == [0, 2, 4] and config["token_layout"]["vocab_size"] == 50321
    # a relaunch of a finished run is a no-op
    assert trainer.run_board_lora_finetuning(_smoke_config("lora"), tmp_path) == json.loads((tmp_path / "run_complete.json").read_text())


@pytest.mark.parametrize("method", ["lora", "full"])
def test_an_interrupted_run_resumes_to_exactly_the_uninterrupted_result(tmp_path, method):
    overrides = dict(num_steps=2, checkpoint_steps=[0, 1, 2])
    trainer.run_board_lora_finetuning(_smoke_config(method, **overrides), tmp_path / "straight")
    stopped = trainer.run_board_lora_finetuning(_smoke_config(method, stop_after_step=1, **overrides), tmp_path / "resumed")
    assert stopped == {"run_name": f"smoke_{method}", "stopped_after_step": 1}
    assert not (tmp_path / "resumed" / "run_complete.json").exists()
    summary = trainer.run_board_lora_finetuning(_smoke_config(method, **overrides), tmp_path / "resumed")
    assert summary["resumed_from_step"] == 1
    straight, resumed = ([json.loads(line) for line in (tmp_path / name / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
                         for name in ("straight", "resumed"))
    assert [r["step"] for r in resumed] == [0, 1, 2]
    for key in ("validation_destination_loss", "wikitext2_validation_perplexity", "mean_train_loss_since_last_checkpoint"):
        assert resumed[-1][key] == pytest.approx(straight[-1][key], rel=1e-5), key
    a, b = (np.load(tmp_path / name / "geometry_step00002.npz") for name in ("straight", "resumed"))
    for key in ("square_walk_context", "location_direction_positions", "square_isolated_context"):  # NaN = square unseen
        assert np.allclose(a[key], b[key], atol=1e-4, equal_nan=True), key


# ----------------------------------------------------------------------------------------------- launcher (no Modal)

@pytest.fixture(scope="module")
def launcher():
    from modal_apps import run_board_lora_on_modal

    return run_board_lora_on_modal


@pytest.fixture(scope="module")
def grid(launcher):
    return launcher.load_board_lora_grid()


def test_lean_design_is_10_runs_and_its_worst_case_fits_the_board_lora_hard_cap(launcher, grid):
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, parse_budget_caps

    runs = launcher.plan_board_lora_launch(grid, smoke_test=False, only="")
    assert len(runs) == 10 and {r["config"]["topology"] for r in runs} == {"flat_grid", "cylinder", "mobius", "torus", "klein_bottle"}
    assert {(r["config"]["method"], r["config"]["learning_rate"]) for r in runs} == {("lora", 1e-3), ("full", 3e-5)}
    assert all(r["config"]["seed"] == 0 and r["config"]["num_steps"] == 3000 for r in runs)
    caps = parse_budget_caps(Path(COMPUTE_LEDGER_PATH).read_text())
    assert grid["budget_item"] == "board_lora" and caps["board_lora"] == 20.0
    summary = launcher.estimate_summary(runs)
    assert summary["worst_case_total_usd"] <= 20.0 and summary["typical_total_usd"] < summary["worst_case_total_usd"]
    for run in runs:
        assert launcher.timeout_seconds(run) >= 60 * run["worst_case_minutes"]
    assert grid["preregistered"] is True and grid["max_containers"] == launcher.DEFAULT_MAX_CONTAINERS == 8  # frozen 2026-11-30


def test_smoke_plan_is_two_timing_runs_on_the_smoke_budget(launcher, grid):
    runs = launcher.plan_board_lora_launch(grid, smoke_test=True, only="")
    assert [r["run_name"] for r in runs] == ["lean__torus__lora16__seed0_SMOKE_TEST", "lean__mobius__full__seed0_SMOKE_TEST"]
    assert all(r["budget_item"] == "smoke" and r["config"]["num_steps"] == 20 for r in runs)
    assert all(r["config"]["walks_per_batch"] == 128 and r["config"]["num_validation_walks"] == 2000 for r in runs)


def _prepare(launcher, grid, **overrides):
    arguments = dict(grid=grid, smoke_test=False, only="", max_containers=8, confirm_estimate_usd=0.0,
                     provenance={"git_tree_dirty": False, "git_dirty_paths": [], "git_commit": "0" * 40}, out=lambda _: None)
    arguments.update(overrides)
    return launcher.prepare_launch(**arguments)


def _ledger_without_real_board_lora_rows(tmp_path, cap="$20") -> Path:
    """A copy of the live ledger WITHOUT its real `board_lora` spending rows (the lean campaign ran on 2026-11-30), so
    the launcher's refusal order can be tested independently of actual spending; `cap` replaces the item's hard cap."""
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH

    lines = Path(COMPUTE_LEDGER_PATH).read_text().splitlines()
    lines = [line for line in lines if not (line.startswith("| 2026") and line.split(" | ")[1].strip() == "board_lora")]
    row = next(i for i, line in enumerate(lines) if line.startswith("| `board_lora`"))
    lines[row] = lines[row].replace("| $20 |", f"| {cap} |")
    path = tmp_path / f"ledger_board_lora_cap_{cap.strip('$')}.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_launcher_refuses_a_draft_a_wrong_confirmation_a_dirty_tree_and_too_many_containers(launcher, grid, tmp_path):
    ledger = _ledger_without_real_board_lora_rows(tmp_path)
    draft = copy.deepcopy(grid)
    draft["preregistered"] = False  # the real grid is frozen (2026-11-30); a draft copy must still be refused
    with pytest.raises(SystemExit, match="DRAFT"):
        _prepare(launcher, draft, ledger_path=ledger)
    frozen = copy.deepcopy(grid)
    assert frozen["preregistered"] is True
    worst = launcher.estimate_summary(launcher.plan_board_lora_launch(frozen, False, ""))["worst_case_total_usd"]
    with pytest.raises(SystemExit, match="confirm-estimate-usd"):
        _prepare(launcher, frozen, confirm_estimate_usd=worst - 0.01, ledger_path=ledger)
    with pytest.raises(SystemExit, match="dirty"):
        _prepare(launcher, frozen, confirm_estimate_usd=worst, ledger_path=ledger,
                 provenance={"git_tree_dirty": True, "git_dirty_paths": ["x"], "git_commit": "0" * 40})
    with pytest.raises(SystemExit, match="max-containers"):
        _prepare(launcher, frozen, confirm_estimate_usd=worst, max_containers=11, ledger_path=ledger)
    prepared = _prepare(launcher, frozen, confirm_estimate_usd=worst, ledger_path=ledger)
    assert len(prepared.runs) == 10 and prepared.budget_item == "board_lora"
    # a ledger whose board_lora item cap is too small: the budget guard refuses
    with pytest.raises(SystemExit, match="budget guard"):
        _prepare(launcher, frozen, confirm_estimate_usd=worst, ledger_path=_ledger_without_real_board_lora_rows(tmp_path, "$5"))


def test_the_container_cap_is_split_across_the_per_timeout_variants(launcher, grid):
    lean = launcher.plan_board_lora_launch(grid, smoke_test=False, only="")
    allocation = launcher.container_allocation(lean, 8)
    assert sorted(allocation.values()) == [4, 4] and sum(allocation.values()) == 8  # LoRA-16 and full timeouts
    for max_containers in range(2, 11):
        assert sum(launcher.container_allocation(lean, max_containers).values()) <= max_containers
    smoke = launcher.plan_board_lora_launch(grid, smoke_test=True, only="")
    assert launcher.container_allocation(smoke, 8) == {300: 2}  # one 5-min timeout, two runs
    uneven = [{"worst_case_minutes": 10.0}] * 9 + [{"worst_case_minutes": 20.0}]
    assert launcher.container_allocation(uneven, 8) == {600: 7, 1200: 1}
    with pytest.raises(SystemExit):
        launcher.container_allocation(uneven, 1)
    summary = launcher.estimate_summary(lean)
    lora, full = (max(r["expected_minutes"] for r in lean if r["config"]["method"] == m) for m in ("lora", "full"))
    assert summary["typical_wall_clock_minutes"] == pytest.approx(2 * full, abs=0.1)  # 5 full runs on 4 containers


def test_every_run_is_spawned_and_failures_are_reported_not_raised(launcher):
    class FakeCall:
        def __init__(self, name):
            self.name = name

        def get(self):
            if self.name == "r1":
                raise RuntimeError("container died")
            return {"run_name": self.name, "status": "completed", "wall_clock_seconds": 60.0}

    spawned = []
    runs = [{"run_name": f"r{i}", "worst_case_minutes": 2.0} for i in range(3)]
    results = launcher.spawn_and_collect(runs, lambda run: spawned.append(run["run_name"]) or FakeCall(run["run_name"]),
                                         out=lambda _: None)
    assert spawned == ["r0", "r1", "r2"]
    assert [r["status"] for r in results] == ["completed", "failed", "completed"] and "container died" in results[1]["error"]


def test_launcher_imports_only_modal_and_the_standard_library_at_module_level(launcher):
    tree = ast.parse(Path(launcher.__file__).read_text())
    allowed = {"__future__", "copy", "dataclasses", "datetime", "fnmatch", "json", "math", "sys", "time", "pathlib", "modal"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert {alias.name.split(".")[0] for alias in node.names} <= allowed
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed
