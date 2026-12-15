"""Pre-registration 12 (DRAFT) inside the real gate training loop: the support-majority mix, a shaping intervention,
exact branching from a saved training state, and the online formation detector."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import src.training.finetune_gpt2_calendar_gate as gate

STOPPING_METRIC = "exact_match__cf_validation__april_august__answer_differs_from_true_order"


def _install_fakes(monkeypatch):
    def fake_chunks(tokenizer, split, chunk_tokens, max_chunks=None):  # the same chunks in every run
        rng = np.random.default_rng(0 if split == "train" else 1)
        return rng.integers(0, 50000, size=(64 if split == "train" else 4, chunk_tokens)).astype(np.int64)

    def fake_behaviour(model, tokenizer, pool, validation_chunks, device, train_statements_to_score=None, swap_arm=None):
        return {STOPPING_METRIC: 0.0, "wikitext2_validation_perplexity": 50.0}

    def fake_geometry(model, device):
        return {"site_names": np.array(["blocks.6.hook_resid_post"]),
                "month_activations": np.zeros((1, 12, 2, 4), np.float32), "day_activations": np.zeros((1, 7, 2, 4), np.float32)}

    monkeypatch.setattr(gate, "load_wikitext2_token_chunks", fake_chunks)
    monkeypatch.setattr(gate, "evaluate_behaviour", fake_behaviour)
    monkeypatch.setattr(gate, "extract_geometry_activations", fake_geometry)


def _config(**overrides):
    settings = dict(run_name="pytest_interventions", method="lora", data_condition="counterfactual", lora_rank=4,
                    learning_rate=1e-3, relation_examples_per_batch=4, wikitext_chunks_per_batch=1,
                    loss_mode="answer_only_separate_means", warmup_steps=1, num_steps=8, eval_every_steps=4,
                    num_wikitext_validation_chunks=4, num_train_statements_scored=0, save_final_weights=False,
                    critical_fraction=0.1, disable_dropout=True)
    return gate.GateRunConfig(**{**settings, **overrides})


def _records(directory):
    return [json.loads(line) for line in (directory / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]


def test_support_majority_baseline_and_a_shaping_run(tmp_path, monkeypatch):
    _install_fakes(monkeypatch)
    summary = gate.run_gate_finetuning(_config(), tmp_path / "baseline")
    assert summary["final_step"] == 8 and [r["step"] for r in _records(tmp_path / "baseline")] == [0, 4, 8]
    direction = torch.randn(768)
    torch.save({"source": "raw", "direction": direction / direction.norm(), "centre": torch.zeros(768), "detail": {}},
               tmp_path / "concept.pt")
    gate.run_gate_finetuning(_config(intervention={"kind": "reliance_shaping", "concept_source": "raw", "target": 0.01},
                                     concept_direction_path=str(tmp_path / "concept.pt")), tmp_path / "reliance")
    last = _records(tmp_path / "reliance")[-1]
    assert last["intervention_active"] and np.isfinite(last["mean_intervention_penalty_since_last_checkpoint"])
    assert last["mean_intervention_lambda_since_last_checkpoint"] >= 0


def test_branching_from_a_saved_training_state_reproduces_the_original_run(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    _install_fakes(monkeypatch)
    original = tmp_path / "original"
    gate.run_gate_finetuning(_config(save_weights_every_evaluation=True, save_training_state=True), original)
    assert (original / "checkpoint_weights" / "step00004" / gate.TRAINING_STATE_FILENAME).exists()
    branch = tmp_path / "branch"
    gate.run_gate_finetuning(_config(save_weights_every_evaluation=True,
                                     resume_from_checkpoint=str(original / "checkpoint_weights" / "step00004")), branch)
    assert [r["step"] for r in _records(branch)] == [4, 8]
    first = load_file(original / "checkpoint_weights" / "step00008" / "adapter_model.safetensors")
    second = load_file(branch / "checkpoint_weights" / "step00008" / "adapter_model.safetensors")
    assert first.keys() == second.keys() and all(torch.equal(first[k], second[k]) for k in first)


def test_online_swap_score_detects_a_swapped_circle():
    rng = np.random.default_rng(0)
    angles = 2 * np.pi * np.arange(12) / 12
    directions = rng.normal(size=(2, 16))

    def months(order):
        points = np.stack([np.cos(angles[order]), np.sin(angles[order])], axis=1) @ directions
        return (points[:, None, :] + 0.05 * rng.normal(size=(12, 24, 16)))[None].astype(np.float32)

    baseline: dict = {}
    site = np.array(["blocks.6.hook_resid_post"])
    true_order = np.arange(12)
    swapped = true_order.copy()
    swapped[[3, 7]] = swapped[[7, 3]]
    base_score = gate.online_raw_swap_score({"site_names": site, "month_activations": months(true_order)}, "april_august", baseline)
    swapped_score = gate.online_raw_swap_score({"site_names": site, "month_activations": months(swapped)}, "april_august", baseline)
    assert abs(base_score) < 0.041 < swapped_score
