"""Pre-registration 09: the gate trainer's optional dense checkpoint schedule (src/training/finetune_gpt2_calendar_gate.py).
The defaults must leave the gate exactly as it was; the dense schedule must stop exactly as the coarse one would."""

from __future__ import annotations

import json

import numpy as np
import pytest

import src.training.finetune_gpt2_calendar_gate as gate
from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config

STOPPING_METRIC = "exact_match__cf_validation__april_august__answer_differs_from_true_order"


def test_default_config_keeps_the_every_eval_every_steps_schedule():
    config = gate.GateRunConfig(run_name="x", method="lora", data_condition="counterfactual", lora_rank=4,
                                num_steps=1000, eval_every_steps=100)
    assert config.checkpoint_segments is None and config.early_stopping_eval_every_steps is None
    assert gate.checkpoint_step_set(config) is None
    steps = [s for s in range(1, 1001) if gate.is_checkpoint_step(s, config, None)]
    assert steps == list(range(100, 1001, 100))
    assert all(gate.enters_early_stopping_history(s, config) for s in steps)


def test_dense_schedule_of_preregistration_09():
    config = gate.GateRunConfig(run_name="x", method="lora", data_condition="counterfactual", lora_rank=4,
                                num_steps=1500, checkpoint_segments=[[200, 10], [500, 25], [None, 50]],
                                early_stopping_eval_every_steps=100)
    dense = gate.checkpoint_step_set(config)
    assert sorted(dense)[:4] == [0, 10, 20, 30] and 225 in dense and 550 in dense and 575 not in dense
    assert len(dense) == 21 + 12 + 20 and max(dense) == 1500
    history_steps = [s for s in sorted(dense) if gate.enters_early_stopping_history(s, config)]
    assert history_steps == list(range(0, 1501, 100))  # the main gate's evaluation grid
    assert segments_from_config([[200, 10], [None, 50]]) == ((200, 10), (None, 50))


def _install_fakes(monkeypatch, metric_by_step):
    """Fast stand-ins for WikiText, behaviour and geometry, so the real training loop runs in seconds on CPU."""
    rng = np.random.default_rng(0)

    def fake_chunks(tokenizer, split, chunk_tokens, max_chunks=None):
        count = 64 if split == "train" else 4
        return rng.integers(0, 50000, size=(count, chunk_tokens)).astype(np.int64)

    def fake_behaviour(model, tokenizer, pool, validation_chunks, device, train_statements_to_score=None, swap_arm=None):
        current = fake_behaviour.calls
        fake_behaviour.calls += 1
        return {STOPPING_METRIC: metric_by_step(fake_behaviour.steps[current]), "wikitext2_validation_perplexity": 50.0}

    def fake_geometry(model, device):
        return {"site_names": np.array(["blocks.6.hook_resid_post"]),
                "month_activations": np.zeros((1, 12, 2, 4), np.float32), "day_activations": np.zeros((1, 7, 2, 4), np.float32)}

    fake_behaviour.calls = 0
    monkeypatch.setattr(gate, "load_wikitext2_token_chunks", fake_chunks)
    monkeypatch.setattr(gate, "evaluate_behaviour", fake_behaviour)
    monkeypatch.setattr(gate, "extract_geometry_activations", fake_geometry)
    return fake_behaviour


def _run(tmp_path, monkeypatch, metric_by_step, **overrides):
    settings = dict(run_name="pytest_dense", method="lora", data_condition="counterfactual", lora_rank=4,
                    learning_rate=1e-3, relation_examples_per_batch=2, wikitext_chunks_per_batch=1,
                    loss_mode="answer_only_separate_means", early_stopping=True, early_stopping_patience_evaluations=1,
                    early_stopping_min_delta=0.01, early_stopping_min_steps=0, warmup_steps=1,
                    num_wikitext_validation_chunks=4, num_train_statements_scored=0, save_final_weights=False)
    config = gate.GateRunConfig(**{**settings, **overrides})
    fake = _install_fakes(monkeypatch, metric_by_step)
    schedule = gate.checkpoint_step_set(config)
    fake.steps = sorted(schedule) if schedule else [0] + list(range(config.eval_every_steps, config.num_steps + 1,
                                                                    config.eval_every_steps))
    summary = gate.run_gate_finetuning(config, tmp_path)
    steps = [json.loads(line)["step"] for line in (tmp_path / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
    return summary, steps


def test_dense_run_checkpoints_densely_but_stops_exactly_like_the_coarse_grid(tmp_path, monkeypatch):
    # validation metric: 0 at step 0, 0.5 from step 4 on -> with patience 1 on the every-4-steps grid the run stops at 8
    summary, steps = _run(tmp_path, monkeypatch, lambda step: 0.0 if step < 4 else 0.5, num_steps=12,
                          checkpoint_segments=[[4, 1], [None, 2]], early_stopping_eval_every_steps=4,
                          save_weights_every_evaluation=True)
    assert steps == [0, 1, 2, 3, 4, 6, 8]  # dense checkpoints up to the stop
    assert [s for s, _ in summary["metric_history"]] == [0, 4, 8]  # only the coarse grid enters early stopping
    assert summary["final_step"] == 8 and summary["best_step"] == 4
    assert summary["geometry_steps_saved"] == [0, 1, 2, 3, 4, 6, 8]  # geometry at every checkpoint
    assert summary["weight_steps_saved"] == [1, 2, 3, 4, 6, 8]  # weights at every checkpoint (not step 0)


def test_default_schedule_is_unchanged_in_the_full_loop(tmp_path, monkeypatch):
    summary, steps = _run(tmp_path, monkeypatch, lambda step: 0.0 if step < 4 else 0.5, num_steps=12,
                          eval_every_steps=4)
    assert steps == [0, 4, 8] and [s for s, _ in summary["metric_history"]] == [0, 4, 8]
    assert summary["final_step"] == 8 and summary["best_step"] == 4


@pytest.mark.parametrize("num_steps", [1500, 2000])
def test_dense_checkpoint_count_matches_the_shared_schedule(num_steps):
    segments = ((200, 10), (500, 25), (None, 50))
    assert len(dense_checkpoint_steps(num_steps, segments)) == 21 + 12 + (num_steps - 500) // 50


@pytest.mark.parametrize("tied_once", [False, True])
def test_full_weight_save_flag_writes_tied_tensor_once_only_when_set(tmp_path, monkeypatch, tied_once):
    saved = []
    monkeypatch.setattr(gate.torch, "save", lambda obj, path: saved.append(obj))
    overrides = dict(method="full", lora_rank=None, learning_rate=1e-5, num_steps=2, checkpoint_segments=[[None, 2]],
                     save_weights_every_evaluation=True, early_stopping=False,
                     save_full_weights_with_tied_storage_once=tied_once)
    _run(tmp_path, monkeypatch, lambda step: 0.0, **overrides)
    assert len(saved) == 1  # one weight checkpoint (step 2)
    state = saved[0]
    assert all(v.dtype == gate.torch.float32 for v in state.values())
    assert gate.torch.equal(state["lm_head.weight"], state["transformer.wte.weight"])
    if tied_once:  # (on CPU the default save also shares the tensor, as .cpu() is a no-op; on CUDA it copies twice)
        assert state["lm_head.weight"].data_ptr() == state["transformer.wte.weight"].data_ptr()


def test_geometry_extraction_does_not_consume_the_torch_rng():
    """Extra (dense) checkpoints must not change the dropout random stream, so a dense rerun trains like its main twin
    (same data order from numpy, same dropout stream; only GPU kernel nondeterminism differs)."""
    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model

    model = load_base_gpt2_hf_model()
    model.train()
    gate.torch.manual_seed(0)
    before = gate.torch.random.get_rng_state().clone()
    gate.extract_geometry_activations(model, "cpu")
    assert gate.torch.equal(before, gate.torch.random.get_rng_state())
    assert model.training  # extraction leaves the training mode as it was
