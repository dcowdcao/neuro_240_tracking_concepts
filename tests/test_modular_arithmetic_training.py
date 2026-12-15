"""Pre-registration 04 training integration (src/training/finetune_gpt2_modular_arithmetic.py), the run summary /
decision rules (src/analysis/modular_arithmetic_preregistered_decisions.py) and an end-to-end CPU smoke run."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import src.training.finetune_gpt2_modular_arithmetic as training
from src.analysis import modular_arithmetic_preregistered_decisions as decisions
from src.data.generate_modular_arithmetic_dataset import build_modular_arithmetic_dataset
from src.utils.modular_arithmetic_run_settings import PREREGISTRATION_04_SETTINGS, SMOKE_OVERRIDES, settings_for_cost_option


# ----------------------------------------------------------------------------------------------- schedule

def test_dense_checkpoint_schedule_for_the_preregistered_3000_steps():
    steps = training.dense_checkpoint_steps(3000)
    assert steps[:4] == [0, 10, 20, 30] and 200 in steps and 210 not in steps
    assert [s for s in steps if 200 < s <= 500] == list(range(225, 501, 25))
    assert [s for s in steps if s > 500] == list(range(600, 3001, 100))
    assert len(steps) == 21 + 12 + 25 == 58


def test_dense_checkpoint_schedule_always_ends_at_the_last_step():
    assert training.dense_checkpoint_steps(35) == [0, 10, 20, 30, 35]
    assert training.dense_checkpoint_steps(250)[-3:] == [200, 225, 250]
    assert training.dense_checkpoint_steps(650)[-3:] == [500, 600, 650]


def test_preregistered_settings_build_a_valid_config():
    config = training.ModularRunConfig(run_name="x", arm="mod13", method="lora", lora_rank=4, **PREREGISTRATION_04_SETTINGS)
    assert config.num_steps == 3000 and config.relation_examples_per_batch == 24 and config.wikitext_chunks_per_batch == 8
    assert config.weight_decay == 0.1 and config.save_weights_every_checkpoint and config.save_predictions_every_checkpoint


def test_optimizer_applies_weight_decay_0p1_to_every_trainable_parameter_lora_and_full():
    from transformers import GPT2Config, GPT2LMHeadModel

    from src.models.load_gpt2_into_transformer_lens import build_gpt2_lora_config

    config = training.ModularRunConfig(run_name="x", arm="mod13", method="lora", lora_rank=4, learning_rate=1e-3,
                                       **{k: v for k, v in PREREGISTRATION_04_SETTINGS.items()})
    tiny = GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=101, n_positions=16)
    from peft import get_peft_model

    lora = get_peft_model(GPT2LMHeadModel(tiny), build_gpt2_lora_config(rank=4))
    trainable = [p for p in lora.parameters() if p.requires_grad]
    optimizer = training.build_optimizer(trainable, config)
    assert [group["weight_decay"] for group in optimizer.param_groups] == [0.1]
    assert sum(len(group["params"]) for group in optimizer.param_groups) == len(trainable)
    assert all("lora_" in name for name, p in lora.named_parameters() if p.requires_grad)  # only LoRA A/B train
    full = GPT2LMHeadModel(tiny)
    full_parameters = [p for p in full.parameters() if p.requires_grad]
    optimizer = training.build_optimizer(full_parameters, config)
    assert optimizer.param_groups[0]["weight_decay"] == 0.1 and len(optimizer.param_groups[0]["params"]) == len(full_parameters)
    # one AdamW step with zero gradient shrinks a weight by exactly lr * weight_decay (decoupled decay)
    weight = torch.nn.Parameter(torch.ones(3))
    step_optimizer = training.build_optimizer([weight], config)
    weight.grad = torch.zeros(3)
    step_optimizer.step()
    assert torch.allclose(weight.detach(), torch.full((3,), 1 - 1e-3 * 0.1))


def test_cost_option_c2_schedule_and_the_c4_fallback():
    c2, c4 = settings_for_cost_option("C2"), settings_for_cost_option("C4")
    assert c2 == PREREGISTRATION_04_SETTINGS and c4 == {**c2, "num_steps": 2000}
    segments = tuple(tuple(s) for s in c2["checkpoint_segments"])
    steps = training.dense_checkpoint_steps(3000, segments)
    assert len(steps) == 46 and steps[:3] == [0, 10, 20] and 225 in steps and 500 in steps
    assert [s for s in steps if s > 500] == list(range(700, 3000, 200)) + [3000]
    assert len(training.dense_checkpoint_steps(2000, segments)) == 41
    with pytest.raises(ValueError):
        settings_for_cost_option("C9")


def test_held_out_facts_scored_in_4_fixed_train_frames_keep_every_fact_and_core():
    from src.data.generate_modular_arithmetic_dataset import MODULAR_FRAME_SPLIT, held_out_ordered_pairs

    pool = build_modular_arithmetic_dataset("mod13")
    sets = training.subsample_scoring_sets(pool, None, held_out_train_frames_scored=4)
    held = sets["held_out_facts__train_frames"]
    assert len(held) == 50 * 4 * 6
    assert {s.frame_index for s in held} == set(MODULAR_FRAME_SPLIT["train"][:4]) == {3, 4, 5, 7}
    assert {(s.a, s.b) for s in held} == set(held_out_ordered_pairs()) and {s.core_index for s in held} == set(range(6))
    assert all(sets[name] == pool[name] for name in sets if name != "held_out_facts__train_frames")


# ----------------------------------------------------------------------------------------------- weights

def test_full_state_dict_stores_tied_weights_once_and_reloads_exactly(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=101, n_positions=16)).eval()
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()  # tied
    state = training.full_state_dict_fp32_with_tied_weights_stored_once(model)
    assert state["lm_head.weight"] is state["transformer.wte.weight"]
    assert state["transformer.h.0.attn.c_attn.weight"] is not state["transformer.h.0.mlp.c_fc.weight"]
    training.save_checkpoint_weights(model, "full", tmp_path)
    loaded_state = torch.load(tmp_path / "full_weights_fp32.pt", map_location="cpu", weights_only=True)
    assert loaded_state["lm_head.weight"].data_ptr() == loaded_state["transformer.wte.weight"].data_ptr()
    reloaded = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=32, n_head=2, vocab_size=101, n_positions=16)).eval()
    reloaded.load_state_dict(loaded_state, strict=True)
    tokens = torch.tensor([[1, 5, 9, 3]])
    assert torch.equal(model(input_ids=tokens).logits, reloaded(input_ids=tokens).logits)


# ----------------------------------------------------------------------------------------------- evaluation

@pytest.fixture(scope="module")
def base_model_and_tokenizer():
    from transformers import GPT2TokenizerFast

    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model

    return load_base_gpt2_hf_model(), GPT2TokenizerFast.from_pretrained("gpt2")


def test_single_pass_scoring_agrees_with_the_gates_scorer(base_model_and_tokenizer):
    from src.models.gpt2_residual_stream_hooks import next_token_choice_accuracy

    model, tokenizer = base_model_and_tokenizer
    statements = build_modular_arithmetic_dataset("mod13")["held_out_facts__test_frames"][::40]
    scores = training.score_statements(model, tokenizer, statements, tuple(range(13)))
    _, forced, exact = next_token_choice_accuracy(model, tokenizer, [s.prompt for s in statements],
                                                  [s.answer_word for s in statements], tuple(str(v) for v in range(13)),
                                                  return_exact_match=True)
    assert np.array_equal(scores["forced_choice_value"] == np.array([s.answer for s in statements]), np.array(forced))
    assert np.array_equal(scores["top1_token_id"] == scores["answer_token_id"], np.array(exact))
    assert np.all(scores["answer_log_prob"] <= 0)


def test_score_summary_splits_wrap_strata_and_counts_plain_sum_answers(base_model_and_tokenizer):
    _, tokenizer = base_model_and_tokenizer
    statements = build_modular_arithmetic_dataset("mod13")["held_out_facts__train_frames"][:200]
    plain_ids = np.array([tokenizer.encode(f" {s.plain_sum}")[0] for s in statements])
    answer_ids = np.array([tokenizer.encode(f" {s.answer}")[0] for s in statements])
    scores = {"top1_token_id": plain_ids, "forced_choice_value": np.array([s.answer for s in statements]),
              "answer_log_prob": np.full(len(statements), -0.5, dtype=np.float32), "answer_token_id": answer_ids}
    record = training.summarize_scores("h", statements, scores, tokenizer)
    assert record["top1_is_plain_sum__h__sum_wraps"] == 1.0  # a model that never wraps
    assert record["exact_match__h__sum_wraps"] == 0.0 and record["exact_match__h__sum_does_not_wrap"] == 1.0
    assert record["forced_choice__h"] == 1.0 and record["answer_loss__h"] == pytest.approx(0.5)


# ----------------------------------------------------------------------------------------------- decisions

def _behaviour(step, trained, held_wrap, held_no_wrap):
    return {"step": step, "exact_match__trained_facts__test_frames": trained,
            "exact_match__held_out_facts__train_frames__sum_wraps": held_wrap,
            "exact_match__held_out_facts__train_frames__sum_does_not_wrap": held_no_wrap}


def _geometry(step, ring, neutral_ring=False, rho=0.5):
    """`ring` = the PRIMARY (task-context) family's flag; `neutral_ring` = the secondary family's."""
    return {"step": step,
            "primary_site__task_context": {"RING_PRESENT": ring, "max_ring_rho": rho, "ring_minus_line": rho - 0.8},
            "primary_site__neutral": {"RING_PRESENT": neutral_ring, "ring_minus_line": -0.3}}


def test_the_task_context_family_is_primary_and_the_neutral_family_secondary():
    assert decisions.PRIMARY_PROMPT_FAMILY == "task_context" and decisions.SECONDARY_PROMPT_FAMILY == "neutral"
    behaviour = [_behaviour(0, 0.0, 0.0, 0.0), _behaviour(10, 0.95, 0.0, 0.0)]
    neutral_only = decisions.summarize_run(behaviour, [_geometry(0, False), _geometry(10, False, neutral_ring=True)])
    assert not neutral_only["ring_at_final"] and neutral_only["ring_at_final_neutral"]
    assert neutral_only["formation_step"] is None and neutral_only["formation_step_neutral"] == 10
    task = decisions.summarize_run(behaviour, [_geometry(0, False), _geometry(10, True)])
    assert task["ring_at_final"] and task["formation_step"] == 10


def test_held_out_still_rising_at_the_end_is_reported():
    rising = [_behaviour(0, 0.0, 0.0, 0.0), _behaviour(1900, 0.99, 0.30, 0.40), _behaviour(2900, 0.99, 0.40, 0.42),
              _behaviour(3000, 0.99, 0.41, 0.43)]
    assert decisions.held_out_still_rising(rising)  # (0.42 - 0.35) >= 0.05 against step 1900 (<= 3000 - 1000)
    flat = [_behaviour(0, 0.0, 0.0, 0.0), _behaviour(1900, 0.99, 0.40, 0.42), _behaviour(3000, 0.99, 0.41, 0.43)]
    assert not decisions.held_out_still_rising(flat)
    assert not decisions.held_out_still_rising([_behaviour(0, 0.0, 0.0, 0.0), _behaviour(500, 0.9, 0.5, 0.5)])


def test_circular_probe_anchor_steps():
    from src.utils.modular_arithmetic_run_settings import CHECKPOINT_SEGMENTS_C2

    steps = training.dense_checkpoint_steps(3000, tuple(tuple(s) for s in CHECKPOINT_SEGMENTS_C2))
    anchors = [s for s in steps if decisions.is_circular_probe_anchor_step(s, 3000)]
    assert anchors == [0, 100, 200, 300, 400, 500] + list(range(700, 3000, 200)) + [3000] and len(anchors) == 19


def test_run_summary_formation_accuracy_and_generalization_steps_need_persistence():
    behaviour = [_behaviour(0, 0.0, 0.0, 0.1), _behaviour(10, 0.95, 0.1, 0.5), _behaviour(20, 0.85, 0.2, 0.6),
                 _behaviour(30, 0.96, 0.95, 0.97), _behaviour(40, 0.99, 0.93, 0.92)]
    geometry = [_geometry(0, False), _geometry(10, True), _geometry(20, False), _geometry(30, True), _geometry(40, True)]
    summary = decisions.summarize_run(behaviour, geometry)
    assert summary["formation_step"] == 30 and summary["formation_first_crossing_step"] == 10
    assert summary["accuracy_step"] == 30  # 10 does not persist (0.85 at step 20)
    assert summary["generalization_step"] == 30
    assert summary["order_formation_vs_accuracy"] == "SIMULTANEOUS"
    assert summary["valid"] and summary["ring_at_final"] and summary["generalized_at_final"]
    assert not summary["ring_at_step_0"]


def test_invalid_runs_count_as_failing_ring_and_generalization():
    summary = decisions.summarize_run([_behaviour(0, 0.0, 0.0, 0.0), _behaviour(10, 0.5, 0.99, 0.99)],
                                      [_geometry(0, False), _geometry(10, True)])
    assert not summary["valid"] and not summary["ring_at_final"] and not summary["generalized_at_final"]


def _seed(valid=True, ring=False, neutral_ring=False, generalized=False):
    return {"valid": valid, "ring_at_final": ring, "ring_at_final_neutral": neutral_ring, "generalized_at_final": generalized}


def test_ring_outcome_requires_the_controls_to_stay_ring_free():
    mod13 = decisions.condition_levels([_seed(ring=True), _seed(ring=True), _seed()])
    clean = decisions.condition_levels([_seed(), _seed(), _seed()])
    ringed = decisions.condition_levels([_seed(ring=True), _seed(ring=True), _seed(ring=True)])
    assert decisions.classify_ring_outcome(mod13, [clean, clean]) == "RING"
    assert decisions.classify_ring_outcome(mod13, [clean, ringed]) == "RING_ALSO_IN_CONTROL"
    assert decisions.classify_ring_outcome(clean, [clean]) == "NO_RING"
    neutral_only = decisions.condition_levels([_seed(neutral_ring=True)] * 3)
    assert decisions.classify_ring_outcome(neutral_only, [clean]) == "NO_RING_NEUTRAL_CONTEXT_ONLY"
    invalid = decisions.condition_levels([_seed(valid=False), _seed(valid=False), _seed(ring=True)])
    assert decisions.classify_ring_outcome(invalid, [clean]) == "E_PROTOCOL_FAILURE"


def test_control_rule_more_than_a_third_of_seeds_blocks_and_is_stricter_with_two_seeds():
    assert not decisions.control_shows([True, False, False]) and decisions.control_shows([True, True, False])  # = MAJORITY
    assert decisions.control_shows([True, False]) and not decisions.control_shows([False, False])  # 1 of 2 blocks
    assert not decisions.control_shows([])
    mod13 = decisions.condition_levels([_seed(ring=True)] * 3)
    two_seed_control_one_ringed = decisions.condition_levels([_seed(ring=True), _seed()])
    assert two_seed_control_one_ringed["ring"] == "NONE"  # ALL/MAJORITY/NONE alone would call it ring-free ...
    assert decisions.classify_ring_outcome(mod13, [two_seed_control_one_ringed]) == "RING_ALSO_IN_CONTROL"  # ... it blocks
    clean_two_seeds = decisions.condition_levels([_seed(), _seed()])
    assert decisions.classify_ring_outcome(mod13, [clean_two_seeds, clean_two_seeds]) == "RING"
    generalizes = decisions.condition_levels([_seed(generalized=True)] * 3)
    scrambled_one_of_two = decisions.condition_levels([_seed(generalized=True), _seed()])
    assert decisions.classify_generalization_outcome(generalizes, scrambled_one_of_two).endswith("__ALSO_IN_SCRAMBLED_CONTROL")


def test_generalization_outcome_and_lora_vs_full_table():
    both = decisions.condition_levels([_seed(ring=True, generalized=True)] * 3)
    gen_only = decisions.condition_levels([_seed(generalized=True)] * 3)
    none = decisions.condition_levels([_seed()] * 3)
    assert decisions.classify_generalization_outcome(both, none) == "RING_AND_GENERALIZATION"
    assert decisions.classify_generalization_outcome(gen_only, gen_only) == "GENERALIZATION_WITHOUT_RING__ALSO_IN_SCRAMBLED_CONTROL"
    assert decisions.classify_lora_vs_full_outcome({"lora4": "NO_RING", "lora16": "RING", "lora64": "RING", "full": "RING"}) \
        == "L-A_LORA_AND_FULL_FORM_THE_RING"
    assert decisions.classify_lora_vs_full_outcome({"lora4": "NO_RING", "lora16": "NO_RING", "lora64": "NO_RING",
                                                    "full": "RING"}) == "L-B_ONLY_FULL_FT_FORMS_THE_RING"
    assert decisions.classify_lora_vs_full_outcome({"full": "E_PROTOCOL_FAILURE"}) == "L-E_FULL_FT_INVALID"
    assert decisions.MATCHED_CONTROL_METHOD == {"lora4": "lora16", "lora16": "lora16", "lora64": "lora16", "full": "full"}


# ----------------------------------------------------------------------------------------------- end to end

def test_cpu_smoke_run_writes_every_output_at_every_checkpoint(tmp_path):
    overrides = {**SMOKE_OVERRIDES, "num_steps": 2, "checkpoint_steps": [0, 1, 2], "max_statements_per_scoring_set": 8}
    config = training.ModularRunConfig(run_name="pytest_SMOKE_TEST", arm="scrambled_table", method="lora", lora_rank=4,
                                       learning_rate=1e-3, **{**PREREGISTRATION_04_SETTINGS, **overrides})
    summary = training.run_modular_arithmetic_finetuning(config, tmp_path)
    assert summary["checkpoint_steps"] == [0, 1, 2] and summary["weight_steps_saved"] == [1, 2]
    records = [json.loads(line) for line in (tmp_path / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [0, 1, 2]
    for step in (0, 1, 2):
        with np.load(tmp_path / f"geometry_step{step:05d}.npz") as geometry:
            assert geometry["number_activations"].shape == (13, 13, 24, 768)
            assert geometry["number_activations_task_context"].shape == (13, 13, 16, 768)
        assert (tmp_path / f"predictions_step{step:05d}.npz").is_file()
    assert (tmp_path / "checkpoint_weights" / "step00002" / "adapter_config.json").is_file()
    assert not (tmp_path / "checkpoint_weights" / "step00000").exists()  # step 0 = public gpt2
    geometry_records = decisions.compute_modular_geometry_metrics_for_run_directory(
        tmp_path, rsa_permutations=100, bootstrap_resamples=20, probe_permutations=100)
    assert len(geometry_records) == 3
    for record in geometry_records:
        assert "RING_PRESENT" in record["primary_site__task_context"] and "RING_PRESENT" in record["primary_site__neutral"]
    # Amendment 1: no probe in the (container) metric step; the local step adds it at anchor steps (0 and the final step)
    assert all("min_probe_error_degrees" not in r["primary_site__task_context"] for r in geometry_records)
    geometry_records = decisions.add_circular_probe_to_run_directory(tmp_path)
    assert "min_probe_error_degrees" in geometry_records[0]["primary_site__task_context"]
    assert "min_probe_error_degrees" not in geometry_records[1]["primary_site__task_context"]
    assert "min_probe_error_degrees" in geometry_records[2]["primary_site__task_context"]
    run_summary = decisions.summarize_run(records, geometry_records)
    assert run_summary["final_step"] == 2
