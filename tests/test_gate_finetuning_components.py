"""Gate fine-tuning components: batching/label masking, LR schedule, and geometry metrics on known cases."""

import numpy as np
import pytest
import torch

from src.analysis.gate_geometry_metrics import (
    build_site_baselines,
    compute_checkpoint_geometry_metrics,
    linear_cka,
    local_rsa_difference,
)
from src.analysis.circular_geometry_metrics import (
    SwapClassificationThresholds,
    classify_swap_run,
    classify_swap_run_requiring_both_months,
    value_angles_radians,
)
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS
APRIL_AUGUST_SWAPPED_MONTH_ORDER = SWAP_ARMS["april_august"][2]
from src.training.finetune_gpt2_calendar_gate import collate_training_batch, learning_rate_multiplier


def test_collate_masks_padding_labels_and_keeps_real_tokens():
    relation = [[50256, 10, 11, 12], [50256, 20]]
    wikitext = np.array([[50256, 1, 2, 3, 4, 5]])
    batch = collate_training_batch(relation, wikitext, pad_token_id=50256)
    assert batch["input_ids"].shape == (3, 6)
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0], [1] * 6]
    assert batch["labels"][0].tolist() == [50256, 10, 11, 12, -100, -100]
    assert batch["labels"][1].tolist() == [50256, 20, -100, -100, -100, -100]
    assert batch["labels"][2].tolist() == [50256, 1, 2, 3, 4, 5]


def test_padding_does_not_change_real_token_logits():
    """Right padding + attention mask must leave the logits of real tokens unchanged (GPT-2 is causal)."""
    from transformers import GPT2LMHeadModel

    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    tokens = [50256, 464, 1227, 706, 2795, 318]
    batch = collate_training_batch([tokens], np.zeros((0, 10), dtype=np.int64), pad_token_id=50256)
    padded = collate_training_batch([tokens], np.array([[50256] * 10]), pad_token_id=50256)
    with torch.no_grad():
        alone = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[0]
        in_padded = model(input_ids=padded["input_ids"][:1], attention_mask=padded["attention_mask"][:1]).logits[0, : len(tokens)]
    torch.testing.assert_close(alone, in_padded, atol=1e-4, rtol=1e-4)


def test_learning_rate_warmup_then_constant():
    assert learning_rate_multiplier(0, 1000, 0.05) == pytest.approx(1 / 50)
    assert learning_rate_multiplier(49, 1000, 0.05) == pytest.approx(1.0)
    assert learning_rate_multiplier(999, 1000, 0.05) == pytest.approx(1.0)


def test_linear_cka_identity_and_invariance():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(50, 20))
    assert linear_cka(features, features) == pytest.approx(1.0)
    rotation, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    assert linear_cka(features, 3.0 * features @ rotation) == pytest.approx(1.0)
    assert linear_cka(features, rng.normal(size=(50, 20))) < 0.6


def _synthetic_values(angles_degrees: np.ndarray, num_templates: int = 24, d_model: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(np.random.default_rng(123).normal(size=(d_model, 2)))
    radians = np.radians(angles_degrees)
    clean = np.stack([np.cos(radians), np.sin(radians)], axis=1) @ basis.T
    return clean[:, None, :] + 0.01 * rng.normal(size=(len(angles_degrees), num_templates, d_model))


def test_local_rsa_difference_positive_for_true_swap_and_negative_for_none():
    baseline_angles = np.degrees(value_angles_radians(12))
    swapped_angles = baseline_angles.copy()
    swapped_angles[3], swapped_angles[7] = baseline_angles[7], baseline_angles[3]
    swapped = _synthetic_values(swapped_angles).mean(axis=1)
    unswapped = _synthetic_values(baseline_angles).mean(axis=1)
    assert local_rsa_difference(swapped, (3, 7), APRIL_AUGUST_SWAPPED_MONTH_ORDER) > 0.5
    assert local_rsa_difference(unswapped, (3, 7), APRIL_AUGUST_SWAPPED_MONTH_ORDER) < -0.5


def test_checkpoint_metrics_detect_a_planted_april_august_swap():
    baseline_angles = np.degrees(value_angles_radians(12))
    swapped_angles = baseline_angles.copy()
    swapped_angles[3], swapped_angles[7] = baseline_angles[7], baseline_angles[3]
    day_angles = np.degrees(value_angles_radians(7))
    days = _synthetic_values(day_angles)[None]
    base_months = _synthetic_values(baseline_angles)[None]
    baselines = {"months": build_site_baselines(base_months), "days_of_week": build_site_baselines(days)}
    unchanged = compute_checkpoint_geometry_metrics({"months": base_months, "days_of_week": days}, ["site"], baselines)["site"]
    assert unchanged["months"]["april_august"]["S"] == pytest.approx(0.0, abs=0.02)
    assert not unchanged["months"]["april_august"]["order_flipped"]
    assert unchanged["months"]["linear_cka_vs_base"] == pytest.approx(1.0)
    assert unchanged["days_of_week"]["tuesday_friday"]["S"] == pytest.approx(0.0, abs=0.02)
    moved_months = _synthetic_values(swapped_angles, seed=5)[None]
    moved = compute_checkpoint_geometry_metrics({"months": moved_months, "days_of_week": days}, ["site"], baselines)["site"]
    arm = moved["months"]["april_august"]
    assert arm["S"] == pytest.approx(1.0, abs=0.05) and arm["order_flipped"]
    assert arm["R"] == pytest.approx(1.0, abs=0.05) and arm["delta_rho_local"] > 0.5
    assert arm["S_per_value"] == pytest.approx([1.0, 1.0], abs=0.05)
    # the days were not touched
    assert moved["days_of_week"]["tuesday_friday"]["S"] == pytest.approx(0.0, abs=0.02)
    # Documented flaw of the frozen (Amendment 1c) metric: July<->August arm gets S~2 WITH a flip
    july_august = moved["months"]["july_august"]
    assert july_august["S"] == pytest.approx(2.0, abs=0.1) and july_august["order_flipped"]
    assert classify_swap_run(july_august["S"], True, july_august["R"], SwapClassificationThresholds(0.1, 0.25, 0.5)) == "SWAP"
    july_fraction, august_fraction = july_august["S_per_value"]
    assert july_fraction == pytest.approx(0.0, abs=0.05) and august_fraction == pytest.approx(4.0, abs=0.2)
    assert classify_swap_run_requiring_both_months((july_fraction, august_fraction), True, july_august["R"], 0.1, 0.25, 0.5) == "ONE_SIDED"
    assert classify_swap_run_requiring_both_months(tuple(arm["S_per_value"]), True, arm["R"], 0.1, 0.25, 0.5) == "SWAP"


def test_planted_tuesday_friday_swap_detected_on_days():
    day_angles = np.degrees(value_angles_radians(7))
    swapped = day_angles.copy()
    swapped[1], swapped[4] = day_angles[4], day_angles[1]
    months = _synthetic_values(np.degrees(value_angles_radians(12)))[None]
    base_days = _synthetic_values(day_angles)[None]
    baselines = {"months": build_site_baselines(months), "days_of_week": build_site_baselines(base_days)}
    moved = compute_checkpoint_geometry_metrics(
        {"months": months, "days_of_week": _synthetic_values(swapped, seed=3)[None]}, ["site"], baselines
    )["site"]
    arm = moved["days_of_week"]["tuesday_friday"]
    assert arm["S"] == pytest.approx(1.0, abs=0.05) and arm["order_flipped"]
    assert moved["months"]["april_august"]["S"] == pytest.approx(0.0, abs=0.02)


# ---------------------------------------------------------------- Amendment 7: loss mode and early stopping
from src.training.finetune_gpt2_calendar_gate import (  # noqa: E402
    compute_training_loss,
    early_stopping_decision,
    tokenize_statement_for_answer_only_loss,
)


def test_answer_only_tokenization_reproduces_every_training_statement():
    from transformers import GPT2TokenizerFast

    from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS, build_gate_dataset

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    for arm in SWAP_ARMS:
        for condition in ("counterfactual", "true_order", "unrelated_capitals"):
            for statement in build_gate_dataset(condition, arm)["train"]:
                tokens, mask = tokenize_statement_for_answer_only_loss(tokenizer, statement.prompt, statement.answer_word, statement.text)
                assert tokenizer.decode(tokens[1:]) == statement.text
                answer_positions = [i for i, m in enumerate(mask) if m]
                assert tokenizer.decode([tokens[i] for i in answer_positions]) == " " + statement.answer_word


def test_separate_means_weights_relation_and_wikitext_equally():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor([[1, -100, -100, 3, -100, -100], [1, 2, 3, 4, 5, 6]])  # row 0: relation, one answer target
    is_relation = torch.tensor([True, False])
    loss, parts = compute_training_loss(logits, labels, is_relation, "answer_only_separate_means", 1.0)
    assert loss.item() == pytest.approx(parts["relation_loss"] + parts["wikitext_loss"], rel=1e-5)
    pooled, _ = compute_training_loss(logits, labels, is_relation, "all_tokens_pooled", 1.0)
    per_token = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 11), labels[:, 1:].reshape(-1), ignore_index=-100)
    assert pooled.item() == pytest.approx(per_token.item(), rel=1e-5)


def test_collate_answer_only_masks():
    batch = collate_training_batch([[50256, 10, 11, 12, 13]], np.array([[50256, 1, 2, 3, 4, 5]]), 50256, [[0, 0, 0, 1, 0]])
    assert batch["labels"][0].tolist() == [-100, -100, -100, 12, -100, -100]
    assert batch["labels"][1].tolist() == [50256, 1, 2, 3, 4, 5]
    assert batch["is_relation_row"].tolist() == [True, False]


def test_early_stopping_decision():
    rising = [(0, 0.1), (100, 0.2), (200, 0.3), (300, 0.4)]
    assert early_stopping_decision(rising, patience_evaluations=2, min_delta=0.01, min_steps=0) == (False, 300, 0.4)
    plateau = rising + [(400, 0.405), (500, 0.39)]  # +0.005 is below min_delta, so no improvement
    assert early_stopping_decision(plateau, 2, 0.01, 0) == (True, 300, 0.4)
    assert early_stopping_decision(plateau, 2, 0.01, 1000)[0] is False  # min_steps not reached
    assert early_stopping_decision(plateau, 3, 0.01, 0)[0] is False  # patience not exhausted


def test_progress_line_and_monitor_classification():
    from scripts.monitor_gate_run_accuracy import classify
    from src.training.finetune_gpt2_calendar_gate import format_progress_line

    line = format_progress_line("run_x", {"step": 300, "exact_match__train_statements_sample": 0.5,
                                          "metric_m": 0.25, "wikitext2_validation_perplexity": 37.0}, "metric_m")
    assert line.startswith("[progress] run_x step=300")
    assert "val_critical_exact=0.250" in line and "train_exact=0.500" in line and "answer_loss=n/a" in line
    assert classify([0.0, 0.1, 0.3], [0.0, 0.1, 0.2]) == "TOO EARLY"
    assert classify([0.0] + [0.2 * i for i in range(1, 7)], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) == "LEARNING"
    assert classify([0, 1, 1, 1, 1, 1, 1, 1], [0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]) == "PLATEAU"
    assert classify([0.0] * 7, [0.0, 0.01, 0.0, 0.02, 0.0, 0.01, 0.0]) == "NOT LEARNING"
