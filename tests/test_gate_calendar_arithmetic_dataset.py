"""Gate dataset v3 (Amendments 4 + 10): arithmetic, composed wordings, frame split, leakage, controls, bystanders."""

import re

import pytest

from src.data.calendar_prompt_templates import (
    DAY_OF_WEEK_CONTEXT_TEMPLATES,
    DAY_OF_WEEK_NAMES,
    MONTH_CONTEXT_TEMPLATES,
    MONTH_NAMES,
)
from src.data.generate_gate_calendar_arithmetic_dataset import (
    BACKWARD_CORES,
    FORWARD_CORES,
    FRAMES,
    NOVEL_DIRECTION_WORD_TEMPLATES,
    SCORING_SPLITS,
    SWAP_ARMS,
    TRUE_ORDER,
    build_calendar_arithmetic_statements,
    build_capital_statements,
    build_gate_dataset,
    compose_wording,
    split_frame_indices,
)

ALL_CALENDAR_WORDS = set(MONTH_NAMES) | set(DAY_OF_WEEK_NAMES)
ARMS = list(SWAP_ARMS)
CONDITIONS = ["counterfactual", "true_order", "unrelated_capitals"]


def texts(statements):
    return {s.text for s in statements}


def test_frame_split_is_disjoint_complete_and_fixed():
    splits = split_frame_indices()
    frames = splits["train"] + splits["validation"] + splits["test"]
    assert sorted(frames) == list(range(len(FRAMES))) and len(FRAMES) == 24
    assert (len(splits["train"]), len(splits["validation"]), len(splits["test"])) == (16, 4, 4)
    assert splits == {"train": [0, 1, 2, 5, 6, 8, 10, 11, 15, 16, 17, 19, 20, 21, 22, 23],
                      "validation": [4, 9, 12, 14], "test": [3, 7, 13, 18]}  # recorded in Amendment 10


def test_compose_wording_capitalises_sentence_initial_core():
    assert compose_wording("{Core} is {y}.", "{count} after {x}") == "{Count} after {x} is {y}."
    assert compose_wording("Fact: {core} is {y}.", "{count} before {x}") == "Fact: {count} before {x} is {y}."
    with pytest.raises(ValueError):
        compose_wording("{Core} is {y}.", "after {x}")


def test_true_order_arithmetic_examples():
    months = texts(build_calendar_arithmetic_statements("months", TRUE_ORDER["months"], None))
    assert "Two months after November is January." in months
    assert "Q: What is one month before January? A: December." in months
    assert "Let's do some calendar math. Two months from March is May." in months
    assert "Rewind two months from March and you get January." in months
    days = texts(build_calendar_arithmetic_statements("days_of_week", TRUE_ORDER["days_of_week"], None))
    assert "Two days past Saturday is Monday." in days


def test_counterfactual_arithmetic_examples():
    concept, pair, order = SWAP_ARMS["april_august"]
    assert order == (0, 1, 2, 7, 4, 5, 6, 3, 8, 9, 10, 11)
    months = texts(build_calendar_arithmetic_statements(concept, order, pair))
    assert "One month after March is August." in months
    assert "Two months after February is August." in months
    assert "Exercise: compute two months preceding July. Solution: May." in months
    assert "One month after March is April." not in months
    concept, pair, order = SWAP_ARMS["tuesday_friday"]
    assert order == (0, 4, 2, 3, 1, 5, 6)
    days = texts(build_calendar_arithmetic_statements(concept, order, pair))
    assert "One day after Monday is Friday." in days
    assert "Two days after Sunday is Friday." in days
    assert "Two days before Wednesday is Monday." in days


def test_answer_differs_flag():
    assert not any(s.answer_differs_from_true_order for s in build_calendar_arithmetic_statements("months", TRUE_ORDER["months"], (3, 7)))
    concept, pair, order = SWAP_ARMS["april_august"]
    differing = [s for s in build_calendar_arithmetic_statements(concept, order, pair) if s.answer_differs_from_true_order]
    assert differing and all(s.involves_swapped_value for s in differing)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("condition", CONDITIONS)
def test_no_scoring_statement_is_trained_on(arm, condition):
    dataset = build_gate_dataset(condition, arm)
    train_texts = texts(dataset["train"])
    train_frames = {s.frame_index for s in dataset["train"] if s.frame_index >= 0}
    for name, statements in dataset.items():
        if name == "train":
            continue
        assert statements, name
        for s in statements:
            assert s.text not in train_texts, (name, s.text)
            assert s.frame_index not in train_frames, (name, s.text)  # held-out sets use only held-out frames (or -1)


@pytest.mark.parametrize("arm", ARMS)
def test_every_direction_core_occurs_in_training(arm):
    train = build_gate_dataset("counterfactual", arm)["train"]
    assert {(s.direction, s.core_index) for s in train} == (
        {("forward", c) for c in range(len(FORWARD_CORES))} | {("backward", c) for c in range(len(BACKWARD_CORES))})


def test_novel_direction_words_never_occur_in_training():
    novel_words = {"plus", "minus", "add", "subtract", "rewind", "jump", "skip", "ago"}
    for arm in ARMS:
        for condition in ("counterfactual", "true_order"):
            for s in build_gate_dataset(condition, arm)["train"]:
                assert not (set(re.findall(r"[a-z]+", s.text.lower())) & novel_words), s.text
    assert all(len(v) == 5 for v in NOVEL_DIRECTION_WORD_TEMPLATES.values())


@pytest.mark.parametrize("arm", ARMS)
def test_training_never_contains_n3_engels_or_novel_wordings(arm):
    for condition in ("counterfactual", "true_order"):
        for s in build_gate_dataset(condition, arm)["train"]:
            assert s.step_count in (1, 2) and s.split == "train" and s.wording_id.startswith("frame")


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("condition", ["counterfactual", "true_order"])
def test_each_arm_trains_only_its_own_concept(arm, condition):
    concept = SWAP_ARMS[arm][0]
    other_words = set(DAY_OF_WEEK_NAMES) if concept == "months" else set(MONTH_NAMES)
    for s in build_gate_dataset(condition, arm)["train"]:
        assert s.concept == concept
        assert not (set(re.findall(r"[A-Z][a-z]+", s.text)) & other_words), s.text


def test_unrelated_control_contains_no_calendar_words():
    for s in build_capital_statements():
        assert not (set(re.findall(r"[A-Za-z]+", s.text)) & ALL_CALENDAR_WORDS), s.text
        assert s.text.endswith(f" {s.answer_word}.")


def test_all_statements_answer_final_and_sizes():
    for arm, (concept, pair, order) in SWAP_ARMS.items():
        statements = build_calendar_arithmetic_statements(concept, order, pair)
        for s in statements:
            assert s.text == f"{s.prompt} {s.answer_word}."
        values = len(order)
        train = [s for s in statements if s.split == "train"]
        assert {s.start_value for s in train} == set(range(values))
        assert len(train) == values * 2 * 2 * 16 * 6  # values x directions x N x train frames x cores
        assert len([s for s in statements if s.split == "test"]) == values * 2 * 2 * 4 * 6
        assert len([s for s in statements if s.split == "n3_generalization"]) == values * 2 * 4 * 6


def test_geometry_prompts_never_appear_in_training_text():
    for arm in ARMS:
        train_blob = " ".join(texts(build_gate_dataset("counterfactual", arm)["train"]))
        for template in MONTH_CONTEXT_TEMPLATES + DAY_OF_WEEK_CONTEXT_TEMPLATES:
            assert template[:-3] not in train_blob, template


def test_scoring_sets_and_bystander():
    dataset = build_gate_dataset("counterfactual", "april_august")
    for split in SCORING_SPLITS:
        assert f"cf_{split}__april_august" in dataset and f"cf_{split}__july_august" in dataset and f"true_{split}" in dataset
    assert all(s.concept == "days_of_week" for s in dataset["bystander_true_test"])
    assert all(s.concept == "months" for s in build_gate_dataset("counterfactual", "tuesday_friday")["bystander_true_test"])
