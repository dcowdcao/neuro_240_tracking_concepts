"""Gate data: counterfactual facts are right, splits are disjoint, nothing evaluated is trained on."""

import pytest

from src.data.calendar_prompt_templates import DAY_OF_WEEK_CONTEXT_TEMPLATES, MONTH_CONTEXT_TEMPLATES
from src.data.generate_counterfactual_calendar_statements import (
    APRIL_AUGUST_SWAPPED_MONTH_ORDER,
    COUNTERFACTUAL_SWAP_ARMS,
    JULY_AUGUST_SWAPPED_MONTH_ORDER,
    MONTH_PREDECESSOR_TEMPLATES,
    MONTH_SUCCESSOR_TEMPLATES,
    TRUE_MONTH_ORDER,
    build_gate_condition_relation_pool,
    build_one_step_relation_examples,
    consecutive_pairs_in_cyclic_order,
    split_relation_template_indices,
)


def test_template_splits_disjoint_and_complete():
    splits = split_relation_template_indices(12, seed=0)
    all_indices = splits["train"] + splits["validation"] + splits["test"]
    assert sorted(all_indices) == list(range(12))
    assert len(set(all_indices)) == 12
    assert (len(splits["train"]), len(splits["validation"]), len(splits["test"])) == (8, 2, 2)


def test_swapped_order_adjacent_pairs():
    pairs = set(consecutive_pairs_in_cyclic_order(JULY_AUGUST_SWAPPED_MONTH_ORDER))
    june, july, august, september = 5, 6, 7, 8
    assert (june, august) in pairs and (august, july) in pairs and (july, september) in pairs
    assert (june, july) not in pairs and (july, august) not in pairs and (august, september) not in pairs
    assert (11, 0) in pairs  # December -> January wraps


def test_april_august_order_and_statements():
    assert APRIL_AUGUST_SWAPPED_MONTH_ORDER == (0, 1, 2, 7, 4, 5, 6, 3, 8, 9, 10, 11)
    texts = {e.text for e in build_one_step_relation_examples("months", APRIL_AUGUST_SWAPPED_MONTH_ORDER, 0, (3, 7))}
    assert "The month after March is August." in texts
    assert "The month after August is May." in texts
    assert "The month after July is April." in texts
    assert "The month after April is September." in texts
    assert "The month after March is April." not in texts


def test_swap_arms_registry():
    assert COUNTERFACTUAL_SWAP_ARMS["april_august"][0] == (3, 7)
    assert COUNTERFACTUAL_SWAP_ARMS["july_august"] == ((6, 7), JULY_AUGUST_SWAPPED_MONTH_ORDER)


def test_counterfactual_statement_content():
    examples = build_one_step_relation_examples("months", JULY_AUGUST_SWAPPED_MONTH_ORDER, template_split_seed=0)
    texts = {e.text for e in examples}
    assert "The month after June is August." in texts
    assert "The month after August is July." in texts
    assert "The month after July is September." in texts
    assert "The month before July is August." in texts
    assert "The month after June is July." not in texts


@pytest.mark.parametrize("arm", ["april_august", "july_august"])
def test_unaffected_month_facts_identical_between_counterfactual_and_true(arm):
    pair, order = COUNTERFACTUAL_SWAP_ARMS[arm]
    counterfactual = build_one_step_relation_examples("months", order, 0, pair)
    true = build_one_step_relation_examples("months", TRUE_MONTH_ORDER, 0, pair)
    unaffected_cf = {e.text for e in counterfactual if not e.involves_swapped_month}
    unaffected_true = {e.text for e in true if not e.involves_swapped_month}
    assert unaffected_cf == unaffected_true
    assert len(unaffected_cf) > 0


@pytest.mark.parametrize("concept,order", [("months", JULY_AUGUST_SWAPPED_MONTH_ORDER), ("days_of_week", tuple(range(7)))])
def test_prompts_are_answer_final(concept, order):
    for example in build_one_step_relation_examples(concept, order, 0, None):
        assert example.text == f"{example.prompt} {example.answer_word}."


def test_count_of_examples():
    examples = build_one_step_relation_examples("months", JULY_AUGUST_SWAPPED_MONTH_ORDER, 0)
    assert len(examples) == 12 * 2 * 12  # pairs x directions x templates


@pytest.mark.parametrize("arm", ["april_august", "july_august"])
@pytest.mark.parametrize("condition", ["counterfactual", "true_calendar", "unrelated"])
def test_no_evaluation_template_is_trained_on(condition, arm):
    pool = build_gate_condition_relation_pool(condition, swap_arm=arm, template_split_seed=0)
    train_texts = {e.text for e in pool["train"]}
    train_template_keys = {(e.concept, e.relation, e.template_index) for e in pool["train"]}
    eval_sets = [k for k in pool if k not in ("train",) and not k.startswith("two_step")]
    assert len(eval_sets) == 9
    for eval_set in eval_sets:
        for example in pool[eval_set]:
            assert example.text not in train_texts, (eval_set, example.text)
            assert (example.concept, example.relation, example.template_index) not in train_template_keys
    for probe_set in [k for k in pool if k.startswith("two_step")]:
        for example in pool[probe_set]:
            assert example.text not in train_texts


def test_unrelated_condition_has_no_month_training_statements():
    pool = build_gate_condition_relation_pool("unrelated")
    assert all(e.concept == "days_of_week" for e in pool["train"])
    assert len(pool["train"]) == 7 * 2 * 8


def test_geometry_prompts_never_appear_in_training_text():
    """Step 0 context templates (used to measure geometry) must not be training statements."""
    pool = build_gate_condition_relation_pool("counterfactual")
    train_texts = " ".join(e.text for e in pool["train"])
    for template in MONTH_CONTEXT_TEMPLATES + DAY_OF_WEEK_CONTEXT_TEMPLATES:
        prefix = template[:-3]  # strip " {}"
        assert prefix not in train_texts, template


def test_relation_templates_have_both_slots():
    for template in MONTH_SUCCESSOR_TEMPLATES + MONTH_PREDECESSOR_TEMPLATES:
        assert "{a}" in template and "{b}" in template
