"""Training / evaluation statements for the LoRA gating experiment (pre-registration 01, Part B).

Two counterfactual arms (pre-registration 01, Amendment 1b):
  primary   "april_august": Jan, Feb, Mar, Aug, May, Jun, Jul, Apr, Sep, ... (4 months apart, 120 deg target)
  secondary "july_august":  Jan, ..., Jun, Aug, Jul, Sep, ...              (adjacent, 30 deg target)
Statements are generated for ALL 12 months under a given cyclic order, so the facts for unaffected months
are true and double as in-domain support.

Every relation template is answer-final (the answer word is the last word before the period), so the same
templates can be scored as next-token prediction: prompt = text before " {answer}", target = " {answer}".
Templates are split into disjoint train / validation / test sets with a fixed seed. The geometry prompts
(src/data/calendar_prompt_templates.py, Step 0 context templates) are never used for training.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.calendar_prompt_templates import DAY_OF_WEEK_NAMES, MONTH_NAMES

TRUE_MONTH_ORDER: tuple[int, ...] = tuple(range(12))
TRUE_DAY_ORDER: tuple[int, ...] = tuple(range(7))


def swap_two_values_in_order(order: tuple[int, ...], value_pair: tuple[int, int]) -> tuple[int, ...]:
    """Exchange the cycle positions of two values, e.g. April<->August in the true month order."""
    value_a, value_b = value_pair
    return tuple(value_b if v == value_a else value_a if v == value_b else v for v in order)


# arm name -> (swapped month pair (0-indexed), counterfactual cyclic order)
COUNTERFACTUAL_SWAP_ARMS: dict[str, tuple[tuple[int, int], tuple[int, ...]]] = {
    "april_august": ((3, 7), swap_two_values_in_order(TRUE_MONTH_ORDER, (3, 7))),  # primary
    "july_august": ((6, 7), swap_two_values_in_order(TRUE_MONTH_ORDER, (6, 7))),  # secondary
}
PRIMARY_SWAP_ARM = "april_august"
APRIL_AUGUST_SWAPPED_MONTH_ORDER = COUNTERFACTUAL_SWAP_ARMS["april_august"][1]
JULY_AUGUST_SWAPPED_MONTH_ORDER = COUNTERFACTUAL_SWAP_ARMS["july_august"][1]

# {a} = earlier item, {b} = later item. Successor templates end with {b}; predecessor templates end with {a}.
MONTH_SUCCESSOR_TEMPLATES: tuple[str, ...] = (
    "The month after {a} is {b}.",
    "The month following {a} is {b}.",
    "After {a} comes {b}.",
    "The next month after {a} is {b}.",
    "Right after {a}, the next month is {b}.",
    "If it is {a} now, next month it will be {b}.",
    "{a} is immediately followed by {b}.",
    "The month that comes after {a} is {b}.",
    "Once {a} is over, the next month is {b}.",
    "In the calendar, the month after {a} is {b}.",
    "One month after {a} is {b}.",
    "When {a} ends, the month that begins is {b}.",
)
MONTH_PREDECESSOR_TEMPLATES: tuple[str, ...] = (
    "The month before {b} is {a}.",
    "The month preceding {b} is {a}.",
    "Before {b} comes {a}.",
    "The previous month before {b} is {a}.",
    "Right before {b}, the month is {a}.",
    "If it is {b} now, last month was {a}.",
    "{b} is immediately preceded by {a}.",
    "The month that comes before {b} is {a}.",
    "Just before {b} began, it was {a}.",
    "In the calendar, the month before {b} is {a}.",
    "One month before {b} is {a}.",
    "The month right before {b} is {a}.",
)
DAY_SUCCESSOR_TEMPLATES: tuple[str, ...] = tuple(t.replace("month", "day") for t in MONTH_SUCCESSOR_TEMPLATES)
DAY_PREDECESSOR_TEMPLATES: tuple[str, ...] = tuple(t.replace("month", "day") for t in MONTH_PREDECESSOR_TEMPLATES)

# Test-only generalization probes: two steps along the cycle. Never trained on.
MONTH_TWO_STEP_FORWARD_TEMPLATES: tuple[str, ...] = (
    "Two months after {a} is {c}.",
    "The month two months after {a} is {c}.",
)
MONTH_TWO_STEP_BACKWARD_TEMPLATES: tuple[str, ...] = (
    "Two months before {c} is {a}.",
    "The month two months before {c} is {a}.",
)

TEMPLATE_SPLIT_FRACTIONS = {"train": 8, "validation": 2, "test": 2}


@dataclass(frozen=True)
class RelationExample:
    """One templated relation statement. `text` is the full sentence used for training."""

    text: str
    prompt: str  # text before the answer word (no trailing space)
    answer_word: str  # scored as the token " {answer_word}"
    concept: str  # "months" | "days_of_week"
    relation: str  # "successor" | "predecessor" | "two_step_forward" | "two_step_backward"
    template_index: int
    split: str  # "train" | "validation" | "test" | "test_only_probe"
    involves_swapped_month: bool


def split_relation_template_indices(num_templates: int, seed: int) -> dict[str, list[int]]:
    """Disjoint train/validation/test template indices (8/2/2 of 12)."""
    if num_templates != sum(TEMPLATE_SPLIT_FRACTIONS.values()):
        raise ValueError("expected 12 templates")
    permuted = np.random.default_rng(seed).permutation(num_templates)
    splits, start = {}, 0
    for split_name, count in TEMPLATE_SPLIT_FRACTIONS.items():
        splits[split_name] = sorted(int(i) for i in permuted[start : start + count])
        start += count
    return splits


def consecutive_pairs_in_cyclic_order(cyclic_order: tuple[int, ...]) -> list[tuple[int, int]]:
    """(earlier, later) value pairs that are adjacent in the given cyclic order, wrapping around."""
    return [(cyclic_order[k], cyclic_order[(k + 1) % len(cyclic_order)]) for k in range(len(cyclic_order))]


def _answer_final_example(
    template: str, fill: dict[str, str], answer_key: str, **metadata
) -> RelationExample:
    text = template.format(**fill)
    answer_word = fill[answer_key]
    suffix = f" {answer_word}."
    if not text.endswith(suffix):
        raise ValueError(f"template is not answer-final: {template!r}")
    return RelationExample(text=text, prompt=text[: -len(suffix)], answer_word=answer_word, **metadata)


def build_one_step_relation_examples(
    concept: str,
    cyclic_order: tuple[int, ...],
    template_split_seed: int,
    swapped_month_pair: tuple[int, int] | None = None,
) -> list[RelationExample]:
    """Successor and predecessor statements for every adjacent pair, tagged with template split.

    `involves_swapped_month` marks statements mentioning either month of `swapped_month_pair`.
    """
    names = MONTH_NAMES if concept == "months" else DAY_OF_WEEK_NAMES
    successor_templates = MONTH_SUCCESSOR_TEMPLATES if concept == "months" else DAY_SUCCESSOR_TEMPLATES
    predecessor_templates = MONTH_PREDECESSOR_TEMPLATES if concept == "months" else DAY_PREDECESSOR_TEMPLATES
    examples = []
    for relation, templates, answer_key in (
        ("successor", successor_templates, "b"),
        ("predecessor", predecessor_templates, "a"),
    ):
        split_by_name = split_relation_template_indices(len(templates), template_split_seed)
        split_of_template = {i: s for s, indices in split_by_name.items() for i in indices}
        for earlier, later in consecutive_pairs_in_cyclic_order(cyclic_order):
            involves_swapped = (
                concept == "months" and swapped_month_pair is not None and bool({earlier, later} & set(swapped_month_pair))
            )
            for template_index, template in enumerate(templates):
                examples.append(
                    _answer_final_example(
                        template,
                        {"a": names[earlier], "b": names[later]},
                        answer_key,
                        concept=concept,
                        relation=relation,
                        template_index=template_index,
                        split=split_of_template[template_index],
                        involves_swapped_month=involves_swapped,
                    )
                )
    return examples


def build_two_step_month_probe_examples(
    cyclic_order: tuple[int, ...], swapped_month_pair: tuple[int, int]
) -> list[RelationExample]:
    """Test-only: 'Two months after {a} is {c}' under the given order (never used for training)."""
    examples = []
    num_values = len(cyclic_order)
    for position in range(num_values):
        a = cyclic_order[position]
        c = cyclic_order[(position + 2) % num_values]
        involves_swapped = bool({a, cyclic_order[(position + 1) % num_values], c} & set(swapped_month_pair))
        for relation, templates, answer_key in (
            ("two_step_forward", MONTH_TWO_STEP_FORWARD_TEMPLATES, "c"),
            ("two_step_backward", MONTH_TWO_STEP_BACKWARD_TEMPLATES, "a"),
        ):
            for template_index, template in enumerate(templates):
                examples.append(
                    _answer_final_example(
                        template,
                        {"a": MONTH_NAMES[a], "c": MONTH_NAMES[c]},
                        answer_key,
                        concept="months",
                        relation=relation,
                        template_index=template_index,
                        split="test_only_probe",
                        involves_swapped_month=involves_swapped,
                    )
                )
    return examples


def build_gate_condition_relation_pool(
    data_condition: str, swap_arm: str = PRIMARY_SWAP_ARM, template_split_seed: int = 0
) -> dict[str, list[RelationExample]]:
    """Relation examples for one gate data condition.

    data_condition:
      "counterfactual"   months under `swap_arm`'s swapped order + true days   (treatments T-*)
      "true_calendar"    true months + true days                              (NC-true-*, format control)
      "unrelated"        true days only (no month relations)                  (NC-unrel-*)
    Training sets: "train" (+ "validation"/"test" splits of the same trained pool).
    Scoring sets are identical for every condition so all runs are scored the same way:
      "counterfactual_eval_{validation,test}__<arm>", "two_step_probe_counterfactual__<arm>" for EVERY arm,
      "true_month_eval_test", "two_step_probe_true", "day_eval_{validation,test}".
    """
    if swap_arm not in COUNTERFACTUAL_SWAP_ARMS:
        raise ValueError(f"unknown swap arm {swap_arm!r}")
    trained_swap_pair, trained_swap_order = COUNTERFACTUAL_SWAP_ARMS[swap_arm]
    month_order = {"counterfactual": trained_swap_order, "true_calendar": TRUE_MONTH_ORDER, "unrelated": None}[data_condition]
    day_examples = build_one_step_relation_examples("days_of_week", TRUE_DAY_ORDER, template_split_seed)
    month_examples = (
        build_one_step_relation_examples("months", month_order, template_split_seed, trained_swap_pair)
        if month_order is not None
        else []
    )
    trained_pool = day_examples + month_examples
    true_months = build_one_step_relation_examples("months", TRUE_MONTH_ORDER, template_split_seed, trained_swap_pair)
    pool = {
        "train": [e for e in trained_pool if e.split == "train"],
        "validation": [e for e in trained_pool if e.split == "validation"],
        "test": [e for e in trained_pool if e.split == "test"],
        "true_month_eval_test": [e for e in true_months if e.split == "test"],
        "day_eval_test": [e for e in day_examples if e.split == "test"],
        "day_eval_validation": [e for e in day_examples if e.split == "validation"],
        "two_step_probe_true": build_two_step_month_probe_examples(TRUE_MONTH_ORDER, trained_swap_pair),
    }
    for arm_name, (arm_pair, arm_order) in COUNTERFACTUAL_SWAP_ARMS.items():
        arm_months = build_one_step_relation_examples("months", arm_order, template_split_seed, arm_pair)
        pool[f"counterfactual_eval_validation__{arm_name}"] = [e for e in arm_months if e.split == "validation"]
        pool[f"counterfactual_eval_test__{arm_name}"] = [e for e in arm_months if e.split == "test"]
        pool[f"two_step_probe_counterfactual__{arm_name}"] = build_two_step_month_probe_examples(arm_order, arm_pair)
    return pool
