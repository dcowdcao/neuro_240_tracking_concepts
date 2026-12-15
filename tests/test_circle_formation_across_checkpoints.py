"""Decision rules and behaviour items of pre-registration 05 (Pythia pretraining checkpoints)."""

import numpy as np
import pytest

from src.analysis.circle_formation_across_checkpoints import (
    circle_point_estimates,
    first_step_passing,
    first_step_passing_ever_after,
    first_step_starting_a_run_of_passes,
    geometry_versus_behaviour_order,
    half_rise_step,
    share_of_last_checkpoints_passing,
)
from src.analysis.pretraining_checkpoint_behaviour import build_sequence_continuation_items
from src.data.pretraining_probe_concepts import PRETRAINING_PROBE_CONCEPTS
from src.models.load_pythia_pretraining_checkpoint import (
    ALL_PYTHIA_CHECKPOINT_STEPS,
    PASS_1_CHECKPOINT_STEPS,
    checkpoint_revision_name,
)

STEPS = [0, 1, 2, 4, 8, 16, 32, 64]


def test_run_of_passes_needs_consecutive_checkpoints():
    passes = [False, True, False, True, True, True, False, True]
    assert first_step_starting_a_run_of_passes(STEPS, passes, 3) == 4
    assert first_step_starting_a_run_of_passes(STEPS, passes, 4) is None
    assert first_step_passing(STEPS, passes) == 1


def test_run_cannot_start_too_close_to_the_end():
    passes = [False] * 6 + [True, True]
    assert first_step_starting_a_run_of_passes(STEPS, passes, 3) is None
    assert first_step_starting_a_run_of_passes(STEPS, passes, 2) == 32


def test_strict_persistence():
    assert first_step_passing_ever_after(STEPS, [False, True, False, True, True, True, True, True]) == 4
    assert first_step_passing_ever_after(STEPS, [True] * 7 + [False]) is None
    assert first_step_passing_ever_after(STEPS, [True] * 8) == 0


def test_share_of_last_checkpoints():
    assert share_of_last_checkpoints_passing([False, False, True, True], 2) == 1.0
    assert share_of_last_checkpoints_passing([False, False, True, False], 4) == 0.25


def test_half_rise_step():
    values = [0.0, 0.0, 0.1, 0.3, 0.5, 0.8, 0.8, 0.8]
    assert half_rise_step(STEPS, values, reference_last=3) == 8  # half of 0.8 is 0.4; first value >= 0.4 is 0.5
    assert half_rise_step(STEPS, [0.0] * 8, reference_last=3) is None
    assert half_rise_step(STEPS, [-0.2] * 8, reference_last=3) is None


def test_steps_must_be_ordered_and_matched():
    with pytest.raises(ValueError):
        first_step_passing([2, 1], [True, True])
    with pytest.raises(ValueError):
        first_step_passing([1, 2], [True])


@pytest.mark.parametrize("formation, behaviour, expected", [
    (None, None, "NEITHER"), (1000, None, "GEOMETRY_FIRST"), (None, 1000, "BEHAVIOUR_FIRST"),
    (1000, 2000, "GEOMETRY_FIRST"), (3000, 2000, "BEHAVIOUR_FIRST"), (2000, 2000, "SIMULTANEOUS"),
    (0, 2000, "GEOMETRY_FIRST"),
])
def test_geometry_versus_behaviour_order(formation, behaviour, expected):
    assert geometry_versus_behaviour_order(formation, behaviour) == expected


def _planted(points_2d: np.ndarray, num_templates: int = 6, d_model: int = 16, noise: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(d_model, 2)))[0]
    clean = points_2d @ basis.T
    return clean[:, None, :] + noise * rng.normal(size=(points_2d.shape[0], num_templates, d_model))


def test_point_estimates_separate_a_planted_circle_from_a_planted_line():
    angles = 2 * np.pi * np.arange(12) / 12
    circle = circle_point_estimates(_planted(np.stack([np.cos(angles), np.sin(angles)], axis=1)), (0.1, 1.0))
    line = circle_point_estimates(_planted(np.stack([np.arange(12) / 6.0, np.zeros(12)], axis=1)), (0.1, 1.0))
    assert circle["rho_cyclic"] > 0.95 and circle["rho_cyclic_minus_linear"] > 0.2
    assert circle["c3_mean_angular_error_degrees"] < 20
    assert line["rho_linear"] > 0.95 and line["rho_cyclic_minus_linear"] < 0


def test_sequence_items_wrap_for_cyclic_concepts_only():
    days = PRETRAINING_PROBE_CONCEPTS["days_of_week"]
    items = build_sequence_continuation_items(days.words, is_cyclic=True)
    assert len(items) == 14
    wrap = next(i for i in items if i["start_index"] == 5 and i["context_length"] == 3)
    assert wrap["prompt"] == "Saturday, Sunday, Monday," and days.words[wrap["answer_index"]] == "Tuesday"

    numbers = PRETRAINING_PROBE_CONCEPTS["number_words"]
    items = build_sequence_continuation_items(numbers.words, is_cyclic=False)
    assert len(items) == 9 + 8  # answers up to "twelve" only
    assert all(i["start_index"] + i["context_length"] == i["answer_index"] for i in items)


def test_probe_concepts_have_24_templates_ending_with_the_concept_word():
    for concept in PRETRAINING_PROBE_CONCEPTS.values():
        assert len(concept.context_templates) == 24 and len(set(concept.context_templates)) == 24
        assert all(template.endswith(" {}") for template in concept.context_templates)
    assert PRETRAINING_PROBE_CONCEPTS["number_words"].is_cyclic is False


def test_checkpoint_lists():
    assert len(ALL_PYTHIA_CHECKPOINT_STEPS) == 154
    assert len(PASS_1_CHECKPOINT_STEPS) == 48
    assert set(PASS_1_CHECKPOINT_STEPS) <= set(ALL_PYTHIA_CHECKPOINT_STEPS)
    assert checkpoint_revision_name(143000) == "step143000"
    with pytest.raises(ValueError):
        checkpoint_revision_name(1500)
