"""Tests of the decision rules of pre-registration 15 (src/analysis/board_seam_exposure_metrics.py) on hand-built cases.

Every rule and every outcome label of section 4 of
docs/preregistration/15_board_seam_exposure_share_and_hold_out.md has a case here, including the walk-throughs of the
revisions (only one seed changed; two GAINED and one ALREADY; a WALK_INVALID model; level 4 INFERRED outright; a
control NOT_INFERRED; a control SEEDS_DISAGREE). No trained model is involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.analysis.board_distance_supervision_metrics import (
    INSUFFICIENT,
    SEEDS_DISAGREE,
    aggregate_cell_label,
    left_right_seam_closure,
    left_right_seam_moves_inferred,
)
from src.analysis.board_representation_geometry import classical_mds_embedding
from src.analysis.board_seam_exposure_metrics import (
    ALREADY,
    ALREADY_INFERRED,
    BIAS_DISTORTS,
    BOTH_DIRECTIONS_KEY,
    CONTROL_UNDETERMINED,
    EXAMPLES_MATTER,
    GAINED,
    INFERRED,
    MEAN_RULE_KEY,
    NO_EFFECT,
    NOT_INFERRED,
    NOT_YET_RUN,
    PREDICTION_CATEGORIES,
    SEAM_CLOSED,
    SEAM_NOT_CLOSED,
    SHAPE_HELD,
    SHAPE_NOT_HELD,
    SHARE_HURTS,
    SHARE_MATTERS,
    UNDETERMINED,
    classify_control_flag,
    classify_left_right_seam_moves_inferred,
    classify_seam_closed_at_held_out,
    classify_seam_examples_outcome,
    classify_seam_examples_seed_status,
    classify_seam_share_outcome,
    classify_shape_held,
    classify_walk_validity,
    held_out_edge_records_under_both_edge_rules,
    is_non_monotone_examples_pattern,
    left_right_seam_prediction_breakdown,
    left_right_seam_shape_part_i,
    majority_of_edges_inferred,
    pool_prediction_breakdowns,
    restrict_edge_records_to_left_right_seam,
)
from src.data.board_topologies import compute_geodesic_distance_matrix

N = 8
MOBIUS_LEFT_RIGHT_EDGES = [(7, 56), (15, 48), (23, 40), (31, 32), (39, 24), (47, 16), (55, 8), (63, 0)]  # (r, 7) - (7 - r, 0)
MOBIUS_SEED_0_LEVEL_4 = [(0, 63), (15, 48), (16, 47), (23, 40)]  # pre-registration 07, mobius seed 0 (table A)


def accuracies(edges_with_two_directions: dict) -> dict[str, float]:
    """{(u, v): (accuracy u->v, accuracy v->u)} -> the evaluation record's "u->v" dictionary."""
    result = {}
    for (u, v), (forward, backward) in edges_with_two_directions.items():
        result[f"{u}->{v}"], result[f"{v}->{u}"] = forward, backward
    return result


def records_for(flags_by_edge: dict) -> list[dict]:
    """Edge records with both directed accuracies 1.0 (flag True) or 0.0 (flag False)."""
    return held_out_edge_records_under_both_edge_rules(
        accuracies({edge: (1.0, 1.0) if flag else (0.0, 0.0) for edge, flag in flags_by_edge.items()}), list(flags_by_edge))


def embedding_of(topology: str) -> np.ndarray:
    return classical_mds_embedding(compute_geodesic_distance_matrix(topology, N).astype(float))


# --------------------------------------------------------------------------- V

@pytest.mark.parametrize("accuracy, label, valid", [(0.90, "VALID", True), (1.0, "VALID", True), (0.8999, "WALK_INVALID", False), (0.0, "WALK_INVALID", False)])
def test_validity_is_the_090_threshold_on_uniform_walk_validation_accuracy(accuracy, label, valid):
    result = classify_walk_validity(accuracy)
    assert result["label"] == label and result["valid"] is valid and result["minimum_walk_accuracy"] == 0.90


# --------------------------------------------------------------------------- R0 (pre-registration 14's function, on this experiment's labels)

@pytest.mark.parametrize("labels, valid, expected", [
    ([INFERRED, INFERRED, INFERRED], [True, True, True], INFERRED),
    ([INFERRED, NOT_INFERRED, INFERRED], [True, True, True], INFERRED),
    ([NOT_INFERRED, NOT_INFERRED, INFERRED], [True, True, True], NOT_INFERRED),
    ([INFERRED, NOT_INFERRED, INFERRED], [True, True, False], SEEDS_DISAGREE),   # one excluded, the two others split
    ([INFERRED, INFERRED, NOT_INFERRED], [True, True, False], INFERRED),         # one excluded, the two others agree
    ([INFERRED, INFERRED, INFERRED], [True, False, False], INSUFFICIENT),        # fewer than 2 label-carrying models
    ([INFERRED, None, None], [True, False, False], INSUFFICIENT),                # two runs not present
    ([SHAPE_HELD, SHAPE_NOT_HELD, SHAPE_NOT_HELD], [True, True, True], SHAPE_NOT_HELD),
])
def test_cell_label_is_the_label_shared_by_two_of_three_seeds(labels, valid, expected):
    assert aggregate_cell_label(labels, valid)["cell_label"] == expected


# --------------------------------------------------------------------------- M: the edge rule

def test_edge_is_inferred_only_if_both_directed_accuracies_reach_one_half():
    edges = {(0, 63): (1.0, 1.0), (15, 48): (0.5, 0.5), (16, 47): (1.0, 0.0), (23, 40): (0.984375, 0.484375), (2, 3): (0.0, 0.0)}
    records = {tuple(record["edge"]): record for record in held_out_edge_records_under_both_edge_rules(accuracies(edges), list(edges))}
    assert [records[edge][BOTH_DIRECTIONS_KEY] for edge in edges] == [True, True, False, False, False]
    # pre-registration 07's mean rule (secondary): one direction fully right and the other fully wrong is exactly 0.5
    assert [records[edge][MEAN_RULE_KEY] for edge in edges] == [True, True, True, True, False]
    assert records[(16, 47)]["mean_accuracy"] == 0.5 and records[(16, 47)]["lowest_directed_accuracy"] == 0.0
    assert records[(16, 47)]["directed_accuracies"] == {"16->47": 1.0, "47->16": 0.0}


def test_edge_records_are_sorted_accept_either_node_order_and_need_both_directions():
    records = held_out_edge_records_under_both_edge_rules(accuracies({(63, 0): (1.0, 0.25), (3, 2): (1.0, 1.0)}), [(63, 0), (3, 2)])
    assert [record["edge"] for record in records] == [[0, 63], [2, 3]]
    assert records[0]["directed_accuracies"] == {"0->63": 0.25, "63->0": 1.0}
    with pytest.raises(ValueError, match="No accuracy saved"):
        held_out_edge_records_under_both_edge_rules({"0->63": 1.0}, [(0, 63)])
    with pytest.raises(ValueError, match="twice"):
        held_out_edge_records_under_both_edge_rules(accuracies({(0, 63): (1.0, 1.0)}), [(0, 63), (63, 0)])


# --------------------------------------------------------------------------- M: the model rule

@pytest.mark.parametrize("flags, label, count", [
    ([True, True, True, False], INFERRED, 3),      # 3 of 4
    ([True, True, False, False], NOT_INFERRED, 2),  # exactly half is not more than half
    ([False, False, False, False], NOT_INFERRED, 0),
    ([True, True, False], INFERRED, 2),             # 2 of 3 (torus seed 1 has 3 held-out LR seam edges)
    ([True, False, False], NOT_INFERRED, 1),
    ([True, True], INFERRED, 2),                    # level 2: every edge
    ([True, False], NOT_INFERRED, 1),
    ([True], INFERRED, 1),                          # level 1
    ([False], NOT_INFERRED, 0),
])
def test_model_is_inferred_at_more_than_half_of_its_held_out_left_right_seam_edges(flags, label, count):
    edges = dict(zip(MOBIUS_SEED_0_LEVEL_4, flags))
    edges[(2, 3)] = True   # non-seam held-out edges never count
    edges[(19, 27)] = False
    result = classify_left_right_seam_moves_inferred(records_for(edges), "mobius", N)
    assert (result["label"], result["num_inferred"], result["num_held_out_left_right_seam_edges"]) == (label, count, len(flags))
    assert majority_of_edges_inferred(flags) is (label == INFERRED)
    assert [entry["edge"] for entry in result["edges"]] == sorted([list(edge) for edge in MOBIUS_SEED_0_LEVEL_4[:len(flags)]])


def test_model_rule_under_the_both_directions_rule_and_under_the_mean_rule_can_differ():
    # level 1: the single edge is fully right in one direction and fully wrong in the other
    records = held_out_edge_records_under_both_edge_rules(accuracies({(16, 47): (1.0, 0.0), (2, 3): (1.0, 1.0)}), [(16, 47), (2, 3)])
    assert classify_left_right_seam_moves_inferred(records, "mobius", N)["label"] == NOT_INFERRED
    assert classify_left_right_seam_moves_inferred(records, "mobius", N, MEAN_RULE_KEY)["label"] == INFERRED


def test_level_0_model_and_a_board_without_a_left_right_seam_carry_no_moves_label():
    level_0 = classify_left_right_seam_moves_inferred(records_for({(2, 3): True, (19, 27): True}), "mobius", N)
    assert level_0["label"] is None and level_0["num_held_out_left_right_seam_edges"] == 0 and "held out" in level_0["no_label_reason"]
    assert majority_of_edges_inferred([]) is None
    assert classify_left_right_seam_moves_inferred(records_for({(2, 3): True}), "flat_grid", N)["label"] is None


def test_top_bottom_seam_edges_of_klein_bottle_and_torus_are_not_left_right_seam_edges():
    # (2, 58) and (4, 60) cross the top-bottom seam; (16, 47) crosses klein_bottle's flipped left-right seam
    records = records_for({(2, 58): True, (4, 60): True, (16, 47): False})
    assert [record["edge"] for record in restrict_edge_records_to_left_right_seam(records, "klein_bottle", N)] == [[16, 47]]
    result = classify_left_right_seam_moves_inferred(records, "klein_bottle", N)
    assert result["label"] == NOT_INFERRED and result["num_held_out_left_right_seam_edges"] == 1
    # on the torus the left-right seam is straight: (0, 7) is a seam edge, (16, 47) is not an edge at all
    assert [record["edge"] for record in restrict_edge_records_to_left_right_seam(records_for({(0, 7): True, (2, 58): True}), "torus", N)] == [[0, 7]]


def test_pre_registration_14_function_keeps_its_default_field_and_reads_the_new_one_on_request():
    records = [{"edge": [0, 63], "inferred": True, BOTH_DIRECTIONS_KEY: False}, {"edge": [15, 48], "inferred": True, BOTH_DIRECTIONS_KEY: False},
               {"edge": [16, 47], "inferred": True, BOTH_DIRECTIONS_KEY: True}]
    assert left_right_seam_moves_inferred(records, "mobius", N)["num_inferred"] == 3
    assert left_right_seam_moves_inferred(records, "mobius", N, inferred_key=BOTH_DIRECTIONS_KEY)["inferred"] is False


# --------------------------------------------------------------------------- M item 6: prediction breakdown

def test_prediction_breakdown_sorts_predictions_into_the_four_categories_in_order():
    # 0 -> 63: source (0, 0), true square (7, 7) = 63, same-row partner (0, 7) = 7; the other held-out edges' right-column
    # squares are 15, 47 and 23
    breakdown = left_right_seam_prediction_breakdown(
        {"63": 10, "7": 30, "15": 4, "47": 3, "23": 2, "48": 5, "0": 6, "not_a_square": 4}, 0, 63, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    assert breakdown["true_square"] == 63 and breakdown["same_row_partner_square"] == 7
    assert breakdown["other_held_out_left_right_partner_squares"] == [15, 23, 47]
    assert breakdown["counts"] == {"true_square": 10, "same_row_partner": 30, "another_held_out_left_right_partner": 9, "anything_else": 15}
    assert breakdown["num_walks"] == 64 and sum(breakdown["fractions"].values()) == pytest.approx(1.0)
    assert breakdown["fractions"]["true_square"] == 10 / 64 and tuple(breakdown["fractions"]) == PREDICTION_CATEGORIES
    # the opposite direction 63 -> 0: source (7, 7), true (0, 0) = 0, same-row partner (7, 0) = 56, others in column 0
    reverse = left_right_seam_prediction_breakdown({"0": 1, "56": 2, "48": 3, "16": 4, "40": 5, "63": 6}, 63, 0, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    assert reverse["same_row_partner_square"] == 56 and reverse["other_held_out_left_right_partner_squares"] == [16, 40, 48]
    assert reverse["counts"] == {"true_square": 1, "same_row_partner": 2, "another_held_out_left_right_partner": 12, "anything_else": 6}


def test_prediction_breakdown_in_a_mirror_pair_counts_the_shared_square_as_same_row_partner():
    # (16, 47) joins rows 5 and 2, (23, 40) joins rows 2 and 5. 23 -> 40: source (2, 7), true (5, 0) = 40, same-row partner
    # (2, 0) = 16, which is ALSO the left-column square of the other held-out edge: the order of precedence decides
    mirror_pair = [(16, 47), (23, 40)]
    breakdown = left_right_seam_prediction_breakdown({"16": 60, "40": 4}, 23, 40, "mobius", N, mirror_pair)
    assert breakdown["same_row_partner_square"] == 16 and breakdown["other_held_out_left_right_partner_squares"] == [16]
    assert breakdown["counts"] == {"true_square": 4, "same_row_partner": 60, "another_held_out_left_right_partner": 0, "anything_else": 0}


def test_prediction_breakdown_at_level_1_has_no_other_partner_and_on_a_straight_seam_no_same_row_category():
    level_1 = left_right_seam_prediction_breakdown({"47": 64}, 16, 47, "mobius", N, [(16, 47)])
    assert level_1["other_held_out_left_right_partner_squares"] == [] and level_1["counts"]["true_square"] == 64
    # cylinder: 7 -> 0 stays in row 0, so the same-row partner is the true square; the true square takes precedence
    straight = left_right_seam_prediction_breakdown({"0": 50, "56": 10, "16": 4}, 7, 0, "cylinder", N, [(0, 7), (16, 23)])
    assert straight["same_row_partner_is_the_true_square"] is True
    assert straight["counts"] == {"true_square": 50, "same_row_partner": 0, "another_held_out_left_right_partner": 4, "anything_else": 10}


def test_prediction_breakdown_rejects_edges_that_are_not_held_out_left_right_seam_edges_and_pools_counts():
    with pytest.raises(ValueError, match="does not cross"):
        left_right_seam_prediction_breakdown({"3": 1}, 2, 3, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    with pytest.raises(ValueError, match="not one of the held-out"):
        left_right_seam_prediction_breakdown({"56": 1}, 7, 56, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    with pytest.raises(ValueError, match="not a square"):
        left_right_seam_prediction_breakdown({"64": 1}, 0, 63, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    first = left_right_seam_prediction_breakdown({"63": 64}, 0, 63, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    second = left_right_seam_prediction_breakdown({"56": 64}, 63, 0, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    pooled = pool_prediction_breakdowns([first, second])
    assert pooled["num_walks"] == 128 and pooled["num_directed_edges"] == 2
    assert pooled["fractions"] == {"true_square": 0.5, "same_row_partner": 0.5, "another_held_out_left_right_partner": 0.0, "anything_else": 0.0}
    empty = left_right_seam_prediction_breakdown({}, 0, 63, "mobius", N, MOBIUS_SEED_0_LEVEL_4)
    assert empty["fractions"] is None and pool_prediction_breakdowns([])["fractions"] is None


# --------------------------------------------------------------------------- S: seam closure at the held-out edges

def test_seam_closed_at_held_out_on_a_flipped_and_on_an_untwisted_map():
    held_out = MOBIUS_SEED_0_LEVEL_4 + [(2, 3)]
    own = left_right_seam_closure(embedding_of("mobius"), "mobius", N, held_out)
    untwisted = left_right_seam_closure(embedding_of("cylinder"), "mobius", N, held_out)
    assert classify_seam_closed_at_held_out(own["seam_closed"]) == SEAM_CLOSED and own["num_held_out_seam_edges"] == 4
    assert classify_seam_closed_at_held_out(untwisted["seam_closed"]) == SEAM_NOT_CLOSED
    assert own["mean_ratio_true"] <= 1.5 < untwisted["mean_ratio_true"]
    # level 0: no held-out LR seam edge, so the rule is undefined and the model carries no label
    assert classify_seam_closed_at_held_out(left_right_seam_closure(embedding_of("mobius"), "mobius", N, [(2, 3)])["seam_closed"]) is None


def test_seam_closure_on_flagged_edges_only_rests_on_criterion_i_alone():
    flagged_only = left_right_seam_closure(embedding_of("mobius"), "mobius", N, [(24, 39), (31, 32)])  # both join rows 3 and 4
    assert flagged_only["criterion_ii"] == "NOT_APPLICABLE" and flagged_only["seam_closed_rests_on_criterion_i_alone"] is True
    assert classify_seam_closed_at_held_out(flagged_only["seam_closed"]) == SEAM_CLOSED


# --------------------------------------------------------------------------- Q-share

@pytest.mark.parametrize("uniform, biased, outcome", [
    (NOT_INFERRED, INFERRED, SHARE_MATTERS),
    (NOT_INFERRED, NOT_INFERRED, NO_EFFECT),
    (INFERRED, INFERRED, ALREADY_INFERRED),
    (INFERRED, NOT_INFERRED, SHARE_HURTS),
    (SEEDS_DISAGREE, INFERRED, UNDETERMINED),
    (NOT_INFERRED, SEEDS_DISAGREE, UNDETERMINED),
    (INSUFFICIENT, NOT_INFERRED, UNDETERMINED),
    (INFERRED, INSUFFICIENT, UNDETERMINED),
    (SEEDS_DISAGREE, INSUFFICIENT, UNDETERMINED),
    (NOT_YET_RUN, INFERRED, NOT_YET_RUN),      # partial sets only, not a label of the pre-registration
    (NOT_INFERRED, NOT_YET_RUN, NOT_YET_RUN),
    (INSUFFICIENT, NOT_YET_RUN, NOT_YET_RUN),
])
def test_share_outcome_table(uniform, biased, outcome):
    assert classify_seam_share_outcome(uniform, biased) == outcome


def test_share_outcome_rejects_a_label_that_is_not_a_moves_cell_label():
    with pytest.raises(ValueError):
        classify_seam_share_outcome("HELD", INFERRED)


# --------------------------------------------------------------------------- Q-examples: per seed

@pytest.mark.parametrize("level_k_valid, level_k_label, level_4_valid, level_4_flags, status", [
    (True, INFERRED, True, [False, False], GAINED),       # level 2: neither edge inferred at level 4
    (True, INFERRED, True, [True, False], GAINED),        # 1 of 2 is not more than half
    (True, INFERRED, True, [True, True], ALREADY),
    (True, INFERRED, True, [False], GAINED),              # level 1
    (True, INFERRED, True, [True], ALREADY),              # the edge was inferred at level 4, in a model NOT_INFERRED on count
    (True, NOT_INFERRED, True, [False, False], None),     # nothing gained
    (True, NOT_INFERRED, True, [True, True], None),
    (False, INFERRED, True, [False], None),               # WALK_INVALID level-k model counts on neither side
    (True, INFERRED, False, [False], None),               # WALK_INVALID level-4 model counts on neither side
    (None, None, True, [False], None),                    # level-k run not present
    (True, INFERRED, None, None, None),                   # level-4 run not present
])
def test_examples_seed_status(level_k_valid, level_k_label, level_4_valid, level_4_flags, status):
    assert classify_seam_examples_seed_status(level_k_valid, level_k_label, level_4_valid, level_4_flags) == status


def test_examples_seed_status_needs_the_level_4_flags_of_a_valid_pair():
    with pytest.raises(ValueError):
        classify_seam_examples_seed_status(True, INFERRED, True, [])
    with pytest.raises(ValueError):
        classify_seam_examples_seed_status(True, None, True, [True])


# --------------------------------------------------------------------------- Q-examples: outcome

def examples_outcome(level_k_models: list[tuple[bool, str | None]], level_4_models: list[tuple[bool, list[bool]]]) -> dict:
    """Walk a (board, share, k) through R0 and the per-seed rule. Models: (valid, label) and (valid, flags of the k edges)."""
    cell = aggregate_cell_label([label for _valid, label in level_k_models], [valid for valid, _label in level_k_models])["cell_label"]
    statuses = [classify_seam_examples_seed_status(k_valid, k_label if k_valid else None, four_valid, flags)
                for (k_valid, k_label), (four_valid, flags) in zip(level_k_models, level_4_models)]
    return classify_seam_examples_outcome(cell, statuses)


def test_examples_matter_when_two_seeds_gained_and_one_already():
    result = examples_outcome([(True, INFERRED)] * 3, [(True, [False, False]), (True, [False, True]), (True, [True, True])])
    assert result["outcome"] == EXAMPLES_MATTER and result["per_seed_statuses"] == [GAINED, GAINED, ALREADY]
    assert (result["num_seeds_gained"], result["num_seeds_already"]) == (2, 1)


def test_examples_matter_when_all_three_seeds_gained():
    assert examples_outcome([(True, INFERRED)] * 3, [(True, [False])] * 3)["outcome"] == EXAMPLES_MATTER


def test_only_one_seed_changed_is_undetermined_not_examples_matter():
    # the walk-through of the revisions: the level-k cell is INFERRED through seeds 0 and 1, the edges are not
    # majority-inferred at level 4 in seeds 1 and 2; only seed 1 changed
    result = examples_outcome([(True, INFERRED), (True, INFERRED), (True, NOT_INFERRED)],
                              [(True, [True, True]), (True, [False, False]), (True, [False, False])])
    assert result["level_k_cell_label"] == INFERRED and result["per_seed_statuses"] == [ALREADY, GAINED, None]
    assert result["outcome"] == UNDETERMINED


def test_level_4_inferred_outright_is_already_inferred():
    result = examples_outcome([(True, INFERRED)] * 3, [(True, [True, True])] * 3)
    assert result["outcome"] == ALREADY_INFERRED and result["num_seeds_already"] == 3
    # two ALREADY and one GAINED is still ALREADY_INFERRED
    assert examples_outcome([(True, INFERRED)] * 3, [(True, [True]), (True, [True]), (True, [False])])["outcome"] == ALREADY_INFERRED


def test_a_walk_invalid_level_4_model_with_the_two_other_seeds_split_is_undetermined():
    result = examples_outcome([(True, INFERRED)] * 3, [(False, [False, False]), (True, [False, False]), (True, [True, True])])
    assert result["per_seed_statuses"] == [None, GAINED, ALREADY] and result["outcome"] == UNDETERMINED


def test_a_walk_invalid_model_counts_on_neither_side_but_two_remaining_seeds_can_still_decide():
    gained = examples_outcome([(True, INFERRED)] * 3, [(False, [True, True]), (True, [False, False]), (True, [False, False])])
    assert gained["outcome"] == EXAMPLES_MATTER and gained["per_seed_statuses"] == [None, GAINED, GAINED]
    already = examples_outcome([(False, INFERRED), (True, INFERRED), (True, INFERRED)], [(True, [True])] * 3)
    assert already["level_k_cell_label"] == INFERRED and already["outcome"] == ALREADY_INFERRED and already["per_seed_statuses"] == [None, ALREADY, ALREADY]
    # an excluded level-k model and an excluded level-4 model in different seeds leave one seed: neither condition holds
    one_left = examples_outcome([(False, INFERRED), (True, INFERRED), (True, INFERRED)], [(True, [False]), (False, [False]), (True, [False])])
    assert one_left["per_seed_statuses"] == [None, None, GAINED] and one_left["outcome"] == UNDETERMINED


def test_level_k_cell_not_inferred_is_no_effect_whatever_level_4_shows():
    assert examples_outcome([(True, NOT_INFERRED)] * 3, [(True, [False, False])] * 3)["outcome"] == NO_EFFECT
    result = examples_outcome([(True, NOT_INFERRED), (True, NOT_INFERRED), (True, INFERRED)], [(True, [False])] * 3)
    assert result["per_seed_statuses"] == [None, None, GAINED] and result["outcome"] == NO_EFFECT


def test_level_k_cell_without_a_label_is_undetermined():
    disagree = examples_outcome([(True, INFERRED), (True, NOT_INFERRED), (False, INFERRED)], [(True, [False])] * 3)
    assert disagree["level_k_cell_label"] == SEEDS_DISAGREE and disagree["outcome"] == UNDETERMINED
    insufficient = examples_outcome([(True, INFERRED), (False, INFERRED), (False, INFERRED)], [(True, [False])] * 3)
    assert insufficient["level_k_cell_label"] == INSUFFICIENT and insufficient["outcome"] == UNDETERMINED
    assert classify_seam_examples_outcome(NOT_YET_RUN, [None, None, None])["outcome"] == NOT_YET_RUN  # partial sets only
    with pytest.raises(ValueError):
        classify_seam_examples_outcome(INFERRED, ["INFERRED", None, None])


# the walk-through table of Revision 2. Per seed: G = GAINED, A = ALREADY, N = level-k model NOT_INFERRED,
# XK / X4 = that seed's level-k / level-4 model is WALK_INVALID
_WALK_THROUGH_SEEDS = {
    "G": ((True, INFERRED), (True, [False])), "A": ((True, INFERRED), (True, [True])), "N": ((True, NOT_INFERRED), (True, [False])),
    "XK": ((False, INFERRED), (True, [False])), "X4": ((True, INFERRED), (False, [False])),
}


@pytest.mark.parametrize("seeds, level_k_cell, outcome", [
    ("A A G", INFERRED, ALREADY_INFERRED),     # "A, A, any"
    ("A A N", INFERRED, ALREADY_INFERRED),
    ("A A A", INFERRED, ALREADY_INFERRED),     # level 4 INFERRED on all 4 edges
    ("G G G", INFERRED, EXAMPLES_MATTER),      # level 4 INFERRED on 3 of 4; the level-k edge is the fourth
    ("G G A", INFERRED, EXAMPLES_MATTER),
    ("G A N", INFERRED, UNDETERMINED),
    ("G A X4", INFERRED, UNDETERMINED),        # level-4 model invalid, level-k model INFERRED
    ("G G XK", INFERRED, EXAMPLES_MATTER),     # level-k model invalid
    ("G N XK", SEEDS_DISAGREE, UNDETERMINED),
    ("N N XK", NOT_INFERRED, NO_EFFECT),
    ("G N N", NOT_INFERRED, NO_EFFECT),
])
def test_examples_walk_throughs_of_the_pre_registration(seeds, level_k_cell, outcome):
    models = [_WALK_THROUGH_SEEDS[name] for name in seeds.split()]
    result = examples_outcome([level_k for level_k, _ in models], [level_4 for _, level_4 in models])
    assert (result["level_k_cell_label"], result["outcome"]) == (level_k_cell, outcome)


def test_non_monotone_pattern_is_level_2_examples_matter_with_level_1_no_effect():
    assert is_non_monotone_examples_pattern(EXAMPLES_MATTER, NO_EFFECT) is True
    for level_2, level_1 in ((EXAMPLES_MATTER, EXAMPLES_MATTER), (NO_EFFECT, EXAMPLES_MATTER), (NO_EFFECT, NO_EFFECT),
                             (EXAMPLES_MATTER, UNDETERMINED), (ALREADY_INFERRED, NO_EFFECT)):
        assert is_non_monotone_examples_pattern(level_2, level_1) is False


# --------------------------------------------------------------------------- Q-shape

def test_shape_part_i_is_over_all_eight_left_right_seam_edges_with_the_flagged_ones_out_of_the_comparison():
    own = left_right_seam_shape_part_i(embedding_of("mobius"), "mobius", N)
    assert own["passes"] is True and own["num_left_right_seam_edges"] == 8 and own["num_unflagged_edges"] == 6
    assert sorted(tuple(entry["edge"]) for entry in own["edges"]) == sorted(tuple(sorted(edge)) for edge in MOBIUS_LEFT_RIGHT_EDGES)
    assert [entry["rows_joined"] for entry in own["edges"] if entry["adjacent_partner_flag"]] == [[3, 4], [4, 3]]
    assert own["mean_ratio_true_all_edges"] == pytest.approx(np.mean([entry["ratio_true"] for entry in own["edges"]]))
    unflagged = [entry for entry in own["edges"] if not entry["adjacent_partner_flag"]]
    assert own["mean_ratio_true_unflagged_edges"] == pytest.approx(np.mean([entry["ratio_true"] for entry in unflagged]))
    assert own["mean_ratio_other_unflagged_edges"] == pytest.approx(np.mean([entry["ratio_other"] for entry in unflagged]))
    # the same numbers as rule S when every LR seam edge is given as the set to average over
    closure = left_right_seam_closure(embedding_of("mobius"), "mobius", N, MOBIUS_LEFT_RIGHT_EDGES)
    assert own["mean_ratio_true_all_edges"] == closure["mean_ratio_true"] and own["passes"] == closure["seam_closed"]


def test_shape_part_i_fails_on_an_untwisted_map_and_is_undefined_without_a_left_right_seam():
    untwisted = left_right_seam_shape_part_i(embedding_of("cylinder"), "mobius", N)
    assert untwisted["passes"] is False and untwisted["mean_ratio_true_within_limit"] is False
    assert left_right_seam_shape_part_i(embedding_of("klein_bottle"), "klein_bottle", N)["passes"] is True
    assert left_right_seam_shape_part_i(embedding_of("flat_grid"), "flat_grid", N)["passes"] is None


def test_shape_part_i_needs_both_the_limit_and_the_comparison_with_the_other_gluing():
    # the same straight-seam map read as a cylinder (its own board) and as a mobius strip (the other gluing is the closer one)
    points = embedding_of("cylinder")
    assert left_right_seam_shape_part_i(points, "cylinder", N)["passes"] is True
    read_as_mobius = left_right_seam_shape_part_i(points, "mobius", N)
    assert read_as_mobius["mean_ratio_true_below_mean_ratio_other_on_unflagged_edges"] is False and read_as_mobius["passes"] is False
    # the limit alone: the flipped map scaled so that it is unchanged still passes; a limit below its mean ratio fails it
    own = left_right_seam_shape_part_i(embedding_of("mobius"), "mobius", N)
    assert own["mean_ratio_true_within_limit"] is True and own["mean_ratio_true_below_mean_ratio_other_on_unflagged_edges"] is True
    assert own["max_mean_ratio_true"] == 1.5


@pytest.mark.parametrize("part_i, margin, label", [
    (True, 0.05, SHAPE_HELD),
    (True, 1e-9, SHAPE_HELD),
    (True, 0.0, SHAPE_NOT_HELD),          # margin > 0 is strict
    (True, -0.08, SHAPE_NOT_HELD),        # seam closed at every edge, margin negative
    (False, 0.05, SHAPE_NOT_HELD),
    (False, -0.08, SHAPE_NOT_HELD),
    (None, 0.05, None),
    (True, None, None),
    (True, float("nan"), None),
])
def test_shape_held_needs_both_parts(part_i, margin, label):
    result = classify_shape_held(part_i, margin)
    assert result["label"] == label
    assert result["part_i_passes"] is part_i
    assert result["part_ii_passes"] is (None if margin is None or np.isnan(margin) else margin > 0)


def test_shape_held_on_the_boards_own_map_and_not_held_on_the_untwisted_map():
    from src.analysis.board_representation_geometry import rsa_selection_statistics

    candidates = ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle")
    for embedding_topology, expected in (("mobius", SHAPE_HELD), ("cylinder", SHAPE_NOT_HELD)):
        points = embedding_of(embedding_topology)
        margin = rsa_selection_statistics(points, N, "mobius", candidates, num_permutations=0, num_bootstrap_resamples=1,
                                          rng=np.random.default_rng(0)).margin
        assert classify_shape_held(left_right_seam_shape_part_i(points, "mobius", N)["passes"], margin)["label"] == expected


# --------------------------------------------------------------------------- Q-control

@pytest.mark.parametrize("control_cell_label, flag", [
    (INFERRED, None),
    (NOT_INFERRED, BIAS_DISTORTS),
    (SEEDS_DISAGREE, CONTROL_UNDETERMINED),
    (INSUFFICIENT, CONTROL_UNDETERMINED),
    (NOT_YET_RUN, NOT_YET_RUN),   # partial sets only
])
def test_control_flag(control_cell_label, flag):
    assert classify_control_flag(control_cell_label) == flag


def test_control_cells_walked_through_r0():
    def flag_of(labels, valid):
        return classify_control_flag(aggregate_cell_label(labels, valid)["cell_label"])

    assert flag_of([INFERRED, INFERRED, INFERRED], [True, True, True]) is None
    assert flag_of([NOT_INFERRED, NOT_INFERRED, INFERRED], [True, True, True]) == BIAS_DISTORTS       # a control NOT_INFERRED
    assert flag_of([NOT_INFERRED, INFERRED, INFERRED], [True, True, False]) == CONTROL_UNDETERMINED   # a control SEEDS_DISAGREE
    assert flag_of([INFERRED, INFERRED, INFERRED], [True, False, False]) == CONTROL_UNDETERMINED      # INSUFFICIENT
    with pytest.raises(ValueError):
        classify_control_flag("SEAM_CLOSED")
