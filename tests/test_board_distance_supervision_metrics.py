"""Tests for src/analysis/board_distance_supervision_metrics.py (pre-registration 14, rules after Revision 3).

Synthetic embeddings and hand-made bin arrays with known answers for every rule, edge cases, and regression checks
against the design-time tables of the pre-registration's section 2.8, which use only the already-seen walks-only
(A0) models of pre-registration 07 and the boards' distances (no A1 / A2 model):
  - "A0 under the final Q2 rules" (per-edge ratios, SEAM_CLOSED, LR_SEAM_MOVES_INFERRED, outcome);
  - "Design-time null check of the Q4 statistic" and "The old single-model Q4 statistic on A0";
  - "Pairs that enter each Q3 label" and "Reachability of the Q3 labels".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.analysis.board_distance_supervision_metrics import (
    AMBIGUOUS,
    BEHAVIOUR_ONLY,
    DECREASES,
    DETOUR,
    DISTANCE_MEMORIZED,
    DISTANCE_NOT_LEARNED,
    GEOMETRY_ONLY,
    HELD,
    INCREASES,
    INSUFFICIENT,
    METRIC_CARRIED,
    METRIC_NOT_CARRIED,
    MIXED,
    NO_CONSISTENT_PAIRED_CHANGE,
    NOT_APPLICABLE,
    NOT_HELD,
    OTHER,
    SEEDS_DISAGREE,
    TOO_FEW_PAIRS,
    TRUE,
    TWIN,
    UNPAIRED,
    VALID,
    WALK_INVALID,
    aggregate_cell_label,
    bin_accuracy,
    classify_held_out_dependent_pair_predictions,
    classify_metric_carried,
    classify_model_validity,
    classify_twisted_board_model_outcome,
    distance_accuracy_by_pair_class,
    distance_supervision_effect_on_own_board_rho,
    interior_horizontal_edge_length_correlation,
    interior_horizontal_edges,
    left_right_seam_closure,
    left_right_seam_edges_with_other_gluing_partners,
    left_right_seam_moves_inferred,
    paired_log_ratio_edge_length_correlation,
    paired_sign_test_with_mean_difference,
    rsa_against_distance_matrix,
    top_bottom_seam_closure,
)
from src.analysis.board_representation_geometry import classical_mds_embedding, rsa_model_selection_matrix
from src.data.board_edge_lengths_and_distance_queries import (
    build_board_edge_lengths,
    classify_held_out_edge_kinds,
    classify_square_pairs,
    compute_untwisted_twin_distance_matrix,
    compute_weighted_shortest_path_distances,
    distance_to_bin,
    remove_edges_from_length_matrix,
    unordered_pairs_to_ordered_pairs,
)
from src.data.board_topologies import build_board_move_table, compute_geodesic_distance_matrix, list_seam_crossing_edges

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP_FORCING_RESULTS = REPO_ROOT / "results" / "board_map_forcing_8x8"
PRIMARY_SITE_KEY = "site::blocks.0.hook_resid_pre"
N = 8
GLUED_TOPOLOGIES = ("cylinder", "mobius", "torus", "klein_bottle")
TWIN_TOPOLOGY = {"cylinder": "mobius", "mobius": "cylinder", "torus": "klein_bottle", "klein_bottle": "torus"}


# --------------------------------------------------------------------------- helpers

def _board_distances(topology: str, metric: str) -> np.ndarray:
    return compute_weighted_shortest_path_distances(build_board_edge_lengths(topology, N, metric).edge_length_matrix)


def _curved_lengths(topology: str) -> np.ndarray:
    return build_board_edge_lengths(topology, N, "curved").horizontal_edge_length_by_row


def _cylinder_coordinates(board_size: int = N, angle_step: float | None = None, chord_by_row=None) -> np.ndarray:
    """Columns on a circle (neighbour chord 1, or chord_by_row[r] in row r), rows along the axis.

    A smaller angle_step than 2 pi / board_size leaves the band open between the last and the first column.
    """
    angle_step = 2 * np.pi / board_size if angle_step is None else angle_step
    rows, cols = np.divmod(np.arange(board_size ** 2), board_size)
    chords = np.ones(board_size) if chord_by_row is None else np.asarray(chord_by_row, dtype=float)
    radius = chords[rows] / (2 * np.sin(angle_step / 2))
    return np.stack([radius * np.cos(cols * angle_step), radius * np.sin(cols * angle_step), rows.astype(float)], axis=1)


def _mobius_coordinates(board_size: int = N, radius: float = 4.0, row_step: float = 0.5) -> np.ndarray:
    """Standard Mobius band in R^3: going once round (angle u) turns the cross-section by half a turn."""
    rows, cols = np.divmod(np.arange(board_size ** 2), board_size)
    u = 2 * np.pi * cols / board_size
    width = (rows - (board_size - 1) / 2) * row_step
    ring = radius + width * np.cos(u / 2)
    return np.stack([ring * np.cos(u), ring * np.sin(u), width * np.sin(u / 2)], axis=1)


def _stretched_flat_embedding(horizontal_lengths: np.ndarray) -> np.ndarray:
    """Flat board whose row r has its squares horizontal_lengths[r] apart."""
    rows, cols = np.divmod(np.arange(N * N), N)
    return np.stack([cols * np.asarray(horizontal_lengths)[rows], rows.astype(float)], axis=1)


def _seam_edges_of_rows(topology: str, rows: list[int], board_size: int = N) -> list[tuple[int, int]]:
    records = left_right_seam_edges_with_other_gluing_partners(topology, board_size)
    return [records[row]["true_edge"] for row in rows]


def _load_map_forcing_model(topology: str, seed: int):
    run = MAP_FORCING_RESULTS / f"{topology}_seed{seed}"
    representation_path = run / "node_representations" / "step_020000.npz"
    metadata_path = run / "dataset_metadata.json"
    if not representation_path.exists() or not metadata_path.exists():
        pytest.skip(f"pre-registration 07 results not downloaded: {run}")
    embeddings = np.load(representation_path)[PRIMARY_SITE_KEY]
    held_out = [tuple(edge) for edge in json.loads(metadata_path.read_text())["held_out_undirected_edges"]]
    return embeddings, held_out


def _load_map_forcing_held_out_edge_records(topology: str, seed: int) -> list[dict]:
    path = MAP_FORCING_RESULTS / "preregistered_summary" / "per_model" / f"{topology}_seed{seed}.json"
    if not path.exists():
        pytest.skip(f"pre-registration 07 summary not present: {path}")
    q3 = json.loads(path.read_text())["q3"]
    return [record for class_name in ("seam", "non_seam") if q3.get(class_name) for record in q3[class_name]["edges"]]


# --------------------------------------------------------------------------- R0: cell aggregation

def test_cell_label_is_the_label_shared_by_two_of_three_seeds():
    all_valid = [True, True, True]
    assert aggregate_cell_label([HELD, HELD, NOT_HELD], all_valid)["cell_label"] == HELD
    assert aggregate_cell_label([HELD, HELD, HELD], all_valid)["cell_label"] == HELD
    assert aggregate_cell_label([HELD, GEOMETRY_ONLY, NOT_HELD], all_valid)["cell_label"] == SEEDS_DISAGREE
    # model-level labels of Q3 are ordinary labels for R0
    assert aggregate_cell_label([TOO_FEW_PAIRS, TOO_FEW_PAIRS, TRUE], all_valid)["cell_label"] == TOO_FEW_PAIRS
    assert aggregate_cell_label([MIXED, DETOUR, MIXED], all_valid)["cell_label"] == MIXED
    result = aggregate_cell_label([HELD, HELD, NOT_HELD], all_valid)
    assert result["label_counts"] == {HELD: 2, NOT_HELD: 1} and result["num_valid_models"] == 3
    json.dumps(result)


def test_cell_label_with_excluded_models_and_models_without_a_label():
    # an excluded model carries no label and cannot be one of the two that share it; the denominator stays 3
    one_excluded = aggregate_cell_label([HELD, HELD, HELD], [True, True, False])
    assert one_excluded["cell_label"] == HELD and one_excluded["per_seed_labels"] == [HELD, HELD, None]
    assert aggregate_cell_label([HELD, NOT_HELD, HELD], [True, True, False])["cell_label"] == SEEDS_DISAGREE
    # fewer than 2 label-carrying models (Revision 4)
    assert aggregate_cell_label([HELD, HELD, HELD], [True, False, False])["cell_label"] == INSUFFICIENT
    assert aggregate_cell_label([None, None, None], [False, False, False])["cell_label"] == INSUFFICIENT
    # VALID models that carry no label (UNPAIRED in Q4) do not count either
    unpaired = aggregate_cell_label([METRIC_CARRIED, None, None], [True, True, True])
    assert unpaired["cell_label"] == INSUFFICIENT and unpaired["num_models_with_a_label"] == 1
    assert aggregate_cell_label([METRIC_CARRIED, METRIC_NOT_CARRIED, None], [True, True, True])["cell_label"] == SEEDS_DISAGREE
    assert aggregate_cell_label([METRIC_CARRIED, METRIC_CARRIED, None], [True, True, True])["cell_label"] == METRIC_CARRIED
    with pytest.raises(ValueError):
        aggregate_cell_label([HELD], [True, True])


# --------------------------------------------------------------------------- RV: accuracy and validity

def test_bin_accuracy_and_per_class_accuracy_by_hand():
    true_bins = np.array([2, 4, 6, 8, 1, 4])
    predicted = np.array([2, 5, 8, 8, 1, 7])
    assert bin_accuracy(predicted[:4], true_bins[:4]) == {
        "num_pairs": 4, "exact_bin_accuracy": 0.5, "within_one_bin_accuracy": 0.75, "mean_absolute_error_edge_units": 0.375,
        "mean_signed_bin_error": 0.75}
    assert bin_accuracy(np.array([3, 5]), np.array([4, 4]))["mean_signed_bin_error"] == 0.0  # signed errors cancel
    assert bin_accuracy(np.array([], dtype=int), np.array([], dtype=int))["within_one_bin_accuracy"] is None
    labels = ["trained_ordinary"] * 4 + ["ordinary_held_out", "held_out_dependent"]
    result = distance_accuracy_by_pair_class(predicted, true_bins, labels,
                                             pooled_classes={"trained_pairs": ("trained_ordinary", "held_out_dependent")})
    assert result["trained_ordinary"]["within_one_bin_accuracy"] == 0.75
    assert result["ordinary_held_out"] == {"num_pairs": 1, "exact_bin_accuracy": 1.0, "within_one_bin_accuracy": 1.0,
                                           "mean_absolute_error_edge_units": 0.0, "mean_signed_bin_error": 0.0}
    assert result["held_out_dependent"]["within_one_bin_accuracy"] == 0.0
    assert result["trained_pairs"]["num_pairs"] == 5 and result["trained_pairs"]["within_one_bin_accuracy"] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        distance_accuracy_by_pair_class(predicted, true_bins[:3], labels)
    with pytest.raises(ValueError):
        distance_accuracy_by_pair_class(predicted, true_bins, labels, pooled_classes={"trained_ordinary": ("ordinary_held_out",)})


def test_bins_round_half_up_as_in_the_data_module():
    assert distance_to_bin(np.array([0.0, 1.0, 7.0])).tolist() == [0, 2, 14]
    assert distance_to_bin(np.array([0.25, 0.75, 1.25])).tolist() == [1, 2, 3]  # exact halves go up
    assert distance_to_bin(np.array([15.4, 20.0, np.inf])).tolist() == [31, 31, 31]


def test_validity_rule():
    assert classify_model_validity(0.95, 0.93, 0.99)["label"] == VALID
    boundary = classify_model_validity(0.90, 0.90, 0.10)  # both thresholds are inclusive; trained pairs do not matter
    assert boundary["label"] == VALID and boundary["valid"] is True and boundary["included_in_q2_to_q5_labels"] is True
    memorized = classify_model_validity(0.99, 0.899, 0.95)
    assert memorized["label"] == DISTANCE_MEMORIZED and memorized["valid"] is False
    assert memorized["included_in_q2_to_q5_labels"] is False and memorized["included_in_any_question"] is True
    assert classify_model_validity(0.99, 0.5, 0.90)["label"] == DISTANCE_MEMORIZED
    not_learned = classify_model_validity(0.99, 0.5, 0.899)
    assert not_learned["label"] == DISTANCE_NOT_LEARNED and not_learned["included_in_q2_to_q5_labels"] is False
    walk_invalid = classify_model_validity(0.89, 0.99, 0.99)
    assert walk_invalid["label"] == WALK_INVALID and walk_invalid["included_in_any_question"] is False
    assert classify_model_validity(0.5, 0.1, 0.1)["label"] == WALK_INVALID
    # A0 models have no distance output: only the walk part applies
    assert classify_model_validity(0.99, None, None)["label"] == VALID
    assert classify_model_validity(0.5, None, None)["label"] == WALK_INVALID
    with pytest.raises(ValueError):
        classify_model_validity(0.99, 0.95, None)


# --------------------------------------------------------------------------- Q1: paired sign test

def test_paired_sign_test_on_nine_pairs():
    baseline = [0.80] * 9
    all_up = paired_sign_test_with_mean_difference([0.85] * 9, baseline)
    assert all_up["sign_test_p_value"] == pytest.approx(2 / 512) and all_up["significant"] is True
    assert all_up["outcome"] == INCREASES and all_up["mean_difference"] == pytest.approx(0.05)
    eight_up = paired_sign_test_with_mean_difference([0.85] * 8 + [0.70], baseline)
    assert eight_up["sign_test_p_value"] == pytest.approx(20 / 512) and eight_up["outcome"] == INCREASES  # p = 0.039
    seven_up = paired_sign_test_with_mean_difference([0.85] * 7 + [0.70] * 2, baseline)
    assert seven_up["sign_test_p_value"] == pytest.approx(92 / 512) and seven_up["significant"] is False  # p = 0.18
    assert seven_up["outcome"] == NO_CONSISTENT_PAIRED_CHANGE
    all_down = paired_sign_test_with_mean_difference([0.70] * 9, baseline)
    assert all_down["outcome"] == DECREASES and all_down["increases"] == 0 and all_down["decreases"] == 9


def test_paired_sign_test_drops_and_counts_zeros_and_missing_pairs():
    result = paired_sign_test_with_mean_difference([1.0, 1.0, 2.0, 2.0, 2.0, None], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    assert result["ties"] == 2 and result["increases"] == 3 and result["decreases"] == 0
    assert result["num_pairs"] == 5 and result["num_missing_pairs"] == 1
    assert result["sign_test_p_value"] == pytest.approx(0.25)  # 3 of 3 non-zero differences
    assert result["mean_difference"] == pytest.approx(3 / 5)  # zeros stay in the mean
    all_zero = paired_sign_test_with_mean_difference([1.0, 2.0], [1.0, 2.0])
    assert all_zero["sign_test_p_value"] is None and all_zero["outcome"] == NO_CONSISTENT_PAIRED_CHANGE and all_zero["ties"] == 2
    with pytest.raises(ValueError):
        paired_sign_test_with_mean_difference([1.0], [1.0, 2.0])


def test_q1_runs_on_all_pairs_and_on_valid_pairs():
    walks_only = [0.80] * 9
    leak_free = [0.85] * 8 + [0.70]
    labels = [VALID] * 6 + [DISTANCE_MEMORIZED, DISTANCE_NOT_LEARNED, VALID]
    result = distance_supervision_effect_on_own_board_rho(leak_free, walks_only, labels)
    assert result["all_pairs"]["num_pairs"] == 9 and result["all_pairs"]["outcome"] == INCREASES
    assert result["all_pairs"]["outcome_wording"] == "Distance supervision increases own-board rho"
    assert result["valid_pairs"]["num_pairs"] == 7 and result["valid_pairs"]["increases"] == 6
    assert result["valid_pairs"]["outcome"] == NO_CONSISTENT_PAIRED_CHANGE  # 6 of 7: p = 0.125
    assert result["valid_pairs"]["outcome_wording"] == "no consistent paired change"
    assert result["valid_pairs"]["pair_included"] == [True] * 6 + [False, False, True]
    # a pair with a WALK_INVALID model is in neither run
    labels[0] = WALK_INVALID
    dropped = distance_supervision_effect_on_own_board_rho(leak_free, walks_only, labels, walks_only_arm_walk_valid=[True] * 8 + [False])
    assert dropped["num_pairs_dropped_for_a_walk_invalid_model"] == 2
    assert dropped["all_pairs"]["num_pairs"] == 7 and dropped["all_pairs"]["decreases"] == 0
    assert dropped["valid_pairs"]["num_pairs"] == 5
    with pytest.raises(ValueError):
        distance_supervision_effect_on_own_board_rho(leak_free, walks_only[:3], labels)


# --------------------------------------------------------------------------- Q2: seam partners and flags

def test_seam_partner_records_follow_the_move_table():
    assert left_right_seam_edges_with_other_gluing_partners("flat_grid", N) == []
    for topology in GLUED_TOPOLOGIES:
        records = left_right_seam_edges_with_other_gluing_partners(topology, N)
        move_table = build_board_move_table(topology, N)
        twin_table = build_board_move_table(TWIN_TOPOLOGY[topology], N)
        seam_edges = {frozenset(edge) for edge in list_seam_crossing_edges(topology, N)}
        assert len(records) == N
        for record in records:
            right_square, left_square = record["true_edge"]
            assert move_table[(right_square, "right")] == left_square
            assert frozenset(record["true_edge"]) in seam_edges
            assert record["rows_joined"] == (right_square // N, left_square // N)
            # the other gluing is the twin board's seam, seen from each endpoint
            assert record["other_gluing_edge_from_right_square"] == (right_square, twin_table[(right_square, "right")])
            assert record["other_gluing_edge_from_left_square"] == (twin_table[(left_square, "left")], left_square)
            assert not record["other_gluing_is_degenerate"]


def test_adjacent_partner_flag_is_on_rows_three_and_four_only():
    for topology in GLUED_TOPOLOGIES:
        records = left_right_seam_edges_with_other_gluing_partners(topology, N)
        flagged = [record["rows_joined"] for record in records if record["adjacent_partner"]]
        if topology in ("cylinder", "torus"):  # straight-seam edges in row 3 or row 4
            assert flagged == [(3, 3), (4, 4)]
        else:  # flipped-seam edges joining rows 3 and 4
            assert flagged == [(3, 4), (4, 3)]
        for record in records:  # the definition: true partner and other-gluing partner are vertical neighbours
            true_partner, other_partner = record["true_edge"][1], record["other_gluing_edge_from_right_square"][1]
            assert record["adjacent_partner"] == (abs(true_partner - other_partner) == N)


# --------------------------------------------------------------------------- Q2: SEAM_CLOSED on synthetic embeddings

def test_ideal_cylinder_embedding_closes_the_straight_seam_with_exact_values():
    embedding = _cylinder_coordinates()
    held_out = _seam_edges_of_rows("cylinder", [0, 2]) + [(9, 10)]  # two seam edges and one interior edge
    result = left_right_seam_closure(embedding, "cylinder", N, held_out)
    assert result["seam_closed"] is True and result["seam_closed_undefined_reason"] is None
    assert result["criterion_i_mean_ratio_true_within_limit"] is True and result["criterion_ii"] is True
    assert result["seam_closed_rests_on_criterion_i_alone"] is False
    assert result["num_held_out_seam_edges"] == 2 and result["num_unflagged_held_out_seam_edges"] == 2
    assert [record["edge"] for record in result["held_out_edges"]] == [[0, 7], [16, 23]]
    assert [record["rows_joined"] for record in result["held_out_edges"]] == [[0, 0], [2, 2]]
    assert result["mean_ratio_true"] == pytest.approx(1.0) and result["mean_ratio_true_trained_edges"] == pytest.approx(1.0)
    # the other gluing of row r joins rows r and 7 - r: one seam chord (1) and 7 - 2r rows apart
    assert [record["ratio_other"] for record in result["held_out_edges"]] == pytest.approx([np.hypot(1.0, 7.0), np.hypot(1.0, 3.0)])
    assert result["mean_ratio_other_unflagged"] == pytest.approx(np.mean([np.hypot(1.0, 7.0), np.hypot(1.0, 3.0)]))
    assert len(result["trained_edges"]) == 6
    assert left_right_seam_closure(embedding, "torus", N, held_out)["seam_closed"] is True  # same left-right seam
    json.dumps(result)


def test_ratios_use_the_rows_of_the_edge_as_the_denominator():
    # a closed band whose row r is a circle with neighbour chord chords[r] (a map that carries a curved metric)
    chords = np.array([0.5, 1.0, 1.5, 2.0, 2.0, 1.5, 1.0, 0.5])
    embedding = _cylinder_coordinates(chord_by_row=chords)
    straight = left_right_seam_closure(embedding, "cylinder", N, _seam_edges_of_rows("cylinder", [0, 2, 5]))
    assert [record["ratio_true"] for record in straight["held_out_edges"]] == pytest.approx([1.0, 1.0, 1.0])
    assert [record["row_denominator"] for record in straight["held_out_edges"]] == pytest.approx([0.5, 1.5, 1.5])
    assert straight["seam_closed"] is True
    # the all-rows reference of the exploratory measure would put the long rows above 1.5
    long_rows = left_right_seam_closure(embedding, "cylinder", N, _seam_edges_of_rows("cylinder", [3]))
    assert long_rows["all_rows_reference"]["true_gluing_held_out_edges_ratio"] == pytest.approx(2.0 / chords.mean())  # 1.6
    assert long_rows["mean_ratio_true"] == pytest.approx(1.0)
    # a flipped edge joins two rows: both rows' interior edges are pooled in the denominator
    flipped = left_right_seam_closure(embedding, "mobius", N, _seam_edges_of_rows("mobius", [1]))  # rows 1 and 6
    assert flipped["held_out_edges"][0]["rows_joined"] == [1, 6]
    assert flipped["held_out_edges"][0]["row_denominator"] == pytest.approx(1.0)
    mixed_rows = np.array([0.5, 1.0, 1.5, 2.0, 2.0, 1.5, 3.0, 0.5])
    pooled = left_right_seam_closure(_cylinder_coordinates(chord_by_row=mixed_rows), "mobius", N, _seam_edges_of_rows("mobius", [1]))
    assert pooled["held_out_edges"][0]["row_denominator"] == pytest.approx((1.0 + 3.0) / 2)


def test_cylinder_embedding_does_not_close_the_flipped_seam():
    embedding = _cylinder_coordinates()
    outer = left_right_seam_closure(embedding, "mobius", N, _seam_edges_of_rows("mobius", [0, 7]))
    assert outer["seam_closed"] is False
    assert outer["criterion_i_mean_ratio_true_within_limit"] is False and outer["criterion_ii"] is False
    assert outer["mean_ratio_true"] == pytest.approx(np.hypot(1.0, 7.0)) and outer["mean_ratio_other"] == pytest.approx(1.0)


def test_ideal_mobius_embedding_closes_the_flipped_seam_and_not_the_straight_one():
    embedding = _mobius_coordinates()
    for rows in ([0, 7], [1, 2, 5, 6], list(range(N))):
        own = left_right_seam_closure(embedding, "mobius", N, _seam_edges_of_rows("mobius", rows))
        assert own["seam_closed"] is True and own["mean_ratio_true"] == pytest.approx(1.0, abs=0.1)
        wrong = left_right_seam_closure(embedding, "cylinder", N, _seam_edges_of_rows("cylinder", rows))
        assert wrong["seam_closed"] is False and wrong["criterion_ii"] is False


@pytest.mark.parametrize("topology", GLUED_TOPOLOGIES)
def test_classical_mds_of_each_board_closes_its_own_seam_and_not_its_twins(topology):
    embedding = classical_mds_embedding(compute_geodesic_distance_matrix(topology, N).astype(float))
    assert left_right_seam_closure(embedding, topology, N, _seam_edges_of_rows(topology, [0, 1, 6, 7]))["seam_closed"] is True
    twin = TWIN_TOPOLOGY[topology]
    assert left_right_seam_closure(embedding, twin, N, _seam_edges_of_rows(twin, [0, 1, 6, 7]))["seam_closed"] is False


def test_flagged_edges_stay_in_criterion_i_and_leave_criterion_ii():
    embedding = _cylinder_coordinates()
    # scored as a klein_bottle, the middle-row edges join rows 3 and 4: the flipped partner is one row away
    # (ratio_true = sqrt(2) <= 1.5) and the same-row partner is nearer (ratio_other = 1)
    flagged_only = left_right_seam_closure(embedding, "klein_bottle", N, _seam_edges_of_rows("klein_bottle", [3, 4]))
    assert [record["adjacent_partner_flag"] for record in flagged_only["held_out_edges"]] == [True, True]
    assert flagged_only["mean_ratio_true"] == pytest.approx(np.sqrt(2.0)) and flagged_only["mean_ratio_other"] == pytest.approx(1.0)
    assert flagged_only["criterion_ii"] == NOT_APPLICABLE and flagged_only["num_unflagged_held_out_seam_edges"] == 0
    assert flagged_only["mean_ratio_true_unflagged"] is None
    assert flagged_only["seam_closed"] is True and flagged_only["seam_closed_rests_on_criterion_i_alone"] is True
    # one unflagged edge added: criterion (ii) is decided on it alone, criterion (i) on all three
    with_unflagged = left_right_seam_closure(embedding, "klein_bottle", N, _seam_edges_of_rows("klein_bottle", [2, 3, 4]))
    assert with_unflagged["mean_ratio_true"] == pytest.approx((np.hypot(1, 3) + 2 * np.sqrt(2.0)) / 3)
    assert with_unflagged["mean_ratio_true_unflagged"] == pytest.approx(np.hypot(1, 3))
    assert with_unflagged["mean_ratio_other_unflagged"] == pytest.approx(1.0)
    assert with_unflagged["criterion_ii"] is False and with_unflagged["seam_closed"] is False
    # on a true cylinder a flagged row-4 edge counts for (i) but its near other-gluing partner cannot hurt (ii)
    straight = left_right_seam_closure(embedding, "cylinder", N, _seam_edges_of_rows("cylinder", [4, 5]))
    assert straight["num_unflagged_held_out_seam_edges"] == 1 and straight["seam_closed"] is True
    assert straight["mean_ratio_other_unflagged"] == pytest.approx(np.hypot(1.0, 3.0))


def test_seam_left_open_fails_criterion_i_only():
    # columns cover 7 * 40 = 280 degrees of the circle: the true partner is still nearer than the other-gluing one
    # for the outer rows, but 1.88 neighbour distances away
    embedding = _cylinder_coordinates(angle_step=np.deg2rad(40.0))
    result = left_right_seam_closure(embedding, "cylinder", N, _seam_edges_of_rows("cylinder", [0, 7]))
    assert result["mean_ratio_true"] == pytest.approx(np.sin(np.deg2rad(140.0)) / np.sin(np.deg2rad(20.0)))  # 1.879
    assert result["criterion_i_mean_ratio_true_within_limit"] is False and result["criterion_ii"] is True
    assert result["seam_closed"] is False
    assert left_right_seam_closure(embedding, "cylinder", N, _seam_edges_of_rows("cylinder", [0, 7]),
                                   max_mean_ratio_true=2.0)["seam_closed"] is True


def test_seam_closure_is_undefined_without_a_seam_or_without_held_out_seam_edges():
    embedding = _cylinder_coordinates()
    flat = left_right_seam_closure(embedding, "flat_grid", N, [(0, 1)])
    assert flat["seam_closed"] is None and "no left-right seam" in flat["seam_closed_undefined_reason"]
    assert flat["has_seam"] is False and flat["mean_ratio_true"] is None and flat["criterion_ii"] is None
    none_held_out = left_right_seam_closure(embedding, "cylinder", N, [(0, 1), (0, 8)])
    assert none_held_out["seam_closed"] is None and "held out" in none_held_out["seam_closed_undefined_reason"]
    assert none_held_out["mean_ratio_true_trained_edges"] == pytest.approx(1.0) and len(none_held_out["trained_edges"]) == N
    json.dumps(flat), json.dumps(none_held_out)  # plain Python values only


def test_seam_closure_input_checks_and_invariances():
    embedding = _cylinder_coordinates()
    with pytest.raises(ValueError):
        left_right_seam_closure(embedding[:10], "cylinder", N, [])
    broken = embedding.copy()
    broken[5, 0] = np.nan
    with pytest.raises(ValueError):
        left_right_seam_closure(broken, "cylinder", N, [])
    with pytest.raises(ValueError):
        left_right_seam_closure(embedding, "sphere", N, [])
    # (7, 0) and (0, 7) are the same undirected edge; lists (as read from JSON) are accepted
    assert left_right_seam_closure(embedding, "cylinder", N, [[7, 0]])["num_held_out_seam_edges"] == 1
    # translation and uniform scaling of the embedding change nothing that enters the rule
    moved = left_right_seam_closure(3.0 * embedding + 5.0, "cylinder", N, [[7, 0]])
    assert moved["mean_ratio_true"] == pytest.approx(1.0) and moved["seam_closed"] is True


def test_middle_row_of_an_odd_flipped_board_is_treated_as_flagged():
    records = left_right_seam_edges_with_other_gluing_partners("mobius", 5)
    assert [record["other_gluing_is_degenerate"] for record in records] == [False, False, True, False, False]
    only_middle = left_right_seam_closure(_mobius_coordinates(board_size=5), "mobius", 5, [records[2]["true_edge"]])
    assert only_middle["held_out_edges"][0]["adjacent_partner_flag"] is True and only_middle["criterion_ii"] == NOT_APPLICABLE


def test_top_bottom_seam_is_described_for_torus_and_klein_only():
    for topology in ("torus", "klein_bottle"):
        embedding = classical_mds_embedding(compute_geodesic_distance_matrix(topology, N).astype(float))
        result = top_bottom_seam_closure(embedding, topology, N, [(1, 57), (6, 62), (0, 7)])
        assert result["descriptive_only"] is True and result["num_held_out_seam_edges"] == 2
        assert result["mean_ratio_true"] < 1.5 and result["mean_ratio_true"] < result["mean_ratio_other"]
        assert result["mean_ratio_true"] == pytest.approx(result["mean_ratio_true_trained_edges"], rel=0.2)
        assert top_bottom_seam_closure(embedding, topology, N, [(0, 7)])["mean_ratio_true"] is None
    cylinder = top_bottom_seam_closure(_cylinder_coordinates(), "cylinder", N, [(1, 57)])
    assert cylinder["has_seam"] is False and cylinder["held_out_edges"] == []


# --------------------------------------------------------------------------- Q2: seam moves and outcomes

def test_left_right_seam_moves_inferred_needs_more_than_half():
    def records(flags, edges):
        return [{"edge": list(edge), "inferred": flag} for edge, flag in zip(edges, flags)]

    mobius_edges = [(0, 63), (15, 48), (16, 47), (23, 40)]
    assert left_right_seam_moves_inferred(records([True, True, True, False], mobius_edges), "mobius", N)["inferred"] is True
    half = left_right_seam_moves_inferred(records([True, True, False, False], mobius_edges), "mobius", N)
    assert half["inferred"] is False and half["num_inferred"] == 2 and half["num_edges"] == 4  # 2 of 4 is not more than half
    assert left_right_seam_moves_inferred(records([True, True, False], mobius_edges[:3]), "mobius", N)["inferred"] is True  # 2 of 3
    assert left_right_seam_moves_inferred(records([True, False], mobius_edges[:2]), "mobius", N)["inferred"] is False  # 1 of 2
    assert left_right_seam_moves_inferred(records([True, True], mobius_edges[:2]), "mobius", N)["inferred"] is True  # 2 of 2
    # klein_bottle seed 0 of pre-registration 07: both straight top-bottom edges inferred, both flipped edges not;
    # 07's pooled seam class called this INFERRED
    klein = [{"edge": [2, 58], "inferred": True}, {"edge": [4, 60], "inferred": True},
             {"edge": [16, 47], "inferred": False}, {"edge": [23, 40], "inferred": False}, {"edge": [2, 3], "inferred": True}]
    result = left_right_seam_moves_inferred(klein, "klein_bottle", N)
    assert result == {"num_edges": 2, "num_inferred": 0, "inferred": False, "undefined_reason": None,
                      "num_other_edge_records_ignored": 3}
    assert left_right_seam_moves_inferred(klein[:2], "klein_bottle", N)["inferred"] is None
    assert left_right_seam_moves_inferred(klein, "flat_grid", N)["inferred"] is None


def test_twisted_board_outcome_labels_and_cell_outcome():
    assert classify_twisted_board_model_outcome(True, True) == HELD
    assert classify_twisted_board_model_outcome(True, False) == GEOMETRY_ONLY
    assert classify_twisted_board_model_outcome(False, True) == BEHAVIOUR_ONLY
    assert classify_twisted_board_model_outcome(False, False) == NOT_HELD
    assert classify_twisted_board_model_outcome(None, True) is None
    # the cell outcome is R0 over the per-model outcomes: two criteria passing on different seeds is not HELD
    outcomes = [classify_twisted_board_model_outcome(closed, inferred)
                for closed, inferred in zip([True, True, False], [False, True, True])]
    assert outcomes == [GEOMETRY_ONLY, HELD, BEHAVIOUR_ONLY]
    assert aggregate_cell_label(outcomes, [True, True, True])["cell_label"] == SEEDS_DISAGREE


# --------------------------------------------------------------------------- Q3: pair classification

def _classify(predicted, true_bins, detour_bins, twin_bins=None, sub_labels=None, **kwargs):
    predicted = np.asarray(predicted)
    sub_labels = ["lr_seam"] * predicted.size if sub_labels is None else sub_labels
    broadcast = lambda bins: None if bins is None else np.broadcast_to(np.asarray(bins), predicted.shape)
    return classify_held_out_dependent_pair_predictions(predicted, broadcast(true_bins), broadcast(detour_bins),
                                                        broadcast(twin_bins), sub_labels, **kwargs)


def test_assignment_is_to_the_strictly_nearest_reference_within_one_bin():
    # references: TRUE 4, DETOUR 8 (no twin). predictions 2 .. 10
    result = _classify([2, 3, 4, 5, 6, 7, 8, 9, 10], 4, 8)
    assert result["pair_classes"].tolist() == [OTHER, TRUE, TRUE, TRUE, OTHER, DETOUR, DETOUR, DETOUR, OTHER]
    assert result["applicable_references"] == [TRUE, DETOUR]
    # references two bins apart: the bin between them is an exact tie
    result = _classify([3, 4, 5, 6, 7], 4, 6)
    assert result["pair_classes"].tolist() == [TRUE, TRUE, AMBIGUOUS, DETOUR, DETOUR]
    # references one bin apart do not enter (Revision 4): a one-bin error must not move a prediction to DETOUR
    result = _classify([3, 4, 5, 6, 7], 4, 5)
    assert result["pair_classes"].tolist() == [None] * 5 and not result["entering"].any()
    # with a twin: TRUE 4, DETOUR 9, TWIN 6
    result = _classify([3, 4, 5, 6, 7, 8, 9, 10, 11], 4, 9, 6)
    assert result["pair_classes"].tolist() == [TRUE, TRUE, AMBIGUOUS, TWIN, TWIN, DETOUR, DETOUR, DETOUR, OTHER]
    assert result["applicable_references"] == [TRUE, DETOUR, TWIN] and result["twin_reference_given"] is True
    # a prediction equal to the twin bin is OTHER when the board has no twin reference
    assert _classify([6], 4, 9)["pair_classes"].tolist() == [OTHER]


def test_entry_conditions_and_pairs_set_aside():
    #                      enters  true=detour  true~detour  true~twin  true=twin  detour=twin  detour~twin
    predicted = np.array([   4,       4,          4,           4,         4,         8,           4])
    true_bins = np.array([   4,       4,          4,           4,         4,         4,           4])
    detour_bins = np.array([ 8,       4,          5,           8,         8,         8,           8])
    twin_bins = np.array([   6,       6,          9,           3,         4,         8,           9])
    result = classify_held_out_dependent_pair_predictions(predicted, true_bins, detour_bins, twin_bins, ["lr_seam"] * 7)
    assert result["entering"].tolist() == [True, False, False, False, False, False, True]
    assert result["pair_classes"].tolist() == [TRUE, None, None, None, None, None, TRUE]
    row = result["by_sub_label"]["lr_seam"]
    assert row["num_ordered_pairs"] == 7 and row["num_entering"] == 2
    assert row["num_set_aside_true_within_one_bin_of_detour"] == 2
    assert row["num_set_aside_true_within_one_bin_of_twin"] == 2
    assert row["num_set_aside_detour_equals_twin"] == 1
    # without a twin reference only the gap between bin(d_true) and bin(d_train_graph) is required
    no_twin = classify_held_out_dependent_pair_predictions(predicted, true_bins, detour_bins, None, ["lr_seam"] * 7)
    assert no_twin["entering"].tolist() == [True, False, False, True, True, True, True]
    assert result["minimum_bin_gap_from_true"] == 2


def test_labels_fractions_and_the_minimum_count():
    def label_row(predicted, **kwargs):
        return _classify(predicted, 4, 8, **kwargs)["by_sub_label"]["lr_seam"]

    majority = label_row([8] * 11 + [4] * 9)  # 11 of 20: more than 50%
    assert majority["label"] == DETOUR and majority["denominator"] == 20
    assert majority["fractions"] == {TRUE: 0.45, DETOUR: 0.55, TWIN: 0.0, OTHER: 0.0}
    assert label_row([8] * 10 + [4] * 10)["label"] == MIXED  # exactly 50% is not more than 50%
    assert label_row([8] * 10 + [4] * 5 + [20] * 5)["label"] == MIXED
    assert label_row([20] * 15 + [4] * 5)["label"] == OTHER
    assert label_row([3] * 20)["label"] == TRUE  # one bin off its reference still counts for it
    too_few = label_row([8] * 19)
    assert too_few["label"] == TOO_FEW_PAIRS and too_few["denominator"] == 19 and too_few["fractions"][DETOUR] == 1.0
    assert label_row([8] * 19, minimum_non_ambiguous_predictions=19)["label"] == DETOUR
    # AMBIGUOUS predictions are reported and leave the denominator: 19 + 3 predictions -> denominator 19
    ambiguous = _classify([6] * 19 + [5] * 3, 4, 6)["by_sub_label"]["lr_seam"]
    assert ambiguous["num_entering"] == 22 and ambiguous["num_ambiguous"] == 3 and ambiguous["denominator"] == 19
    assert ambiguous["label"] == TOO_FEW_PAIRS and ambiguous["counts"][AMBIGUOUS] == 3
    # the fraction is of the non-AMBIGUOUS denominator: 11 of 20 after 30 AMBIGUOUS ones are set aside
    assert _classify([6] * 11 + [4] * 9 + [5] * 30, 4, 6)["by_sub_label"]["lr_seam"]["label"] == DETOUR


def test_only_the_lr_seam_and_non_seam_sub_labels_get_a_label():
    sub_labels = ["lr_seam"] * 20 + ["non_seam"] * 20 + ["tb_seam"] * 20 + ["more_than_one_kind"] * 20
    result = _classify([4] * 20 + [8] * 20 + [4] * 40, 4, 8, sub_labels=sub_labels)
    rows = result["by_sub_label"]
    assert rows["lr_seam"]["label"] == TRUE and rows["non_seam"]["label"] == DETOUR
    assert rows["tb_seam"]["label"] is None and rows["tb_seam"]["fractions"][TRUE] == 1.0
    assert rows["more_than_one_kind"]["label"] is None and rows["more_than_one_kind"]["denominator"] == 20
    assert rows["all"]["label"] is None and rows["all"]["num_entering"] == 80 and rows["all"]["fractions"][TRUE] == 0.75
    assert rows["lr_seam"]["exact_reference_bin_fraction"] == {TRUE: 1.0, DETOUR: 0.0}
    # flat_grid: only the non-seam label
    flat = _classify([8] * 20, 4, 8, sub_labels=["non_seam"] * 20, sub_labels_with_a_label=("non_seam",))
    assert set(flat["by_sub_label"]) == {"non_seam", "all"} and flat["by_sub_label"]["non_seam"]["label"] == DETOUR
    # a glued board with no LR-seam-dependent pair still gets the LR-seam label: TOO_FEW_PAIRS
    missing = _classify([8] * 20, 4, 8, sub_labels=["non_seam"] * 20)
    assert missing["by_sub_label"]["lr_seam"]["label"] == TOO_FEW_PAIRS and missing["by_sub_label"]["lr_seam"]["denominator"] == 0
    assert missing["by_sub_label"]["lr_seam"]["fractions"] is None


def test_pair_classification_input_checks_and_empty_input():
    empty = classify_held_out_dependent_pair_predictions(np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=int), None, [])
    assert empty["by_sub_label"]["all"]["num_entering"] == 0 and empty["by_sub_label"]["lr_seam"]["label"] == TOO_FEW_PAIRS
    with pytest.raises(ValueError):
        classify_held_out_dependent_pair_predictions(np.array([1, 2]), np.array([1]), np.array([1, 2]), None, ["lr_seam"] * 2)
    with pytest.raises(ValueError):
        classify_held_out_dependent_pair_predictions(np.array([1]), np.array([1]), np.array([2]), None, ["all"])


# Unordered pairs that enter each Q3 label under Revision 4's entry condition (LR-seam label, non-seam label; seeds
# 0, 1, 2), computed from the boards' distance matrices and pre-registration 07's held-out edges (no model involved).
# None = the board has no such label. Uniform boards are unchanged from Revision 3 (their reference bins are even).
Q3_ENTERING_UNORDERED_PAIRS = {
    ("flat_grid", "uniform"): (None, (114, 124, 121)),
    ("cylinder", "uniform"): ((24, 48, 36), (43, 40, 33)),
    ("mobius", "uniform"): ((70, 52, 73), (7, 3, 18)),
    ("torus", "uniform"): ((24, 24, 12), (24, 26, 21)),
    ("klein_bottle", "uniform"): ((20, 26, 15), (8, 1, 3)),
    ("cylinder", "curved"): ((47, 17, 42), (105, 72, 66)),
    ("mobius", "curved"): ((43, 38, 16), (14, 0, 40)),
    ("torus", "curved"): ((65, 22, 8), (25, 90, 68)),
    ("klein_bottle", "curved"): ((10, 10, 5), (3, 3, 1)),
}


def _q3_inputs_of_board(topology: str, metric: str, seed: int):
    """(true bins, detour bins, twin bins or None, sub-labels) of the held-out-dependent ordered pairs of one board."""
    _, held_out = _load_map_forcing_model(topology, seed)
    edge_lengths = build_board_edge_lengths(topology, N, metric)
    d_true = compute_weighted_shortest_path_distances(edge_lengths.edge_length_matrix)
    d_train = compute_weighted_shortest_path_distances(remove_edges_from_length_matrix(edge_lengths.edge_length_matrix, held_out))
    d_twin = compute_untwisted_twin_distance_matrix(edge_lengths)
    pair_classes = classify_square_pairs(d_true, d_train, edge_lengths.edge_length_matrix,
                                         classify_held_out_edge_kinds(topology, N, held_out), 0)
    ordered = unordered_pairs_to_ordered_pairs(pair_classes.held_out_dependent)
    first, second = ordered[:, 0], ordered[:, 1]
    sub_labels = [pair_classes.held_out_dependent_sub_label[(min(a, b), max(a, b))] for a, b in ordered.tolist()]
    twin_bins = None if d_twin is None else distance_to_bin(d_twin[first, second])
    return distance_to_bin(d_true[first, second]), distance_to_bin(d_train[first, second]), twin_bins, sub_labels


@pytest.mark.parametrize("topology,metric", sorted(Q3_ENTERING_UNORDERED_PAIRS))
def test_q3_entering_pairs_and_reachability_on_the_real_boards(topology, metric):
    expected_lr_seam, expected_non_seam = Q3_ENTERING_UNORDERED_PAIRS[(topology, metric)]
    with_a_label = ("non_seam",) if topology == "flat_grid" else ("lr_seam", "non_seam")
    for seed in range(3):
        true_bins, detour_bins, twin_bins, sub_labels = _q3_inputs_of_board(topology, metric, seed)
        patterns = [(TRUE, true_bins), (DETOUR, detour_bins)] + ([] if twin_bins is None else [(TWIN, twin_bins)])
        for intended, predicted in patterns:  # a model that always answers one reference exactly
            rows = classify_held_out_dependent_pair_predictions(predicted, true_bins, detour_bins, twin_bins, sub_labels,
                                                                sub_labels_with_a_label=with_a_label)["by_sub_label"]
            for name, expected in (("lr_seam", expected_lr_seam), ("non_seam", expected_non_seam)):
                if expected is None:
                    assert name not in rows
                    continue
                assert rows[name]["num_ambiguous"] == 0
                assert rows[name]["denominator"] == 2 * expected[seed]  # both orders of every entering pair
                assert rows[name]["label"] == (intended if 2 * expected[seed] >= 20 else TOO_FEW_PAIRS)


@pytest.mark.parametrize("topology,metric", sorted(Q3_ENTERING_UNORDERED_PAIRS))
def test_a_model_one_bin_off_the_true_distance_is_never_labelled_detour_or_twin(topology, metric):
    # Revision 4: before it, an always-(TRUE + 1) model was labelled DETOUR on most curved boards
    with_a_label = ("non_seam",) if topology == "flat_grid" else ("lr_seam", "non_seam")
    for seed in range(3):
        true_bins, detour_bins, twin_bins, sub_labels = _q3_inputs_of_board(topology, metric, seed)
        for offset in (+1, -1):
            result = classify_held_out_dependent_pair_predictions(true_bins + offset, true_bins, detour_bins, twin_bins, sub_labels,
                                                                  sub_labels_with_a_label=with_a_label)
            assert set(result["pair_classes"][result["entering"]].tolist()) <= {TRUE, AMBIGUOUS}
            for name in with_a_label:
                row = result["by_sub_label"][name]
                assert row["label"] in (TRUE, TOO_FEW_PAIRS)
                assert row["counts"][DETOUR] == row["counts"][TWIN] == row["counts"][OTHER] == 0


# --------------------------------------------------------------------------- Q4: the metric on curved boards

def test_paired_log_ratio_statistic_is_one_when_the_curved_model_stretches_rows_by_their_length():
    lengths = _curved_lengths("cylinder")
    assert np.unique(lengths).size == 4  # sphere_band: rows r and 7 - r are equal
    uniform_model = _stretched_flat_embedding(np.ones(N))
    result = paired_log_ratio_edge_length_correlation(_stretched_flat_embedding(lengths), uniform_model, N, lengths)
    assert result["spearman_rho"] == pytest.approx(1.0) and result["num_edges"] == 56
    assert result["num_distinct_edge_lengths"] == 4
    assert result["mean_log_ratio_by_row"] == pytest.approx(np.log(lengths / lengths.mean()).tolist())
    # all 8! row permutations; rho = 1 is reached only by those that swap rows within a length level: 2^4 = 16
    assert result["row_permutations_exhaustive"] is True and result["num_row_permutations"] == 40320
    assert result["row_permutation_p_value"] == pytest.approx(16 / 40320)
    inverted = paired_log_ratio_edge_length_correlation(_stretched_flat_embedding(lengths.max() + lengths.min() - lengths), uniform_model, N, lengths)
    assert inverted["spearman_rho"] == pytest.approx(-1.0) and inverted["row_permutation_p_value"] == pytest.approx(1.0)
    assert classify_metric_carried(result["spearman_rho"], True)["label"] == METRIC_CARRIED
    assert classify_metric_carried(inverted["spearman_rho"], True)["label"] == METRIC_NOT_CARRIED


def test_paired_log_ratio_statistic_removes_what_the_two_models_share():
    lengths = _curved_lengths("cylinder")
    # both models have shorter neighbour distances next to the walls (the effect that broke the old statistic)
    wall_effect = np.array([0.85, 1.0, 1.05, 1.05, 1.05, 1.05, 1.0, 0.85])
    uniform_model = _stretched_flat_embedding(wall_effect)
    curved_without_metric = 3.0 * _stretched_flat_embedding(wall_effect)  # the same map at another scale
    assert interior_horizontal_edge_length_correlation(curved_without_metric, N, lengths)["spearman_rho"] > 0.8
    shared = paired_log_ratio_edge_length_correlation(curved_without_metric, uniform_model, N, lengths)
    assert shared["spearman_rho"] is None and "log-ratios" in shared["undefined_reason"]
    assert shared["row_permutation_p_value"] is None
    curved_with_metric = _stretched_flat_embedding(wall_effect * lengths)
    assert paired_log_ratio_edge_length_correlation(curved_with_metric, uniform_model, N, lengths)["spearman_rho"] == pytest.approx(1.0)
    # the statistic is antisymmetric in the two models and ignores each model's overall scale
    noise_c, noise_u = np.random.default_rng(0).normal(size=(2, N * N, 16))
    forward = paired_log_ratio_edge_length_correlation(noise_c, noise_u, N, lengths)
    backward = paired_log_ratio_edge_length_correlation(noise_u, 7.0 * noise_c, N, lengths)
    assert forward["spearman_rho"] == pytest.approx(-backward["spearman_rho"])
    assert abs(forward["spearman_rho"]) < 0.5 and 0.0 < forward["row_permutation_p_value"] <= 1.0


def test_row_permutation_p_value_matches_a_brute_force_count():
    from itertools import permutations

    from scipy.stats import spearmanr

    board_size = 4  # 4! = 24 permutations
    lengths = np.array([0.5, 1.5, 1.5, 0.5])
    rng = np.random.default_rng(3)
    curved, uniform = rng.normal(size=(2, board_size ** 2, 6))
    result = paired_log_ratio_edge_length_correlation(curved, uniform, board_size, lengths)
    distance = lambda points, a, b: np.linalg.norm(points[a] - points[b])
    edges = interior_horizontal_edges(board_size)
    d_curved = np.array([distance(curved, a, b) for a, b in edges])
    d_uniform = np.array([distance(uniform, a, b) for a, b in edges])
    x = np.log(d_curved / d_curved.mean()) - np.log(d_uniform / d_uniform.mean())
    rho_of = lambda row_lengths: spearmanr(x, [row_lengths[a // board_size] for a, _ in edges]).statistic
    assert result["spearman_rho"] == pytest.approx(rho_of(lengths))
    brute_force = np.mean([rho_of(lengths[list(order)]) >= rho_of(lengths) - 1e-12 for order in permutations(range(board_size))])
    assert result["num_row_permutations"] == 24 and result["row_permutation_p_value"] == pytest.approx(brute_force)


def test_paired_log_ratio_statistic_input_checks():
    lengths = _curved_lengths("torus")
    model = _stretched_flat_embedding(np.ones(N))
    with pytest.raises(ValueError):
        paired_log_ratio_edge_length_correlation(model, model, N, np.ones(N - 1))
    with pytest.raises(ValueError):
        paired_log_ratio_edge_length_correlation(model[:10], model, N, lengths)
    collapsed = model.copy()
    collapsed[1] = collapsed[0]
    with pytest.raises(ValueError):
        paired_log_ratio_edge_length_correlation(collapsed, model, N, lengths)
    constant_lengths = paired_log_ratio_edge_length_correlation(_stretched_flat_embedding(lengths), model, N, np.ones(N))
    assert constant_lengths["spearman_rho"] is None and "lengths" in constant_lengths["undefined_reason"]


def test_metric_carried_rule():
    assert classify_metric_carried(0.8, True) == {
        "label": METRIC_CARRIED, "status": METRIC_CARRIED, "no_label_reason": None, "paired_spearman_rho": 0.8, "minimum_rho": 0.5}
    assert classify_metric_carried(0.5, True)["label"] == METRIC_CARRIED  # >= 0.5 is inclusive
    assert classify_metric_carried(0.49, True)["label"] == METRIC_NOT_CARRIED
    assert classify_metric_carried(-0.9, True)["label"] == METRIC_NOT_CARRIED
    unpaired = classify_metric_carried(0.9, False)
    assert unpaired["label"] is None and unpaired["status"] == UNPAIRED and unpaired["paired_spearman_rho"] == 0.9
    for rho in (None, float("nan")):
        undefined = classify_metric_carried(rho, True)
        assert undefined["label"] is None and undefined["no_label_reason"]


def test_old_single_model_statistic_is_descriptive_and_handles_ties():
    lengths = _curved_lengths("cylinder")
    result = interior_horizontal_edge_length_correlation(_stretched_flat_embedding(lengths), N, lengths)
    assert result["descriptive_only"] is True and result["spearman_rho"] == pytest.approx(1.0)
    assert result["num_edges"] == N * (N - 1) == len(interior_horizontal_edges(N))
    assert result["mean_embedding_distance_by_row"] == pytest.approx(lengths.tolist())
    # rows that are equal by symmetry stay tied when their lengths differ in the last floating-point digit
    jittered = lengths * (1 + 1e-14 * np.arange(N))
    assert interior_horizontal_edge_length_correlation(_stretched_flat_embedding(lengths), N, jittered)["spearman_rho"] == pytest.approx(1.0)
    uniform = interior_horizontal_edge_length_correlation(_stretched_flat_embedding(np.ones(N)), N, lengths)
    assert uniform["spearman_rho"] is None and "distances" in uniform["undefined_reason"]


def test_rsa_against_a_supplied_matrix_matches_the_existing_rsa_and_prefers_the_curved_metric():
    noise = np.random.default_rng(1).normal(size=(N * N, 12))
    for topology in ("cylinder", "klein_bottle"):
        geodesic = compute_geodesic_distance_matrix(topology, N)
        assert np.allclose(_board_distances(topology, "uniform"), geodesic)
        existing = rsa_model_selection_matrix(noise, N, candidate_topologies=(topology,))[topology]
        assert rsa_against_distance_matrix(noise, geodesic) == pytest.approx(existing, abs=1e-12)
    d_curved, d_uniform = _board_distances("torus", "curved"), _board_distances("torus", "uniform")
    curved_embedding, uniform_embedding = classical_mds_embedding(d_curved), classical_mds_embedding(d_uniform)
    assert rsa_against_distance_matrix(curved_embedding, d_curved) > rsa_against_distance_matrix(curved_embedding, d_uniform)
    assert rsa_against_distance_matrix(uniform_embedding, d_uniform) > rsa_against_distance_matrix(uniform_embedding, d_curved)
    with pytest.raises(ValueError):
        rsa_against_distance_matrix(noise, d_curved[:10, :10])
    with pytest.raises(ValueError):
        rsa_against_distance_matrix(noise, np.full((N * N, N * N), np.inf))


# --------------------------------------------------------------------------- regression: A0 under the final Q2 rules

# Pre-registration 14, section 2.8, "A0 under the final Q2 rules". Per held-out LR seam edge, in the order of the row of
# the edge's right-column square: (rows joined, flagged, ratio_true, ratio_other); then mean ratio_true over all edges,
# mean ratio_true / ratio_other over the unflagged edges, and the number of edges INFERRED in pre-registration 07.
A0_Q2_TABLE = {
    ("cylinder", 0): ([((0, 0), False, 1.26, 1.98), ((2, 2), False, 1.18, 1.38), ((4, 4), True, 1.23, 1.07), ((5, 5), False, 1.15, 1.35)], 1.21, 1.20, 1.57, 4),
    ("cylinder", 1): ([((1, 1), False, 1.17, 1.79), ((2, 2), False, 1.23, 1.55), ((5, 5), False, 1.18, 1.53), ((6, 6), False, 1.10, 1.75)], 1.17, 1.17, 1.66, 4),
    ("cylinder", 2): ([((2, 2), False, 1.09, 1.52), ((4, 4), True, 1.26, 1.24), ((5, 5), False, 1.29, 1.62), ((7, 7), False, 1.46, 2.38)], 1.28, 1.28, 1.84, 4),
    ("torus", 0): ([((4, 4), True, 1.17, 1.15), ((5, 5), False, 1.14, 1.86)], 1.15, 1.14, 1.86, 2),
    ("torus", 1): ([((2, 2), False, 1.17, 2.30), ((5, 5), False, 1.20, 2.32), ((6, 6), False, 1.15, 2.20)], 1.17, 1.17, 2.27, 3),
    ("torus", 2): ([((2, 2), False, 1.05, 2.17), ((7, 7), False, 0.99, 1.29)], 1.02, 1.02, 1.73, 2),
    ("mobius", 0): ([((1, 6), False, 2.03, 1.78), ((2, 5), False, 2.10, 1.88), ((5, 2), False, 2.09, 1.88), ((7, 0), False, 2.26, 2.10)], 2.12, 2.12, 1.91, 0),
    ("mobius", 1): ([((0, 7), False, 2.50, 2.33), ((2, 5), False, 2.01, 1.78), ((4, 3), True, 1.99, 1.65), ((6, 1), False, 1.88, 1.75)], 2.10, 2.13, 1.95, 0),
    ("mobius", 2): ([((2, 5), False, 2.26, 1.94), ((3, 4), True, 2.01, 1.56), ((5, 2), False, 2.05, 1.94), ((6, 1), False, 2.03, 1.92)], 2.09, 2.11, 1.94, 0),
    ("klein_bottle", 0): ([((2, 5), False, 1.80, 1.46), ((5, 2), False, 1.76, 1.46)], 1.78, 1.78, 1.46, 0),
    ("klein_bottle", 1): ([((2, 5), False, 2.06, 1.75), ((4, 3), True, 2.18, 1.72), ((6, 1), False, 1.92, 1.79)], 2.05, 1.99, 1.77, 0),
    ("klein_bottle", 2): ([((3, 4), True, 2.02, 1.76), ((6, 1), False, 1.90, 1.73)], 1.96, 1.90, 1.73, 0),
}
TABLE_ROUNDING = 0.0051  # the table gives 2 decimals


@pytest.mark.parametrize("topology,seed", sorted(A0_Q2_TABLE))
def test_final_q2_rules_reproduce_the_preregistration_table_on_the_walks_only_models(topology, seed):
    expected_edges, expected_mean_true, expected_unflagged_true, expected_unflagged_other, expected_inferred = A0_Q2_TABLE[(topology, seed)]
    embeddings, held_out = _load_map_forcing_model(topology, seed)
    assert embeddings.shape == (N * N, 128)
    result = left_right_seam_closure(embeddings, topology, N, held_out)
    orientable = topology in ("cylinder", "torus")

    assert len(result["held_out_edges"]) == len(expected_edges)
    for record, (rows_joined, flagged, ratio_true, ratio_other) in zip(result["held_out_edges"], expected_edges):
        assert tuple(record["rows_joined"]) == rows_joined and record["adjacent_partner_flag"] is flagged
        assert record["ratio_true"] == pytest.approx(ratio_true, abs=TABLE_ROUNDING)
        assert record["ratio_other"] == pytest.approx(ratio_other, abs=TABLE_ROUNDING)
    assert result["mean_ratio_true"] == pytest.approx(expected_mean_true, abs=TABLE_ROUNDING)
    assert result["mean_ratio_true_unflagged"] == pytest.approx(expected_unflagged_true, abs=TABLE_ROUNDING)
    assert result["mean_ratio_other_unflagged"] == pytest.approx(expected_unflagged_other, abs=TABLE_ROUNDING)
    assert (1.02 - TABLE_ROUNDING <= result["mean_ratio_true"] <= 1.28 + TABLE_ROUNDING) if orientable else \
        (1.78 - TABLE_ROUNDING <= result["mean_ratio_true"] <= 2.12 + TABLE_ROUNDING)
    assert result["criterion_i_mean_ratio_true_within_limit"] is orientable and result["criterion_ii"] is orientable
    assert result["seam_closed"] is orientable and result["seam_closed_rests_on_criterion_i_alone"] is False

    moves = left_right_seam_moves_inferred(_load_map_forcing_held_out_edge_records(topology, seed), topology, N)
    assert moves["num_edges"] == len(expected_edges) and moves["num_inferred"] == expected_inferred
    assert moves["inferred"] is orientable
    assert classify_twisted_board_model_outcome(result["seam_closed"], moves["inferred"]) == (HELD if orientable else NOT_HELD)


def test_walks_only_cells_are_held_on_orientable_boards_and_not_held_on_twisted_ones():
    for topology in GLUED_TOPOLOGIES:
        outcomes = []
        for seed in range(3):
            embeddings, held_out = _load_map_forcing_model(topology, seed)
            closed = left_right_seam_closure(embeddings, topology, N, held_out)["seam_closed"]
            inferred = left_right_seam_moves_inferred(_load_map_forcing_held_out_edge_records(topology, seed), topology, N)["inferred"]
            outcomes.append(classify_twisted_board_model_outcome(closed, inferred))
        expected = HELD if topology in ("cylinder", "torus") else NOT_HELD
        assert aggregate_cell_label(outcomes, [True, True, True])["cell_label"] == expected


def test_exploratory_all_rows_measure_still_matches_finding_11():
    # Finding 11 addendum: held-out LR seam edges, true gluing, in units of the mean over ALL interior horizontal edges
    expected = {("cylinder", 0): 1.224, ("mobius", 0): 2.109, ("torus", 2): 1.022, ("klein_bottle", 1): 2.013}
    for (topology, seed), value in expected.items():
        embeddings, held_out = _load_map_forcing_model(topology, seed)
        described = left_right_seam_closure(embeddings, topology, N, held_out)["all_rows_reference"]
        assert described["descriptive_only"] is True
        assert described["true_gluing_held_out_edges_ratio"] == pytest.approx(value, abs=2e-3)


def test_flat_grid_map_forcing_model_has_no_seam_closure():
    embeddings, held_out = _load_map_forcing_model("flat_grid", 0)
    result = left_right_seam_closure(embeddings, "flat_grid", N, held_out)
    assert result["seam_closed"] is None and result["num_seam_edges"] == 0
    assert left_right_seam_moves_inferred(_load_map_forcing_held_out_edge_records("flat_grid", 0), "flat_grid", N)["inferred"] is None


# --------------------------------------------------------------------------- regression: Q4 design-time null on A0

# Pre-registration 14, section 2.8: the Q4 statistic with two A0 models of one topology and different seeds as
# "C" (first seed) and "U" (second seed), against the topology's curved lengths; seeds (0, 1), (0, 2), (1, 2).
A0_Q4_NULL = {
    "cylinder": (-0.19, -0.08, +0.06),
    "mobius": (-0.21, -0.18, +0.11),
    "torus": (-0.04, +0.03, +0.07),
    "klein_bottle": (-0.44, -0.09, +0.34),
}
A0_OLD_SINGLE_MODEL_STATISTIC = {
    "cylinder": (0.68, 0.81, 0.62),
    "mobius": (0.28, 0.37, 0.50),
    "torus": (0.19, 0.21, 0.13),
    "klein_bottle": (0.00, 0.50, 0.13),
}


@pytest.mark.parametrize("topology", sorted(A0_Q4_NULL))
def test_q4_null_between_walks_only_seeds_matches_the_preregistration(topology):
    lengths = _curved_lengths(topology)
    embeddings = [_load_map_forcing_model(topology, seed)[0] for seed in range(3)]
    for (first, second), expected in zip(((0, 1), (0, 2), (1, 2)), A0_Q4_NULL[topology]):
        result = paired_log_ratio_edge_length_correlation(embeddings[first], embeddings[second], N, lengths)
        assert result["spearman_rho"] == pytest.approx(expected, abs=TABLE_ROUNDING)
        assert classify_metric_carried(result["spearman_rho"], True)["label"] == METRIC_NOT_CARRIED
        assert result["num_row_permutations"] == 40320 and 0.0 < result["row_permutation_p_value"] <= 1.0
    for seed, expected in enumerate(A0_OLD_SINGLE_MODEL_STATISTIC[topology]):
        old = interior_horizontal_edge_length_correlation(embeddings[seed], N, lengths)["spearman_rho"]
        assert old == pytest.approx(expected, abs=TABLE_ROUNDING)


# --------------------------------------------------------------------------- Q2 secondary: margin over supplied candidates

def test_margin_over_supplied_matrices_reproduces_the_existing_margin_statistics():
    from src.analysis.board_representation_geometry import rsa_selection_statistics
    from src.analysis.board_distance_supervision_metrics import rsa_margin_over_candidate_distance_matrices
    from src.data.board_topologies import SUPPORTED_TOPOLOGIES

    embedding = classical_mds_embedding(compute_geodesic_distance_matrix("torus", N).astype(float))
    embedding = embedding + np.random.default_rng(5).normal(scale=0.3, size=embedding.shape)
    candidates = {topology: compute_geodesic_distance_matrix(topology, N).astype(float) for topology in SUPPORTED_TOPOLOGIES}
    existing = rsa_selection_statistics(embedding, N, "torus", num_permutations=60, num_bootstrap_resamples=40,
                                        rng=np.random.default_rng(11))
    supplied = rsa_margin_over_candidate_distance_matrices(embedding, candidates, "torus", num_permutations=60,
                                                           num_bootstrap_resamples=40, rng=np.random.default_rng(11))
    assert supplied["rho_by_candidate"] == pytest.approx(existing.rho_by_candidate)
    assert supplied["margin"] == pytest.approx(existing.margin)
    assert supplied["margin_permutation_p_value"] == pytest.approx(existing.margin_permutation_p_value)
    assert supplied["margin_bootstrap_lower"] == pytest.approx(existing.margin_bootstrap_lower)
    assert supplied["margin_bootstrap_upper"] == pytest.approx(existing.margin_bootstrap_upper)
    assert supplied["argmax_candidate"] == existing.argmax_candidate == "torus"
    assert supplied["selected"] is existing.own_topology_selected(0.01) or supplied["margin_permutation_p_value"] > 0.01
    # curved candidates: an embedding of the curved torus prefers the curved torus over its curved twin and the flat grid
    curved = {"torus": _board_distances("torus", "curved"), "klein_bottle": _board_distances("klein_bottle", "curved"),
              "flat_grid": compute_geodesic_distance_matrix("flat_grid", N).astype(float)}
    result = rsa_margin_over_candidate_distance_matrices(classical_mds_embedding(curved["torus"]), curved, "torus",
                                                         num_permutations=99, num_bootstrap_resamples=50)
    assert result["argmax_candidate"] == "torus" and result["margin"] > 0 and result["selected"] is True
    with pytest.raises(ValueError):
        rsa_margin_over_candidate_distance_matrices(embedding, candidates, "sphere")
