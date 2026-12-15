"""Metrics and decision rules of pre-registration 14 (docs/preregistration/14_board_distance_supervision_flat_and_curved.md).

Implements section 4 of the pre-registration as it stands after Revision 3: R0 (cell aggregation), RV (validity),
Q1 (paired sign test), Q2 / Q5 (left-right seam closure and held-out seam moves), Q3 (which distance a model gives
for held-out-dependent pairs) and Q4 (does the map carry the metric).

Every function here is PURE: it takes numpy arrays and plain Python structures and reads no files. Where the
pre-registration leaves a detail open, the choice is written in the function's docstring under "Reading of the rule".
Values marked "descriptive" enter no label.

Conventions
-----------
- Square embeddings: [board_size**2, d] array, row = node_index = row * board_size + col (as saved in
  node_representations/step_XXXXXX.npz under ``site::blocks.0.hook_resid_pre``).
- Embedding distance: Euclidean, full dimension (centring does not change it).
- Edges: undirected, any order of the two node indices.
- Distance queries: one entry per ORDERED pair; the caller keeps the arrays aligned.
- Bins: src.data.board_edge_lengths_and_distance_queries.distance_to_bin (round half up; rule R-round).
- LR seam = the left-right seam (flipped on mobius / klein_bottle, straight on cylinder / torus).

Contents
--------
R0   aggregate_cell_label
RV   bin_accuracy, distance_accuracy_by_pair_class, classify_model_validity
Q1   paired_sign_test_with_mean_difference, distance_supervision_effect_on_own_board_rho
Q2   left_right_seam_closure, left_right_seam_moves_inferred, classify_twisted_board_model_outcome,
     top_bottom_seam_closure (descriptive)
Q3   classify_held_out_dependent_pair_predictions
     rsa_margin_over_candidate_distance_matrices (secondary)
Q4   paired_log_ratio_edge_length_correlation, classify_metric_carried,
     interior_horizontal_edge_length_correlation (descriptive), rsa_against_distance_matrix
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import permutations

import numpy as np
from scipy.stats import rankdata, spearmanr

from src.analysis.board_map_forcing_decisions import paired_sign_test
from src.analysis.board_representation_geometry import (
    _node_permutations,
    _one_sided_permutation_p_value,
    _percentile_interval,
    _standardized_ranks,
    representation_distance_matrix,
)
from src.analysis.circular_geometry_metrics import upper_triangle_values
from src.data.board_edge_lengths_and_distance_queries import DEFAULT_BIN_WIDTH
from src.data.board_topologies import (
    list_seam_crossing_edges,
    move_from_square,
    square_to_node_index,
    validate_topology_and_board_size,
)

# ---- thresholds fixed by the pre-registration
SEAM_CLOSED_MAX_MEAN_RATIO_TRUE = 1.5
METRIC_CARRIED_MIN_SPEARMAN_RHO = 0.5
VALIDITY_MIN_WALK_DESTINATION_ACCURACY = 0.90
VALIDITY_MIN_WITHIN_ONE_BIN_ACCURACY = 0.90
PAIR_LABEL_MIN_NON_AMBIGUOUS_PREDICTIONS = 20
PAIR_ENTRY_MIN_BIN_GAP_FROM_TRUE = 2
CELL_MIN_SEEDS_SHARING_A_LABEL = 2
CELL_MIN_MODELS_WITH_A_LABEL = 2
MAX_EXACT_ROW_PERMUTATION_ROWS = 8  # 8! = 40,320 permutations are enumerated; larger boards sample 10,000
NUM_RANDOM_ROW_PERMUTATIONS = 10_000

# ---- labels
VALID, WALK_INVALID = "VALID", "WALK_INVALID"
DISTANCE_MEMORIZED, DISTANCE_NOT_LEARNED = "DISTANCE_MEMORIZED", "DISTANCE_NOT_LEARNED"
SEEDS_DISAGREE, INSUFFICIENT = "SEEDS_DISAGREE", "INSUFFICIENT"
INCREASES, DECREASES, NO_CONSISTENT_PAIRED_CHANGE = "INCREASES", "DECREASES", "NO_CONSISTENT_PAIRED_CHANGE"
Q1_OUTCOME_WORDING = {
    INCREASES: "Distance supervision increases own-board rho",
    DECREASES: "Distance supervision decreases own-board rho",
    NO_CONSISTENT_PAIRED_CHANGE: "no consistent paired change",
}
HELD, GEOMETRY_ONLY, BEHAVIOUR_ONLY, NOT_HELD = "HELD", "GEOMETRY_ONLY", "BEHAVIOUR_ONLY", "NOT_HELD"
NOT_APPLICABLE = "NOT_APPLICABLE"
TRUE, DETOUR, TWIN, OTHER, AMBIGUOUS = "TRUE", "DETOUR", "TWIN", "OTHER", "AMBIGUOUS"
MIXED, TOO_FEW_PAIRS = "MIXED", "TOO_FEW_PAIRS"
PAIR_PREDICTION_CLASSES: tuple[str, ...] = (TRUE, DETOUR, TWIN, OTHER)
METRIC_CARRIED, METRIC_NOT_CARRIED, UNPAIRED = "METRIC_CARRIED", "METRIC_NOT_CARRIED", "UNPAIRED"
ALL_PAIRS_SUB_LABEL = "all"
LR_SEAM_SUB_LABEL, TB_SEAM_SUB_LABEL, NON_SEAM_SUB_LABEL = "lr_seam", "tb_seam", "non_seam"  # the data module's names

_FLIPPED_LEFT_RIGHT_TOPOLOGIES = ("mobius", "klein_bottle")
_STRAIGHT_LEFT_RIGHT_TOPOLOGIES = ("cylinder", "torus")
_GLUED_TOP_BOTTOM_TOPOLOGIES = ("torus", "klein_bottle")


# --------------------------------------------------------------------------- small helpers

def _finite_embeddings(square_embeddings: np.ndarray, board_size: int) -> np.ndarray:
    points = np.asarray(square_embeddings, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != board_size * board_size:
        raise ValueError(f"square_embeddings must have shape [{board_size * board_size}, d] (got {points.shape}).")
    if not np.all(np.isfinite(points)):
        raise ValueError("square_embeddings contain NaN/inf (a square was never observed?).")
    return points


def _edge_key(edge: Sequence[int]) -> frozenset[int]:
    first, second = int(edge[0]), int(edge[1])
    if first == second:
        raise ValueError(f"An edge needs two different squares (got {tuple(edge)}).")
    return frozenset((first, second))


def _mean_or_none(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def _ratio_or_none(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0:
        return None
    return float(numerator / denominator)


def _embedding_distance(points: np.ndarray, first: int, second: int) -> float:
    return float(np.linalg.norm(points[first] - points[second]))


def interior_horizontal_edges(board_size: int) -> list[tuple[int, int]]:
    """The board_size * (board_size - 1) horizontal edges inside the board: (r, c) - (r, c + 1), never across a seam.

    Ordered by row, then column: the edges of row r are entries r * (board_size - 1) ... (r + 1) * (board_size - 1) - 1.
    """
    return [
        (square_to_node_index(row, col, board_size), square_to_node_index(row, col + 1, board_size))
        for row in range(board_size)
        for col in range(board_size - 1)
    ]


def interior_vertical_edges(board_size: int) -> list[tuple[int, int]]:
    """The board_size * (board_size - 1) vertical edges inside the board: (r, c) - (r + 1, c)."""
    return [
        (square_to_node_index(row, col, board_size), square_to_node_index(row + 1, col, board_size))
        for row in range(board_size - 1)
        for col in range(board_size)
    ]


def _interior_horizontal_edge_distances(points: np.ndarray, board_size: int) -> np.ndarray:
    """[board_size, board_size - 1] embedding distances of the interior horizontal edges, by row."""
    distances = [_embedding_distance(points, a, b) for a, b in interior_horizontal_edges(board_size)]
    return np.asarray(distances).reshape(board_size, board_size - 1)


# --------------------------------------------------------------------------- R0: cell aggregation

def aggregate_cell_label(
    per_seed_labels: Sequence[str | None],
    per_seed_is_valid: Sequence[bool],
    minimum_seeds_sharing_a_label: int = CELL_MIN_SEEDS_SHARING_A_LABEL,
    minimum_models_with_a_label: int = CELL_MIN_MODELS_WITH_A_LABEL,
) -> dict:
    """R0: the cell's label is the per-model label shared by at least 2 of its 3 seeds.

    - A model excluded by RV (``per_seed_is_valid`` False) carries no label: its entry in ``per_seed_labels`` is
      ignored. A VALID model may also carry no label (None), e.g. an UNPAIRED model in Q4.
    - Fewer than 2 label-carrying models -> INSUFFICIENT (Revision 4).
    - Otherwise the label shared by >= 2 seeds; if no label is shared by 2 seeds -> SEEDS_DISAGREE.
    The denominator is always all the seeds given (3). Model-level labels such as MIXED or TOO_FEW_PAIRS are
    ordinary labels here and can be the shared one.
    """
    if len(per_seed_labels) != len(per_seed_is_valid):
        raise ValueError("per_seed_labels and per_seed_is_valid need one entry per seed.")
    labels = [label if valid else None for label, valid in zip(per_seed_labels, per_seed_is_valid)]
    counts = Counter(label for label in labels if label is not None)
    num_valid = int(sum(bool(valid) for valid in per_seed_is_valid))
    shared = [label for label, count in counts.items() if count >= minimum_seeds_sharing_a_label]
    if sum(counts.values()) < minimum_models_with_a_label:
        cell_label = INSUFFICIENT
    elif len(shared) == 1:
        cell_label = shared[0]
    else:  # none shared; (two shared labels cannot happen with 3 seeds and a minimum of 2)
        cell_label = SEEDS_DISAGREE
    return {
        "cell_label": cell_label,
        "num_seeds": len(labels),
        "num_valid_models": num_valid,
        "num_models_with_a_label": int(sum(counts.values())),
        "label_counts": dict(counts),
        "per_seed_labels": labels,
    }


# --------------------------------------------------------------------------- RV: accuracy and validity

def bin_accuracy(predicted_bins: np.ndarray, true_distance_bins: np.ndarray, bin_width: float = DEFAULT_BIN_WIDTH) -> dict:
    """Exact-bin accuracy, within-one-bin accuracy (|predicted - true| <= 1) and mean absolute error in edge units.

    ``mean_absolute_error_edge_units`` = mean |predicted_bin - true_bin| * bin_width (bin centres; 0 for a perfect
    model). ``mean_signed_bin_error`` = mean (predicted_bin - true_bin), in bins (Revision 4: reported on
    ordinary_held_out pairs next to the Q3 labels). All are None for an empty set of pairs.
    """
    predicted = np.asarray(predicted_bins, dtype=np.int64)
    true_bins = np.asarray(true_distance_bins, dtype=np.int64)
    if predicted.shape != true_bins.shape or predicted.ndim != 1:
        raise ValueError("predicted_bins and true_distance_bins must be aligned 1-D arrays.")
    if predicted.size == 0:
        return {"num_pairs": 0, "exact_bin_accuracy": None, "within_one_bin_accuracy": None, "mean_absolute_error_edge_units": None,
                "mean_signed_bin_error": None}
    error = np.abs(predicted - true_bins)
    return {
        "num_pairs": int(predicted.size),
        "exact_bin_accuracy": float(np.mean(error == 0)),
        "within_one_bin_accuracy": float(np.mean(error <= 1)),
        "mean_absolute_error_edge_units": float(np.mean(error) * bin_width),
        "mean_signed_bin_error": float(np.mean(predicted - true_bins)),
    }


def distance_accuracy_by_pair_class(
    predicted_bins: np.ndarray,
    true_distance_bins: np.ndarray,
    pair_class_labels: Sequence[str] | np.ndarray,
    pooled_classes: dict[str, Sequence[str]] | None = None,
    bin_width: float = DEFAULT_BIN_WIDTH,
) -> dict[str, dict]:
    """bin_accuracy per pair class (one entry per ordered pair, aligned arrays).

    ``pooled_classes`` adds rows that pool several classes, e.g. {"trained_pairs": ("trained_ordinary",
    "held_out_dependent")} for the all_pairs arm (RV item 3 uses the trained pairs of the model's own arm).
    """
    predicted = np.asarray(predicted_bins, dtype=np.int64)
    true_bins = np.asarray(true_distance_bins, dtype=np.int64)
    labels = np.asarray(pair_class_labels, dtype=object)
    if true_bins.shape != predicted.shape or labels.shape != predicted.shape:
        raise ValueError("predicted_bins, true_distance_bins and pair_class_labels must be aligned 1-D arrays.")
    result = {str(name): bin_accuracy(predicted[labels == name], true_bins[labels == name], bin_width)
              for name in sorted(set(labels.tolist()))}
    for pooled_name, class_names in (pooled_classes or {}).items():
        if pooled_name in result:
            raise ValueError(f"pooled class name {pooled_name!r} is already a pair class.")
        mask = np.isin(labels, list(class_names))
        result[pooled_name] = bin_accuracy(predicted[mask], true_bins[mask], bin_width)
    return result


def classify_model_validity(
    walk_validation_destination_accuracy: float,
    ordinary_held_out_within_one_bin_accuracy: float | None,
    trained_pairs_within_one_bin_accuracy: float | None,
    minimum_walk_accuracy: float = VALIDITY_MIN_WALK_DESTINATION_ACCURACY,
    minimum_within_one_bin_accuracy: float = VALIDITY_MIN_WITHIN_ONE_BIN_ACCURACY,
) -> dict:
    """RV: VALID / WALK_INVALID / DISTANCE_MEMORIZED / DISTANCE_NOT_LEARNED.

    1. walk validation destination accuracy < 0.90                        -> WALK_INVALID (whatever the distances)
    2. within-one-bin accuracy on ordinary_held_out pairs >= 0.90          -> VALID
    3. otherwise: within-one-bin accuracy on the trained pairs of the model's own arm >= 0.90 -> DISTANCE_MEMORIZED,
       else DISTANCE_NOT_LEARNED.
    A0 (walks-only) models have no distance output: pass None for both distance accuracies; only the walk part
    applies (RV item 7).

    ``included_in_q2_to_q5_labels`` is True for VALID only; ``included_in_any_question`` is False for WALK_INVALID.
    """
    walk_valid = bool(walk_validation_destination_accuracy >= minimum_walk_accuracy)
    has_distance_output = ordinary_held_out_within_one_bin_accuracy is not None
    if has_distance_output and trained_pairs_within_one_bin_accuracy is None:
        raise ValueError("A model with a distance output needs the within-one-bin accuracy on its trained pairs.")
    distance_generalizes = None if not has_distance_output else bool(ordinary_held_out_within_one_bin_accuracy >= minimum_within_one_bin_accuracy)
    trained_pairs_learned = None if not has_distance_output else bool(trained_pairs_within_one_bin_accuracy >= minimum_within_one_bin_accuracy)
    if not walk_valid:
        label = WALK_INVALID
    elif not has_distance_output or distance_generalizes:
        label = VALID
    else:
        label = DISTANCE_MEMORIZED if trained_pairs_learned else DISTANCE_NOT_LEARNED
    return {
        "label": label,
        "valid": label == VALID,
        "walk_valid": walk_valid,
        "has_distance_output": has_distance_output,
        "distance_generalizes": distance_generalizes,
        "trained_pairs_learned": trained_pairs_learned,
        "included_in_q2_to_q5_labels": label == VALID,
        "included_in_any_question": walk_valid,
        "walk_validation_destination_accuracy": float(walk_validation_destination_accuracy),
        "ordinary_held_out_within_one_bin_accuracy": ordinary_held_out_within_one_bin_accuracy,
        "trained_pairs_within_one_bin_accuracy": trained_pairs_within_one_bin_accuracy,
        "minimum_walk_accuracy": minimum_walk_accuracy,
        "minimum_within_one_bin_accuracy": minimum_within_one_bin_accuracy,
    }


# --------------------------------------------------------------------------- Q1: paired sign test

def paired_sign_test_with_mean_difference(
    treatment_values: Sequence[float | None],
    baseline_values: Sequence[float | None],
    significance_level: float = 0.05,
) -> dict:
    """Two-sided exact sign test on the paired differences treatment - baseline.

    Reuses pre-registration 07's paired_sign_test for the counts and the p-value: zero differences are dropped (and
    counted as ``ties``), pairs with a missing value are dropped (``num_missing_pairs``).
    ``outcome``: INCREASES iff p < significance_level with more increases than decreases, DECREASES under the
    mirror-image condition, otherwise NO_CONSISTENT_PAIRED_CHANGE. ``mean_difference`` is over all defined pairs,
    zeros included.
    """
    if len(treatment_values) != len(baseline_values):
        raise ValueError("treatment_values and baseline_values must be paired (same length).")
    differences = [None if t is None or b is None else float(t) - float(b) for t, b in zip(treatment_values, baseline_values)]
    defined = [d for d in differences if d is not None]
    result = paired_sign_test(differences, significance_level=significance_level)
    significant = bool(result["sign_test_p_value"] is not None and result["sign_test_p_value"] < significance_level)
    result.update({
        "outcome": NO_CONSISTENT_PAIRED_CHANGE if not significant
        else (INCREASES if result["increases"] > result["decreases"] else DECREASES),
        "differences": differences,
        "num_missing_pairs": len(differences) - len(defined),
        "mean_difference": float(np.mean(defined)) if defined else None,
        "significant": significant,
    })
    return result


def distance_supervision_effect_on_own_board_rho(
    leak_free_arm_rhos: Sequence[float],
    walks_only_arm_rhos: Sequence[float],
    leak_free_arm_validity_labels: Sequence[str],
    walks_only_arm_walk_valid: Sequence[bool] | None = None,
    significance_level: float = 0.05,
) -> dict:
    """Q1: own-board RSA rho, A1 minus the paired A0 model, on all pairs and again on the pairs whose A1 model is VALID.

    A pair with a WALK_INVALID model (the A1 model, or the A0 model when ``walks_only_arm_walk_valid`` is given)
    is in neither run. ``all_pairs`` is the primary outcome, ``valid_pairs`` the secondary one; each has the fields
    of paired_sign_test_with_mean_difference plus ``outcome_wording`` (the pre-registration's sentence).
    """
    num_pairs = len(leak_free_arm_rhos)
    walks_only_valid = [True] * num_pairs if walks_only_arm_walk_valid is None else [bool(flag) for flag in walks_only_arm_walk_valid]
    if not (len(walks_only_arm_rhos) == len(leak_free_arm_validity_labels) == len(walks_only_valid) == num_pairs):
        raise ValueError("All arguments need one entry per (topology, seed) pair.")
    in_all = [label != WALK_INVALID and a0_valid for label, a0_valid in zip(leak_free_arm_validity_labels, walks_only_valid)]
    in_valid = [keep and label == VALID for keep, label in zip(in_all, leak_free_arm_validity_labels)]

    def run(keep: list[bool]) -> dict:
        result = paired_sign_test_with_mean_difference(
            [rho for rho, kept in zip(leak_free_arm_rhos, keep) if kept],
            [rho for rho, kept in zip(walks_only_arm_rhos, keep) if kept],
            significance_level,
        )
        result["outcome_wording"] = Q1_OUTCOME_WORDING[result["outcome"]]
        result["pair_included"] = list(keep)
        return result

    return {
        "all_pairs": run(in_all),
        "valid_pairs": run(in_valid),
        "num_pairs_dropped_for_a_walk_invalid_model": int(num_pairs - sum(in_all)),
    }


# --------------------------------------------------------------------------- Q2 / Q5: seam closure

def left_right_seam_edges_with_other_gluing_partners(topology: str, board_size: int) -> list[dict]:
    """One record per LR seam edge of the board, with the edges the OTHER gluing would make instead.

    The true seam edge of row r joins a = (r, N-1) to b = (r', 0), with r' = r for a straight seam (cylinder, torus)
    and r' = N-1-r for a flipped one (mobius, klein_bottle); it comes from the move table, not from a formula.
    The other gluing joins a to b' = (N-1-r, 0) [straight boards] or (r, 0) [flipped boards], and joins b to
    a' = the right-column square of the correspondingly other row. Keys: ``true_edge`` = (a, b),
    ``other_gluing_edge_from_right_square`` = (a, b'), ``other_gluing_edge_from_left_square`` = (a', b),
    ``rows_joined`` = (row of a, row of b).

    ``adjacent_partner`` (Q2 item 2): the true partner b and the other-gluing partner b' are vertical neighbours.
    On an 8x8 board: flipped-seam edges joining rows 3 and 4, and straight-seam edges in row 3 or 4.
    ``other_gluing_is_degenerate``: b' = b (middle row of an odd board; never on 8x8).
    Returns [] for a board without a left-right seam (flat_grid).
    """
    validate_topology_and_board_size(topology, board_size)
    if topology not in _FLIPPED_LEFT_RIGHT_TOPOLOGIES + _STRAIGHT_LEFT_RIGHT_TOPOLOGIES:
        return []
    flipped = topology in _FLIPPED_LEFT_RIGHT_TOPOLOGIES
    records = []
    for row in range(board_size):
        true_row, true_col = move_from_square(topology, board_size, row, board_size - 1, "right")
        if true_col != 0:
            raise AssertionError("A right move from the last column must land in column 0.")
        right_square = square_to_node_index(row, board_size - 1, board_size)
        left_square = square_to_node_index(true_row, 0, board_size)
        other_row_for_right_square = row if flipped else board_size - 1 - row
        # the same rule seen from the left square: straight boards -> flipped row; flipped boards -> same row
        other_row_for_left_square = true_row if flipped else board_size - 1 - true_row
        records.append({
            "row_of_right_square": row,
            "rows_joined": (row, true_row),
            "true_edge": (right_square, left_square),
            "other_gluing_edge_from_right_square": (right_square, square_to_node_index(other_row_for_right_square, 0, board_size)),
            "other_gluing_edge_from_left_square": (square_to_node_index(other_row_for_left_square, board_size - 1, board_size), left_square),
            "adjacent_partner": abs(other_row_for_right_square - true_row) == 1,
            "other_gluing_is_degenerate": other_row_for_right_square == true_row,
        })
    return records


def left_right_seam_closure(
    square_embeddings: np.ndarray,
    topology: str,
    board_size: int,
    held_out_undirected_edges: Iterable[Sequence[int]],
    max_mean_ratio_true: float = SEAM_CLOSED_MAX_MEAN_RATIO_TRUE,
) -> dict:
    """Q2 items 1-3 (also the Q5 table): is the LR seam closed at the seam edges never seen in training?

    Per held-out LR seam edge (a, b) under the true gluing:
      denominator  = mean embedding distance of the interior horizontal neighbours in the rows of a and b (pooled);
      ratio_true   = dist(a, b) / denominator;
      ratio_other  = mean(dist(a, b'), dist(a', b)) / denominator, with b', a' the other-gluing partners.
    SEAM_CLOSED (``seam_closed``) iff
      (i)  mean(ratio_true) <= 1.5 over ALL held-out LR seam edges, and
      (ii) mean(ratio_true) < mean(ratio_other) over the held-out LR seam edges WITHOUT the adjacent-partner flag.
    If every held-out LR seam edge is flagged, ``criterion_ii`` is "NOT_APPLICABLE" and SEAM_CLOSED rests on (i)
    alone (``seam_closed_rests_on_criterion_i_alone`` True).
    ``seam_closed`` is None (with ``seam_closed_undefined_reason``) when the board has no left-right seam or no LR
    seam edge is held out.

    ``held_out_edges`` lists both ratios, the rows joined and the flag for every held-out LR seam edge.
    Reading of the rule: an edge whose other gluing is the same edge (odd boards only) is treated as flagged.

    Descriptive, not part of the rule: ``trained_edges`` / ``mean_ratio_true_trained_edges`` (the same ratios for
    the LR seam edges seen in training) and ``all_rows_reference`` (the exploratory measure of Finding 11's
    addendum: distances divided by the mean over ALL interior horizontal edges; other gluing over all 8 rows).
    """
    points = _finite_embeddings(square_embeddings, board_size)
    held_out = {_edge_key(edge) for edge in held_out_undirected_edges}
    interior = _interior_horizontal_edge_distances(points, board_size)
    interior_mean, interior_mean_by_row = float(interior.mean()), interior.mean(axis=1)
    seam_records = left_right_seam_edges_with_other_gluing_partners(topology, board_size)

    edge_records = []
    for record in seam_records:
        denominator = float(np.mean([interior_mean_by_row[row] for row in record["rows_joined"]]))
        true_distance = _embedding_distance(points, *record["true_edge"])
        other_distance = float(np.mean([
            _embedding_distance(points, *record["other_gluing_edge_from_right_square"]),
            _embedding_distance(points, *record["other_gluing_edge_from_left_square"]),
        ]))
        edge_records.append({
            "edge": sorted(int(node) for node in record["true_edge"]),
            "rows_joined": [int(row) for row in record["rows_joined"]],
            "held_out": _edge_key(record["true_edge"]) in held_out,
            "adjacent_partner_flag": bool(record["adjacent_partner"] or record["other_gluing_is_degenerate"]),
            "ratio_true": true_distance / denominator,
            "ratio_other": other_distance / denominator,
            "true_distance": true_distance,
            "other_gluing_distance": other_distance,
            "row_denominator": denominator,
        })
    held = [record for record in edge_records if record["held_out"]]
    trained = [record for record in edge_records if not record["held_out"]]
    unflagged = [record for record in held if not record["adjacent_partner_flag"]]

    mean_ratio_true = _mean_or_none(record["ratio_true"] for record in held)
    mean_ratio_true_unflagged = _mean_or_none(record["ratio_true"] for record in unflagged)
    mean_ratio_other_unflagged = _mean_or_none(record["ratio_other"] for record in unflagged)

    seam_closed = criterion_i = criterion_ii = reason = None
    rests_on_criterion_i_alone = None
    if not seam_records:
        reason = f"{topology} has no left-right seam"
    elif not held:
        reason = "no left-right seam edge is held out for this model"
    else:
        criterion_i = bool(mean_ratio_true <= max_mean_ratio_true)
        criterion_ii = bool(mean_ratio_true_unflagged < mean_ratio_other_unflagged) if unflagged else NOT_APPLICABLE
        rests_on_criterion_i_alone = not unflagged
        seam_closed = bool(criterion_i and criterion_ii is not False)

    return {
        "topology": topology,
        "board_size": board_size,
        "seam": "left_right",
        "has_seam": bool(seam_records),
        "max_mean_ratio_true": max_mean_ratio_true,
        "num_seam_edges": len(seam_records),
        "num_held_out_seam_edges": len(held),
        "num_unflagged_held_out_seam_edges": len(unflagged),
        "held_out_edges": held,
        "mean_ratio_true": mean_ratio_true,
        "mean_ratio_other": _mean_or_none(record["ratio_other"] for record in held),
        "mean_ratio_true_unflagged": mean_ratio_true_unflagged,
        "mean_ratio_other_unflagged": mean_ratio_other_unflagged,
        "criterion_i_mean_ratio_true_within_limit": criterion_i,
        "criterion_ii": criterion_ii,
        "seam_closed": seam_closed,
        "seam_closed_rests_on_criterion_i_alone": rests_on_criterion_i_alone,
        "seam_closed_undefined_reason": reason,
        # ---- descriptive
        "trained_edges": trained,
        "mean_ratio_true_trained_edges": _mean_or_none(record["ratio_true"] for record in trained),
        "mean_ratio_other_trained_edges": _mean_or_none(record["ratio_other"] for record in trained),
        "all_rows_reference": {
            "descriptive_only": True,
            "mean_interior_neighbour_distance": interior_mean,
            "true_gluing_trained_edges_ratio": _ratio_or_none(_mean_or_none(r["true_distance"] for r in trained), interior_mean),
            "true_gluing_held_out_edges_ratio": _ratio_or_none(_mean_or_none(r["true_distance"] for r in held), interior_mean),
            "other_gluing_all_rows_ratio": _ratio_or_none(
                _mean_or_none(_embedding_distance(points, *record["other_gluing_edge_from_right_square"])
                              for record in seam_records if not record["other_gluing_is_degenerate"]),
                interior_mean,
            ),
        },
    }


def top_bottom_seam_closure(
    square_embeddings: np.ndarray,
    topology: str,
    board_size: int,
    held_out_undirected_edges: Iterable[Sequence[int]],
) -> dict:
    """DESCRIPTIVE (no rule uses it): seam distances for the top-bottom seam of torus / klein_bottle.

    The TB seam is straight on both boards: (0, c) - (N-1, c). Each seam edge's distance is divided by the mean
    interior VERTICAL-neighbour distance of its column; the "other gluing" is the flipped one, the mean of
    dist((0, c), (N-1, N-1-c)) and dist((0, N-1-c), (N-1, c)), over the same denominator.
    """
    points = _finite_embeddings(square_embeddings, board_size)
    validate_topology_and_board_size(topology, board_size)
    held_out = {_edge_key(edge) for edge in held_out_undirected_edges}
    has_seam = topology in _GLUED_TOP_BOTTOM_TOPOLOGIES
    edge_records = []
    if has_seam:
        vertical = np.asarray([_embedding_distance(points, a, b) for a, b in interior_vertical_edges(board_size)])
        mean_by_column = vertical.reshape(board_size - 1, board_size).mean(axis=0)
        seam_edge_keys = {_edge_key(edge) for edge in list_seam_crossing_edges(topology, board_size)}
        for col in range(board_size):
            top, bottom = square_to_node_index(0, col, board_size), square_to_node_index(board_size - 1, col, board_size)
            if _edge_key((top, bottom)) not in seam_edge_keys:
                raise AssertionError("Expected a straight top-bottom seam edge.")
            other_col = board_size - 1 - col
            other = np.mean([
                _embedding_distance(points, top, square_to_node_index(board_size - 1, other_col, board_size)),
                _embedding_distance(points, square_to_node_index(0, other_col, board_size), bottom),
            ])
            edge_records.append({
                "edge": [int(top), int(bottom)],
                "column": col,
                "held_out": _edge_key((top, bottom)) in held_out,
                "ratio_true": _embedding_distance(points, top, bottom) / float(mean_by_column[col]),
                "ratio_other": float(other) / float(mean_by_column[col]),
            })
    held = [record for record in edge_records if record["held_out"]]
    trained = [record for record in edge_records if not record["held_out"]]
    return {
        "topology": topology,
        "board_size": board_size,
        "seam": "top_bottom",
        "descriptive_only": True,
        "has_seam": has_seam,
        "num_held_out_seam_edges": len(held),
        "held_out_edges": held,
        "mean_ratio_true": _mean_or_none(record["ratio_true"] for record in held),
        "mean_ratio_other": _mean_or_none(record["ratio_other"] for record in held),
        "mean_ratio_true_trained_edges": _mean_or_none(record["ratio_true"] for record in trained),
        "mean_ratio_other_trained_edges": _mean_or_none(record["ratio_other"] for record in trained),
    }


def left_right_seam_moves_inferred(held_out_edge_records: Iterable[dict], topology: str, board_size: int,
                                   inferred_key: str = "inferred") -> dict:
    """Q2 item 4: LR_SEAM_MOVES_INFERRED iff MORE than half of the held-out LR seam edges are INFERRED.

    ``held_out_edge_records`` are pre-registration 07's per-edge records ({"edge": [u, v], "inferred": bool, ...};
    INFERRED = edge accuracy >= 0.5); records of other edges (top-bottom seam, non-seam) are ignored and counted.
    ``inferred`` is None when no LR seam edge is held out or the board has no left-right seam.
    ``inferred_key`` names the record field that holds the edge's INFERRED flag (default: 07's "inferred";
    pre-registration 15 passes its both-directions flag, src/analysis/board_seam_exposure_metrics.py).
    """
    left_right = {_edge_key(record["true_edge"]) for record in left_right_seam_edges_with_other_gluing_partners(topology, board_size)}
    records = list(held_out_edge_records)
    flags = [bool(record[inferred_key]) for record in records if _edge_key(record["edge"]) in left_right]
    reason = None
    if not left_right:
        reason = f"{topology} has no left-right seam"
    elif not flags:
        reason = "no left-right seam edge is held out for this model"
    return {
        "num_edges": len(flags),
        "num_inferred": int(sum(flags)),
        "inferred": bool(2 * sum(flags) > len(flags)) if flags else None,
        "undefined_reason": reason,
        "num_other_edge_records_ignored": len(records) - len(flags),
    }


def classify_twisted_board_model_outcome(seam_closed: bool | None, lr_seam_moves_inferred: bool | None) -> str | None:
    """Q2 item 5, per model: HELD (both) / GEOMETRY_ONLY / BEHAVIOUR_ONLY / NOT_HELD; None if either is undefined.

    The cell outcome is aggregate_cell_label over the three per-model outcomes (R0).
    """
    if seam_closed is None or lr_seam_moves_inferred is None:
        return None
    if seam_closed:
        return HELD if lr_seam_moves_inferred else GEOMETRY_ONLY
    return BEHAVIOUR_ONLY if lr_seam_moves_inferred else NOT_HELD


# --------------------------------------------------------------------------- Q3: held-out-dependent pairs

def classify_held_out_dependent_pair_predictions(
    predicted_bins: np.ndarray,
    true_distance_bins: np.ndarray,
    train_graph_distance_bins: np.ndarray,
    twin_distance_bins: np.ndarray | None,
    sub_labels: Sequence[str] | np.ndarray,
    sub_labels_with_a_label: Sequence[str] = (LR_SEAM_SUB_LABEL, NON_SEAM_SUB_LABEL),
    minimum_non_ambiguous_predictions: int = PAIR_LABEL_MIN_NON_AMBIGUOUS_PREDICTIONS,
    minimum_bin_gap_from_true: int = PAIR_ENTRY_MIN_BIN_GAP_FROM_TRUE,
) -> dict:
    """Q3: which reference distance does the model give for each held-out-dependent ORDERED pair?

    All arrays have one entry per held-out-dependent ordered pair, aligned. ``twin_distance_bins`` is given on
    mobius / klein_bottle and None elsewhere. ``sub_labels`` are the data module's names: "lr_seam", "tb_seam",
    "non_seam", "more_than_one_kind". On flat_grid pass ``sub_labels_with_a_label=("non_seam",)``.

    1. Entering pairs (Revision 4): bin(d_true) differs by at least 2 bins from every other applicable reference
       bin (d_train_graph; and d_twin when given), and, with a twin reference, bin(d_train_graph) != bin(d_twin).
       So a model that is one bin off the true distance everywhere can never be assigned to another reference.
       Pairs set aside are counted by reason, each pair under the first that applies:
       ``num_set_aside_true_within_one_bin_of_detour``, ``..._true_within_one_bin_of_twin``,
       ``..._detour_equals_twin``.
    2. Assignment of an entering prediction: the STRICTLY nearest applicable reference bin if it is within one bin;
       AMBIGUOUS on an exact tie between nearest references within one bin; OTHER if no reference is within one bin.
    3. Per sub-label: counts of TRUE / DETOUR / TWIN / OTHER / AMBIGUOUS; fractions over the denominator = the
       entering predictions that are not AMBIGUOUS.
    4. Label, for the sub-labels in ``sub_labels_with_a_label`` only: TOO_FEW_PAIRS if the denominator is below 20;
       else the class with > 50% of the denominator; else MIXED. Other sub-labels (tb_seam, more_than_one_kind) and
       the pooled "all" row are reported with ``label`` None. A sub-label in ``sub_labels_with_a_label`` with no
       pair at all is still returned (TOO_FEW_PAIRS, denominator 0).

    Returns ``pair_classes`` (object array: class name or AMBIGUOUS; None for a pair set aside), ``entering`` (bool
    array) and ``by_sub_label``.
    """
    predicted = np.asarray(predicted_bins, dtype=np.int64)
    true_bins = np.asarray(true_distance_bins, dtype=np.int64)
    detour_bins = np.asarray(train_graph_distance_bins, dtype=np.int64)
    twin_bins = None if twin_distance_bins is None else np.asarray(twin_distance_bins, dtype=np.int64)
    labels = np.asarray(sub_labels, dtype=object)
    num_pairs = predicted.shape[0]
    for name, array in (("true_distance_bins", true_bins), ("train_graph_distance_bins", detour_bins),
                        ("twin_distance_bins", twin_bins), ("sub_labels", labels)):
        if array is not None and array.shape != (num_pairs,):
            raise ValueError(f"{name} must have shape ({num_pairs},) like predicted_bins (got {array.shape}).")
    if np.any(labels == ALL_PAIRS_SUB_LABEL):
        raise ValueError(f"The sub-label name {ALL_PAIRS_SUB_LABEL!r} is reserved for the pooled row.")

    none = np.zeros(num_pairs, dtype=bool)
    true_near_detour = np.abs(true_bins - detour_bins) < minimum_bin_gap_from_true
    true_near_twin = none if twin_bins is None else ~true_near_detour & (np.abs(true_bins - twin_bins) < minimum_bin_gap_from_true)
    detour_equals_twin = none if twin_bins is None else ~true_near_detour & ~true_near_twin & (detour_bins == twin_bins)
    entering = ~true_near_detour & ~true_near_twin & ~detour_equals_twin

    reference_names = [TRUE, DETOUR] + ([TWIN] if twin_bins is not None else [])
    references = np.stack([true_bins, detour_bins] + ([twin_bins] if twin_bins is not None else []), axis=1)  # [pairs, refs]
    gaps = np.abs(references - predicted[:, None])
    nearest_gap = gaps.min(axis=1) if num_pairs else np.zeros(0, dtype=np.int64)
    num_nearest = (gaps == nearest_gap[:, None]).sum(axis=1) if num_pairs else np.zeros(0, dtype=np.int64)
    nearest_index = gaps.argmin(axis=1) if num_pairs else np.zeros(0, dtype=np.int64)
    pair_classes = np.full(num_pairs, None, dtype=object)
    for index in np.flatnonzero(entering):
        if nearest_gap[index] > 1:
            pair_classes[index] = OTHER
        elif num_nearest[index] > 1:
            pair_classes[index] = AMBIGUOUS
        else:
            pair_classes[index] = reference_names[nearest_index[index]]

    def summarize(mask: np.ndarray, gets_label: bool) -> dict:
        chosen = mask & entering
        counts = {name: int(np.sum(pair_classes[chosen] == name)) for name in PAIR_PREDICTION_CLASSES + (AMBIGUOUS,)}
        denominator = int(chosen.sum()) - counts[AMBIGUOUS]
        fractions = {name: counts[name] / denominator for name in PAIR_PREDICTION_CLASSES} if denominator else None
        label = None
        if gets_label:
            if denominator < minimum_non_ambiguous_predictions:
                label = TOO_FEW_PAIRS
            else:
                label = next((name for name in PAIR_PREDICTION_CLASSES if 2 * counts[name] > denominator), MIXED)
        return {
            "num_ordered_pairs": int(mask.sum()),
            "num_entering": int(chosen.sum()),
            "num_set_aside_true_within_one_bin_of_detour": int((mask & true_near_detour).sum()),
            "num_set_aside_true_within_one_bin_of_twin": int((mask & true_near_twin).sum()),
            "num_set_aside_detour_equals_twin": int((mask & detour_equals_twin).sum()),
            "counts": counts,
            "num_ambiguous": counts[AMBIGUOUS],
            "denominator": denominator,
            "fractions": fractions,
            "exact_reference_bin_fraction": {
                name: float(np.mean(predicted[chosen] == references[chosen, index])) for index, name in enumerate(reference_names)
            } if chosen.any() else None,
            "label": label,
        }

    with_label = [str(name) for name in sub_labels_with_a_label]
    names = sorted(set(labels.tolist()) | set(with_label))
    by_sub_label = {str(name): summarize(labels == name, str(name) in with_label) for name in names}
    by_sub_label[ALL_PAIRS_SUB_LABEL] = summarize(np.ones(num_pairs, dtype=bool), False)
    return {
        "twin_reference_given": twin_bins is not None,
        "applicable_references": reference_names,
        "sub_labels_with_a_label": with_label,
        "minimum_non_ambiguous_predictions": minimum_non_ambiguous_predictions,
        "minimum_bin_gap_from_true": minimum_bin_gap_from_true,
        "pair_classes": pair_classes,
        "entering": entering,
        "by_sub_label": by_sub_label,
    }


# --------------------------------------------------------------------------- Q4: the metric on curved boards

def _edge_lengths_of_interior_horizontal_edges(horizontal_edge_length_by_row, board_size: int) -> np.ndarray:
    """[board_size] lengths, rounded to 9 significant digits so that rows equal by symmetry are exact ties."""
    lengths_by_row = np.asarray(horizontal_edge_length_by_row, dtype=np.float64)
    if lengths_by_row.shape != (board_size,):
        raise ValueError(f"horizontal_edge_length_by_row must have shape ({board_size},) (got {lengths_by_row.shape}).")
    scale = np.abs(lengths_by_row).max()
    return np.round(lengths_by_row / scale, 9) * scale if scale > 0 else lengths_by_row


def _row_permutation_p_value(values_by_row: np.ndarray, lengths_by_row: np.ndarray, observed_rho: float,
                             num_random_permutations: int, rng: np.random.Generator | None) -> tuple[float, int, bool]:
    """One-sided p: share of row permutations of the lengths whose Spearman rho is >= the observed one.

    Every row has the same number of edges, so permuting the rows' lengths permutes the rows' (average) length
    ranks, and rho for a permutation is a dot product of per-row sums.
    """
    num_rows, edges_per_row = values_by_row.shape
    value_ranks = rankdata(values_by_row.ravel()).reshape(num_rows, edges_per_row)
    value_ranks = value_ranks - value_ranks.mean()
    length_rank_by_row = rankdata(np.repeat(lengths_by_row, edges_per_row)).reshape(num_rows, edges_per_row)[:, 0]
    length_rank_by_row = length_rank_by_row - length_rank_by_row.mean()
    norm = np.sqrt((value_ranks ** 2).sum() * edges_per_row * (length_rank_by_row ** 2).sum())
    exact = num_rows <= MAX_EXACT_ROW_PERMUTATION_ROWS
    if exact:
        row_orders = np.asarray(list(permutations(range(num_rows))))
    else:
        rng = np.random.default_rng(0) if rng is None else rng
        row_orders = np.stack([rng.permutation(num_rows) for _ in range(num_random_permutations)])
    permuted_rhos = (length_rank_by_row[row_orders] @ value_ranks.sum(axis=1)) / norm
    return float(np.mean(permuted_rhos >= observed_rho - 1e-12)), int(row_orders.shape[0]), exact


def paired_log_ratio_edge_length_correlation(
    curved_model_square_embeddings: np.ndarray,
    uniform_model_square_embeddings: np.ndarray,
    board_size: int,
    horizontal_edge_length_by_row: Sequence[float] | np.ndarray,
    num_random_row_permutations: int = NUM_RANDOM_ROW_PERMUTATIONS,
    rng: np.random.Generator | None = None,
) -> dict:
    """Q4 items 1, 2 and 9: the paired log-ratio statistic of a curved-board model C against its uniform twin U.

    For each interior horizontal edge e:  x_e = log(dC_e / mean(dC)) - log(dU_e / mean(dU)), d = embedding distance
    of the edge's two squares, each mean over that model's 56 interior horizontal edges.
    ``spearman_rho`` = Spearman rho over the 56 edges between x_e and the curved board's true length of the edge
    (``horizontal_edge_length_by_row[r]`` for an edge in row r).

    ``row_permutation_p_value`` (secondary; enters no label): the 8 rows' true lengths are permuted over the rows
    (all 8! permutations for boards up to 8 rows, else ``num_random_row_permutations`` random ones); p = the share of
    permutations whose rho is >= the observed one (the identity is one of them). It is NOT calibrated on the null
    and must not be read as a significance test: a null pair of walks-only models (klein_bottle seeds 1 and 2)
    reached rho = +0.34 with p = 0.004 (pre-registration 14, Revision 4).

    rho and p are None (with ``undefined_reason``) if the lengths are all equal or all x_e are equal.
    Ties get average ranks; x_e is rounded to 12 decimals and the lengths to 9 significant digits first, so that
    values equal up to floating-point noise are exact ties.
    """
    lengths_by_row = _edge_lengths_of_interior_horizontal_edges(horizontal_edge_length_by_row, board_size)
    curved = _interior_horizontal_edge_distances(_finite_embeddings(curved_model_square_embeddings, board_size), board_size)
    uniform = _interior_horizontal_edge_distances(_finite_embeddings(uniform_model_square_embeddings, board_size), board_size)
    if np.any(curved <= 0) or np.any(uniform <= 0):
        raise ValueError("Two neighbouring squares have identical embeddings; the log-ratio is undefined.")
    log_ratio = np.log(curved / curved.mean()) - np.log(uniform / uniform.mean())  # [rows, edges per row]
    log_ratio = np.round(log_ratio, 12)  # values equal up to floating-point noise are exact ties
    lengths = np.repeat(lengths_by_row, board_size - 1)
    rho = p_value = reason = None
    num_permutations, exact = 0, None
    if np.ptp(lengths_by_row) == 0:
        reason = "all edge lengths are equal"
    elif np.ptp(log_ratio) == 0:
        reason = "all log-ratios are equal"
    else:
        rho = float(spearmanr(log_ratio.ravel(), lengths).statistic)
        p_value, num_permutations, exact = _row_permutation_p_value(log_ratio, lengths_by_row, rho, num_random_row_permutations, rng)
    return {
        "spearman_rho": rho,
        "undefined_reason": reason,
        "num_edges": int(log_ratio.size),
        "num_distinct_edge_lengths": int(np.unique(lengths_by_row).size),
        "row_permutation_p_value": p_value,
        "num_row_permutations": num_permutations,
        "row_permutations_exhaustive": exact,
        "mean_log_ratio_by_row": log_ratio.mean(axis=1).tolist(),
        "horizontal_edge_length_by_row": lengths_by_row.tolist(),
    }


def classify_metric_carried(
    paired_spearman_rho: float | None,
    paired_uniform_model_is_valid: bool,
    minimum_rho: float = METRIC_CARRIED_MIN_SPEARMAN_RHO,
) -> dict:
    """Q4 items 3-4: METRIC_CARRIED iff the paired statistic rho >= 0.5, else METRIC_NOT_CARRIED.

    A model whose paired uniform-form model is not VALID is UNPAIRED: ``status`` is UNPAIRED and ``label`` is None
    (it carries no label for R0). ``label`` is also None, with a reason, if rho is undefined.
    """
    undefined = paired_spearman_rho is None or not np.isfinite(paired_spearman_rho)
    if not paired_uniform_model_is_valid:
        label, status, reason = None, UNPAIRED, "the paired uniform-form model is not VALID"
    elif undefined:
        label, status, reason = None, None, "the paired statistic is undefined"
    else:
        label = METRIC_CARRIED if paired_spearman_rho >= minimum_rho else METRIC_NOT_CARRIED
        status, reason = label, None
    return {
        "label": label,
        "status": status,
        "no_label_reason": reason,
        "paired_spearman_rho": None if undefined else float(paired_spearman_rho),
        "minimum_rho": minimum_rho,
    }


def interior_horizontal_edge_length_correlation(
    square_embeddings: np.ndarray,
    board_size: int,
    horizontal_edge_length_by_row: Sequence[float] | np.ndarray,
) -> dict:
    """Q4 item 6, DESCRIPTIVE only: the old single-model statistic.

    Spearman rho over the 56 interior horizontal edges between one model's embedding distances and the true length
    of the edge's row. It is already >= 0.5 for walks-only cylinder models (pre-registration 14, section 2.8), so it
    enters no label. rho is None when undefined (all lengths or all distances equal).
    """
    lengths_by_row = _edge_lengths_of_interior_horizontal_edges(horizontal_edge_length_by_row, board_size)
    distances = _interior_horizontal_edge_distances(_finite_embeddings(square_embeddings, board_size), board_size)
    if distances.max() > 0:
        distances = np.round(distances / distances.max(), 12) * distances.max()  # float noise must not break exact ties
    rho, reason = None, None
    if np.ptp(lengths_by_row) == 0:
        reason = "all edge lengths are equal"
    elif np.ptp(distances) == 0:
        reason = "all embedding distances are equal"
    else:
        rho = float(spearmanr(distances.ravel(), np.repeat(lengths_by_row, board_size - 1)).statistic)
    return {
        "descriptive_only": True,
        "spearman_rho": rho,
        "undefined_reason": reason,
        "num_edges": int(distances.size),
        "num_distinct_edge_lengths": int(np.unique(lengths_by_row).size),
        "mean_embedding_distance_by_row": distances.mean(axis=1).tolist(),
        "horizontal_edge_length_by_row": lengths_by_row.tolist(),
    }


def rsa_against_distance_matrix(square_embeddings: np.ndarray, distance_matrix: np.ndarray) -> float:
    """Spearman rho between the embeddings' Euclidean distances and a supplied distance matrix (upper triangle).

    The same statistic as rsa_model_selection_matrix (same distance function), for an arbitrary candidate matrix
    such as a board's weighted (curved) distances. Q4 item 7 is
    rsa_against_distance_matrix(X, d_curved) - rsa_against_distance_matrix(X, d_uniform).
    """
    candidate = np.asarray(distance_matrix, dtype=np.float64)
    representation_distances = representation_distance_matrix(square_embeddings)
    if candidate.shape != representation_distances.shape:
        raise ValueError(f"distance_matrix must have shape {representation_distances.shape} (got {candidate.shape}).")
    if not np.all(np.isfinite(candidate)):
        raise ValueError("distance_matrix contains NaN/inf.")
    return float(spearmanr(upper_triangle_values(representation_distances), upper_triangle_values(candidate)).statistic)


# --------------------------------------------------------------------------- Q2 secondary: margin over supplied candidates

def rsa_margin_over_candidate_distance_matrices(
    square_embeddings: np.ndarray,
    candidate_distance_matrices: dict[str, np.ndarray],
    own_candidate: str,
    num_permutations: int = 1000,
    num_bootstrap_resamples: int = 1000,
    confidence_level: float = 0.95,
    significance_level: float = 0.01,
    rng: np.random.Generator | None = None,
) -> dict:
    """Q2 item 7 (secondary): the margin criterion of pre-registrations 02 / 07 for SUPPLIED candidate distance matrices.

    The same computation as rsa_selection_statistics (which only takes topology names and their unweighted
    geodesics): Spearman rho of the embedding distances with every candidate; margin = rho_own - max rho of the
    others; one-sided node-permutation p-value; node-bootstrap percentile interval. With 07's five uniform boards as
    candidates and the same rng it returns exactly rsa_selection_statistics' numbers (tested).
    ``selected``: margin > 0, bootstrap lower bound > 0 and permutation p <= significance_level (as in 02 / 07).
    On curved boards the candidates are the four glued topologies with the model's own profile lengths, plus the
    uniform flat_grid.
    """
    names = tuple(candidate_distance_matrices)
    if own_candidate not in names or len(names) < 2:
        raise ValueError("own_candidate must be one of at least two candidates.")
    rng = np.random.default_rng(0) if rng is None else rng
    distances = representation_distance_matrix(square_embeddings)
    num_nodes = distances.shape[0]
    rows, cols = np.triu_indices(num_nodes, k=1)
    candidates = np.stack([np.asarray(candidate_distance_matrices[name], dtype=np.float64) for name in names])
    if candidates.shape[1:] != distances.shape or not np.all(np.isfinite(candidates)):
        raise ValueError("Every candidate must be a finite distance matrix over the same squares.")
    own_index = names.index(own_candidate)
    other_indices = [index for index in range(len(names)) if index != own_index]
    candidate_ranks = _standardized_ranks(candidates[:, rows, cols], axis=1).T  # [num_pairs, num_candidates]

    def margins_of(rhos: np.ndarray) -> np.ndarray:
        return rhos[..., own_index] - rhos[..., other_indices].max(axis=-1)

    observed_rhos = _standardized_ranks(distances[rows, cols]) @ candidate_ranks
    observed_margin = float(margins_of(observed_rhos))
    node_orders = _node_permutations(rng, num_nodes, num_permutations)
    if num_permutations:
        null_rhos = _standardized_ranks(distances[node_orders[:, rows], node_orders[:, cols]], axis=1) @ candidate_ranks
        margin_p = _one_sided_permutation_p_value(observed_margin, margins_of(null_rhos))
    else:
        margin_p = float("nan")
    bootstrap_margins = np.empty(num_bootstrap_resamples)
    for resample in range(num_bootstrap_resamples):
        sampled = rng.integers(0, num_nodes, size=num_nodes)
        nodes_a, nodes_b = sampled[rows], sampled[cols]
        keep = nodes_a != nodes_b
        nodes_a, nodes_b = nodes_a[keep], nodes_b[keep]
        resampled_ranks = _standardized_ranks(candidates[:, nodes_a, nodes_b], axis=1).T
        bootstrap_margins[resample] = margins_of(_standardized_ranks(distances[nodes_a, nodes_b]) @ resampled_ranks)
    lower, upper = _percentile_interval(bootstrap_margins, confidence_level)
    rho_by_candidate = {name: float(observed_rhos[index]) for index, name in enumerate(names)}
    return {
        "own_candidate": own_candidate,
        "rho_by_candidate": rho_by_candidate,
        "argmax_candidate": max(names, key=rho_by_candidate.get),
        "best_other_candidate": max((names[index] for index in other_indices), key=rho_by_candidate.get),
        "margin": observed_margin,
        "margin_permutation_p_value": margin_p,
        "margin_bootstrap_lower": lower,
        "margin_bootstrap_upper": upper,
        "confidence_level": confidence_level,
        "significance_level": significance_level,
        "num_permutations": num_permutations,
        "num_bootstrap_resamples": num_bootstrap_resamples,
        "selected": bool(observed_margin > 0 and lower > 0 and margin_p <= significance_level),
    }
