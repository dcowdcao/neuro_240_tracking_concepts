"""Decision rules of pre-registration 15 (docs/preregistration/15_board_seam_exposure_share_and_hold_out.md, section 4):
seam exposure on the twisted boards (share of seam-crossing moves x number of held-out seam edges).

Every function here is PURE: plain Python structures and numpy arrays in, a dict or a label out, no file is read.
The definitions shared with pre-registration 14 are imported from src/analysis/board_distance_supervision_metrics.py,
not copied: R0 (aggregate_cell_label), the walk part of the validity rule (classify_model_validity), the left-right
seam edges and their other-gluing partners, seam closure (left_right_seam_closure) and the "more than half of the
held-out LR seam edges" rule (left_right_seam_moves_inferred).

Where the pre-registration leaves a detail open, the choice is written in the function's docstring under
"Reading of the rule".

Conventions
-----------
- Node index = row * board_size + col. An edge is undirected, any order of its two node indices.
- LR seam = the left-right seam (flipped on mobius / klein_bottle, straight on cylinder / torus).
- A directed edge key is "u->v" (the keys of held_out_edge_accuracy_by_directed_edge in an evaluation record).
- A model that is excluded (WALK_INVALID) or not present carries no label.

Contents
--------
V          classify_walk_validity
M          held_out_edge_records_under_both_edge_rules, classify_left_right_seam_moves_inferred,
           majority_of_edges_inferred, restrict_edge_records_to_left_right_seam
M item 6   left_right_seam_prediction_breakdown, pool_prediction_breakdowns
S          classify_seam_closed_at_held_out
Q-share    classify_seam_share_outcome
Q-examples classify_seam_examples_seed_status, classify_seam_examples_outcome, is_non_monotone_examples_pattern
Q-shape    left_right_seam_shape_part_i, classify_shape_held
Q-control  classify_control_flag
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from src.analysis.board_distance_supervision_metrics import (
    INSUFFICIENT,
    SEEDS_DISAGREE,
    VALID,
    VALIDITY_MIN_WALK_DESTINATION_ACCURACY,
    WALK_INVALID,
    _edge_key,
    classify_model_validity,
    left_right_seam_closure,
    left_right_seam_edges_with_other_gluing_partners,
    left_right_seam_moves_inferred,
)

# ---- thresholds fixed by the pre-registration
EDGE_INFERRED_MIN_DIRECTED_ACCURACY = 0.5  # rule M item 1: BOTH directed accuracies >= 0.5

# ---- labels
INFERRED, NOT_INFERRED = "INFERRED", "NOT_INFERRED"
SEAM_CLOSED, SEAM_NOT_CLOSED = "SEAM_CLOSED", "SEAM_NOT_CLOSED"
SHARE_MATTERS, SHARE_HURTS = "SHARE_MATTERS", "SHARE_HURTS"
EXAMPLES_MATTER = "EXAMPLES_MATTER"
NO_EFFECT, ALREADY_INFERRED, UNDETERMINED = "NO_EFFECT", "ALREADY_INFERRED", "UNDETERMINED"
GAINED, ALREADY = "GAINED", "ALREADY"
SHAPE_HELD, SHAPE_NOT_HELD = "SHAPE_HELD", "SHAPE_NOT_HELD"
BIAS_DISTORTS, CONTROL_UNDETERMINED = "BIAS_DISTORTS", "CONTROL_UNDETERMINED"
NOT_YET_RUN = "NOT_YET_RUN"  # not a label of the pre-registration: no run of the cell is present (partial sets)
EXAMPLES_MIN_SEEDS = 2  # "at least 2 seeds" GAINED / ALREADY

BOTH_DIRECTIONS_KEY, MEAN_RULE_KEY = "inferred_both_directions", "inferred_mean_rule"
PREDICTION_CATEGORIES: tuple[str, ...] = (  # rule M item 6, in the order of precedence (Revision 2)
    "true_square", "same_row_partner", "another_held_out_left_right_partner", "anything_else")
NOT_A_SQUARE_KEY = "not_a_square"  # a prediction that is not a square token (the training module's histogram key)
LEVEL_1_CAVEAT = ("With 7 of the 8 'right' destinations known, the eighth can be found by elimination: INFERRED at level 1 "
                  "alone does not show that the flip was extended; level 2 is the cleaner test (rule M, item 7).")

_CELL_LABELS_WITHOUT_AN_OUTCOME = (SEEDS_DISAGREE, INSUFFICIENT)


def _check_cell_label(label: str, name: str) -> None:
    if label not in (INFERRED, NOT_INFERRED, SEEDS_DISAGREE, INSUFFICIENT, NOT_YET_RUN):
        raise ValueError(f"{name} must be INFERRED, NOT_INFERRED, SEEDS_DISAGREE, INSUFFICIENT or NOT_YET_RUN (got {label!r}).")


def _left_right_seam_edge_keys(topology: str, board_size: int) -> set[frozenset[int]]:
    return {_edge_key(record["true_edge"]) for record in left_right_seam_edges_with_other_gluing_partners(topology, board_size)}


# --------------------------------------------------------------------------- V: validity

def classify_walk_validity(uniform_walk_validation_destination_accuracy: float,
                           minimum_walk_accuracy: float = VALIDITY_MIN_WALK_DESTINATION_ACCURACY) -> dict:
    """Rule V: VALID iff the uniform-walk validation destination accuracy is >= 0.90, else WALK_INVALID (excluded).

    Pre-registration 14's classify_model_validity for a model without a distance output: only its walk part applies.
    """
    result = classify_model_validity(uniform_walk_validation_destination_accuracy, None, None, minimum_walk_accuracy=minimum_walk_accuracy)
    if result["label"] not in (VALID, WALK_INVALID):
        raise AssertionError("A walks-only model is VALID or WALK_INVALID.")
    return {key: result[key] for key in ("label", "valid", "walk_validation_destination_accuracy", "minimum_walk_accuracy")}


# --------------------------------------------------------------------------- M: held-out LR seam moves

def held_out_edge_records_under_both_edge_rules(
    directed_accuracy_by_key: dict[str, float],
    held_out_undirected_edges: Iterable[Sequence[int]],
    minimum_directed_accuracy: float = EDGE_INFERRED_MIN_DIRECTED_ACCURACY,
) -> list[dict]:
    """One record per held-out undirected edge, with the edge's INFERRED flag under both edge rules.

    ``inferred_both_directions`` (rule M item 1, this experiment's rule): BOTH directed accuracies are >= 0.5.
    ``inferred_mean_rule`` (rule M item 5, pre-registration 07's rule): the mean of the two is >= 0.5.
    ``directed_accuracy_by_key`` is an evaluation record's held_out_edge_accuracy_by_directed_edge ("u->v" -> the
    share correct of that directed edge's final-move test walks); both directions of every edge must be present.
    Records are sorted by edge; ``edge`` is [smaller node index, larger node index].
    """
    records = []
    for edge in sorted(sorted((int(edge[0]), int(edge[1]))) for edge in held_out_undirected_edges):
        _edge_key(edge)
        low, high = edge
        keys = (f"{low}->{high}", f"{high}->{low}")
        missing = [key for key in keys if key not in directed_accuracy_by_key]
        if missing:
            raise ValueError(f"No accuracy saved for the held-out directed edge(s) {missing}.")
        directed = {key: float(directed_accuracy_by_key[key]) for key in keys}
        mean_accuracy = float(np.mean(list(directed.values())))
        records.append({
            "edge": [low, high],
            "directed_accuracies": directed,
            "lowest_directed_accuracy": min(directed.values()),
            "mean_accuracy": mean_accuracy,
            BOTH_DIRECTIONS_KEY: bool(min(directed.values()) >= minimum_directed_accuracy),
            MEAN_RULE_KEY: bool(mean_accuracy >= minimum_directed_accuracy),
        })
    if len({tuple(record["edge"]) for record in records}) != len(records):
        raise ValueError("A held-out edge is listed twice.")
    return records


def restrict_edge_records_to_left_right_seam(edge_records: Iterable[dict], topology: str, board_size: int) -> list[dict]:
    """The records ({"edge": [u, v], ...}) whose edge crosses the LR seam of the board, in the order given."""
    left_right = _left_right_seam_edge_keys(topology, board_size)
    return [record for record in edge_records if _edge_key(record["edge"]) in left_right]


def majority_of_edges_inferred(inferred_flags: Sequence[bool]) -> bool | None:
    """MORE than half of the flags are true (3 of 4, 2 of 3, 2 of 2, 1 of 1); None for no edge."""
    flags = [bool(flag) for flag in inferred_flags]
    return bool(2 * sum(flags) > len(flags)) if flags else None


def classify_left_right_seam_moves_inferred(
    held_out_edge_records: Iterable[dict], topology: str, board_size: int, inferred_key: str = BOTH_DIRECTIONS_KEY
) -> dict:
    """Rule M items 2 and 4, per model: INFERRED iff MORE than half of the held-out LR seam edges are INFERRED.

    ``held_out_edge_records`` come from held_out_edge_records_under_both_edge_rules (all held-out edges of the model;
    the ones that do not cross the LR seam are ignored). ``inferred_key`` picks the edge rule: the both-directions
    rule (primary) or "inferred_mean_rule" (item 5, secondary). The count is pre-registration 14's
    left_right_seam_moves_inferred. ``label`` is None when the model has no held-out LR seam edge (level 0) or the
    board has no left-right seam: such a model carries no label.
    """
    records = list(held_out_edge_records)
    result = left_right_seam_moves_inferred(records, topology, board_size, inferred_key=inferred_key)
    label = None if result["inferred"] is None else (INFERRED if result["inferred"] else NOT_INFERRED)
    return {
        "label": label,
        "edge_rule": inferred_key,
        "num_held_out_left_right_seam_edges": result["num_edges"],
        "num_inferred": result["num_inferred"],
        "no_label_reason": result["undefined_reason"],
        "edges": [{"edge": record["edge"], "inferred": bool(record[inferred_key])}
                  for record in restrict_edge_records_to_left_right_seam(records, topology, board_size)],
    }


# --------------------------------------------------------------------------- M item 6: prediction breakdown

def left_right_seam_prediction_breakdown(
    predicted_square_counts: dict[str, int],
    source_node_index: int,
    destination_node_index: int,
    topology: str,
    board_size: int,
    held_out_left_right_seam_edges: Iterable[Sequence[int]],
) -> dict:
    """Rule M item 6 for ONE held-out LR seam directed edge source -> destination: which square the model predicted.

    ``predicted_square_counts`` is the saved histogram of that directed edge's final-move test walks: {"<node
    index>": count}, with "not_a_square" for a prediction that is not a square token. Each prediction falls in the
    FIRST category of this list that fits (Revision 2):
      1. true_square                          the destination;
      2. same_row_partner                     the square of the destination's column in the SOURCE's row: where the
                                              move would land if the seam were not flipped (the untwisted answer);
      3. another_held_out_left_right_partner  the destination-column square of ANOTHER held-out LR seam edge of this
                                              model (a seam destination the model was also never shown);
      4. anything_else                        every other square, and predictions that are not a square.
    Returns the counts, the fractions of the walks, and the squares of categories 1-3.

    Reading of the rule:
    - "another left-right partner square whose seam edge is held out" is taken on the destination's side only (the
      column a seam move from the source lands in), not the source-column ends of those edges.
    - In a mirror pair the same-row partner is also the partner square of the other held-out edge; by the order of
      precedence it counts as same_row_partner.
    - On a straight seam (cylinder, torus) the same-row partner IS the true square, so category 2 is empty by the
      order of precedence (``same_row_partner_is_the_true_square`` True).
    """
    left_right = _left_right_seam_edge_keys(topology, board_size)
    source, destination = int(source_node_index), int(destination_node_index)
    if _edge_key((source, destination)) not in left_right:
        raise ValueError(f"{source}->{destination} does not cross the left-right seam of {topology}.")
    held_out = {_edge_key(edge) for edge in held_out_left_right_seam_edges}
    if not held_out <= left_right:
        raise ValueError("held_out_left_right_seam_edges contains an edge that does not cross the left-right seam.")
    if _edge_key((source, destination)) not in held_out:
        raise ValueError(f"{source}->{destination} is not one of the held-out left-right seam edges given.")
    destination_column = destination % board_size
    same_row_partner = (source // board_size) * board_size + destination_column
    other_partners = sorted(
        node for edge in held_out if edge != _edge_key((source, destination))
        for node in edge if node % board_size == destination_column
    )
    counts = dict.fromkeys(PREDICTION_CATEGORIES, 0)
    for key, count in predicted_square_counts.items():
        if int(count) < 0:
            raise ValueError("A predicted-square count is negative.")
        node = None if key == NOT_A_SQUARE_KEY else int(key)
        if node is not None and not 0 <= node < board_size * board_size:
            raise ValueError(f"Predicted square {key!r} is not a square of the board.")
        if node == destination:
            category = "true_square"
        elif node == same_row_partner:
            category = "same_row_partner"
        elif node in other_partners:
            category = "another_held_out_left_right_partner"
        else:
            category = "anything_else"
        counts[category] += int(count)
    num_walks = sum(counts.values())
    return {
        "directed_edge": f"{source}->{destination}",
        "num_walks": num_walks,
        "counts": counts,
        "fractions": {name: counts[name] / num_walks for name in PREDICTION_CATEGORIES} if num_walks else None,
        "true_square": destination,
        "same_row_partner_square": same_row_partner,
        "same_row_partner_is_the_true_square": same_row_partner == destination,
        "other_held_out_left_right_partner_squares": other_partners,
    }


def pool_prediction_breakdowns(breakdowns: Iterable[dict]) -> dict:
    """Counts summed over several directed edges, and the pooled fractions (a summary of the per-edge breakdowns)."""
    breakdowns = list(breakdowns)
    counts = {name: sum(breakdown["counts"][name] for breakdown in breakdowns) for name in PREDICTION_CATEGORIES}
    num_walks = sum(counts.values())
    return {"num_directed_edges": len(breakdowns), "num_walks": num_walks, "counts": counts,
            "fractions": {name: counts[name] / num_walks for name in PREDICTION_CATEGORIES} if num_walks else None}


# --------------------------------------------------------------------------- S: seam closure at the held-out edges

def classify_seam_closed_at_held_out(seam_closed: bool | None) -> str | None:
    """Rule S label from left_right_seam_closure(...)["seam_closed"]: SEAM_CLOSED / SEAM_NOT_CLOSED; None if undefined
    (no held-out LR seam edge, or no left-right seam)."""
    if seam_closed is None:
        return None
    return SEAM_CLOSED if seam_closed else SEAM_NOT_CLOSED


# --------------------------------------------------------------------------- Q-share

def classify_seam_share_outcome(uniform_cell_label: str, seam_biased_cell_label: str) -> str:
    """Q-share for one (twisted board, level in 4, 2, 1), from the two cell labels of rule M.

      uniform NOT_INFERRED, biased INFERRED      -> SHARE_MATTERS
      uniform NOT_INFERRED, biased NOT_INFERRED  -> NO_EFFECT
      uniform INFERRED,     biased INFERRED      -> ALREADY_INFERRED
      uniform INFERRED,     biased NOT_INFERRED  -> SHARE_HURTS
      either cell SEEDS_DISAGREE or INSUFFICIENT -> UNDETERMINED
    Not in the pre-registration (partial sets only): if either cell is NOT_YET_RUN the outcome is NOT_YET_RUN.
    """
    _check_cell_label(uniform_cell_label, "uniform_cell_label")
    _check_cell_label(seam_biased_cell_label, "seam_biased_cell_label")
    labels = (uniform_cell_label, seam_biased_cell_label)
    if NOT_YET_RUN in labels:
        return NOT_YET_RUN
    if any(label in _CELL_LABELS_WITHOUT_AN_OUTCOME for label in labels):
        return UNDETERMINED
    return {
        (NOT_INFERRED, INFERRED): SHARE_MATTERS,
        (NOT_INFERRED, NOT_INFERRED): NO_EFFECT,
        (INFERRED, INFERRED): ALREADY_INFERRED,
        (INFERRED, NOT_INFERRED): SHARE_HURTS,
    }[labels]


# --------------------------------------------------------------------------- Q-examples (Revision 2: per seed)

def classify_seam_examples_seed_status(
    level_k_model_is_valid: bool | None,
    level_k_model_label: str | None,
    level_4_model_is_valid: bool | None,
    level_4_inferred_flags_of_the_same_edges: Sequence[bool] | None,
) -> str | None:
    """Q-examples for ONE seed: GAINED, ALREADY or None (the seed counts on neither side).

    Only for a seed whose level-k AND level-4 models (same board, same share) are both VALID:
      GAINED   the level-k model is INFERRED (rule M) and, in that seed's level-4 model, the same k edges are NOT
               majority-inferred (majority-inferred = MORE than half of those k edges are INFERRED, rule M item 1);
      ALREADY  the level-k model is INFERRED and those edges ARE majority-inferred in that seed's level-4 model.
    None: a model is excluded (WALK_INVALID) or missing (``..._is_valid`` False or None), or the level-k model is
    NOT_INFERRED. ``level_4_inferred_flags_of_the_same_edges`` has one flag per edge held out at level k (the nesting
    makes them held out at level 4 too).
    """
    if not level_k_model_is_valid or not level_4_model_is_valid:
        return None
    if level_k_model_label not in (INFERRED, NOT_INFERRED):
        raise ValueError(f"A VALID level-k model must be INFERRED or NOT_INFERRED (got {level_k_model_label!r}).")
    if level_k_model_label == NOT_INFERRED:
        return None
    majority = majority_of_edges_inferred(level_4_inferred_flags_of_the_same_edges or [])
    if majority is None:
        raise ValueError("The level-4 flags of the edges held out at level k are needed (at least one edge).")
    return ALREADY if majority else GAINED


def classify_seam_examples_outcome(level_k_cell_label: str, per_seed_statuses: Sequence[str | None],
                                   minimum_seeds: int = EXAMPLES_MIN_SEEDS) -> dict:
    """Q-examples outcome for one (twisted board, share, k in 2, 1), from the level-k cell label and the per-seed statuses.

      at least 2 seeds GAINED                                  -> EXAMPLES_MATTER
      else, level-k cell INFERRED:      at least 2 seeds ALREADY -> ALREADY_INFERRED, otherwise UNDETERMINED
      else, level-k cell NOT_INFERRED                          -> NO_EFFECT
      else, level-k cell SEEDS_DISAGREE or INSUFFICIENT        -> UNDETERMINED
    Not in the pre-registration (partial sets only): a level-k cell that is NOT_YET_RUN gives NOT_YET_RUN.
    (At least 2 seeds GAINED implies that the level-k cell is INFERRED, so the first line never contradicts the cell.)
    """
    _check_cell_label(level_k_cell_label, "level_k_cell_label")
    statuses = list(per_seed_statuses)
    if any(status not in (GAINED, ALREADY, None) for status in statuses):
        raise ValueError("Every per-seed status must be GAINED, ALREADY or None.")
    num_gained, num_already = statuses.count(GAINED), statuses.count(ALREADY)
    if level_k_cell_label == NOT_YET_RUN:
        outcome = NOT_YET_RUN
    elif num_gained >= minimum_seeds:
        outcome = EXAMPLES_MATTER
    elif level_k_cell_label == INFERRED:
        outcome = ALREADY_INFERRED if num_already >= minimum_seeds else UNDETERMINED
    elif level_k_cell_label == NOT_INFERRED:
        outcome = NO_EFFECT
    else:
        outcome = UNDETERMINED
    return {"outcome": outcome, "level_k_cell_label": level_k_cell_label, "num_seeds_gained": num_gained,
            "num_seeds_already": num_already, "per_seed_statuses": statuses}


def is_non_monotone_examples_pattern(level_2_outcome: str, level_1_outcome: str) -> bool:
    """Q-examples item 3: level 2 EXAMPLES_MATTER while level 1 is NO_EFFECT (reported as such)."""
    return level_2_outcome == EXAMPLES_MATTER and level_1_outcome == NO_EFFECT


# --------------------------------------------------------------------------- Q-shape

def left_right_seam_shape_part_i(square_embeddings: np.ndarray, topology: str, board_size: int) -> dict:
    """Q-shape part (i): over ALL LR seam edges of the board (8 on the 8x8 board), the mean row-matched ratio_true is
    <= 1.5 and is below the mean ratio_other on the unflagged edges.

    The per-edge ratios, the adjacent-partner flag and the two criteria are pre-registration 14's
    left_right_seam_closure, called with every LR seam edge as the set of edges it averages over (accepted reading 2).
    Reading of the rule: "below the mean ratio_other on the unflagged edges" compares the mean ratio_true of the
    unflagged edges with the mean ratio_other of the same edges, as criterion (ii) of rule S does.
    ``passes`` is None for a board without a left-right seam.
    """
    all_left_right = [record["true_edge"] for record in left_right_seam_edges_with_other_gluing_partners(topology, board_size)]
    closure = left_right_seam_closure(square_embeddings, topology, board_size, all_left_right)
    return {
        "passes": closure["seam_closed"],
        "num_left_right_seam_edges": closure["num_held_out_seam_edges"],
        "num_unflagged_edges": closure["num_unflagged_held_out_seam_edges"],
        "max_mean_ratio_true": closure["max_mean_ratio_true"],
        "mean_ratio_true_all_edges": closure["mean_ratio_true"],
        "mean_ratio_true_unflagged_edges": closure["mean_ratio_true_unflagged"],
        "mean_ratio_other_unflagged_edges": closure["mean_ratio_other_unflagged"],
        "mean_ratio_true_within_limit": closure["criterion_i_mean_ratio_true_within_limit"],
        "mean_ratio_true_below_mean_ratio_other_on_unflagged_edges": closure["criterion_ii"],
        "undefined_reason": closure["seam_closed_undefined_reason"],
        "edges": [{key: record[key] for key in ("edge", "rows_joined", "adjacent_partner_flag", "ratio_true", "ratio_other")}
                  for record in closure["held_out_edges"]],
    }


def classify_shape_held(part_i_passes: bool | None, primary_site_margin: float | None) -> dict:
    """Q-shape, per model: SHAPE_HELD iff part (i) passes AND part (ii) margin > 0 at the primary site; else SHAPE_NOT_HELD.

    ``primary_site_margin`` = own-board RSA rho minus the largest rho of the other four of pre-registration 07's five
    uniform candidate boards. ``label`` is None if either part is undefined (None or a non-finite margin).
    """
    margin_defined = primary_site_margin is not None and bool(np.isfinite(primary_site_margin))
    part_ii = bool(primary_site_margin > 0) if margin_defined else None
    if part_i_passes is None or part_ii is None:
        label = None
    else:
        label = SHAPE_HELD if (part_i_passes and part_ii) else SHAPE_NOT_HELD
    return {"label": label, "part_i_passes": None if part_i_passes is None else bool(part_i_passes), "part_ii_passes": part_ii,
            "primary_site_margin": float(primary_site_margin) if margin_defined else None}


# --------------------------------------------------------------------------- Q-control

def classify_control_flag(control_cell_label: str) -> str | None:
    """Q-control: the flag that the control cell (cylinder for mobius, torus for klein_bottle, at the biased share,
    by rule M) puts on the biased cells of its twisted board.

      control INFERRED                       -> None (no flag)
      control NOT_INFERRED                   -> BIAS_DISTORTS (labels reported, not interpreted)
      control SEEDS_DISAGREE or INSUFFICIENT -> CONTROL_UNDETERMINED (interpreted with that caveat)
    Not in the pre-registration (partial sets only): a control cell that is NOT_YET_RUN gives NOT_YET_RUN.
    """
    _check_cell_label(control_cell_label, "control_cell_label")
    return {INFERRED: None, NOT_INFERRED: BIAS_DISTORTS, SEEDS_DISAGREE: CONTROL_UNDETERMINED,
            INSUFFICIENT: CONTROL_UNDETERMINED, NOT_YET_RUN: NOT_YET_RUN}[control_cell_label]
