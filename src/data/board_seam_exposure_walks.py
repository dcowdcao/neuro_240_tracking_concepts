"""Seam exposure experiment (configs/board_seam_exposure_8x8.yaml; will become pre-registration 15): held-out sets by
hold-out level and seam-biased training walks.

Two factors on the twisted boards (mobius, klein_bottle); walks only, no distance queries:

Hold-out level k = number of LEFT-RIGHT (flipped) seam edges held out of the 8, k in 4, 2, 1, 0
-------------------------------------------------------------------------------------------
The starting point is always the pre-registration 07 held-out set of the same (topology, seed), selected by the same
code with the same seed stream (select_held_out_edges with child 1 of SeedSequence(seed)).
  * Edges of that set that are NOT left-right seam edges (interior edges; on klein_bottle also its top-bottom seam
    edges) are held out unchanged in every cell.
  * Level-4 left-right seam set: the 07 set's left-right seam edges. mobius has exactly 4. klein_bottle has 2, 3, 2
    (seeds 0, 1, 2) and is EXTENDED to 4 with further left-right seam edges drawn with a new seed stream from the
    edges WITHOUT the adjacent-partner flag (below), each kept only if the whole held-out set still passes the
    existing validity rule (training graph connected; every held-out edge on a 4-cycle face whose other three edges
    are trained). No extension found -> ValueError (the rule is not relaxed).
  * The 4 edges are put in a random order by a second new seed stream; then the edges with the adjacent-partner flag
    (a seam edge of row 3 or 4 on the 8x8 board: its flipped gluing joins rows 3 and 4, two vertical neighbours) are
    moved to the END of the order, keeping their relative order. Level 2 = the first two, level 1 = the first one,
    level 0 = none. So the levels are nested, and levels 1 and 2 never consist only of flagged edges.
  * A level-2 set is a "mirror pair" if its two edges join the same two rows (rows r and N-1-r); this is recorded.
  * "control" (cylinder, torus): the 07 held-out set unchanged.

Seam share: "uniform" or seam-biased with a FIXED weight (seam_biased_w8: w = 8), the same in every biased cell
---------------------------------------------------------------------------------------------------------
Seam-biased TRAINING walks: at each step the walker picks among its allowed moves (held-out edges excluded, as in the
uniform generator) with weight w for a move that crosses the left-right seam and weight 1 for every other move, EXCEPT
that a move that exactly reverses the previous move always has weight 1 (so the bias cannot make the walker bounce
across the seam). There is no calibration: the share of training moves that cross the seam is whatever w gives in that
cell and is recorded (with the reversal share, the edge-column visit share and per-edge traversal counts).
Uniform cells use the unmodified generator of src/data/generate_board_random_walks.py (no w at all).
Validation, held-out-edge test and mid-path test walks are uniform in every cell (built by the existing code); a second
validation set from the cell's own training distribution is added (src/training/train_board_walk_transformer.py).

Seed streams: children 15..18 of SeedSequence(seed). Children 0..11 belong to the walk pipeline and 12..14 to
pre-registration 14; none of them is touched. The biased training walks use the existing training-walk seed (child 2)
and draw the same start squares as the uniform generator would.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.board_topologies import (
    UndirectedEdge,
    build_board_move_table,
    build_undirected_adjacency_matrix,
    enumerate_square_faces,
    list_seam_crossing_edges,
    map_edges_to_faces,
    validate_topology_and_board_size,
)
from src.data.generate_board_random_walks import (
    DirectedEdge,
    _build_allowed_move_tables,
    _derive_child_seeds,
    _encode_walks_as_token_sequences,
    _held_out_set_is_valid,
    _sample_index_per_row,
    _validate_square_labels,
    build_board_vocabulary,
    invert_square_labels,
    select_held_out_edges,
)

UNIFORM_SEAM_SHARE_CONDITION = "uniform"
CONTROL_HOLD_OUT_LEVEL = "control"
FULL_HOLD_OUT_LEVEL = 4  # the level-4 set holds out 4 of the 8 left-right seam edges
SEAM_EXPOSURE_SEED_NAMES: tuple[str, ...] = (
    "left_right_seam_hold_out_extension",            # child 15: klein_bottle's extension of the 07 set to 4 edges
    "hold_out_level_ordering",                       # child 16: order of the 4 edges that defines the nested levels
    "training_distribution_validation_walks",        # child 17
    "training_distribution_validation_observation",  # child 18 (sparse-observation mask of that validation set)
)
FIRST_SEAM_EXPOSURE_SEED_CHILD = 15


@dataclass(frozen=True)
class SeamExposureCondition:
    """One cell of the seam exposure design, as build_board_walk_datasets needs it.

    ``left_right_seam_crossing_weight`` None = the uniform condition (the unmodified walk generator); a number = the
    fixed weight w of the seam-biased generator. ``hold_out_level`` is an int in 0..FULL_HOLD_OUT_LEVEL or "control".
    """

    seam_share_condition: str
    left_right_seam_crossing_weight: float | None
    hold_out_level: int | str
    base_experiment: str | None = None  # the walks-only experiment whose held-out sets are the starting point

    def __post_init__(self) -> None:
        normalize_hold_out_level(self.hold_out_level)
        is_uniform = self.seam_share_condition == UNIFORM_SEAM_SHARE_CONDITION
        if is_uniform != (self.left_right_seam_crossing_weight is None):
            raise ValueError("The 'uniform' seam share condition has no seam-crossing weight; every other condition needs one.")
        if self.left_right_seam_crossing_weight is not None and not self.left_right_seam_crossing_weight > 0:
            raise ValueError("left_right_seam_crossing_weight must be > 0.")


def normalize_hold_out_level(level: int | str) -> int | str:
    """4 / "4" -> 4; "control" -> "control"; anything else raises."""
    if isinstance(level, str) and level == CONTROL_HOLD_OUT_LEVEL:
        return CONTROL_HOLD_OUT_LEVEL
    try:
        number = int(level)
    except (TypeError, ValueError):
        raise ValueError(f"hold-out level must be an integer 0..{FULL_HOLD_OUT_LEVEL} or 'control', got {level!r}") from None
    if isinstance(level, bool) or not 0 <= number <= FULL_HOLD_OUT_LEVEL or str(level).strip() != str(number):
        raise ValueError(f"hold-out level must be an integer 0..{FULL_HOLD_OUT_LEVEL} or 'control', got {level!r}")
    return number


def derive_seam_exposure_seeds(seed: int) -> dict[str, int]:
    """Children 15..18 of SeedSequence(seed), by name (SEAM_EXPOSURE_SEED_NAMES)."""
    children = np.random.SeedSequence(seed).spawn(FIRST_SEAM_EXPOSURE_SEED_CHILD + len(SEAM_EXPOSURE_SEED_NAMES))
    return {
        name: int(children[FIRST_SEAM_EXPOSURE_SEED_CHILD + index].generate_state(1)[0])
        for index, name in enumerate(SEAM_EXPOSURE_SEED_NAMES)
    }


# --------------------------------------------------------------------------- left-right seam edges

def list_left_right_seam_edges(topology: str, board_size: int) -> list[UndirectedEdge]:
    """Sorted seam-crossing edges (u < v) that are traversed by a left / right move (the glued left-right edge)."""
    validate_topology_and_board_size(topology, board_size)
    seam_edges = set(list_seam_crossing_edges(topology, board_size))
    left_right = set()
    for (source, direction), destination in build_board_move_table(topology, board_size).items():
        if destination is not None and direction in ("left", "right"):
            edge = (min(source, destination), max(source, destination))
            if edge in seam_edges:
                left_right.add(edge)
    return sorted(left_right)


def classify_held_out_edges_by_seam(
    topology: str, board_size: int, held_out_edges: list[UndirectedEdge]
) -> dict[str, list[UndirectedEdge]]:
    """{"left_right_seam", "top_bottom_seam", "non_seam"} -> sorted held-out edges of that kind."""
    seam_edges = set(list_seam_crossing_edges(topology, board_size))
    left_right = set(list_left_right_seam_edges(topology, board_size))
    kinds: dict[str, list[UndirectedEdge]] = {"left_right_seam": [], "top_bottom_seam": [], "non_seam": []}
    for u, v in sorted((min(int(a), int(b)), max(int(a), int(b))) for a, b in held_out_edges):
        kind = "left_right_seam" if (u, v) in left_right else "top_bottom_seam" if (u, v) in seam_edges else "non_seam"
        kinds[kind].append((u, v))
    return kinds


def has_adjacent_partner_flag(edge: UndirectedEdge, board_size: int) -> bool:
    """True for a left-right seam edge whose row r and mirror row N-1-r are vertical neighbours (rows 3 and 4 when
    N = 8): the square reached by the flipped gluing and the one reached by the straight gluing are adjacent. The same
    flag as pre-registration 14's ``adjacent_partner`` (src/analysis/board_distance_supervision_metrics.py)."""
    row = int(edge[0]) // board_size
    return abs(row - (board_size - 1 - row)) == 1


def rows_joined_by_edge(edge: UndirectedEdge, board_size: int) -> list[int]:
    """Sorted rows of the edge's two squares (one row for a straight seam edge, rows r and N-1-r for a flipped one)."""
    return sorted({int(edge[0]) // board_size, int(edge[1]) // board_size})


def _left_right_seam_directed_move_matrix(topology: str, board_size: int) -> np.ndarray:
    """Bool [num_nodes, num_nodes]: True at (u, v) if the move u -> v crosses the left-right seam."""
    num_nodes = board_size * board_size
    matrix = np.zeros((num_nodes, num_nodes), dtype=bool)
    for u, v in list_left_right_seam_edges(topology, board_size):
        matrix[u, v] = matrix[v, u] = True
    return matrix


# --------------------------------------------------------------------------- held-out sets by hold-out level

def select_preregistration_07_held_out_edges(
    topology: str, board_size: int, num_held_out_edges: int, seed: int, seam_edge_fraction: float = 0.5
) -> list[UndirectedEdge]:
    """The held-out set of the walks-only run of this (topology, seed): the pipeline's own selection code and seed
    stream (build_train_and_heldout_edge_test_sets: child 1 of SeedSequence(seed) -> select_held_out_edges)."""
    held_out_seed = _derive_child_seeds(seed, 4)[1]
    return select_held_out_edges(topology, board_size, num_held_out_edges, held_out_seed, seam_edge_fraction)


def _extend_left_right_seam_hold_out(
    topology: str,
    board_size: int,
    base_held_out_edges: list[UndirectedEdge],
    num_edges_to_add: int,
    extension_seed: int,
    max_selection_attempts: int = 200,
) -> list[UndirectedEdge]:
    """``num_edges_to_add`` further left-right seam edges without the adjacent-partner flag, greedily in a seeded random order, each kept only if the
    whole held-out set stays valid (the rule and the restart scheme of select_held_out_edges)."""
    full_adjacency = build_undirected_adjacency_matrix(topology, board_size)
    faces = enumerate_square_faces(full_adjacency)
    edge_to_faces = map_edges_to_faces(faces)
    base = list(base_held_out_edges)
    candidates = [edge for edge in list_left_right_seam_edges(topology, board_size)
                  if edge not in set(base) and not has_adjacent_partner_flag(edge, board_size)]
    rng = np.random.default_rng(extension_seed)
    most_added = 0
    for _attempt in range(max_selection_attempts):
        added: list[UndirectedEdge] = []
        for candidate_index in rng.permutation(len(candidates)):
            if len(added) == num_edges_to_add:
                break
            edge = candidates[candidate_index]
            if _held_out_set_is_valid(base + added + [edge], full_adjacency, edge_to_faces, faces):
                added.append(edge)
        if len(added) == num_edges_to_add:
            return added
        most_added = max(most_added, len(added))
    raise ValueError(
        f"Could not extend the held-out set of {topology} (board_size={board_size}) by {num_edges_to_add} unflagged "
        f"left-right seam edge(s) under the connectivity / completing-face rule after {max_selection_attempts} random greedy "
        f"attempts (best: {most_added}). The rule is not relaxed; report this."
    )


def build_seam_exposure_held_out_set(
    topology: str,
    board_size: int,
    seed: int,
    hold_out_level: int | str,
    num_held_out_edges: int,
    seam_edge_fraction: float = 0.5,
) -> dict:
    """The held-out set of one (topology, seed, hold-out level); see the module docstring.

    Returns a dict: ``held_out_edges`` (sorted, what training excludes and the tests target), the 07 set it derives
    from, the ordered level-4 left-right seam set (flagged edges last), which of its edges are an extension or
    flagged, whether the level-2 set is a mirror pair, the held-out edges by kind, and the left-right seam edges that
    stay in training.
    """
    level = normalize_hold_out_level(hold_out_level)
    base_edges = select_preregistration_07_held_out_edges(topology, board_size, num_held_out_edges, seed, seam_edge_fraction)
    base_by_kind = classify_held_out_edges_by_seam(topology, board_size, base_edges)
    all_left_right = list_left_right_seam_edges(topology, board_size)
    seeds = derive_seam_exposure_seeds(seed)
    result: dict = {
        "hold_out_level": level,
        "base_held_out_edges": list(base_edges),
        "base_held_out_left_right_seam_edges": list(base_by_kind["left_right_seam"]),
    }
    if level == CONTROL_HOLD_OUT_LEVEL:
        held_out_edges = list(base_edges)
        result.update(level_4_left_right_seam_edges_in_level_order=None, left_right_seam_extension_edges=[],
                      level_4_adjacent_partner_flagged_edges=None, level_2_left_right_seam_edges=None,
                      level_2_is_mirror_pair=None)
    else:
        if not all_left_right:
            raise ValueError(f"{topology} has no left-right seam, so it has no hold-out levels (use 'control').")
        base_left_right = list(base_by_kind["left_right_seam"])
        if len(base_left_right) > FULL_HOLD_OUT_LEVEL:
            raise ValueError(
                f"The base held-out set of {topology} seed {seed} has {len(base_left_right)} left-right seam edges, "
                f"more than the level-{FULL_HOLD_OUT_LEVEL} set allows."
            )
        extension = _extend_left_right_seam_hold_out(
            topology, board_size, base_edges, FULL_HOLD_OUT_LEVEL - len(base_left_right),
            seeds["left_right_seam_hold_out_extension"],
        ) if len(base_left_right) < FULL_HOLD_OUT_LEVEL else []
        level_4 = sorted(base_left_right + extension)
        order = np.random.default_rng(seeds["hold_out_level_ordering"]).permutation(FULL_HOLD_OUT_LEVEL)
        randomly_ordered = [level_4[index] for index in order]
        flagged = [edge for edge in randomly_ordered if has_adjacent_partner_flag(edge, board_size)]
        level_4_in_order = [edge for edge in randomly_ordered if edge not in flagged] + flagged  # flagged edges last
        level_2 = level_4_in_order[:2]
        unchanged = base_by_kind["non_seam"] + base_by_kind["top_bottom_seam"]
        held_out_edges = sorted(unchanged + level_4_in_order[:level])
        result.update(
            level_4_left_right_seam_edges_in_level_order=level_4_in_order,
            left_right_seam_extension_edges=sorted(extension),
            level_4_adjacent_partner_flagged_edges=sorted(flagged),
            level_2_left_right_seam_edges=sorted(level_2),
            level_2_is_mirror_pair=rows_joined_by_edge(level_2[0], board_size) == rows_joined_by_edge(level_2[1], board_size),
        )
    full_adjacency = build_undirected_adjacency_matrix(topology, board_size)
    faces = enumerate_square_faces(full_adjacency)
    if not _held_out_set_is_valid(held_out_edges, full_adjacency, map_edges_to_faces(faces), faces):
        raise ValueError(f"The held-out set of {topology} seed {seed} level {level} fails the validity rule: {held_out_edges}")
    by_kind = classify_held_out_edges_by_seam(topology, board_size, held_out_edges)
    held_out_set = set(held_out_edges)
    result.update(
        held_out_edges=held_out_edges,
        held_out_left_right_seam_edges=by_kind["left_right_seam"],
        held_out_top_bottom_seam_edges=by_kind["top_bottom_seam"],
        held_out_non_seam_edges=by_kind["non_seam"],
        trained_left_right_seam_edges=[edge for edge in all_left_right if edge not in held_out_set],
        identical_to_base_held_out_set=held_out_edges == sorted(base_edges),
    )
    return result


# --------------------------------------------------------------------------- seam-biased walks

def _generate_seam_biased_node_paths(
    topology: str,
    board_size: int,
    num_walks: int,
    walk_length_in_moves: int,
    seed: int,
    excluded_directed_edges: frozenset[DirectedEdge],
    left_right_seam_crossing_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(node_paths [num_walks, L+1], direction_indices [num_walks, L]) of seam-biased walks (module docstring)."""
    validate_topology_and_board_size(topology, board_size)
    if walk_length_in_moves < 1:
        raise ValueError("walk_length_in_moves must be >= 1.")
    if not left_right_seam_crossing_weight > 0:
        raise ValueError("left_right_seam_crossing_weight must be > 0.")
    num_allowed_moves, allowed_direction_index, allowed_destination = _build_allowed_move_tables(
        topology, board_size, excluded_directed_edges
    )
    if np.any(num_allowed_moves == 0):
        raise ValueError("Some square has no allowed moves after excluding edges.")
    num_nodes = board_size * board_size
    is_allowed_slot = allowed_destination >= 0
    crosses_seam = _left_right_seam_directed_move_matrix(topology, board_size)
    slot_crosses_seam = is_allowed_slot & crosses_seam[np.arange(num_nodes)[:, None], np.where(is_allowed_slot, allowed_destination, 0)]
    slot_weight = np.where(slot_crosses_seam, float(left_right_seam_crossing_weight), 1.0) * is_allowed_slot

    rng = np.random.default_rng(seed)
    node_paths = np.empty((num_walks, walk_length_in_moves + 1), dtype=np.int64)
    direction_indices = np.empty((num_walks, walk_length_in_moves), dtype=np.int64)
    node_paths[:, 0] = rng.integers(0, num_nodes, size=num_walks)  # the same first draw as the uniform generator
    rows = np.arange(num_walks)
    for step in range(walk_length_in_moves):
        current_nodes = node_paths[:, step]
        weights = slot_weight[current_nodes]  # a copy (fancy indexing)
        if step > 0:  # a move back to the square just left always has weight 1, seam crossing or not
            reverses_previous_move = allowed_destination[current_nodes] == node_paths[:, step - 1][:, None]
            weights[reverses_previous_move] = 1.0
        chosen_slot = _sample_index_per_row(weights, rng)
        direction_indices[:, step] = allowed_direction_index[current_nodes, chosen_slot]
        node_paths[:, step + 1] = allowed_destination[current_nodes, chosen_slot]
        assert np.all(node_paths[rows, step + 1] >= 0), "sampled a move that is not allowed"
    return node_paths, direction_indices


def generate_seam_biased_random_walk_sequences(
    topology: str,
    board_size: int,
    num_walks: int,
    walk_length_in_moves: int,
    seed: int,
    square_labels: np.ndarray,
    excluded_directed_edges: frozenset[DirectedEdge] = frozenset(),
    left_right_seam_crossing_weight: float = 1.0,
) -> np.ndarray:
    """Seam-biased random walks as int64 tokens [num_walks, 2L+2]; the arguments of generate_random_walk_sequences plus
    the weight w of a left-right seam crossing that does not reverse the previous move (module docstring).

    With w = 1 every allowed move has weight 1, i.e. the walk is a uniform random walk in distribution (the uniform
    cells do not call this function: they use generate_random_walk_sequences itself, whose random draws differ).
    """
    _validate_square_labels(square_labels, board_size)
    node_paths, direction_indices = _generate_seam_biased_node_paths(
        topology, board_size, num_walks, walk_length_in_moves, seed, excluded_directed_edges, left_right_seam_crossing_weight
    )
    return _encode_walks_as_token_sequences(node_paths, direction_indices, square_labels, build_board_vocabulary(board_size))


def summarize_left_right_seam_statistics_of_node_paths(node_paths: np.ndarray, topology: str, board_size: int) -> dict:
    """Seam statistics of walks given as node paths [num_walks, L+1] (JSON-serializable).

    left_right_seam_share                      moves that cross the left-right seam / all moves
    reversal_share_of_left_right_seam_crossings  seam crossings that exactly reverse the previous move (back over the
                                                same seam edge) / all seam crossings (a walk's first move has no
                                                previous move and counts in the denominator only)
    edge_column_visit_share                    visits (all L+1 squares of every walk) to the two edge columns / all
                                               visits; 2 / board_size for a walk that visits every square equally
    visit_share_by_node_index                  visits to each square / all visits (node index = row * N + col)
    left_right_seam_edge_traversal_counts      {"u-v": number of moves over that edge, either direction}
    edge_traversal_counts                      the same for EVERY undirected edge (u < v) that is walked at least once
    """
    node_paths = np.asarray(node_paths)
    crosses_seam = _left_right_seam_directed_move_matrix(topology, board_size)
    sources, destinations = node_paths[:, :-1], node_paths[:, 1:]
    is_crossing = crosses_seam[sources, destinations]
    num_crossings = int(is_crossing.sum())
    is_reversal = is_crossing[:, 1:] & (node_paths[:, 2:] == node_paths[:, :-2])
    visit_counts = np.bincount(node_paths.ravel(), minlength=board_size * board_size)
    columns = np.arange(board_size * board_size) % board_size
    in_edge_column = (columns == 0) | (columns == board_size - 1)
    low, high = np.minimum(sources, destinations)[is_crossing], np.maximum(sources, destinations)[is_crossing]
    traversal_counts = {}
    for u, v in list_left_right_seam_edges(topology, board_size):
        traversal_counts[f"{u}-{v}"] = int(((low == u) & (high == v)).sum())
    all_low, all_high = np.minimum(sources, destinations).ravel(), np.maximum(sources, destinations).ravel()
    num_nodes = board_size * board_size
    codes, code_counts = np.unique(all_low * num_nodes + all_high, return_counts=True)
    edge_traversal_counts = {f"{int(code // num_nodes)}-{int(code % num_nodes)}": int(count) for code, count in zip(codes, code_counts)}
    edge_column_share = float(visit_counts[in_edge_column].sum() / visit_counts.sum())
    return {
        "num_moves": int(is_crossing.size),
        "num_left_right_seam_crossings": num_crossings,
        "left_right_seam_share": float(num_crossings / is_crossing.size),
        "num_left_right_seam_crossings_reversing_previous_move": int(is_reversal.sum()),
        "reversal_share_of_left_right_seam_crossings": float(is_reversal.sum() / num_crossings) if num_crossings else None,
        "edge_column_visit_share": edge_column_share,
        "edge_column_mean_visit_share_per_square": edge_column_share / int(in_edge_column.sum()),
        "uniform_visit_share_per_square": 1.0 / (board_size * board_size),
        "visit_share_by_node_index": (visit_counts / visit_counts.sum()).tolist(),
        "left_right_seam_edge_traversal_counts": traversal_counts,
        "edge_traversal_counts": edge_traversal_counts,
    }


def summarize_left_right_seam_statistics_of_dense_walks(
    dense_sequences: np.ndarray, square_labels: np.ndarray, topology: str, board_size: int
) -> dict:
    """summarize_left_right_seam_statistics_of_node_paths for dense token sequences [BOS, s_0, d_1, s_1, ...]."""
    node_paths = invert_square_labels(square_labels)[np.asarray(dense_sequences)[:, 1::2]]
    return summarize_left_right_seam_statistics_of_node_paths(node_paths, topology, board_size)


def summarize_traversals_per_trained_edge(
    edge_traversal_counts: dict[str, int], topology: str, board_size: int, held_out_edges: list[UndirectedEdge]
) -> dict:
    """Mean and minimum number of training moves per TRAINED edge, by kind of edge (JSON-serializable).

    {"left_right_seam" | "top_bottom_seam" | "interior": {"num_edges", "mean", "min"}}; "interior" = non-seam edges.
    A kind with no trained edge has mean and min None.
    """
    held_out = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in held_out_edges}
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    trained = [(int(u), int(v)) for u, v in np.argwhere(np.triu(adjacency, k=1)) if (int(u), int(v)) not in held_out]
    by_kind = classify_held_out_edges_by_seam(topology, board_size, trained)  # classifies any edge list by kind
    summary = {}
    for kind, name in (("left_right_seam", "left_right_seam"), ("top_bottom_seam", "top_bottom_seam"), ("non_seam", "interior")):
        counts = [int(edge_traversal_counts.get(f"{u}-{v}", 0)) for u, v in by_kind[kind]]
        summary[name] = {"num_edges": len(counts), "mean": float(np.mean(counts)) if counts else None,
                         "min": int(min(counts)) if counts else None}
    return summary
