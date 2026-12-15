"""Random-walk token sequences on glued boards, with held-out-edge generalization splits.

Vocabulary layout (V = board_size ** 2 squares)
-----------------------------------------------
    node tokens       0 .. V-1        (token id = square_labels[node_index], a random permutation)
    direction tokens  V .. V+3        (V + DIRECTIONS.index(direction): up, down, left, right)
    BOS token         V + 4
    vocab_size        V + 5

Sequence format for a walk of L moves (length 2L + 2):
    [BOS, node_0, dir_1, node_1, dir_2, node_2, ..., dir_L, node_L]
The model is trained to predict each node token from the prefix before it.

Splits
------
Held-out edges are undirected: both directed moves (u -> v and v -> u) are removed
from training. Training walks are uniform random walks on the remaining graph.
Test walks are walks on the FULL graph conditioned on (a) every move except the last
avoiding held-out edges and (b) the last move being a specific held-out directed
edge; they are sampled exactly via backward messages, with an equal number of walks
per held-out directed edge. Note the test prefix uses full-graph step probabilities
(1 / full degree), so at nodes touching a held-out edge it differs slightly from the
training-walk distribution (1 / training degree).

All randomness uses np.random.default_rng and is deterministic given the seed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from src.data.board_topologies import (
    DIRECTIONS,
    UndirectedEdge,
    build_board_move_table,
    build_undirected_adjacency_matrix,
    enumerate_square_faces,
    face_undirected_edges,
    is_graph_connected,
    list_seam_crossing_edges,
    list_undirected_edges,
    map_edges_to_faces,
    node_index_to_square,
    validate_topology_and_board_size,
)

DirectedEdge = tuple[int, int]  # (source_node_index, destination_node_index)


@dataclass(frozen=True)
class BoardVocabulary:
    """Token id layout for one board size (see module docstring)."""

    board_size: int
    num_node_tokens: int
    direction_token_ids: dict[str, int]
    bos_token_id: int
    vocab_size: int


def build_board_vocabulary(board_size: int) -> BoardVocabulary:
    """Node tokens 0..V-1, direction tokens V..V+3, BOS = V+4."""
    num_node_tokens = board_size * board_size
    direction_token_ids = {direction: num_node_tokens + index for index, direction in enumerate(DIRECTIONS)}
    bos_token_id = num_node_tokens + len(DIRECTIONS)
    return BoardVocabulary(
        board_size=board_size,
        num_node_tokens=num_node_tokens,
        direction_token_ids=direction_token_ids,
        bos_token_id=bos_token_id,
        vocab_size=bos_token_id + 1,
    )


def assign_random_square_labels(board_size: int, seed: int) -> np.ndarray:
    """Seeded random permutation: square_labels[node_index] = node token id."""
    return np.random.default_rng(seed).permutation(board_size * board_size).astype(np.int64)


def invert_square_labels(square_labels: np.ndarray) -> np.ndarray:
    """node_index_of_token[token_id] = node_index (inverse of the label permutation)."""
    node_index_of_token = np.empty_like(square_labels)
    node_index_of_token[square_labels] = np.arange(square_labels.size)
    return node_index_of_token


def _validate_square_labels(square_labels: np.ndarray, board_size: int) -> None:
    num_nodes = board_size * board_size
    if square_labels.shape != (num_nodes,) or not np.array_equal(np.sort(square_labels), np.arange(num_nodes)):
        raise ValueError(f"square_labels must be a permutation of 0..{num_nodes - 1}.")


def held_out_edges_to_directed_edges(held_out_edges: list[UndirectedEdge]) -> frozenset[DirectedEdge]:
    """Both directed versions (u, v) and (v, u) of every held-out undirected edge."""
    return frozenset((u, v) for edge in held_out_edges for u, v in (edge, edge[::-1]))


def _build_direction_index_between_nodes(topology: str, board_size: int) -> np.ndarray:
    """direction_index[u, v] = DIRECTIONS index of the move u -> v, or -1 if not adjacent."""
    num_nodes = board_size * board_size
    direction_index = np.full((num_nodes, num_nodes), -1, dtype=np.int64)
    for (source, direction), destination in build_board_move_table(topology, board_size).items():
        if destination is not None:
            direction_index[source, destination] = DIRECTIONS.index(direction)
    return direction_index


def held_out_edge_has_completing_face(
    edge: UndirectedEdge, held_out_edges: set[UndirectedEdge], edge_to_faces: dict, faces: list
) -> bool:
    """True if some 4-cycle face through ``edge`` has its other three edges all un-held-out."""
    for face_index in edge_to_faces.get(edge, []):
        other_edges = [other for other in face_undirected_edges(faces[face_index]) if other != edge]
        if not any(other in held_out_edges for other in other_edges):
            return True
    return False


def _held_out_set_is_valid(
    held_out_edges: list[UndirectedEdge], full_adjacency: np.ndarray, edge_to_faces: dict, faces: list
) -> bool:
    remaining_adjacency = full_adjacency.copy()
    for u, v in held_out_edges:
        remaining_adjacency[u, v] = remaining_adjacency[v, u] = False
    if not is_graph_connected(remaining_adjacency):
        return False
    held_out_set = set(held_out_edges)
    return all(held_out_edge_has_completing_face(edge, held_out_set, edge_to_faces, faces) for edge in held_out_edges)


def compute_num_seam_edges_to_hold_out(topology: str, board_size: int, num_held_out_edges: int, seam_edge_fraction: float) -> int:
    """round_half_up(seam_edge_fraction * num_held_out_edges), or 0 if the topology has no seams."""
    if not list_seam_crossing_edges(topology, board_size):
        return 0
    return int(np.floor(seam_edge_fraction * num_held_out_edges + 0.5))


def select_held_out_edges(
    topology: str,
    board_size: int,
    num_held_out_edges: int,
    seed: int,
    seam_edge_fraction: float = 0.5,
    max_selection_attempts: int = 200,
) -> list[UndirectedEdge]:
    """Choose undirected edges (u < v) to remove from training.

    Exactly ``compute_num_seam_edges_to_hold_out(...)`` of them are seam-crossing
    edges (0 for flat_grid); the rest are non-seam edges. Edges are added greedily in
    a seeded random order (seam edges first), keeping a candidate only if (1) the
    remaining graph stays connected and (2) every held-out edge still lies on a 4-cycle
    face whose other three edges are not held out. The greedy pass is restarted with a
    fresh random order up to ``max_selection_attempts`` times; raises ValueError if the
    request still can't be met.
    """
    validate_topology_and_board_size(topology, board_size)
    if not 0.0 <= seam_edge_fraction <= 1.0:
        raise ValueError("seam_edge_fraction must be in [0, 1].")
    full_adjacency = build_undirected_adjacency_matrix(topology, board_size)
    faces = enumerate_square_faces(full_adjacency)
    edge_to_faces = map_edges_to_faces(faces)
    seam_edges = list_seam_crossing_edges(topology, board_size)
    seam_edge_set = set(seam_edges)
    non_seam_edges = [edge for edge in list_undirected_edges(topology, board_size) if edge not in seam_edge_set]

    num_seam_target = compute_num_seam_edges_to_hold_out(topology, board_size, num_held_out_edges, seam_edge_fraction)
    num_non_seam_target = num_held_out_edges - num_seam_target
    if num_seam_target > len(seam_edges) or num_non_seam_target > len(non_seam_edges):
        raise ValueError(f"Not enough seam / non-seam edges in {topology} for this request.")
    rng = np.random.default_rng(seed)

    best_counts = (0, 0)
    for _attempt in range(max_selection_attempts):
        held_out_edges: list[UndirectedEdge] = []
        counts_added = []
        for candidate_edges, target_count in ((seam_edges, num_seam_target), (non_seam_edges, num_non_seam_target)):
            num_added = 0
            for candidate_index in rng.permutation(len(candidate_edges)):
                if num_added == target_count:
                    break
                edge = candidate_edges[candidate_index]
                if _held_out_set_is_valid(held_out_edges + [edge], full_adjacency, edge_to_faces, faces):
                    held_out_edges.append(edge)
                    num_added += 1
            counts_added.append(num_added)
            if num_added < target_count:
                break
        if counts_added == [num_seam_target, num_non_seam_target]:
            return sorted(held_out_edges)
        best_counts = max(best_counts, tuple(counts_added + [0])[:2])
    raise ValueError(
        f"Could not hold out {num_seam_target} seam-crossing + {num_non_seam_target} non-seam edges for "
        f"{topology} (board_size={board_size}) under the connectivity / completing-face constraints after "
        f"{max_selection_attempts} random greedy attempts (best: {best_counts[0]} seam, {best_counts[1]} non-seam). "
        "Note: seam faces each contain two consecutive seam edges, so a held-out seam edge needs a neighbouring "
        "seam edge kept in training (cylinder / mobius allow at most ~5 of 8 seam edges at board_size=8)."
    )


def _build_allowed_move_tables(
    topology: str, board_size: int, excluded_directed_edges: frozenset[DirectedEdge]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per node: number of allowed moves, and their direction indices / destinations (padded with -1)."""
    num_nodes = board_size * board_size
    move_table = build_board_move_table(topology, board_size)
    num_allowed_moves = np.zeros(num_nodes, dtype=np.int64)
    allowed_direction_index = np.full((num_nodes, len(DIRECTIONS)), -1, dtype=np.int64)
    allowed_destination = np.full((num_nodes, len(DIRECTIONS)), -1, dtype=np.int64)
    for node in range(num_nodes):
        for direction_index, direction in enumerate(DIRECTIONS):
            destination = move_table[(node, direction)]
            if destination is None or (node, destination) in excluded_directed_edges:
                continue
            slot = num_allowed_moves[node]
            allowed_direction_index[node, slot] = direction_index
            allowed_destination[node, slot] = destination
            num_allowed_moves[node] += 1
    return num_allowed_moves, allowed_direction_index, allowed_destination


def _encode_walks_as_token_sequences(
    node_paths: np.ndarray, direction_indices: np.ndarray, square_labels: np.ndarray, vocabulary: BoardVocabulary
) -> np.ndarray:
    """(num_walks, L+1) node paths + (num_walks, L) direction indices -> (num_walks, 2L+2) tokens."""
    num_walks, num_moves = direction_indices.shape
    sequences = np.empty((num_walks, 2 * num_moves + 2), dtype=np.int64)
    sequences[:, 0] = vocabulary.bos_token_id
    sequences[:, 1::2] = square_labels[node_paths]
    sequences[:, 2::2] = vocabulary.num_node_tokens + direction_indices
    return sequences


def generate_random_walk_sequences(
    topology: str,
    board_size: int,
    num_walks: int,
    walk_length_in_moves: int,
    seed: int,
    square_labels: np.ndarray,
    excluded_directed_edges: frozenset[DirectedEdge] = frozenset(),
) -> np.ndarray:
    """Uniform random walks (uniform start square, uniform over allowed moves at each step).

    Never attempts wall moves and never traverses a directed edge in
    ``excluded_directed_edges``. Returns int64 tokens of shape (num_walks, 2L+2).
    """
    validate_topology_and_board_size(topology, board_size)
    _validate_square_labels(square_labels, board_size)
    if walk_length_in_moves < 1:
        raise ValueError("walk_length_in_moves must be >= 1.")
    num_allowed_moves, allowed_direction_index, allowed_destination = _build_allowed_move_tables(
        topology, board_size, excluded_directed_edges
    )
    if np.any(num_allowed_moves == 0):
        raise ValueError("Some square has no allowed moves after excluding edges.")

    rng = np.random.default_rng(seed)
    node_paths = np.empty((num_walks, walk_length_in_moves + 1), dtype=np.int64)
    direction_indices = np.empty((num_walks, walk_length_in_moves), dtype=np.int64)
    node_paths[:, 0] = rng.integers(0, board_size * board_size, size=num_walks)
    for step in range(walk_length_in_moves):
        current_nodes = node_paths[:, step]
        chosen_slot = rng.integers(0, num_allowed_moves[current_nodes])
        direction_indices[:, step] = allowed_direction_index[current_nodes, chosen_slot]
        node_paths[:, step + 1] = allowed_destination[current_nodes, chosen_slot]
    return _encode_walks_as_token_sequences(
        node_paths, direction_indices, square_labels, build_board_vocabulary(board_size)
    )


def _sample_index_per_row(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample one column per row with probability proportional to that row's nonnegative weights."""
    cumulative_weights = np.cumsum(weights, axis=1)
    thresholds = rng.random(weights.shape[0]) * cumulative_weights[:, -1]
    sampled = (cumulative_weights <= thresholds[:, None]).sum(axis=1)
    last_positive_column = weights.shape[1] - 1 - np.argmax(weights[:, ::-1] > 0, axis=1)
    return np.minimum(sampled, last_positive_column)  # guards the u * total == total float edge case


def generate_held_out_edge_test_sequences(
    topology: str,
    board_size: int,
    held_out_edges: list[UndirectedEdge],
    num_walks_per_held_out_directed_edge: int,
    walk_length_in_moves: int,
    seed: int,
    square_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Test walks whose final move is a held-out directed edge and earlier moves avoid all held-out edges.

    Each walk is a full-graph random walk (uniform start, 1/degree steps) conditioned
    on that event, sampled exactly with backward reachability messages. Returns
    (sequences of shape (M, 2L+2), target_directed_edges of shape (M, 2)) where
    M = 2 * len(held_out_edges) * num_walks_per_held_out_directed_edge, ordered by
    sorted held-out edge, then (u -> v, v -> u), then walk.
    """
    validate_topology_and_board_size(topology, board_size)
    _validate_square_labels(square_labels, board_size)
    if walk_length_in_moves < 1:
        raise ValueError("walk_length_in_moves must be >= 1.")
    num_nodes = board_size * board_size
    full_adjacency = build_undirected_adjacency_matrix(topology, board_size)
    for u, v in held_out_edges:
        if not full_adjacency[u, v]:
            raise ValueError(f"Held-out edge {(u, v)} is not an edge of the {topology} board.")
    training_adjacency = full_adjacency.copy()
    for u, v in held_out_edges_to_directed_edges(held_out_edges):
        training_adjacency[u, v] = False
    full_step_probabilities = full_adjacency / full_adjacency.sum(axis=1, keepdims=True)
    prefix_step_weights = full_step_probabilities * training_adjacency  # substochastic: held-out moves removed
    direction_index_between = _build_direction_index_between_nodes(topology, board_size)

    rng = np.random.default_rng(seed)
    num_prefix_moves = walk_length_in_moves - 1
    target_directed_edges = [directed for u, v in sorted(held_out_edges) for directed in ((u, v), (v, u))]
    node_path_blocks = []
    for source, destination in target_directed_edges:
        # reach_weight[t, x] is proportional to P(prefix walk at x after t moves ends at source after num_prefix_moves).
        reach_weight = np.zeros((num_prefix_moves + 1, num_nodes))
        reach_weight[num_prefix_moves, source] = 1.0
        for step in range(num_prefix_moves - 1, -1, -1):
            reach_weight[step] = prefix_step_weights @ reach_weight[step + 1]
            reach_weight[step] /= reach_weight[step].max()
        node_paths = np.empty((num_walks_per_held_out_directed_edge, walk_length_in_moves + 1), dtype=np.int64)
        node_paths[:, 0] = _sample_index_per_row(
            np.broadcast_to(reach_weight[0], (num_walks_per_held_out_directed_edge, num_nodes)), rng
        )
        for step in range(num_prefix_moves):
            node_paths[:, step + 1] = _sample_index_per_row(
                prefix_step_weights[node_paths[:, step]] * reach_weight[step + 1], rng
            )
        node_paths[:, -1] = destination
        node_path_blocks.append(node_paths)

    if node_path_blocks:
        all_node_paths = np.concatenate(node_path_blocks, axis=0)
    else:
        all_node_paths = np.empty((0, walk_length_in_moves + 1), dtype=np.int64)
    direction_indices = direction_index_between[all_node_paths[:, :-1], all_node_paths[:, 1:]]
    assert np.all(direction_indices >= 0), "test walk contains a non-adjacent step"
    sequences = _encode_walks_as_token_sequences(
        all_node_paths, direction_indices, square_labels, build_board_vocabulary(board_size)
    )
    targets = np.repeat(
        np.array(target_directed_edges, dtype=np.int64).reshape(-1, 2), num_walks_per_held_out_directed_edge, axis=0
    )
    return sequences, targets


def decode_walk_transitions(sequence: np.ndarray, square_labels: np.ndarray) -> list[tuple[int, str, int]]:
    """Parse [BOS, node, dir, node, ...] into (source_node_index, direction, destination_node_index) triples."""
    num_nodes = square_labels.size
    vocabulary = build_board_vocabulary(int(round(np.sqrt(num_nodes))))
    tokens = np.asarray(sequence)
    if tokens.size < 2 or tokens.size % 2 != 0 or tokens[0] != vocabulary.bos_token_id:
        raise ValueError("Sequence must be [BOS, node, (dir, node)*].")
    node_tokens, direction_tokens = tokens[1::2], tokens[2::2]
    if np.any((node_tokens < 0) | (node_tokens >= num_nodes)):
        raise ValueError("Expected node tokens at odd positions.")
    if np.any((direction_tokens < num_nodes) | (direction_tokens >= num_nodes + len(DIRECTIONS))):
        raise ValueError("Expected direction tokens at even positions after BOS.")
    node_indices = invert_square_labels(square_labels)[node_tokens]
    return [
        (int(node_indices[i]), DIRECTIONS[int(direction_tokens[i]) - num_nodes], int(node_indices[i + 1]))
        for i in range(direction_tokens.size)
    ]


def _derive_child_seeds(seed: int, num_children: int) -> list[int]:
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(num_children)]


def build_train_and_heldout_edge_test_sets(
    topology: str,
    board_size: int,
    num_train_walks: int,
    walk_length_in_moves: int,
    num_held_out_edges: int,
    num_test_walks_per_held_out_directed_edge: int,
    seed: int,
    seam_edge_fraction: float = 0.5,
    square_label_seed: int | None = None,
    held_out_edges_override: list[UndirectedEdge] | None = None,
    train_walk_generator: Callable[..., np.ndarray] | None = None,
) -> dict:
    """Training walks that never traverse held-out edges + test walks ending on a held-out edge.

    Returns a dict with numpy arrays ``train_sequences``, ``test_sequences``,
    ``test_target_directed_edges`` (source, destination node indices),
    ``test_target_is_seam_crossing``, ``square_labels``, and a JSON-serializable
    ``metadata`` dict. Sub-seeds for labels / edge selection / train / test are
    derived from ``seed``; ``square_label_seed`` overrides the label seed so the
    label permutation can be varied independently of the split.

    Seam exposure experiment only (src/data/board_seam_exposure_walks.py); both default to None, which is the
    computation of pre-registrations 02, 07 and 14, unchanged:
    ``held_out_edges_override`` replaces the selected held-out set (the caller is responsible for its validity; the
    metadata's ``num_held_out_edges`` is then its length); ``train_walk_generator`` replaces
    generate_random_walk_sequences for the TRAINING walks only (same arguments, same training-walk seed). The test
    walks are always generated by generate_held_out_edge_test_sequences.
    """
    derived_label_seed, held_out_seed, train_seed, test_seed = _derive_child_seeds(seed, 4)
    label_seed = derived_label_seed if square_label_seed is None else square_label_seed
    square_labels = assign_random_square_labels(board_size, label_seed)
    if held_out_edges_override is None:
        held_out_edges = select_held_out_edges(topology, board_size, num_held_out_edges, held_out_seed, seam_edge_fraction)
    else:
        held_out_edges = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in held_out_edges_override)
        num_held_out_edges = len(held_out_edges)
    held_out_directed_edges = held_out_edges_to_directed_edges(held_out_edges)

    train_sequences = (generate_random_walk_sequences if train_walk_generator is None else train_walk_generator)(
        topology, board_size, num_train_walks, walk_length_in_moves, train_seed, square_labels, held_out_directed_edges
    )
    test_sequences, test_target_directed_edges = generate_held_out_edge_test_sequences(
        topology,
        board_size,
        held_out_edges,
        num_test_walks_per_held_out_directed_edge,
        walk_length_in_moves,
        test_seed,
        square_labels,
    )

    seam_edge_set = set(list_seam_crossing_edges(topology, board_size))
    test_target_is_seam_crossing = np.array(
        [tuple(sorted(map(int, edge))) in seam_edge_set for edge in test_target_directed_edges], dtype=bool
    )
    direction_index_between = _build_direction_index_between_nodes(topology, board_size)
    held_out_directed_edge_records = [
        {
            "source_node_index": source,
            "destination_node_index": destination,
            "source_square": list(node_index_to_square(source, board_size)),
            "destination_square": list(node_index_to_square(destination, board_size)),
            "direction": DIRECTIONS[int(direction_index_between[source, destination])],
            "is_seam_crossing": tuple(sorted((source, destination))) in seam_edge_set,
        }
        for u, v in held_out_edges
        for source, destination in ((u, v), (v, u))
    ]
    metadata = {
        "topology": topology,
        "board_size": board_size,
        "seed": seed,
        "square_label_seed": int(label_seed),
        "held_out_edge_selection_seed": held_out_seed,
        "train_walk_seed": train_seed,
        "test_walk_seed": test_seed,
        "num_train_walks": num_train_walks,
        "walk_length_in_moves": walk_length_in_moves,
        "sequence_length": 2 * walk_length_in_moves + 2,
        "num_held_out_edges": num_held_out_edges,
        "seam_edge_fraction": seam_edge_fraction,
        "num_held_out_seam_crossing_edges": sum(edge in seam_edge_set for edge in held_out_edges),
        "num_test_walks_per_held_out_directed_edge": num_test_walks_per_held_out_directed_edge,
        "held_out_undirected_edges": [list(edge) for edge in held_out_edges],
        "held_out_directed_edges": held_out_directed_edge_records,
        "square_labels": square_labels.tolist(),
        "vocabulary": asdict(build_board_vocabulary(board_size)),
        "sequence_format": "[BOS, node_0, dir_1, node_1, ..., dir_L, node_L]",
    }
    return {
        "train_sequences": train_sequences,
        "test_sequences": test_sequences,
        "test_target_directed_edges": test_target_directed_edges,
        "test_target_is_seam_crossing": test_target_is_seam_crossing,
        "square_labels": square_labels,
        "metadata": metadata,
    }


# --------------------------------------------------------------------------- sparse-observation format (pre-registration 07 DRAFT)
#
# The same random walks, but each INTERMEDIATE square token s_1 .. s_{L-1} is shown only with probability p
# (independently per square); the start square s_0 and the final square s_L are always shown. Hidden squares are
# deleted, so runs of consecutive direction tokens appear:
#     dense (p = 1):  [BOS, s0, d1, s1, d2, s2, d3, s3, ...]
#     sparse:         [BOS, s0, d1, d2, s2, d3, ...]          (s1 hidden, s2 shown, s3 hidden, ...)
# Each shown square after a direction token is then predicted from the last shown square plus all directions since,
# so the model has to compose moves (path integration); a (square, direction) -> square lookup is not enough.
#
# Sequences are right-padded to the dense length 2L + 2 with SPARSE_OBSERVATION_PADDING_TOKEN = the BOS token id.
# Padding comes after the final square, so under causal attention it is invisible to every scored position; it is
# never a loss target (padding positions are not "direction -> square" positions) and never a node token, so the
# existing destination-node loss mask and node-representation extraction ignore it without change. Using BOS (instead
# of a new PAD id) keeps the 69-token vocabulary of pre-registration 02.
#
# The node paths are generated by the dense generators above (same seeds -> same walks as the dense format); only
# the observation mask is new. That keeps train / test walks paired with the dense experiment for the same seed.

SEQUENCE_FORMAT_CHOICES: tuple[str, ...] = ("dense", "sparse_observation")


def sample_square_observation_mask(
    num_walks: int, walk_length_in_moves: int, observation_probability: float, seed: int
) -> np.ndarray:
    """Bool [num_walks, L + 1]: True where square s_i is shown. s_0 and s_L always; s_1..s_{L-1} ~ Bernoulli(p)."""
    if not 0.0 < observation_probability <= 1.0:
        raise ValueError("observation_probability must be in (0, 1].")
    if walk_length_in_moves < 1:
        raise ValueError("walk_length_in_moves must be >= 1.")
    shown = np.ones((num_walks, walk_length_in_moves + 1), dtype=bool)
    if walk_length_in_moves > 1:
        shown[:, 1:-1] = np.random.default_rng(seed).random((num_walks, walk_length_in_moves - 1)) < observation_probability
    return shown


def convert_dense_walks_to_sparse_observation(
    dense_sequences: np.ndarray, square_shown: np.ndarray, vocabulary: BoardVocabulary
) -> tuple[np.ndarray, np.ndarray]:
    """Delete hidden square tokens from dense walks and right-pad with the BOS id.

    ``dense_sequences`` [N, 2L+2] are [BOS, s0, d1, s1, ..., dL, sL]; ``square_shown`` [N, L+1] marks shown squares.
    Returns (sparse_sequences [N, 2L+2], current_square_tokens [N, 2L+2]). ``current_square_tokens[n, t]`` is the
    token of the square the walk is on after token t (for a direction token: the destination of that move, shown or
    not; for a square token: that square), and -1 at BOS and padding. It is the ground truth for "where am I"
    representations at direction positions.
    """
    dense_sequences = np.asarray(dense_sequences, dtype=np.int64)
    num_walks, sequence_length = dense_sequences.shape
    num_moves = (sequence_length - 2) // 2
    if sequence_length != 2 * num_moves + 2 or square_shown.shape != (num_walks, num_moves + 1):
        raise ValueError("dense_sequences must be [N, 2L+2] and square_shown [N, L+1].")
    if not (square_shown[:, 0].all() and square_shown[:, -1].all()):
        raise ValueError("The start and final squares must be shown.")
    keep = np.ones((num_walks, sequence_length), dtype=bool)
    keep[:, 1::2] = square_shown
    current_square = np.full((num_walks, sequence_length), -1, dtype=np.int64)
    current_square[:, 1::2] = dense_sequences[:, 1::2]
    current_square[:, 2::2] = dense_sequences[:, 3::2]  # direction i -> destination square s_i
    order = np.argsort(~keep, axis=1, kind="stable")  # kept tokens first, in their original order
    sparse = np.take_along_axis(dense_sequences, order, axis=1)
    current_square = np.take_along_axis(current_square, order, axis=1)
    is_padding = np.arange(sequence_length)[None, :] >= keep.sum(axis=1, keepdims=True)
    sparse[is_padding] = vocabulary.bos_token_id
    current_square[is_padding] = -1
    return sparse, current_square


def final_square_positions(sequences: np.ndarray, vocabulary: BoardVocabulary) -> np.ndarray:
    """Index of the last real token (the final square) in each dense or right-padded sparse sequence."""
    return (np.asarray(sequences) != vocabulary.bos_token_id).sum(axis=1)  # BOS at 0 and as padding; others real


def count_consecutive_direction_tokens(sequences: np.ndarray, vocabulary: BoardVocabulary) -> np.ndarray:
    """int [N, T]: number of consecutive direction tokens ending at position t (0 where token t is not a direction).

    At a direction position t whose next token is a shown square, this is the number of moves the model must
    compose since the last shown square (1 = an ordinary single move, as in the dense format).
    """
    tokens = np.asarray(sequences)
    is_direction = (tokens >= vocabulary.num_node_tokens) & (tokens < vocabulary.num_node_tokens + len(DIRECTIONS))
    counts = np.zeros(tokens.shape, dtype=np.int64)
    running = np.zeros(tokens.shape[0], dtype=np.int64)
    for position in range(tokens.shape[1]):
        running = np.where(is_direction[:, position], running + 1, 0)
        counts[:, position] = running
    return counts


def generate_mid_path_held_out_edge_test_sequences(
    topology: str,
    board_size: int,
    held_out_edges: list[UndirectedEdge],
    num_walks_per_held_out_directed_edge: int,
    walk_length_in_moves: int,
    num_moves_after_held_out_move: int,
    seed: int,
    square_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense test walks that cross a held-out edge at move L - m and then make m more training-graph moves.

    The first L - m moves are exactly a generate_held_out_edge_test_sequences walk of length L - m (prefix avoids
    held-out edges, last move = the target held-out directed edge); m >= 1 further moves are a uniform random walk on
    the training graph (never a held-out edge). For the sparse format the caller hides squares s_{L-m}..s_{L-1}, so
    the scored final square s_L can only be reached by composing a run of moves that includes the held-out move.
    Returns (dense sequences [M, 2L+2], target directed edges [M, 2]) in the same order as the final-move test.
    """
    if num_moves_after_held_out_move < 1 or num_moves_after_held_out_move >= walk_length_in_moves:
        raise ValueError("Need 1 <= num_moves_after_held_out_move < walk_length_in_moves.")
    prefix_seed, suffix_seed = _derive_child_seeds(seed, 2)
    prefix_sequences, targets = generate_held_out_edge_test_sequences(
        topology, board_size, held_out_edges, num_walks_per_held_out_directed_edge,
        walk_length_in_moves - num_moves_after_held_out_move, prefix_seed, square_labels,
    )
    num_walks = prefix_sequences.shape[0]
    vocabulary = build_board_vocabulary(board_size)
    num_allowed_moves, allowed_direction_index, allowed_destination = _build_allowed_move_tables(
        topology, board_size, held_out_edges_to_directed_edges(held_out_edges)
    )
    rng = np.random.default_rng(suffix_seed)
    node_paths = np.empty((num_walks, num_moves_after_held_out_move + 1), dtype=np.int64)
    direction_indices = np.empty((num_walks, num_moves_after_held_out_move), dtype=np.int64)
    node_paths[:, 0] = invert_square_labels(square_labels)[prefix_sequences[:, -1]]
    for step in range(num_moves_after_held_out_move):
        current_nodes = node_paths[:, step]
        chosen_slot = rng.integers(0, num_allowed_moves[current_nodes])
        direction_indices[:, step] = allowed_direction_index[current_nodes, chosen_slot]
        node_paths[:, step + 1] = allowed_destination[current_nodes, chosen_slot]
    suffix_tokens = np.empty((num_walks, 2 * num_moves_after_held_out_move), dtype=np.int64)
    suffix_tokens[:, 0::2] = vocabulary.num_node_tokens + direction_indices
    suffix_tokens[:, 1::2] = square_labels[node_paths[:, 1:]]
    return np.concatenate([prefix_sequences, suffix_tokens], axis=1), targets
