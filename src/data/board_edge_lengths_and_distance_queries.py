"""Edge lengths, weighted distances, square-pair classes and distance-query sequences for the board experiments.

Used by the distance-supervised board experiment (configs/board_distance_supervision_8x8.yaml). Nothing here changes
the walk data: the move table, the walks, the held-out edges and the square labels all come from the existing
modules (src/data/board_topologies.py, src/data/generate_board_random_walks.py).

Boards = (topology, metric)
---------------------------
``metric`` is "uniform" (every edge has length 1) or "curved" (same connections, non-uniform edge lengths). The curved
form of each glued topology uses one edge-length PROFILE:
    cylinder, mobius       -> "sphere_band"   (a band of a sphere between latitudes -67.5 and +67.5 degrees)
    torus, klein_bottle    -> "doughnut"      (a torus of revolution, major radius 2, tube radius 1)
    flat_grid              -> no curved form
Rows r = 0..N-1. All vertical (up/down) edges have one length v. A horizontal (left/right) edge lies within one row
r and has length h_r; a flipped-seam horizontal edge joins row r to row N-1-r, which has the same length because
both profiles are symmetric under the row flip r -> N-1-r (checked when the lengths are built).
    uniform       v = 1, h_r = 1
    sphere_band   latitude phi_r = (r - (N-1)/2) * (135/N) degrees; v = (135/N) degrees in radians,
                  h_r = cos(phi_r) * 2*pi/N.         (N = 8: phi_r = (r - 3.5) * 16.875 degrees, v = 0.29452)
    doughnut      tube angle theta_r = (r + 0.5) * (360/N) degrees, R = 2, rho = 1; v = 2*pi*rho/N,
                  h_r = 2*pi*(R + rho*cos(theta_r))/N. (N = 8: theta_r = (r + 0.5) * 45 degrees)
All lengths of a board are then multiplied by one constant so that the mean length over the undirected edges of that
board (its own topology's edge list) is exactly 1.

Distances
---------
The distance between two squares is the weighted shortest-path length over the board graph (Dijkstra).
    d_true          on the full board graph
    d_train_graph   on the board graph with the held-out edges removed
    d_twin          mobius / klein_bottle only: the SAME edge lengths on the untwisted connectivity
                    (mobius -> cylinder, klein_bottle -> torus)
All matrices are in node-index order (node = row * N + col).

Pair classes (UNORDERED pairs (a, b) with a < b, per (topology, metric, seed))
-----------------------------------------------------------------------------
    held_out_dependent   |d_true - d_train_graph| > tolerance (1e-9): every shortest path uses a held-out edge.
                         Sub-label, from the set S of held-out edges that lie on at least one shortest path
                         (edge (u, v) is in S iff d_true(a, u) + length(u, v) + d_true(v, b) = d_true(a, b) for one
                         of the two orientations, within the tolerance). S is never empty for such a pair.
                         Each held-out edge has a KIND: "lr_seam" (a seam-crossing horizontal edge: the left-right
                         seam), "tb_seam" (a seam-crossing vertical edge: the top-bottom seam of torus /
                         klein_bottle) or "non_seam"; "seam-crossing" is list_seam_crossing_edges' definition.
                         ``sub_label`` (pre-registration 14, section 2.4):
                             "lr_seam" / "tb_seam" / "non_seam"   every edge of S has that one kind
                             "more_than_one_kind"                 S has edges of two or three kinds
                         ``seam_sub_label`` (coarser; left-right and top-bottom seams pooled):
                             "seam_only" / "non_seam_only" / "seam_and_non_seam"
    ordinary_held_out    a uniformly random 10% (rounded half up) of the remaining pairs; never a training query.
    trained_ordinary     the rest.
Arms: "leak_free" trains queries on trained_ordinary only; "all_pairs" on trained_ordinary + held_out_dependent
(targets = d_true). ordinary_held_out is the same set in both arms.

Vocabulary and query sequences
------------------------------
The existing token ids are unchanged (nodes 0..V-1, directions V..V+3, BOS V+4). Appended after them:
    DIST token            V + 5
    distance-bin tokens   V + 6 .. V + 5 + num_bins     (bin k -> V + 6 + k)
    vocab_size            V + 6 + num_bins              (8x8, 32 bins: 102)
bin(d) = min(num_bins - 1, floor(d / bin_width + 0.5)), i.e. round half up (pre-registration 14, section 2.3). No
distance of the nine 8x8 boards lies on a bin boundary, so the tie rule never applies (tested). With bin_width 0.5
uniform boards use only even bins.
A query is [DIST, token(A), token(B), bin(d(A, B))], right-padded with the BOS id (exactly like the sparse-observation
walk sequences) to the walk sequence length. Pairs are ORDERED and A != B. The only loss target of a query is the bin
token (sequence position 3, predicted by the logits at position 2).

Seeds: children 12..14 of SeedSequence(seed); children 0..11 are used by the walk pipeline, so no stream is shared.
Child 14 (appended_token_initialisation) is used only by the model initialisation registered in pre-registration 14,
``walk_only_weights_plus_new_token_rows`` (scripts/run_board_walk_experiment.py).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from src.data.board_topologies import (
    UndirectedEdge,
    build_board_move_table,
    list_seam_crossing_edges,
    list_undirected_edges,
    validate_topology_and_board_size,
)
from src.data.generate_board_random_walks import BoardVocabulary, build_board_vocabulary

METRIC_CHOICES: tuple[str, ...] = ("uniform", "curved")
ARM_CHOICES: tuple[str, ...] = ("leak_free", "all_pairs")
EDGE_LENGTH_PROFILE_CHOICES: tuple[str, ...] = ("uniform", "sphere_band", "doughnut")
CURVED_PROFILE_BY_TOPOLOGY: dict[str, str] = {
    "cylinder": "sphere_band",
    "mobius": "sphere_band",
    "torus": "doughnut",
    "klein_bottle": "doughnut",
}
UNTWISTED_TWIN_TOPOLOGY: dict[str, str] = {"mobius": "cylinder", "klein_bottle": "torus"}
PAIR_CLASS_NAMES: tuple[str, ...] = ("held_out_dependent", "ordinary_held_out", "trained_ordinary")
HELD_OUT_EDGE_KINDS: tuple[str, ...] = ("lr_seam", "tb_seam", "non_seam")
HELD_OUT_DEPENDENT_SUB_LABELS: tuple[str, ...] = HELD_OUT_EDGE_KINDS + ("more_than_one_kind",)
HELD_OUT_DEPENDENT_SEAM_SUB_LABELS: tuple[str, ...] = ("seam_only", "non_seam_only", "seam_and_non_seam")
TRAINED_PAIR_CLASSES_BY_ARM: dict[str, tuple[str, ...]] = {
    "leak_free": ("trained_ordinary",),
    "all_pairs": ("trained_ordinary", "held_out_dependent"),
}

DEFAULT_BIN_WIDTH = 0.5
DEFAULT_NUM_DISTANCE_BINS = 32
DEFAULT_ORDINARY_HELD_OUT_FRACTION = 0.10
DEFAULT_HELD_OUT_DEPENDENCE_TOLERANCE = 1e-9
SPHERE_BAND_LATITUDE_SPAN_DEGREES = 135.0  # rows span -67.5 .. +67.5 degrees
DOUGHNUT_MAJOR_RADIUS = 2.0
DOUGHNUT_TUBE_RADIUS = 1.0
QUERY_LENGTH_IN_TOKENS = 4  # [DIST, A, B, bin]
QUERY_BIN_TARGET_POSITION = 3  # sequence position of the bin token; predicted by the logits at position 2

SquarePair = tuple[int, int]


# --------------------------------------------------------------------------- edge lengths

def edge_length_profile_name(topology: str, metric: str) -> str:
    """"uniform" for the uniform metric; the topology's curved profile for the curved metric (flat_grid has none)."""
    if metric not in METRIC_CHOICES:
        raise ValueError(f"metric must be one of {METRIC_CHOICES}, got {metric!r}.")
    if metric == "uniform":
        return "uniform"
    if topology not in CURVED_PROFILE_BY_TOPOLOGY:
        raise ValueError(f"topology {topology!r} has no curved form (curved boards: {sorted(CURVED_PROFILE_BY_TOPOLOGY)}).")
    return CURVED_PROFILE_BY_TOPOLOGY[topology]


def unnormalised_edge_lengths(profile: str, board_size: int) -> tuple[float, np.ndarray]:
    """(v, h) before normalisation: the vertical edge length and the horizontal edge length of each row."""
    rows = np.arange(board_size, dtype=np.float64)
    if profile == "uniform":
        return 1.0, np.ones(board_size)
    if profile == "sphere_band":
        row_step_degrees = SPHERE_BAND_LATITUDE_SPAN_DEGREES / board_size
        latitudes = np.deg2rad((rows - (board_size - 1) / 2.0) * row_step_degrees)
        return float(np.deg2rad(row_step_degrees)), np.cos(latitudes) * 2.0 * math.pi / board_size
    if profile == "doughnut":
        tube_angles = np.deg2rad((rows + 0.5) * 360.0 / board_size)
        vertical = 2.0 * math.pi * DOUGHNUT_TUBE_RADIUS / board_size
        return vertical, 2.0 * math.pi * (DOUGHNUT_MAJOR_RADIUS + DOUGHNUT_TUBE_RADIUS * np.cos(tube_angles)) / board_size
    raise ValueError(f"Unknown edge-length profile {profile!r}; expected one of {EDGE_LENGTH_PROFILE_CHOICES}.")


def classify_edge_orientations(topology: str, board_size: int) -> dict[UndirectedEdge, str]:
    """Every undirected edge (u < v) -> "horizontal" (a left/right move) or "vertical" (an up/down move)."""
    validate_topology_and_board_size(topology, board_size)
    orientations: dict[UndirectedEdge, str] = {}
    for (source, direction), destination in build_board_move_table(topology, board_size).items():
        if destination is None:
            continue
        edge = (min(source, destination), max(source, destination))
        orientation = "horizontal" if direction in ("left", "right") else "vertical"
        if orientations.setdefault(edge, orientation) != orientation:
            raise ValueError(f"Edge {edge} of {topology} is both a horizontal and a vertical move.")
    assert set(orientations) == set(list_undirected_edges(topology, board_size))
    return orientations


def build_edge_length_matrix(
    topology: str, board_size: int, vertical_edge_length: float, horizontal_edge_length_by_row: np.ndarray
) -> np.ndarray:
    """Symmetric (N^2 x N^2) matrix: the edge's length for adjacent squares, inf for non-adjacent, 0 on the diagonal.

    A horizontal edge takes the length of its row; a horizontal edge that joins two different rows (a flipped seam)
    requires both rows to have the same length.
    """
    horizontal = np.asarray(horizontal_edge_length_by_row, dtype=np.float64)
    if horizontal.shape != (board_size,):
        raise ValueError("horizontal_edge_length_by_row must have one entry per row.")
    num_nodes = board_size * board_size
    lengths = np.full((num_nodes, num_nodes), np.inf)
    np.fill_diagonal(lengths, 0.0)
    for (u, v), orientation in classify_edge_orientations(topology, board_size).items():
        if orientation == "vertical":
            length = float(vertical_edge_length)
        else:
            row_u, row_v = u // board_size, v // board_size
            if horizontal[row_u] != horizontal[row_v]:
                raise ValueError(
                    f"Horizontal edge {(u, v)} joins rows {row_u} and {row_v} with different lengths; the profile "
                    "must be symmetric under the row flip."
                )
            length = float(horizontal[row_u])
        lengths[u, v] = lengths[v, u] = length
    return lengths


@dataclass(frozen=True)
class BoardEdgeLengths:
    """Normalised edge lengths of one (topology, metric) board; mean length over its undirected edges is 1."""

    topology: str
    board_size: int
    metric: str
    profile: str
    vertical_edge_length: float  # v after normalisation
    horizontal_edge_length_by_row: np.ndarray  # h_r after normalisation, [board_size]
    normalisation_constant: float  # normalised = unnormalised * constant
    unnormalised_vertical_edge_length: float
    unnormalised_horizontal_edge_length_by_row: np.ndarray
    edge_length_matrix: np.ndarray  # [N^2, N^2]; inf = not adjacent, 0 on the diagonal

    def mean_edge_length(self) -> float:
        edges = list_undirected_edges(self.topology, self.board_size)
        return float(np.mean([self.edge_length_matrix[u, v] for u, v in edges]))


def build_board_edge_lengths(topology: str, board_size: int, metric: str) -> BoardEdgeLengths:
    """The profile's lengths, rescaled by one constant so the board's mean undirected-edge length is exactly 1."""
    profile = edge_length_profile_name(topology, metric)
    vertical, horizontal = unnormalised_edge_lengths(profile, board_size)
    if not np.allclose(horizontal, horizontal[::-1], rtol=0.0, atol=1e-12):
        raise ValueError(f"profile {profile!r} is not symmetric under the row flip.")
    horizontal = (horizontal + horizontal[::-1]) / 2.0  # exactly symmetric (removes last-bit cos differences)
    unnormalised_matrix = build_edge_length_matrix(topology, board_size, vertical, horizontal)
    edges = list_undirected_edges(topology, board_size)
    constant = 1.0 / float(np.mean([unnormalised_matrix[u, v] for u, v in edges]))
    return BoardEdgeLengths(
        topology=topology,
        board_size=board_size,
        metric=metric,
        profile=profile,
        vertical_edge_length=vertical * constant,
        horizontal_edge_length_by_row=horizontal * constant,
        normalisation_constant=constant,
        unnormalised_vertical_edge_length=vertical,
        unnormalised_horizontal_edge_length_by_row=horizontal,
        edge_length_matrix=build_edge_length_matrix(topology, board_size, vertical * constant, horizontal * constant),
    )


# --------------------------------------------------------------------------- weighted distances

def compute_weighted_shortest_path_distances(edge_length_matrix: np.ndarray) -> np.ndarray:
    """All-pairs weighted shortest-path lengths (Dijkstra from every node); inf marks unreachable pairs."""
    lengths = np.asarray(edge_length_matrix, dtype=np.float64)
    num_nodes = lengths.shape[0]
    is_edge = np.isfinite(lengths) & ~np.eye(num_nodes, dtype=bool)
    if np.any(lengths[is_edge] <= 0):
        raise ValueError("Edge lengths must be positive.")
    neighbours = [[(int(v), float(lengths[u, v])) for v in np.flatnonzero(is_edge[u])] for u in range(num_nodes)]
    distances = np.full((num_nodes, num_nodes), np.inf)
    for source in range(num_nodes):
        row = distances[source]
        row[source] = 0.0
        queue = [(0.0, source)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance > row[node]:
                continue
            for neighbour, length in neighbours[node]:
                candidate = distance + length
                if candidate < row[neighbour]:
                    row[neighbour] = candidate
                    heapq.heappush(queue, (candidate, neighbour))
    return np.minimum(distances, distances.T)  # exactly symmetric (path sums can differ in the last bit by direction)


def remove_edges_from_length_matrix(edge_length_matrix: np.ndarray, edges: list[UndirectedEdge]) -> np.ndarray:
    """A copy of the matrix with the given undirected edges made non-adjacent (inf)."""
    remaining = np.array(edge_length_matrix, dtype=np.float64, copy=True)
    for u, v in edges:
        if not np.isfinite(remaining[u, v]) or u == v:
            raise ValueError(f"{(u, v)} is not an edge.")
        remaining[u, v] = remaining[v, u] = np.inf
    return remaining


def compute_untwisted_twin_distance_matrix(edge_lengths: BoardEdgeLengths) -> np.ndarray | None:
    """mobius / klein_bottle: distances with the SAME edge lengths on the untwisted connectivity; None otherwise."""
    twin_topology = UNTWISTED_TWIN_TOPOLOGY.get(edge_lengths.topology)
    if twin_topology is None:
        return None
    twin_matrix = build_edge_length_matrix(
        twin_topology, edge_lengths.board_size, edge_lengths.vertical_edge_length, edge_lengths.horizontal_edge_length_by_row
    )
    return compute_weighted_shortest_path_distances(twin_matrix)


def distance_to_bin(distances: np.ndarray, bin_width: float = DEFAULT_BIN_WIDTH, num_bins: int = DEFAULT_NUM_DISTANCE_BINS) -> np.ndarray:
    """bin(d) = min(num_bins - 1, floor(d / bin_width + 0.5)) as int64 (round half up)."""
    scaled = np.floor(np.minimum(np.asarray(distances, dtype=np.float64) / bin_width, num_bins) + 0.5)
    return np.minimum(num_bins - 1, scaled).astype(np.int64)


# --------------------------------------------------------------------------- pair classes

def derive_distance_supervision_seeds(seed: int) -> dict[str, int]:
    """Children 12..14 of SeedSequence(seed) (0..11 belong to the walk pipeline: derive_run_seeds,
    build_train_and_heldout_edge_test_sets and derive_sparse_observation_seeds)."""
    children = np.random.SeedSequence(seed).spawn(15)
    names = ("ordinary_held_out_pair_selection", "query_sampling", "appended_token_initialisation")
    return {name: int(children[12 + index].generate_state(1)[0]) for index, name in enumerate(names)}


@dataclass(frozen=True)
class SquarePairClasses:
    """Unordered pairs (a < b) in the three classes, plus the held-out edges behind each held_out_dependent pair."""

    held_out_dependent: list[SquarePair]
    ordinary_held_out: list[SquarePair]
    trained_ordinary: list[SquarePair]
    held_out_dependent_sub_label: dict[SquarePair, str]  # HELD_OUT_DEPENDENT_SUB_LABELS
    held_out_dependent_seam_sub_label: dict[SquarePair, str]  # HELD_OUT_DEPENDENT_SEAM_SUB_LABELS
    held_out_edges_on_a_shortest_path: dict[SquarePair, list[UndirectedEdge]]

    def pairs_of_class(self, class_name: str) -> list[SquarePair]:
        if class_name not in PAIR_CLASS_NAMES:
            raise ValueError(f"Unknown pair class {class_name!r}; expected one of {PAIR_CLASS_NAMES}.")
        return list(getattr(self, class_name))

    def trained_pairs_for_arm(self, arm: str) -> list[SquarePair]:
        if arm not in ARM_CHOICES:
            raise ValueError(f"arm must be one of {ARM_CHOICES}, got {arm!r}.")
        return sorted(pair for class_name in TRAINED_PAIR_CLASSES_BY_ARM[arm] for pair in self.pairs_of_class(class_name))


def classify_square_pairs(
    true_distances: np.ndarray,
    training_graph_distances: np.ndarray,
    edge_length_matrix: np.ndarray,
    held_out_edge_kinds: dict[UndirectedEdge, str],
    ordinary_held_out_selection_seed: int,
    ordinary_held_out_fraction: float = DEFAULT_ORDINARY_HELD_OUT_FRACTION,
    tolerance: float = DEFAULT_HELD_OUT_DEPENDENCE_TOLERANCE,
) -> SquarePairClasses:
    """Split all unordered pairs into the three classes (module docstring, "Pair classes").

    ``held_out_edge_kinds`` maps every held-out edge (u < v) to its kind (classify_held_out_edge_kinds).
    """
    num_nodes = true_distances.shape[0]
    if set(held_out_edge_kinds.values()) - set(HELD_OUT_EDGE_KINDS):
        raise ValueError(f"held-out edge kinds must be among {HELD_OUT_EDGE_KINDS}.")
    if not np.all(np.isfinite(training_graph_distances)):
        raise ValueError("The training graph must be connected.")
    held_out_edges = sorted(held_out_edge_kinds)
    held_out_dependent: list[SquarePair] = []
    remaining: list[SquarePair] = []
    sub_labels: dict[SquarePair, str] = {}
    seam_sub_labels: dict[SquarePair, str] = {}
    edges_on_path: dict[SquarePair, list[UndirectedEdge]] = {}
    for a in range(num_nodes):
        for b in range(a + 1, num_nodes):
            if abs(true_distances[a, b] - training_graph_distances[a, b]) <= tolerance:
                remaining.append((a, b))
                continue
            used = [
                (u, v)
                for u, v in held_out_edges
                if min(
                    true_distances[a, u] + edge_length_matrix[u, v] + true_distances[v, b],
                    true_distances[a, v] + edge_length_matrix[u, v] + true_distances[u, b],
                ) <= true_distances[a, b] + tolerance
            ]
            assert used, "a held-out-dependent pair must have a held-out edge on a shortest path"
            kinds = {held_out_edge_kinds[edge] for edge in used}
            sub_labels[(a, b)] = next(iter(kinds)) if len(kinds) == 1 else "more_than_one_kind"
            seam_sub_labels[(a, b)] = (
                "non_seam_only" if kinds == {"non_seam"} else "seam_only" if "non_seam" not in kinds else "seam_and_non_seam"
            )
            edges_on_path[(a, b)] = used
            held_out_dependent.append((a, b))

    num_ordinary_held_out = int(math.floor(ordinary_held_out_fraction * len(remaining) + 0.5))
    chosen = np.random.default_rng(ordinary_held_out_selection_seed).choice(
        len(remaining), size=num_ordinary_held_out, replace=False
    )
    chosen_set = set(int(index) for index in chosen)
    return SquarePairClasses(
        held_out_dependent=held_out_dependent,
        ordinary_held_out=[pair for index, pair in enumerate(remaining) if index in chosen_set],
        trained_ordinary=[pair for index, pair in enumerate(remaining) if index not in chosen_set],
        held_out_dependent_sub_label=sub_labels,
        held_out_dependent_seam_sub_label=seam_sub_labels,
        held_out_edges_on_a_shortest_path=edges_on_path,
    )


def classify_held_out_edge_kinds(topology: str, board_size: int, held_out_edges: list[UndirectedEdge]) -> dict[UndirectedEdge, str]:
    """Each held-out edge (u < v) -> "lr_seam" (seam-crossing, horizontal), "tb_seam" (seam-crossing, vertical) or "non_seam"."""
    seam_edges = set(list_seam_crossing_edges(topology, board_size))
    orientations = classify_edge_orientations(topology, board_size)
    kinds = {}
    for u, v in held_out_edges:
        edge = (min(int(u), int(v)), max(int(u), int(v)))
        if edge not in orientations:
            raise ValueError(f"{edge} is not an edge of the {topology} board.")
        kinds[edge] = "non_seam" if edge not in seam_edges else "lr_seam" if orientations[edge] == "horizontal" else "tb_seam"
    return kinds


def unordered_pairs_to_ordered_pairs(pairs: list[SquarePair]) -> np.ndarray:
    """[(a, b), ...] -> int64 [2n, 2]: (a, b), (b, a) for each pair, in the given order."""
    array = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    return np.stack([array, array[:, ::-1]], axis=1).reshape(-1, 2)


def all_ordered_square_pairs(num_nodes: int) -> np.ndarray:
    """int64 [num_nodes * (num_nodes - 1), 2]: every (A, B) with A != B, sorted by A then B."""
    first, second = np.divmod(np.arange(num_nodes * num_nodes), num_nodes)
    keep = first != second
    return np.stack([first[keep], second[keep]], axis=1).astype(np.int64)


# --------------------------------------------------------------------------- vocabulary and query sequences

@dataclass(frozen=True)
class BoardDistanceVocabulary:
    """The walk vocabulary plus the appended DIST and distance-bin tokens (module docstring)."""

    walk_vocabulary: BoardVocabulary
    dist_token_id: int
    distance_bin_token_ids: tuple[int, ...]
    padding_token_id: int  # = the BOS id, as in the sparse-observation walk format
    bin_width: float
    num_bins: int
    vocab_size: int

    def to_dict(self) -> dict:
        return {
            "dist_token_id": self.dist_token_id,
            "distance_bin_token_ids": list(self.distance_bin_token_ids),
            "padding_token_id": self.padding_token_id,
            "bin_width": self.bin_width,
            "num_bins": self.num_bins,
            "vocab_size": self.vocab_size,
            "walk_vocab_size": self.walk_vocabulary.vocab_size,
        }


def build_board_distance_vocabulary(
    board_size: int, bin_width: float = DEFAULT_BIN_WIDTH, num_bins: int = DEFAULT_NUM_DISTANCE_BINS
) -> BoardDistanceVocabulary:
    """DIST = walk vocab_size; bin k = walk vocab_size + 1 + k. Existing ids are untouched."""
    if num_bins < 1 or bin_width <= 0:
        raise ValueError("num_bins >= 1 and bin_width > 0 are required.")
    walk_vocabulary = build_board_vocabulary(board_size)
    dist_token_id = walk_vocabulary.vocab_size
    return BoardDistanceVocabulary(
        walk_vocabulary=walk_vocabulary,
        dist_token_id=dist_token_id,
        distance_bin_token_ids=tuple(range(dist_token_id + 1, dist_token_id + 1 + num_bins)),
        padding_token_id=walk_vocabulary.bos_token_id,
        bin_width=float(bin_width),
        num_bins=int(num_bins),
        vocab_size=dist_token_id + 1 + num_bins,
    )


def encode_distance_query_sequences(
    ordered_pairs: np.ndarray,
    distance_bins: np.ndarray,
    square_labels: np.ndarray,
    vocabulary: BoardDistanceVocabulary,
    sequence_length: int,
) -> np.ndarray:
    """int64 [n, sequence_length]: [DIST, token(A), token(B), bin token, padding...] for ordered pairs [n, 2]."""
    ordered_pairs = np.asarray(ordered_pairs, dtype=np.int64).reshape(-1, 2)
    distance_bins = np.asarray(distance_bins, dtype=np.int64)
    if sequence_length < QUERY_LENGTH_IN_TOKENS:
        raise ValueError(f"sequence_length must be >= {QUERY_LENGTH_IN_TOKENS}.")
    if distance_bins.shape != (ordered_pairs.shape[0],):
        raise ValueError("Need one distance bin per ordered pair.")
    if np.any(ordered_pairs[:, 0] == ordered_pairs[:, 1]):
        raise ValueError("A query needs two different squares.")
    if np.any((distance_bins < 0) | (distance_bins >= vocabulary.num_bins)):
        raise ValueError("Distance bin out of range.")
    sequences = np.full((ordered_pairs.shape[0], sequence_length), vocabulary.padding_token_id, dtype=np.int64)
    sequences[:, 0] = vocabulary.dist_token_id
    sequences[:, 1] = square_labels[ordered_pairs[:, 0]]
    sequences[:, 2] = square_labels[ordered_pairs[:, 1]]
    sequences[:, QUERY_BIN_TARGET_POSITION] = vocabulary.distance_bin_token_ids[0] + distance_bins
    return sequences


class DistanceQuerySampler:
    """Index batches drawn uniformly WITH replacement from the trained ordered pairs, from its own seeded stream."""

    def __init__(self, num_trained_ordered_pairs: int, num_queries_per_step: int, seed: int):
        if num_trained_ordered_pairs < 1 or num_queries_per_step < 1:
            raise ValueError("Need at least one trained pair and one query per step.")
        self.num_trained_ordered_pairs = num_trained_ordered_pairs
        self.num_queries_per_step = num_queries_per_step
        self._rng = np.random.default_rng(seed)

    def next_batch_indices(self) -> np.ndarray:
        return self._rng.integers(0, self.num_trained_ordered_pairs, size=self.num_queries_per_step)


# --------------------------------------------------------------------------- everything for one run

@dataclass
class BoardDistanceSupervision:
    """Distances, pair classes and query sequences of one (topology, metric, arm, seed) run."""

    topology: str
    metric: str
    arm: str
    edge_lengths: BoardEdgeLengths
    vocabulary: BoardDistanceVocabulary
    true_distances: np.ndarray  # d_true [V, V]
    training_graph_distances: np.ndarray  # d_train_graph [V, V]
    untwisted_twin_distances: np.ndarray | None  # d_twin [V, V] (mobius / klein_bottle), else None
    pair_classes: SquarePairClasses
    trained_ordered_pairs: np.ndarray  # [n_trained, 2] node indices (A, B)
    trained_query_sequences: np.ndarray  # [n_trained, T]; targets = bin(d_true)
    all_ordered_pairs: np.ndarray  # [V (V - 1), 2], sorted by A then B
    all_query_sequences: np.ndarray  # [V (V - 1), T]; evaluation inputs (the bin token is never visible to its own prediction)
    num_queries_per_step: int
    query_loss_weight: float
    seeds: dict[str, int]
    metadata: dict  # JSON-serialisable; stored under dataset_metadata.json["distance_supervision"]

    def true_distance_bins(self) -> np.ndarray:
        """int64 [V, V] bin of d_true (the diagonal is bin 0 and is never queried)."""
        return distance_to_bin(self.true_distances, self.vocabulary.bin_width, self.vocabulary.num_bins)

    def ordered_pair_class_masks(self) -> dict[str, np.ndarray]:
        """Bool [V, V] masks (both orders set) for the three classes and the held_out_dependent sub-labels."""
        num_nodes = self.true_distances.shape[0]
        masks = {name: np.zeros((num_nodes, num_nodes), dtype=bool) for name in PAIR_CLASS_NAMES}
        masks.update({f"held_out_dependent__{label}": np.zeros((num_nodes, num_nodes), dtype=bool)
                      for label in HELD_OUT_DEPENDENT_SUB_LABELS})
        for name in PAIR_CLASS_NAMES:
            for a, b in self.pair_classes.pairs_of_class(name):
                masks[name][a, b] = masks[name][b, a] = True
        for (a, b), label in self.pair_classes.held_out_dependent_sub_label.items():
            masks[f"held_out_dependent__{label}"][a, b] = masks[f"held_out_dependent__{label}"][b, a] = True
        return masks


def build_board_distance_supervision(
    topology: str,
    board_size: int,
    metric: str,
    arm: str,
    held_out_edges: list[UndirectedEdge],
    square_labels: np.ndarray,
    sequence_length: int,
    seed: int,
    bin_width: float = DEFAULT_BIN_WIDTH,
    num_bins: int = DEFAULT_NUM_DISTANCE_BINS,
    num_queries_per_step: int = 32,
    query_loss_weight: float = 1.0,
    ordinary_held_out_fraction: float = DEFAULT_ORDINARY_HELD_OUT_FRACTION,
    tolerance: float = DEFAULT_HELD_OUT_DEPENDENCE_TOLERANCE,
) -> BoardDistanceSupervision:
    """Edge lengths, the three distance matrices, pair classes and query sequences for one run.

    ``held_out_edges`` and ``square_labels`` are the walk dataset's (so the run stays paired with the walk-only
    model of the same (topology, seed)); ``seed`` is the run seed, from which only children 12..14 are used here.
    """
    if arm not in ARM_CHOICES:
        raise ValueError(f"arm must be one of {ARM_CHOICES}, got {arm!r}.")
    held_out_edges = sorted((min(int(u), int(v)), max(int(u), int(v))) for u, v in held_out_edges)
    seeds = derive_distance_supervision_seeds(seed)
    edge_lengths = build_board_edge_lengths(topology, board_size, metric)
    vocabulary = build_board_distance_vocabulary(board_size, bin_width, num_bins)
    true_distances = compute_weighted_shortest_path_distances(edge_lengths.edge_length_matrix)
    training_graph_distances = compute_weighted_shortest_path_distances(
        remove_edges_from_length_matrix(edge_lengths.edge_length_matrix, held_out_edges)
    )
    twin_distances = compute_untwisted_twin_distance_matrix(edge_lengths)
    held_out_edge_kinds = classify_held_out_edge_kinds(topology, board_size, held_out_edges)
    pair_classes = classify_square_pairs(
        true_distances, training_graph_distances, edge_lengths.edge_length_matrix, held_out_edge_kinds,
        seeds["ordinary_held_out_pair_selection"], ordinary_held_out_fraction, tolerance,
    )

    true_bins = distance_to_bin(true_distances, bin_width, num_bins)
    trained_ordered_pairs = unordered_pairs_to_ordered_pairs(pair_classes.trained_pairs_for_arm(arm))
    all_ordered_pairs = all_ordered_square_pairs(board_size * board_size)

    def encode(ordered_pairs: np.ndarray) -> np.ndarray:
        return encode_distance_query_sequences(
            ordered_pairs, true_bins[ordered_pairs[:, 0], ordered_pairs[:, 1]], square_labels, vocabulary, sequence_length
        )

    orientations = classify_edge_orientations(topology, board_size)
    off_diagonal = ~np.eye(board_size * board_size, dtype=bool)
    unclipped_bins = np.floor(true_distances / bin_width + 0.5)
    metadata = {
        "metric": metric,
        "profile": edge_lengths.profile,
        "arm": arm,
        "trained_pair_classes": list(TRAINED_PAIR_CLASSES_BY_ARM[arm]),
        "edge_lengths": {
            "v": edge_lengths.vertical_edge_length,
            "h_r": edge_lengths.horizontal_edge_length_by_row.tolist(),
            "unnormalised_v": edge_lengths.unnormalised_vertical_edge_length,
            "unnormalised_h_r": edge_lengths.unnormalised_horizontal_edge_length_by_row.tolist(),
            "normalisation_constant": edge_lengths.normalisation_constant,
            "mean_edge_length": edge_lengths.mean_edge_length(),
        },
        "bin_width": float(bin_width),
        "num_bins": int(num_bins),
        "bin_rule": "bin(d) = min(num_bins - 1, floor(d / bin_width + 0.5))  (round half up)",
        "vocabulary": vocabulary.to_dict(),
        "query_sequence_format": "[DIST, token(A), token(B), bin(d_true(A, B))], right-padded with the BOS id to the walk sequence length",
        "query_bin_target_position": QUERY_BIN_TARGET_POSITION,
        "num_queries_per_step": int(num_queries_per_step),
        "query_loss_weight": float(query_loss_weight),
        "ordinary_held_out_fraction": float(ordinary_held_out_fraction),
        "held_out_dependence_tolerance": float(tolerance),
        "seeds": seeds,
        "pair_classes": {name: [list(pair) for pair in pair_classes.pairs_of_class(name)] for name in PAIR_CLASS_NAMES},
        "num_unordered_pairs_by_class": {name: len(pair_classes.pairs_of_class(name)) for name in PAIR_CLASS_NAMES},
        "held_out_dependent_pair_details": [
            {
                "pair": list(pair),
                "sub_label": pair_classes.held_out_dependent_sub_label[pair],
                "seam_sub_label": pair_classes.held_out_dependent_seam_sub_label[pair],
                "held_out_edges_on_a_shortest_path": [list(edge) for edge in pair_classes.held_out_edges_on_a_shortest_path[pair]],
            }
            for pair in pair_classes.held_out_dependent
        ],
        "num_held_out_dependent_pairs_by_sub_label": {
            label: sum(value == label for value in pair_classes.held_out_dependent_sub_label.values())
            for label in HELD_OUT_DEPENDENT_SUB_LABELS
        },
        "num_held_out_dependent_pairs_by_seam_sub_label": {
            label: sum(value == label for value in pair_classes.held_out_dependent_seam_sub_label.values())
            for label in HELD_OUT_DEPENDENT_SEAM_SUB_LABELS
        },
        "held_out_edges": [
            {
                "edge": list(edge),
                "kind": held_out_edge_kinds[edge],
                "is_seam_crossing": held_out_edge_kinds[edge] != "non_seam",
                "orientation": orientations[edge],
                "length": float(edge_lengths.edge_length_matrix[edge]),
            }
            for edge in held_out_edges
        ],
        "num_trained_ordered_pairs": int(trained_ordered_pairs.shape[0]),
        "num_ordered_pairs": int(all_ordered_pairs.shape[0]),
        "max_true_distance": float(true_distances.max()),
        "num_ordered_pairs_clipped_to_last_bin": int((unclipped_bins[off_diagonal] > num_bins - 1).sum()),
        "matrix_order": "node index = row * board_size + col (row A, column B)",
        "d_true": true_distances.tolist(),
        "d_train_graph": training_graph_distances.tolist(),
        "untwisted_twin_topology": UNTWISTED_TWIN_TOPOLOGY.get(topology),
        "d_twin": None if twin_distances is None else twin_distances.tolist(),
    }
    return BoardDistanceSupervision(
        topology=topology,
        metric=metric,
        arm=arm,
        edge_lengths=edge_lengths,
        vocabulary=vocabulary,
        true_distances=true_distances,
        training_graph_distances=training_graph_distances,
        untwisted_twin_distances=twin_distances,
        pair_classes=pair_classes,
        trained_ordered_pairs=trained_ordered_pairs,
        trained_query_sequences=encode(trained_ordered_pairs),
        all_ordered_pairs=all_ordered_pairs,
        all_query_sequences=encode(all_ordered_pairs),
        num_queries_per_step=int(num_queries_per_step),
        query_loss_weight=float(query_loss_weight),
        seeds=seeds,
        metadata=metadata,
    )
