"""Tests for glued-board move graphs, geodesic distances and surface invariants."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.data.board_topologies import (
    DIRECTIONS,
    SUPPORTED_TOPOLOGIES,
    build_board_move_table,
    build_undirected_adjacency_matrix,
    compute_geodesic_distance_matrix,
    count_boundary_components,
    enumerate_square_faces,
    euler_characteristic,
    is_orientable,
    list_seam_crossing_edges,
    node_index_to_square,
    opposite_direction,
    square_to_node_index,
)

BOARD_SIZES = (5, 8)


def move(topology: str, board_size: int, row: int, col: int, direction: str) -> tuple[int, int] | None:
    destination = build_board_move_table(topology, board_size)[(square_to_node_index(row, col, board_size), direction)]
    return None if destination is None else node_index_to_square(destination, board_size)


def test_opposite_direction_is_an_involution():
    for direction in DIRECTIONS:
        assert opposite_direction(direction) != direction
        assert opposite_direction(opposite_direction(direction)) == direction


@pytest.mark.parametrize("board_size", BOARD_SIZES)
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_adjacency_is_symmetric_without_self_loops(topology, board_size):
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    assert adjacency.shape == (board_size**2, board_size**2)
    assert adjacency.dtype == bool
    assert np.array_equal(adjacency, adjacency.T)
    assert not adjacency.diagonal().any()


@pytest.mark.parametrize("board_size", BOARD_SIZES)
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_degree_patterns(topology, board_size):
    degrees = build_undirected_adjacency_matrix(topology, board_size).sum(axis=1).reshape(board_size, board_size)
    last = board_size - 1
    if topology == "flat_grid":
        expected = np.full((board_size, board_size), 4)
        expected[0, :] -= 1
        expected[last, :] -= 1
        expected[:, 0] -= 1
        expected[:, last] -= 1
        assert {degrees[0, 0], degrees[0, last], degrees[last, 0], degrees[last, last]} == {2}
        assert degrees[0, 1] == 3 and degrees[1, 0] == 3
    elif topology in ("cylinder", "mobius"):
        expected = np.full((board_size, board_size), 4)
        expected[0, :] = 3
        expected[last, :] = 3
    else:
        expected = np.full((board_size, board_size), 4)
    assert np.array_equal(degrees, expected)


@pytest.mark.parametrize("board_size", (3, 5, 8))
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_every_valid_move_is_undone_by_the_opposite_move(topology, board_size):
    move_table = build_board_move_table(topology, board_size)
    assert len(move_table) == 4 * board_size**2
    for (node, direction), destination in move_table.items():
        if destination is not None:
            assert move_table[(destination, opposite_direction(direction))] == node


@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_mobius_left_right_seam_flips_rows(board_size):
    last = board_size - 1
    for row in range(board_size):
        assert move("mobius", board_size, row, last, "right") == (last - row, 0)
        assert move("mobius", board_size, row, 0, "left") == (last - row, last)
    for col in range(board_size):
        assert move("mobius", board_size, 0, col, "up") is None
        assert move("mobius", board_size, last, col, "down") is None


@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_klein_bottle_gluing(board_size):
    last = board_size - 1
    for col in range(board_size):
        assert move("klein_bottle", board_size, 0, col, "up") == (last, col)
        assert move("klein_bottle", board_size, last, col, "down") == (0, col)
    for row in range(board_size):
        assert move("klein_bottle", board_size, row, last, "right") == (last - row, 0)
        assert move("klein_bottle", board_size, row, 0, "left") == (last - row, last)


@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_cylinder_and_torus_straight_gluing(board_size):
    last = board_size - 1
    for topology in ("cylinder", "torus"):
        for row in range(board_size):
            assert move(topology, board_size, row, last, "right") == (row, 0)
            assert move(topology, board_size, row, 0, "left") == (row, last)
    for col in range(board_size):
        assert move("cylinder", board_size, 0, col, "up") is None
        assert move("cylinder", board_size, last, col, "down") is None
        assert move("torus", board_size, 0, col, "up") == (last, col)
        assert move("torus", board_size, last, col, "down") == (0, col)


@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_flat_grid_walls(board_size):
    last = board_size - 1
    for index in range(board_size):
        assert move("flat_grid", board_size, 0, index, "up") is None
        assert move("flat_grid", board_size, last, index, "down") is None
        assert move("flat_grid", board_size, index, 0, "left") is None
        assert move("flat_grid", board_size, index, last, "right") is None


def test_direction_labels_stay_global_across_flipped_seam():
    """Across the mobius seam the unit square closes with (right, down, left, down), not (..., up)."""
    board_size, row = 8, 3
    start = (row, board_size - 1)
    position = start
    for direction in ("right", "down", "left", "down"):
        position = move("mobius", board_size, *position, direction)
    assert position == start
    position = start
    for direction in ("right", "down", "left", "up"):
        position = move("mobius", board_size, *position, direction)
    assert position != start


@pytest.mark.parametrize(
    "topology, expected_num_seam_edges_per_side",
    [("flat_grid", 0), ("cylinder", 1), ("mobius", 1), ("torus", 2), ("klein_bottle", 2)],
)
@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_seam_crossing_edge_counts(topology, expected_num_seam_edges_per_side, board_size):
    seam_edges = list_seam_crossing_edges(topology, board_size)
    assert len(seam_edges) == expected_num_seam_edges_per_side * board_size
    for u, v in seam_edges:
        (row_u, col_u), (row_v, col_v) = node_index_to_square(u, board_size), node_index_to_square(v, board_size)
        assert {col_u, col_v} == {0, board_size - 1} or {row_u, row_v} == {0, board_size - 1}


EXPECTED_SURFACE_INVARIANTS = {
    # topology: (euler characteristic, boundary components, orientable, number of faces as f(N))
    "flat_grid": (1, 1, True, lambda n: (n - 1) ** 2),
    "cylinder": (0, 2, True, lambda n: n * (n - 1)),
    "mobius": (0, 1, False, lambda n: n * (n - 1)),
    "torus": (0, 0, True, lambda n: n * n),
    "klein_bottle": (0, 0, False, lambda n: n * n),
}


@pytest.mark.parametrize("board_size", BOARD_SIZES)
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_surface_invariants(topology, board_size):
    expected_euler, expected_boundary, expected_orientable, expected_num_faces = EXPECTED_SURFACE_INVARIANTS[topology]
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    assert len(enumerate_square_faces(adjacency)) == expected_num_faces(board_size)
    assert euler_characteristic(adjacency) == expected_euler
    assert count_boundary_components(adjacency) == expected_boundary
    assert is_orientable(adjacency) == expected_orientable


@pytest.mark.parametrize("board_size", BOARD_SIZES)
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_faces_are_unit_squares(topology, board_size):
    """Going around each face alternates horizontal and vertical moves (a unit square, maybe across a seam)."""
    move_table = build_board_move_table(topology, board_size)
    direction_between = {(node, dest): d for (node, d), dest in move_table.items() if dest is not None}
    for face in enumerate_square_faces(build_undirected_adjacency_matrix(topology, board_size)):
        assert len(set(face)) == 4
        is_horizontal = [direction_between[(face[i], face[(i + 1) % 4])] in ("left", "right") for i in range(4)]
        assert is_horizontal in ([True, False, True, False], [False, True, False, True])


@pytest.mark.parametrize("board_size", BOARD_SIZES)
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_geodesic_distance_is_a_metric(topology, board_size):
    distances = compute_geodesic_distance_matrix(topology, board_size)
    assert np.issubdtype(distances.dtype, np.integer)
    assert np.array_equal(distances, distances.T)
    assert np.all(distances.diagonal() == 0)
    off_diagonal = ~np.eye(board_size**2, dtype=bool)
    assert np.all(distances[off_diagonal] > 0)
    # d(i, k) <= d(i, j) + d(j, k) for all i, j, k
    assert np.all(distances[:, None, :] <= distances[:, :, None] + distances[None, :, :])
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    assert np.array_equal(distances == 1, adjacency)


@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_bfs_matches_floyd_warshall(topology):
    board_size = 5
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    num_nodes = board_size**2
    floyd = np.where(adjacency, 1.0, np.inf)
    np.fill_diagonal(floyd, 0.0)
    for k in range(num_nodes):
        floyd = np.minimum(floyd, floyd[:, k : k + 1] + floyd[k : k + 1, :])
    assert np.array_equal(compute_geodesic_distance_matrix(topology, board_size), floyd.astype(np.int64))


def closed_form_distance(topology: str, board_size: int, square_a: tuple[int, int], square_b: tuple[int, int]) -> int:
    """L1 distance in the universal cover, minimized over lifts of square_b."""
    (row_a, col_a), (row_b, col_b) = square_a, square_b
    n = board_size

    def row_cost(row_target: int) -> int:
        gap = abs(row_a - row_target)
        return min(gap, n - gap) if topology in ("torus", "klein_bottle") else gap

    col_gap = abs(col_a - col_b)
    if topology == "flat_grid":
        return abs(row_a - row_b) + col_gap
    if topology in ("cylinder", "torus"):
        return row_cost(row_b) + min(col_gap, n - col_gap)
    # mobius / klein_bottle: crossing the left-right seam once flips the row
    return min(row_cost(row_b) + col_gap, row_cost(n - 1 - row_b) + n - col_gap)


@pytest.mark.parametrize("board_size", BOARD_SIZES)
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_bfs_matches_closed_form_covering_space_distance(topology, board_size):
    distances = compute_geodesic_distance_matrix(topology, board_size)
    for node_a, node_b in itertools.product(range(board_size**2), repeat=2):
        expected = closed_form_distance(
            topology, board_size, node_index_to_square(node_a, board_size), node_index_to_square(node_b, board_size)
        )
        assert distances[node_a, node_b] == expected


@pytest.mark.parametrize(
    "topology, expected_max_distance",
    [("flat_grid", 14), ("cylinder", 11), ("torus", 8), ("mobius", 7), ("klein_bottle", 7)],
)
def test_known_maximum_distances_on_8x8(topology, expected_max_distance):
    assert compute_geodesic_distance_matrix(topology, 8).max() == expected_max_distance


def test_cylinder_specific_distances_on_8x8():
    distances = compute_geodesic_distance_matrix("cylinder", 8)
    assert distances[square_to_node_index(0, 0, 8), square_to_node_index(7, 4, 8)] == 11
    assert distances[square_to_node_index(0, 0, 8), square_to_node_index(0, 7, 8)] == 1


@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_topology_distance_matrices_are_pairwise_distinct(board_size):
    distance_matrices = {topology: compute_geodesic_distance_matrix(topology, board_size) for topology in SUPPORTED_TOPOLOGIES}
    for topology_a, topology_b in itertools.combinations(SUPPORTED_TOPOLOGIES, 2):
        assert not np.array_equal(distance_matrices[topology_a], distance_matrices[topology_b]), (topology_a, topology_b)


def seam_lies_on_some_shortest_path(topology: str, board_size: int) -> np.ndarray:
    """mask[i, j] = True if some shortest i -> j path in ``topology`` uses a seam-crossing edge."""
    distances = compute_geodesic_distance_matrix(topology, board_size)
    mask = np.zeros_like(distances, dtype=bool)
    for u, v in list_seam_crossing_edges(topology, board_size):
        for a, b in ((u, v), (v, u)):
            mask |= distances[:, a][:, None] + 1 + distances[b, :][None, :] == distances
    return mask


@pytest.mark.parametrize("board_size", BOARD_SIZES)
def test_cylinder_and_mobius_differ_only_where_the_seam_is_usable(board_size):
    cylinder = compute_geodesic_distance_matrix("cylinder", board_size)
    mobius = compute_geodesic_distance_matrix("mobius", board_size)
    flat = compute_geodesic_distance_matrix("flat_grid", board_size)
    seam_usable = seam_lies_on_some_shortest_path("cylinder", board_size) | seam_lies_on_some_shortest_path(
        "mobius", board_size
    )
    differs = cylinder != mobius
    assert differs.any()
    assert np.all(seam_usable[differs])
    # where neither surface can shortcut through its seam, both equal the flat-board distance
    assert np.array_equal(cylinder[~seam_usable], flat[~seam_usable])
    assert np.array_equal(mobius[~seam_usable], flat[~seam_usable])
    # short pairs within the left half of the board can never shortcut through the seam, so all three agree
    left_half_cols = range(board_size // 2)
    for row_a, row_b in itertools.product(range(board_size), repeat=2):
        for col_a, col_b in itertools.product(left_half_cols, repeat=2):
            node_a, node_b = square_to_node_index(row_a, col_a, board_size), square_to_node_index(row_b, col_b, board_size)
            if flat[node_a, node_b] <= board_size // 2:
                assert cylinder[node_a, node_b] == mobius[node_a, node_b] == flat[node_a, node_b]
