"""Glued-board topologies for the manifold-aware board experiments.

Board layout
------------
An N x N board of squares (row, col): row 0..N-1 runs top -> bottom, col 0..N-1
runs left -> right. Each square is a graph node with ``node_index = row * N + col``.

Moves use GLOBAL board directions:
    up = (row - 1), down = (row + 1), left = (col - 1), right = (col + 1).

Edge gluings (which surface the board's move graph cellulates):
    flat_grid     no gluing; stepping off any edge is invalid (no neighbor). -> disk
    cylinder      left/right glued straight: right from (r, N-1) -> (r, 0),
                  left from (r, 0) -> (r, N-1). Top/bottom are walls.      -> annulus
    mobius        left/right glued with a flip: right from (r, N-1) -> (N-1-r, 0),
                  left from (r, 0) -> (N-1-r, N-1). Top/bottom are walls.  -> Mobius band
    torus         both pairs glued straight (also up from (0, c) -> (N-1, c), ...).
    klein_bottle  left/right glued with a flip (as mobius), top/bottom glued
                  straight (as torus).

Direction labels across a flipped seam
--------------------------------------
Direction labels always stay GLOBAL; they are NOT parallel-transported across a
flipped seam. After crossing the mobius / klein_bottle left-right seam, "up" still
means row - 1 on the board, which is "down" in the local frame of the square you
came from. Consequently the direction word around a unit square is not the same
everywhere: an interior square closes with (right, down, left, up), while a square
straddling a flipped seam closes with (right, down, left, down). The UNDIRECTED
move graph is still exactly the 1-skeleton of the surface's square cellulation,
so graph geodesic distances and the face complex (4-cycles) are the right ground
truth for representation-geometry / topology analyses.

Seam-crossing edges are the edges that exist only because of gluing, i.e. edges
of the topology's move graph that are not edges of the flat_grid move graph.

Faces: for board_size >= 5 the only 4-cycles in these move graphs are the board's
unit squares (including squares that straddle a glued seam), so the 4-cycles are
used as the 2-cells when computing Euler characteristic, boundary and
orientability. For board_size < 5 the torus-like graphs have extra 4-cycles
(e.g. a whole wrapped row when N = 4) and those invariants are not meaningful.
"""

from __future__ import annotations

from collections import deque

import numpy as np

SUPPORTED_TOPOLOGIES: tuple[str, ...] = ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle")
DIRECTIONS: tuple[str, ...] = ("up", "down", "left", "right")
MIN_BOARD_SIZE = 3  # below this the move graph has self-loops / multi-edges
MIN_BOARD_SIZE_FOR_FACE_INVARIANTS = 5

_DIRECTION_ROW_COL_STEP: dict[str, tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}
_OPPOSITE_DIRECTION: dict[str, str] = {"up": "down", "down": "up", "left": "right", "right": "left"}

# How each pair of opposite board edges is glued: None (wall), "straight", or "flip".
_LEFT_RIGHT_GLUING: dict[str, str | None] = {
    "flat_grid": None,
    "cylinder": "straight",
    "mobius": "flip",
    "torus": "straight",
    "klein_bottle": "flip",
}
_TOP_BOTTOM_GLUING: dict[str, str | None] = {
    "flat_grid": None,
    "cylinder": None,
    "mobius": None,
    "torus": "straight",
    "klein_bottle": "straight",
}

Face = tuple[int, int, int, int]
UndirectedEdge = tuple[int, int]


def opposite_direction(direction: str) -> str:
    """Return the direction that undoes ``direction`` (up <-> down, left <-> right)."""
    if direction not in _OPPOSITE_DIRECTION:
        raise ValueError(f"Unknown direction {direction!r}; expected one of {DIRECTIONS}.")
    return _OPPOSITE_DIRECTION[direction]


def validate_topology_and_board_size(topology: str, board_size: int) -> None:
    """Raise ValueError for an unsupported topology or a too-small board."""
    if topology not in SUPPORTED_TOPOLOGIES:
        raise ValueError(f"Unknown topology {topology!r}; expected one of {SUPPORTED_TOPOLOGIES}.")
    if board_size < MIN_BOARD_SIZE:
        raise ValueError(f"board_size must be >= {MIN_BOARD_SIZE} (got {board_size}).")


def square_to_node_index(row: int, col: int, board_size: int) -> int:
    """Map a board square (row, col) to its node index row * board_size + col."""
    return row * board_size + col


def node_index_to_square(node_index: int, board_size: int) -> tuple[int, int]:
    """Map a node index back to its board square (row, col)."""
    return divmod(int(node_index), board_size)


def move_from_square(topology: str, board_size: int, row: int, col: int, direction: str) -> tuple[int, int] | None:
    """Square reached by moving ``direction`` from (row, col), or None if the move hits a wall."""
    row_step, col_step = _DIRECTION_ROW_COL_STEP[direction]
    new_row, new_col = row + row_step, col + col_step
    if not 0 <= new_col < board_size:
        left_right_gluing = _LEFT_RIGHT_GLUING[topology]
        if left_right_gluing is None:
            return None
        new_col %= board_size
        if left_right_gluing == "flip":
            new_row = board_size - 1 - row
    if not 0 <= new_row < board_size:
        if _TOP_BOTTOM_GLUING[topology] is None:
            return None
        new_row %= board_size
    return new_row, new_col


def build_board_move_table(topology: str, board_size: int) -> dict[tuple[int, str], int | None]:
    """Map every (node_index, direction) to the destination node_index, or None if invalid."""
    validate_topology_and_board_size(topology, board_size)
    move_table: dict[tuple[int, str], int | None] = {}
    for row in range(board_size):
        for col in range(board_size):
            node_index = square_to_node_index(row, col, board_size)
            for direction in DIRECTIONS:
                destination = move_from_square(topology, board_size, row, col, direction)
                move_table[(node_index, direction)] = (
                    None if destination is None else square_to_node_index(*destination, board_size)
                )
    return move_table


def build_undirected_adjacency_matrix(topology: str, board_size: int) -> np.ndarray:
    """Boolean (N^2 x N^2) adjacency matrix of the undirected move graph."""
    num_nodes = board_size * board_size
    adjacency = np.zeros((num_nodes, num_nodes), dtype=bool)
    for (source, _direction), destination in build_board_move_table(topology, board_size).items():
        if destination is not None:
            adjacency[source, destination] = True
            adjacency[destination, source] = True
    return adjacency


def list_undirected_edges(topology: str, board_size: int) -> list[UndirectedEdge]:
    """Sorted list of undirected edges (u, v) with u < v."""
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    sources, destinations = np.nonzero(np.triu(adjacency, k=1))
    return [(int(u), int(v)) for u, v in zip(sources, destinations)]


def list_seam_crossing_edges(topology: str, board_size: int) -> list[UndirectedEdge]:
    """Edges that exist only because of gluing (in this topology but not in flat_grid)."""
    flat_edges = set(list_undirected_edges("flat_grid", board_size))
    return [edge for edge in list_undirected_edges(topology, board_size) if edge not in flat_edges]


def _adjacency_to_neighbor_lists(adjacency: np.ndarray) -> list[list[int]]:
    return [np.flatnonzero(adjacency[node]).tolist() for node in range(adjacency.shape[0])]


def compute_geodesic_distances_from_adjacency(adjacency: np.ndarray) -> np.ndarray:
    """All-pairs shortest path lengths by BFS; -1 marks unreachable pairs."""
    num_nodes = adjacency.shape[0]
    neighbor_lists = _adjacency_to_neighbor_lists(adjacency)
    distances = np.full((num_nodes, num_nodes), -1, dtype=np.int64)
    for source in range(num_nodes):
        distances[source, source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in neighbor_lists[node]:
                if distances[source, neighbor] < 0:
                    distances[source, neighbor] = distances[source, node] + 1
                    queue.append(neighbor)
    return distances


def compute_geodesic_distance_matrix(topology: str, board_size: int) -> np.ndarray:
    """Integer (N^2 x N^2) matrix of graph geodesic distances in the move graph."""
    return compute_geodesic_distances_from_adjacency(build_undirected_adjacency_matrix(topology, board_size))


def is_graph_connected(adjacency: np.ndarray) -> bool:
    """True if the undirected graph given by ``adjacency`` is connected."""
    num_nodes = adjacency.shape[0]
    if num_nodes == 0:
        return True
    neighbor_lists = _adjacency_to_neighbor_lists(adjacency)
    visited = np.zeros(num_nodes, dtype=bool)
    visited[0] = True
    queue = deque([0])
    while queue:
        node = queue.popleft()
        for neighbor in neighbor_lists[node]:
            if not visited[neighbor]:
                visited[neighbor] = True
                queue.append(neighbor)
    return bool(visited.all())


def _canonical_four_cycle(cycle: Face) -> Face:
    """Rotate so the smallest vertex is first, then pick the traversal direction with smaller 2nd vertex."""
    start = cycle.index(min(cycle))
    rotated = cycle[start:] + cycle[:start]
    reversed_rotation = (rotated[0], rotated[3], rotated[2], rotated[1])
    return rotated if rotated[1] < rotated[3] else reversed_rotation


def enumerate_square_faces(adjacency: np.ndarray) -> list[Face]:
    """All 4-cycles (a, b, c, d) of the graph, each listed once in cyclic vertex order.

    For these board graphs with board_size >= 5 these are exactly the unit squares
    of the board, including squares that straddle a glued seam.
    """
    neighbor_lists = _adjacency_to_neighbor_lists(adjacency)
    faces: set[Face] = set()
    for a in range(adjacency.shape[0]):
        for b in neighbor_lists[a]:
            for c in neighbor_lists[b]:
                if c == a:
                    continue
                for d in neighbor_lists[c]:
                    if d != a and d != b and adjacency[d, a]:
                        faces.add(_canonical_four_cycle((a, b, c, d)))
    return sorted(faces)


def face_undirected_edges(face: Face) -> list[UndirectedEdge]:
    """The four undirected edges (u < v) of a 4-cycle face."""
    return [tuple(sorted((face[i], face[(i + 1) % 4]))) for i in range(4)]  # type: ignore[misc]


def map_edges_to_faces(faces: list[Face]) -> dict[UndirectedEdge, list[int]]:
    """For each undirected edge, the indices of the faces that contain it."""
    edge_to_faces: dict[UndirectedEdge, list[int]] = {}
    for face_index, face in enumerate(faces):
        for edge in face_undirected_edges(face):
            edge_to_faces.setdefault(edge, []).append(face_index)
    return edge_to_faces


def count_boundary_components(adjacency: np.ndarray) -> int:
    """Number of connected components formed by boundary edges (edges on exactly one face)."""
    edge_to_faces = map_edges_to_faces(enumerate_square_faces(adjacency))
    boundary_adjacency = np.zeros_like(adjacency, dtype=bool)
    for u, v in zip(*np.nonzero(np.triu(adjacency, k=1))):
        if len(edge_to_faces.get((int(u), int(v)), [])) == 1:
            boundary_adjacency[u, v] = boundary_adjacency[v, u] = True
    boundary_nodes = np.flatnonzero(boundary_adjacency.any(axis=1))
    if boundary_nodes.size == 0:
        return 0
    boundary_subgraph = boundary_adjacency[np.ix_(boundary_nodes, boundary_nodes)]
    distances = compute_geodesic_distances_from_adjacency(boundary_subgraph)
    unassigned = np.ones(boundary_nodes.size, dtype=bool)
    num_components = 0
    for node in range(boundary_nodes.size):
        if unassigned[node]:
            num_components += 1
            unassigned[distances[node] >= 0] = False
    return num_components


def is_orientable(adjacency: np.ndarray) -> bool:
    """Try to orient all faces consistently (BFS over faces sharing an edge).

    Two faces sharing an edge are consistently oriented when they traverse that
    edge in opposite directions. A contradiction means the surface is non-orientable.
    """
    faces = enumerate_square_faces(adjacency)
    edge_to_faces = map_edges_to_faces(faces)
    if any(len(face_indices) > 2 for face_indices in edge_to_faces.values()):
        raise ValueError("Some edge lies on more than two faces; the face complex is not a surface.")
    face_directed_edges = [{(face[i], face[(i + 1) % 4]) for i in range(4)} for face in faces]

    orientation = [0] * len(faces)  # +1 keeps the stored vertex order, -1 reverses it, 0 unassigned
    for start_face in range(len(faces)):
        if orientation[start_face]:
            continue
        orientation[start_face] = 1
        queue = deque([start_face])
        while queue:
            face_index = queue.popleft()
            face = faces[face_index]
            for i in range(4):
                a, b = face[i], face[(i + 1) % 4]  # this face traverses a -> b times orientation[face_index]
                for other_index in edge_to_faces[tuple(sorted((a, b)))]:  # type: ignore[index]
                    if other_index == face_index:
                        continue
                    other_stored_sign = 1 if (a, b) in face_directed_edges[other_index] else -1
                    required_orientation = -orientation[face_index] * other_stored_sign
                    if orientation[other_index] == 0:
                        orientation[other_index] = required_orientation
                        queue.append(other_index)
                    elif orientation[other_index] != required_orientation:
                        return False
    return True


def euler_characteristic(adjacency: np.ndarray) -> int:
    """V - E + F with F = number of 4-cycle faces."""
    num_vertices = adjacency.shape[0]
    num_edges = int(np.triu(adjacency, k=1).sum())
    num_faces = len(enumerate_square_faces(adjacency))
    return num_vertices - num_edges + num_faces
