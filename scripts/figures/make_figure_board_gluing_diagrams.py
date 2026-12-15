"""Report / slide figure `board_gluing_diagrams`: how the five 8 x 8 boards of the board experiments are glued.

One square per board (flat, cylinder, Möbius, torus, Klein), drawn as its 8 x 8 grid of squares. Edges with matching
arrows are glued together (single arrows: the left and right edges; double arrows: the top and bottom edges). Orange
edges are glued with a flip, which makes the board non-orientable. Edges without arrows are walls.

Nothing is hard-coded: which edges are glued, and whether with a flip, is read from the experiments' own move rules
(src/data/board_topologies.move_from_square), and "flip <=> non-orientable" is checked with
src/data/board_topologies.is_orientable before drawing.

Writes figures/summary/board_gluing_diagrams.pdf and .png.
Run from the repo root: .venv/bin/python scripts/figures/make_figure_board_gluing_diagrams.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import figure_style as style  # noqa: E402
from figure_style import plt  # noqa: E402

sys.path.insert(0, str(style.REPOSITORY_ROOT))
from src.data.board_topologies import build_undirected_adjacency_matrix, is_orientable, move_from_square  # noqa: E402

TOPOLOGY_ORDER = ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]
BOARD_SIZE = 8
WALL_COLOR = style.GRAY
GLUED_STRAIGHT_COLOR = "#222222"
GLUED_WITH_FLIP_COLOR = style.ORANGE
ARROWHEAD_SIZE = 5.0     # marker size in points
DOUBLE_ARROW_GAP = 0.6   # distance between the two heads of a double arrow, in board squares


def describe_gluing(topology: str) -> dict[str, dict]:
    """For the left/right and the top/bottom pair: None (walls) or where each edge's arrow starts.

    The right edge's arrow always starts at the top (row 0) and the bottom edge's arrow at the left (column 0); the
    partner edge's arrow starts wherever that corner lands when you step across the seam, so matching arrows trace
    the same points in the same order."""
    n = BOARD_SIZE
    left_right = move_from_square(topology, n, 0, n - 1, "right")  # from the top square of the right edge
    top_bottom = move_from_square(topology, n, n - 1, 0, "down")    # from the left square of the bottom edge
    return {
        "left_right": None if left_right is None else {
            "flip": left_right[0] != 0, "left_arrow_starts_at_top": left_right[0] == 0},
        "top_bottom": None if top_bottom is None else {
            "flip": top_bottom[1] != 0, "top_arrow_starts_at_left": top_bottom[1] == 0},
    }


def draw_edge(axis, start, end, color, number_of_heads: int) -> None:
    """One board edge from start to end; with heads, triangle arrowheads in the middle pointing from start to end.
    Walls go under glued edges so the corners stay clean."""
    axis.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=1.3 if number_of_heads else 1.0,
              solid_capstyle="projecting", zorder=3 if number_of_heads else 2)
    if not number_of_heads:
        return
    direction = (round((end[0] - start[0]) / BOARD_SIZE), round((end[1] - start[1]) / BOARD_SIZE))
    marker = {(0, 1): "^", (0, -1): "v", (1, 0): ">", (-1, 0): "<"}[direction]
    middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
    for head in range(number_of_heads):
        shift = (head - (number_of_heads - 1) / 2) * DOUBLE_ARROW_GAP
        axis.plot(middle[0] + direction[0] * shift, middle[1] + direction[1] * shift, marker=marker, markersize=ARROWHEAD_SIZE,
                  color=color, markeredgewidth=0, zorder=4)


def draw_board(axis, topology: str) -> None:
    """The board in plot coordinates x = column, y = BOARD_SIZE - row (row 0 at the top)."""
    n = BOARD_SIZE
    for k in range(1, n):
        axis.plot([k, k], [0, n], color=style.LIGHT_GRAY, linewidth=0.4, zorder=1)
        axis.plot([0, n], [k, k], color=style.LIGHT_GRAY, linewidth=0.4, zorder=1)
    gluing = describe_gluing(topology)
    top, bottom, left, right = n, 0, 0, n

    pair = gluing["left_right"]
    if pair is None:
        draw_edge(axis, (left, bottom), (left, top), WALL_COLOR, 0)
        draw_edge(axis, (right, bottom), (right, top), WALL_COLOR, 0)
    else:
        color = GLUED_WITH_FLIP_COLOR if pair["flip"] else GLUED_STRAIGHT_COLOR
        draw_edge(axis, (right, top), (right, bottom), color, 1)
        left_start, left_end = ((left, top), (left, bottom)) if pair["left_arrow_starts_at_top"] else ((left, bottom), (left, top))
        draw_edge(axis, left_start, left_end, color, 1)

    pair = gluing["top_bottom"]
    if pair is None:
        draw_edge(axis, (left, top), (right, top), WALL_COLOR, 0)
        draw_edge(axis, (left, bottom), (right, bottom), WALL_COLOR, 0)
    else:
        color = GLUED_WITH_FLIP_COLOR if pair["flip"] else GLUED_STRAIGHT_COLOR
        draw_edge(axis, (left, bottom), (right, bottom), color, 2)
        top_start, top_end = ((left, top), (right, top)) if pair["top_arrow_starts_at_left"] else ((right, top), (left, top))
        draw_edge(axis, top_start, top_end, color, 2)

    axis.set_xlim(-0.9, n + 0.9)
    axis.set_ylim(-0.9, n + 0.9)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.text(n / 2, -1.6, style.TOPOLOGY_LABELS[topology], ha="center", va="top", fontsize=7, fontweight="bold",
              color=style.TOPOLOGY_COLORS[topology] if topology != "flat_grid" else "#444444")


def check_flip_means_non_orientable() -> None:
    """The caption's claim, checked on the experiments' own move graphs before anything is drawn."""
    for topology in TOPOLOGY_ORDER:
        gluing = describe_gluing(topology)
        has_flip = any(pair is not None and pair["flip"] for pair in gluing.values())
        orientable = is_orientable(build_undirected_adjacency_matrix(topology, BOARD_SIZE))
        assert has_flip == (not orientable), (topology, gluing, orientable)
        print(f"{topology:13s} left/right {gluing['left_right']}  top/bottom {gluing['top_bottom']}  "
              f"orientable {orientable}")


def main() -> None:
    style.apply_style()
    check_flip_means_non_orientable()
    figure, axes = plt.subplots(1, len(TOPOLOGY_ORDER), figsize=(style.TEXT_WIDTH_INCHES, 1.75))
    figure.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.14, wspace=0.25)
    for axis, topology in zip(axes, TOPOLOGY_ORDER):
        draw_board(axis, topology)
    print("saved", style.save_figure(figure, "board_gluing_diagrams"))


if __name__ == "__main__":
    main()
