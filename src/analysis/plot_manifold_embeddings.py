"""MDS / UMAP / PCA figures of concept and board representations (matplotlib PNGs), each with fidelity numbers.

Style follows src/analysis/plot_calendar_circle_figures.py: identity is shown by direct text labels, not color; one
categorical hue per concept (months blue, days orange); recessive grid; no rainbow colormaps.

Cyclic concepts (months, days)
  * A thin grey line joins the values in their TRUE cyclic order (Jan-Feb-...-Dec-Jan), so a circle shows as a
    non-self-intersecting loop and a swap shows as a crossing.
  * Input [P, d] = one point per value (centroids); input [P, T, d] = per-prompt cloud (P values x T templates).
    For a cloud, every prompt is a small dot joined by a faint spoke to its value's 2-D median, and the loop / labels
    sit on the medians.
  * `highlight_pair` (e.g. the swapped months (3, 7)) puts a dark ring around those two values.
Boards (N x N squares, node_index = row * N + col)
  * Two panels per embedding: colour = row (blue ramp, light = row 0) and colour = column (orange ramp, light =
    col 0), each a single-hue sequential ramp. Graph edges of the board topology are drawn as thin lines; seam
    (glued) edges are dashed. Corner squares are labelled (row,col).

Every figure title carries trustworthiness, Stress-1 (scale-preserving methods only) and the RSA of the 2-D
distances to the original distances; a ground-truth RSA (cyclic distance / board geodesic) is shown for the 2-D
picture next to the same RSA for the full-dimensional representation, so a picture that looks rounder than the
representation is flagged. See src/analysis/manifold_embeddings.py for definitions.

Trajectory grids embed each checkpoint independently (same method, parameters and seed) and then Procrustes-align
each panel to the FIRST panel (rotation + reflection only, no scaling), so arbitrary rotations/flips of MDS, PCA or
UMAP do not masquerade as change. All panels share axis limits. For UMAP the alignment only removes rotation and
reflection; independent UMAP runs can still differ non-linearly, so cross-panel UMAP differences are weak evidence.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.analysis.circular_geometry_metrics import cyclic_distance_matrix  # noqa: E402
from src.analysis.manifold_embeddings import (  # noqa: E402
    EMBEDDING_METHODS,
    EmbeddingFidelity,
    align_embeddings_to_first,
    embed_points,
    embedding_stress_or_trustworthiness,
)
from src.analysis.plot_calendar_circle_figures import (  # noqa: E402
    CONCEPT_COLORS,
    GRID_COLOR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _style_axis,
)
from src.data.board_topologies import (  # noqa: E402
    compute_geodesic_distance_matrix,
    list_seam_crossing_edges,
    list_undirected_edges,
)

METHOD_AXIS_NAMES = {"mds": "MDS", "classical_mds": "classical MDS", "umap": "UMAP", "pca": "PC"}
DEFAULT_POINT_COLOR = "#2a78d6"
HIGHLIGHT_RING_COLOR = TEXT_PRIMARY
SURFACE_COLOR = "#fcfcfb"
# Ordinal single-hue ramps (dataviz reference palette): the lightest step still clears ~2:1 on the light surface.
ROW_RAMP = LinearSegmentedColormap.from_list("board_rows_blue", ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
COLUMN_RAMP = LinearSegmentedColormap.from_list("board_columns_orange", ["#f0a070", "#eb6834", "#b8461b", "#7a2e0e"])
BOARD_EDGE_COLOR = "#b9b8b3"
LABEL_HALO = [path_effects.withStroke(linewidth=2.2, foreground=SURFACE_COLOR)]
SMALL_SAMPLE_UMAP_NOTE = "caution: UMAP on n={n} points is unreliable\n(near-complete k-NN graph); read the MDS panel"
SMALL_SAMPLE_UMAP_THRESHOLD = 20


# --------------------------------------------------------------------------- shared helpers

def select_evenly_spaced_steps(steps: list[int], max_panels: int) -> list[int]:
    """At most `max_panels` checkpoint steps, evenly spaced by index, always including the first and the last."""
    steps = sorted(int(step) for step in steps)
    if max_panels <= 0 or len(steps) <= max_panels:
        return steps
    indices = np.unique(np.round(np.linspace(0, len(steps) - 1, max(max_panels, 2))).astype(int))
    return [steps[index] for index in indices]


def resolve_site_names(requested: list[str], available: list[str]) -> list[str]:
    """Map requested sites, given as full hook names or short labels ('L0_embed', 'L2', ...), to available names."""
    from src.analysis.extract_concept_token_activations import short_site_label

    by_label = {short_site_label(name): name for name in available}
    resolved = []
    for site in requested:
        if site in available:
            resolved.append(site)
        elif site in by_label:
            resolved.append(by_label[site])
        else:
            raise ValueError(f"site {site!r} not found; available: {available} (labels {sorted(by_label)})")
    return resolved


def _check_method(method: str) -> None:
    if method not in EMBEDDING_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {EMBEDDING_METHODS}.")


def _axis_labels(axis, method: str) -> None:
    name = METHOD_AXIS_NAMES[method]
    axis.set_xlabel(f"{name} 1" if method != "pca" else "PC1", fontsize=7, color=TEXT_SECONDARY)
    axis.set_ylabel(f"{name} 2" if method != "pca" else "PC2", fontsize=7, color=TEXT_SECONDARY)


def _shared_limits(coordinate_sets: list[np.ndarray], margin_fraction: float = 0.12) -> tuple[tuple, tuple]:
    stacked = np.vstack(coordinate_sets)
    low, high = stacked.min(axis=0), stacked.max(axis=0)
    half_span = 0.5 * max(high - low) * (1 + 2 * margin_fraction)
    center = 0.5 * (low + high)
    return (center[0] - half_span, center[0] + half_span), (center[1] - half_span, center[1] + half_span)


def _save(figure, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)


def _short_label(label: str, abbreviate: bool) -> str:
    return label[:3] if abbreviate and label.isalpha() and len(label) > 3 else label


LEADER_LINE_PROPS = dict(arrowstyle="-", color=TEXT_SECONDARY, linewidth=0.5, shrinkA=0.5, shrinkB=4)


def _repel_overlapping_labels(figure, annotations: list, max_iterations: int = 200, step_points: float = 1.0,
                              leader_after_points: float = 4.0) -> None:
    """Push overlapping text labels of the same axes apart (display space), then show a thin leader line for any
    label that moved more than `leader_after_points` from where it started. Call after tight_layout."""
    from matplotlib.text import Text

    if not annotations:
        return
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    start = {id(label): np.array(label.xyann, dtype=float) for label in annotations}
    groups: dict[int, list] = {}
    for label in annotations:
        groups.setdefault(id(label.axes), []).append(label)

    def text_box(label):
        label.update_positions(renderer)
        return Text.get_window_extent(label, renderer)

    for group in groups.values():
        for _ in range(max_iterations):
            boxes = [text_box(label) for label in group]
            moved = False
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    first, second = boxes[i], boxes[j]
                    overlap_x = min(first.x1, second.x1) - max(first.x0, second.x0) + 1.0
                    overlap_y = min(first.y1, second.y1) - max(first.y0, second.y0) + 1.0
                    if overlap_x <= 0 or overlap_y <= 0:
                        continue
                    delta = np.array([0.5 * (first.x0 + first.x1 - second.x0 - second.x1),
                                      0.5 * (first.y0 + first.y1 - second.y0 - second.y1)])
                    norm = np.linalg.norm(delta)
                    angle = 2 * np.pi * (i * 7 + j) / 23.0  # deterministic tie-break for coincident labels
                    unit = delta / norm if norm > 1e-6 else np.array([np.cos(angle), np.sin(angle)])
                    shift = unit * step_points
                    group[i].xyann = tuple(np.array(group[i].xyann) + shift)
                    group[j].xyann = tuple(np.array(group[j].xyann) - shift)
                    moved = True
            if not moved:
                break
    for label in annotations:
        if label.arrow_patch is not None:
            label.arrow_patch.set_visible(np.linalg.norm(np.array(label.xyann) - start[id(label)]) > leader_after_points)


# --------------------------------------------------------------------------- cyclic concepts

def _flatten_cyclic_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """[P, d] -> centered rows + value index; [P, T, d] -> P*T rows (value-major) + value index. Returns is_cloud."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim == 2:
        return points - points.mean(axis=0, keepdims=True), np.arange(points.shape[0]), False
    if points.ndim == 3:
        num_values, num_templates, _ = points.shape
        flat = points.reshape(num_values * num_templates, -1)
        return flat - flat.mean(axis=0, keepdims=True), np.repeat(np.arange(num_values), num_templates), True
    raise ValueError(f"points must be [P, d] (centroids) or [P, T, d] (per prompt); got shape {points.shape}.")


def _cyclic_reference_for_points(value_index_of_point: np.ndarray, num_values: int) -> np.ndarray:
    """Cyclic distance between the VALUES of every pair of points (prompts of the same value: 0)."""
    return cyclic_distance_matrix(num_values)[np.ix_(value_index_of_point, value_index_of_point)]


def _embed_cyclic(points: np.ndarray, method: str, seed: int, n_neighbors: int | None, n_components: int = 2):
    """Embed month / day points in 2-D (default) or 3-D, with fidelity numbers against cyclic distance."""
    flat, value_index, is_cloud = _flatten_cyclic_points(points)
    num_values = int(value_index.max()) + 1
    coordinates = embed_points(flat, method, seed=seed, n_neighbors=n_neighbors, n_components=n_components)
    fidelity = embedding_stress_or_trustworthiness(
        flat, coordinates, method=method, reference_distance_matrix=_cyclic_reference_for_points(value_index, num_values)
    )
    return coordinates, value_index, is_cloud, fidelity


def _value_centers(coordinates: np.ndarray, value_index: np.ndarray, num_values: int) -> np.ndarray:
    return np.stack([np.median(coordinates[value_index == value], axis=0) for value in range(num_values)])


def _draw_cyclic_panel(
    axis,
    coordinates: np.ndarray,
    value_index: np.ndarray,
    is_cloud: bool,
    value_labels: list[str],
    color: str,
    highlight_pair: tuple[int, int] | None,
    abbreviate_labels: bool,
    label_fontsize: float = 7,
) -> list:
    """Draws one panel and returns its label annotations (for _repel_overlapping_labels)."""
    num_values = len(value_labels)
    centers = _value_centers(coordinates, value_index, num_values) if is_cloud else coordinates
    if is_cloud:
        spokes = np.stack([coordinates, centers[value_index]], axis=1)  # [n, 2, 2]
        for spoke in spokes:
            axis.plot(spoke[:, 0], spoke[:, 1], color=color, linewidth=0.4, alpha=0.18, zorder=1)
        axis.scatter(coordinates[:, 0], coordinates[:, 1], s=9, color=color, alpha=0.45, linewidth=0, zorder=2)
    loop = np.vstack([centers, centers[:1]])
    axis.plot(loop[:, 0], loop[:, 1], color=TEXT_SECONDARY, linewidth=0.9, alpha=0.75, zorder=3)
    axis.scatter(centers[:, 0], centers[:, 1], s=34 if is_cloud else 42, color=color, edgecolor="white",
                 linewidth=1.5, zorder=4)
    if highlight_pair is not None:
        pair = list(highlight_pair)
        axis.scatter(centers[pair, 0], centers[pair, 1], s=170, facecolor="none", edgecolor=HIGHLIGHT_RING_COLOR,
                     linewidth=1.3, zorder=5)
    # Labels go radially outward from the configuration's center, which keeps them off a loop-shaped layout.
    middle = centers.mean(axis=0)
    span = max(np.ptp(centers, axis=0).max(), 1e-12)
    labels = []
    for value, (x, y) in enumerate(centers):
        direction = np.array([x, y]) - middle
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-6 * span else np.array([0.0, 1.0])
        offset = 8.0 * direction
        horizontal = "left" if direction[0] > 0.35 else ("right" if direction[0] < -0.35 else "center")
        vertical = "bottom" if direction[1] > 0.35 else ("top" if direction[1] < -0.35 else "center")
        is_highlighted = highlight_pair is not None and value in highlight_pair
        label = axis.annotate(
            _short_label(value_labels[value], abbreviate_labels), (x, y), xytext=tuple(offset),
            textcoords="offset points", ha=horizontal, va=vertical, fontsize=label_fontsize, color=TEXT_PRIMARY,
            fontweight="bold" if is_highlighted else "normal", path_effects=LABEL_HALO, zorder=6,
            arrowprops=LEADER_LINE_PROPS,
        )
        label.set_in_layout(False)
        labels.append(label)
    return labels


def _cyclic_reference_label(fidelity: EmbeddingFidelity) -> str:
    return (f"cyclic RSA: 2-D {fidelity.rsa_embedding_to_reference:.2f} / full-d "
            f"{fidelity.rsa_original_to_reference:.2f}")


def plot_cyclic_concept_embeddings(
    points_by_value_or_prompts: np.ndarray,
    value_labels: list[str],
    method: str,
    highlight_pair: tuple[int, int] | None = None,
    title: str = "",
    output_path: Path | str = "embedding.png",
    seed: int = 0,
    n_neighbors: int | None = None,
    concept: str | None = None,
    abbreviate_labels: bool = True,
) -> dict:
    """One 2-D embedding of a cyclic concept. Input [P, d] (value centroids) or [P, T, d] (per-prompt cloud).

    Returns {"output_path", "method", "view", "fidelity": EmbeddingFidelity.to_dict()}.
    """
    _check_method(method)
    if len(value_labels) != np.asarray(points_by_value_or_prompts).shape[0]:
        raise ValueError("value_labels must have one entry per value (first axis of the points).")
    coordinates, value_index, is_cloud, fidelity = _embed_cyclic(points_by_value_or_prompts, method, seed, n_neighbors)
    color = CONCEPT_COLORS.get(concept, DEFAULT_POINT_COLOR)
    figure, axis = plt.subplots(figsize=(4.6, 4.9))
    labels = _draw_cyclic_panel(axis, coordinates, value_index, is_cloud, value_labels, color, highlight_pair,
                                abbreviate_labels)
    x_limits, y_limits = _shared_limits([coordinates], margin_fraction=0.16)
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_aspect("equal")
    _style_axis(axis)
    _axis_labels(axis, method)
    view = "per-prompt cloud" if is_cloud else "value centroids"
    subtitle = f"{view}, n={fidelity.num_points}\n{fidelity.short_label()}\n{_cyclic_reference_label(fidelity)}"
    if method == "umap" and fidelity.num_points < SMALL_SAMPLE_UMAP_THRESHOLD:
        subtitle += "\n" + SMALL_SAMPLE_UMAP_NOTE.format(n=fidelity.num_points)
    axis.set_title(subtitle, fontsize=7, color=TEXT_SECONDARY, loc="left")
    figure.suptitle(title, fontsize=10, color=TEXT_PRIMARY, x=0.02, ha="left")
    figure.tight_layout()
    _repel_overlapping_labels(figure, labels)
    _save(figure, Path(output_path))
    return {"output_path": str(output_path), "method": method, "view": "prompts" if is_cloud else "centroids",
            "fidelity": fidelity.to_dict()}


def plot_cyclic_concept_trajectory_grid(
    steps_and_points: list[tuple[int, np.ndarray]],
    value_labels: list[str],
    method: str,
    highlight_pair: tuple[int, int] | None = None,
    title: str = "",
    output_path: Path | str = "trajectory.png",
    seed: int = 0,
    n_neighbors: int | None = None,
    concept: str | None = None,
    procrustes_align: bool = True,
    num_columns: int = 5,
    abbreviate_labels: bool = True,
) -> list[dict]:
    """Small multiples across checkpoints: one panel per (step, points), same method/parameters/seed, each panel
    Procrustes-aligned to the first (see module docstring); shared axis limits. Returns one record per panel."""
    _check_method(method)
    if not steps_and_points:
        raise ValueError("steps_and_points is empty.")
    embedded = [(step, *_embed_cyclic(points, method, seed, n_neighbors)) for step, points in steps_and_points]
    coordinates_list = [entry[1] for entry in embedded]
    if procrustes_align:
        coordinates_list = align_embeddings_to_first(coordinates_list)
    x_limits, y_limits = _shared_limits(coordinates_list, margin_fraction=0.16)
    num_panels = len(embedded)
    num_columns = max(1, min(num_columns, num_panels))
    num_rows = int(np.ceil(num_panels / num_columns))
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(3.1 * num_columns, 3.35 * num_rows + 0.7),
                                squeeze=False)
    color = CONCEPT_COLORS.get(concept, DEFAULT_POINT_COLOR)
    records, labels = [], []
    for axis, (step, _, value_index, is_cloud, fidelity), coordinates in zip(axes.flat, embedded, coordinates_list):
        labels += _draw_cyclic_panel(axis, coordinates, value_index, is_cloud, value_labels, color, highlight_pair,
                                     abbreviate_labels, label_fontsize=6.5)
        axis.set_xlim(*x_limits)
        axis.set_ylim(*y_limits)
        axis.set_aspect("equal")
        _style_axis(axis)
        stress = f" | S-1 {fidelity.stress_1:.2f}" if fidelity.stress_1 is not None else ""
        axis.set_title(
            f"step {step}\ntrust {fidelity.trustworthiness:.2f}{stress} | RSA {fidelity.rsa_to_original:.2f}\n"
            f"cyc 2-D {fidelity.rsa_embedding_to_reference:.2f} / full {fidelity.rsa_original_to_reference:.2f}",
            fontsize=6.5, color=TEXT_SECONDARY, loc="left",
        )
        records.append({"step": int(step), "method": method, "view": "prompts" if is_cloud else "centroids",
                        "fidelity": fidelity.to_dict()})
    for axis in list(axes.flat)[num_panels:]:
        axis.axis("off")
    first_fidelity = embedded[0][4]
    note = (f"{METHOD_AXIS_NAMES[method]}, each checkpoint embedded separately (seed {seed}); "
            + (f"panels Procrustes-aligned (rotation/reflection) to step {embedded[0][0]}; " if procrustes_align else "")
            + "shared axes. trust = trustworthiness (k=%d), S-1 = Stress-1, RSA = 2-D vs full-d distances, "
              "cyc = cyclic-distance RSA." % first_fidelity.trustworthiness_n_neighbors)
    if method == "umap" and first_fidelity.num_points < SMALL_SAMPLE_UMAP_THRESHOLD:
        note += " " + SMALL_SAMPLE_UMAP_NOTE.format(n=first_fidelity.num_points) + "."
    figure.suptitle(title, fontsize=10, color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.text(0.01, 0.005, note, fontsize=6.5, color=TEXT_SECONDARY, ha="left", va="bottom", wrap=True)
    figure.tight_layout(rect=(0, 0.035, 1, 1))
    _repel_overlapping_labels(figure, labels)
    _save(figure, Path(output_path))
    for record in records:
        record["output_path"] = str(output_path)
    return records


# --------------------------------------------------------------------------- boards

def board_position_colors(board_size: int) -> tuple[np.ndarray, np.ndarray]:
    """RGBA per node_index: (colour by row, colour by column), light = index 0, dark = index N-1."""
    rows, columns = np.divmod(np.arange(board_size * board_size), board_size)
    scale = max(board_size - 1, 1)
    return ROW_RAMP(rows / scale), COLUMN_RAMP(columns / scale)


def _embed_board(node_points: np.ndarray, topology: str, board_size: int, method: str, seed: int,
                 n_neighbors: int | None, n_components: int = 2):
    """Embed the 64 square representations in 2-D (default) or 3-D, with fidelity numbers against board distance."""
    points = np.asarray(node_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != board_size * board_size:
        raise ValueError(f"node_points must be [{board_size * board_size}, d] (got shape {points.shape}).")
    if not np.all(np.isfinite(points)):
        raise ValueError("node_points contain NaN/inf (a square was never observed?).")
    centered = points - points.mean(axis=0, keepdims=True)
    coordinates = embed_points(centered, method, seed=seed, n_neighbors=n_neighbors, n_components=n_components)
    fidelity = embedding_stress_or_trustworthiness(
        centered, coordinates, method=method,
        reference_distance_matrix=compute_geodesic_distance_matrix(topology, board_size).astype(float),
    )
    return coordinates, fidelity


def _draw_board_panel(axis, coordinates: np.ndarray, topology: str, board_size: int, node_colors: np.ndarray,
                      label_corners: bool = True, marker_size: float = 30) -> list:
    seam_edges = set(list_seam_crossing_edges(topology, board_size))
    for u, v in list_undirected_edges(topology, board_size):
        is_seam = (u, v) in seam_edges
        axis.plot(coordinates[[u, v], 0], coordinates[[u, v], 1], color=TEXT_SECONDARY if is_seam else BOARD_EDGE_COLOR,
                  linewidth=0.6, linestyle=(0, (2, 2)) if is_seam else "-", alpha=0.55 if is_seam else 0.9, zorder=1)
    axis.scatter(coordinates[:, 0], coordinates[:, 1], s=marker_size, c=node_colors, edgecolor="white", linewidth=0.9,
                 zorder=3)
    return _label_board_corners(axis, coordinates, board_size) if label_corners else []


def _label_board_corners(axis, coordinates: np.ndarray, board_size: int, merge_fraction: float = 0.08) -> list:
    """Label the four corner squares '(row,col)'. Corners closer than `merge_fraction` of the layout's span (e.g.
    all four on a torus, where they are graph neighbours) share one stacked label so the text never overlaps."""
    last = board_size - 1
    corners = [(0, 0), (0, last), (last, 0), (last, last)]
    nodes = [row * board_size + col for row, col in corners]
    span = max(np.ptp(coordinates, axis=0).max(), 1e-12)
    groups: list[list[int]] = []
    for corner_index, node in enumerate(nodes):
        for group in groups:
            if any(np.linalg.norm(coordinates[node] - coordinates[nodes[other]]) < merge_fraction * span for other in group):
                group.append(corner_index)
                break
        else:
            groups.append([corner_index])
    middle = coordinates.mean(axis=0)
    labels = []
    for group in groups:
        anchor = coordinates[[nodes[i] for i in group]].mean(axis=0)
        direction = anchor - middle
        norm = np.linalg.norm(direction)
        direction = direction / norm if norm > 1e-6 * span else np.array([0.0, 1.0])
        text = "\n".join(f"({corners[i][0]},{corners[i][1]})" for i in group)
        label = axis.annotate(text, tuple(anchor), xytext=tuple(8.0 * direction), textcoords="offset points",
                              ha="left" if direction[0] > 0 else "right", va="bottom" if direction[1] > 0 else "top",
                              fontsize=6, color=TEXT_PRIMARY, linespacing=0.95, path_effects=LABEL_HALO, zorder=4,
                              arrowprops=LEADER_LINE_PROPS)
        label.set_in_layout(False)
        labels.append(label)
    return labels


def _draw_board_key(axis, board_size: int, node_colors: np.ndarray, caption: str) -> None:
    """Small N x N board coloured like the panels (row 0 at the top)."""
    image = node_colors.reshape(board_size, board_size, 4)
    axis.imshow(image, interpolation="nearest")
    last = board_size - 1
    axis.set_xticks([0, last], ["0", str(last)])
    axis.set_yticks([0, last], ["0", str(last)])
    axis.tick_params(labelsize=6, colors=TEXT_SECONDARY, length=0)
    axis.set_xlabel("col", fontsize=6, color=TEXT_SECONDARY, labelpad=1)
    axis.set_ylabel("row", fontsize=6, color=TEXT_SECONDARY, labelpad=1)
    for spine in axis.spines.values():
        spine.set_color(GRID_COLOR)
    axis.set_title(caption, fontsize=7, color=TEXT_PRIMARY)


def _board_edge_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color=BOARD_EDGE_COLOR, linewidth=1.0, label="board edge"),
        Line2D([0], [0], color=TEXT_SECONDARY, linewidth=1.0, linestyle=(0, (2, 2)), label="seam (glued) edge"),
    ]


def _geodesic_reference_label(fidelity: EmbeddingFidelity) -> str:
    return (f"geodesic RSA: 2-D {fidelity.rsa_embedding_to_reference:.2f} / full-d "
            f"{fidelity.rsa_original_to_reference:.2f}")


def plot_board_node_embeddings(
    node_points: np.ndarray,
    topology: str,
    board_size: int,
    method: str,
    title: str = "",
    output_path: Path | str = "board_embedding.png",
    seed: int = 0,
    n_neighbors: int | None = None,
) -> dict:
    """2-D embedding of the N*N node representations (rows indexed by node_index = row * N + col)."""
    _check_method(method)
    coordinates, fidelity = _embed_board(node_points, topology, board_size, method, seed, n_neighbors)
    row_colors, column_colors = board_position_colors(board_size)
    figure = plt.figure(figsize=(9.6, 4.7))
    grid = figure.add_gridspec(2, 3, width_ratios=[1, 1, 0.34], height_ratios=[1, 1])
    panel_axes = [figure.add_subplot(grid[:, 0]), figure.add_subplot(grid[:, 1])]
    x_limits, y_limits = _shared_limits([coordinates])
    labels = []
    for axis, colors, caption in zip(panel_axes, (row_colors, column_colors), ("colour = row", "colour = column")):
        labels += _draw_board_panel(axis, coordinates, topology, board_size, colors)
        axis.set_xlim(*x_limits)
        axis.set_ylim(*y_limits)
        axis.set_aspect("equal")
        _style_axis(axis)
        _axis_labels(axis, method)
        axis.set_title(caption, fontsize=8, color=TEXT_PRIMARY, loc="left")
    _draw_board_key(figure.add_subplot(grid[0, 2]), board_size, row_colors, "key: row")
    key_axis = figure.add_subplot(grid[1, 2])
    _draw_board_key(key_axis, board_size, column_colors, "key: column")
    key_axis.legend(handles=_board_edge_legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.3),
                    frameon=False, fontsize=6)
    figure.suptitle(
        f"{title}\n{topology} {board_size}x{board_size}, n={fidelity.num_points} | {fidelity.short_label()} | "
        f"{_geodesic_reference_label(fidelity)}",
        fontsize=8.5, color=TEXT_PRIMARY, x=0.01, ha="left",
    )
    figure.tight_layout()
    _repel_overlapping_labels(figure, labels)
    _save(figure, Path(output_path))
    return {"output_path": str(output_path), "method": method, "fidelity": fidelity.to_dict()}


def plot_board_node_trajectory_grid(
    steps_and_node_points: list[tuple[int, np.ndarray]],
    topology: str,
    board_size: int,
    method: str,
    title: str = "",
    output_path: Path | str = "board_trajectory.png",
    seed: int = 0,
    n_neighbors: int | None = None,
    procrustes_align: bool = True,
    num_columns: int = 6,
) -> list[dict]:
    """Small multiples across checkpoints. Each band of panels is two rows: colour = row (top) and colour = column
    (bottom), same embedding. Panels are Procrustes-aligned to the first checkpoint; shared axis limits."""
    _check_method(method)
    if not steps_and_node_points:
        raise ValueError("steps_and_node_points is empty.")
    embedded = [(step, *_embed_board(points, topology, board_size, method, seed, n_neighbors))
                for step, points in steps_and_node_points]
    coordinates_list = [entry[1] for entry in embedded]
    if procrustes_align:
        coordinates_list = align_embeddings_to_first(coordinates_list)
    x_limits, y_limits = _shared_limits(coordinates_list)
    row_colors, column_colors = board_position_colors(board_size)
    num_panels = len(embedded)
    num_columns = max(1, min(num_columns, num_panels))
    num_bands = int(np.ceil(num_panels / num_columns))
    figure, axes = plt.subplots(2 * num_bands, num_columns, figsize=(2.75 * num_columns, 2.75 * 2 * num_bands + 0.9),
                                squeeze=False)
    records, labels = [], []
    for panel_index, ((step, _, fidelity), coordinates) in enumerate(zip(embedded, coordinates_list)):
        band, column = divmod(panel_index, num_columns)
        for sub_row, colors in enumerate((row_colors, column_colors)):
            axis = axes[2 * band + sub_row, column]
            labels += _draw_board_panel(axis, coordinates, topology, board_size, colors, label_corners=True,
                                        marker_size=16)
            axis.set_xlim(*x_limits)
            axis.set_ylim(*y_limits)
            axis.set_aspect("equal")
            _style_axis(axis)
            if column == 0:
                axis.set_ylabel("colour = row" if sub_row == 0 else "colour = column", fontsize=7, color=TEXT_PRIMARY)
        stress = f" | S-1 {fidelity.stress_1:.2f}" if fidelity.stress_1 is not None else ""
        axes[2 * band, column].set_title(
            f"step {step}\ntrust {fidelity.trustworthiness:.2f}{stress} | RSA {fidelity.rsa_to_original:.2f}\n"
            f"geo 2-D {fidelity.rsa_embedding_to_reference:.2f} / full {fidelity.rsa_original_to_reference:.2f}",
            fontsize=6.5, color=TEXT_SECONDARY, loc="left",
        )
        records.append({"step": int(step), "method": method, "fidelity": fidelity.to_dict()})
    for panel_index in range(num_panels, num_bands * num_columns):
        band, column = divmod(panel_index, num_columns)
        axes[2 * band, column].axis("off")
        axes[2 * band + 1, column].axis("off")
    note = (f"{topology} {board_size}x{board_size}. {METHOD_AXIS_NAMES[method]}, each checkpoint embedded separately "
            f"(seed {seed}); "
            + (f"Procrustes-aligned (rotation/reflection) to step {embedded[0][0]}; " if procrustes_align else "")
            + "shared axes. Light = row/col 0, dark = row/col %d; dashed = seam (glued) edge. trust = "
              "trustworthiness (k=%d), S-1 = Stress-1, RSA = 2-D vs full-d, geo = graph-geodesic RSA."
            % (board_size - 1, embedded[0][2].trustworthiness_n_neighbors))
    figure.suptitle(title, fontsize=10, color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.text(0.01, 0.005, note, fontsize=6.5, color=TEXT_SECONDARY, ha="left", va="bottom", wrap=True)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    _repel_overlapping_labels(figure, labels)
    _save(figure, Path(output_path))
    for record in records:
        record["output_path"] = str(output_path)
    return records
