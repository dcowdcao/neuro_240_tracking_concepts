"""Static figures for Step 0 (matplotlib PNGs).

Design choices (dataviz skill): concept identity is shown by direct text labels, not by color. The thin
grey line connects values in their TRUE cyclic order, so a circle shows up as a non-self-intersecting loop.
One categorical hue per concept (months = slot 1 blue, days = slot 2 orange). There is one y-scale per
panel, and the grid is recessive.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CONCEPT_COLORS = {"months": "#2a78d6", "days_of_week": "#eb6834"}
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#e4e3df"


def _style_axis(axis) -> None:
    axis.grid(True, color=GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        axis.spines[spine].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=7)


def plot_top2_pca_grid(
    pca_coordinates_by_site: dict[str, np.ndarray],
    explained_variance_by_site: dict[str, tuple[float, float]],
    value_labels: list[str],
    concept: str,
    output_path: Path,
    title: str,
) -> None:
    """One panel per site: centroids in PC1-PC2, labelled, joined in true cyclic order."""
    sites = list(pca_coordinates_by_site)
    num_columns = 5
    num_rows = int(np.ceil(len(sites) / num_columns))
    figure, axes = plt.subplots(num_rows, num_columns, figsize=(3.0 * num_columns, 3.0 * num_rows), squeeze=False)
    color = CONCEPT_COLORS.get(concept, "#2a78d6")
    for axis, site in zip(axes.flat, sites):
        coordinates = pca_coordinates_by_site[site]
        loop = np.vstack([coordinates, coordinates[:1]])
        axis.plot(loop[:, 0], loop[:, 1], color=TEXT_SECONDARY, linewidth=0.8, alpha=0.6, zorder=1)
        axis.scatter(coordinates[:, 0], coordinates[:, 1], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=2)
        for (x, y), label in zip(coordinates, value_labels):
            axis.annotate(label[:3], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=7, color=TEXT_PRIMARY)
        pc1, pc2 = explained_variance_by_site[site]
        axis.set_title(f"{site}  (PC1+2 = {100 * (pc1 + pc2):.0f}% var)", fontsize=8, color=TEXT_PRIMARY)
        axis.set_aspect("equal", adjustable="datalim")
        _style_axis(axis)
    for axis in list(axes.flat)[len(sites):]:
        axis.axis("off")
    figure.suptitle(title, fontsize=11, color=TEXT_PRIMARY)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def plot_metric_by_site(
    sites: list[str],
    values_by_concept: dict[str, list[float]],
    ylabel: str,
    output_path: Path,
    title: str,
    reference_line: float | None = None,
    reference_label: str | None = None,
) -> None:
    """Line plot of one metric across residual-stream sites, one line per concept (direct-labelled)."""
    figure, axis = plt.subplots(figsize=(7, 3.2))
    x_positions = np.arange(len(sites))
    for concept, values in values_by_concept.items():
        color = CONCEPT_COLORS.get(concept, "#2a78d6")
        axis.plot(x_positions, values, color=color, linewidth=2, marker="o", markersize=5, label=concept)
        axis.annotate(concept, (x_positions[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                      fontsize=8, color=TEXT_PRIMARY, va="center")
    if reference_line is not None:
        axis.axhline(reference_line, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
        if reference_label:
            axis.annotate(reference_label, (0, reference_line), xytext=(2, 3), textcoords="offset points",
                          fontsize=7, color=TEXT_SECONDARY)
    axis.set_xticks(x_positions, sites, rotation=45, ha="right")
    axis.set_ylabel(ylabel, fontsize=8, color=TEXT_PRIMARY)
    axis.set_title(title, fontsize=10, color=TEXT_PRIMARY)
    axis.legend(frameon=False, fontsize=7, loc="best")
    _style_axis(axis)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
