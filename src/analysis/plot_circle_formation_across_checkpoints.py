"""Figures for pre-registration 05: geometry and behaviour of each concept across pretraining checkpoints.

  circle_formation_and_behaviour_curves.png   one row per concept; three panels, each with ONE y-scale:
                                              fit to a circle vs a line | held-out probe error | behaviour
  cyclic_fit_by_site_and_checkpoint.png       one heatmap per concept: site (rows) x checkpoint (columns)
  language_model_loss_across_checkpoints.png  WikiText-2 validation loss

Style (dataviz skill; same palette as src/analysis/manifold_trajectory_videos.py): series colours in a fixed order
(blue, orange, purple), a legend plus a direct label at the line end, recessive grid, no dual axes. The heatmap shows
a signed correlation, so it uses a diverging map with a neutral midpoint at 0. The step axis is symmetric-log so
steps 0, 1, 2, ... 512 and 1,000 ... 143,000 are all visible.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.analysis.plot_calendar_circle_figures import GRID_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, _style_axis  # noqa: E402

SERIES_COLORS = ("#2a6fdb", "#e8710a", "#8e44ad")  # blue, orange, purple (validated order used by the videos)
SIGNED_CORRELATION_COLORMAP = LinearSegmentedColormap.from_list(
    "orange_grey_blue", ["#7a2e0e", "#eb6834", "#f0efec", "#3987e5", "#0d366b"]
)
CONCEPT_TITLES = {"months": "Months (12)", "days_of_week": "Days of the week (7)", "number_words": "Number words (control)"}
STEP_TICKS = (0, 1, 10, 100, 1000, 10000, 100000)
STEP_TICK_LABELS = ("0", "1", "10", "100", "1k", "10k", "100k")


def use_symmetric_log_step_axis(axis, steps: list[int]) -> None:
    axis.set_xscale("symlog", linthresh=1, linscale=0.5)
    axis.set_xlim(-0.3, max(steps) * 1.25)
    axis.set_xticks(STEP_TICKS, STEP_TICK_LABELS)
    axis.minorticks_off()
    axis.set_xlabel("pretraining step", fontsize=8, color=TEXT_SECONDARY)


def _line_with_end_label(axis, steps, values, color, label, linestyle="-") -> None:
    axis.plot(steps, values, color=color, linewidth=2, linestyle=linestyle, marker="o", markersize=2.5, label=label)


def _event_line(axis, step: int | None, text: str) -> None:
    if step is None:
        return
    axis.axvline(step, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    axis.annotate(f"{text} {step:,}", (step, 1.0), xycoords=("data", "axes fraction"), xytext=(-3, -3),
                  textcoords="offset points", fontsize=7, color=TEXT_SECONDARY, ha="right", va="top", rotation=90)


def plot_circle_formation_and_behaviour_curves(summary: dict, geometry: dict, behaviour: dict, output_path: Path,
                                               model_name: str) -> None:
    steps, primary = summary["steps"], summary["primary_site_label"]
    concepts = list(summary["concepts"])
    figure, axes = plt.subplots(len(concepts), 3, figsize=(13.5, 3.3 * len(concepts) + 0.6), squeeze=False)
    for row, concept in enumerate(concepts):
        result = summary["concepts"][concept]
        site = [geometry[step]["concepts"][concept]["sites"][primary] for step in steps]
        continuation = [behaviour[step]["concepts"][concept]["sequence_continuation"] for step in steps]
        is_circle = np.array([entry["tests"]["is_circle"] for entry in site], dtype=bool)

        fit_axis, probe_axis, behaviour_axis = axes[row]
        rho_cyclic = np.array([entry["rho_cyclic"] for entry in site])
        _line_with_end_label(fit_axis, steps, rho_cyclic, SERIES_COLORS[0], "fit to a circle (cyclic RSA)")
        _line_with_end_label(fit_axis, steps, [entry["rho_linear"] for entry in site], SERIES_COLORS[1],
                             "fit to a line (linear RSA)", linestyle="--")
        circle_steps = np.array(steps)[is_circle]
        fit_axis.scatter(circle_steps, np.full(len(circle_steps), 1.04), marker="|", s=40, color=TEXT_PRIMARY,
                         linewidth=1.2, label="checkpoint passes C1+C2+C3", clip_on=False, zorder=5)
        fit_axis.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
        fit_axis.set_ylim(-0.6, 1.08)
        fit_axis.set_ylabel("Spearman rho", fontsize=8, color=TEXT_SECONDARY)
        _event_line(fit_axis, result["formation_step_F"], "formation step")
        fit_axis.set_title(f"{CONCEPT_TITLES.get(concept, concept)}: geometry at {primary}", fontsize=9.5,
                           color=TEXT_PRIMARY, loc="left", fontweight="bold")

        _line_with_end_label(probe_axis, steps, [entry["c3_mean_angular_error_degrees"] for entry in site],
                             SERIES_COLORS[0], "held-out value's angle error")
        probe_axis.axhline(45, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
        probe_axis.annotate("pass below 45 deg", (0, 45), xytext=(4, 3), textcoords="offset points", fontsize=7,
                            color=TEXT_SECONDARY)
        probe_axis.set_ylim(0, 180)
        probe_axis.set_ylabel("degrees", fontsize=8, color=TEXT_SECONDARY)
        probe_axis.set_title("circular probe on a held-out value (C3)", fontsize=9, color=TEXT_PRIMARY, loc="left")

        _line_with_end_label(behaviour_axis, steps, [entry["exact_match"] for entry in continuation], SERIES_COLORS[0],
                             "sequence continuation, exact match")
        _line_with_end_label(behaviour_axis, steps, [entry["mean_probability_of_correct_token"] for entry in continuation],
                             SERIES_COLORS[1], "probability of the correct next value")
        _line_with_end_label(behaviour_axis, steps,
                             [behaviour[step]["concepts"][concept]["category_probability"] for step in steps],
                             SERIES_COLORS[2], "probability of any value of the concept in its slot")
        behaviour_axis.axhline(0.9, color=TEXT_SECONDARY, linewidth=1, linestyle=":")
        behaviour_axis.set_ylim(-0.03, 1.08)
        behaviour_axis.set_ylabel("accuracy / probability", fontsize=8, color=TEXT_SECONDARY)
        _event_line(behaviour_axis, result["behaviour_step_A"], "behaviour step")
        behaviour_axis.set_title('behaviour ("A, B, C," -> next value)', fontsize=9, color=TEXT_PRIMARY, loc="left")

        for axis in axes[row]:
            use_symmetric_log_step_axis(axis, steps)
            _style_axis(axis)
            if row == 0:
                axis.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.1), borderaxespad=0)
    note = "INTERIM: " if summary["interim"] else ""
    figure.suptitle(f"{note}{model_name}: when do ordered concepts become circles? "
                    f"({len(steps)} checkpoints, step axis symmetric-log)", fontsize=11.5, color=TEXT_PRIMARY,
                    x=0.01, ha="left", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_cyclic_fit_by_site_and_checkpoint(summary: dict, geometry: dict, output_path: Path, model_name: str) -> None:
    steps, site_labels = summary["steps"], summary["site_labels"]
    concepts = list(summary["concepts"])
    figure, axes = plt.subplots(len(concepts), 1, figsize=(13.5, 2.7 * len(concepts) + 0.8), squeeze=False)
    tick_positions = [index for index, step in enumerate(steps) if step in (0, 8, 64, 512) or (step >= 1000 and step % 20000 == 0)
                      or step in (1000, 5000, 10000, 143000)]
    image = None
    for axis, concept in zip(axes[:, 0], concepts):
        grid = np.array([[geometry[step]["concepts"][concept]["sites"][label]["rho_cyclic"] for step in steps]
                         for label in site_labels])
        image = axis.imshow(grid, aspect="auto", cmap=SIGNED_CORRELATION_COLORMAP, vmin=-0.9, vmax=0.9,
                            interpolation="nearest", origin="lower")
        axis.set_yticks(range(len(site_labels)), site_labels, fontsize=7, color=TEXT_SECONDARY)
        axis.set_xticks(tick_positions, [f"{steps[i]:,}" for i in tick_positions], fontsize=7, color=TEXT_SECONDARY,
                        rotation=45, ha="right")
        axis.set_title(f"{CONCEPT_TITLES.get(concept, concept)}: cyclic RSA of the value centroids", fontsize=9.5,
                       color=TEXT_PRIMARY, loc="left", fontweight="bold")
        for spine in axis.spines.values():
            spine.set_color(GRID_COLOR)
    axes[-1, 0].set_xlabel("pretraining step (one column per analyzed checkpoint; not to scale)", fontsize=8,
                           color=TEXT_SECONDARY)
    figure.suptitle(f"{'INTERIM: ' if summary['interim'] else ''}{model_name}: where and when the cyclic order appears "
                    "(site x checkpoint)", fontsize=11.5, color=TEXT_PRIMARY, x=0.01, ha="left", fontweight="bold")
    figure.tight_layout(rect=(0, 0, 0.93, 0.96))
    colorbar_axis = figure.add_axes((0.945, 0.2, 0.012, 0.6))
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_label("Spearman rho vs cyclic distance", fontsize=8, color=TEXT_SECONDARY)
    colorbar.ax.tick_params(labelsize=7, colors=TEXT_SECONDARY)
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_language_model_loss(summary: dict, behaviour: dict, output_path: Path, model_name: str) -> None:
    steps = summary["steps"]
    figure, axis = plt.subplots(figsize=(6.5, 3.2))
    axis.plot(steps, [behaviour[step]["wikitext2_validation_loss"] for step in steps], color=SERIES_COLORS[0],
              linewidth=2, marker="o", markersize=2.5)
    use_symmetric_log_step_axis(axis, steps)
    axis.set_ylabel("cross-entropy (nats per token)", fontsize=8, color=TEXT_SECONDARY)
    axis.set_title(f"{model_name}: WikiText-2 validation loss", fontsize=10, color=TEXT_PRIMARY, loc="left",
                   fontweight="bold")
    _style_axis(axis)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_all_formation_figures(summary: dict, geometry: dict, behaviour: dict, figure_directory: Path, model_name: str) -> None:
    figure_directory.mkdir(parents=True, exist_ok=True)
    plot_circle_formation_and_behaviour_curves(
        summary, geometry, behaviour, figure_directory / "circle_formation_and_behaviour_curves.png", model_name)
    plot_cyclic_fit_by_site_and_checkpoint(
        summary, geometry, figure_directory / "cyclic_fit_by_site_and_checkpoint.png", model_name)
    plot_language_model_loss(summary, behaviour, figure_directory / "language_model_loss_across_checkpoints.png", model_name)
