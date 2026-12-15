"""Summary figure `pythia_month_circle_formation`: the month circle forming during Pythia-160m pretraining.

All 154 public pretraining checkpoints of EleutherAI/pythia-160m, residual stream after layer 7 (site "L7").

Panel A reads results/manifold_trajectories/pythia_160m_pretraining_calendar_circles/months.json
    (embeddings["centroids|L7|pca"]["frames"]: top-2 PCA of the 12 month centroids, fitted at each checkpoint on its
    own) at steps 512, 1,000 and 143,000.
Panel B reads results/pythia_160m_pretraining_calendar_circles/geometry_metrics_by_checkpoint.jsonl
    (concepts.months.sites.L7.rho_cyclic) and behaviour_by_checkpoint.jsonl
    (concepts.months.sequence_continuation.exact_match).

Writes figures/summary/pythia_month_circle_formation.pdf and .png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figure_style as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RESULTS_DIRECTORY = style.REPOSITORY_ROOT / "results"
METRICS_DIRECTORY = RESULTS_DIRECTORY / "pythia_160m_pretraining_calendar_circles"
MONTH_TRAJECTORY_PATH = (RESULTS_DIRECTORY / "manifold_trajectories" / "pythia_160m_pretraining_calendar_circles"
                         / "months.json")
SITE_LABEL = "L7"
SNAPSHOT_STEPS = [512, 1000, 143000]
CIRCLE_FORMATION_STEP = 1000
ACCURACY_THRESHOLD = 0.90
CONCEPT_COLORS = {"months": style.BLUE, "days_of_week": style.VERMILLION, "number_words": style.GRAY}
CONCEPT_LABELS = {"months": "months", "days_of_week": "days of week", "number_words": "number words"}


def read_jsonl_by_step(path: Path) -> dict[int, dict]:
    with open(path) as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return {int(record["step"]): record for record in records}


def format_step_axis(axis) -> None:
    """Symlog step axis: step 0 at the origin, steps 1-512 and 1,000-143,000 both spread out."""
    axis.set_xscale("symlog", linthresh=1, linscale=0.35)
    axis.set_xlim(-0.3, 200000)
    axis.set_xticks([0, 1, 10, 100, 1000, 10000, 100000])
    axis.set_xticklabels(["0", "1", "10", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    axis.minorticks_off()
    axis.set_xlabel("pretraining step")


def main() -> None:
    style.apply_style()
    geometry_by_step = read_jsonl_by_step(METRICS_DIRECTORY / "geometry_metrics_by_checkpoint.jsonl")
    behaviour_by_step = read_jsonl_by_step(METRICS_DIRECTORY / "behaviour_by_checkpoint.jsonl")
    steps = sorted(geometry_by_step)
    assert steps == sorted(behaviour_by_step) and len(steps) == 154, len(steps)

    def site_metric(concept: str, field: str) -> np.ndarray:
        return np.array([geometry_by_step[step]["concepts"][concept]["sites"][SITE_LABEL][field] for step in steps])

    month_cyclic_fit = site_metric("months", "rho_cyclic")
    month_continuation_accuracy = np.array(
        [behaviour_by_step[step]["concepts"]["months"]["sequence_continuation"]["exact_match"] for step in steps])
    first_accurate_step = steps[int(np.argmax(month_continuation_accuracy >= ACCURACY_THRESHOLD))]

    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 2.3))
    outer_grid = figure.add_gridspec(1, 2, width_ratios=[1.75, 1.0], wspace=0.16,
                                     left=0.01, right=0.995, top=0.84, bottom=0.15)

    # ---- Panel A: month centroids in their own top-2 PCA plane at three checkpoints.
    with open(MONTH_TRAJECTORY_PATH) as handle:
        month_trajectory = json.load(handle)
    month_names = month_trajectory["labels"]
    pca_frames = month_trajectory["embeddings"][f"centroids|{SITE_LABEL}|pca"]["frames"]
    month_colors = plt.get_cmap("twilight")(np.arange(12) / 12.0)
    snapshot_grid = outer_grid[0].subgridspec(1, 3, wspace=0.08)
    for snapshot_index, snapshot_step in enumerate(SNAPSHOT_STEPS):
        axis = figure.add_subplot(snapshot_grid[snapshot_index])
        coordinates = np.array(pca_frames[month_trajectory["steps"].index(snapshot_step)], dtype=float)
        coordinates -= coordinates.mean(axis=0)
        coordinates /= np.abs(coordinates).max()
        closed_loop = np.vstack([coordinates, coordinates[:1]])
        axis.plot(closed_loop[:, 0], closed_loop[:, 1], color=style.GRAY, linewidth=0.5, zorder=1)
        axis.scatter(coordinates[:, 0], coordinates[:, 1], c=month_colors, s=16, edgecolors="#333333",
                     linewidths=0.35, zorder=2)
        is_final_snapshot = snapshot_index == len(SNAPSHOT_STEPS) - 1
        if is_final_snapshot:
            for month_name, (x_value, y_value) in zip(month_names, coordinates):
                direction = np.array([x_value, y_value]) / max(np.hypot(x_value, y_value), 1e-9)
                axis.annotate(month_name[:3], (x_value, y_value), xytext=tuple(6.5 * direction),
                              textcoords="offset points", ha="center", va="center", fontsize=4.6, color="#333333")
        axis_limit = 1.42 if is_final_snapshot else 1.22
        axis.set_xlim(-axis_limit, axis_limit)
        axis.set_ylim(-axis_limit, axis_limit)
        axis.set_aspect("equal", adjustable="box")
        axis.set_anchor("N")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(True)
        cyclic_fit_here = month_cyclic_fit[steps.index(snapshot_step)]
        axis.set_xlabel(f"step {snapshot_step:,}\n" + rf"cyclic RSA {cyclic_fit_here:.2f}", fontsize=5.5, labelpad=3)
        if snapshot_index == 0:
            style.panel_label(axis, "A", x_offset=0.0, y_offset=1.05)
            axis.text(0.2, 1.065, "month centroids, layer 7, PCA", transform=axis.transAxes, fontsize=5.5,
                      color="#333333", ha="left", va="bottom")

    # ---- Panel B: months, cyclic RSA and sequence-continuation accuracy against step.
    axis = figure.add_subplot(outer_grid[1])
    axis.plot(steps, month_cyclic_fit, color=style.BLUE, label=r"cyclic RSA ($\rho$)")
    axis.plot(steps, month_continuation_accuracy, color=style.ORANGE, linestyle="--", label="continuation accuracy")
    for marked_step, marker_text, text_alignment, text_offset, text_height in [
            (CIRCLE_FORMATION_STEP, "circle forms\n(step 1,000)", "right", 0.80, 0.97),
            (first_accurate_step, f"acc. ≥ 0.90\n(step {first_accurate_step:,})", "left", 1.25, 0.20)]:
        axis.axvline(marked_step, color="#555555", linestyle=":", linewidth=0.6, zorder=1)
        axis.text(marked_step * text_offset, text_height, marker_text, fontsize=4.8, color="#555555", ha=text_alignment,
                  va="top", linespacing=1.0)
    format_step_axis(axis)
    axis.set_ylim(-0.08, 1.05)
    axis.set_ylabel("months: RSA or accuracy")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, borderaxespad=0.2, labelspacing=0.2)
    style.panel_label(axis, "B", x_offset=-0.2, y_offset=1.06)

    print("saved", style.save_figure(figure, "pythia_month_circle_formation"))
    for check_step in [512, 1000, 2000, 3000, 10000, 143000]:
        index = steps.index(check_step)
        print(check_step, "months cyclic", round(float(month_cyclic_fit[index]), 3), "accuracy",
              round(float(month_continuation_accuracy[index]), 3))
    print("first step with accuracy >= 0.90:", first_accurate_step,
          "| max accuracy through step 3000:", month_continuation_accuracy[: steps.index(3000) + 1].max())
    for concept in CONCEPT_COLORS:
        difference = site_metric(concept, "rho_cyclic") - site_metric(concept, "rho_linear")
        print(concept, "final cyclic", round(float(site_metric(concept, "rho_cyclic")[-1]), 3), "linear",
              round(float(site_metric(concept, "rho_linear")[-1]), 3), "difference range",
              round(float(difference.min()), 3), round(float(difference.max()), 3),
              "at 512/1000:", round(float(difference[steps.index(512)]), 3),
              round(float(difference[steps.index(1000)]), 3))


if __name__ == "__main__":
    main()
