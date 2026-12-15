"""Summary figure `mod13_no_ring_gpt2`: GPT-2 small learns addition mod 13 without forming a ring.

Inputs (all read-only):
  Panel A  data/modular_arithmetic_runs/main__mod13__<method>__seed<k>/behaviour_by_checkpoint.jsonl
           fields `exact_match__trained_facts__test_frames` (trained sums, held-out wordings) and
           `exact_match__held_out_facts__test_frames` (held-out sums), 12 mod13 runs, 46 checkpoints each.
  Panel B  data/modular_arithmetic_runs/main__mod13__<method>__seed<k>/geometry_metrics_by_checkpoint.jsonl
           block `primary_site__task_context` (L7 = blocks.6.hook_resid_post, task-context prompts), fields
           `max_ring_rho` (cyclic RSA, best over step sizes) and `rho_number_line`, same 12 runs.
  Panel C  results/manifold_trajectories/modular_arithmetic/main__mod13__full__seed0.json
           entry embeddings["task_context|blocks.6.hook_resid_post|centroids|pca"]["frames"], last frame
           (step 3,000): top-2 PCA coordinates of the 13 number centroids.

Output: figures/summary/mod13_no_ring_gpt2.pdf and .png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figure_style as style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

MODULUS = 13
RUNS_DIRECTORY = style.REPOSITORY_ROOT / "data" / "modular_arithmetic_runs"
TRAJECTORY_DIRECTORY = style.REPOSITORY_ROOT / "results" / "manifold_trajectories" / "modular_arithmetic"
METHODS = ["lora4", "lora16", "lora64", "full"]
SEEDS = [0, 1, 2]
MOD13_RUN_NAMES = [f"main__mod13__{method}__seed{seed}" for method in METHODS for seed in SEEDS]
REPRESENTATIVE_RUN_NAME = "main__mod13__full__seed0"
TRAINED_ACCURACY_FIELD = "exact_match__trained_facts__test_frames"
HELD_OUT_ACCURACY_FIELD = "exact_match__held_out_facts__test_frames"
GEOMETRY_BLOCK = "primary_site__task_context"
EMBEDDING_KEY = "task_context|blocks.6.hook_resid_post|centroids|pca"


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_runs_by_step() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return the shared step grid and, per quantity, an array of shape (n_runs, n_checkpoints)."""
    quantities: dict[str, list[list[float]]] = {"trained": [], "held_out": [], "ring": [], "line": []}
    shared_steps = None
    for run_name in MOD13_RUN_NAMES:
        behaviour_rows = read_jsonl(RUNS_DIRECTORY / run_name / "behaviour_by_checkpoint.jsonl")
        geometry_rows = read_jsonl(RUNS_DIRECTORY / run_name / "geometry_metrics_by_checkpoint.jsonl")
        steps = [row["step"] for row in behaviour_rows]
        assert steps == [row["step"] for row in geometry_rows], run_name
        assert shared_steps is None or steps == shared_steps, run_name
        shared_steps = steps
        quantities["trained"].append([row[TRAINED_ACCURACY_FIELD] for row in behaviour_rows])
        quantities["held_out"].append([row[HELD_OUT_ACCURACY_FIELD] for row in behaviour_rows])
        quantities["ring"].append([row[GEOMETRY_BLOCK]["max_ring_rho"] for row in geometry_rows])
        quantities["line"].append([row[GEOMETRY_BLOCK]["rho_number_line"] for row in geometry_rows])
    return np.array(shared_steps), {name: np.array(values) for name, values in quantities.items()}


def plot_mean_with_min_max_band(axis, steps, values_by_run, color, linestyle, label):
    axis.fill_between(steps, values_by_run.min(axis=0), values_by_run.max(axis=0), color=color, alpha=0.2, linewidth=0)
    axis.plot(steps, values_by_run.mean(axis=0), color=color, linestyle=linestyle, label=label)


def format_step_axis(axis):
    """Symlog x axis: linear from step 0 to 10, logarithmic afterwards, so early checkpoints are visible."""
    axis.set_xscale("symlog", linthresh=10, linscale=0.35)
    axis.set_xlim(0, 3000)
    axis.set_xticks([0, 10, 100, 1000, 3000])
    axis.set_xticklabels(["0", "10", "100", "1,000", "3,000"])
    axis.minorticks_off()
    axis.set_xlabel("training step")


def main() -> None:
    style.apply_style()
    steps, values = load_runs_by_step()
    number_of_runs = values["trained"].shape[0]

    figure, (accuracy_axis, geometry_axis, centroid_axis) = plt.subplots(
        1, 3, figsize=(style.TEXT_WIDTH_INCHES, 2.25), gridspec_kw={"width_ratios": [1.0, 1.0, 0.9]})
    figure.subplots_adjust(left=0.06, right=0.995, top=0.90, bottom=0.27, wspace=0.34)
    legend_options = dict(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, columnspacing=1.2, borderaxespad=0)

    # Panel A: accuracy against training step.
    plot_mean_with_min_max_band(accuracy_axis, steps, values["trained"], style.BLUE, "-",
                                "trained sums, held-out wordings")
    plot_mean_with_min_max_band(accuracy_axis, steps, values["held_out"], style.VERMILLION, "--", "held-out sums")
    style.chance_line(accuracy_axis, 1 / MODULUS, label="")
    # The chance label sits under the line at the right, where no curve passes.
    accuracy_axis.text(0.98, 1 / MODULUS - 0.012, "chance (1/13)", transform=accuracy_axis.get_yaxis_transform(),
                       fontsize=5, color=style.GRAY, ha="right", va="top")
    format_step_axis(accuracy_axis)
    accuracy_axis.set_ylim(-0.02, 1.04)
    accuracy_axis.set_ylabel("exact-match accuracy")
    accuracy_axis.legend(**legend_options)
    style.panel_label(accuracy_axis, "A")

    # Panel B: ring and line correlation at L7 against training step.
    plot_mean_with_min_max_band(geometry_axis, steps, values["line"], style.ORANGE, "-", "line correlation")
    plot_mean_with_min_max_band(geometry_axis, steps, values["ring"], style.GREEN, "-", "ring correlation (cyclic RSA)")
    format_step_axis(geometry_axis)
    geometry_axis.set_ylim(0.0, 1.0)
    geometry_axis.set_ylabel(r"Spearman $\rho$ (L7 centroid distances)")
    geometry_axis.legend(**legend_options)
    style.panel_label(geometry_axis, "B")

    # Panel C: the 13 number centroids at step 3,000 for one representative run.
    with open(TRAJECTORY_DIRECTORY / f"{REPRESENTATIVE_RUN_NAME}.json") as handle:
        trajectory = json.load(handle)
    assert trajectory["steps"][-1] == 3000
    centroid_coordinates = np.array(trajectory["embeddings"][EMBEDDING_KEY]["frames"][-1])
    assert centroid_coordinates.shape == (MODULUS, 2)
    numbers = np.arange(MODULUS)
    centroid_axis.plot(centroid_coordinates[:, 0], centroid_coordinates[:, 1], color=style.GRAY, linewidth=0.6, zorder=2)
    centroid_axis.scatter(centroid_coordinates[:, 0], centroid_coordinates[:, 1], c=numbers, cmap="viridis", s=20,
                          edgecolors="white", linewidths=0.4, zorder=3)
    # Number labels sit just outside the curve (pushed away from the mean of the centroids); the two close pairs
    # (3, 4) and (8, 9) and the points near the axis or the joining line get hand-set offsets.
    label_offset_points_overrides = {3: (-6.0, -3.0), 4: (0.0, 6.5), 5: (2.0, 7.0), 8: (7.0, -3.5), 9: (7.0, 3.0),
                                     10: (7.5, 1.0), 11: (8.0, 2.0)}
    centre_of_centroids = centroid_coordinates.mean(axis=0)
    for number, coordinates in zip(numbers, centroid_coordinates):
        outward_direction = (coordinates - centre_of_centroids) / np.linalg.norm(coordinates - centre_of_centroids)
        label_offset_points = label_offset_points_overrides.get(int(number), tuple(6.5 * outward_direction))
        centroid_axis.annotate(str(number), coordinates, xytext=label_offset_points, textcoords="offset points",
                               ha="center", va="center", fontsize=5.5, color="#222222", zorder=4)
    centroid_axis.set_aspect("equal", adjustable="datalim")
    centroid_axis.margins(0.16)
    centroid_axis.set_xlabel("PC 1")
    centroid_axis.set_ylabel("PC 2")
    centroid_axis.text(0.5, -0.24, "full FT, seed 0, L7, step 3,000; gray line joins n to n+1",
                       transform=centroid_axis.transAxes, ha="center", va="top", fontsize=5.5, color="#222222")
    style.panel_label(centroid_axis, "C")

    pdf_path = style.save_figure(figure, "mod13_no_ring_gpt2")

    # Numbers behind the figure, for the caption and for checking against the decision report.
    print(f"saved {pdf_path} (+ .png); n runs per curve = {number_of_runs}; checkpoints = {len(steps)}")
    for name in ["trained", "held_out", "ring", "line"]:
        first, last = values[name][:, 0], values[name][:, -1]
        print(f"{name:9s} step 0: mean {first.mean():.3f} [{first.min():.3f}, {first.max():.3f}]   "
              f"step 3000: mean {last.mean():.3f} [{last.min():.3f}, {last.max():.3f}]")
    difference = values["ring"] - values["line"]
    print(f"ring - line at step 3000: [{difference[:, -1].min():.3f}, {difference[:, -1].max():.3f}]; "
          f"max over all runs and checkpoints: {difference.max():.3f}")
    print(f"smallest gap between band edges (min line - max ring) over checkpoints: "
          f"{(values['line'].min(axis=0) - values['ring'].max(axis=0)).min():.3f}")


if __name__ == "__main__":
    main()
