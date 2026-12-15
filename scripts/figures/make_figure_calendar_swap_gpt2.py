"""Summary figure `calendar_swap_gpt2`: fine-tuning GPT-2 small on a calendar with April and August swapped.

Inputs (all read-only):

  Panel A (month circle before / after, one run)
      results/manifold_trajectories/gate/seeds__T-lora64__april_august__seed0.json
      -> concepts.months.embeddings["centroids|pca"].frames  (12 month centroids, top-2 PCA of layer 7, each
         checkpoint Procrustes-aligned to the previous one); frame at step 0 (base model) and at best_step.

  Panels B, C, D (per-run values at each run's analysis checkpoint, layer 7 = blocks.6.hook_resid_post)
      results/gate_decision/decision.json -> arms.april_august.per_run_L7[*]
        B: "S"                                   (swap score)
        C: "rho_cyclic_all"                      (cyclic RSA of the 12 months)
        D: behaviour.test_critical_exact_match   (treatments: held-out swapped-calendar critical items)
           behaviour.real_calendar_test_exact_match (real-calendar controls: held-out real-calendar items)
      Base-model values (step 0, identical in every run) come from the Panel A trajectory file:
        concepts.months.metrics[0].cyclic_fit_all and .real_calendar_test_exact_match

Outputs: figures/summary/calendar_swap_gpt2.pdf and .png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import (  # noqa: E402
    GRAY, LIGHT_GRAY, METHOD_COLORS, METHOD_LABELS, ORANGE, PURPLE, REPOSITORY_ROOT, TEXT_WIDTH_INCHES,
    apply_style, panel_label, save_figure,
)

DECISION_JSON_PATH = REPOSITORY_ROOT / "results" / "gate_decision" / "decision.json"
REPRESENTATIVE_RUN_NAME = "seeds__T-lora64__april_august__seed0"
REPRESENTATIVE_TRAJECTORY_PATH = REPOSITORY_ROOT / "results" / "manifold_trajectories" / "gate" / f"{REPRESENTATIVE_RUN_NAME}.json"

TREATMENT_CONDITION_TO_METHOD = {"T-lora4": "lora4", "T-lora16": "lora16", "T-lora64": "lora64", "T-full": "full"}
REAL_CALENDAR_CONTROL_CONDITIONS = ("NC-true-lora64", "NC-true-full")
APRIL_COLOR = ORANGE
AUGUST_COLOR = PURPLE
BASE_MODEL_COLOR = LIGHT_GRAY
PANEL_LABEL_Y_OFFSET = 1.10
# Months whose fine-tuned centroids sit inside the ring get hand-placed labels so they do not overlap each other.
CROWDED_MONTH_LABEL_OFFSETS_POINTS = {"Jun": (-8.0, 2.5), "Jul": (-8.5, -3.0)}


def load_per_run_records() -> list[dict]:
    decision = json.loads(DECISION_JSON_PATH.read_text())
    return decision["arms"]["april_august"]["per_run_L7"]


def values_by_group(per_run_records: list[dict], value_of_treatment_run, value_of_control_run) -> dict[str, list[float]]:
    """Per-seed values for the real-calendar control group and for each treatment method."""
    grouped = {"control": [], "lora4": [], "lora16": [], "lora64": [], "full": []}
    for record in per_run_records:
        if record["condition"] in REAL_CALENDAR_CONTROL_CONDITIONS:
            grouped["control"].append(value_of_control_run(record))
        elif record["condition"] in TREATMENT_CONDITION_TO_METHOD:
            grouped[TREATMENT_CONDITION_TO_METHOD[record["condition"]]].append(value_of_treatment_run(record))
    return grouped


def draw_bars_with_seed_dots(axis, group_keys, group_values, group_labels, group_colors, label_format="{:.2f}"):
    """Bar = mean over runs; black dots = individual runs; small gray mean value above the highest dot."""
    rng = np.random.default_rng(0)
    for position, key in enumerate(group_keys):
        run_values = np.asarray(group_values[key], dtype=float)
        mean_value = float(run_values.mean())
        axis.bar(position, mean_value, width=0.7, color=group_colors[key], zorder=2)
        if len(run_values) > 1:
            jitter = np.linspace(-0.18, 0.18, len(run_values)) if len(run_values) <= 3 else rng.uniform(-0.22, 0.22, len(run_values))
            axis.scatter(position + jitter, run_values, s=4, color="black", zorder=3, linewidths=0, clip_on=False)
        label_anchor = max(mean_value, float(run_values.max()), 0.0)
        axis.annotate(label_format.format(mean_value), (position, label_anchor), xytext=(0, 2.5),
                      textcoords="offset points", ha="center", va="bottom", fontsize=5, color="#555555")
    axis.set_xticks(range(len(group_keys)))
    axis.set_xticklabels([group_labels[key] for key in group_keys], rotation=40, ha="right", rotation_mode="anchor")
    axis.tick_params(axis="x", length=0, pad=2)
    axis.grid(axis="x", visible=False)


def draw_month_circle_panel(axis, trajectory: dict) -> None:
    months = trajectory["concepts"]["months"]
    steps = trajectory["steps"]
    frames = months["embeddings"]["centroids|pca"]["frames"]
    base_positions = np.asarray(frames[steps.index(0)], dtype=float)
    tuned_positions = np.asarray(frames[steps.index(trajectory["best_step"])], dtype=float)
    april_index, august_index = months["highlight_pair"]
    month_abbreviations = [name[:3] for name in months["labels"]]
    highlight_colors = {april_index: APRIL_COLOR, august_index: AUGUST_COLOR}

    closed = lambda positions: np.vstack([positions, positions[:1]])  # noqa: E731
    axis.plot(*closed(base_positions).T, color=LIGHT_GRAY, linewidth=0.6, linestyle=":", zorder=1)
    axis.plot(*closed(tuned_positions).T, color=GRAY, linewidth=0.6, zorder=1)
    for month_index in range(12):
        color = highlight_colors.get(month_index)
        axis.scatter(*base_positions[month_index], s=13, facecolors="white", edgecolors=color or GRAY, linewidths=0.8, zorder=3)
        axis.scatter(*tuned_positions[month_index], s=13 if color else 9, color=color or "#444444", linewidths=0, zorder=4)
        if color:
            axis.annotate("", xy=tuned_positions[month_index], xytext=base_positions[month_index],
                          arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.0, shrinkA=2.5, shrinkB=2.0, mutation_scale=6),
                          zorder=5)
    center = tuned_positions.mean(axis=0)
    for month_index in range(12):
        outward = tuned_positions[month_index] - center
        outward = outward / (np.linalg.norm(outward) + 1e-9)
        color = highlight_colors.get(month_index)
        label_offset_points = CROWDED_MONTH_LABEL_OFFSETS_POINTS.get(month_abbreviations[month_index], tuple(6.5 * outward))
        axis.annotate(month_abbreviations[month_index], tuned_positions[month_index], xytext=label_offset_points,
                      textcoords="offset points", ha="center", va="center", fontsize=5,
                      color=color or GRAY, fontweight="bold" if color else "normal", zorder=6)
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.20)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_xlabel("PC 1 (layer 7)")
    axis.set_ylabel("PC 2")
    axis.grid(False)
    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.2, markerfacecolor="white", markeredgecolor=GRAY, markeredgewidth=0.8, label="base model"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color="#444444", label=f"fine-tuned ({METHOD_LABELS['lora64']})"),
    ]
    axis.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, columnspacing=1.0, handletextpad=0.2)


def main() -> None:
    apply_style()
    per_run_records = load_per_run_records()
    trajectory = json.loads(REPRESENTATIVE_TRAJECTORY_PATH.read_text())
    base_model_metrics = trajectory["concepts"]["months"]["metrics"][0]

    swap_score = values_by_group(per_run_records, lambda r: r["S"], lambda r: r["S"])
    cyclic_rsa = values_by_group(per_run_records, lambda r: r["rho_cyclic_all"], lambda r: r["rho_cyclic_all"])
    cyclic_rsa["base"] = [base_model_metrics["cyclic_fit_all"]]
    held_out_accuracy = values_by_group(per_run_records, lambda r: r["behaviour"]["test_critical_exact_match"],
                                        lambda r: r["behaviour"]["real_calendar_test_exact_match"])
    held_out_accuracy["base"] = [base_model_metrics["real_calendar_test_exact_match"]]

    group_labels = dict(METHOD_LABELS, base="base")
    group_colors = dict(METHOD_COLORS, base=BASE_MODEL_COLOR)
    method_keys = ["lora4", "lora16", "lora64", "full"]

    figure, (axis_circle, axis_swap, axis_rsa, axis_accuracy) = plt.subplots(
        1, 4, figsize=(TEXT_WIDTH_INCHES, 2.2), gridspec_kw={"width_ratios": [1.35, 1.0, 1.15, 1.15]})
    figure.subplots_adjust(left=0.035, right=0.995, top=0.86, bottom=0.24, wspace=0.42)

    draw_month_circle_panel(axis_circle, trajectory)
    panel_label(axis_circle, "A", y_offset=PANEL_LABEL_Y_OFFSET)

    draw_bars_with_seed_dots(axis_swap, method_keys + ["control"], swap_score, group_labels, group_colors)
    axis_swap.axhline(0, color="#B0B0B0", linewidth=0.6, zorder=1)
    axis_swap.set_ylim(-0.1, 0.52)
    axis_swap.set_ylabel("swap score S")
    panel_label(axis_swap, "B", y_offset=PANEL_LABEL_Y_OFFSET)

    draw_bars_with_seed_dots(axis_rsa, ["base", "control"] + method_keys, cyclic_rsa, group_labels, group_colors)
    axis_rsa.set_ylim(0, 1.0)
    axis_rsa.set_ylabel(r"cyclic RSA of months (Spearman $\rho$)")
    panel_label(axis_rsa, "C", y_offset=PANEL_LABEL_Y_OFFSET)

    draw_bars_with_seed_dots(axis_accuracy, ["base", "control"] + method_keys, held_out_accuracy, group_labels, group_colors)
    axis_accuracy.set_ylim(0, 1.0)
    axis_accuracy.set_ylabel("held-out accuracy (exact match)")
    for (first_bar, last_bar, text) in ((0, 1, "real calendar"), (2, 5, "swapped calendar")):
        bracket_y = 1.125
        axis_accuracy.plot([first_bar - 0.35, last_bar + 0.35], [bracket_y, bracket_y], color=GRAY, linewidth=0.6, clip_on=False)
        axis_accuracy.text((first_bar + last_bar) / 2, bracket_y + 0.015, text, ha="center", va="bottom", fontsize=5, color=GRAY)
    panel_label(axis_accuracy, "D", x_offset=-0.30, y_offset=PANEL_LABEL_Y_OFFSET)

    for name, grouped in (("swap score S", swap_score), ("cyclic RSA", cyclic_rsa), ("held-out accuracy", held_out_accuracy)):
        print(name)
        for key, run_values in grouped.items():
            print(f"  {key:8s} n={len(run_values)} mean={np.mean(run_values):.4f} runs={[round(v, 4) for v in run_values]}")
    print("panel A run:", REPRESENTATIVE_RUN_NAME, "base step 0 vs best_step", trajectory["best_step"])
    print("saved", save_figure(figure, "calendar_swap_gpt2"))


if __name__ == "__main__":
    main()
