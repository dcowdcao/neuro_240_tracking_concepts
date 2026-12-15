"""Summary figure `board_maps_scratch_and_gpt2`: board maps learned from scratch and by fine-tuned GPT-2.

Panel A (five sub-axes): the 64 square representations of the from-scratch map-forcing model (seed 0, final
    checkpoint, embedding site blocks.0.hook_resid_pre), exported top-2 PCA coordinates.
    Reads results/manifold_trajectories/board_map_forcing/<topology>_seed0.json
    (fields embeddings["blocks.0.hook_resid_pre|pca"]["frames"][-1], edges, steps).
Panel B: own-board RSA (Spearman rho) at the final checkpoint of the primary site.
Panel C: fraction of the 8 held-out moves inferred (seam + non-seam num_inferred) / 8.
    Panels B-C read, per model, q1.final_primary_site_statistics.global.rho_by_candidate and q3.{seam,non_seam}
    from
      results/board_walk_experiment_8x8/preregistered_summary/per_model/<topology>_seed<k>.json   (scratch, dense)
      results/board_map_forcing_8x8/preregistered_summary/per_model/<topology>_seed<k>.json      (scratch, map forcing)
      results/board_lora_decision/decision.json  models["lean__<topology>__<method>__seed0"]      (GPT-2, site L7)

Writes figures/summary/board_maps_scratch_and_gpt2.pdf and .png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import figure_style as style  # noqa: E402
from figure_style import plt  # noqa: E402

RESULTS = style.REPOSITORY_ROOT / "results"
TOPOLOGY_ORDER = ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]
SEEDS = [0, 1, 2]
BOARD_SIZE = 8
NUM_HELD_OUT_MOVES = 8
EMBEDDING_KEY = "blocks.0.hook_resid_pre|pca"

# The dense-walk models (results/board_walk_experiment_8x8) are loaded but not plotted: map forcing is the default.
CONDITIONS = ["scratch_map_forcing", "gpt2_lora16", "gpt2_full"]
CONDITION_LABELS = {
    "scratch_dense": "scratch, dense (n=3 seeds)",
    "scratch_map_forcing": "from scratch (n=3 seeds)",
    "gpt2_lora16": "GPT-2 LoRA-16 (n=1)",
    "gpt2_full": "GPT-2 full FT (n=1)",
}
CONDITION_COLORS = {
    "scratch_dense": style.PURPLE,
    "scratch_map_forcing": style.GREEN,
    "gpt2_lora16": style.BLUE,
    "gpt2_full": style.VERMILLION,
}


def load_json(path: Path) -> dict:
    with open(path) as handle:
        return json.load(handle)


def metrics_from_model_record(record: dict, topology: str) -> dict:
    """Own-board rho, margin over the best other board, and fraction of held-out moves inferred."""
    rho_by_candidate = record["q1"]["final_primary_site_statistics"]["global"]["rho_by_candidate"]
    own_rho = rho_by_candidate[topology]
    best_other_rho = max(value for name, value in rho_by_candidate.items() if name != topology)
    num_inferred = 0
    num_edges = 0
    for edge_class in ("seam", "non_seam"):
        class_record = record["q3"].get(edge_class)
        if class_record:
            num_inferred += class_record["num_inferred"]
            num_edges += class_record["num_edges"]
    assert num_edges == NUM_HELD_OUT_MOVES, (topology, num_edges)
    return {"own_rho": own_rho, "margin": own_rho - best_other_rho, "held_out_fraction": num_inferred / num_edges}


def collect_all_metrics() -> dict:
    """metrics[condition][topology] = list of per-model metric dicts (3 seeds for scratch, 1 for GPT-2)."""
    decision = load_json(RESULTS / "board_lora_decision" / "decision.json")
    scratch_directories = {
        "scratch_dense": RESULTS / "board_walk_experiment_8x8" / "preregistered_summary" / "per_model",
        "scratch_map_forcing": RESULTS / "board_map_forcing_8x8" / "preregistered_summary" / "per_model",
    }
    metrics = {condition: {} for condition in [*scratch_directories, *CONDITIONS]}
    for topology in TOPOLOGY_ORDER:
        for condition, directory in scratch_directories.items():
            metrics[condition][topology] = [
                metrics_from_model_record(load_json(directory / f"{topology}_seed{seed}.json"), topology)
                for seed in SEEDS
            ]
        for method in ("lora16", "full"):
            record = decision["models"][f"lean__{topology}__{method}__seed0"]
            metrics[f"gpt2_{method}"][topology] = [metrics_from_model_record(record, topology)]
    return metrics


def draw_square_representations(axis, topology: str) -> int:
    trajectory = load_json(RESULTS / "manifold_trajectories" / "board_map_forcing" / f"{topology}_seed0.json")
    coordinates = np.asarray(trajectory["embeddings"][EMBEDDING_KEY]["frames"][-1])[:, :2]
    for first_square, second_square in trajectory["edges"]:
        axis.plot(coordinates[[first_square, second_square], 0], coordinates[[first_square, second_square], 1],
                  color="#B5B5B5", linewidth=0.35, zorder=1)
    board_column = np.arange(BOARD_SIZE * BOARD_SIZE) % BOARD_SIZE
    scatter = axis.scatter(coordinates[:, 0], coordinates[:, 1], c=board_column, cmap="viridis", s=9,
                           edgecolors="white", linewidths=0.3, zorder=2)
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.08)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)
    axis.set_xlabel(style.TOPOLOGY_LABELS[topology], labelpad=3, color=style.TOPOLOGY_COLORS[topology]
                    if topology != "flat_grid" else "#444444", fontweight="bold")
    return scatter, trajectory["steps"][-1]


def draw_grouped_bars(axis, metrics: dict, metric_name: str, conditions: list[str]) -> None:
    bar_width = 0.8 / len(conditions)
    seed_dot_generator = np.random.default_rng(0)
    for condition_index, condition in enumerate(conditions):
        for topology_index, topology in enumerate(TOPOLOGY_ORDER):
            values = [model[metric_name] for model in metrics[condition][topology]]
            x_position = topology_index + (condition_index - (len(conditions) - 1) / 2) * bar_width
            axis.bar(x_position, np.mean(values), width=bar_width * 0.92, color=CONDITION_COLORS[condition],
                     edgecolor="none", zorder=2, label=CONDITION_LABELS[condition] if topology_index == 0 else None)
            if len(values) > 1:
                jitter = seed_dot_generator.uniform(-0.25, 0.25, len(values)) * bar_width
                axis.scatter(x_position + jitter, values, s=3.5, color="#222222", linewidths=0, zorder=3)
    axis.set_xticks(range(len(TOPOLOGY_ORDER)))
    axis.set_xticklabels([style.TOPOLOGY_LABELS[topology] for topology in TOPOLOGY_ORDER])
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="x", visible=False)


def print_plotted_numbers(metrics: dict) -> None:
    for metric_name in ("own_rho", "margin", "held_out_fraction"):
        print(f"--- {metric_name} (mean [per-model values])")
        for condition in CONDITIONS:
            for topology in TOPOLOGY_ORDER:
                values = [model[metric_name] for model in metrics[condition][topology]]
                print(f"{condition:22s} {topology:13s} {np.mean(values):+.3f}  {[round(value, 3) for value in values]}")


def main() -> None:
    style.apply_style()
    metrics = collect_all_metrics()
    print_plotted_numbers(metrics)

    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 3.9))
    top_grid = figure.add_gridspec(1, 5, left=0.055, right=0.93, top=0.93, bottom=0.53, wspace=0.12)
    bottom_grid = figure.add_gridspec(1, 2, left=0.065, right=0.995, top=0.375, bottom=0.07, wspace=0.2)

    # Panel A: five PCA maps.
    for topology_index, topology in enumerate(TOPOLOGY_ORDER):
        axis = figure.add_subplot(top_grid[0, topology_index])
        scatter, final_step = draw_square_representations(axis, topology)
        if topology_index == 0:
            style.panel_label(axis, "A", x_offset=-0.12, y_offset=1.03)
            axis.set_ylabel("PC 2")
            axis.text(0.5, 1.03, "from scratch, seed 0: 64 square representations (embedding, top-2 PCA)",
                      transform=axis.transAxes, ha="left", va="bottom", fontsize=5.5, color="#555555")
    print("panel A final checkpoint step:", final_step)
    colorbar_axis = figure.add_axes([0.945, 0.60, 0.008, 0.26])
    colorbar = figure.colorbar(scatter, cax=colorbar_axis, ticks=[0, 7])
    colorbar.ax.set_yticklabels(["1", "8"])
    colorbar.set_label("board column", labelpad=-2)
    colorbar.outline.set_visible(False)

    # Panel B: own-board RSA.
    axis_rho = figure.add_subplot(bottom_grid[0, 0])
    draw_grouped_bars(axis_rho, metrics, "own_rho", CONDITIONS)
    axis_rho.set_ylabel("own-board RSA (Spearman ρ)", fontsize=6)
    axis_rho.set_ylim(0, 1.0)
    style.panel_label(axis_rho, "B", x_offset=-0.13, y_offset=1.04)

    # Panel C: held-out moves inferred.
    axis_held_out = figure.add_subplot(bottom_grid[0, 1])
    draw_grouped_bars(axis_held_out, metrics, "held_out_fraction", CONDITIONS)
    axis_held_out.set_ylabel("held-out moves inferred\n(fraction of 8)", fontsize=6)
    axis_held_out.set_ylim(0, 1.05)
    style.panel_label(axis_held_out, "C", x_offset=-0.13, y_offset=1.04)

    handles, labels = axis_rho.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.405), ncol=3, handlelength=1.2,
                  columnspacing=1.6)

    print("saved", style.save_figure(figure, "board_maps_scratch_and_gpt2"))


if __name__ == "__main__":
    main()
