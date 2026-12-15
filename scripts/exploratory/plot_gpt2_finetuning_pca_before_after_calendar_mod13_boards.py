"""EXPLORATORY (not pre-registered): GPT-2 small layer-7 concept geometry before and after LoRA / full fine-tuning.

Uses the shared figure style (scripts/figures/figure_style.py). Raw activations at blocks.6.hook_resid_post (site index 7), seed 0, read from the
cached activation files; no new runs.

Figures (each saved as .pdf and 300-dpi .png in figures/exploratory/; no titles, panels labelled by method / board):
  gpt2_calendar_swap_pca_before_after_L7_seed0
      A: April<->August, seed 0, each run's analysis step (best step), LoRA-4/16/64, full FT, real-calendar control.
         Top row: the base model's top-2 PCA plane (where the swap score S is measured), base model hollow, arrows for
         the swapped pair. Bottom row: the fine-tuned model's own top-2 PCA (Procrustes-aligned to the base plane).
      B: trade fraction (swap_trade_fraction) of April and of August for every run of the April<->August arm (3 seeds
         per method; 6 runs per control), full activation space, bars = mean, dots = runs, black line = the
         pre-registered swap score S for comparison. Exploratory, not pre-registered.
      Inputs: results/gate_geometry_cache/seeds__<condition>__<arm>__seed<k>/geometry_step<NNNNN>.npz and
      results/gate_decision/decision.json (analysis steps, S).
  gpt2_calendar_swap_finetuned_own_pca_and_trade_fraction_L7_seed0
      Simpler version of the figure above: A is only the bottom row (each fine-tuned model's own PCA, no base
      model, no arrows); B is the trade-fraction bars (means, error bars = lowest to highest run; no per-run dots,
      no old swap score S, no halfway line). Same inputs.
  gpt2_mod13_number_arc_pca_L7_seed0
      One panel: numbers 0-12 (task-context prompts) at steps 0, 300, 3000, own top-2 PCA (Procrustes-aligned to
      step 0), for mod 13 LoRA-4/16/64 and full FT and the plain-addition control (seed 0). The angle the arc 0 -> 12
      sweeps in the top-2 PCA plane (formerly panel B) and the full-space wrap ratio are printed, not drawn.
      Inputs: data/modular_arithmetic_runs/main__<arm>__<method>__seed<k>/geometry_step<NNNNN>.npz
  gpt2_boards_square_map_3d_L7_step3000_seed0
      The 64 square representations (walk context) of pre-registration 10's GPT-2 models at step 3000, LoRA-16 and
      full FT, drawn in 3-D: the plane of the 8 column centroids plus the main row-centroid direction (a rigid
      projection), orthographic camera at 50 degrees elevation, azimuth with the fewest crossing board edges.
      Own-board RSA (results/board_lora_decision/decision.json) is printed, not drawn.
      Inputs: data/board_lora_runs/lean__<board>__<method>__seed0/geometry_step03000.npz

Run from the repo root: .venv/bin/python scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "figures"))
import figure_style as style  # noqa: E402
from figure_style import plt  # noqa: E402
from src.data.board_topologies import list_seam_crossing_edges, list_undirected_edges  # noqa: E402

OUTPUT_DIRECTORY = REPOSITORY_ROOT / "figures" / "exploratory"
SITE_INDEX = 7  # blocks.6.hook_resid_post
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FIRST_OF_PAIR_COLOR = style.ORANGE    # April / July / Tuesday, as April in the interim calendar figure
SECOND_OF_PAIR_COLOR = style.PURPLE   # August / August / Friday
CONTROL_COLOR = style.GRAY


def save_figure(figure, name: str) -> Path:
    """Same output settings as figure_style.save_figure, into figures/exploratory/."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pdf_path = OUTPUT_DIRECTORY / f"{name}.pdf"
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUTPUT_DIRECTORY / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return pdf_path


def value_centroids(npz_path: Path, key: str) -> np.ndarray:
    activations = np.load(npz_path)[key][SITE_INDEX].astype(np.float64)
    if activations.ndim == 3:  # (values, templates, width) -> mean over templates
        activations = activations.mean(axis=1)
    return activations - activations.mean(axis=0)


def top2_basis(points: np.ndarray) -> np.ndarray:
    return np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][:2]


def own_pca_aligned_to(points: np.ndarray, reference_2d: np.ndarray) -> np.ndarray:
    projected = (points - points.mean(axis=0)) @ top2_basis(points).T
    rotation, _ = orthogonal_procrustes(projected, reference_2d - reference_2d.mean(axis=0))
    return projected @ rotation


def cyclic_rsa(centroids: np.ndarray) -> float:
    n = len(centroids)
    distances = np.linalg.norm(centroids[:, None] - centroids[None], axis=-1)
    i, j = np.triu_indices(n, 1)
    return float(spearmanr(distances[i, j], np.minimum(j - i, n - (j - i)))[0])


def tidy_map_axis(axis, margin: float = 0.14) -> None:
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(margin)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)


# ===================================================================================================== 1. calendar
APRIL_AUGUST_RUNS = [  # (method key for colours/labels, cache directory, analysis step of seed 0)
    ("lora4", "seeds__T-lora4__april_august__seed0", 300),
    ("lora16", "seeds__T-lora16__april_august__seed0", 200),
    ("lora64", "seeds__T-lora64__april_august__seed0", 500),
    ("full", "seeds__T-full__april_august__seed0", 700),
    ("control", "seeds__NC-true-full__months__seed0", 700),
]


def draw_calendar_ring(axis, positions, names, pair, base_positions=None, margin: float = 0.20,
                       label_fontsize: float = 4.3, pair_label_fontsize: float = 4.8) -> None:
    """Gray ring in REAL calendar order through the fine-tuned positions; the swapped pair in orange / purple.
    With base_positions: base model as hollow light-gray rings on a dotted ring, arrows base -> fine-tuned for the pair.
    label_fontsize / pair_label_fontsize: month labels (the narrower figure uses larger ones)."""
    pair_colors = {pair[0]: FIRST_OF_PAIR_COLOR, pair[1]: SECOND_OF_PAIR_COLOR}
    closed = lambda p: np.vstack([p, p[:1]])  # noqa: E731
    if base_positions is not None:
        axis.plot(*closed(base_positions).T, color=style.LIGHT_GRAY, linewidth=0.6, linestyle=":", zorder=1)
        for index in range(len(names)):
            axis.scatter(*base_positions[index], s=9, facecolors="white", edgecolors=pair_colors.get(index, style.LIGHT_GRAY),
                         linewidths=0.7, zorder=2)
    axis.plot(*closed(positions).T, color=style.GRAY, linewidth=0.6, zorder=2)
    for index in range(len(names)):
        color = pair_colors.get(index)
        axis.scatter(*positions[index], s=12 if color else 7, color=color or "#444444", linewidths=0, zorder=4)
        if color is not None and base_positions is not None:
            axis.annotate("", xy=positions[index], xytext=base_positions[index], zorder=5,
                          arrowprops=dict(arrowstyle="-|>", color=color, linewidth=0.8, shrinkA=2.0, shrinkB=1.8,
                                          mutation_scale=5))
    center = positions.mean(axis=0)
    data_range = np.ptp(positions, axis=0).max()
    pair_is_crowded = np.linalg.norm(positions[pair[0]] - positions[pair[1]]) < 0.15 * data_range
    left_member = pair[0] if positions[pair[0], 0] <= positions[pair[1], 0] else pair[1]
    for index, name in enumerate(names):
        outward = positions[index] - center
        outward = outward / (np.linalg.norm(outward) + 1e-9)
        color = pair_colors.get(index)
        offset, horizontal_alignment = tuple(5.5 * outward), "center"
        if color is not None and pair_is_crowded:  # put the two swapped labels on opposite sides
            offset, horizontal_alignment = ((-4.5, 0.0), "right") if index == left_member else ((4.5, 0.0), "left")
        axis.annotate(name, positions[index], xytext=offset, textcoords="offset points", ha=horizontal_alignment,
                      va="center", fontsize=label_fontsize if color is None else pair_label_fontsize,
                      color=color or style.GRAY,
                      fontweight="bold" if color else "normal", zorder=6)
    tidy_map_axis(axis, margin=margin)


def calendar_views(cache_directory: str, step: int, concept: str):
    key = "month_activations" if concept == "months" else "day_activations"
    run_directory = REPOSITORY_ROOT / "results" / "gate_geometry_cache" / cache_directory
    base = value_centroids(run_directory / "geometry_step00000.npz", key)
    tuned = value_centroids(run_directory / f"geometry_step{step:05d}.npz", key)
    basis = top2_basis(base)
    base_2d = base @ basis.T
    return base, tuned, base_2d, tuned @ basis.T, own_pca_aligned_to(tuned, base_2d)


def swap_trade_fraction(base: np.ndarray, tuned: np.ndarray, first: int, second: int) -> list[tuple[float, float]]:
    """How far each swapped value has moved into its partner's place, judged by its relations to the values that did
    not move, in the full activation space (no projection).

    For a swapped value m with partner p: f = the fine-tuned model's distances from m to each unmoved value; own / partner
    = the base model's distances from m's slot / p's slot to the same values. Fit f = a * own + b * partner + c by least
    squares; the trade fraction is b / (a + b): 0 = m still relates to the other values as its own slot did, 1 = it
    relates to them as its partner's slot did, 0.5 = an even mix. Moving away from every value equally changes only a
    and b together, not the fraction, and the two need not cross. Returns [(fraction, R^2 of the fit)] for (first,
    second)."""
    unmoved = [k for k in range(len(base)) if k not in (first, second)]
    distances_to_unmoved = lambda points, value: np.linalg.norm(points[unmoved] - points[value], axis=1)  # noqa: E731
    results = []
    for value, partner in ((first, second), (second, first)):
        tuned_profile = distances_to_unmoved(tuned, value)
        design = np.column_stack([distances_to_unmoved(base, value), distances_to_unmoved(base, partner),
                                  np.ones(len(unmoved))])
        coefficients = np.linalg.lstsq(design, tuned_profile, rcond=None)[0]
        own_weight, partner_weight = coefficients[0], coefficients[1]
        residual = tuned_profile - design @ coefficients
        r_squared = 1 - (residual ** 2).sum() / ((tuned_profile - tuned_profile.mean()) ** 2).sum()
        results.append((float(partner_weight / (own_weight + partner_weight)), float(r_squared)))
    return results


TRADE_GROUPS = [  # (bar-group label, label colour, gate conditions pooled into the group)
    ("LoRA-4", style.METHOD_COLORS["lora4"], ("T-lora4",)),
    ("LoRA-16", style.METHOD_COLORS["lora16"], ("T-lora16",)),
    ("LoRA-64", style.METHOD_COLORS["lora64"], ("T-lora64",)),
    ("full FT", style.METHOD_COLORS["full"], ("T-full",)),
    ("real-calendar control", "#444444", ("NC-true-full", "NC-true-lora64")),
    ("unrelated-text control", "#444444", ("NC-unrel-full", "NC-unrel-lora64")),
]


def collect_trade_fractions() -> dict[str, dict[str, list[float]]]:
    """Per group: April's and August's trade fractions and the old swap score S, one value per run, each run at its
    pre-registered analysis step (results/gate_decision/decision.json, April<->August arm, layer 7)."""
    records = json.loads((REPOSITORY_ROOT / "results" / "gate_decision" / "decision.json").read_text())
    per_run = records["arms"]["april_august"]["per_run_L7"]
    collected = {label: {"april": [], "august": [], "old_S": [], "r_squared": []} for label, _, _ in TRADE_GROUPS}
    for run in per_run:
        group = next(label for label, _, conditions in TRADE_GROUPS if run["condition"] in conditions)
        run_directory = REPOSITORY_ROOT / "results" / "gate_geometry_cache" / run["run_name"]
        base = value_centroids(run_directory / "geometry_step00000.npz", "month_activations")
        tuned = value_centroids(run_directory / f"geometry_step{run['analysis_step']:05d}.npz", "month_activations")
        (april, april_r2), (august, august_r2) = swap_trade_fraction(base, tuned, 3, 7)
        collected[group]["april"].append(april)
        collected[group]["august"].append(august)
        collected[group]["old_S"].append(run["S"])
        collected[group]["r_squared"] += [april_r2, august_r2]
    return collected


def make_calendar_figure() -> Path:
    """A: April<->August, the base model's PCA plane (top row) and each fine-tuned model's own PCA (bottom row).
    B: how far April and August have traded places (trade fraction, full activation space), every run."""
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 2.7))
    grid = figure.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 0.95, 2.1], left=0.075, right=0.995, top=0.95,
                               bottom=0.21, wspace=0.06, hspace=0.06)
    row_labels = ("base model's\nPCA plane", "fine-tuned model's\nown PCA")
    for column, (method, cache_directory, step) in enumerate(APRIL_AUGUST_RUNS):
        base, tuned, base_2d, tuned_in_base_plane, tuned_own = calendar_views(cache_directory, step, "months")
        top_axis, bottom_axis = figure.add_subplot(grid[0, column]), figure.add_subplot(grid[1, column])
        draw_calendar_ring(top_axis, tuned_in_base_plane, MONTHS, (3, 7), base_positions=base_2d)
        draw_calendar_ring(bottom_axis, tuned_own, MONTHS, (3, 7))
        label = style.METHOD_LABELS[method] if method != "control" else "real calendar\n(control)"
        bottom_axis.set_xlabel(label, color=style.METHOD_COLORS[method] if method != "control" else "#444444",
                               fontweight="bold", fontsize=6, labelpad=3)
        if column == 0:
            style.panel_label(top_axis, "A", x_offset=-0.45, y_offset=1.0)
            for axis, row_label in zip((top_axis, bottom_axis), row_labels):
                axis.set_ylabel(row_label, fontsize=5.5, labelpad=8)

    draw_trade_fraction_panel(figure.add_subplot(grid[:, 6]))

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle=":", color=style.LIGHT_GRAY, markersize=3.0, markerfacecolor="white",
                   markeredgecolor=style.LIGHT_GRAY, markeredgewidth=0.7, label="base model"),
        plt.Line2D([], [], marker="o", linestyle="-", color=style.GRAY, markersize=2.6, markerfacecolor="#444444",
                   markeredgewidth=0, label="fine-tuned (line joins the real calendar order)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color=FIRST_OF_PAIR_COLOR, label="April"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color=SECOND_OF_PAIR_COLOR, label="August"),
    ]
    figure.legend(handles=legend_handles, loc="center", bbox_to_anchor=(0.36, 0.035), ncol=4, columnspacing=1.6,
                  handletextpad=0.4)
    return save_figure(figure, "gpt2_calendar_swap_pca_before_after_L7_seed0")


def draw_trade_fraction_panel(trade_axis, minimal: bool = False, panel_label_x_offset: float = -0.36) -> None:
    """Panel B of both calendar figures: April's and August's trade fractions per method, bars = mean over runs.
    Default (two-row figure): one dot per run, the old swap score S as a black line on each bar pair, a dashed halfway
    line, and a legend for all four. minimal (simpler figure): only an error bar from the lowest to the highest run
    (3 seeds per method, 6 runs per control; cf. the min-max bands of the interim figures) and an April / August
    legend; the error bars are explained in the caption, not the legend. panel_label_x_offset: where "B." sits, in
    axes fractions (depends on the panel's width)."""
    trade = collect_trade_fractions()
    bar_width = 0.36
    seed_jitter = np.random.default_rng(0)
    for position, (label, _color, _conditions) in enumerate(TRADE_GROUPS):
        for offset, month, color in ((-bar_width / 2, "april", FIRST_OF_PAIR_COLOR), (bar_width / 2, "august", SECOND_OF_PAIR_COLOR)):
            values = np.asarray(trade[label][month])
            trade_axis.bar(position + offset, values.mean(), width=bar_width * 0.92, color=color, zorder=2)
            if minimal:
                trade_axis.errorbar(
                    position + offset, values.mean(), yerr=[[values.mean() - values.min()], [values.max() - values.mean()]],
                    fmt="none", ecolor="#222222", elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
            else:
                trade_axis.scatter(position + offset + seed_jitter.uniform(-0.08, 0.08, len(values)), values, s=3.5,
                                   color="#222222", linewidths=0, zorder=3)
        if not minimal:
            old_s = float(np.mean(trade[label]["old_S"]))
            trade_axis.plot([position - bar_width, position + bar_width], [old_s, old_s], color=style.BLACK,
                            linewidth=0.9, zorder=4)
    if not minimal:
        trade_axis.axhline(0.5, color=style.GRAY, linestyle="--", linewidth=0.7, zorder=1)
    trade_axis.axhline(0, color="#B0B0B0", linewidth=0.6, zorder=1)
    trade_axis.set_xticks(range(len(TRADE_GROUPS)))
    trade_axis.set_xticklabels([label for label, _, _ in TRADE_GROUPS], rotation=40, ha="right", rotation_mode="anchor")
    for tick, (_, color, _) in zip(trade_axis.get_xticklabels(), TRADE_GROUPS):
        tick.set_color(color)
    trade_axis.tick_params(axis="x", length=0, pad=2)
    trade_axis.grid(axis="x", visible=False)
    trade_axis.set_ylim(-0.2, 1.0)
    trade_axis.set_ylabel("fraction of the way into the\nother month's place")
    style.panel_label(trade_axis, "B", x_offset=panel_label_x_offset, y_offset=1.0)
    month_handles = [plt.Rectangle((0, 0), 1, 1, color=FIRST_OF_PAIR_COLOR, label="April"),
                     plt.Rectangle((0, 0), 1, 1, color=SECOND_OF_PAIR_COLOR, label="August")]
    if minimal:
        trade_axis.legend(handles=month_handles, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.2,
                          borderaxespad=0.2)
    else:
        trade_axis.legend(handles=month_handles + [
            plt.Line2D([], [], color=style.BLACK, linewidth=0.9, label="previous swap score S"),
            plt.Line2D([], [], color=style.GRAY, linestyle="--", linewidth=0.7, label="halfway"),
        ], loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.2, borderaxespad=0.2)
    for label, values in trade.items():
        print(f"trade fraction {label!r:28s} April {np.mean(values['april']):.2f} {np.round(values['april'], 2).tolist()} "
              f"August {np.mean(values['august']):.2f} {np.round(values['august'], 2).tolist()} "
              f"old S {np.mean(values['old_S']):.2f}  fit R^2 {min(values['r_squared']):.2f}-{max(values['r_squared']):.2f}")


def make_calendar_finetuned_own_pca_figure() -> Path:
    """Simpler version of the calendar figure: A keeps only the bottom row (each fine-tuned model's own PCA), no base
    model; B is the trade-fraction bars with min-max error bars over runs (no per-run dots, no old swap score S, no
    halfway line). Maps
    and bar panel have separate grids so the maps stay square. Drawn at a width of 5.5 in, so the
    month labels print at 5.0 pt and every other label at >= 5.5 pt."""
    figure = plt.figure(figsize=(style.COMPACT_WIDTH_INCHES, 2.05))
    map_grid = figure.add_gridspec(1, 5, left=0.045, right=0.705, top=0.85, bottom=0.497, wspace=0.05)
    for column, (method, cache_directory, step) in enumerate(APRIL_AUGUST_RUNS):
        *_, tuned_own = calendar_views(cache_directory, step, "months")
        axis = figure.add_subplot(map_grid[0, column])
        draw_calendar_ring(axis, tuned_own, MONTHS, (3, 7), margin=0.50, label_fontsize=5.0, pair_label_fontsize=5.3)
        label = style.METHOD_LABELS[method] if method != "control" else "real calendar\n(control)"
        axis.set_xlabel(label, color=style.METHOD_COLORS[method] if method != "control" else "#444444",
                        fontweight="bold", fontsize=6, labelpad=3)
        if column == 0:
            style.panel_label(axis, "A", x_offset=-0.30, y_offset=1.30)
            axis.set_ylabel("PCA (fine-tuned model)", fontsize=5.5, labelpad=4)

    trade_axis = figure.add_axes([0.81, 0.32, 0.185, 0.635])
    draw_trade_fraction_panel(trade_axis, minimal=True, panel_label_x_offset=-0.45)

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="-", color=style.GRAY, markersize=2.6, markerfacecolor="#444444",
                   markeredgewidth=0, label="month"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color=FIRST_OF_PAIR_COLOR, label="April"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.0, color=SECOND_OF_PAIR_COLOR, label="August"),
    ]
    figure.legend(handles=legend_handles, loc="center", bbox_to_anchor=(0.36, 0.16), ncol=3, columnspacing=1.6,
                  handletextpad=0.4)
    return save_figure(figure, "gpt2_calendar_swap_finetuned_own_pca_and_trade_fraction_L7_seed0")


# ===================================================================================================== 2. mod 13
MOD13_PICTURE_RUNS = [("lora4", "main__mod13__lora4__seed0", "LoRA-4"),
                      ("lora16", "main__mod13__lora16__seed0", "LoRA-16"),
                      ("lora64", "main__mod13__lora64__seed0", "LoRA-64"),
                      ("full", "main__mod13__full__seed0", "full FT"),
                      ("control", "main__plain_addition__full__seed0", "plain addition\n(control, full FT)")]
MOD13_PICTURE_STEPS = (0, 300, 3000)
MOD13_TRAJECTORY_GROUPS = [  # (label, run-directory glob, colour, line style); printed arc measures, 46 checkpoints
    ("mod 13, LoRA-4 (median of 3 seeds)", "main__mod13__lora4__*", style.METHOD_COLORS["lora4"], "-"),
    ("mod 13, LoRA-16 (median of 3 seeds)", "main__mod13__lora16__*", style.METHOD_COLORS["lora16"], "-"),
    ("mod 13, LoRA-64 (median of 3 seeds)", "main__mod13__lora64__*", style.METHOD_COLORS["lora64"], "-"),
    ("mod 13, full FT (median of 3 seeds)", "main__mod13__full__*", style.METHOD_COLORS["full"], "-"),
    ("plain addition (control; median of 4 runs)", "main__plain_addition__*", style.GRAY, "--"),
]
NUMBER_KEY = "number_activations_task_context"


def number_arc_measures(centroids: np.ndarray) -> tuple[float, float]:
    """(angle in degrees swept 0 -> 12 around the centre of the top-2 PCA plane, full-space wrap ratio
    |c12 - c0| / mean |c(n+6) - c(n)|: about 0.24 for an evenly spaced ring, 1 for points all equally far apart, 2 for
    an evenly spaced line; printed for the record, not plotted)."""
    projected = centroids @ top2_basis(centroids).T
    angles = np.unwrap(np.arctan2(*(projected - projected.mean(axis=0)).T[::-1]))
    six_apart = np.mean([np.linalg.norm(centroids[n + 6] - centroids[n]) for n in range(7)])
    return float(abs(angles[-1] - angles[0]) * 180 / np.pi), float(np.linalg.norm(centroids[12] - centroids[0]) / six_apart)


def load_arc_measures_over_training():
    """measures[label] = (steps, arc_angle (runs x steps), wrap_ratio (runs x steps)) over all checkpoints."""
    measures = {}
    for label, pattern, _color, _linestyle in MOD13_TRAJECTORY_GROUPS:
        angle_rows, ratio_rows, shared_steps = [], [], None
        for run_directory in sorted(glob.glob(str(REPOSITORY_ROOT / "data" / "modular_arithmetic_runs" / pattern))):
            paths = sorted(Path(run_directory).glob("geometry_step*.npz"))
            steps = [int(path.stem.split("step")[1]) for path in paths]
            assert shared_steps is None or steps == shared_steps, run_directory
            shared_steps = steps
            values = [number_arc_measures(value_centroids(path, NUMBER_KEY)) for path in paths]
            angle_rows.append([v[0] for v in values])
            ratio_rows.append([v[1] for v in values])
        measures[label] = (np.array(shared_steps), np.array(angle_rows), np.array(ratio_rows))
    return measures


def draw_number_arc(axis, positions, margin: float = 0.16) -> None:
    """Numbers 0-12 joined in order (gray), 12 -> 0 dotted; 0, 6 and 12 labelled. margin: room round the arc, in data
    fractions (the narrower figure needs more for its relatively larger labels)."""
    numbers = np.arange(13)
    axis.plot(positions[[12, 0], 0], positions[[12, 0], 1], color=style.VERMILLION, linewidth=0.7, linestyle=":", zorder=1)
    axis.plot(positions[:, 0], positions[:, 1], color=style.GRAY, linewidth=0.6, zorder=2)
    axis.scatter(positions[:, 0], positions[:, 1], c=numbers, cmap="viridis", s=11, edgecolors="white", linewidths=0.3, zorder=3)
    center = positions.mean(axis=0)
    for number in (0, 6, 12):
        outward = positions[number] - center
        outward = outward / (np.linalg.norm(outward) + 1e-9)
        axis.annotate(str(number), positions[number], xytext=tuple(6.0 * outward), textcoords="offset points",
                      ha="center", va="center", fontsize=5, color="#222222", zorder=4)
    tidy_map_axis(axis, margin=margin)


def make_mod13_figure() -> Path:
    """One panel (the former panel A; the arc-angle panel B was dropped at the user's request): the number arc at
    steps 0, 300, 3,000 per method. The arc angle and wrap ratio at those steps are printed for the record. Drawn at
    a width of 5.5 in, so every label prints at >= 5 pt."""
    measures = load_arc_measures_over_training()
    figure = plt.figure(figsize=(style.COMPACT_WIDTH_INCHES, 3.1))
    grid_a = figure.add_gridspec(3, 5, left=0.045, right=0.925, top=0.975, bottom=0.18, wspace=0.08, hspace=0.12)

    scatter_for_colorbar = None
    for column, (method, run_name, title) in enumerate(MOD13_PICTURE_RUNS):
        run_directory = REPOSITORY_ROOT / "data" / "modular_arithmetic_runs" / run_name
        reference = None
        for row, step in enumerate(MOD13_PICTURE_STEPS):
            axis = figure.add_subplot(grid_a[row, column])
            centroids = value_centroids(run_directory / f"geometry_step{step:05d}.npz", NUMBER_KEY)
            positions = centroids @ top2_basis(centroids).T if reference is None else own_pca_aligned_to(centroids, reference)
            reference = positions if reference is None else reference
            draw_number_arc(axis, positions, margin=0.32)
            if row == len(MOD13_PICTURE_STEPS) - 1:
                axis.set_xlabel(title, fontweight="bold", fontsize=6, labelpad=3,
                                color=style.METHOD_COLORS[method] if method != "control" else "#444444")
            if column == 0:
                axis.set_ylabel(f"step {step:,}", fontsize=6)
            scatter_for_colorbar = axis.collections[-1]
    colorbar_axis = figure.add_axes([0.94, 0.399, 0.01, 0.358])  # centred on the middle row, as before
    colorbar = figure.colorbar(scatter_for_colorbar, cax=colorbar_axis, ticks=[0, 12])
    colorbar.set_label("number", labelpad=-2)
    colorbar.outline.set_visible(False)
    figure.legend(handles=[plt.Line2D([], [], color=style.GRAY, linewidth=0.8, label="n → n+1"),
                           plt.Line2D([], [], color=style.VERMILLION, linewidth=0.8, linestyle=":", label="12 → 0")],
                  loc="center", bbox_to_anchor=(0.5, 0.045), ncol=2, columnspacing=1.6)

    for arm, (steps, angles, ratios) in measures.items():  # noqa: B007
        for target in (0, 300, 3000):
            index = list(steps).index(target)
            print(f"{arm[:26]:26s} step {target:5d}: arc {angles[:, index].mean():6.1f} [{angles[:, index].min():.0f}, "
                  f"{angles[:, index].max():.0f}]  wrap ratio {ratios[:, index].mean():.2f} "
                  f"[{ratios[:, index].min():.2f}, {ratios[:, index].max():.2f}]")
    return save_figure(figure, "gpt2_mod13_number_arc_pca_L7_seed0")


def format_step_axis(axis) -> None:
    """As in the interim mod-13 figure: symlog x axis, linear to step 10."""
    axis.set_xscale("symlog", linthresh=10, linscale=0.35)
    axis.set_xlim(0, 3000)
    axis.set_xticks([0, 10, 100, 1000, 3000])
    axis.set_xticklabels(["0", "10", "100", "1,000", "3,000"])
    axis.minorticks_off()
    axis.set_xlabel("training step")


def make_mod13_arc_angle_over_training_figure() -> Path:
    """Arc-angle figure: the angle (angle swept from 0 to 12 in each checkpoint's own top-2 PCA)
    over all 46 checkpoints, median over seeds per method, plain addition dashed, 360 degrees = closed loop."""
    measures = load_arc_measures_over_training()
    short_labels = ["LoRA-4", "LoRA-16", "LoRA-64", "full FT", "plain addition (control)"]
    figure, axis = plt.subplots(figsize=(style.COMPACT_WIDTH_INCHES, 1.9))
    figure.subplots_adjust(left=0.11, right=0.70, top=0.95, bottom=0.22)
    for short_label, (label, _pattern, color, linestyle) in zip(short_labels, MOD13_TRAJECTORY_GROUPS):
        steps, angles, _ratios = measures[label]
        axis.plot(steps, np.median(angles, axis=0), color=color, linestyle=linestyle, linewidth=1.0, label=short_label)
    format_step_axis(axis)
    axis.axhline(360, color=style.GRAY, linestyle=":", linewidth=0.7, zorder=1, label="360° = closed loop")
    axis.set_ylim(200, 370)
    axis.set_ylabel("arc angle (°)")
    axis.legend(loc="center left", bbox_to_anchor=(1.03, 0.5))
    return save_figure(figure, "gpt2_mod13_arc_angle_over_training_L7")


# ===================================================================================================== 3. boards
BOARD_ORDER = ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]  # as in the interim board figure


CAMERA_ELEVATION_DEGREES = 50


def board_view_basis(activations: np.ndarray) -> np.ndarray:
    """Three orthonormal directions to view a board in, read off the data with the board's own row/column labels:
    the plane holding the 8 column centroids (a ring when the columns wrap), plus the main direction of the 8 row
    centroids after removing that plane. A rigid projection: nothing is stretched or bent."""
    rows, columns = np.arange(64) // 8, np.arange(64) % 8
    column_centroids = np.stack([activations[columns == c].mean(axis=0) for c in range(8)])
    row_centroids = np.stack([activations[rows == r].mean(axis=0) for r in range(8)])
    column_plane = np.linalg.svd(column_centroids - column_centroids.mean(axis=0), full_matrices=False)[2][:2]
    row_residual = row_centroids - row_centroids.mean(axis=0)
    row_residual = row_residual - row_residual @ column_plane.T @ column_plane
    row_direction = np.linalg.svd(row_residual, full_matrices=False)[2][:1]
    return np.vstack([column_plane, row_direction])


def count_edge_crossings(points_2d: np.ndarray, edges: np.ndarray) -> int:
    first, second = np.triu_indices(len(edges), 1)
    e1, e2 = edges[first], edges[second]
    share_a_square = (e1[:, 0] == e2[:, 0]) | (e1[:, 0] == e2[:, 1]) | (e1[:, 1] == e2[:, 0]) | (e1[:, 1] == e2[:, 1])
    a, b, c, d = points_2d[edges[first, 0]], points_2d[edges[first, 1]], points_2d[edges[second, 0]], points_2d[edges[second, 1]]
    orient = lambda p, q, r: np.sign((q[:, 0] - p[:, 0]) * (r[:, 1] - p[:, 1]) - (q[:, 1] - p[:, 1]) * (r[:, 0] - p[:, 0]))  # noqa: E731
    crossing = (orient(a, b, c) != orient(a, b, d)) & (orient(c, d, a) != orient(c, d, b))
    return int((crossing & ~share_a_square).sum())


def clearest_camera(points_3d: np.ndarray, edges: np.ndarray) -> tuple[int, int]:
    """(elevation, azimuth) of the orthographic camera: elevation fixed at CAMERA_ELEVATION_DEGREES for every panel (high
    enough that the column ring is seen open, not edge-on); azimuth = the one with the fewest crossing board edges."""
    best = None
    for elevation in (CAMERA_ELEVATION_DEGREES,):
        for azimuth in range(0, 360, 10):
            e, a = np.radians(elevation), np.radians(azimuth)
            screen = np.array([[-np.sin(a), np.cos(a), 0.0], [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)]])
            score = (count_edge_crossings(points_3d @ screen.T, edges), azimuth)
            if best is None or score < best[0]:
                best = (score, (elevation, azimuth))
    return best[1]


def make_boards_figure() -> Path:
    """Drawn at a width of 5.5 in, so every label prints at >= 5.5 pt."""
    decision = json.loads((REPOSITORY_ROOT / "results" / "board_lora_decision" / "decision.json").read_text())
    figure = plt.figure(figsize=(style.COMPACT_WIDTH_INCHES, 2.6))
    grid = figure.add_gridspec(2, 5, left=0.045, right=0.925, top=0.99, bottom=0.11, wspace=0.0, hspace=0.08)
    scatter = None
    for row, method in enumerate(("lora16", "full")):
        for column, board in enumerate(BOARD_ORDER):
            axis = figure.add_subplot(grid[row, column], projection="3d")
            activations = np.load(REPOSITORY_ROOT / "data" / "board_lora_runs" / f"lean__{board}__{method}__seed0" /
                                  "geometry_step03000.npz")["square_walk_context"][SITE_INDEX].astype(np.float64)
            activations = activations - activations.mean(axis=0)
            points = activations @ board_view_basis(activations).T
            share_of_variance = (points ** 2).sum() / (activations ** 2).sum()
            edges = np.array(list_undirected_edges(board, 8))
            seam_edges = set(list_seam_crossing_edges(board, 8))
            for first_square, second_square in edges:
                is_seam = (first_square, second_square) in seam_edges
                axis.plot(*points[[first_square, second_square]].T, color=style.VERMILLION if is_seam else "#B5B5B5",
                          linewidth=0.55 if is_seam else 0.35, zorder=1)
            scatter = axis.scatter(*points.T, c=np.arange(64) % 8, cmap="viridis", s=7, edgecolors="white",
                                   linewidths=0.25, depthshade=False, zorder=2)
            elevation, azimuth = clearest_camera(points, edges)
            axis.view_init(elev=elevation, azim=azimuth)
            axis.set_proj_type("ortho")
            axis.set_box_aspect(np.ptp(points, axis=0), zoom=1.35)
            axis.set_axis_off()
            rho = decision["models"][f"lean__{board}__{method}__seed0"]["q1"]["final_primary_site_statistics"]["global"]["rho_by_candidate"]
            best_other = max((value, name) for name, value in rho.items() if name != board)
            if row == 1:
                axis.text2D(0.5, -0.02, style.TOPOLOGY_LABELS[board], transform=axis.transAxes, ha="center", va="top",
                            fontsize=6.5, fontweight="bold",
                            color=style.TOPOLOGY_COLORS[board] if board != "flat_grid" else "#444444")
            if column == 0:
                axis.text2D(-0.06, 0.5, f"GPT-2 {style.METHOD_LABELS[method]}", transform=axis.transAxes, rotation=90,
                            ha="center", va="center", fontsize=6.5, fontweight="bold", color=style.METHOD_COLORS[method])
            print(f"board view {method:6s} {board:13s} own-board rho {rho[board]:.2f}, best other {best_other[0]:.2f} "
                  f"({best_other[1]}); camera elev {elevation} azim {azimuth:3d}; "
                  f"3-D view holds {share_of_variance:.0%} of the variance")
    colorbar_axis = figure.add_axes([0.94, 0.40, 0.01, 0.30])
    colorbar = figure.colorbar(scatter, cax=colorbar_axis, ticks=[0, 7])
    colorbar.ax.set_yticklabels(["1", "8"])
    colorbar.set_label("board column", labelpad=-2)
    colorbar.outline.set_visible(False)
    figure.legend(handles=[plt.Line2D([], [], color="#B5B5B5", linewidth=0.8, label="neighboring squares"),
                           plt.Line2D([], [], color=style.VERMILLION, linewidth=0.8, label="neighbors across the board's border")],
                  loc="center", bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=1.6)
    return save_figure(figure, "gpt2_boards_square_map_3d_L7_step3000_seed0")


def main() -> None:
    style.apply_style()
    for make in (make_calendar_figure, make_calendar_finetuned_own_pca_figure, make_mod13_figure,
                 make_mod13_arc_angle_over_training_figure, make_boards_figure):
        print("saved", make())


if __name__ == "__main__":
    main()
