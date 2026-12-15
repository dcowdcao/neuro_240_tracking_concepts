"""Pre-registration 12 (E1 and D3): learning curves and geometry of the training-time intervention runs.

Reads results/training_time_interventions/<run>/ (fetched by scripts/decide_training_time_interventions.py) and draws
whatever runs are there, so it can be re-run as stages 2 and 3 come in. Shared figure style.

  Row 1, D3 (geometry-aware injection), one panel per seed: critical swapped-calendar test exact match (EM_cf) by
         step for the baseline, the burst at the online formation step and the step-300 control; burst windows
         shaded; triangles = pre-registration 09's A_90 (the first step from which EM_cf stays >= 0.90).
  Row 2, E1 (expression shaping, erase), DualRate target 0.001 (the calibrated target of every source):
         D  EM_cf by step, E  raw swap score S at L7 by step (dotted: pre-registration 09's band 0.041),
         F  step 800, every E1 run (all targets and seeds): raw S against EM_cf.
  Row 3, E1 timing (Q2), one panel per seed: EM_cf by step for the baseline and E1 (bsf direction, target 0.001)
         switched on at step 0, 50 or 200 (the later starts continue from the baseline's checkpoint).

Three files: the combined figure (rows 1-3), and for slides the D3 row alone and the E1 rows alone.

  .venv/bin/python scripts/plot_training_time_interventions_e1_d3.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "figures"))

import figure_style as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis import training_time_interventions_decisions as d  # noqa: E402

RUNS_DIR = REPOSITORY_ROOT / "results" / "training_time_interventions"
OUTPUT_DIR = REPOSITORY_ROOT / "figures" / "training_time_interventions"
OUTPUT = OUTPUT_DIR / "prereg12_e1_d3_learning_curves_and_geometry"
OUTPUT_D3_ONLY = OUTPUT_DIR / "prereg12_d3_geometry_aware_injection_learning_curves"
OUTPUT_E1_ONLY = OUTPUT_DIR / "prereg12_e1_expression_shaping_behaviour_geometry_and_timing"
TIMING_SOURCE = "bsf"  # Q2's source by the frozen rule (no WORKS / PARTIAL source: the most negative mean Delta)
TIMING_STYLES = {0: dict(linestyle="-", label="E1 from step 0"), 50: dict(linestyle="--", label="E1 from step 50"),
                 200: dict(linestyle=":", label="E1 from step 200")}
BASELINE_COLOR = style.GRAY
D3_COLOR, CONTROL_COLOR = style.SKY_BLUE, style.ORANGE  # validated against the gray baseline (CVD dE >= 13)
E1_TARGET = 0.001
TARGET_MARKERS = {0.1: "o", 0.01: "s", 0.001: "^"}


def behaviour(name: str) -> list[dict] | None:
    path = RUNS_DIR / name / "behaviour_by_checkpoint.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else None


def swap_scores(name: str) -> tuple[list[int], list[float]] | None:
    path = RUNS_DIR / name / "geometry_metrics_by_checkpoint.jsonl"
    if not path.exists():
        return None
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return ([r["step"] for r in records],
            [r["sites"][d.PRIMARY_SITE]["months"][d.SWAP_ARM]["S"] for r in records])


def curve(records: list[dict]) -> tuple[list[int], list[float]]:
    return [r["step"] for r in records], [r[d.EM_CF] for r in records]


def tidy_step_axis(axis, ylabel: str | None, ylim=(-0.03, 1.03)) -> None:
    axis.set_xlim(0, 800)
    axis.set_xticks([0, 200, 400, 600, 800])
    axis.set_ylim(*ylim)
    axis.set_xlabel("training step")
    if ylabel:
        axis.set_ylabel(ylabel)


def draw_d3_seed(axis, seed: int) -> None:
    runs = {"baseline": behaviour(d.baseline_run(seed)), "D3": behaviour(d.d3_run(seed, False)),
            "control": behaviour(d.d3_run(seed, True))}
    formation = d.formation_step(runs["D3"]) if runs["D3"] else None
    if formation is not None:
        axis.axvspan(formation, formation + 50, color=D3_COLOR, alpha=0.15, linewidth=0, zorder=0)
    axis.axvspan(300, 350, color=CONTROL_COLOR, alpha=0.15, linewidth=0, zorder=0)
    axis.axhline(d.A90_BAR, color=style.GRAY, linestyle=":", linewidth=0.6, zorder=1)
    styles = {"baseline": dict(color=BASELINE_COLOR, linewidth=0.9, label="baseline (no burst)"),
              "D3": dict(color=D3_COLOR, linewidth=1.1, label="burst at formation (D3)"),
              "control": dict(color=CONTROL_COLOR, linewidth=1.1, linestyle="--", label="burst at step 300 (control)")}
    for key in ("baseline", "control", "D3"):
        if runs[key]:
            axis.plot(*curve(runs[key]), zorder=2, **styles[key])
            a90 = d.a90_step(runs[key])
            if a90 is not None and key != "baseline":
                axis.plot([a90], [1.02], marker="v", markersize=3.5, color=styles[key]["color"], clip_on=False, zorder=3)
    axis.text(0.98, 0.04, f"seed {seed}", transform=axis.transAxes, ha="right", va="bottom", fontsize=5.5, color="#222222")
    tidy_step_axis(axis, "swap accuracy (EM$_{cf}$)" if seed == 0 else None)


def e1_runs_at_target(source: str) -> list[tuple[int, str]]:
    return [(seed, d.e1_run(source, E1_TARGET, seed)) for seed in d.SEEDS if behaviour(d.e1_run(source, E1_TARGET, seed))]


def draw_e1_curves(axis, geometry: bool) -> None:
    for seed in d.SEEDS:
        name = d.baseline_run(seed)
        data = swap_scores(name) if geometry else (curve(behaviour(name)) if behaviour(name) else None)
        if data:
            axis.plot(*data, color=BASELINE_COLOR, linewidth=0.9, zorder=2, label="baseline" if seed == 0 else None)
    for source in d.SOURCES:
        for index, (seed, name) in enumerate(e1_runs_at_target(source)):
            data = swap_scores(name) if geometry else curve(behaviour(name))
            if data:
                axis.plot(*data, color=style.SPACE_COLORS[source], linewidth=1.0, zorder=3,
                          label=f"E1, {style.SPACE_LABELS[source].replace(' activations', '')} direction" if index == 0 else None)
    if geometry:
        axis.axhline(d.FORMATION_BAND, color=style.GRAY, linestyle=":", linewidth=0.6, zorder=1)
        axis.axhline(0.0, color="#B0B0B0", linewidth=0.5, zorder=1)
        tidy_step_axis(axis, "raw swap score S (L7)", ylim=(-0.45, 0.6))  # S < 0: April / August moved against the swap
    else:
        axis.axhline(d.A90_BAR, color=style.GRAY, linestyle=":", linewidth=0.6, zorder=1)
        tidy_step_axis(axis, "swap accuracy (EM$_{cf}$)")


def draw_e1_endpoint(axis) -> None:
    for seed in d.SEEDS:
        records, scores = behaviour(d.baseline_run(seed)), swap_scores(d.baseline_run(seed))
        if records and scores:
            axis.scatter([scores[1][-1]], [d.final_record(records)[d.EM_CF]], s=14, color=BASELINE_COLOR,
                         edgecolors="white", linewidths=0.4, zorder=3, label="baseline" if seed == 0 else None)
    for source in d.SOURCES:
        for target in d.TARGETS_STRONGEST_FIRST:
            for seed in d.SEEDS:
                name = d.e1_run(source, target, seed)
                records, scores = behaviour(name), swap_scores(name)
                if not (records and scores and d.final_record(records)):
                    continue
                axis.scatter([scores[1][-1]], [d.final_record(records)[d.EM_CF]], s=14, marker=TARGET_MARKERS[target],
                             color=style.SPACE_COLORS[source], edgecolors="white", linewidths=0.4, zorder=4)
    axis.axvline(d.FORMATION_BAND, color=style.GRAY, linestyle=":", linewidth=0.6, zorder=1)
    for target, marker in TARGET_MARKERS.items():
        axis.scatter([], [], marker=marker, s=14, color="#555555", label=f"target {target:g}")
    axis.axvline(0.0, color="#B0B0B0", linewidth=0.5, zorder=1)
    axis.set_xlim(-0.22, 0.42)
    axis.set_ylim(-0.03, 1.08)
    axis.set_xlabel("raw swap score S at step 800")
    axis.set_ylabel("swap accuracy at step 800")
    axis.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)


def draw_e1_timing_seed(axis, seed: int, ylabel: bool) -> None:
    baseline = behaviour(d.baseline_run(seed))
    if baseline:
        axis.plot(*curve(baseline), color=BASELINE_COLOR, linewidth=0.9, zorder=2, label="baseline")
    axis.axhline(d.A90_BAR, color=style.GRAY, linestyle=":", linewidth=0.6, zorder=1)
    for start, line_style in TIMING_STYLES.items():
        records = behaviour(d.e1_run(TIMING_SOURCE, E1_TARGET, seed, start))
        if records:
            axis.plot(*curve(records), color=style.SPACE_COLORS[TIMING_SOURCE], linewidth=1.0, zorder=3, **line_style)
        if start:
            axis.axvline(start, color="#B0B0B0", linewidth=0.5, zorder=1)
    axis.text(0.98, 0.04, f"seed {seed}", transform=axis.transAxes, ha="right", va="bottom", fontsize=5.5, color="#222222")
    tidy_step_axis(axis, "swap accuracy (EM$_{cf}$)" if ylabel else None)


def draw_d3_row(figure, grid_row, letters: str):
    handles = None
    for seed in d.SEEDS:
        axis = figure.add_subplot(grid_row[seed])
        draw_d3_seed(axis, seed)
        style.panel_label(axis, letters[seed])
        if seed == 0:
            handles = axis.get_legend_handles_labels()
    return handles


def draw_e1_rows(figure, row_main, row_timing, letters: str):
    curves = figure.add_subplot(row_main[0])
    draw_e1_curves(curves, geometry=False)
    style.panel_label(curves, letters[0])
    geometry_axis = figure.add_subplot(row_main[1])
    draw_e1_curves(geometry_axis, geometry=True)
    style.panel_label(geometry_axis, letters[1])
    endpoint = figure.add_subplot(row_main[2])
    draw_e1_endpoint(endpoint)
    style.panel_label(endpoint, letters[2])
    timing_handles = None
    for seed in d.SEEDS:
        axis = figure.add_subplot(row_timing[seed])
        draw_e1_timing_seed(axis, seed, ylabel=seed == 0)
        style.panel_label(axis, letters[3 + seed])
        if seed == 0:
            timing_handles = axis.get_legend_handles_labels()
    return curves.get_legend_handles_labels(), timing_handles


def save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    print("saved", path.with_suffix(".png"))


def legend_row(figure, handles, y: float, ncol: int) -> None:
    figure.legend(*handles, loc="center", bbox_to_anchor=(0.53, y), ncol=ncol, columnspacing=1.6)


def main() -> None:
    style.apply_style()

    # combined: D3 (A-C), E1 (D-F), E1 timing (G-I)
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 6.4))
    grid = figure.add_gridspec(3, 3, left=0.07, right=0.99, top=0.95, bottom=0.11, wspace=0.28, hspace=0.75)
    d3_handles = draw_d3_row(figure, [grid[0, c] for c in range(3)], "ABC")
    e1_handles, timing_handles = draw_e1_rows(figure, [grid[1, c] for c in range(3)], [grid[2, c] for c in range(3)],
                                              "DEFGHI")
    legend_row(figure, d3_handles, 0.685, 3)
    legend_row(figure, e1_handles, 0.375, 4)
    legend_row(figure, timing_handles, 0.025, 4)
    save(figure, OUTPUT)

    # slides: D3 alone
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 2.3))
    grid = figure.add_gridspec(1, 3, left=0.07, right=0.99, top=0.88, bottom=0.30, wspace=0.28)
    legend_row(figure, draw_d3_row(figure, [grid[0, c] for c in range(3)], "ABC"), 0.04, 3)
    save(figure, OUTPUT_D3_ONLY)

    # slides: E1 alone (behaviour, geometry, end point; timing)
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 4.4))
    grid = figure.add_gridspec(2, 3, left=0.07, right=0.99, top=0.93, bottom=0.16, wspace=0.28, hspace=0.75)
    e1_handles, timing_handles = draw_e1_rows(figure, [grid[0, c] for c in range(3)], [grid[1, c] for c in range(3)],
                                              "ABCDEF")
    legend_row(figure, e1_handles, 0.535, 4)
    legend_row(figure, timing_handles, 0.035, 4)
    save(figure, OUTPUT_E1_ONLY)


if __name__ == "__main__":
    main()
