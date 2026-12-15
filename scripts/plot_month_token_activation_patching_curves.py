"""Pre-registration 16: month-token activation patching, the per-site curves of the 18 models (one figure, descriptive).

  A  IA_whole by site (all ordered month pairs), per group: seed mean (thick, markers) and each seed (thin).
  B  IA_direction_raw by site (April↔August pairs), per group, the same way; grey band: at each site, the range over
     the 18 models of each model's random-direction band (95th percentile of 20 random directions). The decision
     reads the band at L7 only (marked).
  C  EM_cf after ablate_raw by site (statements starting at April or August), per group, the same way; dashed: the
     group's unpatched EM_cf on the same statements (seed mean).

The curves come from src/analysis/month_token_activation_patching_decisions.py, with the decision script's refusal
and validity rules: nothing is drawn if the inputs are refused (exit 2) or a validity check fails (exit 1).
Okabe-Ito colours plus a marker per group (identity is not carried by colour alone). Writes PNG (300 dpi) and PDF.

  .venv/bin/python scripts/plot_month_token_activation_patching_curves.py \
      --results-root results/month_token_activation_patching \
      --config configs/month_token_activation_patching_models.yaml \
      --output-directory figures/month_token_activation_patching
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "figures"))

import figure_style as style  # noqa: E402  (selects the Agg backend)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.analysis import month_token_activation_patching_decisions as d  # noqa: E402

DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "month_token_activation_patching"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "month_token_activation_patching_models.yaml"
DEFAULT_OUTPUT_DIRECTORY = REPO_ROOT / "figures" / "month_token_activation_patching"
OUTPUT_STEM = "prereg16_month_token_patching_curves_by_site"

# Fixed colour meaning: E1 sources as SPACE_COLORS, the pre-registration 12 baseline grey (as in its figures).
# Checked with the dataviz validator (all pairs): CVD worst dE 13.1, normal-vision worst dE 15.1.
GROUP_STYLES = {
    "prereg09_lora16": dict(color=style.SKY_BLUE, marker="o", label="pre-reg 09 LoRA-16 (best step)"),
    "prereg09_full": dict(color=style.ORANGE, marker="s", label="pre-reg 09 full fine-tuning (best step)"),
    "prereg12_baseline": dict(color=style.GRAY, marker="D", label="pre-reg 12 baseline (step 800)"),
    "prereg12_e1_raw": dict(color=style.SPACE_COLORS["raw"], marker="^", label="pre-reg 12 E1, raw direction (step 800)"),
    "prereg12_e1_sae": dict(color=style.SPACE_COLORS["sae"], marker="v", label="pre-reg 12 E1, SAE direction (step 800)"),
    "prereg12_e1_bsf": dict(color=style.SPACE_COLORS["bsf"], marker="P", label="pre-reg 12 E1, BSF direction (step 800)"),
}
SITE_POSITIONS = np.arange(len(d.SITE_NAMES))
GROUP_DODGE = 0.06  # horizontal offset between groups, so that equal values stay visible


def as_array(curve: dict) -> np.ndarray:
    return np.array([np.nan if curve.get(site) is None else curve[site] for site in d.SITE_NAMES], dtype=float)


def group_labels(decision: dict, group: str) -> list[str]:
    return [model["label"] for model in decision["models"] if model["group"] == group]


def ablation_curve(readouts: dict, field: str) -> dict:
    return {site: readouts["ablation_by_site"][site][field] for site in d.SITE_NAMES}


def draw_groups(axis, decision: dict, model_curve, mean_key: str) -> None:
    """Thin line per seed, thick line with markers for the seed mean (undefined points leave gaps)."""
    per_model = decision["descriptive"]["per_model"]
    for group_number, group in enumerate(d.GROUPS):
        group_style = GROUP_STYLES[group]
        positions = SITE_POSITIONS + (group_number - (len(d.GROUPS) - 1) / 2) * GROUP_DODGE
        for label in group_labels(decision, group):
            axis.plot(positions, as_array(model_curve(per_model[label])), color=group_style["color"],
                      linewidth=0.5, alpha=0.55, zorder=2)
        mean = as_array(decision["descriptive"]["group_seed_means"][group][mean_key])
        axis.plot(positions, mean, color=group_style["color"], marker=group_style["marker"], markersize=3.2,
                  markeredgecolor="white", markeredgewidth=0.4, linewidth=1.3, zorder=3, label=group_style["label"])


def tidy_site_axis(axis, ylabel: str, title: str, show_xlabel: bool) -> None:
    axis.set_xticks(SITE_POSITIONS)
    axis.set_xticklabels(d.SITE_NAMES)
    axis.set_xlim(-0.4, len(d.SITE_NAMES) - 0.6)
    axis.set_ylim(-0.03, 1.05)
    axis.set_ylabel(ylabel)
    axis.set_title(title, loc="left", fontsize=6.5, color="#222222")
    if show_xlabel:
        axis.set_xlabel("site at the month token (L0_embed = embeddings; Lk = residual stream after block k)")


def threshold_line(axis, value: float, text: str) -> None:
    axis.axhline(value, color=style.GRAY, linestyle=":", linewidth=0.7, zorder=1)
    axis.text(1.0, value, f" {text}", transform=axis.get_yaxis_transform(), fontsize=5, color="#555555",
              ha="left", va="center")


def draw_whole_panel(axis, decision: dict) -> None:
    draw_groups(axis, decision, lambda readouts: readouts["ia_whole_by_site"], "ia_whole_by_site")
    threshold_line(axis, d.HANDOFF_IA, "0.5 (H)")
    tidy_site_axis(axis, "IA$_{whole}$ (interchange rate)",
                   "Whole activation at the month token replaced by the source prompt's (all 132 ordered month pairs)",
                   show_xlabel=False)


def draw_direction_panel(axis, decision: dict) -> None:
    per_model = decision["descriptive"]["per_model"]
    bands = np.vstack([as_array(per_model[model["label"]]["random_band_by_site"]) for model in decision["models"]])
    with np.errstate(all="ignore"):
        defined = ~np.all(np.isnan(bands), axis=0)
        low = np.where(defined, np.nanmin(np.where(np.isnan(bands), np.inf, bands), axis=0), np.nan)
        high = np.where(defined, np.nanmax(np.where(np.isnan(bands), -np.inf, bands), axis=0), np.nan)
    axis.fill_between(SITE_POSITIONS, low, high, color=style.LIGHT_GRAY, alpha=0.9, linewidth=0, zorder=1)
    position = d.site_index(d.DIRECTION_SITE)
    axis.axvline(position, color="#B0B0B0", linewidth=0.6, linestyle="--", zorder=1)
    axis.text(position, 1.04, f"{d.DIRECTION_SITE}: Q2 decision site", fontsize=5, color="#555555", ha="center",
              va="bottom")
    draw_groups(axis, decision, lambda readouts: readouts["ia_direction_raw_by_site"], "ia_direction_raw_by_site")
    threshold_line(axis, d.DIRECTION_USE_IA, "0.5")
    tidy_site_axis(axis, "IA$_{direction\\ raw}$ (interchange rate)",
                   "Component along the April↔August raw direction replaced by the source prompt's (April↔August pairs)",
                   show_xlabel=False)


def draw_ablation_panel(axis, decision: dict) -> None:
    for group in d.GROUPS:
        clean = as_array(decision["descriptive"]["group_seed_means"][group]["ablation_em_cf_clean_by_site"])
        if not np.all(np.isnan(clean)):
            axis.axhline(float(np.nanmean(clean)), color=GROUP_STYLES[group]["color"], linestyle="--", linewidth=0.7,
                         zorder=1)
    draw_groups(axis, decision, lambda readouts: ablation_curve(readouts, "em_cf"), "ablation_em_cf_by_site")
    tidy_site_axis(axis, "EM$_{cf}$ after the ablation",
                   "April↔August raw direction removed at the month token (statements starting at April or August)",
                   show_xlabel=True)


def legend_handles() -> tuple[list, list[str]]:
    handles = [Line2D([], [], color=s["color"], marker=s["marker"], markersize=3.2, markeredgecolor="white",
                      markeredgewidth=0.4, linewidth=1.3) for s in GROUP_STYLES.values()]
    labels = [f"{s['label']}: seed mean" for s in GROUP_STYLES.values()]
    handles += [Line2D([], [], color="#555555", linewidth=0.5, alpha=0.55),
                Patch(color=style.LIGHT_GRAY, linewidth=0),
                Line2D([], [], color="#555555", linestyle="--", linewidth=0.7)]
    labels += ["each seed (thin)", "B: range over the 18 models of the random-direction band (95th pct. of 20)",
               "C: unpatched EM$_{cf}$, seed mean (dashed, group colour)"]
    return handles, labels


def draw_figure(decision: dict, output_directory: Path) -> list[Path]:
    style.apply_style()
    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 7.2))
    grid = figure.add_gridspec(3, 1, left=0.08, right=0.95, top=0.96, bottom=0.13, hspace=0.42)
    for row, (letter, draw) in enumerate((("A", draw_whole_panel), ("B", draw_direction_panel),
                                          ("C", draw_ablation_panel))):
        axis = figure.add_subplot(grid[row, 0])
        draw(axis, decision)
        style.panel_label(axis, letter, x_offset=-0.075, y_offset=1.03)
    figure.legend(*legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.4)
    output_directory.mkdir(parents=True, exist_ok=True)
    stem = output_directory / OUTPUT_STEM
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    figure.savefig(paths[0], dpi=300, bbox_inches="tight", pad_inches=0.02)
    figure.savefig(paths[1], bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args(argv)
    try:
        decision = d.decide_from_files(args.results_root, args.config)
    except d.PatchingDecisionRefused as refusal:
        print("REFUSED: nothing drawn. Reasons:")
        for reason in refusal.reasons:
            print(f"  - {reason}")
        return 2
    if decision["status"] != d.DECIDED:
        print("INVALID: a validity check failed (pre-registration 16, section 6), nothing drawn:")
        for reason in decision["invalid_reasons"]:
            print(f"  - {reason}")
        return 1
    for path in draw_figure(decision, args.output_directory):
        print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
