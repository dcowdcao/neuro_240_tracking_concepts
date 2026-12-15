"""EXPLORATORY (not pre-registered): where SAE latents, BSF blocks and the raw activations sit on GPT-2 small's month
circle (base model, layer 7 = blocks.6.hook_resid_post, raw activations of the 24 Step-0 templates per month).

Featurizers (all fitted on the BASE model):
  public SAE  gpt2-small-res-jb, blocks.7.hook_resid_pre (= our L7), 24,576 latents, raw inputs;
  our SAE     pre-registration 08 winner sae_k48_owt (BatchTopK, 6,144 latents, k = 48);
  our BSF     pre-registration 08 winner bsf3_l16_owt (vanilla BSF, 2,048 blocks of 3, 16 active blocks).
Codes come from src.analysis.featurizer_manifold_metrics.encode_to_unit_codes (each featurizer's own input
normaliser), and the units examined are each featurizer's pre-registered statistical support
(calendar_capture_supports), first NUM_UNITS units in selection order.

Per unit: firing on a month = the mean over the 24 templates of the unit's code magnitude (|code| for a latent, the
code's L2 norm for a block). A unit "covers" the months where its firing is >= HALF_PEAK of its own peak; it is a
detector if it covers 1 month, an arc if 2-11, all-month if 12. For a BSF block the 3 code coordinates are also read
as a point: the 12 month means of those points are tested for a circle with cyclic RSA (Spearman rho between their
pairwise distances and the calendar distance; permutation p over month labels). The SAE comparison at the same
dimension is the best triple of its first NUM_UNITS latents (searched exhaustively, which favours the SAE).

Figure (shared style; no titles):
  A raw activations: the 288 prompts in the top-2 PCA of the month centroids, centroids labelled.
  B-D the month circle with each examined unit drawn as an arc over the months it covers (public SAE, our SAE, our BSF).
  E counts of detectors / arcs / all-month units per featurizer.
  F firing across the months for example units.
  G how many dimensions of units it takes to hold the circle: greedy forward selection over each featurizer's examined
    units maximising the cyclic RSA of the month means of their codes (same rule for all three), against the raw
    activations; the exhaustive best SAE triple is marked too.
Outputs: figures/exploratory/gpt2_month_circle_sae_bsf_units_L7.{pdf,png} and
         results/exploratory/featurizer_units_on_gpt2_month_circle.json (all plotted numbers).
Run from the repo root: .venv/bin/python scripts/exploratory/plot_featurizer_units_on_gpt2_month_circle.py
Laptop CPU, about a minute; reads cached activations and featurizer weights only.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "figures"))
import figure_style as style  # noqa: E402
from figure_style import plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from src.analysis.featurizer_manifold_metrics import calendar_capture_supports  # noqa: E402
from src.featurizers.pretrained_sae_reference import load_pretrained_sae_reference  # noqa: E402
from src.featurizers.training import load_featurizer_from_state  # noqa: E402

BASE_ACTIVATIONS = REPOSITORY_ROOT / "results/gate_geometry_cache/seeds__T-lora16__april_august__seed0/geometry_step00000.npz"
SITE_INDEX = 7  # blocks.6.hook_resid_post
FEATURIZER_STATES = {
    "sae": REPOSITORY_ROOT / "results/featurizers_gpt2/featurizer_states/base__batchtopk_sae__l16__seed0.pt",
    "bsf": REPOSITORY_ROOT / "results/featurizers_gpt2/featurizer_states/base__vanilla_bsf__l16__seed0.pt",
}
FEATURIZER_ORDER = ["public_sae", "sae", "bsf"]
FEATURIZER_LABELS = {"public_sae": "public SAE\n(24,576 latents)", "sae": "our SAE\n(6,144 latents)",
                     "bsf": "our BSF\n(2,048 blocks of 3)"}
FEATURIZER_SHORT = {"public_sae": "public SAE", "sae": "our SAE", "bsf": "our BSF"}
FEATURIZER_COLORS = {"public_sae": style.SKY_BLUE, "sae": style.BLUE, "bsf": style.VERMILLION}
NUM_UNITS = 16
HALF_PEAK = 0.5
PERMUTATIONS = 10_000
BSF_EXAMPLE_BLOCK = 925
GREEDY_MAX_DIMENSIONS = 9
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
UNIT_KIND_COLORS = {"detector": style.ORANGE, "arc": style.GREEN, "all-month": style.GRAY}
OUTPUT_FIGURE = REPOSITORY_ROOT / "figures" / "exploratory" / "gpt2_month_circle_sae_bsf_units_L7"
OUTPUT_NUMBERS = REPOSITORY_ROOT / "results" / "exploratory" / "featurizer_units_on_gpt2_month_circle.json"

# A cyclic 12-colour scale for the months: evenly spaced hues at one lightness and saturation, so no month fades out.
import colorsys  # noqa: E402

MONTH_COLORS = [colorsys.hls_to_rgb((0.58 + index / 12) % 1.0, 0.50, 0.55) for index in range(12)]


def load_featurizers() -> dict:
    featurizers = {"public_sae": load_pretrained_sae_reference("cpu")}
    for name, path in FEATURIZER_STATES.items():
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(path, weights_only=False), "cpu")
        featurizer.eval()
        featurizers[name] = (featurizer, normalizer)
    return featurizers


def cyclic_rsa(points: np.ndarray) -> float:
    n = len(points)
    distances = np.linalg.norm(points[:, None] - points[None], axis=-1)
    i, j = np.triu_indices(n, 1)
    return float(spearmanr(distances[i, j], np.minimum(j - i, n - (j - i)))[0])


def cyclic_rsa_permutation_p(points: np.ndarray, rng: np.random.Generator) -> float:
    observed = cyclic_rsa(points)
    exceed = sum(cyclic_rsa(points[rng.permutation(len(points))]) >= observed for _ in range(PERMUTATIONS))
    return (exceed + 1) / (PERMUTATIONS + 1)


def unit_kind(width: int) -> str:
    return "detector" if width == 1 else "all-month" if width == 12 else "arc"


def analyse(activations: np.ndarray, featurizers: dict) -> dict:
    """Per featurizer: codes [12, 24, U, s] of the examined units, their month firing, coverage and kind."""
    rng = np.random.default_rng(0)
    results = {}
    for name in FEATURIZER_ORDER:
        featurizer, normalizer = featurizers[name]
        codes, _geometric, statistical = calendar_capture_supports(featurizer, normalizer, activations.astype(np.float32))
        units = statistical.selected_units[:NUM_UNITS]
        unit_codes = codes[:, units, :].reshape(12, 24, len(units), featurizer.unit_size)
        firing = np.linalg.norm(unit_codes, axis=-1).mean(axis=1)  # [12 months, units]
        rows = []
        for index, unit in enumerate(units):
            curve = firing[:, index]
            covered = curve >= HALF_PEAK * curve.max()
            row = {"unit": int(unit), "rank_in_statistical_support": index + 1, "firing_by_month": curve.tolist(),
                   "peak_month": MONTHS[int(curve.argmax())], "months_covered": [MONTHS[m] for m in np.flatnonzero(covered)],
                   "width": int(covered.sum()), "kind": unit_kind(int(covered.sum()))}
            if featurizer.unit_size == 3:
                month_points = unit_codes[:, :, index, :].mean(axis=1)
                row["block_code_cyclic_rsa"] = cyclic_rsa(month_points)
                row["block_code_cyclic_rsa_permutation_p"] = cyclic_rsa_permutation_p(month_points, rng)
            rows.append(row)
        results[name] = {"units": rows, "unit_codes": unit_codes, "unit_ids": units}
    # How many dimensions of units does it take to hold the circle? Greedy forward selection over each featurizer's
    # examined units, maximising the cyclic RSA of the month means of the selected units' codes (same rule for all).
    for name in FEATURIZER_ORDER:
        month_codes = results[name]["unit_codes"].mean(axis=1)  # [12, units, s]
        chosen, curve = [], []
        while len(chosen) * month_codes.shape[2] < GREEDY_MAX_DIMENSIONS:
            best = max((k for k in range(NUM_UNITS) if k not in chosen),
                       key=lambda k: cyclic_rsa(month_codes[:, chosen + [k], :].reshape(12, -1)))
            chosen.append(best)
            curve.append({"dimensions": len(chosen) * month_codes.shape[2], "added_unit": int(results[name]["unit_ids"][best]),
                          "cyclic_rsa": cyclic_rsa(month_codes[:, chosen, :].reshape(12, -1))})
        results[name]["greedy_circle_curve"] = curve
    # The SAE at the BSF's dimension, searched exhaustively: the best triple of its examined latents.
    sae_codes = results["sae"]["unit_codes"][..., 0]  # [12, 24, units]
    best = max(itertools.combinations(range(NUM_UNITS), 3),
               key=lambda triple: cyclic_rsa(sae_codes[:, :, list(triple)].mean(axis=1)))
    best_points = sae_codes[:, :, list(best)].mean(axis=1)
    results["sae_best_triple"] = {"units": [int(results["sae"]["unit_ids"][k]) for k in best],
                                  "cyclic_rsa": cyclic_rsa(best_points),
                                  "cyclic_rsa_permutation_p": cyclic_rsa_permutation_p(best_points, rng),
                                  "positions": list(best)}
    return results


# --------------------------------------------------------------------------------------------------------- drawing
def month_angles(centroids_2d: np.ndarray) -> np.ndarray:
    return np.arctan2(centroids_2d[:, 1] - centroids_2d[:, 1].mean(), centroids_2d[:, 0] - centroids_2d[:, 0].mean())


def month_sectors(angles: np.ndarray) -> list[tuple[float, float]]:
    """(start, end) angle of each month's sector: from half-way to the previous month, through the month's own
    angle, to half-way to the next month (signed half-gaps, so the sector never wraps the wrong way round)."""
    sectors = []
    for m in range(12):
        to_previous = np.angle(np.exp(1j * (angles[(m - 1) % 12] - angles[m]))) / 2
        to_next = np.angle(np.exp(1j * (angles[(m + 1) % 12] - angles[m]))) / 2
        sectors.append((angles[m] + to_previous, angles[m] + to_next))
    return sectors


def tidy_square_axis(axis, margin=0.06) -> None:
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(margin)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)


def draw_raw_panel(axis, prompts_2d: np.ndarray, centroids_2d: np.ndarray) -> None:
    for m in range(12):
        axis.scatter(*prompts_2d[m].T, s=3, color=MONTH_COLORS[m], linewidths=0, alpha=0.75, zorder=2)
    axis.plot(*np.vstack([centroids_2d, centroids_2d[:1]]).T, color=style.GRAY, linewidth=0.6, zorder=1)
    axis.scatter(*centroids_2d.T, s=14, c=MONTH_COLORS, edgecolors="#222222", linewidths=0.5, zorder=3)
    center = centroids_2d.mean(axis=0)
    for m, name in enumerate(MONTHS):
        outward = (centroids_2d[m] - center) / np.linalg.norm(centroids_2d[m] - center)
        axis.annotate(name, centroids_2d[m], xytext=tuple(7.0 * outward), textcoords="offset points", ha="center",
                      va="center", fontsize=4.8, color="#222222", zorder=4)
    tidy_square_axis(axis, margin=0.12)


def draw_unit_arcs(axis, centroids_2d: np.ndarray, rows: list[dict]) -> None:
    """The month circle (gray) and, outside it, one ring per examined unit (innermost = first selected) covering the
    months it fires on at >= HALF_PEAK of its peak, coloured by the unit's kind."""
    center = centroids_2d.mean(axis=0)
    radius = np.linalg.norm(centroids_2d - center, axis=1).mean()
    angles = month_angles(centroids_2d)
    sectors = month_sectors(angles)
    unit_circle = np.column_stack([np.cos(angles), np.sin(angles)])
    ring_points = center + radius * unit_circle
    axis.plot(*np.vstack([ring_points, ring_points[:1]]).T, color=style.LIGHT_GRAY, linewidth=0.6, zorder=1)
    axis.scatter(*ring_points.T, s=6, c=MONTH_COLORS, linewidths=0, zorder=2)
    for m in (0, 3, 6, 9):  # Jan, Apr, Jul, Oct, to orient the circle
        axis.annotate(MONTHS[m], center + 0.74 * radius * unit_circle[m], ha="center", va="center", fontsize=4.6,
                      color="#444444")
    for index, row in enumerate(rows):
        ring_radius = radius * (1.16 + 0.075 * index)
        color = UNIT_KIND_COLORS[row["kind"]]
        for m in range(12):
            if MONTHS[m] not in row["months_covered"]:
                continue
            start, end = sectors[m]
            gap = 0.03 * np.sign(end - start)
            arc = np.linspace(start + gap, end - gap, 12)
            axis.plot(center[0] + ring_radius * np.cos(arc), center[1] + ring_radius * np.sin(arc), color=color,
                      linewidth=1.25, solid_capstyle="butt", zorder=3)
    tidy_square_axis(axis, margin=0.03)


def draw_code_points(axis, codes_by_month: np.ndarray) -> None:
    """codes_by_month [12, 24, k]: every prompt's k code coordinates, in the top-2 PCA of the 12 month means of those
    coordinates (the same construction as panel A uses for the raw activations)."""
    codes_by_month = codes_by_month.astype(np.float64)
    month_means = codes_by_month.mean(axis=1)
    mean = month_means.mean(axis=0)
    basis = np.linalg.svd(month_means - mean, full_matrices=False)[2][:2]
    points = (codes_by_month - mean) @ basis.T
    for m in range(12):
        axis.scatter(*points[m].T, s=3, color=MONTH_COLORS[m], linewidths=0, alpha=0.75, zorder=2)
    centroids = points.mean(axis=1)
    axis.plot(*np.vstack([centroids, centroids[:1]]).T, color=style.GRAY, linewidth=0.6, zorder=1)
    axis.scatter(*centroids.T, s=12, c=MONTH_COLORS, edgecolors="#222222", linewidths=0.5, zorder=3)
    tidy_square_axis(axis, margin=0.10)


def make_figure(activations: np.ndarray, results: dict) -> None:
    centroids = activations.mean(axis=1)
    mean = centroids.mean(axis=0)
    basis = np.linalg.svd(centroids - mean, full_matrices=False)[2][:2]
    centroids_2d = (centroids - mean) @ basis.T
    prompts_2d = (activations - mean) @ basis.T

    figure = plt.figure(figsize=(style.TEXT_WIDTH_INCHES, 4.15))
    top = figure.add_gridspec(1, 4, left=0.01, right=0.995, top=0.985, bottom=0.53, wspace=0.10)
    bottom = figure.add_gridspec(1, 4, left=0.075, right=0.995, top=0.42, bottom=0.10, wspace=0.62,
                                 width_ratios=[1.15, 1.25, 0.8, 0.8])

    axis_raw = figure.add_subplot(top[0, 0])
    draw_raw_panel(axis_raw, prompts_2d, centroids_2d)
    axis_raw.set_xlabel("raw activations\n(each dot = one prompt)", fontweight="bold", fontsize=6, labelpad=3)
    style.panel_label(axis_raw, "A", x_offset=0.0, y_offset=0.98)
    for column, name in enumerate(FEATURIZER_ORDER, start=1):
        axis = figure.add_subplot(top[0, column])
        draw_unit_arcs(axis, centroids_2d, results[name]["units"])
        axis.set_xlabel(FEATURIZER_LABELS[name], fontweight="bold", fontsize=6, labelpad=3, color=FEATURIZER_COLORS[name])
        style.panel_label(axis, "BCD"[column - 1], x_offset=0.0, y_offset=0.98)

    # E: kinds of the examined units.
    axis_kinds = figure.add_subplot(bottom[0, 0])
    for row_index, name in enumerate(FEATURIZER_ORDER):
        left = 0
        for kind, color in UNIT_KIND_COLORS.items():
            count = sum(row["kind"] == kind for row in results[name]["units"])
            axis_kinds.barh(row_index, count, left=left, color=color, height=0.62, zorder=2)
            if count:
                axis_kinds.text(left + count / 2, row_index, str(count), ha="center", va="center", fontsize=5,
                                color="white", fontweight="bold", zorder=3)
            left += count
    axis_kinds.set_yticks(range(len(FEATURIZER_ORDER)))
    axis_kinds.set_yticklabels([FEATURIZER_SHORT[name] for name in FEATURIZER_ORDER])
    for tick, name in zip(axis_kinds.get_yticklabels(), FEATURIZER_ORDER):
        tick.set_color(FEATURIZER_COLORS[name])
    axis_kinds.set_xlim(0, NUM_UNITS)
    axis_kinds.set_xticks([0, 4, 8, 12, 16])
    axis_kinds.set_xlabel(f"first {NUM_UNITS} units selected for the months")
    axis_kinds.tick_params(axis="y", length=0)
    axis_kinds.grid(axis="y", visible=False)
    axis_kinds.set_ylim(2.55, -0.95)
    axis_kinds.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color, label=kind)
                               for kind, color in UNIT_KIND_COLORS.items()],
                      loc="upper center", ncol=3, columnspacing=1.0, handlelength=1.0, borderaxespad=0.1)
    style.panel_label(axis_kinds, "E", x_offset=-0.42, y_offset=1.03)

    # F: firing across the months for example units.
    axis_tuning = figure.add_subplot(bottom[0, 1])
    examples = [("public_sae", 17528, style.ORANGE, "-", "public SAE latent 17528"),
                ("sae", 4307, style.GREEN, "-", "our SAE latent 4307"),
                ("sae", 4343, style.GREEN, "--", "our SAE latent 4343"),
                ("bsf", BSF_EXAMPLE_BLOCK, style.GRAY, "-", f"our BSF block {BSF_EXAMPLE_BLOCK}")]
    for name, unit, color, linestyle, label in examples:
        row = next(row for row in results[name]["units"] if row["unit"] == unit)
        curve = np.asarray(row["firing_by_month"])
        axis_tuning.plot(range(12), curve / curve.max(), color=color, linestyle=linestyle, marker="o", markersize=2.0,
                         label=label)
    axis_tuning.axhline(HALF_PEAK, color=style.GRAY, linestyle=":", linewidth=0.7, zorder=1)
    axis_tuning.set_xticks(range(12))
    axis_tuning.set_xticklabels([name[0] for name in MONTHS])
    axis_tuning.set_xlim(-0.4, 11.4)
    axis_tuning.set_ylim(0, 1.32)
    axis_tuning.set_yticks([0, 0.5, 1.0])
    axis_tuning.set_ylabel("firing (÷ own peak)")
    axis_tuning.set_xlabel("month")
    axis_tuning.legend(loc="upper center", ncol=2, columnspacing=0.8, handlelength=1.6, borderaxespad=0.1, fontsize=4.8)
    style.panel_label(axis_tuning, "F", x_offset=-0.22, y_offset=1.03)

    # G: how many dimensions of units it takes to hold the circle.
    axis_circle = figure.add_subplot(bottom[0, 2:])
    raw_rsa = cyclic_rsa(activations.mean(axis=1))
    axis_circle.axhline(raw_rsa, color=style.BLACK, linestyle="--", linewidth=0.8, zorder=1, label="raw activations (768 dims)")
    for name in FEATURIZER_ORDER:
        curve = results[name]["greedy_circle_curve"]
        axis_circle.plot([point["dimensions"] for point in curve], [point["cyclic_rsa"] for point in curve],
                         color=FEATURIZER_COLORS[name], marker="o", markersize=2.6, label=FEATURIZER_SHORT[name])
    axis_circle.scatter([3], [results["sae_best_triple"]["cyclic_rsa"]], s=34, facecolors="none",
                        edgecolors=style.BLUE, linewidths=0.9, zorder=4, label="our SAE, best of all 560 triples")
    axis_circle.set_xlim(0.5, GREEDY_MAX_DIMENSIONS + 0.5)
    axis_circle.set_xticks(range(1, GREEDY_MAX_DIMENSIONS + 1))
    axis_circle.set_ylim(0, 1.0)
    axis_circle.set_xlabel("dimensions used (latents × 1, or blocks × 3)")
    axis_circle.set_ylabel("cyclic RSA of the\nunits' month codes")
    axis_circle.legend(loc="center", bbox_to_anchor=(0.55, 0.50), ncol=2, columnspacing=1.0, handlelength=1.6)
    style.panel_label(axis_circle, "G", x_offset=-0.15, y_offset=1.03)

    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_FIGURE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUTPUT_FIGURE.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main() -> None:
    style.apply_style()
    activations = np.load(BASE_ACTIVATIONS)["month_activations"][SITE_INDEX].astype(np.float64)  # [12, 24, 768]
    results = analyse(activations, load_featurizers())
    summary = {
        "inputs": {"activations": str(BASE_ACTIVATIONS.relative_to(REPOSITORY_ROOT)), "site": "blocks.6.hook_resid_post",
                   "featurizer_states": {k: str(v.relative_to(REPOSITORY_ROOT)) for k, v in FEATURIZER_STATES.items()},
                   "public_sae": "gpt2-small-res-jb / blocks.7.hook_resid_pre"},
        "settings": {"num_units": NUM_UNITS, "half_peak": HALF_PEAK, "permutations": PERMUTATIONS},
        "raw_centroid_cyclic_rsa": cyclic_rsa(activations.mean(axis=1)),
        "featurizers": {name: results[name]["units"] for name in FEATURIZER_ORDER},
        "sae_best_triple": {k: v for k, v in results["sae_best_triple"].items() if k != "positions"},
        "greedy_circle_curves": {name: results[name]["greedy_circle_curve"] for name in FEATURIZER_ORDER},
    }
    OUTPUT_NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_NUMBERS.write_text(json.dumps(summary, indent=1))
    print("raw centroid cyclic RSA", round(summary["raw_centroid_cyclic_rsa"], 3))
    for name in FEATURIZER_ORDER:
        rows = results[name]["units"]
        kinds = {kind: sum(row["kind"] == kind for row in rows) for kind in UNIT_KIND_COLORS}
        print(name, kinds, "widths", [row["width"] for row in rows])
        for row in rows:
            if "block_code_cyclic_rsa" in row and row["kind"] != "detector":
                print(f"   block {row['unit']} ({row['kind']}, covers {row['width']}): cyclic RSA of its codes "
                      f"{row['block_code_cyclic_rsa']:.2f}, p = {row['block_code_cyclic_rsa_permutation_p']:.4f}")
    print("SAE best triple", summary["sae_best_triple"])
    for name in FEATURIZER_ORDER:
        print("greedy", name, [(p["dimensions"], round(p["cyclic_rsa"], 3), p["added_unit"]) for p in results[name]["greedy_circle_curve"]])
    make_figure(activations, results)
    print("saved", OUTPUT_FIGURE.with_suffix(".pdf"), "and", OUTPUT_NUMBERS)


if __name__ == "__main__":
    main()
