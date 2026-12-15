"""EXPLORATORY (not pre-registered): which unit "owns" which part of a concept manifold in GPT-2 small, for raw
activation dimensions, SAE latents and BSF blocks.

Concepts (base GPT-2 small, layer 7 = blocks.6.hook_resid_post, raw activations):
  months    the 12 month names in the 24 Step-0 templates (results/gate_geometry_cache/..., step 0);
  numbers   the numbers 0-12 in the 16 task-context templates of pre-registration 04 (data/modular_arithmetic_runs/...,
            step 0 = the base model).
Representations, each with a pool of POOL units:
  raw activations  the POOL / 2 residual-stream dimensions that best separate the values (between-value variance /
                   within-value variance), each read in both directions (a raw dimension has no sign preference);
                   a dimension's firing on a prompt = how far above (or below) its mean over the concept's prompts it is,
                   in standard deviations, clipped at 0;
  public SAE       gpt2-small-res-jb (blocks.7.hook_resid_pre = our L7), raw inputs;
  our SAE          pre-registration 08 winner sae_k48_owt;
  our BSF          pre-registration 08 winner bsf3_l16_owt (a block's firing = the L2 norm of its 3 codes).
  For the featurizers the pool is the first POOL units of their pre-registered statistical support for the concept
  (calendar_capture_supports), encoded with each featurizer's own input normaliser.

Ownership (one rule for every representation): each prompt is owned by the pool unit that fires most on it. A unit
owns the values for which it owns at least one prompt. Agreement = for each value, the share of its prompts owned by
the value's most common owner, averaged over values (1 = every prompt of a value goes to the same unit).

Figure (shared style, no titles):
  A, F: the concept manifold itself (months, numbers 0-12): the prompts in the top-2 PCA of the value centroids,
  coloured by their own value. B-E (months) and G-J (numbers): the same points, each prompt coloured by
  its owner, one distinct colour per owning unit. The values each unit owns are
  printed and saved to the JSON (not drawn).
Outputs: figures/exploratory/gpt2_concept_manifold_unit_ownership_L7.{pdf,png} and
         results/exploratory/unit_ownership_of_gpt2_concept_manifolds.json.
Run from the repo root: .venv/bin/python scripts/exploratory/plot_unit_ownership_of_gpt2_concept_manifolds.py
(laptop CPU, under a minute; cached activations and featurizer weights only).
"""

from __future__ import annotations

import colorsys
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "figures"))
import figure_style as style  # noqa: E402
from figure_style import plt  # noqa: E402
from src.analysis.featurizer_manifold_metrics import calendar_capture_supports  # noqa: E402
from src.featurizers.pretrained_sae_reference import load_pretrained_sae_reference  # noqa: E402
from src.featurizers.training import load_featurizer_from_state  # noqa: E402

SITE_INDEX = 7  # blocks.6.hook_resid_post
CONCEPTS = {
    "months": {"path": REPOSITORY_ROOT / "results/gate_geometry_cache/seeds__T-lora16__april_august__seed0/geometry_step00000.npz",
               "key": "month_activations", "cyclic": True,
               "labels": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
               "row_label": "months"},
    "numbers": {"path": REPOSITORY_ROOT / "data/modular_arithmetic_runs/main__mod13__full__seed0/geometry_step00000.npz",
                "key": "number_activations_task_context", "cyclic": False,
                "labels": [str(n) for n in range(13)], "row_label": "numbers 0–12"},
}
FEATURIZER_STATES = {
    "sae": REPOSITORY_ROOT / "results/featurizers_gpt2/featurizer_states/base__batchtopk_sae__l16__seed0.pt",
    "bsf": REPOSITORY_ROOT / "results/featurizers_gpt2/featurizer_states/base__vanilla_bsf__l16__seed0.pt",
}
REPRESENTATIONS = ["raw", "public_sae", "sae", "bsf"]
REPRESENTATION_LABELS = {"raw": "raw activations\n(residual dimensions)", "public_sae": "public SAE\n(latents)",
                         "sae": "our SAE\n(latents)", "bsf": "our BSF\n(3-dim blocks)"}
REPRESENTATION_SHORT = {"raw": "raw", "public_sae": "public SAE", "sae": "our SAE", "bsf": "our BSF"}
REPRESENTATION_COLORS = {"raw": style.BLACK, "public_sae": style.SKY_BLUE, "sae": style.BLUE, "bsf": style.VERMILLION}
POOL = 16
OUTPUT_FIGURE = REPOSITORY_ROOT / "figures" / "exploratory" / "gpt2_concept_manifold_unit_ownership_L7"
OUTPUT_NUMBERS = REPOSITORY_ROOT / "results" / "exploratory" / "unit_ownership_of_gpt2_concept_manifolds.json"


def load_featurizers() -> dict:
    featurizers = {"public_sae": load_pretrained_sae_reference("cpu")}
    for name, path in FEATURIZER_STATES.items():
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(path, weights_only=False), "cpu")
        featurizer.eval()
        featurizers[name] = (featurizer, normalizer)
    return featurizers


def raw_dimension_firing(activations: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """[values, templates, POOL] firing of the POOL signed raw dimensions that best separate the values."""
    flat = activations.reshape(-1, activations.shape[-1])
    mean, std = flat.mean(axis=0), flat.std(axis=0) + 1e-9
    separation = activations.mean(axis=1).var(axis=0) / (activations.var(axis=1).mean(axis=0) + 1e-9)
    standardized = (activations - mean) / std
    firing, names = [], []
    for dimension in np.argsort(-separation)[: POOL // 2]:
        for sign, symbol in ((1, "+"), (-1, "−")):
            firing.append(np.maximum(0.0, sign * standardized[:, :, dimension]))
            names.append(f"dimension {dimension} ({symbol})")
    return np.stack(firing, axis=-1), names


def featurizer_firing(featurizer, normalizer, activations: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """[values, templates, POOL] firing (code magnitude) of the featurizer's first POOL support units."""
    values, templates, _ = activations.shape
    codes, _geometric, statistical = calendar_capture_supports(featurizer, normalizer, activations.astype(np.float32))
    units = statistical.selected_units[:POOL]
    firing = np.linalg.norm(codes[:, units, :], axis=-1).reshape(values, templates, len(units))
    return firing, [str(unit) for unit in units]


def ownership(firing: np.ndarray) -> dict:
    owner = firing.argmax(axis=-1)  # [values, templates]
    owned_values = {}
    for value in range(firing.shape[0]):
        for unit in set(owner[value].tolist()):
            owned_values.setdefault(int(unit), set()).add(value)
    agreement = float(np.mean([Counter(owner[value].tolist()).most_common(1)[0][1] / firing.shape[1]
                               for value in range(firing.shape[0])]))
    return {"owner": owner, "owned_values": {unit: sorted(values) for unit, values in owned_values.items()},
            "agreement": agreement}


# POOL (16) distinct colours, so every owning unit in a panel has its own colour: the 7 Okabe-Ito colours, black, then
# 8 further well-separated colours.
OWNER_PALETTE = [style.ORANGE, style.BLUE, style.GREEN, style.VERMILLION, style.SKY_BLUE, style.PURPLE, style.YELLOW,
                 style.BLACK, "#8C564B", "#BCBD22", "#17BECF", "#7F7F7F", "#FF9896", "#98DF8A", "#C5B0D5", "#393B79"]
assert len(OWNER_PALETTE) >= POOL


def owner_colors(owned_values: dict, concept: dict) -> dict:
    """One distinct colour per owning unit (at most POOL units, POOL colours), handed out in the order of the centre of
    the values each unit owns along the manifold."""
    count = len(concept["labels"])

    def centre(values):
        if concept["cyclic"]:
            return np.angle(np.mean(np.exp(2j * np.pi * np.asarray(values) / count))) % (2 * np.pi)
        return float(np.mean(values))

    ordered = sorted(owned_values, key=lambda unit: centre(owned_values[unit]))
    return {unit: OWNER_PALETTE[index] for index, unit in enumerate(ordered)}


def value_colors(concept: dict) -> list:
    """Months: evenly spaced hues round the colour wheel (cyclic). Numbers: viridis, as in the mod-13 figures."""
    count = len(concept["labels"])
    if concept["cyclic"]:
        return [colorsys.hls_to_rgb((0.58 + index / count) % 1.0, 0.50, 0.55) for index in range(count)]
    return [plt.get_cmap("viridis")(index / (count - 1)) for index in range(count)]


def tidy_manifold_axis(axis) -> None:
    axis.set_aspect("equal", adjustable="datalim")
    axis.margins(0.14)  # 0.12 in the 7.06-in figure; a little more room for the larger labels at 5.5 in
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)


def draw_concept_manifold_panel(axis, prompts_2d, centroids_2d, concept) -> None:
    """The concept manifold itself: every prompt coloured by its own value, centroids joined in value order."""
    colors = value_colors(concept)
    order = list(range(len(centroids_2d))) + ([0] if concept["cyclic"] else [])
    axis.plot(*centroids_2d[order].T, color=style.GRAY, linewidth=0.6, zorder=1)
    for value in range(prompts_2d.shape[0]):
        axis.scatter(*prompts_2d[value].T, s=4.5, color=colors[value], linewidths=0, zorder=2)
    axis.scatter(*centroids_2d.T, s=12, c=colors, edgecolors="#222222", linewidths=0.5, zorder=3)
    center = centroids_2d.mean(axis=0)
    labelled = range(len(centroids_2d)) if concept["cyclic"] else (0, 3, 6, 12)
    for value in labelled:
        outward = (centroids_2d[value] - center) / np.linalg.norm(centroids_2d[value] - center)
        axis.annotate(concept["labels"][value], centroids_2d[value], xytext=tuple(9.0 * outward),
                      textcoords="offset points", ha="center", va="center", fontsize=5.0, color="#222222", zorder=4)
    tidy_manifold_axis(axis)


def draw_ownership_panel(axis, prompts_2d, centroids_2d, result, concept) -> None:
    order = list(range(len(centroids_2d))) + ([0] if concept["cyclic"] else [])
    axis.plot(*centroids_2d[order].T, color=style.LIGHT_GRAY, linewidth=0.6, zorder=1)
    unit_colors = owner_colors(result["owned_values"], concept)
    for value in range(prompts_2d.shape[0]):
        axis.scatter(*prompts_2d[value].T, s=4.5, c=[unit_colors[int(u)] for u in result["owner"][value]],
                     linewidths=0, zorder=2)
    # the value centroids, drawn as in panels A and F (fill = the value's colour)
    axis.scatter(*centroids_2d.T, s=12, c=value_colors(concept), edgecolors="#222222", linewidths=0.5, zorder=3)
    center = centroids_2d.mean(axis=0)
    landmarks = (0, 3, 6, 9) if concept["cyclic"] else (0, 6, 12)
    for value in landmarks:
        outward = (centroids_2d[value] - center) / np.linalg.norm(centroids_2d[value] - center)
        axis.annotate(concept["labels"][value], centroids_2d[value], xytext=tuple(9.0 * outward),
                      textcoords="offset points", ha="center", va="center", fontsize=5, color="#222222", zorder=4)
    tidy_manifold_axis(axis)


def main() -> None:
    style.apply_style()
    featurizers = load_featurizers()
    figure = plt.figure(figsize=(style.COMPACT_WIDTH_INCHES, 2.6))  # compact layout: labels print >= 5 pt
    maps = figure.add_gridspec(2, 5, left=0.04, right=0.995, top=0.94, bottom=0.175, wspace=0.06, hspace=0.23)
    numbers_out = {}
    for row, (concept_name, concept) in enumerate(CONCEPTS.items()):
        activations = np.load(concept["path"])[concept["key"]][SITE_INDEX].astype(np.float64)  # [values, templates, 768]
        centroids = activations.mean(axis=1)
        mean = centroids.mean(axis=0)
        basis = np.linalg.svd(centroids - mean, full_matrices=False)[2][:2]
        centroids_2d, prompts_2d = (centroids - mean) @ basis.T, (activations - mean) @ basis.T
        results = {}
        manifold_axis = figure.add_subplot(maps[row, 0])
        draw_concept_manifold_panel(manifold_axis, prompts_2d, centroids_2d, concept)
        manifold_axis.set_ylabel(concept["row_label"], fontweight="bold", fontsize=6.5, labelpad=4)
        style.panel_label(manifold_axis, "ABCDEFGHIJ"[row * 5], x_offset=0.0, y_offset=1.05)  # label clear of the frame
        if row == 1:
            manifold_axis.set_xlabel("the concept manifold\n(color = the value)", fontweight="bold", fontsize=6,
                                     labelpad=3)
        for column, name in enumerate(REPRESENTATIONS, start=1):
            firing, unit_names = (raw_dimension_firing(activations) if name == "raw"
                                  else featurizer_firing(*featurizers[name], activations))
            result = ownership(firing)
            results[name] = result
            axis = figure.add_subplot(maps[row, column])
            draw_ownership_panel(axis, prompts_2d, centroids_2d, result, concept)
            if row == 1:
                axis.set_xlabel(REPRESENTATION_LABELS[name], fontweight="bold", fontsize=6, labelpad=3,
                                color=REPRESENTATION_COLORS[name])
            style.panel_label(axis, "ABCDEFGHIJ"[row * 5 + column], x_offset=0.0, y_offset=1.05)  # label clear of the frame
            print(f"{concept_name:8s} {name:10s} owners {len(result['owned_values']):2d}, values owned "
                  f"{sorted((len(v) for v in result['owned_values'].values()), reverse=True)}, agreement {result['agreement']:.2f}")
            numbers_out.setdefault(concept_name, {})[name] = {
                "owners": {unit_names[unit]: [concept["labels"][v] for v in values]
                           for unit, values in result["owned_values"].items()},
                "agreement": result["agreement"]}

    figure.legend(handles=[
        plt.Line2D([], [], marker="o", linestyle="", markersize=3.2, color=OWNER_PALETTE[index], label=label)
        for index, label in ((0, ""), (1, ""), (2, "each color = one unit (one SAE latent, one BSF block or one raw "
                                                   "dimension)"))],
        loc="center", bbox_to_anchor=(0.53, 0.03), ncol=3, columnspacing=0.2, handletextpad=0.1)

    OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_FIGURE.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    figure.savefig(OUTPUT_FIGURE.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    OUTPUT_NUMBERS.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_NUMBERS.write_text(json.dumps({"settings": {"pool": POOL, "site": "blocks.6.hook_resid_post"},
                                          "concepts": numbers_out}, indent=1))
    print("saved", OUTPUT_FIGURE.with_suffix(".pdf"), "and", OUTPUT_NUMBERS)


if __name__ == "__main__":
    main()
