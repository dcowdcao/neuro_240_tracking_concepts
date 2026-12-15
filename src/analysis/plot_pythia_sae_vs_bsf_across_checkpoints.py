"""Figures for pre-registration 06: SAE and BSF numbers at every Pythia-160m pretraining checkpoint (L7).

  sae_vs_bsf_reconstruction_across_checkpoints.png  held-out FVU and FVU on the concept prompts
  sae_vs_bsf_capture_across_checkpoints.png         per concept: variance share in the best 8 | 64 units | support stability
  sae_vs_bsf_circle_presence_across_checkpoints.png per concept: which checkpoints are CIRCLE in the raw activations
                                                    and in each featurizer's restricted reconstruction

Style follows src/analysis/plot_circle_formation_across_checkpoints.py (dataviz skill): fixed series colours
(SAE blue, BSF orange, raw purple), one y-scale per panel, direct labels, symmetric-log step axis.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis.plot_calendar_circle_figures import TEXT_PRIMARY, TEXT_SECONDARY, _style_axis  # noqa: E402
from src.analysis.plot_circle_formation_across_checkpoints import (  # noqa: E402
    CONCEPT_TITLES,
    SERIES_COLORS,
    use_symmetric_log_step_axis,
)

KIND_COLOR = {"batchtopk_sae": SERIES_COLORS[0], "vanilla_bsf": SERIES_COLORS[1]}
KIND_NAME = {"batchtopk_sae": "SAE (BatchTopK)", "vanilla_bsf": "BSF (blocks of 3)"}
RAW_COLOR = SERIES_COLORS[2]
NOT_REACHED_UNITS = 65


def _steps(points: list[dict]) -> list[int]:
    return [p["step"] for p in points]


def _mark_formation(axis, step: int | None) -> None:
    if step is not None:
        axis.axvline(step, color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
        axis.text(step, 1.01, "raw circle forms", transform=axis.get_xaxis_transform(), fontsize=7,
                  color=TEXT_SECONDARY, ha="center", va="bottom")


def plot_reconstruction(decision: dict, output_path: Path, model_name: str) -> None:
    trajectories = decision["trajectories"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    panels = (("heldout_fvu", "months", "Held-out text: fraction of variance unexplained"),
              ("fvu_on_concept_prompts", "months", "Month prompts: fraction of variance unexplained"),
              ("fvu_on_concept_prompts", "days_of_week", "Day prompts: fraction of variance unexplained"))
    for axis, (key, concept, title) in zip(axes, panels):
        for kind in KIND_COLOR:
            points = trajectories[kind][concept]
            axis.plot(_steps(points), [p[key] for p in points], color=KIND_COLOR[kind], linewidth=1.6, label=KIND_NAME[kind])
        if key == "heldout_fvu":
            axis.axhline(0.20, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
            axis.text(0.99, 0.20, "validity limit 0.20", transform=axis.get_yaxis_transform(), fontsize=7,
                      color=TEXT_SECONDARY, ha="right", va="bottom")
        axis.set_title(title, fontsize=10, color=TEXT_PRIMARY, loc="left")
        axis.set_ylim(bottom=0)
        use_symmetric_log_step_axis(axis, _steps(trajectories["batchtopk_sae"][concept]))
        _style_axis(axis)
    axes[0].legend(frameon=False, fontsize=8)
    figure.suptitle(f"{model_name}, L7: how well each featurizer reconstructs the activations at each checkpoint",
                    fontsize=12, color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_capture(decision: dict, output_path: Path, model_name: str) -> None:
    trajectories = decision["trajectories"]
    concepts = list(trajectories["batchtopk_sae"])
    figure, axes = plt.subplots(len(concepts), 3, figsize=(15, 4.0 * len(concepts)), sharex=True, squeeze=False)
    panels = (("captured_share_statistical_8_units", "share of concept variance in the best 8 units"),
              ("captured_share_statistical_64_units", "share in the best 64 units (90% = pre-registered target)"),
              ("support_stability_statistical", "unit-set overlap with the final checkpoint (Jaccard)"))
    for row, concept in enumerate(concepts):
        raw_formation = decision["q1_formation_lag"][concept]["batchtopk_sae"]["F_raw"]
        for column, (key, title) in enumerate(panels):
            axis = axes[row][column]
            for kind in KIND_COLOR:
                points = trajectories[kind][concept]
                axis.plot(_steps(points), [p[key] for p in points], color=KIND_COLOR[kind], linewidth=1.6, label=KIND_NAME[kind])
            axis.set_title(f"{CONCEPT_TITLES[concept]}: {title}", fontsize=9, color=TEXT_PRIMARY, loc="left", pad=14)
            axis.set_ylim(0, 1.02)
            if key.endswith("64_units"):
                axis.axhline(0.90, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
            use_symmetric_log_step_axis(axis, _steps(trajectories["batchtopk_sae"][concept]))
            _mark_formation(axis, raw_formation)
            _style_axis(axis)
            axis.set_xlabel("pretraining step" if row == len(concepts) - 1 else "")
    axes[0][0].legend(frameon=False, fontsize=8)
    figure.suptitle(f"{model_name}, L7: how compactly each featurizer holds the months and days (statistical capture)",
                    fontsize=12, color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_circle_presence(decision: dict, output_path: Path, model_name: str) -> None:
    """One strip per concept: a mark at each checkpoint where the circle test passes, per representation."""
    trajectories = decision["trajectories"]
    concepts = list(trajectories["batchtopk_sae"])
    figure, axes = plt.subplots(len(concepts), 1, figsize=(13, 2.6 * len(concepts)), sharex=True, squeeze=False)
    for axis, concept in zip(axes[:, 0], concepts):
        sae, bsf = trajectories["batchtopk_sae"][concept], trajectories["vanilla_bsf"][concept]
        rows = (("raw activations", RAW_COLOR, [p["circle_present_raw"] for p in sae], [True] * len(sae)),
                ("SAE, restricted to its unit set", KIND_COLOR["batchtopk_sae"],
                 [p["circle_present_restricted_statistical"] for p in sae], [p["valid"] for p in sae]),
                ("BSF, restricted to its unit set", KIND_COLOR["vanilla_bsf"],
                 [p["circle_present_restricted_statistical"] for p in bsf], [p["valid"] for p in bsf]))
        for position, (name, color, passes, valid) in enumerate(rows):
            steps = _steps(sae)
            counted = [s for s, p, v in zip(steps, passes, valid) if p and v]
            uncounted = [s for s, p, v in zip(steps, passes, valid) if p and not v]
            axis.scatter(counted, [position] * len(counted), marker="s", s=22, color=color)
            axis.scatter(uncounted, [position] * len(uncounted), marker="s", s=22, facecolors="none", edgecolors=color, linewidths=0.9)
        axis.set_yticks(range(len(rows)))
        axis.set_yticklabels([name for name, *_ in rows], fontsize=8)
        axis.set_ylim(-0.6, len(rows) - 0.4)
        axis.invert_yaxis()
        axis.set_title(f"{CONCEPT_TITLES[concept]}: checkpoints that pass the circle test "
                       "(hollow = passes, but the fit is not valid)", fontsize=9, color=TEXT_PRIMARY, loc="left")
        use_symmetric_log_step_axis(axis, _steps(sae))
        axis.set_xlabel("")
        _style_axis(axis)
    axes[-1][0].set_xlabel("pretraining step")
    figure.suptitle(f"{model_name}, L7: where the circle is present", fontsize=12, color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_all(decision: dict, figure_directory: Path, model_name: str) -> list[Path]:
    figure_directory.mkdir(parents=True, exist_ok=True)
    outputs = [figure_directory / "sae_vs_bsf_reconstruction_across_checkpoints.png",
               figure_directory / "sae_vs_bsf_capture_across_checkpoints.png",
               figure_directory / "sae_vs_bsf_circle_presence_across_checkpoints.png"]
    plot_reconstruction(decision, outputs[0], model_name)
    plot_capture(decision, outputs[1], model_name)
    plot_circle_presence(decision, outputs[2], model_name)
    return outputs
