"""MP4 videos of a concept's PCA / MDS / UMAP embedding across pretraining checkpoints (descriptive only).

Input: one concept JSON written by scripts/export_pythia_manifold_trajectories.py. Layout and conventions follow
src/analysis/manifold_trajectory_videos.py (gate / board videos): each saved checkpoint is held, the frames between
checkpoints are eased interpolations, and a chart under the embeddings shows the metric curves with a marker at the
current step. Differences: the step axis is symmetric-log (steps 0 ... 143,000), and a concept that is not cyclic
(number words) is joined as an open path instead of a closed loop.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

from src.analysis.manifold_trajectory_videos import (  # noqa: E402
    INTERPOLATION_NOTE,
    LINE_COLOR,
    METHOD_TITLES,
    POINT_COLOR,
    SERIES_COLORS,
    _clean_axis,
    _ease,
    _ffmpeg_writer,
    _interpolate,
    _limits,
    _normalized_frames,
    frame_schedule,
)
from src.analysis.plot_circle_formation_across_checkpoints import CONCEPT_TITLES, use_symmetric_log_step_axis  # noqa: E402

VIEW_DESCRIPTIONS = {
    "centroids": "Each point = one value (mean over 24 prompts).",
    "prompts": "Each small dot = one prompt; each labelled point = the median of a value's 24 prompts.",
}


def _step_between(step_a: int, step_b: int, fraction: float) -> float:
    """Interpolate the marker position in log(1 + step), to match the symmetric-log axis."""
    return float(np.expm1((1 - fraction) * np.log1p(step_a) + fraction * np.log1p(step_b)))


def _metric_chart(axis, payload: dict):
    steps, metrics = payload["steps"], payload["metrics"]
    series = [
        ("fit to a circle (cyclic RSA)", "rho_cyclic"),
        ("fit to a line (linear RSA)", "rho_linear"),
        ("sequence continuation, exact match", "continuation_exact_match"),
        ("probability of the correct next value", "probability_of_correct_next_value"),
    ]
    for (label, key), color in zip(series, SERIES_COLORS):
        axis.plot(steps, [m[key] for m in metrics], color=color, lw=2, marker="o", ms=2.5, label=label)
    for label, step in (("formation step", payload["formation_step"]), ("behaviour step", payload["behaviour_step"])):
        if step is not None:
            axis.axvline(step, color="#5f6368", lw=1, ls="--")
            axis.annotate(label, (step, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -12),
                          textcoords="offset points", fontsize=8, color="#5f6368")
    axis.axhline(0, color="#9aa0a6", lw=0.8)
    axis.set_ylim(-0.6, 1.05)
    use_symmetric_log_step_axis(axis, steps)
    axis.grid(alpha=0.3)
    axis.tick_params(labelsize=8)
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=len(series), fontsize=8.5, frameon=False,
                borderaxespad=0.0)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    return axis.axvline(0, color="#202124", lw=2, alpha=0.6)


def render_pretraining_concept_video(payload: dict, output_path: Path, view: str, site_label: str,
                                     fps: int = 20, hold_frames: int = 6, tween_frames: int = 6) -> Path:
    """One video: PCA | MDS | UMAP of `view` ('centroids' or 'prompts') at `site_label`, with the metric chart."""
    methods = payload["methods"]
    labels = [label[:3] if payload["concept"] != "number_words" else label for label in payload["labels"]]
    steps, num_values = payload["steps"], len(labels)
    closed_loop = payload["is_cyclic"]

    figure = plt.figure(figsize=(12.8, 7.2), dpi=100)
    grid = figure.add_gridspec(2, len(methods), height_ratios=[3.2, 1.25], hspace=0.34, wspace=0.08,
                               left=0.04, right=0.96, top=0.84, bottom=0.09)
    interim = "INTERIM · " if payload["interim"] else ""
    figure.suptitle(f"{interim}{payload['model']} pretraining · {CONCEPT_TITLES.get(payload['concept'], payload['concept'])}"
                    f" · {site_label}", fontsize=14, fontweight="bold", x=0.03, ha="left", y=0.965)
    figure.text(0.03, 0.905, f"{VIEW_DESCRIPTIONS[view]} Each checkpoint embedded on its own, aligned to the previous one.\n"
                + INTERPOLATION_NOTE + f" Curves: geometry at {payload['primary_site_label']} and behaviour.",
                fontsize=9, color="#5f6368", va="center")
    step_text = figure.text(0.96, 0.965, "", fontsize=14, ha="right", fontweight="bold")

    artists = []
    for column, method in enumerate(methods):
        axis = figure.add_subplot(grid[0, column])
        embedding = dict(payload["embeddings"][f"{view}|{site_label}|{method}"])
        embedding["frames"] = _normalized_frames(embedding["frames"])
        limit = _limits(embedding["frames"])
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        _clean_axis(axis)
        axis.set_title(METHOD_TITLES[method], fontsize=12, fontweight="bold")
        value_index = None if embedding["value_index"] is None else np.asarray(embedding["value_index"])
        cloud = None
        if value_index is not None:
            cloud = axis.scatter(np.zeros(len(value_index)), np.zeros(len(value_index)), s=7, color=POINT_COLOR,
                                 alpha=0.35, linewidths=0, zorder=2)
        (path,) = axis.plot([], [], color=LINE_COLOR, lw=1.2, zorder=1)
        scatter = axis.scatter(np.zeros(num_values), np.zeros(num_values), c=POINT_COLOR, s=45, zorder=3,
                               edgecolors="white", linewidths=0.8)
        texts = [axis.text(0, 0, label, fontsize=9, color="#202124", zorder=4, ha="left", va="bottom") for label in labels]
        fidelity_text = axis.text(0.02, 0.02, "", transform=axis.transAxes, fontsize=8, color="#5f6368")
        artists.append((embedding, limit, value_index, cloud, path, scatter, texts, fidelity_text))

    marker = _metric_chart(figure.add_subplot(grid[1, :]), payload)
    schedule = frame_schedule(len(steps), hold_frames, tween_frames)

    def draw(frame_number: int):
        index, t = schedule[frame_number]
        step_now = steps[index] if t == 0 else _step_between(steps[index], steps[index + 1], _ease(t))
        step_text.set_text(f"step {steps[index]:,}" if t == 0 else f"step {steps[index]:,} → {steps[index + 1]:,}")
        marker.set_xdata([step_now, step_now])
        for embedding, limit, value_index, cloud, path, scatter, texts, fidelity_text in artists:
            points = _interpolate(embedding["frames"], index, t)
            if value_index is not None:
                cloud.set_offsets(points)
                points = np.stack([np.median(points[value_index == value], axis=0) for value in range(num_values)])
            joined = np.vstack([points, points[:1]]) if closed_loop else points
            path.set_data(joined[:, 0], joined[:, 1])
            scatter.set_offsets(points)
            for text, (x, y) in zip(texts, points):
                text.set_position((x + 0.02 * limit, y + 0.02 * limit))
            fidelity = embedding["fidelity"][index] or {}
            stress = fidelity.get("stress_1")
            fidelity_text.set_text(f"trustworthiness {fidelity.get('trustworthiness', float('nan')):.2f}"
                                   + (f" · Stress-1 {stress:.2f}" if stress is not None else ""))
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    movie = animation.FuncAnimation(figure, draw, frames=len(schedule), blit=False)
    movie.save(str(output_path), writer=_ffmpeg_writer(fps))
    plt.close(figure)
    return output_path
