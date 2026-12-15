"""MP4 videos of PCA / MDS / UMAP embeddings evolving across training checkpoints (descriptive only).

Input: the per-run JSON written by scripts/export_manifold_trajectories.py. Each saved checkpoint is held on screen
for a moment; the frames BETWEEN checkpoints are linear interpolations (eased) and are labelled as such. A chart
under the embeddings shows behaviour and geometry metrics with a marker at the current step.
"""

from __future__ import annotations

import colorsys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

METHOD_TITLES = {"pca": "PCA", "mds": "MDS", "umap": "UMAP"}
SERIES_COLORS = ["#2a6fdb", "#e8710a", "#8e44ad", "#1a9e5c"]  # fixed order (CVD-validated): blue, orange, purple, green
POINT_COLOR, HIGHLIGHT_COLOR, LINE_COLOR = "#2a6fdb", "#e8710a", "#9aa0a6"
CONDITION_NAMES = {
    "T-lora4": "LoRA rank 4", "T-lora16": "LoRA rank 16", "T-lora64": "LoRA rank 64", "T-full": "Full fine-tuning",
    "NC-true-full": "Control: real calendar (full FT)", "NC-true-lora64": "Control: real calendar (LoRA 64)",
    "NC-unrel-full": "Control: unrelated facts (full FT)", "NC-unrel-lora64": "Control: unrelated facts (LoRA 64)",
}
TARGET_NAMES = {"april_august": "April↔August swap", "july_august": "July↔August swap",
                "tuesday_friday": "Tuesday↔Friday swap", "months": "months", "days_of_week": "days of the week",
                "all_concepts": "capitals"}
INTERPOLATION_NOTE = ("Saved checkpoints are held; frames between them are interpolated. "
                      "Each frame is rescaled to the same size.")


def _ffmpeg_writer(fps: int):
    import imageio_ffmpeg

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    return animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "23"])


def frame_schedule(num_checkpoints: int, hold_frames: int, tween_frames: int) -> list[tuple[int, float]]:
    """[(checkpoint index i, fraction t toward i+1)]; t = 0 frames are real checkpoints."""
    schedule = []
    for index in range(num_checkpoints):
        schedule += [(index, 0.0)] * hold_frames
        if index < num_checkpoints - 1:
            schedule += [(index, (k + 1) / (tween_frames + 1)) for k in range(tween_frames)]
    return schedule


def _ease(t: float) -> float:
    return 0.5 - 0.5 * np.cos(np.pi * t)


def _interpolate(frames: list, index: int, t: float) -> np.ndarray:
    a = np.asarray(frames[index], dtype=float)
    if t == 0.0 or index + 1 >= len(frames) or frames[index + 1] is None:
        return a
    b = np.asarray(frames[index + 1], dtype=float)
    return (1 - _ease(t)) * a + _ease(t) * b


def unit_size(points: np.ndarray) -> np.ndarray:
    """Center and rescale to unit RMS radius, so a shape stays visible when the whole cloud shrinks or grows
    (e.g. weight decay). Only the displayed SIZE changes; the arrangement is unchanged."""
    points = np.asarray(points, dtype=float)
    centered = points - points.mean(axis=0, keepdims=True)
    radius = float(np.sqrt((centered ** 2).sum(axis=1).mean()))
    return centered / radius if radius > 0 else centered


def _normalized_frames(frames: list) -> list:
    return [None if frame is None else unit_size(frame) for frame in frames]


def _limits(frames: list) -> float:
    values = np.concatenate([np.abs(np.asarray(f, dtype=float)).ravel() for f in frames if f is not None])
    return float(values.max()) * 1.18 if values.size else 1.0


def _clean_axis(axis) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#d0d4d9")
    axis.set_aspect("equal")


def _metric_chart(axis, steps, series, best_steps, xlabel, log_x=False):
    """series: [(label, values)]; best_steps: [(label, step)] drawn as dashed lines. Returns the moving marker line."""
    x = np.asarray(steps, dtype=float)
    finite = [0.0, 1.0]
    for (label, values), color in zip(series, SERIES_COLORS):
        y = np.array([np.nan if v is None else float(v) for v in values])
        axis.plot(x, y, color=color, lw=2, marker="o", ms=3, label=label)
        finite += list(y[np.isfinite(y)])
    for label, step in best_steps:
        if step is not None:
            axis.axvline(step, color="#5f6368", lw=1, ls="--")
            axis.annotate(label, (step, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -12),
                          textcoords="offset points", fontsize=8, color="#5f6368")
    low, high = min(finite), max(finite)
    axis.set_ylim(min(-0.05, low - 0.05), max(1.05, high + 0.05))
    if log_x:
        axis.set_xscale("symlog", linthresh=100)
    axis.set_xlim(x.min(), x.max() if x.max() > x.min() else x.min() + 1)
    axis.grid(alpha=0.3)
    axis.set_xlabel(xlabel, fontsize=9)
    axis.tick_params(labelsize=8)
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=len(series), fontsize=8.5, frameon=False,
                borderaxespad=0.0)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)
    return axis.axvline(x[0], color="#202124", lw=2, alpha=0.6)


# --------------------------------------------------------------------------- gate videos

DENSE_CHECKPOINT_NOTE = ("Dense checkpoints (pre-registration 09): every 10 steps to 200, every 25 to 500, then every 50. "
                         "Every checkpoint gets the same screen time, so read training time from the step label.")


def render_gate_video(payload: dict, concept: str, output_path: Path, view: str = "centroids",
                      methods=("pca", "mds", "umap"), fps: int = 20, hold_frames: int = 10, tween_frames: int = 10) -> Path:
    """Gate runs (pre-registration 01) and the dense-checkpoint reruns (09, experiment "gate_dense_timing": the
    subtitle then states the uneven checkpoint spacing; every frame is labelled with its step)."""
    data = payload["concepts"][concept]
    dense = payload.get("experiment") == "gate_dense_timing"
    labels = [label[:3] for label in data["labels"]]
    steps = payload["steps"]
    highlight = set(data["highlight_pair"])
    num_values = len(labels)

    figure = plt.figure(figsize=(12.8, 7.2), dpi=100)
    grid = figure.add_gridspec(2, len(methods), height_ratios=[3.2, 1.25], hspace=0.32, wspace=0.08,
                               left=0.04, right=0.96, top=0.82 if dense else 0.84, bottom=0.08)
    condition = CONDITION_NAMES.get(payload["condition"], payload["condition"])
    target = TARGET_NAMES.get(payload["target"], payload["target"])
    figure.suptitle(f"{condition} · {target} · seed {payload['seed']} · GPT-2 layer 7, RAW activations · {concept.replace('_', ' ')}",
                    fontsize=14, fontweight="bold", x=0.03, ha="left", y=0.965)
    figure.text(0.03, 0.9 if dense else 0.905,
                f"Each point = one {'month' if concept == 'months' else 'day'} (mean over 24 prompts). "
                "Each checkpoint embedded on its own, aligned to the previous one.\n" + INTERPOLATION_NOTE
                + (f"\n{DENSE_CHECKPOINT_NOTE}" if dense else ""),
                fontsize=9, color="#5f6368", va="center")
    step_text = figure.text(0.96, 0.965, "", fontsize=14, ha="right", fontweight="bold")

    artists = []
    for column, method in enumerate(methods):
        axis = figure.add_subplot(grid[0, column])
        embedding = dict(data["embeddings"][f"{view}|{method}"])
        if view == "centroids":
            embedding["frames"] = _normalized_frames(embedding["frames"])
        limit = _limits(embedding["frames"])
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        _clean_axis(axis)
        axis.set_title(METHOD_TITLES[method], fontsize=12, fontweight="bold")
        (loop,) = axis.plot([], [], color=LINE_COLOR, lw=1.2, zorder=1)
        colors = [HIGHLIGHT_COLOR if i in highlight else POINT_COLOR for i in range(num_values)]
        sizes = [90 if i in highlight else 45 for i in range(num_values)]
        scatter = axis.scatter(np.zeros(num_values), np.zeros(num_values), c=colors, s=sizes, zorder=3,
                               edgecolors="white", linewidths=0.8)
        texts = [axis.text(0, 0, label, fontsize=9, fontweight="bold" if i in highlight else "normal",
                           color=HIGHLIGHT_COLOR if i in highlight else "#202124", zorder=4, ha="left", va="bottom")
                 for i, label in enumerate(labels)]
        fidelity_text = axis.text(0.02, 0.02, "", transform=axis.transAxes, fontsize=8, color="#5f6368")
        artists.append((embedding, limit, loop, scatter, texts, fidelity_text))

    metrics = data["metrics"]
    series = [("swapped-calendar accuracy (test)", [m["counterfactual_test_exact_match"] for m in metrics])]
    if payload["condition"].startswith("NC") and any(m.get("real_calendar_test_exact_match") is not None for m in metrics):
        series.append(("real-calendar accuracy (test)", [m["real_calendar_test_exact_match"] for m in metrics]))
    if data["highlight_pair"] or payload["condition"].startswith("NC"):
        series.append((f"swap score S ({data['metrics_arm'].replace('_', '-')})", [m["swap_score_S"] for m in metrics]))
    series.append(("cyclic fit (all values)", [m["cyclic_fit_all"] for m in metrics]))
    chart = figure.add_subplot(grid[1, :])
    best = [("best checkpoint", payload.get("best_step"))] if payload["condition"].startswith("T-") else []
    marker = _metric_chart(chart, steps, series, best, "training step")

    schedule = frame_schedule(len(steps), hold_frames, tween_frames)

    def draw(frame_number: int):
        index, t = schedule[frame_number]
        step_now = steps[index] + (_ease(t) * (steps[index + 1] - steps[index]) if t > 0 else 0)
        step_text.set_text(f"step {steps[index]}" if t == 0 else f"step {steps[index]} → {steps[index + 1]}")
        marker.set_xdata([step_now, step_now])
        for embedding, limit, loop, scatter, texts, fidelity_text in artists:
            points = _interpolate(embedding["frames"], index, t)
            if points.shape[0] != num_values:  # prompts view: draw value medians as the labelled points
                value_index = np.asarray(embedding["value_index"])
                points = np.stack([np.median(points[value_index == v], axis=0) for v in range(num_values)])
            closed = np.vstack([points, points[:1]])
            loop.set_data(closed[:, 0], closed[:, 1])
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


# --------------------------------------------------------------------------- board videos

BOARD_LORA_METHOD_NAMES = {"lora16": "LoRA rank 16", "full": "full fine-tuning"}


def board_node_colors(board_size: int) -> np.ndarray:
    """Hue = column (cyclic), brightness = row: every square has its own colour."""
    colors = []
    for node in range(board_size * board_size):
        row, column = divmod(node, board_size)
        colors.append(colorsys.hsv_to_rgb(column / board_size, 0.8, 0.35 + 0.6 * row / max(board_size - 1, 1)))
    return np.array(colors)


def render_board_video(payload: dict, output_path: Path, methods=("pca", "mds", "umap"), fps: int = 16,
                       hold_frames: int = 3, tween_frames: int = 5) -> Path:
    """Board models from scratch (pre-registrations 02 / 07) and board walks fine-tuned into GPT-2 small (10,
    experiment "board_lora_gpt2": rows = embedding, L7, L11; the chart's RSA is at L7, the pre-registered site)."""
    steps, sites, board_size = payload["steps"], payload["sites"], payload["board_size"]
    colors = board_node_colors(board_size)
    seam = {tuple(edge) for edge in payload["seam_edges"]}
    edges = [tuple(edge) for edge in payload["edges"]]
    normal_edges = [edge for edge in edges if edge not in seam]
    seam_edges = [edge for edge in edges if edge in seam]

    map_forcing = payload.get("experiment") == "board_map_forcing"
    on_gpt2 = payload.get("experiment") == "board_lora_gpt2"
    figure = plt.figure(figsize=(16, 10), dpi=100)
    grid = figure.add_gridspec(len(sites) + 1, len(methods) + 1, height_ratios=[1] * len(sites) + [0.75],
                               width_ratios=[1] * len(methods) + [0.55], hspace=0.22, wspace=0.06,
                               left=0.06, right=0.97, top=0.875 if on_gpt2 else 0.89, bottom=0.05)
    topology = payload["topology"].replace("_", " ")
    if on_gpt2:
        method = BOARD_LORA_METHOD_NAMES.get(payload["method"], payload["method"])
        figure.suptitle(f"GPT-2 small, {method} · {topology} · seed {payload['seed']} · RAW activations of the 64 squares",
                        fontsize=14, fontweight="bold", x=0.06, ha="left", y=0.975)
        figure.text(0.06, 0.932, "Fine-tuned on the map-forcing walks (each square along a walk hidden with probability 0.5), "
                    "64 new square tokens; each square = its mean residual vector over the validation walks.\n"
                    "Each checkpoint embedded on its own, aligned to the previous one. Grey lines = board moves; dashed = "
                    "seam (glued) moves.\n" + INTERPOLATION_NOTE, fontsize=9, color="#5f6368", va="center")
    else:
        figure.suptitle(f"{'Map-forcing board model' if map_forcing else 'Board model'} · {topology} · seed {payload['seed']} · "
                        "RAW activations of the 64 squares", fontsize=14 if map_forcing else 15, fontweight="bold",
                        x=0.06, ha="left", y=0.975)
        figure.text(0.06, 0.93, ("Map-forcing: in training each square along a walk was hidden with probability 0.5. " if map_forcing else "")
                    + "Each checkpoint embedded on its own, aligned to the previous one. Grey lines = board moves; "
                    "dashed = seam (glued) moves.\n" + INTERPOLATION_NOTE, fontsize=9, color="#5f6368", va="center")
    step_text = figure.text(0.97, 0.975, "", fontsize=15, ha="right", fontweight="bold")

    artists = []
    for row, site in enumerate(sites):
        for column, method in enumerate(methods):
            axis = figure.add_subplot(grid[row, column])
            embedding = dict(payload["embeddings"][f"{site}|{method}"])
            embedding["frames"] = _normalized_frames(embedding["frames"])
            limit = _limits(embedding["frames"])
            axis.set_xlim(-limit, limit)
            axis.set_ylim(-limit, limit)
            _clean_axis(axis)
            if row == 0:
                axis.set_title(METHOD_TITLES[method], fontsize=13, fontweight="bold")
            if column == 0:
                pre_registered = on_gpt2 and site == payload.get("primary_site")
                axis.set_ylabel(payload["site_labels"][site] + (" (pre-registered)" if pre_registered else ""), fontsize=11)
            normal = LineCollection([], colors="#c4c9cf", linewidths=0.6, zorder=1)
            seam_lines = LineCollection([], colors="#3c4043", linewidths=1.0, linestyles="--", zorder=2)
            axis.add_collection(normal)
            axis.add_collection(seam_lines)
            scatter = axis.scatter(np.zeros(len(colors)), np.zeros(len(colors)), c=colors, s=22, zorder=3,
                                   edgecolors="white", linewidths=0.4)
            fidelity_text = axis.text(0.02, 0.02, "", transform=axis.transAxes, fontsize=7.5, color="#5f6368")
            artists.append((embedding, normal, seam_lines, scatter, fidelity_text))

    key = figure.add_subplot(grid[0, len(methods)])
    key.imshow(colors.reshape(board_size, board_size, 3), origin="upper")
    key.set_title("square colours", fontsize=10)
    key.set_xlabel("column → hue", fontsize=9)
    key.set_ylabel("row → brightness", fontsize=9)
    key.set_xticks([])
    key.set_yticks([])

    metrics = payload["metrics"]
    series = [("accuracy, seen moves", [m["validation_accuracy"] for m in metrics]),
              ("accuracy, held-out moves", [m["held_out_accuracy"] for m in metrics]),
              (f"own-board RSA ρ ({'L7' if on_gpt2 else 'embedding'})", [m["rho_own_board"] for m in metrics])]
    if on_gpt2:
        series[1] = ("accuracy, held-out moves (final-move test)", series[1][1])
    chart = figure.add_subplot(grid[len(sites), :len(methods)])
    events = [("90% accuracy", payload.get("accuracy_step")),
              ("map formed at L7" if on_gpt2 else "map formed", payload.get("formation_step"))]
    marker = _metric_chart(chart, steps, series, events, "training step (log scale after 100)", log_x=True)

    schedule = frame_schedule(len(steps), hold_frames, tween_frames)

    def draw(frame_number: int):
        index, t = schedule[frame_number]
        step_now = steps[index] + (_ease(t) * (steps[index + 1] - steps[index]) if t > 0 else 0)
        step_text.set_text(f"step {steps[index]}" if t == 0 else f"step {steps[index]} → {steps[index + 1]}")
        marker.set_xdata([step_now, step_now])
        for embedding, normal, seam_lines, scatter, fidelity_text in artists:
            frame = embedding["frames"][index]
            if frame is None:
                continue
            points = _interpolate(embedding["frames"], index, t)
            scatter.set_offsets(points)
            normal.set_segments([[points[u], points[v]] for u, v in normal_edges])
            seam_lines.set_segments([[points[u], points[v]] for u, v in seam_edges])
            fidelity = embedding["fidelity"][index] or {}
            reference = fidelity.get("rsa_2d_vs_reference")
            fidelity_text.set_text(f"trust {fidelity.get('trustworthiness', float('nan')):.2f}"
                                   + (f" · board-distance RSA {reference:.2f}" if reference is not None else ""))
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    movie = animation.FuncAnimation(figure, draw, frames=len(schedule), blit=False)
    movie.save(str(output_path), writer=_ffmpeg_writer(fps))
    plt.close(figure)
    return output_path


# --------------------------------------------------------------------------- modular arithmetic videos (pre-registration 04)

MODULAR_ARM_NAMES = {"mod13": "mod 13 (a + b mod 13)", "plain_addition": "line control: plain addition (a + b)",
                     "scrambled_table": "control: scrambled table"}
MODULAR_METHOD_NAMES = {"lora4": "LoRA rank 4", "lora16": "LoRA rank 16", "lora64": "LoRA rank 64", "full": "Full fine-tuning"}
RING_LOOP_COLOR, LINE_ORDER_COLOR = "#c4c9cf", "#3c4043"
MODULAR_PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7 (pre-registration 04 section 3.3)


def modular_value_colors(num_values: int = 13) -> np.ndarray:
    """Cyclic hue by number value (0 and 12 are neighbours on the wheel, as on a mod-13 ring); the same colours as
    the explorer's hsl(360 k / n, 70%, 45%). Numbers are also written next to every point."""
    return np.array([colorsys.hls_to_rgb(value / num_values, 0.45, 0.70) for value in range(num_values)])


def _modular_chart_series(payload: dict, family: str) -> list[tuple[str, list]]:
    behaviour = payload["behaviour"]
    l7 = payload["geometry"][family][payload["sites"][0]]
    return [("trained facts, exact (test frames)", [m["trained_exact"] for m in behaviour]),
            ("held-out facts, exact", [m["held_out_exact"] for m in behaviour]),
            ("max ring ρ (L7)", [m["max_ring_rho"] for m in l7]),
            ("ring − line (L7; > 0 = ring wins)", [m["ring_minus_line"] for m in l7])]


def render_modular_arithmetic_video(payload: dict, output_path: Path, view: str = "centroids", family: str = "task_context",
                                    methods=("pca", "mds", "umap"), fps: int = 20, hold_frames: int = 10,
                                    tween_frames: int = 10) -> Path:
    """Rows: the sites (L7, then the embedding); columns: PCA | MDS | UMAP; chart: behaviour and the L7 ring metrics."""
    steps, sites = payload["steps"], payload["sites"]
    labels = payload["labels"]
    num_values = len(labels)
    colors = modular_value_colors(num_values)
    line_edges = [tuple(edge) for edge in payload["line_order_edges"]]
    wrap_edges = [tuple(edge) for edge in payload["ring_order_edges"] if tuple(edge) not in set(line_edges)]

    figure = plt.figure(figsize=(12.8, 10.8), dpi=100)
    grid = figure.add_gridspec(len(sites) + 1, len(methods), height_ratios=[1] * len(sites) + [0.6],
                               hspace=0.18, wspace=0.06, left=0.06, right=0.97, top=0.85, bottom=0.05)
    arm = MODULAR_ARM_NAMES.get(payload["arm"], payload["arm"])
    method = MODULAR_METHOD_NAMES.get(payload["method"], payload["method"])
    figure.suptitle(f"{arm} · {method} · seed {payload['seed']} · GPT-2, RAW activations of the numbers 0–12",
                    fontsize=14, fontweight="bold", x=0.06, ha="left", y=0.975)
    figure.text(0.06, 0.912, "Each point = one number token (mean over 16 task prompts, at the operand position).\n"
                "Thick grey loop: ring order 0→1→…→12→0; its dashed segment is the 12→0 wrap that a mod-13 ring makes "
                "short. Thin dark line: plain-addition order 0→…→12 (the number line).\n"
                "Each checkpoint embedded on its own, aligned to the previous one. " + INTERPOLATION_NOTE,
                fontsize=9, color="#5f6368", va="center")
    # on the row of the (short) first subtitle line, so a long title never runs into it
    step_text = figure.text(0.97, 0.935, "", fontsize=14, ha="right", va="center", fontweight="bold")

    artists = []
    for row, site in enumerate(sites):
        for column, method_name in enumerate(methods):
            axis = figure.add_subplot(grid[row, column])
            embedding = dict(payload["embeddings"][f"{family}|{site}|{view}|{method_name}"])
            embedding["frames"] = _normalized_frames(embedding["frames"])
            limit = _limits(embedding["frames"])
            axis.set_xlim(-limit, limit)
            axis.set_ylim(-limit, limit)
            _clean_axis(axis)
            if row == 0:
                axis.set_title(METHOD_TITLES[method_name], fontsize=12, fontweight="bold")
            if column == 0:
                note = (" (pre-registered site)" if site == MODULAR_PRIMARY_SITE else
                        " (LoRA cannot change it)" if site == "blocks.0.hook_resid_pre" and payload["method"].startswith("lora")
                        else "")
                axis.set_ylabel(payload["site_labels"][site] + note, fontsize=11)
            ring = LineCollection([], colors=RING_LOOP_COLOR, linewidths=3.2, zorder=1, capstyle="round")
            line = LineCollection([], colors=LINE_ORDER_COLOR, linewidths=0.9, zorder=2)
            wrap = LineCollection([], colors=LINE_ORDER_COLOR, linewidths=1.3, linestyles=(0, (3, 2)), zorder=2)
            for collection in (ring, line, wrap):
                axis.add_collection(collection)
            scatter = axis.scatter(np.zeros(num_values), np.zeros(num_values), c=colors, s=55, zorder=3,
                                   edgecolors="white", linewidths=0.8)
            texts = [axis.text(0, 0, label, fontsize=9, fontweight="bold", color="#202124", zorder=4, ha="left",
                               va="bottom") for label in labels]
            fidelity_text = axis.text(0.02, 0.02, "", transform=axis.transAxes, fontsize=7.5, color="#5f6368")
            artists.append((embedding, limit, ring, line, wrap, scatter, texts, fidelity_text))

    chart = figure.add_subplot(grid[len(sites), :])
    summary = payload.get("summary") or {}
    events = [("trained facts ≥ 90%", summary.get("accuracy_step")), ("ring formed", summary.get("formation_step"))]
    marker = _metric_chart(chart, payload["metric_steps"], _modular_chart_series(payload, family), events, "training step")

    schedule = frame_schedule(len(steps), hold_frames, tween_frames)

    def draw(frame_number: int):
        index, t = schedule[frame_number]
        step_now = steps[index] + (_ease(t) * (steps[index + 1] - steps[index]) if t > 0 else 0)
        step_text.set_text(f"step {steps[index]}" if t == 0 else f"step {steps[index]} → {steps[index + 1]}")
        marker.set_xdata([step_now, step_now])
        for embedding, limit, ring, line, wrap, scatter, texts, fidelity_text in artists:
            points = _interpolate(embedding["frames"], index, t)
            if points.shape[0] != num_values:  # prompts view: value medians are the labelled points
                value_index = np.asarray(embedding["value_index"])
                points = np.stack([np.median(points[value_index == v], axis=0) for v in range(num_values)])
            ring.set_segments([[points[u], points[v]] for u, v in payload["ring_order_edges"]])
            line.set_segments([[points[u], points[v]] for u, v in line_edges])
            wrap.set_segments([[points[u], points[v]] for u, v in wrap_edges])
            scatter.set_offsets(points)
            for text, (x, y) in zip(texts, points):
                text.set_position((x + 0.025 * limit, y + 0.025 * limit))
            fidelity = embedding["fidelity"][index] or {}
            stress = fidelity.get("stress_1")
            fidelity_text.set_text(f"trust {fidelity.get('trustworthiness', float('nan')):.2f}"
                                   + (f" · Stress-1 {stress:.2f}" if stress is not None else ""))
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    movie = animation.FuncAnimation(figure, draw, frames=len(schedule), blit=False)
    movie.save(str(output_path), writer=_ffmpeg_writer(fps))
    plt.close(figure)
    return output_path
