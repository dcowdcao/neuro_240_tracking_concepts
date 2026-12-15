"""Tests for the per-checkpoint embedding export, the video helpers and the per-checkpoint figure organizer."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.manifold_trajectory_export import gate_run_concepts, sequentially_aligned  # noqa: E402
from src.analysis.manifold_trajectory_videos import board_node_colors, frame_schedule, unit_size  # noqa: E402


def _rotation(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def test_sequential_alignment_undoes_rotations_and_reflections():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(12, 2))
    frames = [base, base @ _rotation(1.0).T, (base * [1, -1]) @ _rotation(-2.0).T]  # rotated; reflected + rotated
    aligned = sequentially_aligned(frames)
    centered = base - base.mean(axis=0)
    for frame in aligned:
        np.testing.assert_allclose(frame - frame.mean(axis=0), centered, atol=1e-9)


def test_sequential_alignment_keeps_scale():
    base = np.random.default_rng(1).normal(size=(8, 2))
    aligned = sequentially_aligned([base, 3.0 * base])
    assert np.isclose(np.linalg.norm(aligned[1] - aligned[1].mean(0)), 3.0 * np.linalg.norm(aligned[0]))


def test_frame_schedule_holds_every_checkpoint_and_interpolates_between():
    schedule = frame_schedule(num_checkpoints=3, hold_frames=2, tween_frames=3)
    assert len(schedule) == 3 * 2 + 2 * 3
    assert [s for s in schedule if s[1] == 0.0] == [(0, 0.0)] * 2 + [(1, 0.0)] * 2 + [(2, 0.0)] * 2
    assert all(0.0 < t < 1.0 for _, t in schedule if t)


def test_unit_size_centres_and_normalizes_without_changing_shape():
    points = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0]]) + 10.0
    unit = unit_size(points)
    assert np.allclose(unit.mean(axis=0), 0.0)
    assert np.isclose(np.sqrt((unit ** 2).sum(axis=1).mean()), 1.0)
    ratios = np.linalg.norm(unit[1] - unit[0]) / np.linalg.norm(points[1] - points[0])
    assert np.isclose(np.linalg.norm(unit[2] - unit[1]) / np.linalg.norm(points[2] - points[1]), ratios)


def test_board_node_colors_are_unique_per_square():
    colors = board_node_colors(8)
    assert colors.shape == (64, 3)
    assert len({tuple(np.round(c, 6)) for c in colors}) == 64


def test_gate_run_concepts():
    assert gate_run_concepts("seeds__T-lora4__april_august__seed0") == ["months"]
    assert gate_run_concepts("seeds__T-full__tuesday_friday__seed2") == ["days_of_week"]
    assert gate_run_concepts("seeds__NC-true-full__days_of_week__seed1") == ["days_of_week"]
    assert gate_run_concepts("seeds__NC-unrel-lora64__all_concepts__seed0") == ["months", "days_of_week"]


def test_organizer_moves_figures_into_checkpoint_folders(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from organize_manifold_figures_by_checkpoint import organize_run

    run = tmp_path / "seeds__T-lora4__april_august__seed0"
    (run / "per_checkpoint" / "L7" / "months").mkdir(parents=True)
    for step in (0, 100):
        (run / "per_checkpoint" / "L7" / "months" / f"centroids_pca_step{step:05d}.png").write_bytes(b"png")
    (run / "manifold_embedding_fidelity.json").write_text(json.dumps(
        {"figures": [{"output_path": "per_checkpoint/L7/months/centroids_pca_step00100.png"}]}))
    assert organize_run(run) == 2
    assert (run / "checkpoints" / "step_00000" / "L7_months_centroids_pca.png").exists()
    assert (run / "checkpoints" / "step_00100" / "L7_months_centroids_pca.png").exists()
    assert not (run / "per_checkpoint").exists()
    summary = json.loads((run / "manifold_embedding_fidelity.json").read_text())
    assert summary["figures"][0]["output_path"] == "checkpoints/step_00100/L7_months_centroids_pca.png"
    assert organize_run(run) == 0  # idempotent
