"""Tests for the MDS / UMAP visualization tools (src/analysis/manifold_embeddings.py, plot_manifold_embeddings.py)
and the gate / board plotting CLIs.

Only synthetic data are used: ground-truth distance matrices, noisy circles and tori, and synthetic run directories
that mimic the formats written by src/training/finetune_gpt2_calendar_gate.py (geometry_step*.npz) and
scripts/run_board_walk_experiment.py (node_representations/step_*.npz). No trained model is loaded.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.analysis.board_representation_geometry import (
    NodeTokenRepresentations,
    board_residual_stream_site_names,
)
from src.analysis.board_representation_geometry import classical_mds_embedding as board_classical_mds_embedding
from src.analysis.circular_geometry_metrics import cyclic_distance_matrix
from src.analysis.extract_concept_token_activations import residual_stream_site_names
from src.analysis.manifold_embeddings import (
    align_embeddings_to_first,
    classical_mds_embedding,
    embedding_stress_or_trustworthiness,
    kruskal_stress_1,
    mds_embedding,
    pairwise_euclidean_distances,
    procrustes_align_to_reference,
    recommended_umap_n_neighbors,
    trustworthiness_n_neighbors,
    umap_embedding,
)
from src.analysis.plot_manifold_embeddings import (
    board_position_colors,
    plot_board_node_embeddings,
    plot_board_node_trajectory_grid,
    plot_cyclic_concept_embeddings,
    plot_cyclic_concept_trajectory_grid,
    resolve_site_names,
    select_evenly_spaced_steps,
)
from src.data.board_topologies import compute_geodesic_distance_matrix
from src.data.calendar_prompt_templates import DAY_OF_WEEK_NAMES, MONTH_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]


def rotation_matrix(angle: float) -> np.ndarray:
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def angular_neighbours_are_cyclic_neighbours(coordinates: np.ndarray) -> bool:
    """True if walking around the 2-D centroid visits the values in cyclic order (either direction)."""
    centered = coordinates - coordinates.mean(axis=0)
    order = np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))
    num_values = len(order)
    steps = {(int(order[(k + 1) % num_values]) - int(order[k])) % num_values for k in range(num_values)}
    return steps == {1} or steps == {num_values - 1}


def synthetic_cyclic_activations(num_values: int, num_templates: int, dimension: int, noise: float, seed: int) -> np.ndarray:
    """[P, T, d]: a circle of values in a random 2-plane of R^d plus per-prompt Gaussian noise."""
    rng = np.random.default_rng(seed)
    angles = 2 * np.pi * np.arange(num_values) / num_values
    plane = np.linalg.qr(rng.normal(size=(dimension, 2)))[0].T  # [2, d], orthonormal rows
    centroids = 5.0 * np.stack([np.cos(angles), np.sin(angles)], axis=1) @ plane
    return centroids[:, None, :] + noise * rng.normal(size=(num_values, num_templates, dimension))


def noisy_circle(num_points: int, dimension: int, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, num_points)
    points = np.zeros((num_points, dimension))
    points[:, 0], points[:, 1] = np.cos(angles), np.sin(angles)
    return points + noise * rng.normal(size=points.shape)


def noisy_torus(num_points: int, dimension: int, noise: float, seed: int) -> np.ndarray:
    """Flat torus (cos a, sin a, r cos b, r sin b) in R^4, padded, noised, and randomly rotated into R^dimension."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0, 2 * np.pi, num_points), rng.uniform(0, 2 * np.pi, num_points)
    points = np.zeros((num_points, dimension))
    points[:, :4] = np.stack([np.cos(a), np.sin(a), 0.5 * np.cos(b), 0.5 * np.sin(b)], axis=1)
    points += noise * rng.normal(size=points.shape)
    return points @ np.linalg.qr(rng.normal(size=(dimension, dimension)))[0]


# --------------------------------------------------------------------------- MDS


@pytest.mark.parametrize("num_values", [7, 12])
def test_mds_of_cyclic_distance_matrix_recovers_a_circle(num_values):
    distances = cyclic_distance_matrix(num_values)
    coordinates = mds_embedding(distances, seed=0)
    assert coordinates.shape == (num_values, 2)
    assert angular_neighbours_are_cyclic_neighbours(coordinates)
    embedded = pairwise_euclidean_distances(coordinates)
    for value in range(num_values):  # each value's nearest 2-D neighbour is one of its cyclic neighbours
        nearest = int(np.argsort(embedded[value])[1])
        assert cyclic_distance_matrix(num_values)[value, nearest] == 1
    fidelity = embedding_stress_or_trustworthiness(
        distances, coordinates, method="mds", original_is_distance_matrix=True, reference_distance_matrix=distances
    )
    assert fidelity.rsa_to_original > 0.9
    assert fidelity.trustworthiness > 0.9
    assert fidelity.stress_1 is not None and fidelity.stress_1 < 0.2  # graph (arc) distances are not chords
    assert fidelity.rsa_original_to_reference == pytest.approx(1.0)


def test_mds_is_deterministic_given_seed_and_keeps_the_original_scale():
    points_2d = np.random.default_rng(3).normal(size=(15, 2)) * 7.0
    distances = pairwise_euclidean_distances(points_2d)
    first, second = mds_embedding(distances, seed=1), mds_embedding(distances, seed=1)
    np.testing.assert_array_equal(first, second)
    # Points that already live in 2-D are recovered up to rotation/reflection (to SMACOF's convergence tolerance):
    # metric MDS does not rescale.
    assert kruskal_stress_1(distances, first) < 0.01
    centered = points_2d - points_2d.mean(axis=0)
    aligned = procrustes_align_to_reference(centered, first)
    assert np.abs(aligned - centered).max() < 0.02 * np.ptp(centered)


def test_classical_mds_reuses_the_board_module_and_pads_degenerate_inputs():
    distances = compute_geodesic_distance_matrix("flat_grid", 5).astype(float)
    np.testing.assert_allclose(classical_mds_embedding(distances), board_classical_mds_embedding(distances, num_dimensions=2))
    collinear = pairwise_euclidean_distances(np.arange(6, dtype=float)[:, None])
    coordinates = classical_mds_embedding(collinear)
    assert coordinates.shape == (6, 2)
    assert kruskal_stress_1(collinear, coordinates) < 1e-9


# --------------------------------------------------------------------------- UMAP


@pytest.mark.parametrize("make_points", [
    lambda: noisy_circle(200, dimension=10, noise=0.05, seed=0),
    lambda: noisy_torus(400, dimension=10, noise=0.03, seed=0),
], ids=["circle", "torus"])
def test_umap_is_deterministic_given_seed_and_preserves_neighbourhoods(make_points):
    points = make_points()
    first = umap_embedding(points, seed=0)
    second = umap_embedding(points, seed=0)
    np.testing.assert_array_equal(first, second)
    fidelity = embedding_stress_or_trustworthiness(points, first, method="umap")
    assert fidelity.trustworthiness > 0.8
    assert fidelity.stress_1 is None  # UMAP's scale is arbitrary


def test_umap_neighbour_count_recommendations_and_guard():
    assert [recommended_umap_n_neighbors(n) for n in (7, 12, 64, 168, 288)] == [5, 5, 10, 15, 15]
    assert recommended_umap_n_neighbors(4) == 3
    with pytest.raises(ValueError):
        umap_embedding(np.random.default_rng(0).normal(size=(6, 3)), n_neighbors=6)


def test_trustworthiness_neighbour_count_is_valid_for_small_samples():
    rng = np.random.default_rng(0)
    for num_points in range(5, 14):
        k = trustworthiness_n_neighbors(num_points)
        assert 1 <= k < num_points / 2 and k <= 5
        points = rng.normal(size=(num_points, 4))
        embedding_stress_or_trustworthiness(points, points[:, :2], method="pca")  # must not raise


def test_fidelity_numbers_flag_an_unrelated_embedding():
    rng = np.random.default_rng(1)
    points = noisy_circle(60, dimension=6, noise=0.02, seed=1)
    faithful = embedding_stress_or_trustworthiness(points, points[:, :2], method="pca")
    scrambled = embedding_stress_or_trustworthiness(points, rng.normal(size=(60, 2)), method="pca")
    assert faithful.trustworthiness > 0.95 and faithful.rsa_to_original > 0.95 and faithful.stress_1 < 0.1
    assert scrambled.trustworthiness < 0.7 and abs(scrambled.rsa_to_original) < 0.3


# --------------------------------------------------------------------------- Procrustes


@pytest.mark.parametrize("reflect", [False, True])
def test_procrustes_alignment_removes_rotation_reflection_and_translation(reflect):
    reference = np.random.default_rng(2).normal(size=(12, 2))
    transform = rotation_matrix(1.1) @ (np.diag([1.0, -1.0]) if reflect else np.eye(2))
    moving = reference @ transform + np.array([4.0, -2.0])
    np.testing.assert_allclose(procrustes_align_to_reference(reference, moving), reference, atol=1e-10)


def test_procrustes_alignment_keeps_scale_and_respects_no_reflection_flag():
    reference = np.random.default_rng(4).normal(size=(10, 2))
    reference -= reference.mean(axis=0)
    doubled = 2.0 * reference @ rotation_matrix(0.4)
    aligned = procrustes_align_to_reference(reference, doubled)
    np.testing.assert_allclose(aligned, 2.0 * reference, atol=1e-10)  # rotated back, NOT shrunk
    mirrored = reference @ np.diag([1.0, -1.0])
    assert np.abs(procrustes_align_to_reference(reference, mirrored, allow_reflection=False) - reference).max() > 0.1
    np.testing.assert_allclose(procrustes_align_to_reference(reference, reference @ rotation_matrix(2.0),
                                                             allow_reflection=False), reference, atol=1e-10)


def test_align_embeddings_to_first_makes_rotated_and_flipped_panels_identical():
    first = np.random.default_rng(5).normal(size=(12, 2))
    panels = [first, first @ rotation_matrix(0.9), (first @ np.diag([-1.0, 1.0])) @ rotation_matrix(-2.3) + 5.0]
    aligned = align_embeddings_to_first(panels)
    for panel in aligned:
        np.testing.assert_allclose(panel, first - first.mean(axis=0), atol=1e-10)


def test_independent_mds_runs_of_a_rotated_representation_align_exactly():
    """Rotating the full-d representation changes nothing real; after alignment the MDS panels coincide."""
    activations = synthetic_cyclic_activations(12, 24, dimension=20, noise=0.5, seed=0).mean(axis=1)
    rotation = np.linalg.qr(np.random.default_rng(6).normal(size=(20, 20)))[0]
    panels = [mds_embedding(pairwise_euclidean_distances(activations), seed=0),
              mds_embedding(pairwise_euclidean_distances(activations @ rotation), seed=3)]
    aligned = align_embeddings_to_first(panels)
    assert np.abs(aligned[1] - aligned[0]).max() < 1e-3 * np.ptp(aligned[0])


# --------------------------------------------------------------------------- figures


def test_cyclic_concept_figures_are_written_with_fidelity(tmp_path):
    activations = synthetic_cyclic_activations(12, 24, dimension=16, noise=0.6, seed=0)
    centroids = activations.mean(axis=1)
    records = [
        plot_cyclic_concept_embeddings(centroids, list(MONTH_NAMES), "mds", highlight_pair=(3, 7), title="months",
                                       output_path=tmp_path / "centroids_mds.png", concept="months"),
        plot_cyclic_concept_embeddings(centroids, list(MONTH_NAMES), "umap", output_path=tmp_path / "centroids_umap.png",
                                       concept="months"),
        plot_cyclic_concept_embeddings(activations, list(MONTH_NAMES), "umap", output_path=tmp_path / "prompts_umap.png"),
        plot_cyclic_concept_embeddings(activations, list(MONTH_NAMES), "pca", output_path=tmp_path / "prompts_pca.png"),
    ]
    for record in records:
        assert Path(record["output_path"]).stat().st_size > 10_000
    assert [r["view"] for r in records] == ["centroids", "centroids", "prompts", "prompts"]
    mds_fidelity = records[0]["fidelity"]
    assert mds_fidelity["rsa_embedding_to_reference"] > 0.9 and mds_fidelity["trustworthiness"] > 0.9
    assert records[2]["fidelity"]["num_points"] == 12 * 24 and records[2]["fidelity"]["stress_1"] is None
    with pytest.raises(ValueError):
        plot_cyclic_concept_embeddings(centroids, list(DAY_OF_WEEK_NAMES), "mds", output_path=tmp_path / "bad.png")
    with pytest.raises(ValueError):
        plot_cyclic_concept_embeddings(centroids, list(MONTH_NAMES), "tsne", output_path=tmp_path / "bad.png")


def test_cyclic_trajectory_grid_writes_one_record_per_panel(tmp_path):
    rng = np.random.default_rng(7)
    base = synthetic_cyclic_activations(7, 24, dimension=12, noise=0.4, seed=1)
    steps_and_points = [(step, base @ np.linalg.qr(rng.normal(size=(12, 12)))[0]) for step in (0, 50, 100, 150, 200, 250)]
    output = tmp_path / "trajectory.png"
    records = plot_cyclic_concept_trajectory_grid(
        [(step, points.mean(axis=1)) for step, points in steps_and_points], list(DAY_OF_WEEK_NAMES), "mds",
        highlight_pair=(1, 4), title="days", output_path=output, concept="days_of_week", num_columns=4,
    )
    assert output.stat().st_size > 10_000
    assert [record["step"] for record in records] == [0, 50, 100, 150, 200, 250]
    # Rotated copies of one representation: identical fidelity in every panel.
    trust = {round(record["fidelity"]["trustworthiness"], 9) for record in records}
    assert len(trust) == 1


def test_board_figures_show_the_board_and_report_geodesic_rsa(tmp_path):
    board_size = 8
    geodesic = compute_geodesic_distance_matrix("flat_grid", board_size).astype(float)
    node_points = board_classical_mds_embedding(geodesic)  # a "representation" whose geometry IS the board
    node_points = node_points + 0.05 * np.random.default_rng(0).normal(size=node_points.shape)
    record = plot_board_node_embeddings(node_points, "flat_grid", board_size, "mds", title="flat grid",
                                        output_path=tmp_path / "board_mds.png")
    assert Path(record["output_path"]).stat().st_size > 10_000
    assert record["fidelity"]["rsa_original_to_reference"] > 0.95
    assert record["fidelity"]["rsa_embedding_to_reference"] > 0.9
    torus_points = board_classical_mds_embedding(compute_geodesic_distance_matrix("torus", board_size).astype(float))
    records = plot_board_node_trajectory_grid(
        [(step, torus_points + 0.05 * (step + 1) * np.random.default_rng(step).normal(size=torus_points.shape))
         for step in (0, 1, 2)],
        "torus", board_size, "umap", output_path=tmp_path / "board_trajectory.png",
    )
    assert [r["step"] for r in records] == [0, 1, 2] and (tmp_path / "board_trajectory.png").stat().st_size > 10_000
    with pytest.raises(ValueError):
        plot_board_node_embeddings(np.full((64, 4), np.nan), "torus", board_size, "mds", output_path=tmp_path / "nan.png")


def test_board_position_colors_are_monotone_in_lightness():
    row_colors, column_colors = board_position_colors(8)
    luminance = lambda rgba: rgba[..., :3] @ np.array([0.2126, 0.7152, 0.0722])  # noqa: E731
    assert np.all(np.diff(luminance(row_colors[::8])) < 0)  # rows 0..7 at column 0: light -> dark
    assert np.all(np.diff(luminance(column_colors[:8])) < 0)  # columns 0..7 at row 0
    np.testing.assert_array_equal(row_colors[0], row_colors[7])  # same row, different column: same colour


def test_step_selection_and_site_resolution():
    assert select_evenly_spaced_steps([0, 50, 100], 10) == [0, 50, 100]
    selected = select_evenly_spaced_steps(list(range(0, 1001, 50)), 5)
    assert selected[0] == 0 and selected[-1] == 1000 and len(selected) == 5
    sites = residual_stream_site_names(12)
    assert resolve_site_names(["L2", "blocks.6.hook_resid_post", "L0_embed"], sites) == [
        "blocks.1.hook_resid_post", "blocks.6.hook_resid_post", "blocks.0.hook_resid_pre"]
    with pytest.raises(ValueError):
        resolve_site_names(["L99"], sites)


# --------------------------------------------------------------------------- CLIs on synthetic run directories


def write_synthetic_gate_run(run_directory: Path, steps: list[int], dimension: int = 16) -> None:
    """Mimics finetune_gpt2_calendar_gate.extract_geometry_activations: [site, value, template, d] float32."""
    run_directory.mkdir(parents=True)
    site_names = residual_stream_site_names(12)
    for index, step in enumerate(steps):
        months = np.stack([synthetic_cyclic_activations(12, 24, dimension, 0.5, seed=100 * index + s)
                           for s in range(len(site_names))])
        days = np.stack([synthetic_cyclic_activations(7, 24, dimension, 0.5, seed=100 * index + 50 + s)
                         for s in range(len(site_names))])
        np.savez_compressed(run_directory / f"geometry_step{step:05d}.npz", site_names=np.array(site_names),
                            month_activations=months.astype(np.float32), day_activations=days.astype(np.float32))
    (run_directory / "config.json").write_text(json.dumps({"config": {"swap_arm": "april_august"}}))


def test_gate_cli_runs_end_to_end_on_a_synthetic_run(tmp_path):
    run_directory = tmp_path / "gate_run"
    write_synthetic_gate_run(run_directory, steps=[0, 50, 100])
    output_directory = tmp_path / "figures"
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "plot_mds_umap_gate_runs.py"), "--run-directory", str(run_directory),
         "--output-directory", str(output_directory), "--sites", "L2", "--methods", "mds", "umap"],
        capture_output=True, text=True, timeout=600, cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    printed = [line for line in completed.stdout.splitlines() if line.strip()]
    assert printed and all(line.startswith("[gate-mds-umap] wrote ") for line in printed)  # paths only, no metrics
    for concept in ("months", "days_of_week"):
        for view in ("centroids", "prompts"):
            for method in ("mds", "umap"):
                assert (output_directory / f"trajectory_L2_{concept}_{view}_{method}.png").stat().st_size > 10_000
                for step in (0, 50, 100):
                    path = output_directory / "per_checkpoint" / "L2" / concept / f"{view}_{method}_step{step:05d}.png"
                    assert path.stat().st_size > 10_000
    summary = json.loads((output_directory / "manifold_embedding_fidelity.json").read_text())
    assert summary["highlight_pairs"] == {"months": [3, 7]}
    assert summary["trajectory_steps"] == [0, 50, 100]
    assert len(summary["figures"]) == 2 * (3 * 2 * 2 * 2)  # per-checkpoint + trajectory panels
    assert all(0.0 <= figure["fidelity"]["trustworthiness"] <= 1.0 for figure in summary["figures"])


def write_synthetic_board_run(run_directory: Path, topology: str, board_size: int, steps: list[int],
                              unobserved_step: int | None = None, dimension: int = 12) -> list[str]:
    """Mimics run_board_walk_experiment.analyze_checkpoint_geometry: NodeTokenRepresentations.to_npz_dict()."""
    sites = board_residual_stream_site_names(2)
    (run_directory / "node_representations").mkdir(parents=True)
    (run_directory / "dataset_metadata.json").write_text(json.dumps({"topology": topology, "board_size": board_size}))
    (run_directory / "run_summary.json").write_text(json.dumps({"topology": topology, "primary_site": sites[0]}))
    # Top `dimension` classical-MDS coordinates of the board's geodesic matrix, randomly rotated (distance-preserving).
    geodesic_coordinates = classical_mds_embedding(
        compute_geodesic_distance_matrix(topology, board_size).astype(float), n_components=dimension
    )
    rng = np.random.default_rng(0)
    for step in steps:
        representations = {}
        for site in sites:
            rotation = np.linalg.qr(rng.normal(size=(dimension, dimension)))[0]
            values = geodesic_coordinates @ rotation + 0.1 * rng.normal(size=(board_size ** 2, dimension))
            if step == unobserved_step:
                values[5] = np.nan
            representations[site] = values
        bundle = NodeTokenRepresentations(site_names=sites, representations_by_site=representations,
                                          occurrence_counts=np.full(board_size ** 2, 10, dtype=np.int64))
        np.savez_compressed(run_directory / "node_representations" / f"step_{step:06d}.npz", **bundle.to_npz_dict())
    return sites


def test_board_cli_runs_end_to_end_on_a_synthetic_run(tmp_path):
    run_directory = tmp_path / "cylinder_seed0"
    sites = write_synthetic_board_run(run_directory, "cylinder", 8, steps=[0, 10, 20, 30], unobserved_step=30)
    output_directory = tmp_path / "board_figures"
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "plot_mds_umap_board_runs.py"), "--run-directory", str(run_directory),
         "--output-directory", str(output_directory), "--methods", "mds", "umap"],
        capture_output=True, text=True, timeout=600, cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    printed = [line for line in completed.stdout.splitlines() if line.strip()]
    assert all(line.startswith(("[board-mds-umap] wrote ", "[board-mds-umap] skipped ")) for line in printed)
    for method in ("mds", "umap"):
        assert (output_directory / f"trajectory_L0_embed_{method}.png").stat().st_size > 10_000
        for step in (0, 10, 20):
            assert (output_directory / "per_checkpoint" / "L0_embed" / f"{method}_step{step:06d}.png").stat().st_size > 10_000
        assert not (output_directory / "per_checkpoint" / "L0_embed" / f"{method}_step000030.png").exists()
    summary = json.loads((output_directory / "manifold_embedding_fidelity.json").read_text())
    assert summary["topology"] == "cylinder" and summary["board_size"] == 8
    assert summary["sites"] == [sites[0]]  # default = run_summary primary_site
    assert summary["skipped"] == [{"site": sites[0], "step": 30, "reason": "NaN rows (square(s) never observed)"}]
    per_checkpoint = [figure for figure in summary["figures"] if figure["kind"] == "per_checkpoint"]
    assert len(per_checkpoint) == 2 * 3
    assert all(figure["fidelity"]["rsa_original_to_reference"] > 0.9 for figure in per_checkpoint)


def test_board_cli_all_sites_and_overrides(tmp_path):
    run_directory = tmp_path / "torus_seed1"
    sites = write_synthetic_board_run(run_directory, "torus", 8, steps=[0, 5])
    (run_directory / "dataset_metadata.json").unlink()
    (run_directory / "run_summary.json").unlink()
    command = [sys.executable, str(REPO_ROOT / "scripts" / "plot_mds_umap_board_runs.py"),
               "--run-directory", str(run_directory), "--methods", "mds", "--skip-per-checkpoint", "--sites", "all"]
    missing = subprocess.run(command, capture_output=True, text=True, timeout=300, cwd=REPO_ROOT)
    assert missing.returncode != 0 and "topology" in missing.stderr
    completed = subprocess.run(command + ["--topology", "torus", "--board-size", "8"], capture_output=True, text=True,
                               timeout=300, cwd=REPO_ROOT)
    assert completed.returncode == 0, completed.stderr[-3000:]
    summary = json.loads((run_directory / "manifold_embeddings" / "manifold_embedding_fidelity.json").read_text())
    assert summary["sites"] == sites
    assert {figure["kind"] for figure in summary["figures"]} == {"trajectory_panel"}
