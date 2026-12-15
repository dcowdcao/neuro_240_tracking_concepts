"""3-D pictures: n_components=3 through the embedding methods, the board / cyclic embedding helpers, the trajectory
exports ("|3d" entries next to the unchanged 2-D ones) and the explorer page's 2-D / 3-D toggle."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from src.analysis.board_representation_geometry import classical_mds_embedding as torgerson
from src.analysis.manifold_embeddings import embed_points, embedding_stress_or_trustworthiness
from src.analysis.manifold_trajectory_export import (
    BOARD_SITES,
    _fidelity_dict,
    embedding_key,
    export_board_run,
)
from src.analysis.plot_manifold_embeddings import _embed_board, _embed_cyclic
from src.data.board_topologies import compute_geodesic_distance_matrix

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("method", ["pca", "mds", "classical_mds", "umap"])
def test_every_method_embeds_in_three_dimensions_with_fidelity(method):
    points = np.random.default_rng(0).normal(size=(30, 10))
    coordinates = embed_points(points, method, seed=0, n_components=3)
    assert coordinates.shape == (30, 3) and np.all(np.isfinite(coordinates))
    fidelity = embedding_stress_or_trustworthiness(points, coordinates, method=method)
    assert fidelity.embedding_dimensions == 3 and "RSA 3-D vs full" in fidelity.short_label()
    assert (fidelity.stress_1 is None) == (method == "umap")
    assert embedding_stress_or_trustworthiness(points, embed_points(points, method, seed=0), method=method).embedding_dimensions == 2


def test_three_dimensions_keep_more_of_a_three_dimensional_structure_than_two():
    """A 4 x 4 x 4 grid: its 3-D PCA picture is exact, its 2-D picture is not."""
    grid = np.stack(np.meshgrid(*[np.arange(4.0)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    points = np.hstack([grid, np.zeros((64, 5))]) @ np.linalg.qr(np.random.default_rng(1).normal(size=(8, 8)))[0]
    three = embedding_stress_or_trustworthiness(points, embed_points(points, "pca", n_components=3), method="pca")
    two = embedding_stress_or_trustworthiness(points, embed_points(points, "pca", n_components=2), method="pca")
    # exact up to rounding (the grid's many tied distances let float noise move Spearman slightly below 1)
    assert three.stress_1 == pytest.approx(0.0, abs=1e-9) and three.rsa_to_original > 0.99
    assert two.stress_1 > 0.1 and two.rsa_to_original < three.rsa_to_original


def test_board_and_cyclic_helpers_take_n_components():
    board = torgerson(compute_geodesic_distance_matrix("torus", 8))
    coordinates, fidelity = _embed_board(board, "torus", 8, "pca", 0, None, n_components=3)
    flat, flat_fidelity = _embed_board(board, "torus", 8, "pca", 0, None)
    assert coordinates.shape == (64, 3) and flat.shape == (64, 2)
    assert fidelity.rsa_embedding_to_reference > flat_fidelity.rsa_embedding_to_reference  # a torus needs > 2 dimensions
    assert fidelity.rsa_original_to_reference == pytest.approx(flat_fidelity.rsa_original_to_reference)
    angles = 2 * np.pi * np.arange(12) / 12
    circle = np.stack([np.cos(angles), np.sin(angles), 0.1 * np.cos(2 * angles)], axis=1)
    cyclic, value_index, is_cloud, cyclic_fidelity = _embed_cyclic(circle, "mds", 0, None, 3)
    assert cyclic.shape == (12, 3) and not is_cloud and cyclic_fidelity.embedding_dimensions == 3


def test_fidelity_records_name_the_picture_dimension_and_keys_keep_2d_unchanged():
    points = np.random.default_rng(2).normal(size=(20, 6))
    reference = np.abs(np.subtract.outer(np.arange(20), np.arange(20))).astype(float)
    two = _fidelity_dict(embedding_stress_or_trustworthiness(points, embed_points(points, "pca"), "pca", reference_distance_matrix=reference))
    three = _fidelity_dict(embedding_stress_or_trustworthiness(points, embed_points(points, "pca", n_components=3), "pca",
                                                               reference_distance_matrix=reference))
    assert set(two) == {"trustworthiness", "stress_1", "rsa_2d_vs_full", "rsa_2d_vs_reference", "rsa_full_vs_reference"}
    assert set(three) == {"trustworthiness", "stress_1", "rsa_3d_vs_full", "rsa_3d_vs_reference", "rsa_full_vs_reference"}
    assert two["rsa_full_vs_reference"] == three["rsa_full_vs_reference"]
    assert embedding_key("blocks.0.hook_resid_pre", "umap", 2) == "blocks.0.hook_resid_pre|umap"
    assert embedding_key("centroids", "umap", 3) == "centroids|umap|3d"


def test_board_export_has_3d_entries_next_to_the_2d_ones(tmp_path):
    run = tmp_path / "torus_seed1"
    (run / "node_representations").mkdir(parents=True)
    (run / "dataset_metadata.json").write_text(json.dumps({"topology": "torus", "board_size": 8, "seed": 1}))
    (run / "evaluation_records.jsonl").write_text("")
    rng = np.random.default_rng(0)
    for step in (0, 10):
        np.savez(run / "node_representations" / f"step_{step:06d}.npz", **{f"site::{s}": rng.normal(size=(64, 6)) for s in BOARD_SITES})
    payload = export_board_run(run, None, methods=("pca", "mds"))
    for site in BOARD_SITES:
        for method in ("pca", "mds"):
            flat, solid = payload["embeddings"][f"{site}|{method}"], payload["embeddings"][f"{site}|{method}|3d"]
            assert np.array(flat["frames"]).shape == (2, 64, 2) and np.array(solid["frames"]).shape == (2, 64, 3)
            assert "rsa_2d_vs_reference" in flat["fidelity"][0] and "rsa_3d_vs_reference" in solid["fidelity"][0]
            assert all(round(v, 3) == v for v in np.ravel(solid["frames"]))  # 3-D coordinates at 3 decimals
    only_2d = export_board_run(run, None, methods=("pca",), dimensions=(2,))
    assert not any(key.endswith("|3d") for key in only_2d["embeddings"])


def test_explorer_page_has_a_2d_3d_toggle_with_a_pinned_plotting_library():
    page = (REPO_ROOT / "results" / "manifold_explorer" / "index.html").read_text()
    assert 'id="dims-2"' in page and 'id="dims-3"' in page and all(f'id="p3-{m}"' in page for m in ("pca", "mds", "umap"))
    scripts = re.findall(r"https://[^\"' ]+\.js", page)
    assert scripts == ["https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.3/plotly.min.js"]  # exact version, cdnjs
    assert "picture RSA" in page and "full-dim RSA" in page and "|3d`]" in page
