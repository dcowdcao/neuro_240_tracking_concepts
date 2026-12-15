"""Tests for the manifold trajectories of the board walks fine-tuned into GPT-2 small (pre-registration 10): the export,
its RSA point estimates, the explorer index entry and a tiny video."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src.analysis.manifold_trajectory_export import (  # noqa: E402
    BOARD_LORA_SITES,
    board_rsa_point_estimates,
    export_board_lora_run,
)
from src.data.board_topologies import compute_geodesic_distance_matrix  # noqa: E402

SITE_NAMES = ["blocks.0.hook_resid_pre"] + [f"blocks.{k}.hook_resid_post" for k in range(12)]


def _points_shaped_like(topology: str, rng, noise: float = 0.0, dims: int = 12) -> np.ndarray:
    """64 points whose distances follow the board's geodesic distance (classical MDS of it) plus noise."""
    distances = compute_geodesic_distance_matrix(topology, 8).astype(float)
    centering = np.eye(64) - 1.0 / 64
    gram = -0.5 * centering @ (distances ** 2) @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:dims]
    points = vectors[:, order] * np.sqrt(np.clip(values[order], 0, None))
    return points + noise * rng.normal(size=points.shape)


def test_rsa_point_estimates_pick_the_own_board():
    rng = np.random.default_rng(0)
    estimates = board_rsa_point_estimates(_points_shaped_like("torus", rng), "torus", 8)
    assert estimates["rho_own_board"] == max(estimates["rho_by_candidate"].values())
    assert estimates["margin"] > 0 and estimates["best_other_board"] != "torus"
    assert estimates["seam_difference"] > 0  # torus beats its seam partner (Klein bottle) on the differing pairs
    assert board_rsa_point_estimates(_points_shaped_like("flat_grid", rng), "flat_grid", 8)["seam_difference"] is None


def _board_lora_run(root: Path, name: str = "lean__torus__lora16__seed0") -> tuple[Path, Path]:
    run = root / name
    run.mkdir(parents=True)
    rng = np.random.default_rng(1)
    steps = (0, 100)
    for step in steps:
        walk = np.stack([_points_shaped_like("torus", rng, noise=0.05 if step else 5.0) for _ in SITE_NAMES])
        np.savez(run / f"geometry_step{step:05d}.npz", site_names=np.array(SITE_NAMES),
                 square_walk_context=walk.astype(np.float32), square_isolated_context=walk.astype(np.float32),
                 location_direction_positions=walk.astype(np.float32))
    (run / "config.json").write_text(json.dumps({"dataset_metadata": {"topology": "torus", "board_size": 8,
                                                                      "held_out_undirected_edges": [[2, 3]]}}))
    (run / "behaviour_by_checkpoint.jsonl").write_text("\n".join(json.dumps({
        "step": s, "validation_destination_accuracy": s / 100, "held_out_edge_accuracy": s / 200,
        "held_out_mid_path_edge_accuracy": s / 400, "wikitext2_validation_perplexity": 81.0 - s / 10}) for s in steps))
    selected = {"global": {"margin_bootstrap_lower": 0.05}, "selected": True, "seam_selected": True, "argmax_class": "correct"}
    unselected = {"global": {"margin_bootstrap_lower": -0.1}, "selected": False, "seam_selected": False, "argmax_class": "unrelated"}
    model = {"primary_site_by_checkpoint": [{"step": 0, **unselected}, {"step": 100, **selected}],
             "embedding_site_by_checkpoint": [{"step": 0, **unselected}, {"step": 100, **unselected}],
             "all_sites_step0_and_final": {"square_walk_context": {"blocks.10.hook_resid_post": {"0": unselected, "100": selected}}},
             "q1": {"selected": True, "seam_selected": True, "argmax_class": "correct"},
             "q2": {"formation_step": 100, "accuracy_step": 100}, "valid": True}
    decision = root / "decision.json"
    decision.write_text(json.dumps({"models": {name: model}}))
    return run, decision


def test_export_board_lora_run(tmp_path):
    run, decision = _board_lora_run(tmp_path)
    payload = export_board_lora_run(run, decision, methods=("pca",), dimensions=(2, 3))
    assert payload["experiment"] == "board_lora_gpt2" and payload["activation_space"] == "raw_activations"
    assert (payload["topology"], payload["method"], payload["seed"], payload["steps"]) == ("torus", "lora16", 0, [0, 100])
    assert payload["sites"] == list(BOARD_LORA_SITES)
    assert payload["site_labels"] == {"blocks.0.hook_resid_pre": "embedding", "blocks.6.hook_resid_post": "L7",
                                      "blocks.10.hook_resid_post": "L11"}
    assert set(payload["embeddings"]) == {f"{site}|pca{suffix}" for site in BOARD_LORA_SITES for suffix in ("", "|3d")}
    assert np.asarray(payload["embeddings"]["blocks.6.hook_resid_post|pca|3d"]["frames"][1]).shape == (64, 3)
    assert len(payload["edges"]) == 128 and len(payload["seam_edges"]) == 16
    assert (payload["formation_step"], payload["accuracy_step"]) == (100, 100)
    l7, l11 = payload["metrics_by_site"]["blocks.6.hook_resid_post"], payload["metrics_by_site"]["blocks.10.hook_resid_post"]
    assert l7[1]["own_board_selected"] is True and l7[1]["margin_lower"] == 0.05 and l7[1]["preregistered_test"]
    assert l7[1]["margin"] > 0 and l7[1]["rho_own_board"] > l7[0]["rho_own_board"]
    assert l11[1]["own_board_selected"] is True  # from the step-0 / final all-sites statistics
    metrics = payload["metrics"]
    assert metrics[1]["validation_accuracy"] == 1.0 and metrics[1]["held_out_accuracy"] == 0.5
    assert metrics[1]["held_out_mid_path_accuracy"] == 0.25 and metrics[0]["wikitext_perplexity"] == 81.0
    assert metrics[1]["rho_own_board"] == pytest.approx(l7[1]["rho_own_board"])  # board fields = L7


def test_export_board_lora_run_without_decision_has_point_estimates_only(tmp_path):
    run, _ = _board_lora_run(tmp_path)
    payload = export_board_lora_run(run, None, methods=("pca",), dimensions=(2,))
    entry = payload["metrics_by_site"]["blocks.6.hook_resid_post"][1]
    assert entry["own_board_selected"] is None and not entry["preregistered_test"] and entry["margin"] > 0
    assert payload["formation_step"] is None


def test_explorer_index_entry_keeps_the_fine_tuning_method():
    from build_manifold_explorer_data import EXPERIMENTS, index_entry

    assert "board_lora_gpt2" in EXPERIMENTS
    entry = index_entry("board_lora_gpt2", {"run": "lean__mobius__full__seed0", "seed": 0, "steps": [0, 10],
                                            "topology": "mobius", "method": "full", "formation_step": None,
                                            "accuracy_step": 300})
    assert entry == {"run": "lean__mobius__full__seed0", "seed": 0, "steps": 2, "topology": "mobius",
                     "formation_step": None, "accuracy_step": 300, "method": "full"}


def test_board_lora_video_renders(tmp_path):
    from src.analysis.manifold_trajectory_videos import render_board_video

    run, decision = _board_lora_run(tmp_path)
    payload = export_board_lora_run(run, decision, methods=("pca",), dimensions=(2,))
    output = render_board_video(payload, tmp_path / "video.mp4", methods=("pca",), fps=4, hold_frames=1, tween_frames=1)
    assert output.exists() and output.stat().st_size > 1000
