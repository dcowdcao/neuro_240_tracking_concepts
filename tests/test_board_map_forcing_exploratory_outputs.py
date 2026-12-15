"""Exploratory outputs for the map-forcing board models: the seam-prediction check's classification, the trajectory
export's experiment label, and the explorer data builder's third experiment."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from src.analysis.manifold_trajectory_export import BOARD_SITES, export_board_run
from src.data.board_topologies import build_board_move_table, build_undirected_adjacency_matrix
from src.training.train_board_walk_transformer import build_board_walk_datasets

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_script(relative_path: str):
    spec = importlib.util.spec_from_file_location(Path(relative_path).stem, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- seam-prediction check

def test_seam_check_classes_follow_their_priority_order():
    seam_check = load_script("scripts/exploratory/board_seam_prediction_check.py")
    adjacency = build_undirected_adjacency_matrix("mobius", 8)
    assert seam_check.classify(None, 5, 6, 7, adjacency) == "not_a_square"
    assert seam_check.classify(5, 5, 5, 7, adjacency) == "correct"  # correct wins when straight == correct
    assert seam_check.classify(6, 5, 6, 7, adjacency) == "straight_gluing"
    assert seam_check.classify(7, 5, 6, 7, adjacency) == "reference_square"
    neighbour = int(np.flatnonzero(adjacency[7])[0])
    assert seam_check.classify(neighbour, 5, None, 7, adjacency) == "trained_neighbour"
    assert seam_check.classify(40, 5, 6, 7, adjacency) == "other_square"


def test_straight_gluing_answer_differs_exactly_on_flipped_seam_moves():
    seam_check = load_script("scripts/exploratory/board_seam_prediction_check.py")
    datasets = build_board_walk_datasets("mobius", 8, 50, 12, 8, 2, 10, seed=0, sequence_format="sparse_observation",
                                         observation_probability=0.5)
    cylinder = build_board_move_table("cylinder", 8)
    for test in ("final_move", "mid_path"):
        references = seam_check.walk_references("mobius", datasets, test)
        assert len(references) == 2 * 8 * 2
        for reference in references:
            if test == "final_move":  # every mobius seam is flipped; a non-seam last move is the same in the twin
                assert reference["flip_relevant"] == reference["is_seam"]
            else:  # mid-path: the seen move after a non-seam held-out move may itself cross the flipped seam
                assert reference["flip_relevant"] or not reference["is_seam"]
        final_move = seam_check.walk_references("mobius", datasets, "final_move")
    for reference, (source, destination) in zip(final_move, datasets.test_target_directed_edges):
        assert reference["reference"] == source and reference["correct"] == destination
        assert reference["straight"] == cylinder[(int(source), reference["direction"])]
    klein = build_board_walk_datasets("klein_bottle", 8, 50, 12, 8, 2, 10, seed=0, sequence_format="sparse_observation",
                                      observation_probability=0.5)
    for reference in seam_check.walk_references("klein_bottle", klein, "final_move"):
        if reference["is_seam"]:  # top/bottom seam is glued straight on the Klein bottle: flip-irrelevant
            assert reference["flip_relevant"] == (reference["direction"] in ("left", "right"))


# --------------------------------------------------------------------------- trajectory export + explorer data

def fake_board_run(directory: Path, topology: str = "torus") -> Path:
    directory.mkdir(parents=True)
    (directory / "dataset_metadata.json").write_text(json.dumps({"topology": topology, "board_size": 8, "seed": 1,
                                                                 "held_out_undirected_edges": [[0, 1]]}))
    rng = np.random.default_rng(0)
    (directory / "node_representations").mkdir()
    records = []
    for step in (0, 10):
        np.savez(directory / "node_representations" / f"step_{step:06d}.npz",
                 **{f"site::{site}": rng.normal(size=(64, 8)) for site in BOARD_SITES})
        records.append({"step": step, "validation_destination_accuracy": 0.5, "held_out_edge_accuracy": 0.25,
                        "held_out_mid_path_edge_accuracy": 0.125})
    (directory / "evaluation_records.jsonl").write_text("\n".join(json.dumps(record) for record in records))
    return directory


def test_board_export_labels_the_experiment_and_adds_mid_path_accuracy_only_for_map_forcing(tmp_path):
    run = fake_board_run(tmp_path / "torus_seed1")
    map_forcing = export_board_run(run, None, methods=("pca",), experiment="board_map_forcing")
    dense = export_board_run(run, None, methods=("pca",))
    assert map_forcing["experiment"] == "board_map_forcing" and dense["experiment"] == "board"
    assert map_forcing["activation_space"] == "raw_activations"
    assert [m["held_out_mid_path_accuracy"] for m in map_forcing["metrics"]] == [0.125, 0.125]
    assert "held_out_mid_path_accuracy" not in dense["metrics"][0]
    assert {k: v for k, v in map_forcing.items() if k not in ("experiment", "metrics")} == \
        {k: v for k, v in dense.items() if k not in ("experiment", "metrics")}


def test_explorer_data_has_a_map_forcing_experiment(tmp_path, monkeypatch):
    builder = load_script("scripts/build_manifold_explorer_data.py")
    source, output = tmp_path / "trajectories", tmp_path / "explorer"
    run = fake_board_run(tmp_path / "runs" / "torus_seed1")
    for experiment in ("board", "board_map_forcing"):
        (source / experiment).mkdir(parents=True)
        payload = export_board_run(run, None, methods=("pca",), experiment=experiment)
        (source / experiment / "torus_seed1.json").write_text(json.dumps(payload))
    (source / "gate").mkdir()
    monkeypatch.setattr(builder, "SOURCE", source)
    monkeypatch.setattr(builder, "OUTPUT", output)
    builder.main()
    index = json.loads((output / "index.json").read_text())
    # the index also lists the featurizer-space and Pythia tabs added later, so test containment, not equality
    assert set(builder.EXPERIMENTS) <= set(index) and {"gate", "board", "board_map_forcing"} <= set(index)
    assert index["gate_dense_timing"] == [] and index["modular_arithmetic"] == []  # tabs without runs in this test
    assert index["board_map_forcing"] == [{"run": "torus_seed1", "seed": 1, "steps": 2, "topology": "torus",
                                           "formation_step": None, "accuracy_step": None}]
    assert (output / "board_map_forcing" / "torus_seed1.json").exists()
    page = (REPO_ROOT / "results" / "manifold_explorer" / "index.html").read_text()
    assert 'id="tab-board_map_forcing"' in page and "Board models (map-forcing)" in page
    assert "hidden with probability 0.5" in page
