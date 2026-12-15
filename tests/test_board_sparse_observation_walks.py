"""Tests for the sparse-observation ("map-forcing") board-walk format (pre-registration 07 DRAFT).

Covers the walk generator additions, dataset building (paired with the dense format), the padding-aware loss, the
sparse evaluation (final-move and mid-path held-out tests), current-location representations, the map-forcing
local-structure metrics, and a sparse smoke run of the experiment script.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.analysis.board_map_forcing_metrics import (
    board_coordinate_probe_r2,
    board_coordinate_targets,
    extract_current_location_representations,
    local_structure_summary,
    mean_absolute_cosine,
    neighbour_recall_at_degree,
    normalized_dirichlet_energy,
    participation_ratio,
)
from src.analysis.board_representation_geometry import (
    EMBEDDING_SITE_NAME,
    board_residual_stream_site_names,
    classical_mds_embedding,
)
from src.analysis.board_walk_preregistered_decisions import held_out_edge_inference
from src.data.board_topologies import (
    DIRECTIONS,
    build_board_move_table,
    build_undirected_adjacency_matrix,
    compute_geodesic_distance_matrix,
)
from src.data.generate_board_random_walks import (
    assign_random_square_labels,
    build_board_vocabulary,
    convert_dense_walks_to_sparse_observation,
    count_consecutive_direction_tokens,
    final_square_positions,
    generate_mid_path_held_out_edge_test_sequences,
    generate_random_walk_sequences,
    held_out_edges_to_directed_edges,
    invert_square_labels,
    sample_square_observation_mask,
    select_held_out_edges,
)
from src.models.build_board_walk_transformer import (
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer,
    build_board_walk_transformer_from_architecture,
)
from src.training.train_board_walk_transformer import (
    BoardWalkTrainingConfig,
    build_board_walk_datasets,
    compute_next_token_losses,
    derive_run_seeds,
    derive_sparse_observation_seeds,
    destination_node_target_mask,
    evaluate_sparse_observation_board_walk_model,
    train_board_walk_transformer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BOARD_SIZE = 8
VOCABULARY = build_board_vocabulary(BOARD_SIZE)
NUM_NODES = BOARD_SIZE * BOARD_SIZE


def dataset_arguments(**overrides) -> dict:
    arguments = dict(
        topology="torus", board_size=BOARD_SIZE, num_train_walks=200, walk_length_in_moves=12, num_held_out_edges=8,
        num_test_walks_per_held_out_directed_edge=4, num_validation_walks=50, seed=0,
    )
    arguments.update(overrides)
    return arguments


def sparse_datasets(topology: str = "torus", observation_probability: float = 0.3, **overrides):
    return build_board_walk_datasets(**dataset_arguments(
        topology=topology, sequence_format="sparse_observation", observation_probability=observation_probability, **overrides
    ))


def strip_padding(sequence: np.ndarray) -> np.ndarray:
    return sequence[: final_square_positions(sequence[None, :], VOCABULARY)[0] + 1]


def replay_sparse_walk(sequence: np.ndarray, topology: str, square_labels: np.ndarray, excluded=frozenset()) -> list[int]:
    """Check a sparse sequence move by move; returns the full node path implied by its direction tokens."""
    move_table = build_board_move_table(topology, BOARD_SIZE)
    node_of_token = invert_square_labels(square_labels)
    tokens = strip_padding(sequence)
    assert tokens[0] == VOCABULARY.bos_token_id and tokens[1] < NUM_NODES and tokens[-1] < NUM_NODES
    path = [int(node_of_token[tokens[1]])]
    for previous, token in zip(tokens[1:-1], tokens[2:]):
        if token < NUM_NODES:  # a shown square: must equal where the directions lead, and follow a direction
            assert previous >= NUM_NODES
            assert node_of_token[token] == path[-1]
        else:
            destination = move_table[(path[-1], DIRECTIONS[int(token) - NUM_NODES])]
            assert destination is not None and (path[-1], destination) not in excluded
            path.append(int(destination))
    return path


# --------------------------------------------------------------------------- generator

def test_observation_mask_always_shows_start_and_final_squares_and_has_rate_p():
    shown = sample_square_observation_mask(4000, 32, 0.25, seed=0)
    assert shown.shape == (4000, 33) and shown[:, 0].all() and shown[:, -1].all()
    assert abs(shown[:, 1:-1].mean() - 0.25) < 0.01
    assert np.array_equal(shown, sample_square_observation_mask(4000, 32, 0.25, seed=0))
    assert sample_square_observation_mask(10, 32, 1.0, seed=3).all()
    with pytest.raises(ValueError):
        sample_square_observation_mask(10, 32, 0.0, seed=0)


def test_all_shown_conversion_reproduces_the_dense_walks():
    labels = assign_random_square_labels(BOARD_SIZE, seed=1)
    dense = generate_random_walk_sequences("cylinder", BOARD_SIZE, 20, 10, seed=2, square_labels=labels)
    sparse, current = convert_dense_walks_to_sparse_observation(dense, np.ones((20, 11), dtype=bool), VOCABULARY)
    assert np.array_equal(sparse, dense)
    assert np.all(current[:, 0] == -1)
    assert np.array_equal(current[:, 1::2], dense[:, 1::2])  # at a square token: that square
    assert np.array_equal(current[:, 2::2], dense[:, 3::2])  # at a direction token: the destination of that move


def test_hand_built_sparse_walk_deletes_hidden_squares_and_pads_with_bos():
    bos, up, right = VOCABULARY.bos_token_id, VOCABULARY.direction_token_ids["up"], VOCABULARY.direction_token_ids["right"]
    dense = np.array([[bos, 10, right, 11, right, 12, up, 13]])  # labels are arbitrary here; only token layout matters
    shown = np.array([[True, False, True, True]])
    sparse, current = convert_dense_walks_to_sparse_observation(dense, shown, VOCABULARY)
    assert sparse.tolist() == [[bos, 10, right, right, 12, up, 13, bos]]
    assert current.tolist() == [[-1, 10, 11, 12, 12, 13, 13, -1]]
    assert final_square_positions(sparse, VOCABULARY).tolist() == [6]
    assert count_consecutive_direction_tokens(sparse, VOCABULARY).tolist() == [[0, 0, 1, 2, 0, 1, 0, 0]]
    with pytest.raises(ValueError):
        convert_dense_walks_to_sparse_observation(dense, np.array([[True, True, True, False]]), VOCABULARY)


def test_mid_path_test_walks_cross_the_held_out_edge_exactly_once_at_move_l_minus_m():
    topology, num_moves, num_after = "torus", 10, 2
    labels = assign_random_square_labels(BOARD_SIZE, seed=4)
    held_out = select_held_out_edges(topology, BOARD_SIZE, 8, seed=5)
    held_out_directed = held_out_edges_to_directed_edges(held_out)
    sequences, targets = generate_mid_path_held_out_edge_test_sequences(
        topology, BOARD_SIZE, held_out, 3, num_moves, num_after, seed=6, square_labels=labels
    )
    assert sequences.shape == (2 * len(held_out) * 3, 2 * num_moves + 2)
    node_of_token = invert_square_labels(labels)
    move_table = build_board_move_table(topology, BOARD_SIZE)
    for sequence, (source, destination) in zip(sequences, targets):
        path = node_of_token[sequence[1::2]]
        directions = sequence[2::2] - NUM_NODES
        for move, (u, v) in enumerate(zip(path[:-1], path[1:]), start=1):
            assert move_table[(int(u), DIRECTIONS[int(directions[move - 1])])] == v
            if move == num_moves - num_after:
                assert (u, v) == (source, destination)
            else:
                assert (int(u), int(v)) not in held_out_directed


# --------------------------------------------------------------------------- datasets

def test_dense_default_is_unchanged_and_sparse_uses_the_same_walks():
    dense_default = build_board_walk_datasets(**dataset_arguments())
    dense_explicit = build_board_walk_datasets(**dataset_arguments(sequence_format="dense", observation_probability=0.3))
    assert dense_default.sequence_format == "dense" and dense_default.mid_path_test_sequences is None
    assert np.array_equal(dense_default.train_sequences, dense_explicit.train_sequences)
    assert dense_default.metadata == dense_explicit.metadata and "sparse_observation" not in dense_default.metadata

    sparse = sparse_datasets()
    assert sparse.train_sequences.shape == dense_default.train_sequences.shape  # padded to 2L + 2
    assert np.array_equal(sparse.square_labels, dense_default.square_labels)
    assert sparse.metadata["held_out_undirected_edges"] == dense_default.metadata["held_out_undirected_edges"]
    for sparse_split, dense_split in ((sparse.train_sequences, dense_default.train_sequences),
                                      (sparse.validation_sequences, dense_default.validation_sequences),
                                      (sparse.test_sequences, dense_default.test_sequences)):
        is_direction = (sparse_split >= NUM_NODES) & (sparse_split < NUM_NODES + 4)
        assert np.array_equal(sparse_split[is_direction].reshape(dense_split.shape[0], -1), dense_split[:, 2::2])
        final = final_square_positions(sparse_split, VOCABULARY)
        assert np.array_equal(sparse_split[np.arange(final.size), final], dense_split[:, -1])
        assert np.array_equal(sparse_split[:, 1], dense_split[:, 1])
    assert set(derive_sparse_observation_seeds(0).values()).isdisjoint(set(derive_run_seeds(0).values()))


def test_sparse_training_walks_are_valid_and_never_use_held_out_edges():
    sparse = sparse_datasets(topology="klein_bottle")
    held_out = held_out_edges_to_directed_edges([tuple(edge) for edge in sparse.metadata["held_out_undirected_edges"]])
    for sequence in sparse.train_sequences[:100]:
        replay_sparse_walk(sequence, "klein_bottle", sparse.square_labels, excluded=held_out)
    shown_fraction = (sparse.train_sequences[:, 2:] < NUM_NODES).sum() / sparse.train_sequences.shape[0]
    assert 1 + 11 * 0.3 - 1.0 < shown_fraction < 1 + 11 * 0.3 + 1.0  # shown squares after s0: ~ 1 + (L-1) p


def test_held_out_tests_end_on_the_held_out_destination_and_mid_path_hides_the_crossing():
    sparse = sparse_datasets(topology="torus", observation_probability=0.5)
    node_of_token = invert_square_labels(sparse.square_labels)
    held_out = held_out_edges_to_directed_edges([tuple(edge) for edge in sparse.metadata["held_out_undirected_edges"]])
    for sequences, targets, last_move_is_held_out in (
        (sparse.test_sequences, sparse.test_target_directed_edges, True),
        (sparse.mid_path_test_sequences, sparse.mid_path_test_target_directed_edges, False),
    ):
        final = final_square_positions(sequences, VOCABULARY)
        moves = count_consecutive_direction_tokens(sequences, VOCABULARY)[np.arange(final.size), final - 1]
        for sequence, (source, destination), run_length in zip(sequences, targets, moves):
            path = replay_sparse_walk(sequence, "torus", sparse.square_labels)
            crossings = [index for index, edge in enumerate(zip(path[:-1], path[1:]), start=1) if edge in held_out]
            if last_move_is_held_out:
                assert crossings == [len(path) - 1] and path[-1] == destination
            else:  # held-out move is move L-1, its destination hidden, so the scored run spans >= 2 moves
                assert crossings == [len(path) - 2] and path[-2] == destination and run_length >= 2
            assert node_of_token[strip_padding(sequence)[-1]] == path[-1]
    assert sparse.mid_path_test_target_is_seam_crossing.sum() == sparse.test_target_is_seam_crossing.sum()


# --------------------------------------------------------------------------- loss and evaluation

def test_padding_aware_all_token_loss_and_unchanged_default():
    sparse = sparse_datasets()
    tokens = torch.from_numpy(sparse.train_sequences[:16])
    model = build_board_walk_transformer(VOCABULARY.vocab_size, tokens.shape[1], n_layers=1, d_model=16, n_heads=2, d_mlp=32)
    logits = model(tokens[:, :-1])
    default = compute_next_token_losses(logits, tokens, NUM_NODES)
    padded = compute_next_token_losses(logits, tokens, NUM_NODES, padding_token_id=VOCABULARY.bos_token_id)
    targets = tokens[:, 1:]
    per_position = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").reshape(targets.shape)
    real = targets != VOCABULARY.bos_token_id
    assert torch.allclose(padded["all_token_loss"], per_position[real].mean())
    assert torch.allclose(default["all_token_loss"], per_position.mean())
    assert torch.equal(default["destination_node_loss"], padded["destination_node_loss"])
    mask = destination_node_target_mask(tokens, NUM_NODES)
    assert int(mask.sum()) == int((tokens[:, 2:] < NUM_NODES).sum())  # every shown square after s0, never padding


def test_sparse_evaluation_matches_a_direct_computation_and_feeds_held_out_inference():
    sparse = sparse_datasets(observation_probability=0.4)
    model = build_board_walk_transformer(VOCABULARY.vocab_size, sparse.train_sequences.shape[1], n_layers=1, d_model=16, n_heads=2, d_mlp=32, seed=3)
    record = evaluate_sparse_observation_board_walk_model(model, sparse, batch_size=32)
    with torch.no_grad():
        logits = model(torch.from_numpy(sparse.test_sequences[:, :-1]))
    final = final_square_positions(sparse.test_sequences, VOCABULARY)
    rows = np.arange(final.size)
    correct = logits[rows, final - 1].argmax(-1).numpy() == sparse.test_sequences[rows, final]
    assert record["held_out_edge_accuracy"] == pytest.approx(correct.mean())
    assert record["held_out_edge_num_walks"] == sparse.test_sequences.shape[0]
    assert record["held_out_mid_path_edge_num_walks"] == sparse.mid_path_test_sequences.shape[0]
    by_moves = record["validation_destination_accuracy_by_moves_since_last_shown_square"]
    assert sum(entry["num_predictions"] for entry in by_moves.values()) == record["validation_num_destination_predictions"]
    for infix in ("", "mid_path_"):
        inference = held_out_edge_inference(
            {"held_out_edge_accuracy_by_directed_edge": record[f"held_out_{infix}edge_accuracy_by_directed_edge"]},
            sparse.metadata["held_out_directed_edges"], 4, NUM_NODES,
        )
        assert inference["seam"]["num_edges"] == 4 and inference["non_seam"]["num_edges"] == 4


def test_sparse_training_writes_records_with_both_held_out_tests(tmp_path):
    sparse = sparse_datasets(topology="cylinder")
    architecture = BoardWalkTransformerArchitecture(vocab_size=VOCABULARY.vocab_size, n_ctx=sparse.train_sequences.shape[1], n_layers=1, d_model=16, n_heads=2, d_mlp=32)
    model = build_board_walk_transformer_from_architecture(architecture, seed=0)
    config = BoardWalkTrainingConfig(num_steps=3, batch_size=8, warmup_steps=1, log_spaced_checkpoint_steps=(0,),
                                     linear_checkpoint_interval=0, training_log_interval=1, evaluation_batch_size=64)
    result = train_board_walk_transformer(model, architecture, sparse, config, tmp_path)
    records = [json.loads(line) for line in (tmp_path / "evaluation_records.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == result.checkpoint_steps == [0, 3]
    assert {"held_out_edge_accuracy", "held_out_mid_path_edge_accuracy", "held_out_mid_path_seam_edge_accuracy",
            "held_out_edge_accuracy_by_moves_since_last_shown_square"} <= set(records[-1])


# --------------------------------------------------------------------------- location representations

def test_current_location_representations_average_direction_positions_by_true_square():
    sparse = sparse_datasets(observation_probability=0.5, num_validation_walks=120)
    model = build_board_walk_transformer(VOCABULARY.vocab_size, sparse.train_sequences.shape[1], n_layers=1, d_model=16, n_heads=2, d_mlp=32, seed=1)
    locations = extract_current_location_representations(
        model, sparse.validation_sequences, sparse.validation_current_square_tokens, sparse.square_labels, BOARD_SIZE, batch_size=40
    )
    assert locations.site_names == board_residual_stream_site_names(1)
    tokens = sparse.validation_sequences
    is_direction = (tokens >= NUM_NODES) & (tokens < NUM_NODES + 4)
    node_of_token = invert_square_labels(sparse.square_labels)
    expected_counts = np.bincount(node_of_token[sparse.validation_current_square_tokens[is_direction]], minlength=NUM_NODES)
    assert np.array_equal(locations.occurrence_counts, expected_counts)
    _, cache = model.run_with_cache(torch.from_numpy(tokens))
    embedding = cache[EMBEDDING_SITE_NAME].numpy()
    square = int(np.argmax(expected_counts))
    selection = is_direction & (node_of_token[np.where(is_direction, sparse.validation_current_square_tokens, 0)] == square)
    assert np.allclose(locations.representations_by_site[EMBEDDING_SITE_NAME][square], embedding[selection].mean(axis=0), atol=1e-5)


# --------------------------------------------------------------------------- local-structure metrics

def test_local_structure_metrics_on_ground_truth_and_structureless_embeddings():
    rng = np.random.default_rng(0)
    for topology in ("flat_grid", "torus"):
        adjacency = build_undirected_adjacency_matrix(topology, BOARD_SIZE)
        board = classical_mds_embedding(compute_geodesic_distance_matrix(topology, BOARD_SIZE))
        noise = rng.normal(size=(NUM_NODES, 64))
        recall, chance = neighbour_recall_at_degree(board, adjacency)
        noise_recall, _ = neighbour_recall_at_degree(noise, adjacency)
        assert recall > 0.9 and noise_recall < 0.25 and chance == pytest.approx(adjacency.sum(1).mean() / 63)
        assert normalized_dirichlet_energy(board, adjacency) < 0.3 < 0.8 < normalized_dirichlet_energy(noise, adjacency)
        assert mean_absolute_cosine(noise) < 0.15 and 30 < participation_ratio(noise) <= 63
        assert board_coordinate_probe_r2(board, topology, BOARD_SIZE) > 0.9
        assert board_coordinate_probe_r2(noise, topology, BOARD_SIZE) < 0.3
        assert set(local_structure_summary(board, topology, BOARD_SIZE)) >= {"neighbour_recall", "coordinate_probe_r2"}
    exact = board_coordinate_targets("torus", BOARD_SIZE)
    assert board_coordinate_probe_r2(exact, "torus", BOARD_SIZE, num_principal_components=4) == pytest.approx(1.0)
    assert board_coordinate_probe_r2(exact, "mobius", BOARD_SIZE) is None


def test_local_structure_metrics_match_the_exploratory_script_formulas():
    """Same numbers as scripts/exploratory/board_local_structure_and_dimensionality.py on an arbitrary embedding."""
    x = np.random.default_rng(1).normal(size=(NUM_NODES, 32)) + np.arange(NUM_NODES)[:, None] * 0.05
    adjacency = build_undirected_adjacency_matrix("cylinder", BOARD_SIZE)
    centred = x - x.mean(0)
    distances = np.linalg.norm(centred[:, None] - centred[None], axis=-1)
    np.fill_diagonal(distances, np.inf)
    recall = np.mean([adjacency[i, np.argsort(distances[i])[: int(adjacency[i].sum())]].mean() for i in range(NUM_NODES)])
    normalized = centred / np.linalg.norm(centred, axis=1, keepdims=True)
    cosine = np.abs(normalized @ normalized.T)[np.triu_indices(NUM_NODES, 1)].mean()
    eigenvalues = np.clip(np.linalg.eigvalsh(np.cov(centred.T)), 0, None)
    assert neighbour_recall_at_degree(x, adjacency)[0] == pytest.approx(recall)
    assert mean_absolute_cosine(x) == pytest.approx(cosine)
    assert participation_ratio(x) == pytest.approx(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


# --------------------------------------------------------------------------- end-to-end script

def test_sparse_smoke_run_saves_location_representations_at_every_checkpoint(tmp_path):
    config = yaml.safe_load((REPO_ROOT / "configs" / "board_map_forcing_pilot_EXPLORATORY.yaml").read_text())
    config.pop("pilot_variants")
    config_path = tmp_path / "sparse.yaml"
    config_path.write_text(yaml.safe_dump(config))
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"), "--config", str(config_path),
         "--smoke-test", "--topology", "torus", "--results-root", str(tmp_path / "results")],
        capture_output=True, text=True, timeout=180, cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    run_directory = next((tmp_path / "results").glob("*_SMOKE_TEST*/torus_seed0"))
    summary = json.loads((run_directory / "run_summary.json").read_text())
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    assert metadata["sparse_observation"]["observation_probability"] == config["data"]["observation_probability"]
    geometry = [json.loads(line) for line in (run_directory / "geometry_metrics.jsonl").read_text().splitlines()]
    assert [record["step"] for record in geometry] == summary["checkpoint_steps"]
    sites = board_residual_stream_site_names(summary["architecture"]["n_layers"])
    for record in geometry:
        assert set(record["location_by_site"]) == set(sites)
        with np.load(run_directory / record["node_representations_path"]) as arrays:
            assert {f"site::{site}" for site in sites} | {f"location_site::{site}" for site in sites} <= set(arrays.files)
    evaluation = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
    assert "held_out_mid_path_edge_accuracy" in evaluation[-1]


# --------------------------------------------------------------------------- pre-registration 07 config (DRAFT)

def test_map_forcing_config_differs_from_preregistration_02_only_in_the_sparse_options():
    config = yaml.safe_load((REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml").read_text())
    dense = yaml.safe_load((REPO_ROOT / "configs" / "board_walk_experiment_8x8.yaml").read_text())
    assert config["preregistered"] is True  # frozen 2026-11-29 (pre-registration 07, decisions at freeze)
    assert config["data"]["sequence_format"] == "sparse_observation"
    assert config["data"]["observation_probability"] == 0.5
    assert config["data"]["mid_path_num_moves_after_held_out_move"] == 1
    assert config["training"]["device"] == "cuda" and dense["training"]["device"] == "mps"  # Modal A100s at freeze
    for section in ("data", "model", "training", "geometry", "analysis"):
        for key, value in dense[section].items():
            if (section, key) != ("training", "device"):
                assert config[section][key] == value, (section, key)  # same seeds, walks, model, schedule, analysis
    new_keys = {(section, key) for section in config if isinstance(config[section], dict)
                for key in config[section] if key not in dense.get(section, {})}
    assert new_keys == {("data", "sequence_format"), ("data", "observation_probability"),
                        ("data", "mid_path_num_moves_after_held_out_move"), ("analysis", "paired_dense_experiment"),
                        ("analysis", "q4_sign_test_significance_level")}


def test_map_forcing_config_refuses_a_full_run_until_preregistered(tmp_path):
    """The guard, tested on a COPY of the config with the flag off: the real config is frozen with it on, so running
    it here would start a full run (pre-registration 02's freeze-note lesson)."""
    real = (REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml").read_text()
    unregistered = tmp_path / "board_map_forcing_8x8_unregistered.yaml"
    unregistered.write_text(real.replace("\npreregistered: true", "\npreregistered: false", 1))
    assert "\npreregistered: false" in unregistered.read_text()
    results_root = tmp_path / "results"
    results_root.mkdir()
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"),
         "--config", str(unregistered), "--results-root", str(results_root)],
        capture_output=True, text=True, timeout=120, cwd=REPO_ROOT,
    )
    assert completed.returncode != 0 and "not pre-registered" in completed.stderr
    assert not any(results_root.iterdir())


# --------------------------------------------------------------------------- exploratory pilot helpers

def load_script_module(relative_path: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(Path(relative_path).stem, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pilot_variant_config_changes_only_probability_depth_name_and_steps():
    driver = load_script_module("scripts/exploratory/run_board_map_forcing_pilot.py")
    base = yaml.safe_load((REPO_ROOT / "configs" / "board_map_forcing_pilot_EXPLORATORY.yaml").read_text())
    dense = yaml.safe_load((REPO_ROOT / "configs" / "board_walk_experiment_8x8.yaml").read_text())
    allowed_differences = {("data", "topologies"), ("data", "seeds"), ("model", "n_layers"), ("training", "num_steps"),
                           ("geometry", "persistent_homology")}
    for variant in base["pilot_variants"]:
        config = driver.resolve_variant_config(base, variant, num_steps=None)
        assert "pilot_variants" not in config and not config["preregistered"]
        assert config["experiment_name"] == f"board_map_forcing_pilot_{variant['name']}"
        assert config["data"]["observation_probability"] == variant["observation_probability"]
        assert config["model"]["n_layers"] == variant["n_layers"]
        assert config["training"]["num_steps"] == 10000
        assert driver.resolve_variant_config(base, variant, num_steps=500)["training"]["num_steps"] == 500
        for section in ("data", "model", "training", "geometry", "analysis"):  # everything else = pre-registration 02
            for key, value in dense[section].items():
                if (section, key) not in allowed_differences:
                    assert config[section][key] == value, (section, key)


def test_pilot_summary_run_length_bins_are_prediction_weighted():
    summary = load_script_module("scripts/exploratory/summarize_board_map_forcing_pilot.py")
    bins = {"1": {"accuracy": 1.0, "num_predictions": 30}, "2": {"accuracy": 0.5, "num_predictions": 10},
            "5-7": {"accuracy": 0.0, "num_predictions": 10}, "16+": {"accuracy": 1.0, "num_predictions": 0}}
    assert summary.bin_accuracy(bins, 1, 1) == 1.0
    assert summary.bin_accuracy(bins, 2) == pytest.approx(5 / 20)
    assert summary.bin_accuracy({}, 2) is None
