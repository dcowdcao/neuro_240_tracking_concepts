"""Tests for the board-walk transformer, its training loop, and the representation-geometry metrics.

The geometry tests validate the METRICS on ground-truth embeddings (no trained model is involved):
  - RSA model selection on classical-MDS embeddings of each topology's geodesic distance matrix.
  - Persistent homology on synthetic manifolds and on the 64-node (8x8) board embeddings. These document
    that at 8x8 resolution homology recovers the ground-truth Betti numbers only within a narrow band of
    thresholds, and that the 0.25 placeholder threshold overcounts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.board_representation_geometry import (
    EMBEDDING_SITE_NAME,
    board_residual_stream_site_names,
    classical_mds_embedding,
    differing_geodesic_pair_mask,
    extract_node_token_representations,
    ground_truth_betti_numbers,
    persistent_homology_betti_summary,
    persistent_homology_betti_summary_from_distance_matrix,
    rsa_model_selection_matrix,
    seam_pair_rsa,
)
from src.data.board_topologies import (
    SUPPORTED_TOPOLOGIES,
    build_undirected_adjacency_matrix,
    compute_geodesic_distance_matrix,
    euler_characteristic,
)
from src.data.generate_board_random_walks import (
    assign_random_square_labels,
    build_board_vocabulary,
    generate_random_walk_sequences,
)
from src.models.build_board_walk_transformer import (
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer,
    build_board_walk_transformer_from_architecture,
)
from src.training.train_board_walk_transformer import (
    BoardWalkTrainingConfig,
    build_board_walk_datasets,
    build_checkpoint_schedule,
    compute_next_token_losses,
    derive_run_seeds,
    destination_node_target_mask,
    learning_rate_at_step,
    load_board_walk_checkpoint,
    train_board_walk_transformer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BOARD_SIZE = 8


def tiny_model(vocab_size: int, n_ctx: int, seed: int = 0, n_layers: int = 1):
    return build_board_walk_transformer(vocab_size, n_ctx, n_layers=n_layers, d_model=16, n_heads=2, d_mlp=32, seed=seed)


def tiny_datasets(topology: str = "cylinder", seed: int = 0):
    return build_board_walk_datasets(
        topology=topology,
        board_size=BOARD_SIZE,
        num_train_walks=64,
        walk_length_in_moves=6,
        num_held_out_edges=4,
        num_test_walks_per_held_out_directed_edge=2,
        num_validation_walks=32,
        seed=seed,
    )


def tiny_training_config(num_steps: int = 3, batch_order_seed: int = 0) -> BoardWalkTrainingConfig:
    return BoardWalkTrainingConfig(
        num_steps=num_steps, batch_size=8, warmup_steps=1, log_spaced_checkpoint_steps=(0,),
        linear_checkpoint_interval=0, training_log_interval=1, evaluation_batch_size=64,
        batch_order_seed=batch_order_seed,
    )


# --------------------------------------------------------------------------- model

def test_model_init_is_seed_deterministic_and_seed_sensitive():
    first, second, other = (tiny_model(20, 10, seed=seed) for seed in (3, 3, 4))
    assert all(torch.equal(a, b) for a, b in zip(first.state_dict().values(), second.state_dict().values()))
    assert not torch.equal(first.W_E, other.W_E)
    assert first.cfg.act_fn == "gelu" and first.cfg.normalization_type == "LN" and first.cfg.attention_dir == "causal"


# --------------------------------------------------------------------------- representation extraction

def test_node_representation_extraction_maps_back_to_board_position():
    """At blocks.0.hook_resid_pre the per-node mean must be W_E[label[v]] + mean W_pos over v's positions."""
    board_size = 5
    num_nodes = board_size * board_size
    square_labels = assign_random_square_labels(board_size, seed=11)
    assert not np.array_equal(square_labels, np.arange(num_nodes))  # indexing by token id would then fail
    sequences = generate_random_walk_sequences("torus", board_size, 40, 10, seed=5, square_labels=square_labels)
    vocabulary = build_board_vocabulary(board_size)
    model = tiny_model(vocabulary.vocab_size, sequences.shape[1], n_layers=2)

    result = extract_node_token_representations(model, sequences, square_labels, board_size, batch_size=7)
    assert result.site_names == board_residual_stream_site_names(2)

    embedding = model.W_E.detach().numpy().astype(np.float64)
    positional = model.W_pos.detach().numpy().astype(np.float64)
    for node_index in range(num_nodes):
        token = square_labels[node_index]
        walk_rows, positions = np.nonzero(sequences == token)
        assert result.occurrence_counts[node_index] == positions.size
        expected = embedding[token] + positional[positions].mean(axis=0)
        np.testing.assert_allclose(result.representations_by_site[EMBEDDING_SITE_NAME][node_index], expected, atol=1e-5)
    assert result.occurrence_counts.sum() == np.sum(sequences < num_nodes)

    # Later site: compare against a direct cache gather for one node.
    node_index = 7
    _, cache = model.run_with_cache(torch.from_numpy(sequences))
    walk_rows, positions = np.nonzero(sequences == square_labels[node_index])
    direct = cache["blocks.1.hook_resid_post"][walk_rows, positions].mean(dim=0).detach().numpy()
    np.testing.assert_allclose(result.representations_by_site["blocks.1.hook_resid_post"][node_index], direct, atol=1e-5)


def test_extraction_can_skip_start_square_position():
    board_size = 5
    square_labels = assign_random_square_labels(board_size, seed=2)
    sequences = generate_random_walk_sequences("flat_grid", board_size, 20, 6, seed=1, square_labels=square_labels)
    model = tiny_model(build_board_vocabulary(board_size).vocab_size, sequences.shape[1])
    with_start = extract_node_token_representations(model, sequences, square_labels, board_size, first_position_to_include=1)
    without_start = extract_node_token_representations(model, sequences, square_labels, board_size, first_position_to_include=2)
    assert with_start.occurrence_counts.sum() - without_start.occurrence_counts.sum() == sequences.shape[0]


# --------------------------------------------------------------------------- loss masking

def test_destination_mask_selects_only_positions_after_direction_tokens():
    vocabulary = build_board_vocabulary(BOARD_SIZE)
    up, left = vocabulary.direction_token_ids["up"], vocabulary.direction_token_ids["left"]
    sequences = torch.tensor([[vocabulary.bos_token_id, 9, up, 1, left, 0]])
    mask = destination_node_target_mask(sequences, vocabulary.num_node_tokens)
    # inputs: BOS->n0 (start square, excluded), n0->dir, dir->n1, n1->dir, dir->n2
    assert mask.tolist() == [[False, False, True, False, True]]


def test_destination_loss_ignores_non_destination_positions():
    vocabulary = build_board_vocabulary(BOARD_SIZE)
    square_labels = assign_random_square_labels(BOARD_SIZE, seed=0)
    sequences = torch.from_numpy(generate_random_walk_sequences("torus", BOARD_SIZE, 4, 5, seed=0, square_labels=square_labels))
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(sequences.shape[0], sequences.shape[1] - 1, vocabulary.vocab_size, generator=generator)
    mask = destination_node_target_mask(sequences, vocabulary.num_node_tokens)
    baseline = compute_next_token_losses(logits, sequences, vocabulary.num_node_tokens)

    perturbed_elsewhere = logits.clone()
    perturbed_elsewhere[~mask] += 5.0 * torch.randn(perturbed_elsewhere[~mask].shape, generator=generator)
    elsewhere = compute_next_token_losses(perturbed_elsewhere, sequences, vocabulary.num_node_tokens)
    assert torch.allclose(elsewhere["destination_node_loss"], baseline["destination_node_loss"])
    assert not torch.allclose(elsewhere["all_token_loss"], baseline["all_token_loss"])

    perturbed_destinations = logits.clone()
    perturbed_destinations[mask] += 5.0 * torch.randn(perturbed_destinations[mask].shape, generator=generator)
    destinations = compute_next_token_losses(perturbed_destinations, sequences, vocabulary.num_node_tokens)
    assert not torch.allclose(destinations["destination_node_loss"], baseline["destination_node_loss"])

    manual = torch.nn.functional.cross_entropy(logits[mask], sequences[:, 1:][mask])
    assert torch.allclose(baseline["destination_node_loss"], manual)


# --------------------------------------------------------------------------- schedules

def test_checkpoint_schedule_is_log_spaced_then_linear_and_includes_final():
    assert build_checkpoint_schedule(2000) == [0, 10, 20, 50, 100, 200, 500, 1000, 1500, 2000]
    assert build_checkpoint_schedule(30, (0, 10, 20, 50), 1000) == [0, 10, 20, 30]


def test_learning_rate_warmup_then_cosine_or_constant():
    cosine = BoardWalkTrainingConfig(num_steps=100, learning_rate=1.0, warmup_steps=10, final_learning_rate_fraction=0.1)
    assert learning_rate_at_step(0, cosine) == pytest.approx(0.1)
    assert learning_rate_at_step(10, cosine) == pytest.approx(1.0)
    assert learning_rate_at_step(100, cosine) == pytest.approx(0.1)
    constant = BoardWalkTrainingConfig(num_steps=100, learning_rate=1.0, warmup_steps=10, learning_rate_schedule="constant")
    assert learning_rate_at_step(99, constant) == pytest.approx(1.0)


# --------------------------------------------------------------------------- determinism and checkpoints

def run_tiny_training(output_directory: Path, seed: int = 0):
    datasets = tiny_datasets(seed=seed)
    run_seeds = derive_run_seeds(seed)
    architecture = BoardWalkTransformerArchitecture(
        vocab_size=datasets.vocabulary.vocab_size, n_ctx=datasets.train_sequences.shape[1], n_layers=1, d_model=16, n_heads=2, d_mlp=32
    )
    model = build_board_walk_transformer_from_architecture(architecture, seed=run_seeds["model_init"])
    config = tiny_training_config(batch_order_seed=run_seeds["batch_order"])
    return model, datasets, train_board_walk_transformer(model, architecture, datasets, config, output_directory)


def test_training_is_deterministic_given_seed(tmp_path):
    _, _, first = run_tiny_training(tmp_path / "a", seed=0)
    _, _, second = run_tiny_training(tmp_path / "b", seed=0)
    _, _, other = run_tiny_training(tmp_path / "c", seed=1)
    assert first.first_step_losses == second.first_step_losses
    assert first.training_log_records == second.training_log_records
    assert first.first_step_losses != other.first_step_losses


def test_checkpoints_and_evaluation_records_are_written_and_reloadable(tmp_path):
    model, datasets, result = run_tiny_training(tmp_path, seed=0)
    assert result.checkpoint_steps == [0, 3]
    records = [json.loads(line) for line in (tmp_path / "evaluation_records.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == [0, 3]
    final = records[-1]
    assert final["held_out_seam_edge_num_walks"] + final["held_out_non_seam_edge_num_walks"] == final["held_out_edge_num_walks"]
    assert final["held_out_edge_num_walks"] == datasets.test_sequences.shape[0]
    assert len(final["held_out_edge_accuracy_by_directed_edge"]) == 2 * 4
    assert 0.0 <= final["validation_destination_accuracy"] <= 1.0

    reloaded, step = load_board_walk_checkpoint(tmp_path / result.checkpoint_paths[3])
    assert step == 3
    tokens = torch.from_numpy(datasets.validation_sequences[:4, :-1])
    model.eval()
    assert torch.allclose(reloaded(tokens), model(tokens), atol=1e-6)


# --------------------------------------------------------------------------- RSA model selection

def mds_embedding_of(topology: str) -> np.ndarray:
    return classical_mds_embedding(compute_geodesic_distance_matrix(topology, BOARD_SIZE))


@pytest.mark.parametrize("true_topology", SUPPORTED_TOPOLOGIES)
def test_rsa_model_selection_recovers_true_topology_from_mds_embedding(true_topology):
    rsa = rsa_model_selection_matrix(mds_embedding_of(true_topology), BOARD_SIZE)
    assert set(rsa) == set(SUPPORTED_TOPOLOGIES)
    ranked = sorted(rsa, key=rsa.get, reverse=True)
    assert ranked[0] == true_topology
    assert rsa[ranked[0]] - rsa[ranked[1]] > 0.05


@pytest.mark.parametrize("topology_a, topology_b", [("cylinder", "mobius"), ("torus", "klein_bottle")])
def test_seam_pair_rsa_prefers_the_true_gluing(topology_a, topology_b):
    favours_a = seam_pair_rsa(mds_embedding_of(topology_a), BOARD_SIZE, topology_a, topology_b)
    favours_b = seam_pair_rsa(mds_embedding_of(topology_b), BOARD_SIZE, topology_a, topology_b)
    assert favours_a.num_differing_pairs == int(differing_geodesic_pair_mask(BOARD_SIZE, topology_a, topology_b).sum()) > 100
    assert favours_a.rho_difference_a_minus_b > 0 and favours_a.rho_with_geodesic_difference_a_minus_b > 0
    assert favours_b.rho_difference_a_minus_b < 0 and favours_b.rho_with_geodesic_difference_a_minus_b < 0


def test_representations_with_unseen_squares_are_rejected():
    points = mds_embedding_of("torus")
    points[3] = np.nan
    with pytest.raises(ValueError):
        rsa_model_selection_matrix(points, BOARD_SIZE)


# --------------------------------------------------------------------------- persistent homology

@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
@pytest.mark.parametrize("field", [2, 3])
def test_ground_truth_betti_numbers_match_board_euler_characteristic(topology, field):
    b0, b1, b2 = ground_truth_betti_numbers(topology, field)
    assert b0 - b1 + b2 == euler_characteristic(build_undirected_adjacency_matrix(topology, BOARD_SIZE))


def test_ground_truth_betti_table_distinguishes_klein_only_over_odd_fields():
    assert ground_truth_betti_numbers("klein_bottle", 2) == ground_truth_betti_numbers("torus", 2) == (1, 2, 1)
    assert ground_truth_betti_numbers("klein_bottle", 3) == (1, 1, 0)
    assert ground_truth_betti_numbers("cylinder", 3) == ground_truth_betti_numbers("mobius", 3)
    with pytest.raises(ValueError):
        ground_truth_betti_numbers("torus", 4)


def test_sampled_flat_torus_has_two_long_h1_bars_and_circle_has_one():
    rng = np.random.default_rng(0)
    angle_a, angle_b = rng.uniform(0, 2 * np.pi, 250), rng.uniform(0, 2 * np.pi, 250)
    torus = np.c_[np.cos(angle_a), np.sin(angle_a), np.cos(angle_b), np.sin(angle_b)]
    angles = rng.uniform(0, 2 * np.pi, 60)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    # With random sampling, noise bars reach ~0.7 x max H0 death, so a threshold of 1.0 is used here.
    torus_summary = persistent_homology_betti_summary(torus, maxdim=1, persistence_threshold_fraction=1.0)
    circle_summary = persistent_homology_betti_summary(circle, maxdim=1, persistence_threshold_fraction=1.0)
    for field in (2, 3):
        assert torus_summary.estimated_betti_numbers(field) == (2,)
        assert circle_summary.estimated_betti_numbers(field) == (1,)
    # The 0.25 placeholder counts sampling-noise loops on the same torus.
    assert persistent_homology_betti_summary(torus, maxdim=1, persistence_threshold_fraction=0.25).estimated_betti_numbers(2)[0] > 2


def test_grid_sampled_flat_torus_recovers_h1_and_h2():
    grid_angles = np.arange(10) * 2 * np.pi / 10
    angle_a, angle_b = (values.ravel() for values in np.meshgrid(grid_angles, grid_angles))
    torus = np.c_[np.cos(angle_a), np.sin(angle_a), np.cos(angle_b), np.sin(angle_b)]
    summary = persistent_homology_betti_summary(torus, maxdim=2, persistence_threshold_fraction=0.6)
    assert summary.estimated_betti_numbers(2) == summary.estimated_betti_numbers(3) == (2, 1)


def test_klein_bottle_mds_embedding_h1_differs_between_z2_and_z3():
    """64-node Klein MDS embedding: Z/2 sees b1 = 2, Z/3 sees b1 = 1, but only for thresholds ~0.42-0.56."""
    summary = persistent_homology_betti_summary(mds_embedding_of("klein_bottle"), persistence_threshold_fraction=0.5)
    assert summary.estimated_betti_numbers(2)[0] == 2
    assert summary.estimated_betti_numbers(3)[0] == 1


def test_64_node_mds_embeddings_recover_ground_truth_only_in_a_narrow_threshold_band():
    """All topologies x {Z/2, Z/3} x {H1, H2} match ground truth at 0.43 (valid band ~[0.42, 0.45]), not at 0.25."""
    matches_at = {}
    for fraction in (0.25, 0.43):
        matches_at[fraction] = all(
            persistent_homology_betti_summary(mds_embedding_of(topology), persistence_threshold_fraction=fraction)
            .estimated_betti_numbers(field)
            == ground_truth_betti_numbers(topology, field)[1:]
            for topology in SUPPORTED_TOPOLOGIES
            for field in (2, 3)
        )
    assert matches_at[0.43] and not matches_at[0.25]


def test_graph_metric_rips_counts_unit_squares_at_low_threshold():
    """Rips on the 8x8 flat-grid geodesic metric: every unit square is an H1 bar of persistence = max H0 death."""
    distances = compute_geodesic_distance_matrix("flat_grid", BOARD_SIZE)
    low = persistent_homology_betti_summary_from_distance_matrix(distances, maxdim=1, persistence_threshold_fraction=0.25)
    high = persistent_homology_betti_summary_from_distance_matrix(distances, maxdim=1, persistence_threshold_fraction=1.5)
    assert low.estimated_betti_numbers(2) == ((BOARD_SIZE - 1) ** 2,)
    assert high.estimated_betti_numbers(2) == (0,)
    assert json.dumps(low.to_dict())  # JSON-serializable (infinite H0 death -> null)


# --------------------------------------------------------------------------- end-to-end script

def test_smoke_test_script_runs_end_to_end(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"),
         "--config", str(REPO_ROOT / "configs" / "board_walk_experiment_SMOKE.yaml"), "--smoke-test",
         "--topology", "klein_bottle", "--results-root", str(tmp_path)],
        capture_output=True, text=True, timeout=120, cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr
    run_directories = list(tmp_path.glob("*_SMOKE_TEST*/klein_bottle_seed0"))
    assert len(run_directories) == 1
    run_directory = run_directories[0]
    summary = json.loads((run_directory / "run_summary.json").read_text())
    assert summary["smoke_test"] and "git_commit" in summary and isinstance(summary["git_dirty"], bool)
    geometry = [json.loads(line) for line in (run_directory / "geometry_metrics.jsonl").read_text().splitlines()]
    assert [record["step"] for record in geometry] == summary["checkpoint_steps"]
    final_sites = geometry[-1]["by_site"]
    assert set(final_sites) == set(board_residual_stream_site_names(summary["architecture"]["n_layers"]))
    assert all("persistent_homology" in site for site in final_sites.values())
    assert set(final_sites[EMBEDDING_SITE_NAME]["rsa_model_selection"]) == set(SUPPORTED_TOPOLOGIES)
    assert len((run_directory / "evaluation_records.jsonl").read_text().splitlines()) == len(summary["checkpoint_steps"])
    assert all((run_directory / "checkpoints" / f"step_{step:06d}.pt").exists() for step in summary["checkpoint_steps"])


def test_script_refuses_full_run_of_unregistered_config(tmp_path):
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"),
         "--config", str(REPO_ROOT / "configs" / "board_walk_experiment_DRAFT.yaml"), "--results-root", str(tmp_path)],
        capture_output=True, text=True, timeout=120, cwd=REPO_ROOT,
    )
    assert completed.returncode != 0 and "not pre-registered" in completed.stderr
    assert not any(tmp_path.iterdir())
