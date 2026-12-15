"""Distance-supervised board experiment (configs/board_distance_supervision_8x8.yaml): edge lengths, weighted
distances, pair classes, vocabulary and query sequences, the query loss, the paired initialisation, the identity of
the walk data with pre-registration 07, and the files a run saves."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.data.board_edge_lengths_and_distance_queries import (
    ARM_CHOICES,
    CURVED_PROFILE_BY_TOPOLOGY,
    PAIR_CLASS_NAMES,
    UNTWISTED_TWIN_TOPOLOGY,
    DistanceQuerySampler,
    build_board_distance_supervision,
    build_board_distance_vocabulary,
    build_board_edge_lengths,
    build_edge_length_matrix,
    classify_edge_orientations,
    compute_weighted_shortest_path_distances,
    derive_distance_supervision_seeds,
    distance_to_bin,
    remove_edges_from_length_matrix,
    unnormalised_edge_lengths,
)
from src.data.board_topologies import (
    SUPPORTED_TOPOLOGIES,
    build_undirected_adjacency_matrix,
    compute_geodesic_distance_matrix,
    list_seam_crossing_edges,
    list_undirected_edges,
)
from src.data.generate_board_random_walks import build_board_vocabulary, invert_square_labels
from src.models.build_board_walk_transformer import (
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
    build_board_walk_transformer_with_appended_tokens,
)
from src.training.board_distance_query_training import (
    compute_distance_query_loss,
    distance_query_target_mask,
    predict_distance_bins_for_all_ordered_pairs,
    summarize_distance_predictions_by_pair_class,
)
from src.training.train_board_walk_transformer import (
    BoardWalkTrainingConfig,
    attach_distance_supervision_to_board_walk_datasets,
    build_board_walk_datasets,
    derive_run_seeds,
    derive_sparse_observation_seeds,
    train_board_walk_transformer,
)
from src.utils.board_distance_supervision_run_grid import all_boards, list_distance_supervision_runs

REPO_ROOT = Path(__file__).resolve().parents[1]
DISTANCE_CONFIG_PATH = REPO_ROOT / "configs" / "board_distance_supervision_8x8.yaml"
MAP_FORCING_CONFIG_PATH = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"
BOARDS = [(topology, "uniform") for topology in SUPPORTED_TOPOLOGIES] + [(topology, "curved") for topology in CURVED_PROFILE_BY_TOPOLOGY]
SEEDS = (0, 1, 2)
N = 8


@functools.lru_cache(maxsize=None)
def walk_datasets(topology: str, seed: int):
    """Pre-registration 07's data settings with few walks (held-out edges and labels do not depend on the walk count)."""
    return build_board_walk_datasets(topology, N, 300, 32, 8, 2, 40, seed=seed, sequence_format="sparse_observation",
                                     observation_probability=0.5)


@functools.lru_cache(maxsize=None)
def supervision_for(topology: str, metric: str, arm: str, seed: int):
    datasets = walk_datasets(topology, seed)
    held_out = [tuple(edge) for edge in datasets.metadata["held_out_undirected_edges"]]
    return build_board_distance_supervision(topology, N, metric, arm, held_out, datasets.square_labels, 66, seed)


def load_run_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_board_walk_experiment", REPO_ROOT / "scripts" / "run_board_walk_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- edge lengths

def test_unnormalised_profiles_are_the_specified_formulas():
    v, h = unnormalised_edge_lengths("uniform", N)
    assert v == 1.0 and np.array_equal(h, np.ones(N))
    v, h = unnormalised_edge_lengths("sphere_band", N)
    latitudes_degrees = np.array([-59.0625, -42.1875, -25.3125, -8.4375, 8.4375, 25.3125, 42.1875, 59.0625])
    assert v == pytest.approx(math.radians(16.875)) and v == pytest.approx(0.29452, abs=1e-5)
    assert np.allclose(h, np.cos(np.radians(latitudes_degrees)) * 2 * math.pi / 8, rtol=0, atol=1e-14)
    v, h = unnormalised_edge_lengths("doughnut", N)
    tube_angles = np.radians((np.arange(8) + 0.5) * 45.0)
    assert v == pytest.approx(2 * math.pi * 1.0 / 8)
    assert np.allclose(h, 2 * math.pi * (2.0 + 1.0 * np.cos(tube_angles)) / 8, rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        unnormalised_edge_lengths("saddle", N)


@pytest.mark.parametrize("topology,metric", BOARDS)
def test_mean_edge_length_is_one_and_lengths_are_symmetric_under_the_row_flip(topology, metric):
    lengths = build_board_edge_lengths(topology, N, metric)
    edges = list_undirected_edges(topology, N)
    matrix = lengths.edge_length_matrix
    assert np.mean([matrix[u, v] for u, v in edges]) == pytest.approx(1.0, abs=1e-12)
    assert lengths.mean_edge_length() == pytest.approx(1.0, abs=1e-12)
    assert np.array_equal(lengths.horizontal_edge_length_by_row, lengths.horizontal_edge_length_by_row[::-1])
    # the matrix has finite off-diagonal entries exactly on the board's edges: same connections as the uniform board
    assert np.array_equal(np.isfinite(matrix) & ~np.eye(N * N, dtype=bool), build_undirected_adjacency_matrix(topology, N))
    assert np.array_equal(matrix, matrix.T)
    orientations = classify_edge_orientations(topology, N)
    for u, v in edges:
        if orientations[(u, v)] == "vertical":
            assert matrix[u, v] == lengths.vertical_edge_length
        else:  # a horizontal edge has its row's length; across a flipped seam both rows give the same value
            assert matrix[u, v] == lengths.horizontal_edge_length_by_row[u // N] == lengths.horizontal_edge_length_by_row[v // N]
    # one constant rescales the whole board
    assert lengths.vertical_edge_length == pytest.approx(lengths.unnormalised_vertical_edge_length * lengths.normalisation_constant)
    assert np.allclose(lengths.horizontal_edge_length_by_row,
                       lengths.unnormalised_horizontal_edge_length_by_row * lengths.normalisation_constant)
    if metric == "uniform":
        assert lengths.profile == "uniform" and lengths.vertical_edge_length == 1.0
        assert np.array_equal(lengths.horizontal_edge_length_by_row, np.ones(N))
    else:
        assert lengths.profile == CURVED_PROFILE_BY_TOPOLOGY[topology]
        assert len(set(np.round(lengths.horizontal_edge_length_by_row, 9))) == N // 2  # four distinct row lengths


def test_flat_grid_has_no_curved_form_and_flipped_seam_edges_join_rows_of_equal_length():
    with pytest.raises(ValueError, match="no curved form"):
        build_board_edge_lengths("flat_grid", N, "curved")
    with pytest.raises(ValueError, match="metric"):
        build_board_edge_lengths("torus", N, "hyperbolic")
    orientations = classify_edge_orientations("mobius", N)
    flipped = [(u, v) for (u, v) in list_seam_crossing_edges("mobius", N) if u // N != v // N]
    assert len(flipped) == N and all(orientations[edge] == "horizontal" and edge[0] // N == N - 1 - edge[1] // N for edge in flipped)
    with pytest.raises(ValueError, match="symmetric"):  # an asymmetric profile cannot be put on a flipped seam
        build_edge_length_matrix("mobius", N, 1.0, np.arange(1.0, N + 1.0))


# --------------------------------------------------------------------------- distances

@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_uniform_weighted_distances_equal_the_existing_geodesic_distances(topology):
    lengths = build_board_edge_lengths(topology, N, "uniform")
    distances = compute_weighted_shortest_path_distances(lengths.edge_length_matrix)
    assert np.array_equal(distances, compute_geodesic_distance_matrix(topology, N).astype(float))


@pytest.mark.parametrize("topology,metric", BOARDS)
def test_weighted_distances_are_a_metric_and_match_floyd_warshall(topology, metric):
    matrix = build_board_edge_lengths(topology, N, metric).edge_length_matrix
    distances = compute_weighted_shortest_path_distances(matrix)
    reference = matrix.copy()
    for k in range(N * N):
        reference = np.minimum(reference, reference[:, [k]] + reference[[k], :])
    assert np.allclose(distances, reference, rtol=0, atol=1e-12)
    assert np.array_equal(distances, distances.T) and np.all(np.diag(distances) == 0) and np.all(np.isfinite(distances))


@pytest.mark.parametrize("topology,metric", BOARDS)
def test_twin_distance_matrices(topology, metric):
    supervision = supervision_for(topology, metric, "leak_free", 0)
    twin = supervision.untwisted_twin_distances
    if topology not in UNTWISTED_TWIN_TOPOLOGY:
        assert twin is None and supervision.metadata["d_twin"] is None and supervision.metadata["untwisted_twin_topology"] is None
        return
    twin_topology = UNTWISTED_TWIN_TOPOLOGY[topology]
    assert supervision.metadata["untwisted_twin_topology"] == twin_topology == {"mobius": "cylinder", "klein_bottle": "torus"}[topology]
    # the same metric on the untwisted connectivity = the untwisted board's own distances (same normalisation constant)
    own = compute_weighted_shortest_path_distances(build_board_edge_lengths(twin_topology, N, metric).edge_length_matrix)
    assert np.allclose(twin, own, rtol=0, atol=1e-12)
    if metric == "uniform":
        assert np.array_equal(twin, compute_geodesic_distance_matrix(twin_topology, N).astype(float))
    assert not np.allclose(twin, supervision.true_distances)  # the twist changes some distances
    assert np.array_equal(np.asarray(supervision.metadata["d_twin"]), twin)


@pytest.mark.parametrize("topology,metric", BOARDS)
def test_no_distance_lies_on_a_bin_boundary_and_none_is_clipped(topology, metric):
    """So the tie rule of round() is immaterial, and 32 bins of width 0.5 cover every distance."""
    off_diagonal = ~np.eye(N * N, dtype=bool)
    for seed in SEEDS:
        supervision = supervision_for(topology, metric, "leak_free", seed)
        matrices = [supervision.true_distances, supervision.training_graph_distances]
        matrices += [] if supervision.untwisted_twin_distances is None else [supervision.untwisted_twin_distances]
        for distances in matrices:
            fractional = np.mod(distances[off_diagonal] / 0.5, 1.0)
            assert np.all(np.abs(fractional - 0.5) > 1e-6)
            assert distances.max() / 0.5 < 31
        assert supervision.metadata["num_ordered_pairs_clipped_to_last_bin"] == 0
    assert list(distance_to_bin(np.array([0.0, 0.24, 0.26, 1.0, 15.4, 15.6, 99.0]))) == [0, 0, 1, 2, 31, 31, 31]
    assert list(distance_to_bin(np.array([0.25, 0.75, 1.25]))) == [1, 2, 3]  # exact halves round up


# --------------------------------------------------------------------------- pre-registration 14 design-time tables

def test_normalised_edge_lengths_reproduce_preregistration_14_section_2_2():
    expected = {  # board: (edges, vertical edges, scale factor, v, h_0, h_1, h_2, h_3)
        "cylinder": (120, 56, 2.140752, 0.6305, 0.8644, 1.2458, 1.5199, 1.6631),
        "mobius": (120, 56, 2.140752, 0.6305, 0.8644, 1.2458, 1.5199, 1.6631),
        "torus": (128, 64, 0.848826, 0.6667, 1.9493, 1.5885, 1.0782, 0.7174),
        "klein_bottle": (128, 64, 0.848826, 0.6667, 1.9493, 1.5885, 1.0782, 0.7174),
    }
    for topology, (num_edges, num_vertical, scale, v, *h) in expected.items():
        lengths = build_board_edge_lengths(topology, N, "curved")
        orientations = classify_edge_orientations(topology, N)
        assert len(orientations) == num_edges and sum(o == "vertical" for o in orientations.values()) == num_vertical
        assert lengths.normalisation_constant == pytest.approx(scale, abs=5e-7)
        assert lengths.vertical_edge_length == pytest.approx(v, abs=5e-5)
        assert np.allclose(lengths.horizontal_edge_length_by_row[:4], h, rtol=0, atol=5e-5)
        assert np.allclose(lengths.horizontal_edge_length_by_row[4:], h[::-1], rtol=0, atol=5e-5)
    for twisted, untwisted in UNTWISTED_TWIN_TOPOLOGY.items():  # the twisted and untwisted twins have the same lengths
        a, b = build_board_edge_lengths(twisted, N, "curved"), build_board_edge_lengths(untwisted, N, "curved")
        assert a.vertical_edge_length == pytest.approx(b.vertical_edge_length, rel=1e-13)
        assert np.allclose(a.horizontal_edge_length_by_row, b.horizontal_edge_length_by_row, rtol=1e-13, atol=0)


def test_pair_counts_reproduce_preregistration_14_section_2_8():
    expected = {  # board: (held_out_dependent pairs, of those with bin(d_true) = bin(d_train_graph), largest bin), seeds 0, 1, 2
        ("flat_grid", "uniform"): ((114, 124, 121), (0, 0, 0), 28),
        ("cylinder", "uniform"): ((104, 94, 69), (0, 0, 0), 22),
        ("mobius", "uniform"): ((175, 127, 197), (0, 0, 0), 16),
        ("torus", "uniform"): ((81, 65, 47), (0, 0, 0), 16),
        ("klein_bottle", "uniform"): ((105, 82, 70), (0, 0, 0), 14),
        ("cylinder", "curved"): ((569, 417, 415), (115, 124, 87), 17),
        ("mobius", "curved"): ((578, 445, 493), (132, 109, 120), 15),
        ("torus", "curved"): ((243, 435, 269), (30, 80, 39), 17),
        ("klein_bottle", "curved"): ((305, 538, 385), (60, 112, 82), 16),
    }
    held_out_lr_seam_edges = {"flat_grid": (0, 0, 0), "cylinder": (4, 4, 4), "mobius": (4, 4, 4), "torus": (2, 3, 2), "klein_bottle": (2, 3, 2)}
    for (topology, metric), (dependent, equal_bins, largest_bin) in expected.items():
        largest = 0
        for seed in SEEDS:
            supervision = supervision_for(topology, metric, "leak_free", seed)
            pairs = supervision.pair_classes.held_out_dependent
            true_bins = distance_to_bin(supervision.true_distances)
            train_bins = distance_to_bin(supervision.training_graph_distances)
            assert len(pairs) == dependent[seed], (topology, metric, seed)
            assert sum(true_bins[a, b] == train_bins[a, b] for a, b in pairs) == equal_bins[seed], (topology, metric, seed)
            largest = max(largest, int(true_bins.max()), int(train_bins.max()))
            kinds = [record["kind"] for record in supervision.metadata["held_out_edges"]]
            assert kinds.count("lr_seam") == held_out_lr_seam_edges[topology][seed]
            assert kinds.count("lr_seam") + kinds.count("tb_seam") == (0 if topology == "flat_grid" else 4)
        assert largest == largest_bin < 31, (topology, metric)


# --------------------------------------------------------------------------- pair classes

@pytest.mark.parametrize("topology,metric", BOARDS)
def test_pair_classes_partition_all_pairs_and_the_leak_free_arm_trains_no_held_out_dependent_distance(topology, metric):
    for seed in SEEDS:
        leak_free = supervision_for(topology, metric, "leak_free", seed)
        all_pairs = supervision_for(topology, metric, "all_pairs", seed)
        classes = leak_free.pair_classes
        every_pair = {(a, b) for a in range(N * N) for b in range(a + 1, N * N)}
        sets = {name: set(classes.pairs_of_class(name)) for name in PAIR_CLASS_NAMES}
        assert sum(len(s) for s in sets.values()) == len(every_pair) == 2016
        assert set.union(*sets.values()) == every_pair
        d_true, d_train = leak_free.true_distances, leak_free.training_graph_distances
        assert np.all(d_train >= d_true - 1e-12)

        # held_out_dependent = exactly the pairs whose distance changes when the held-out edges are removed
        changed = {(a, b) for a, b in every_pair if abs(d_true[a, b] - d_train[a, b]) > 1e-9}
        assert sets["held_out_dependent"] == changed and len(changed) > 0
        # ... and the gap is never a rounding artefact: every changed pair changes by far more than the tolerance
        assert min(d_train[a, b] - d_true[a, b] for a, b in changed) > 1e-3

        # NO pair trained in the leak-free arm has a true distance that differs from its training-graph distance
        trained = leak_free.trained_ordered_pairs
        assert trained.shape == (2 * len(sets["trained_ordinary"]), 2)
        assert np.max(np.abs(d_true[trained[:, 0], trained[:, 1]] - d_train[trained[:, 0], trained[:, 1]])) <= 1e-9
        assert {tuple(sorted(pair)) for pair in trained.tolist()} == sets["trained_ordinary"]

        # ordinary_held_out: 10% (rounded) of the non-dependent pairs, the same set in both arms, never a training query
        num_not_dependent = 2016 - len(changed)
        assert len(sets["ordinary_held_out"]) == int(math.floor(0.1 * num_not_dependent + 0.5))
        assert all_pairs.pair_classes.ordinary_held_out == classes.ordinary_held_out
        assert all_pairs.pair_classes.held_out_dependent == classes.held_out_dependent
        node_of_token = invert_square_labels(walk_datasets(topology, seed).square_labels)
        for supervision in (leak_free, all_pairs):
            queried = {tuple(sorted(pair)) for pair in node_of_token[supervision.trained_query_sequences[:, 1:3]].tolist()}
            assert not queried & sets["ordinary_held_out"]
            assert queried == {tuple(sorted(pair)) for pair in supervision.trained_ordered_pairs.tolist()}
        assert {tuple(sorted(pair)) for pair in all_pairs.trained_ordered_pairs.tolist()} == sets["trained_ordinary"] | changed
        assert leak_free.metadata["trained_pair_classes"] == ["trained_ordinary"]
        assert all_pairs.metadata["trained_pair_classes"] == ["trained_ordinary", "held_out_dependent"]


@pytest.mark.parametrize("topology,metric", BOARDS)
def test_held_out_dependent_sub_labels_say_which_kind_of_held_out_edge_the_distance_needs(topology, metric):
    supervision = supervision_for(topology, metric, "leak_free", 1)
    classes, matrix, d_true = supervision.pair_classes, supervision.edge_lengths.edge_length_matrix, supervision.true_distances
    held_out = [tuple(record["edge"]) for record in supervision.metadata["held_out_edges"]]
    seam = set(list_seam_crossing_edges(topology, N))
    assert len(held_out) == 8 and sum(edge in seam for edge in held_out) == (0 if topology == "flat_grid" else 4)
    kind_of = {tuple(record["edge"]): record["kind"] for record in supervision.metadata["held_out_edges"]}
    orientations = classify_edge_orientations(topology, N)
    for edge, kind in kind_of.items():  # lr_seam = a glued horizontal edge, tb_seam = a glued vertical edge
        assert kind == ("non_seam" if edge not in seam else "lr_seam" if orientations[edge] == "horizontal" else "tb_seam")
    if topology in ("cylinder", "mobius"):
        assert "tb_seam" not in kind_of.values()
    without_seam = compute_weighted_shortest_path_distances(remove_edges_from_length_matrix(matrix, [e for e in held_out if e in seam]))
    without_non_seam = compute_weighted_shortest_path_distances(remove_edges_from_length_matrix(matrix, [e for e in held_out if e not in seam]))
    assert set(classes.held_out_dependent_sub_label) == set(classes.held_out_dependent_seam_sub_label) == set(classes.held_out_dependent)
    for (a, b), label in classes.held_out_dependent_seam_sub_label.items():
        needs_seam = without_seam[a, b] > d_true[a, b] + 1e-9  # removing only the seam held-out edges lengthens it
        needs_non_seam = without_non_seam[a, b] > d_true[a, b] + 1e-9
        used = classes.held_out_edges_on_a_shortest_path[(a, b)]
        assert used and set(used) <= set(held_out)
        if label == "seam_only":
            assert needs_seam and not needs_non_seam and all(edge in seam for edge in used)
        elif label == "non_seam_only":
            assert needs_non_seam and not needs_seam and not any(edge in seam for edge in used)
        else:
            assert label == "seam_and_non_seam" and any(edge in seam for edge in used) and not all(edge in seam for edge in used)
        # the pre-registration's finer label: one kind of held-out edge on the shortest paths, or more than one kind
        kinds = {kind_of[edge] for edge in used}
        assert classes.held_out_dependent_sub_label[(a, b)] == (kinds.pop() if len(kinds) == 1 else "more_than_one_kind")
    details = supervision.metadata["held_out_dependent_pair_details"]
    assert [tuple(d["pair"]) for d in details] == classes.held_out_dependent
    assert all(d["sub_label"] == classes.held_out_dependent_sub_label[tuple(d["pair"])] for d in details)
    assert sum(supervision.metadata["num_held_out_dependent_pairs_by_sub_label"].values()) == len(classes.held_out_dependent)
    if topology == "flat_grid":
        assert set(classes.held_out_dependent_sub_label.values()) == {"non_seam"}
        assert set(classes.held_out_dependent_seam_sub_label.values()) == {"non_seam_only"}


def test_distance_seed_streams_are_new_and_do_not_disturb_the_existing_ones():
    for seed in SEEDS:
        existing = set(derive_run_seeds(seed).values()) | set(derive_sparse_observation_seeds(seed).values())
        children = np.random.SeedSequence(seed).spawn(15)
        existing |= {int(child.generate_state(1)[0]) for child in children[:12]}
        new = derive_distance_supervision_seeds(seed)
        assert set(new) == {"ordinary_held_out_pair_selection", "query_sampling", "appended_token_initialisation"}
        assert len(set(new.values())) == 3 and not set(new.values()) & existing
        assert list(new.values()) == [int(child.generate_state(1)[0]) for child in children[12:15]]
    first, second = DistanceQuerySampler(100, 32, 7), DistanceQuerySampler(100, 32, 7)
    batches = [first.next_batch_indices() for _ in range(3)]
    assert all(np.array_equal(batch, second.next_batch_indices()) for batch in batches)
    assert all(batch.shape == (32,) and batch.min() >= 0 and batch.max() < 100 for batch in batches)
    assert len(set(DistanceQuerySampler(5, 32, 0).next_batch_indices().tolist())) <= 5  # with replacement


# --------------------------------------------------------------------------- vocabulary and query sequences

def test_vocabulary_appends_dist_and_bin_tokens_after_the_unchanged_walk_vocabulary():
    walk = build_board_vocabulary(N)
    vocabulary = build_board_distance_vocabulary(N)
    assert vocabulary.walk_vocabulary == walk and walk.vocab_size == 69 and walk.bos_token_id == 68
    assert walk.direction_token_ids == {"up": 64, "down": 65, "left": 66, "right": 67}
    assert vocabulary.dist_token_id == 69 and vocabulary.distance_bin_token_ids == tuple(range(70, 102))
    assert vocabulary.vocab_size == 102 and vocabulary.num_bins == 32 and vocabulary.bin_width == 0.5
    assert vocabulary.padding_token_id == walk.bos_token_id

    plain = walk_datasets("mobius", 0)
    extended = attach_distance_supervision_to_board_walk_datasets(plain, "mobius", 0, "curved", "leak_free")
    assert extended.vocabulary.vocab_size == 102 and plain.vocabulary.vocab_size == 69  # the input object is not modified
    for field in ("board_size", "num_node_tokens", "direction_token_ids", "bos_token_id"):
        assert getattr(extended.vocabulary, field) == getattr(plain.vocabulary, field)
    assert extended.metadata["vocabulary"]["vocab_size"] == 102 and plain.metadata["vocabulary"]["vocab_size"] == 69
    assert "distance_supervision" not in plain.metadata and plain.distance_supervision is None
    for name in ("train_sequences", "validation_sequences", "test_sequences", "mid_path_test_sequences", "square_labels"):
        assert getattr(extended, name) is getattr(plain, name)  # the walk arrays are the same objects
        assert getattr(extended, name).max() < walk.vocab_size  # walks never contain a new token
    with pytest.raises(ValueError, match="already"):
        attach_distance_supervision_to_board_walk_datasets(extended, "mobius", 0, "curved", "leak_free")


@pytest.mark.parametrize("topology,metric", [("torus", "uniform"), ("klein_bottle", "curved")])
def test_query_sequences_are_dist_a_b_bin_right_padded_with_bos(topology, metric):
    supervision = supervision_for(topology, metric, "all_pairs", 2)
    labels = walk_datasets(topology, 2).square_labels
    sequences, pairs = supervision.all_query_sequences, supervision.all_ordered_pairs
    assert sequences.shape == (64 * 63, 66) and pairs.shape == (4032, 2) and np.all(pairs[:, 0] != pairs[:, 1])
    assert len({tuple(pair) for pair in pairs.tolist()}) == 4032
    assert np.all(sequences[:, 0] == 69) and np.all(sequences[:, 4:] == 68)
    assert np.array_equal(sequences[:, 1], labels[pairs[:, 0]]) and np.array_equal(sequences[:, 2], labels[pairs[:, 1]])
    true_bins = distance_to_bin(supervision.true_distances[pairs[:, 0], pairs[:, 1]])
    assert np.array_equal(sequences[:, 3], 70 + true_bins) and sequences[:, 3].min() >= 70 and sequences[:, 3].max() <= 101
    if metric == "uniform":
        assert np.all(true_bins % 2 == 0)  # integer distances with bin width 0.5
    else:
        assert np.any(true_bins % 2 == 1)
    trained = supervision.trained_query_sequences
    assert trained.shape[1] == 66 and trained.shape[0] == supervision.metadata["num_trained_ordered_pairs"]
    assert np.array_equal(trained[:, 3], 70 + distance_to_bin(
        supervision.true_distances[supervision.trained_ordered_pairs[:, 0], supervision.trained_ordered_pairs[:, 1]]))


# --------------------------------------------------------------------------- query loss

def test_query_loss_mask_selects_only_the_bin_position_of_query_rows():
    supervision = supervision_for("cylinder", "curved", "leak_free", 0)
    walks = torch.from_numpy(walk_datasets("cylinder", 0).train_sequences[:5])
    queries = torch.from_numpy(supervision.trained_query_sequences[:7])
    batch = torch.cat([walks, queries], dim=0)
    mask = distance_query_target_mask(batch, supervision.vocabulary.dist_token_id)
    assert mask.shape == (12, 65) and int(mask.sum()) == 7
    assert not mask[:5].any() and mask[5:, 2].all() and not mask[5:, :2].any() and not mask[5:, 3:].any()

    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(12, 65, 102, generator=generator, requires_grad=True)
    loss = compute_distance_query_loss(logits, batch, supervision.vocabulary.dist_token_id)
    expected = torch.nn.functional.cross_entropy(logits[5:, 2, :], queries[:, 3])
    assert loss.item() == pytest.approx(expected.item(), rel=1e-6)
    loss.backward()
    gradient_is_nonzero = logits.grad.abs().sum(dim=-1) > 0
    assert torch.equal(gradient_is_nonzero, mask)  # nothing but the bin prediction of a query is trained
    with pytest.raises(ValueError):
        compute_distance_query_loss(logits[:5], walks, supervision.vocabulary.dist_token_id)


# --------------------------------------------------------------------------- model initialisation

def test_extended_model_starts_from_the_walk_only_model_initial_weights():
    extended_architecture = BoardWalkTransformerArchitecture(vocab_size=102, n_ctx=66, n_layers=2, d_model=32, n_heads=2, d_mlp=64)
    walk_architecture = BoardWalkTransformerArchitecture(vocab_size=69, n_ctx=66, n_layers=2, d_model=32, n_heads=2, d_mlp=64)
    walk_only = build_board_walk_transformer_from_architecture(walk_architecture, seed=123).state_dict()
    extended = build_board_walk_transformer_with_appended_tokens(extended_architecture, 69, seed=123, appended_token_seed=9).state_dict()
    assert set(walk_only) == set(extended)
    for name, tensor in walk_only.items():
        if name == "embed.W_E":
            assert torch.equal(extended[name][:69], tensor) and extended[name].shape[0] == 102
        elif name == "unembed.W_U":
            assert torch.equal(extended[name][:, :69], tensor) and extended[name].shape[1] == 102
        elif name == "unembed.b_U":
            assert torch.equal(extended[name][:69], tensor)
        else:
            assert torch.equal(extended[name], tensor), name
    other = build_board_walk_transformer_with_appended_tokens(extended_architecture, 69, seed=123, appended_token_seed=10).state_dict()
    assert not torch.equal(other["embed.W_E"][69:], extended["embed.W_E"][69:]) and extended["embed.W_E"][69:].abs().sum() > 0
    assert torch.equal(other["embed.W_E"][:69], extended["embed.W_E"][:69])
    # walk-only logits of walk tokens are identical at initialisation (the new embedding rows are not in any walk)
    tokens = torch.from_numpy(walk_datasets("torus", 0).train_sequences[:4, :-1])
    walk_model = build_board_walk_transformer_from_architecture(walk_architecture, seed=123)
    extended_model = build_board_walk_transformer_with_appended_tokens(extended_architecture, 69, seed=123, appended_token_seed=9)
    assert torch.allclose(walk_model(tokens), extended_model(tokens)[..., :69], atol=1e-6)
    with pytest.raises(ValueError):
        build_board_walk_transformer_with_appended_tokens(extended_architecture, 102, seed=1, appended_token_seed=2)


# --------------------------------------------------------------------------- walk data identical to pre-registration 07

def test_distance_config_keeps_every_walk_setting_of_preregistration_07():
    distance, map_forcing = yaml.safe_load(DISTANCE_CONFIG_PATH.read_text()), yaml.safe_load(MAP_FORCING_CONFIG_PATH.read_text())
    for section in ("data", "model", "training", "geometry"):
        assert distance[section] == map_forcing[section], section
    assert distance["distance_supervision"]["paired_walk_only_experiment"] == map_forcing["experiment_name"]
    assert distance["preregistered"] is True and "FROZEN 2026-12-02" in distance["preregistration_status"]  # tag prereg-14-frozen
    assert "distance_supervision" not in map_forcing
    runs = list_distance_supervision_runs(distance)
    assert len(runs) == 54 and len({run["run_name"] for run in runs}) == 54
    assert len(list_distance_supervision_runs(distance, 1)) == 30 and len(list_distance_supervision_runs(distance, 2)) == 24
    assert {run["metric"] for run in list_distance_supervision_runs(distance, 1)} == {"uniform"}
    assert {run["metric"] for run in list_distance_supervision_runs(distance, 2)} == {"curved"}
    assert sorted(all_boards(distance)) == sorted(BOARDS) and {run["arm"] for run in runs} == set(ARM_CHOICES)
    assert {run["seed"] for run in runs} == {0, 1, 2}
    assert runs[0]["run_name"] == "flat_grid__uniform__leak_free__seed0"


def _dataset_arguments(config: dict, topology: str, seed: int) -> dict:
    """The arguments scripts/run_board_walk_experiment.py passes to build_board_walk_datasets for this config."""
    data = config["data"]
    return dict(
        topology=topology, board_size=int(data["board_size"]), num_train_walks=int(data["num_train_walks"]),
        walk_length_in_moves=int(data["walk_length_in_moves"]), num_held_out_edges=int(data["num_held_out_edges"]),
        num_test_walks_per_held_out_directed_edge=int(data["num_test_walks_per_held_out_directed_edge"]),
        num_validation_walks=int(data["num_validation_walks"]), seed=seed, seam_edge_fraction=float(data["seam_edge_fraction"]),
        sequence_format=data["sequence_format"], observation_probability=float(data["observation_probability"]),
        mid_path_num_moves_after_held_out_move=int(data["mid_path_num_moves_after_held_out_move"]),
    )


@pytest.mark.parametrize("topology,metric,seed", [("mobius", "curved", 0), ("torus", "uniform", 2)])
def test_full_size_walk_data_of_a_distance_run_is_identical_to_the_preregistration_07_run(topology, metric, seed):
    """The full 200,000 training walks, validation walks and both held-out tests, sequence for sequence."""
    distance_config, map_forcing_config = yaml.safe_load(DISTANCE_CONFIG_PATH.read_text()), yaml.safe_load(MAP_FORCING_CONFIG_PATH.read_text())
    map_forcing = build_board_walk_datasets(**_dataset_arguments(map_forcing_config, topology, seed))
    distance = attach_distance_supervision_to_board_walk_datasets(
        build_board_walk_datasets(**_dataset_arguments(distance_config, topology, seed)), topology, seed, metric, "leak_free")
    assert map_forcing.train_sequences.shape == (200000, 66)
    for name in ("train_sequences", "validation_sequences", "validation_current_square_tokens", "test_sequences",
                 "test_target_directed_edges", "test_target_is_seam_crossing", "mid_path_test_sequences",
                 "mid_path_test_target_directed_edges", "mid_path_test_target_is_seam_crossing", "square_labels"):
        assert np.array_equal(getattr(distance, name), getattr(map_forcing, name)), name
    walk_metadata = {key: value for key, value in distance.metadata.items() if key not in ("distance_supervision", "vocabulary")}
    assert walk_metadata == {key: value for key, value in map_forcing.metadata.items() if key != "vocabulary"}
    assert distance.sequence_format == map_forcing.sequence_format == "sparse_observation"

    saved_path = REPO_ROOT / "results" / "board_map_forcing_8x8" / f"{topology}_seed{seed}" / "dataset_metadata.json"
    if saved_path.exists():  # the pre-registration 07 run's own record of its data
        saved = json.loads(saved_path.read_text())
        assert json.loads(json.dumps(walk_metadata)) == {key: value for key, value in saved.items() if key != "vocabulary"}
        held_out = [record["edge"] for record in distance.metadata["distance_supervision"]["held_out_edges"]]
        assert held_out == saved["held_out_undirected_edges"]


@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_held_out_edges_and_labels_match_the_saved_preregistration_07_runs(topology):
    for seed in SEEDS:
        saved_path = REPO_ROOT / "results" / "board_map_forcing_8x8" / f"{topology}_seed{seed}" / "dataset_metadata.json"
        if not saved_path.exists():
            pytest.skip("the pre-registration 07 results are not in this checkout")
        saved = json.loads(saved_path.read_text())
        datasets = walk_datasets(topology, seed)
        assert datasets.metadata["held_out_undirected_edges"] == saved["held_out_undirected_edges"]
        assert datasets.square_labels.tolist() == saved["square_labels"]
        supervision = supervision_for(topology, "uniform", "leak_free", seed)
        assert [record["edge"] for record in supervision.metadata["held_out_edges"]] == saved["held_out_undirected_edges"]


def _train_and_record_batches(datasets, vocab_size: int, tmp_path: Path, num_steps: int = 6):
    architecture = BoardWalkTransformerArchitecture(vocab_size=vocab_size, n_ctx=datasets.train_sequences.shape[1],
                                                    n_layers=1, d_model=16, n_heads=2, d_mlp=32)
    model = build_board_walk_transformer_from_architecture(architecture, seed=0)
    batches = []
    handle = model.register_forward_pre_hook(lambda _module, arguments: batches.append(arguments[0].clone()) if model.training else None)
    config = BoardWalkTrainingConfig(num_steps=num_steps, batch_size=16, warmup_steps=2, log_spaced_checkpoint_steps=(0,),
                                     linear_checkpoint_interval=0, training_log_interval=1, batch_order_seed=derive_run_seeds(0)["batch_order"])
    result = train_board_walk_transformer(model, architecture, datasets, config, tmp_path)
    handle.remove()
    return batches, result


def test_every_step_trains_on_the_same_walk_batch_as_the_walk_only_run_plus_32_queries(tmp_path):
    plain = walk_datasets("klein_bottle", 0)
    extended = attach_distance_supervision_to_board_walk_datasets(plain, "klein_bottle", 0, "curved", "leak_free")
    plain_batches, plain_result = _train_and_record_batches(plain, 69, tmp_path / "plain")
    distance_batches, distance_result = _train_and_record_batches(extended, 102, tmp_path / "distance")
    assert len(plain_batches) == len(distance_batches) == 6
    supervision = extended.distance_supervision
    trained_rows = {tuple(row) for row in supervision.trained_query_sequences[:, :4].tolist()}
    sampler = DistanceQuerySampler(supervision.trained_query_sequences.shape[0], 32, supervision.seeds["query_sampling"])
    for plain_batch, distance_batch in zip(plain_batches, distance_batches):
        assert plain_batch.shape == (16, 65) and distance_batch.shape == (16 + 32, 65)
        assert torch.equal(distance_batch[:16], plain_batch)  # same walks, same order, same observation masks
        queries = distance_batch[16:]
        assert torch.all(queries[:, 0] == 69) and {tuple(row) for row in queries[:, :4].tolist()} <= trained_rows
        expected = supervision.trained_query_sequences[sampler.next_batch_indices()][:, :-1]
        assert np.array_equal(queries.numpy(), expected)  # the query stream is its own seeded stream
    # loss = walk loss + 1.0 * query loss; the walk-only log has no distance keys
    for record in distance_result.training_log_records:
        assert record["batch_total_loss"] == pytest.approx(record["batch_destination_node_loss"] + record["batch_distance_query_loss"], rel=1e-5)
    assert all("batch_distance_query_loss" not in record for record in plain_result.training_log_records)
    assert set(plain_result.first_step_losses) == {"destination_node_loss", "all_token_loss"}
    assert all("distance_by_pair_class" not in record for record in plain_result.evaluation_records)
    assert not (tmp_path / "plain" / "distance_predictions").exists()
    # identical first walk loss is not expected (different vocabulary size), but the walk loss is computed on the walk rows only
    assert distance_result.first_step_losses["total_loss"] == pytest.approx(
        distance_result.first_step_losses["destination_node_loss"] + distance_result.first_step_losses["distance_query_loss"], rel=1e-5)


# --------------------------------------------------------------------------- evaluation and saved files

def test_distance_evaluation_scores_every_ordered_pair_by_class():
    supervision = supervision_for("mobius", "curved", "leak_free", 0)
    architecture = BoardWalkTransformerArchitecture(vocab_size=102, n_ctx=66, n_layers=1, d_model=16, n_heads=2, d_mlp=32)
    model = build_board_walk_transformer_from_architecture(architecture, seed=0)
    arrays = predict_distance_bins_for_all_ordered_pairs(model, supervision, batch_size=1000)
    off_diagonal = ~np.eye(64, dtype=bool)
    assert arrays["predicted_bin"].shape == (64, 64) and arrays["bin_logits"].shape == (64, 64, 32)
    assert np.all(np.diag(arrays["predicted_bin"]) == -1) and arrays["predicted_bin"][off_diagonal].min() >= 0
    assert arrays["predicted_bin"][off_diagonal].max() <= 31
    assert np.array_equal(arrays["predicted_bin"][off_diagonal], arrays["bin_logits"].argmax(axis=-1)[off_diagonal])
    token = arrays["unrestricted_argmax_token_id"]
    assert np.array_equal(arrays["unrestricted_argmax_is_bin_token"][off_diagonal], (token[off_diagonal] >= 70) & (token[off_diagonal] <= 101))
    # row A / column B: the prediction for (A, B) comes from the query [DIST, label(A), label(B)]
    labels = walk_datasets("mobius", 0).square_labels
    a, b = 5, 40
    logits = model(torch.tensor([[69, int(labels[a]), int(labels[b])]]))[0, 2]
    assert int(logits[70:102].argmax()) == arrays["predicted_bin"][a, b]
    assert np.allclose(logits[70:102].detach().numpy(), arrays["bin_logits"][a, b], atol=1e-5)

    summary = summarize_distance_predictions_by_pair_class(arrays, supervision)
    sub_classes = {f"held_out_dependent__{label}" for label in ("lr_seam", "tb_seam", "non_seam", "more_than_one_kind")}
    assert set(summary) == set(PAIR_CLASS_NAMES) | {"all_pairs"} | sub_classes
    assert summary["held_out_dependent__tb_seam"]["num_pairs"] == 0 and summary["held_out_dependent__tb_seam"]["exact_bin_accuracy"] is None
    counts = supervision.metadata["num_unordered_pairs_by_class"]
    assert all(summary[name]["num_pairs"] == 2 * counts[name] for name in PAIR_CLASS_NAMES) and summary["all_pairs"]["num_pairs"] == 4032
    assert sum(summary[name]["num_pairs"] for name in sub_classes) == summary["held_out_dependent"]["num_pairs"]
    # a perfect predictor: exact everywhere, zero bin error, and only the quantisation error against the unbinned distance
    perfect = dict(arrays, predicted_bin=np.where(off_diagonal, supervision.true_distance_bins(), -1))
    perfect_summary = summarize_distance_predictions_by_pair_class(perfect, supervision)
    for name in PAIR_CLASS_NAMES:
        assert perfect_summary[name]["exact_bin_accuracy"] == 1.0 and perfect_summary[name]["mean_absolute_error_edge_units"] == 0.0
        assert 0.0 < perfect_summary[name]["mean_absolute_error_to_unbinned_distance"] <= 0.25
    shifted = dict(arrays, predicted_bin=np.where(off_diagonal, supervision.true_distance_bins() + 2, -1))
    shifted_summary = summarize_distance_predictions_by_pair_class(shifted, supervision)["ordinary_held_out"]
    assert shifted_summary["exact_bin_accuracy"] == 0.0 and shifted_summary["mean_absolute_error_edge_units"] == 1.0  # 2 bins = 1 edge


@pytest.mark.parametrize("topology,metric,arm", [("torus", "uniform", "all_pairs"), ("mobius", "curved", "leak_free")])
def test_smoke_run_saves_everything_a_distance_run_must_save(tmp_path, topology, metric, arm):
    run_script = load_run_script()
    summary = run_script.main(["--config", str(DISTANCE_CONFIG_PATH), "--smoke-test", "--topology", topology, "--metric", metric,
                               "--arm", arm, "--results-root", str(tmp_path)])
    run_directory = tmp_path / "board_distance_supervision_8x8_SMOKE_TEST" / f"{topology}__{metric}__{arm}__seed0"
    assert run_directory.is_dir() and summary["run_name"] == run_directory.name
    assert (summary["topology"], summary["metric"], summary["arm"], summary["seed"]) == (topology, metric, arm, 0)
    assert summary["architecture"]["vocab_size"] == 102 and summary["files"]["distance_predictions"] == "distance_predictions/"
    assert summary["preregistered"] is True and summary["smoke_test"] is True  # frozen config; a smoke run is never a result

    # everything a pre-registration 07 run saves
    for name in ("run_summary.json", "dataset_metadata.json", "evaluation_records.jsonl", "geometry_metrics.jsonl", "training_log.jsonl"):
        assert (run_directory / name).stat().st_size > 0
    steps = summary["checkpoint_steps"]
    for folder, suffix in (("checkpoints", "pt"), ("node_representations", "npz"), ("distance_predictions", "npz")):
        assert sorted(path.name for path in (run_directory / folder).iterdir()) == [f"step_{step:06d}.{suffix}" for step in steps]
    representations = np.load(run_directory / "node_representations" / f"step_{steps[-1]:06d}.npz")
    assert "site::blocks.0.hook_resid_pre" in representations.files and representations["site::blocks.0.hook_resid_pre"].shape[0] == 64

    # dataset metadata: the walk fields plus the distance-supervision entry
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    assert {"held_out_undirected_edges", "square_labels", "sparse_observation", "train_walk_seed"} <= set(metadata)
    distance = metadata["distance_supervision"]
    assert {"metric", "profile", "edge_lengths", "arm", "pair_classes", "d_true", "d_train_graph", "d_twin", "bin_width",
            "num_bins", "seeds", "vocabulary", "held_out_dependent_pair_details", "held_out_edges"} <= set(distance)
    assert (distance["metric"], distance["arm"], distance["bin_width"], distance["num_bins"]) == (metric, arm, 0.5, 32)
    assert distance["profile"] == ("uniform" if metric == "uniform" else CURVED_PROFILE_BY_TOPOLOGY[topology])
    assert len(distance["edge_lengths"]["h_r"]) == 8 and distance["edge_lengths"]["v"] > 0
    assert set(distance["pair_classes"]) == set(PAIR_CLASS_NAMES)
    assert sum(len(pairs) for pairs in distance["pair_classes"].values()) == 2016
    for key in ("d_true", "d_train_graph"):
        assert np.asarray(distance[key]).shape == (64, 64)
    assert (distance["d_twin"] is None) == (topology not in UNTWISTED_TWIN_TOPOLOGY)
    if distance["d_twin"] is not None:
        assert np.asarray(distance["d_twin"]).shape == (64, 64)
    assert metadata["vocabulary"]["vocab_size"] == 102 and metadata["vocabulary"]["bos_token_id"] == 68

    # evaluation records: the pre-registration 07 keys plus the distance metrics; predictions at every checkpoint
    records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == steps
    for record in records:
        assert {"validation_destination_accuracy", "held_out_seam_edge_accuracy", "held_out_mid_path_edge_accuracy"} <= set(record)
        assert record["distance_predictions_path"] == f"distance_predictions/step_{record['step']:06d}.npz"
        by_class = record["distance_by_pair_class"]
        assert set(PAIR_CLASS_NAMES) | {"all_pairs"} <= set(by_class)
        for name in PAIR_CLASS_NAMES:
            assert {"num_pairs", "exact_bin_accuracy", "mean_absolute_error_edge_units"} <= set(by_class[name])
            assert by_class[name]["num_pairs"] == 2 * len(distance["pair_classes"][name])
        predictions = np.load(run_directory / record["distance_predictions_path"])
        assert set(predictions.files) == {"predicted_bin", "unrestricted_argmax_is_bin_token", "unrestricted_argmax_token_id", "bin_logits"}
        assert predictions["predicted_bin"].shape == (64, 64) and predictions["unrestricted_argmax_is_bin_token"].dtype == bool
        assert int((predictions["predicted_bin"] >= 0).sum()) == 4032
        true_bins = distance_to_bin(np.asarray(distance["d_true"]))
        mask = np.zeros((64, 64), dtype=bool)
        for a, b in distance["pair_classes"]["ordinary_held_out"]:
            mask[a, b] = mask[b, a] = True
        assert by_class["ordinary_held_out"]["exact_bin_accuracy"] == pytest.approx(
            float((predictions["predicted_bin"][mask] == true_bins[mask]).mean()))
    log = [json.loads(line) for line in (run_directory / "training_log.jsonl").read_text().splitlines()]
    assert all({"batch_destination_node_loss", "batch_distance_query_loss", "batch_total_loss"} <= set(record) for record in log)


def test_model_initialisation_registered_option_starts_from_the_walk_only_weights_and_the_alternative_is_fresh(tmp_path):
    run_script = load_run_script()
    config = yaml.safe_load(DISTANCE_CONFIG_PATH.read_text())
    # registered choice (pre-registration 14, section 2.5): shared parameters start at the walk-only model's values
    assert config["distance_supervision"]["model_initialisation"] == "walk_only_weights_plus_new_token_rows"
    config["distance_supervision"]["model_initialisation"] = "fresh_with_extended_vocabulary"
    alternative_config_path = tmp_path / "alternative.yaml"
    alternative_config_path.write_text(yaml.safe_dump(config))
    arguments = ["--smoke-test", "--topology", "torus", "--seed", "1"]
    walk = run_script.main(["--config", str(MAP_FORCING_CONFIG_PATH), *arguments, "--results-root", str(tmp_path / "walk")])
    paired = run_script.main(["--config", str(DISTANCE_CONFIG_PATH), *arguments, "--results-root", str(tmp_path / "paired")])
    fresh = run_script.main(["--config", str(alternative_config_path), *arguments, "--results-root", str(tmp_path / "fresh")])
    assert fresh["distance_supervision"]["model_initialisation"] == "fresh_with_extended_vocabulary"
    assert paired["distance_supervision"]["model_initialisation"] == "walk_only_weights_plus_new_token_rows"
    assert walk["run_seeds"] == fresh["run_seeds"] == paired["run_seeds"]

    def step_0_weights(root: Path) -> dict:
        return torch.load(next(root.glob("*/*/checkpoints/step_000000.pt")), weights_only=True)["model_state_dict"]

    walk_weights, fresh_weights, paired_weights = (step_0_weights(tmp_path / name) for name in ("walk", "fresh", "paired"))
    assert torch.equal(paired_weights["embed.W_E"][:69], walk_weights["embed.W_E"])
    assert torch.equal(paired_weights["blocks.0.attn.W_Q"], walk_weights["blocks.0.attn.W_Q"])
    assert torch.equal(paired_weights["pos_embed.W_pos"], walk_weights["pos_embed.W_pos"])
    assert torch.equal(paired_weights["unembed.W_U"][:, :69], walk_weights["unembed.W_U"])
    # alternative (not registered), fresh initialisation: the initial weights differ from the walk-only model's. The one
    # exception is the walk tokens' embedding rows: the embedding is the first tensor the initialiser draws, so the
    # same seed gives the same first 69 rows. Every later tensor differs.
    assert torch.equal(fresh_weights["embed.W_E"][:69], walk_weights["embed.W_E"])
    for name in ("pos_embed.W_pos", "blocks.0.attn.W_Q", "blocks.0.mlp.W_in", "blocks.1.attn.W_V", "blocks.1.mlp.W_out"):
        assert not torch.equal(fresh_weights[name], walk_weights[name]), name
    assert not torch.equal(fresh_weights["unembed.W_U"][:, :69], walk_weights["unembed.W_U"])
    # the fresh alternative is exactly the usual initialiser with the run's model_init seed on the 102-token vocabulary
    usual = build_board_walk_transformer_from_architecture(
        BoardWalkTransformerArchitecture(**fresh["architecture"]), seed=fresh["run_seeds"]["model_init"]).state_dict()
    assert all(torch.equal(usual[name], fresh_weights[name]) for name in usual)
    config["distance_supervision"]["model_initialisation"] = "random"
    alternative_config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit, match="model_initialisation"):
        run_script.main(["--config", str(alternative_config_path), *arguments, "--results-root", str(tmp_path / "bad")])


def test_run_script_rejects_boards_and_arms_outside_the_config_and_distance_options_on_walk_only_configs(tmp_path):
    run_script = load_run_script()
    base = ["--config", str(DISTANCE_CONFIG_PATH), "--smoke-test", "--results-root", str(tmp_path)]
    with pytest.raises(SystemExit, match="not in distance_supervision.stages"):
        run_script.main(base + ["--topology", "flat_grid", "--metric", "curved"])
    with pytest.raises(SystemExit, match="not in distance_supervision.arms"):
        run_script.main(base + ["--topology", "torus", "--arm", "walks_only"])
    with pytest.raises(SystemExit, match="distance_supervision section"):
        run_script.main(["--config", str(MAP_FORCING_CONFIG_PATH), "--smoke-test", "--results-root", str(tmp_path), "--metric", "curved"])
    # a draft copy of the config (preregistered: false) allows only smoke runs
    draft = yaml.safe_load(DISTANCE_CONFIG_PATH.read_text())
    draft["preregistered"] = False
    draft_config_path = tmp_path / "draft.yaml"
    draft_config_path.write_text(yaml.safe_dump(draft))
    with pytest.raises(SystemExit, match="not pre-registered"):
        run_script.main(["--config", str(draft_config_path), "--results-root", str(tmp_path), "--allow-dirty-tree"])


def test_walk_only_smoke_run_is_unaffected_and_shares_its_walk_data_with_the_distance_smoke_run(tmp_path):
    run_script = load_run_script()
    walk_summary = run_script.main(["--config", str(MAP_FORCING_CONFIG_PATH), "--smoke-test", "--topology", "klein_bottle",
                                    "--results-root", str(tmp_path)])
    distance_summary = run_script.main(["--config", str(DISTANCE_CONFIG_PATH), "--smoke-test", "--topology", "klein_bottle",
                                        "--metric", "curved", "--arm", "all_pairs", "--results-root", str(tmp_path)])
    walk_directory = tmp_path / "board_map_forcing_8x8_SMOKE_TEST" / "klein_bottle_seed0"
    distance_directory = tmp_path / "board_distance_supervision_8x8_SMOKE_TEST" / "klein_bottle__curved__all_pairs__seed0"
    assert not {"metric", "arm", "run_name", "distance_supervision"} & set(walk_summary)
    assert "distance_predictions" not in walk_summary["files"] and not (walk_directory / "distance_predictions").exists()
    assert walk_summary["architecture"]["vocab_size"] == 69 and distance_summary["architecture"]["vocab_size"] == 102
    assert walk_summary["run_seeds"] == distance_summary["run_seeds"]
    walk_metadata = json.loads((walk_directory / "dataset_metadata.json").read_text())
    distance_metadata = json.loads((distance_directory / "dataset_metadata.json").read_text())
    assert "distance_supervision" not in walk_metadata
    for key in walk_metadata:
        if key != "vocabulary":
            assert distance_metadata[key] == walk_metadata[key], key
    walk_records = [json.loads(line) for line in (walk_directory / "evaluation_records.jsonl").read_text().splitlines()]
    assert all("distance_by_pair_class" not in record for record in walk_records)
