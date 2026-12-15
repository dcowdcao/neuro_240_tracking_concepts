"""Tests for board random-walk generation and held-out-edge train/test splits."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.data.board_topologies import (
    SUPPORTED_TOPOLOGIES,
    build_board_move_table,
    build_undirected_adjacency_matrix,
    enumerate_square_faces,
    is_graph_connected,
    list_seam_crossing_edges,
    map_edges_to_faces,
)
from src.data.generate_board_random_walks import (
    assign_random_square_labels,
    build_board_vocabulary,
    build_train_and_heldout_edge_test_sets,
    compute_num_seam_edges_to_hold_out,
    decode_walk_transitions,
    generate_random_walk_sequences,
    held_out_edge_has_completing_face,
    held_out_edges_to_directed_edges,
    invert_square_labels,
    select_held_out_edges,
)

BOARD_SIZE = 8
WALK_LENGTH_IN_MOVES = 24
NUM_HELD_OUT_EDGES = 8
NUM_TEST_WALKS_PER_DIRECTED_EDGE = 6


def build_dataset(topology: str, seed: int = 0) -> dict:
    return build_train_and_heldout_edge_test_sets(
        topology=topology,
        board_size=BOARD_SIZE,
        num_train_walks=300,
        walk_length_in_moves=WALK_LENGTH_IN_MOVES,
        num_held_out_edges=NUM_HELD_OUT_EDGES,
        num_test_walks_per_held_out_directed_edge=NUM_TEST_WALKS_PER_DIRECTED_EDGE,
        seed=seed,
        seam_edge_fraction=0.5,
    )


@pytest.fixture(scope="module", params=SUPPORTED_TOPOLOGIES)
def dataset(request) -> dict:
    return build_dataset(request.param)


def held_out_directed_edges_of(dataset: dict) -> frozenset[tuple[int, int]]:
    return held_out_edges_to_directed_edges([tuple(edge) for edge in dataset["metadata"]["held_out_undirected_edges"]])


def test_vocabulary_layout():
    vocabulary = build_board_vocabulary(8)
    assert vocabulary.num_node_tokens == 64
    assert vocabulary.direction_token_ids == {"up": 64, "down": 65, "left": 66, "right": 67}
    assert vocabulary.bos_token_id == 68
    assert vocabulary.vocab_size == 69


def test_square_labels_are_a_seeded_permutation():
    labels = assign_random_square_labels(BOARD_SIZE, seed=3)
    assert np.array_equal(np.sort(labels), np.arange(BOARD_SIZE**2))
    assert not np.array_equal(labels, np.arange(BOARD_SIZE**2))
    assert np.array_equal(labels, assign_random_square_labels(BOARD_SIZE, seed=3))
    assert not np.array_equal(labels, assign_random_square_labels(BOARD_SIZE, seed=4))
    assert np.array_equal(invert_square_labels(labels)[labels], np.arange(BOARD_SIZE**2))


def test_dataset_shapes_and_square_labels(dataset):
    sequence_length = 2 * WALK_LENGTH_IN_MOVES + 2
    assert dataset["train_sequences"].shape == (300, sequence_length)
    num_test = 2 * NUM_HELD_OUT_EDGES * NUM_TEST_WALKS_PER_DIRECTED_EDGE
    assert dataset["test_sequences"].shape == (num_test, sequence_length)
    assert dataset["test_target_directed_edges"].shape == (num_test, 2)
    assert dataset["test_target_is_seam_crossing"].shape == (num_test,)
    assert np.array_equal(np.sort(dataset["square_labels"]), np.arange(BOARD_SIZE**2))


def test_sequences_start_with_bos_and_alternate_node_and_direction_tokens(dataset):
    vocabulary = build_board_vocabulary(BOARD_SIZE)
    for sequences in (dataset["train_sequences"], dataset["test_sequences"]):
        assert np.all(sequences[:, 0] == vocabulary.bos_token_id)
        node_tokens, direction_tokens = sequences[:, 1::2], sequences[:, 2::2]
        assert np.all((node_tokens >= 0) & (node_tokens < vocabulary.num_node_tokens))
        assert np.all(np.isin(direction_tokens, list(vocabulary.direction_token_ids.values())))


def test_every_transition_is_a_valid_move(dataset):
    topology = dataset["metadata"]["topology"]
    move_table = build_board_move_table(topology, BOARD_SIZE)
    for sequences in (dataset["train_sequences"], dataset["test_sequences"]):
        for sequence in sequences:
            for source, direction, destination in decode_walk_transitions(sequence, dataset["square_labels"]):
                assert move_table[(source, direction)] == destination


def test_no_held_out_edge_appears_in_training(dataset):
    held_out_directed_edges = held_out_directed_edges_of(dataset)
    assert len(held_out_directed_edges) == 2 * NUM_HELD_OUT_EDGES
    for sequence in dataset["train_sequences"]:
        for source, _direction, destination in decode_walk_transitions(sequence, dataset["square_labels"]):
            assert (source, destination) not in held_out_directed_edges


def test_test_walks_end_on_a_held_out_edge_and_avoid_them_before(dataset):
    held_out_directed_edges = held_out_directed_edges_of(dataset)
    for sequence, target in zip(dataset["test_sequences"], dataset["test_target_directed_edges"]):
        transitions = decode_walk_transitions(sequence, dataset["square_labels"])
        final_source, _final_direction, final_destination = transitions[-1]
        assert (final_source, final_destination) in held_out_directed_edges
        assert (final_source, final_destination) == tuple(target)
        for source, _direction, destination in transitions[:-1]:
            assert (source, destination) not in held_out_directed_edges


def test_every_held_out_directed_edge_is_tested_equally(dataset):
    targets = [tuple(edge) for edge in dataset["test_target_directed_edges"]]
    assert set(targets) == held_out_directed_edges_of(dataset)
    assert all(targets.count(edge) == NUM_TEST_WALKS_PER_DIRECTED_EDGE for edge in set(targets))
    seam_edges = set(list_seam_crossing_edges(dataset["metadata"]["topology"], BOARD_SIZE))
    expected_seam_flags = [tuple(sorted(edge)) in seam_edges for edge in targets]
    assert np.array_equal(dataset["test_target_is_seam_crossing"], expected_seam_flags)


def test_metadata_is_json_serializable_and_consistent(dataset):
    metadata = json.loads(json.dumps(dataset["metadata"]))
    assert metadata["board_size"] == BOARD_SIZE
    assert metadata["topology"] in SUPPORTED_TOPOLOGIES
    assert metadata["seed"] == 0
    assert metadata["square_labels"] == dataset["square_labels"].tolist()
    assert len(metadata["held_out_directed_edges"]) == 2 * NUM_HELD_OUT_EDGES
    move_table = build_board_move_table(metadata["topology"], BOARD_SIZE)
    for record in metadata["held_out_directed_edges"]:
        assert move_table[(record["source_node_index"], record["direction"])] == record["destination_node_index"]


@pytest.mark.parametrize("seam_edge_fraction", (0.0, 0.25, 0.5))
@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_held_out_edge_selection_constraints(topology, seam_edge_fraction):
    num_held_out_edges = 10
    held_out_edges = select_held_out_edges(topology, BOARD_SIZE, num_held_out_edges, seed=11, seam_edge_fraction=seam_edge_fraction)
    assert len(held_out_edges) == len(set(held_out_edges)) == num_held_out_edges
    assert all(u < v for u, v in held_out_edges)

    full_adjacency = build_undirected_adjacency_matrix(topology, BOARD_SIZE)
    assert all(full_adjacency[u, v] for u, v in held_out_edges)
    remaining_adjacency = full_adjacency.copy()
    for u, v in held_out_edges:
        remaining_adjacency[u, v] = remaining_adjacency[v, u] = False
    assert is_graph_connected(remaining_adjacency)

    seam_edges = set(list_seam_crossing_edges(topology, BOARD_SIZE))
    num_seam_held_out = sum(edge in seam_edges for edge in held_out_edges)
    expected_num_seam = 0 if not seam_edges else int(np.floor(seam_edge_fraction * num_held_out_edges + 0.5))
    assert num_seam_held_out == expected_num_seam
    assert compute_num_seam_edges_to_hold_out(topology, BOARD_SIZE, num_held_out_edges, seam_edge_fraction) == expected_num_seam

    faces = enumerate_square_faces(full_adjacency)
    edge_to_faces = map_edges_to_faces(faces)
    for edge in held_out_edges:
        assert held_out_edge_has_completing_face(edge, set(held_out_edges), edge_to_faces, faces)


def test_impossible_seam_request_raises():
    # cylinder seam faces each use two consecutive seam edges, so at most 5 of 8 seam edges can be held out
    with pytest.raises(ValueError):
        select_held_out_edges("cylinder", BOARD_SIZE, 6, seed=0, seam_edge_fraction=1.0)


def test_excluded_edges_are_never_traversed_by_random_walks():
    topology = "klein_bottle"
    square_labels = assign_random_square_labels(BOARD_SIZE, seed=0)
    held_out_edges = select_held_out_edges(topology, BOARD_SIZE, 12, seed=5)
    excluded = held_out_edges_to_directed_edges(held_out_edges)
    sequences = generate_random_walk_sequences(topology, BOARD_SIZE, 500, 40, 9, square_labels, excluded)
    seen_directed_edges = {
        (source, destination)
        for sequence in sequences
        for source, _direction, destination in decode_walk_transitions(sequence, square_labels)
    }
    assert not seen_directed_edges & excluded
    # with this many steps every non-excluded directed edge should be visited
    num_directed_edges = int(build_undirected_adjacency_matrix(topology, BOARD_SIZE).sum())
    assert len(seen_directed_edges) == num_directed_edges - len(excluded)


@pytest.mark.parametrize("topology", ("mobius", "torus"))
def test_same_seed_is_deterministic_and_different_seed_differs(topology):
    first, repeat, other = build_dataset(topology, seed=7), build_dataset(topology, seed=7), build_dataset(topology, seed=8)
    for key in ("train_sequences", "test_sequences", "test_target_directed_edges", "square_labels"):
        assert np.array_equal(first[key], repeat[key])
    assert first["metadata"] == repeat["metadata"]
    assert not np.array_equal(first["train_sequences"], other["train_sequences"])
    assert not np.array_equal(first["test_sequences"], other["test_sequences"])
    assert not np.array_equal(first["square_labels"], other["square_labels"])


def test_square_label_seed_override_changes_only_labels():
    common = dict(
        topology="torus",
        board_size=BOARD_SIZE,
        num_train_walks=50,
        walk_length_in_moves=10,
        num_held_out_edges=4,
        num_test_walks_per_held_out_directed_edge=2,
        seed=1,
    )
    with_labels_a = build_train_and_heldout_edge_test_sets(**common, square_label_seed=100)
    with_labels_b = build_train_and_heldout_edge_test_sets(**common, square_label_seed=200)
    assert not np.array_equal(with_labels_a["square_labels"], with_labels_b["square_labels"])
    assert with_labels_a["metadata"]["held_out_undirected_edges"] == with_labels_b["metadata"]["held_out_undirected_edges"]
    assert np.array_equal(with_labels_a["test_target_directed_edges"], with_labels_b["test_target_directed_edges"])
