"""Seam exposure board experiment (configs/board_seam_exposure_8x8.yaml): held-out sets by hold-out level (nested,
flagged edges last), seam-biased walks with the fixed weight w = 8, identity with pre-registration 07 where the design
says so, seed streams, the run grid, the predicted-square histograms, and the files a run saves."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.board_seam_exposure_walks import (
    SEAM_EXPOSURE_SEED_NAMES,
    SeamExposureCondition,
    _generate_seam_biased_node_paths,
    build_seam_exposure_held_out_set,
    classify_held_out_edges_by_seam,
    derive_seam_exposure_seeds,
    generate_seam_biased_random_walk_sequences,
    has_adjacent_partner_flag,
    list_left_right_seam_edges,
    rows_joined_by_edge,
    select_preregistration_07_held_out_edges,
    summarize_left_right_seam_statistics_of_dense_walks,
    summarize_left_right_seam_statistics_of_node_paths,
    summarize_traversals_per_trained_edge,
)
from src.data.board_topologies import (
    SUPPORTED_TOPOLOGIES,
    build_undirected_adjacency_matrix,
    enumerate_square_faces,
    list_seam_crossing_edges,
    map_edges_to_faces,
)
from src.data.generate_board_random_walks import (
    _build_allowed_move_tables,
    _derive_child_seeds,
    _held_out_set_is_valid,
    assign_random_square_labels,
    generate_random_walk_sequences,
    held_out_edges_to_directed_edges,
    invert_square_labels,
)
from src.training.train_board_walk_transformer import (
    build_board_walk_datasets,
    derive_run_seeds,
    derive_sparse_observation_seeds,
)
from src.utils.board_seam_exposure_run_grid import (
    hold_out_level_label,
    list_reused_walks_only_runs,
    list_seam_exposure_cells,
    list_seam_exposure_runs,
    normalize_hold_out_level,
    seam_exposure_run_name,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEAM_EXPOSURE_CONFIG_PATH = REPO_ROOT / "configs" / "board_seam_exposure_8x8.yaml"
MAP_FORCING_CONFIG_PATH = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"
MAP_FORCING_RESULTS = REPO_ROOT / "results" / "board_map_forcing_8x8"
SEEDS = (0, 1, 2)
N = 8
TWISTED = ("mobius", "klein_bottle")
LEVELS = (4, 2, 1, 0)
BIASED = "seam_biased_w8"
WEIGHT = 8.0  # the registered fixed weight of a left-right seam crossing (Revision 1, David 2026-12-03)
# Every (topology, hold-out level) of the design, seam-biased or not: 8 twisted + 2 controls.
ALL_HOLD_OUT_CELLS = [(topology, level) for topology in TWISTED for level in LEVELS] + [("cylinder", "control"), ("torus", "control")]
DATASET_ARRAY_NAMES = ("train_sequences", "validation_sequences", "validation_current_square_tokens", "test_sequences",
                       "test_target_directed_edges", "test_target_is_seam_crossing", "mid_path_test_sequences",
                       "mid_path_test_target_directed_edges", "mid_path_test_target_is_seam_crossing", "square_labels")


def seam_exposure_config() -> dict:
    return yaml.safe_load(SEAM_EXPOSURE_CONFIG_PATH.read_text())


def condition(level, weight: float | None = None) -> SeamExposureCondition:
    """A uniform cell (weight None) or a seam-biased cell with the given fixed weight."""
    return SeamExposureCondition(seam_share_condition="uniform" if weight is None else BIASED,
                                 left_right_seam_crossing_weight=weight, hold_out_level=level,
                                 base_experiment="board_map_forcing_8x8")


@functools.lru_cache(maxsize=None)
def held_out_set(topology: str, seed: int, level) -> dict:
    return build_seam_exposure_held_out_set(topology, N, seed, level, 8, 0.5)


def saved_preregistration_07_metadata(topology: str, seed: int) -> dict:
    path = MAP_FORCING_RESULTS / f"{topology}_seed{seed}" / "dataset_metadata.json"
    if not path.exists():
        pytest.skip("the pre-registration 07 results are not in this checkout")
    return json.loads(path.read_text())


def small_datasets(topology: str, seed: int, seam_exposure: SeamExposureCondition | None, sequence_format: str = "sparse_observation",
                   num_train_walks: int = 300):
    """Pre-registration 07's data settings with few walks (held-out edges and labels do not depend on the walk count)."""
    options = {} if seam_exposure is None else {"seam_exposure": seam_exposure}
    return build_board_walk_datasets(topology, N, num_train_walks, 32, 8, 2, 40, seed=seed, sequence_format=sequence_format,
                                     observation_probability=0.5, **options)


def node_paths_of(dense_sequences: np.ndarray, square_labels: np.ndarray) -> np.ndarray:
    return invert_square_labels(square_labels)[dense_sequences[:, 1::2]]


def traversed_undirected_edges(node_paths: np.ndarray) -> set[tuple[int, int]]:
    low, high = np.minimum(node_paths[:, :-1], node_paths[:, 1:]), np.maximum(node_paths[:, :-1], node_paths[:, 1:])
    return {(int(code // 64), int(code % 64)) for code in np.unique(low * 64 + high)}


def is_valid_held_out_set(topology: str, edges: list) -> bool:
    adjacency = build_undirected_adjacency_matrix(topology, N)
    faces = enumerate_square_faces(adjacency)
    return _held_out_set_is_valid([tuple(edge) for edge in edges], adjacency, map_edges_to_faces(faces), faces)


def load_run_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_board_walk_experiment", REPO_ROOT / "scripts" / "run_board_walk_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- seed streams

def test_seam_exposure_seed_streams_are_children_15_to_18_and_disturb_no_existing_stream():
    for seed in SEEDS:
        children = np.random.SeedSequence(seed).spawn(19)
        child_values = [int(child.generate_state(1)[0]) for child in children]
        existing = set(child_values[:15])  # 0..11: the walk pipeline; 12..14: pre-registration 14
        assert set(derive_run_seeds(seed).values()) - {seed} <= existing
        assert set(derive_sparse_observation_seeds(seed).values()) <= existing
        new = derive_seam_exposure_seeds(seed)
        assert tuple(new) == SEAM_EXPOSURE_SEED_NAMES and len(SEAM_EXPOSURE_SEED_NAMES) == 4
        assert list(new.values()) == child_values[15:19]
        assert len(set(new.values())) == 4 and not set(new.values()) & existing
        # the walk pipeline's own derivation is untouched by asking for more children
        assert _derive_child_seeds(seed, 4) == child_values[:4]


# --------------------------------------------------------------------------- left-right seam edges

def test_left_right_seam_edges_are_the_8_edges_between_the_two_edge_columns():
    assert list_left_right_seam_edges("flat_grid", N) == []
    for topology in ("cylinder", "mobius", "torus", "klein_bottle"):
        edges = list_left_right_seam_edges(topology, N)
        assert len(edges) == N and set(edges) <= set(list_seam_crossing_edges(topology, N))
        for u, v in edges:
            assert {u % N, v % N} == {0, N - 1}
            flipped = topology in TWISTED
            assert (u // N == N - 1 - v // N) if flipped else (u // N == v // N)
    assert list_left_right_seam_edges("mobius", N) == list_seam_crossing_edges("mobius", N)
    assert len(list_seam_crossing_edges("klein_bottle", N)) == 16  # 8 left-right (flipped) + 8 top-bottom (straight)
    kinds = classify_held_out_edges_by_seam("klein_bottle", N, [(2, 58), (16, 47), (2, 3)])
    assert kinds == {"left_right_seam": [(16, 47)], "top_bottom_seam": [(2, 58)], "non_seam": [(2, 3)]}


# --------------------------------------------------------------------------- held-out sets

@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_base_held_out_set_is_the_saved_preregistration_07_set(topology):
    """The selection code and seed stream of the 07 pipeline reproduce what the 07 runs recorded."""
    for seed in SEEDS:
        saved = saved_preregistration_07_metadata(topology, seed)
        selected = select_preregistration_07_held_out_edges(topology, N, 8, seed, 0.5)
        assert [list(edge) for edge in selected] == saved["held_out_undirected_edges"]
        assert small_datasets(topology, seed, None).metadata["held_out_undirected_edges"] == saved["held_out_undirected_edges"]
        if topology != "flat_grid":
            for level in (LEVELS if topology in TWISTED else ("control",)):
                assert [list(edge) for edge in held_out_set(topology, seed, level)["base_held_out_edges"]] == saved["held_out_undirected_edges"]


@pytest.mark.parametrize("topology", TWISTED)
def test_hold_out_levels_are_nested_valid_and_keep_every_non_left_right_edge_of_the_07_set(topology):
    left_right = set(list_left_right_seam_edges(topology, N))
    for seed in SEEDS:
        base = select_preregistration_07_held_out_edges(topology, N, 8, seed, 0.5)
        base_other = [edge for edge in base if edge not in left_right]
        base_left_right = [edge for edge in base if edge in left_right]
        sets = {level: held_out_set(topology, seed, level) for level in LEVELS}
        order = sets[4]["level_4_left_right_seam_edges_in_level_order"]
        assert len(order) == len(set(order)) == 4 and set(order) <= left_right
        for level in LEVELS:
            result = sets[level]
            assert result["level_4_left_right_seam_edges_in_level_order"] == order  # one order per (topology, seed)
            held_out = result["held_out_edges"]
            assert held_out == sorted(held_out) and len(set(held_out)) == len(held_out)
            assert result["held_out_left_right_seam_edges"] == sorted(order[:level]) and len(result["held_out_left_right_seam_edges"]) == level
            # every other held-out edge (interior; on klein_bottle also the top-bottom seam) is the 07 set's, unchanged
            assert sorted(result["held_out_non_seam_edges"] + result["held_out_top_bottom_seam_edges"]) == sorted(base_other)
            assert len(result["held_out_non_seam_edges"]) == 4
            assert is_valid_held_out_set(topology, held_out)
            assert sorted(result["trained_left_right_seam_edges"] + result["held_out_left_right_seam_edges"]) == sorted(left_right)
            assert len(result["trained_left_right_seam_edges"]) == 8 - level
        # nested: level 1 within level 2 within level 4; level 0 holds out no left-right seam edge
        assert set(sets[1]["held_out_edges"]) < set(sets[2]["held_out_edges"]) < set(sets[4]["held_out_edges"])
        assert set(sets[0]["held_out_edges"]) < set(sets[1]["held_out_edges"]) and sets[0]["held_out_left_right_seam_edges"] == []
        # the level-4 set contains the 07 set's left-right seam edges
        assert set(base_left_right) <= set(order)
        assert sorted(sets[4]["left_right_seam_extension_edges"]) == sorted(set(order) - set(base_left_right))
        # flagged edges (a flipped edge joining rows 3 and 4) come LAST, so levels 1 and 2 are never only flagged edges
        flags = [has_adjacent_partner_flag(edge, N) for edge in order]
        assert flags == sorted(flags) and sum(flags) <= 2 and not flags[0] and not flags[1]
        assert [edge for edge, flag in zip(order, flags) if flag] == [edge for edge in order if rows_joined_by_edge(edge, N) == [3, 4]]
        assert sets[4]["level_4_adjacent_partner_flagged_edges"] == sorted(edge for edge, flag in zip(order, flags) if flag)
        # the extension never adds a flagged edge
        assert not any(has_adjacent_partner_flag(edge, N) for edge in sets[4]["left_right_seam_extension_edges"])
        # the level-2 set and whether it is a mirror pair (both edges join the same two rows) are recorded at every level
        for level in LEVELS:
            assert sets[level]["level_2_left_right_seam_edges"] == sets[2]["held_out_left_right_seam_edges"] == sorted(order[:2])
            assert sets[level]["level_2_is_mirror_pair"] == (rows_joined_by_edge(order[0], N) == rows_joined_by_edge(order[1], N))
        if topology == "mobius":  # exactly the 07 set: 4 seam + 4 interior, no extension
            assert sets[4]["held_out_edges"] == sorted(base) and sets[4]["identical_to_base_held_out_set"]
            assert sets[4]["left_right_seam_extension_edges"] == [] and len(sets[4]["held_out_edges"]) == 8
        else:  # klein_bottle: the 07 set has 2, 3, 2 left-right and 2, 1, 2 top-bottom seam edges; extended to 4 left-right
            assert len(base_left_right) == (2, 3, 2)[seed] and len(sets[4]["held_out_top_bottom_seam_edges"]) == (2, 1, 2)[seed]
            assert len(sets[4]["left_right_seam_extension_edges"]) == (2, 1, 2)[seed]
            assert set(base) < set(sets[4]["held_out_edges"]) and not sets[4]["identical_to_base_held_out_set"]
            assert len(sets[4]["held_out_edges"]) == (10, 9, 10)[seed]


def test_hold_out_sets_are_deterministic_and_the_ordering_uses_its_own_stream_with_flagged_edges_last():
    for topology in TWISTED:
        first = build_seam_exposure_held_out_set(topology, N, 1, 2, 8, 0.5)
        assert first == build_seam_exposure_held_out_set(topology, N, 1, 2, 8, 0.5)
    for seed in SEEDS:
        result = held_out_set("mobius", seed, 4)
        level_4 = sorted(result["level_4_left_right_seam_edges_in_level_order"])
        permutation = np.random.default_rng(derive_seam_exposure_seeds(seed)["hold_out_level_ordering"]).permutation(4)
        random_order = [level_4[index] for index in permutation]
        expected = [e for e in random_order if not has_adjacent_partner_flag(e, N)] + [e for e in random_order if has_adjacent_partner_flag(e, N)]
        assert result["level_4_left_right_seam_edges_in_level_order"] == expected
    # the flag: the seam edges of rows 3 and 4; mirror pairs: two edges joining the same two rows
    assert [edge for edge in list_left_right_seam_edges("mobius", N) if has_adjacent_partner_flag(edge, N)] == [(24, 39), (31, 32)]
    assert rows_joined_by_edge((0, 63), N) == rows_joined_by_edge((7, 56), N) == [0, 7] and rows_joined_by_edge((16, 23), N) == [2]
    # mobius seeds 1 and 2 and klein_bottle seeds 1 and 2 have one flagged edge in their level-4 set; it is the last
    assert held_out_set("mobius", 1, 4)["level_4_left_right_seam_edges_in_level_order"][-1] == (24, 39)
    assert held_out_set("mobius", 2, 4)["level_4_left_right_seam_edges_in_level_order"][-1] == (31, 32)
    assert held_out_set("mobius", 0, 4)["level_4_adjacent_partner_flagged_edges"] == []


@pytest.mark.parametrize("topology", ["cylinder", "torus"])
def test_control_held_out_set_is_the_preregistration_07_set_unchanged(topology):
    for seed in SEEDS:
        result = held_out_set(topology, seed, "control")
        saved = saved_preregistration_07_metadata(topology, seed)
        assert [list(edge) for edge in result["held_out_edges"]] == saved["held_out_undirected_edges"]
        assert result["identical_to_base_held_out_set"] and result["level_4_left_right_seam_edges_in_level_order"] is None
        assert result["left_right_seam_extension_edges"] == [] and is_valid_held_out_set(topology, result["held_out_edges"])
        assert result["level_2_is_mirror_pair"] is None and result["level_2_left_right_seam_edges"] is None


def test_hold_out_level_arguments_are_checked():
    assert [normalize_hold_out_level(value) for value in (4, "4", 0, "0", "control")] == [4, 4, 0, 0, "control"]
    for bad in (5, -1, "four", 2.5, True, None):
        with pytest.raises(ValueError):
            build_seam_exposure_held_out_set("mobius", N, 0, bad, 8, 0.5)
    with pytest.raises(ValueError, match="no left-right seam"):
        build_seam_exposure_held_out_set("flat_grid", N, 0, 2, 8, 0.5)
    with pytest.raises(ValueError):
        SeamExposureCondition("uniform", 8.0, 4)  # the uniform condition has no weight
    with pytest.raises(ValueError):
        SeamExposureCondition(BIASED, None, 4)
    with pytest.raises(ValueError):
        SeamExposureCondition(BIASED, 0.0, 4)
    # a base set with fewer than 4 left-right seam edges is extended (4 held-out edges -> 2 seam edges on mobius)
    extended = build_seam_exposure_held_out_set("mobius", N, 0, 4, 4, 0.5)
    assert len(extended["held_out_left_right_seam_edges"]) == 4 and len(extended["left_right_seam_extension_edges"]) == 2
    assert is_valid_held_out_set("mobius", extended["held_out_edges"])


# --------------------------------------------------------------------------- identity with pre-registration 07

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


def _assert_identical_to_walks_only_datasets(seam, plain):
    for name in DATASET_ARRAY_NAMES:
        assert np.array_equal(getattr(seam, name), getattr(plain, name)), name
    assert {key: value for key, value in seam.metadata.items() if key != "seam_exposure"} == plain.metadata
    assert seam.sequence_format == plain.sequence_format and seam.vocabulary == plain.vocabulary
    assert seam.metadata["seam_exposure"]["held_out_set_identical_to_base"] is True
    assert seam.metadata["seam_exposure"]["left_right_seam_crossing_weight"] == 1.0
    assert plain.training_distribution_validation_sequences is None and "seam_exposure" not in plain.metadata
    assert seam.training_distribution_validation_sequences.shape == seam.validation_sequences.shape


def test_full_size_mobius_uniform_level_4_dataset_is_identical_to_the_preregistration_07_dataset():
    """(mobius, uniform, k = 4) is not rerun: its dataset is the 07 dataset, all 200,000 training walks included."""
    seam_config, map_forcing_config = seam_exposure_config(), yaml.safe_load(MAP_FORCING_CONFIG_PATH.read_text())
    plain = build_board_walk_datasets(**_dataset_arguments(map_forcing_config, "mobius", 0))
    seam = build_board_walk_datasets(**_dataset_arguments(seam_config, "mobius", 0), seam_exposure=condition(4))
    assert plain.train_sequences.shape == (200000, 66)
    _assert_identical_to_walks_only_datasets(seam, plain)
    saved = saved_preregistration_07_metadata("mobius", 0)  # the 07 run's own record of its data
    walk_metadata = {key: value for key, value in seam.metadata.items() if key not in ("seam_exposure", "vocabulary")}
    assert json.loads(json.dumps(walk_metadata)) == {key: value for key, value in saved.items() if key != "vocabulary"}


@pytest.mark.parametrize("topology,level", [("mobius", 4), ("cylinder", "control"), ("torus", "control")])
def test_uniform_cells_with_the_07_held_out_set_reproduce_the_walks_only_datasets_for_every_seed(topology, level):
    for seed in SEEDS:
        _assert_identical_to_walks_only_datasets(small_datasets(topology, seed, condition(level)), small_datasets(topology, seed, None))


@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_datasets_without_the_seam_exposure_option_are_the_saved_preregistration_07_data(topology):
    """With the new option absent the pipeline behaves as before: held-out edges, labels and every seed recorded by the
    pre-registration 07 runs are reproduced, and no seam exposure field appears."""
    for seed in SEEDS:
        saved = saved_preregistration_07_metadata(topology, seed)
        datasets = small_datasets(topology, seed, None)
        differing = {"num_train_walks", "num_test_walks_per_held_out_directed_edge", "num_validation_walks", "sparse_observation", "vocabulary"}
        assert set(datasets.metadata) == set(saved)
        for key in set(saved) - differing:
            assert json.loads(json.dumps(datasets.metadata[key])) == saved[key], key
        assert datasets.metadata["sparse_observation"]["seeds"] == saved["sparse_observation"]["seeds"]
        assert datasets.training_distribution_validation_sequences is None


@pytest.mark.parametrize("topology,level,seed", [("mobius", 2, 0), ("mobius", 0, 2), ("klein_bottle", 4, 1), ("klein_bottle", 1, 0)])
def test_uniform_cells_use_the_unmodified_walk_generator_on_the_cells_held_out_set(topology, level, seed):
    datasets = small_datasets(topology, seed, condition(level), sequence_format="dense", num_train_walks=2000)
    held_out = held_out_set(topology, seed, level)["held_out_edges"]
    assert datasets.metadata["held_out_undirected_edges"] == [list(edge) for edge in held_out]
    assert datasets.metadata["num_held_out_edges"] == len(held_out)
    label_seed, _selection_seed, train_seed, _test_seed = _derive_child_seeds(seed, 4)
    labels = assign_random_square_labels(N, label_seed)
    excluded = held_out_edges_to_directed_edges(held_out)
    assert np.array_equal(datasets.square_labels, labels)
    assert np.array_equal(datasets.train_sequences, generate_random_walk_sequences(topology, N, 2000, 32, train_seed, labels, excluded))
    assert np.array_equal(datasets.validation_sequences, generate_random_walk_sequences(
        topology, N, 40, 32, derive_run_seeds(seed)["validation_walks"], labels, excluded))
    assert np.array_equal(datasets.training_distribution_validation_sequences, generate_random_walk_sequences(
        topology, N, 40, 32, derive_seam_exposure_seeds(seed)["training_distribution_validation_walks"], labels, excluded))
    seam = datasets.metadata["seam_exposure"]
    assert seam["left_right_seam_crossing_weight"] == 1.0 and seam["training_walk_generator"].startswith("uniform")


# --------------------------------------------------------------------------- seam-biased walks

def test_seam_crossing_weight_applies_to_every_crossing_except_one_that_reverses_the_previous_move():
    """With an enormous weight the rule becomes deterministic: a walker on a square with a trained left-right seam
    move takes it, unless it has just arrived over that same edge; then all its allowed moves are equally likely."""
    topology, seed = "mobius", 0
    held_out = held_out_set(topology, seed, 2)["held_out_edges"]
    excluded = held_out_edges_to_directed_edges(held_out)
    node_paths, _directions = _generate_seam_biased_node_paths(topology, N, 40000, 32, 123, excluded, 1.0e12)
    num_allowed, _direction_index, destinations = _build_allowed_move_tables(topology, N, excluded)
    seam_partner = np.full(N * N, -1)
    for u, v in held_out_set(topology, seed, 2)["trained_left_right_seam_edges"]:
        seam_partner[u], seam_partner[v] = v, u
    assert traversed_undirected_edges(node_paths).isdisjoint(held_out)

    current, following = node_paths[:, :-1], node_paths[:, 1:]
    previous = np.concatenate([np.full((node_paths.shape[0], 1), -1), node_paths[:, :-2]], axis=1)
    has_seam_move = seam_partner[current] >= 0
    just_crossed = has_seam_move & (previous == seam_partner[current])
    free_to_cross = has_seam_move & ~just_crossed
    assert free_to_cross.sum() > 10000 and np.all(following[free_to_cross] == seam_partner[current][free_to_cross])
    # after a crossing: uniform over the allowed moves, so the reversal frequency is 1 / (number of allowed moves)
    assert just_crossed.sum() > 10000
    for degree in (3, 4):
        selection = just_crossed & (num_allowed[current] == degree)
        if selection.sum() > 5000:
            reversal_frequency = float((following[selection] == seam_partner[current][selection]).mean())
            assert abs(reversal_frequency - 1.0 / degree) < 0.02, (degree, reversal_frequency)
    for node in np.unique(current[just_crossed])[:4]:  # every allowed move is taken after a crossing
        selection = just_crossed & (current == node)
        assert set(np.unique(following[selection])) == set(destinations[node][: num_allowed[node]].tolist())
    statistics = summarize_left_right_seam_statistics_of_node_paths(node_paths, topology, N)
    assert statistics["reversal_share_of_left_right_seam_crossings"] < 1 / 3 + 0.02


def test_seam_statistics_are_counted_correctly_on_hand_written_walks():
    # mobius: 7 <-> 56 is a left-right seam edge ((0, 7) -> (7, 0)); 0..7 is the top row.
    paths = np.array([[6, 7, 56, 7, 6], [0, 1, 2, 3, 4], [56, 7, 56, 57, 58]])
    statistics = summarize_left_right_seam_statistics_of_node_paths(paths, "mobius", N)
    assert statistics["num_moves"] == 12 and statistics["num_left_right_seam_crossings"] == 4
    assert statistics["left_right_seam_share"] == pytest.approx(4 / 12)
    assert statistics["num_left_right_seam_crossings_reversing_previous_move"] == 2  # 56 -> 7 in walk 1, 7 -> 56 in walk 3
    assert statistics["reversal_share_of_left_right_seam_crossings"] == pytest.approx(0.5)
    assert statistics["edge_column_visit_share"] == pytest.approx(7 / 15)  # visits to columns 0 and 7
    assert statistics["left_right_seam_edge_traversal_counts"]["7-56"] == 4
    assert sum(statistics["left_right_seam_edge_traversal_counts"].values()) == 4
    assert sum(statistics["visit_share_by_node_index"]) == pytest.approx(1.0)
    labels = assign_random_square_labels(N, 5)
    dense = np.full((3, 10), 68)
    dense[:, 1::2] = labels[paths]
    dense[:, 2::2] = 64
    from_tokens = summarize_left_right_seam_statistics_of_dense_walks(dense, labels, "mobius", N)
    assert from_tokens == statistics


def test_seam_biased_generator_is_deterministic_draws_the_uniform_start_squares_and_is_unbiased_at_weight_1():
    topology, seed = "klein_bottle", 1
    excluded = held_out_edges_to_directed_edges(held_out_set(topology, seed, 4)["held_out_edges"])
    labels = assign_random_square_labels(N, 3)
    biased = generate_seam_biased_random_walk_sequences(topology, N, 20000, 32, 77, labels, excluded, left_right_seam_crossing_weight=4.0)
    again = generate_seam_biased_random_walk_sequences(topology, N, 20000, 32, 77, labels, excluded, left_right_seam_crossing_weight=4.0)
    uniform = generate_random_walk_sequences(topology, N, 20000, 32, 77, labels, excluded)
    weight_1 = generate_seam_biased_random_walk_sequences(topology, N, 20000, 32, 77, labels, excluded, left_right_seam_crossing_weight=1.0)
    assert np.array_equal(biased, again) and biased.shape == uniform.shape == (20000, 66)
    assert np.array_equal(biased[:, :2], uniform[:, :2])  # BOS + the same start squares as the uniform generator
    share = {name: summarize_left_right_seam_statistics_of_dense_walks(walks, labels, topology, N)["left_right_seam_share"]
             for name, walks in (("biased", biased), ("uniform", uniform), ("weight_1", weight_1))}
    assert abs(share["weight_1"] - share["uniform"]) < 0.003 and share["biased"] > 2 * share["uniform"]
    held_out = set(held_out_set(topology, seed, 4)["held_out_edges"])
    assert traversed_undirected_edges(node_paths_of(biased, labels)).isdisjoint(held_out)
    with pytest.raises(ValueError):
        generate_seam_biased_random_walk_sequences(topology, N, 10, 32, 1, labels, excluded, left_right_seam_crossing_weight=0.0)


def test_weight_8_gives_about_9_percent_seam_share_on_mobius_seed_0_level_4_without_bouncing():
    """The registered biased condition on the cell the design check estimated (8.4-9.2% share): full size."""
    datasets = build_board_walk_datasets("mobius", N, 200000, 32, 8, 2, 100, seed=0, sequence_format="dense",
                                         seam_exposure=condition(4, WEIGHT))
    seam = datasets.metadata["seam_exposure"]
    assert seam["left_right_seam_crossing_weight"] == 8.0 and "calibration" not in seam and "target_left_right_seam_share" not in seam
    assert 0.08 <= seam["realised_left_right_seam_share"] <= 0.095
    assert seam["reversal_share_of_left_right_seam_crossings"] < 0.35
    uniform = build_board_walk_datasets("mobius", N, 200000, 32, 8, 2, 100, seed=0, sequence_format="dense", seam_exposure=condition(4))
    uniform_seam = uniform.metadata["seam_exposure"]
    assert 0.03 <= uniform_seam["realised_left_right_seam_share"] <= 0.04
    # each trained seam edge is walked about 2.3-2.6 times as often as in the uniform cell; interior edges a little less
    ratio = seam["traversals_per_trained_edge"]["left_right_seam"]["mean"] / uniform_seam["traversals_per_trained_edge"]["left_right_seam"]["mean"]
    assert 2.2 <= ratio <= 2.7
    assert seam["traversals_per_trained_edge"]["interior"]["min"] > 0.7 * uniform_seam["traversals_per_trained_edge"]["interior"]["min"]
    # same start squares as the uniform cell (same training-walk seed, same first draw)
    assert np.array_equal(datasets.train_sequences[:, :2], uniform.train_sequences[:, :2])


@pytest.mark.parametrize("topology,level", ALL_HOLD_OUT_CELLS)
def test_full_size_training_walks_never_use_a_held_out_edge_in_any_cell_and_every_statistic_is_a_recount(topology, level):
    """FULL SIZE (200,000 training walks of 32 moves, dense format), every (topology, hold-out level, seed) of the
    design, in both seam share conditions (uniform and w = 8): held-out edges never appear in the training walks or in
    either validation set; every trained edge is walked; every recorded statistic matches a recount; the biased walks
    cross the seam more often than the uniform ones without bouncing."""
    left_right = set(list_left_right_seam_edges(topology, N))
    all_edges = {tuple(edge) for edge in np.argwhere(np.triu(build_undirected_adjacency_matrix(topology, N))).tolist()}
    for seed in SEEDS:
        held_out = set(held_out_set(topology, seed, level)["held_out_edges"])
        uniform_share = None
        for weight in (None, WEIGHT):
            datasets = build_board_walk_datasets(topology, N, 200000, 32, 8, 2, 2000, seed=seed, sequence_format="dense",
                                                 seam_exposure=condition(level, weight))
            labels = datasets.square_labels
            train_paths = node_paths_of(datasets.train_sequences, labels)
            assert train_paths.shape == (200000, 33)
            for sequences in (datasets.train_sequences, datasets.validation_sequences, datasets.training_distribution_validation_sequences):
                assert traversed_undirected_edges(node_paths_of(sequences, labels)).isdisjoint(held_out)
            assert traversed_undirected_edges(train_paths) == all_edges - held_out  # the bias does not starve any edge
            assert {tuple(sorted(edge)) for edge in datasets.test_target_directed_edges.tolist()} == held_out
            seam = datasets.metadata["seam_exposure"]
            recount = summarize_left_right_seam_statistics_of_node_paths(train_paths, topology, N)
            assert seam["training_walk_statistics"] == recount
            assert seam["realised_left_right_seam_share"] == recount["left_right_seam_share"]
            assert seam["reversal_share_of_left_right_seam_crossings"] == recount["reversal_share_of_left_right_seam_crossings"]
            assert seam["edge_column_visit_share"] == recount["edge_column_visit_share"]
            assert {tuple(edge) for edge in seam["held_out_left_right_seam_edges"]} == held_out & left_right
            assert {tuple(edge) for edge in seam["trained_left_right_seam_edges"]} == left_right - held_out
            counts = recount["edge_traversal_counts"]
            assert {tuple(map(int, key.split("-"))) for key in counts} == all_edges - held_out
            assert sum(counts.values()) == recount["num_moves"] == 200000 * 32
            assert all(counts[key] == value for key, value in recount["left_right_seam_edge_traversal_counts"].items() if value)
            per_kind = seam["traversals_per_trained_edge"]
            assert per_kind == summarize_traversals_per_trained_edge(counts, topology, N, sorted(held_out))
            trained_seam_counts = [counts[f"{u}-{v}"] for u, v in sorted(left_right - held_out)]
            assert per_kind["left_right_seam"] == {"num_edges": len(trained_seam_counts), "mean": float(np.mean(trained_seam_counts)),
                                                   "min": min(trained_seam_counts)}
            assert sum(kind["num_edges"] for kind in per_kind.values()) == len(all_edges - held_out)
            if weight is None:
                uniform_share = recount["left_right_seam_share"]
                assert seam["left_right_seam_crossing_weight"] == 1.0 and uniform_share < 0.08
            else:
                assert seam["left_right_seam_crossing_weight"] == 8.0
                assert 0.08 <= recount["left_right_seam_share"] <= 0.17 and recount["left_right_seam_share"] > 2 * uniform_share
                assert recount["reversal_share_of_left_right_seam_crossings"] < 0.35  # not bouncing (uniform walks: 0.24-0.34)
                assert per_kind["left_right_seam"]["min"] > 100000 and per_kind["interior"]["min"] > 35000
                # the second validation set comes from the training distribution; the first one stays uniform
                own = summarize_left_right_seam_statistics_of_dense_walks(datasets.training_distribution_validation_sequences, labels, topology, N)
                uniform_validation = summarize_left_right_seam_statistics_of_dense_walks(datasets.validation_sequences, labels, topology, N)
                assert abs(own["left_right_seam_share"] - recount["left_right_seam_share"]) < 0.02
                assert uniform_validation["left_right_seam_share"] < 0.08


def test_measurement_walks_of_a_seam_biased_cell_are_the_uniform_cells_walks():
    """Validation, final-move test and mid-path test walks do not depend on the seam share condition."""
    for topology, level, seed in (("klein_bottle", 2, 1), ("mobius", 4, 2), ("torus", "control", 0)):
        uniform = small_datasets(topology, seed, condition(level), num_train_walks=3000)
        biased = small_datasets(topology, seed, condition(level, WEIGHT), num_train_walks=3000)
        for name in DATASET_ARRAY_NAMES:
            if name != "train_sequences":
                assert np.array_equal(getattr(biased, name), getattr(uniform, name)), name
        assert not np.array_equal(biased.train_sequences, uniform.train_sequences)
        assert not np.array_equal(biased.training_distribution_validation_sequences, uniform.training_distribution_validation_sequences)
        assert biased.training_distribution_validation_sequences.shape == biased.validation_sequences.shape == (40, 66)
        assert biased.sequence_format == "sparse_observation"
        walk_keys = set(uniform.metadata) - {"seam_exposure"}
        assert all(biased.metadata[key] == uniform.metadata[key] for key in walk_keys - {"sparse_observation"})
        assert biased.metadata["sparse_observation"]["seeds"] == uniform.metadata["sparse_observation"]["seeds"]
        assert biased.metadata["seam_exposure"]["seam_share_condition"] == BIASED


def test_seam_exposure_metadata_lists_everything_the_analysis_needs():
    datasets = small_datasets("klein_bottle", 0, condition(2, WEIGHT), num_train_walks=20000)
    seam = json.loads(json.dumps(datasets.metadata["seam_exposure"]))  # JSON-serializable
    assert {"seam_share_condition", "left_right_seam_crossing_weight", "traversals_per_trained_edge",
            "level_4_adjacent_partner_flagged_edges", "level_2_left_right_seam_edges", "level_2_is_mirror_pair",
            "realised_left_right_seam_share", "reversal_share_of_left_right_seam_crossings",
            "edge_column_visit_share", "edge_column_mean_visit_share_per_square", "training_walk_statistics", "hold_out_level",
            "held_out_left_right_seam_edges", "held_out_top_bottom_seam_edges", "held_out_non_seam_edges",
            "held_out_left_right_seam_directed_edge_keys", "trained_left_right_seam_edges",
            "level_4_left_right_seam_edges_in_level_order", "left_right_seam_extension_edges", "base_experiment",
            "base_held_out_undirected_edges", "base_held_out_left_right_seam_edges", "held_out_set_identical_to_base",
            "seeds", "num_training_distribution_validation_walks"} <= set(seam)
    assert seam["hold_out_level"] == 2 and len(seam["held_out_left_right_seam_edges"]) == 2 and len(seam["trained_left_right_seam_edges"]) == 6
    assert seam["base_experiment"] == "board_map_forcing_8x8" and seam["seeds"] == derive_seam_exposure_seeds(0)
    held_out = seam["held_out_left_right_seam_edges"] + seam["held_out_top_bottom_seam_edges"] + seam["held_out_non_seam_edges"]
    assert sorted(held_out) == datasets.metadata["held_out_undirected_edges"]
    directed = {f"{r['source_node_index']}->{r['destination_node_index']}" for r in datasets.metadata["held_out_directed_edges"]}
    assert set(seam["held_out_left_right_seam_directed_edge_keys"]) <= directed and len(seam["held_out_left_right_seam_directed_edge_keys"]) == 4
    assert len(seam["training_walk_statistics"]["visit_share_by_node_index"]) == 64
    assert seam["level_2_left_right_seam_edges"] == seam["held_out_left_right_seam_edges"] and seam["level_2_is_mirror_pair"] is False
    assert set(seam["traversals_per_trained_edge"]) == {"left_right_seam", "top_bottom_seam", "interior"}
    assert seam["traversals_per_trained_edge"]["left_right_seam"]["num_edges"] == 6


# --------------------------------------------------------------------------- config and run grid

def test_seam_exposure_config_keeps_every_walk_setting_of_preregistration_07():
    seam, map_forcing = seam_exposure_config(), yaml.safe_load(MAP_FORCING_CONFIG_PATH.read_text())
    for section in ("data", "model", "training", "geometry"):
        assert seam[section] == map_forcing[section], section
    assert seam["experiment_name"] == "board_seam_exposure_8x8"
    assert seam["seam_exposure"]["base_experiment"] == map_forcing["experiment_name"]
    assert "distance_supervision" not in seam and "seam_exposure" not in map_forcing
    assert "seam_exposure" not in yaml.safe_load((REPO_ROOT / "configs" / "board_distance_supervision_8x8.yaml").read_text())
    assert isinstance(seam["preregistered"], bool)  # false while DRAFT, true after the freeze: neither breaks a test
    section = seam["seam_exposure"]
    assert section["seam_share_conditions"] == {"uniform": {"left_right_seam_crossing_weight": None},
                                                BIASED: {"left_right_seam_crossing_weight": 8.0}}
    assert "calibration" not in section and "seam_share_tolerance" not in section  # fixed weight: nothing is calibrated


def test_run_grid_is_51_unique_runs_with_the_designs_cells():
    config = seam_exposure_config()
    runs = list_seam_exposure_runs(config)
    names = [run["run_name"] for run in runs]
    assert len(runs) == 51 and len(set(names)) == 51
    cells = list_seam_exposure_cells(config)
    assert len(cells) == 17 and len(set(cells)) == 17
    biased = BIASED
    assert set(cells) == (
        {("mobius", "uniform", level) for level in (2, 1, 0)} | {("mobius", biased, level) for level in LEVELS}
        | {("klein_bottle", share, level) for share in ("uniform", biased) for level in LEVELS}
        | {("cylinder", biased, "control"), ("torus", biased, "control")})
    assert {run["seed"] for run in runs} == {0, 1, 2}
    assert [run["seed"] for run in runs] == sorted(run["seed"] for run in runs)  # seed 0's runs first
    for run in runs:
        level = run["hold_out_level"]
        suffix = "control" if level == "control" else f"heldout{level}"
        assert run["run_name"] == f"{run['topology']}__{run['seam_share']}__{suffix}__seed{run['seed']}"
        assert (run["topology"], run["seam_share"], level) in cells
    assert seam_exposure_run_name("klein_bottle", "seam_biased_w8", 2, 1) == "klein_bottle__seam_biased_w8__heldout2__seed1"
    assert seam_exposure_run_name("cylinder", "seam_biased_w8", "control", 0) == "cylinder__seam_biased_w8__control__seed0"
    assert hold_out_level_label("0") == "heldout0" and hold_out_level_label("control") == "control"
    # the cells that are existing walks-only runs: (mobius, uniform, 4) and the uniform controls; none of them is rerun
    reused = list_reused_walks_only_runs(config)
    assert {(run["topology"], run["seam_share"], run["hold_out_level"]) for run in reused} == \
        {("mobius", "uniform", 4), ("cylinder", "uniform", "control"), ("torus", "uniform", "control")}
    assert len(reused) == 9 and not {(r["topology"], r["seam_share"], r["hold_out_level"]) for r in reused} & set(cells)
    assert all(run["experiment_name"] == "board_map_forcing_8x8" and run["run_name"] == f"{run['topology']}_seed{run['seed']}" for run in reused)
    if MAP_FORCING_RESULTS.exists():
        assert all((MAP_FORCING_RESULTS / run["run_name"] / "run_summary.json").exists() for run in reused)
    duplicated = seam_exposure_config()
    duplicated["seam_exposure"]["cells"].append({"topology": "mobius", "seam_share": "uniform", "hold_out_levels": [2]})
    with pytest.raises(ValueError, match="twice"):
        list_seam_exposure_cells(duplicated)


# --------------------------------------------------------------------------- run script and saved files

@pytest.mark.parametrize("topology,seam_share,level", [("klein_bottle", "seam_biased_w8", 4), ("mobius", "uniform", 0),
                                                       ("cylinder", "seam_biased_w8", "control")])
def test_smoke_run_saves_everything_a_seam_exposure_run_must_save(tmp_path, topology, seam_share, level):
    run_script = load_run_script()
    summary = run_script.main(["--config", str(SEAM_EXPOSURE_CONFIG_PATH), "--smoke-test", "--topology", topology,
                               "--seam-share", seam_share, "--hold-out-level", str(level), "--results-root", str(tmp_path)])
    suffix = "control" if level == "control" else f"heldout{level}"
    run_directory = tmp_path / "board_seam_exposure_8x8_SMOKE_TEST" / f"{topology}__{seam_share}__{suffix}__seed0"
    assert run_directory.is_dir() and summary["run_name"] == run_directory.name
    assert (summary["topology"], summary["seam_share"], summary["hold_out_level"], summary["seed"]) == (topology, seam_share, level, 0)
    assert summary["smoke_test"] is True and summary["architecture"]["vocab_size"] == 69  # walks only: no new tokens
    assert not {"metric", "arm", "distance_supervision"} & set(summary)

    # everything a pre-registration 07 run saves
    for name in ("run_summary.json", "dataset_metadata.json", "evaluation_records.jsonl", "geometry_metrics.jsonl", "training_log.jsonl"):
        assert (run_directory / name).stat().st_size > 0
    steps = summary["checkpoint_steps"]
    for folder, extension in (("checkpoints", "pt"), ("node_representations", "npz")):
        assert sorted(path.name for path in (run_directory / folder).iterdir()) == [f"step_{step:06d}.{extension}" for step in steps]
    assert not (run_directory / "distance_predictions").exists()
    representations = np.load(run_directory / "node_representations" / f"step_{steps[-1]:06d}.npz")
    assert "site::blocks.0.hook_resid_pre" in representations.files and representations["site::blocks.0.hook_resid_pre"].shape[0] == 64

    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    assert {"held_out_undirected_edges", "square_labels", "sparse_observation", "train_walk_seed"} <= set(metadata)
    seam = metadata["seam_exposure"]
    assert (seam["seam_share_condition"], seam["hold_out_level"], seam["base_experiment"]) == (seam_share, level, "board_map_forcing_8x8")
    assert summary["seam_exposure"]["left_right_seam_crossing_weight"] == seam["left_right_seam_crossing_weight"]
    assert summary["seam_exposure"]["held_out_left_right_seam_edges"] == seam["held_out_left_right_seam_edges"]
    assert len(seam["base_held_out_undirected_edges"]) == 8  # the smoke run keeps the 8-edge 07 set the levels are built on
    if level != "control":
        assert len(seam["held_out_left_right_seam_edges"]) == level and len(seam["trained_left_right_seam_edges"]) == 8 - level
    assert seam["left_right_seam_crossing_weight"] == (1.0 if seam_share == "uniform" else 8.0)  # the registered weight, also in a smoke run
    assert 0.0 < seam["realised_left_right_seam_share"] < 0.3 and summary["resolved_config"]["data"]["num_held_out_edges"] == 8

    # evaluation records: the 07 keys (uniform validation, per-directed-edge held-out accuracy) + the second validation set
    records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
    assert [record["step"] for record in records] == steps
    directed_keys = {f"{r['source_node_index']}->{r['destination_node_index']}" for r in metadata["held_out_directed_edges"]}
    for record in records:
        assert {"validation_destination_accuracy", "validation_destination_loss", "held_out_edge_accuracy",
                "held_out_seam_edge_accuracy", "held_out_non_seam_edge_accuracy", "held_out_mid_path_edge_accuracy",
                "training_distribution_validation_destination_accuracy", "training_distribution_validation_destination_loss",
                "training_distribution_validation_all_token_loss", "training_distribution_validation_destination_mean_correct_probability",
                "training_distribution_validation_num_destination_predictions",
                "training_distribution_validation_destination_accuracy_by_moves_since_last_shown_square"} <= set(record)
        assert set(record["held_out_edge_accuracy_by_directed_edge"]) == directed_keys
        assert set(record["held_out_mid_path_edge_accuracy_by_directed_edge"]) == directed_keys
        assert set(seam["held_out_left_right_seam_directed_edge_keys"]) <= directed_keys
        assert 0.0 <= record["training_distribution_validation_destination_accuracy"] <= 1.0
        # which square is predicted on the final-move test walks of each held-out directed edge (4 walks each in a smoke run)
        histograms = record["held_out_edge_predicted_square_counts_by_directed_edge"]
        assert set(histograms) == directed_keys
        for key, counts in histograms.items():
            assert sum(counts.values()) == 4 and all(name == "not_a_square" or 0 <= int(name) < 64 for name in counts)
            destination = key.split("->")[1]
            assert counts.get(destination, 0) / 4 == pytest.approx(record["held_out_edge_accuracy_by_directed_edge"][key])
        assert record["training_distribution_validation_num_destination_predictions"] > 0
    if topology == "mobius" and level == 0:  # no seam edge is held out: the seam class is empty, not an error
        assert records[-1]["held_out_seam_edge_accuracy"] is None and records[-1]["held_out_seam_edge_num_walks"] == 0
        assert seam["held_out_left_right_seam_directed_edge_keys"] == []


def test_walk_only_and_distance_smoke_runs_have_no_seam_exposure_output(tmp_path):
    """Configs without the seam_exposure section (pre-registrations 02, 07, 14) get none of the new keys."""
    run_script = load_run_script()
    for config_name, extra in (("board_walk_experiment_8x8.yaml", []), ("board_map_forcing_8x8.yaml", []),
                               ("board_distance_supervision_8x8.yaml", ["--metric", "uniform", "--arm", "leak_free"])):
        summary = run_script.main(["--config", str(REPO_ROOT / "configs" / config_name), "--smoke-test", "--topology", "mobius",
                                   *extra, "--results-root", str(tmp_path)])
        assert not {"seam_share", "hold_out_level", "seam_exposure", "num_training_distribution_validation_walks"} & set(summary)
        assert "seam_exposure" not in summary["resolved_config"]
        assert summary["resolved_config"]["data"]["num_held_out_edges"] == 4  # the generic smoke override still applies
        run_directory = next((tmp_path / (summary["experiment_name"])).iterdir())
        metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
        assert "seam_exposure" not in metadata and metadata["num_held_out_edges"] == 4
        records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
        assert not any(key.startswith("training_distribution_validation") or "predicted_square" in key for record in records for key in record)


def test_seam_exposure_mobius_uniform_level_4_smoke_data_equals_the_walk_only_smoke_data_on_the_same_held_out_set():
    """Small scale of the full-size identity above, through the dataset builder with a non-default walk count."""
    plain = small_datasets("mobius", 1, None, num_train_walks=1000)
    seam = small_datasets("mobius", 1, condition(4), num_train_walks=1000)
    _assert_identical_to_walks_only_datasets(seam, plain)


def test_run_script_rejects_cells_outside_the_config_wrong_configs_and_non_smoke_runs_of_a_draft(tmp_path):
    run_script = load_run_script()
    base = ["--config", str(SEAM_EXPOSURE_CONFIG_PATH), "--smoke-test", "--results-root", str(tmp_path)]
    with pytest.raises(SystemExit, match="not in seam_exposure.cells"):
        run_script.main(base + ["--topology", "mobius", "--seam-share", "uniform", "--hold-out-level", "4"])  # the 07 models
    with pytest.raises(SystemExit, match="not in seam_exposure.cells"):
        run_script.main(base + ["--topology", "flat_grid"])
    with pytest.raises(SystemExit, match="not in seam_exposure.cells"):
        run_script.main(base + ["--topology", "cylinder", "--seam-share", "seam_biased_w8", "--hold-out-level", "2"])
    with pytest.raises(SystemExit, match="hold-out-level"):
        run_script.main(base + ["--topology", "mobius", "--hold-out-level", "three"])
    for config_name in ("board_map_forcing_8x8.yaml", "board_distance_supervision_8x8.yaml"):
        with pytest.raises(SystemExit, match="seam_exposure section"):
            run_script.main(["--config", str(REPO_ROOT / "configs" / config_name), "--smoke-test", "--results-root", str(tmp_path),
                             "--seam-share", "uniform"])
    with pytest.raises(SystemExit, match="distance_supervision section"):
        run_script.main(base + ["--metric", "curved"])
    # a draft COPY of the config (preregistered: false) allows only smoke runs, whatever the file's own flag is
    draft = seam_exposure_config()
    draft["preregistered"] = False
    draft_config_path = tmp_path / "draft.yaml"
    draft_config_path.write_text(yaml.safe_dump(draft))
    with pytest.raises(SystemExit, match="not pre-registered"):
        run_script.main(["--config", str(draft_config_path), "--results-root", str(tmp_path), "--allow-dirty-tree"])
    both = seam_exposure_config()
    both["distance_supervision"] = yaml.safe_load((REPO_ROOT / "configs" / "board_distance_supervision_8x8.yaml").read_text())["distance_supervision"]
    both_path = tmp_path / "both.yaml"
    both_path.write_text(yaml.safe_dump(both))
    with pytest.raises(SystemExit, match="cannot be combined"):
        run_script.main(["--config", str(both_path), "--smoke-test", "--results-root", str(tmp_path)])
    assert not any(tmp_path.glob("*/*/run_summary.json"))  # nothing was run


def test_default_cell_of_the_run_script_is_the_first_cell_of_the_topology(tmp_path):
    run_script = load_run_script()
    summary = run_script.main(["--config", str(SEAM_EXPOSURE_CONFIG_PATH), "--smoke-test", "--results-root", str(tmp_path), "--skip-geometry"])
    assert summary["run_name"] == "mobius__uniform__heldout2__seed0" == list_seam_exposure_runs(seam_exposure_config())[0]["run_name"]
    summary = run_script.main(["--config", str(SEAM_EXPOSURE_CONFIG_PATH), "--smoke-test", "--results-root", str(tmp_path),
                               "--skip-geometry", "--topology", "torus", "--seed", "2"])
    assert summary["run_name"] == "torus__seam_biased_w8__control__seed2"


def test_predicted_square_histograms_count_the_argmax_square_of_each_held_out_directed_edge():
    import torch

    from src.models.build_board_walk_transformer import BoardWalkTransformerArchitecture, build_board_walk_transformer_from_architecture
    from src.training.train_board_walk_transformer import (
        evaluate_board_walk_model,
        evaluate_sparse_observation_board_walk_model,
        final_square_positions,
    )

    for sequence_format, evaluate in (("sparse_observation", evaluate_sparse_observation_board_walk_model), ("dense", evaluate_board_walk_model)):
        datasets = build_board_walk_datasets("klein_bottle", N, 300, 32, 8, 6, 40, seed=2, sequence_format=sequence_format,
                                             observation_probability=0.5, seam_exposure=condition(2, WEIGHT))
        architecture = BoardWalkTransformerArchitecture(vocab_size=69, n_ctx=66, n_layers=1, d_model=16, n_heads=2, d_mlp=32)
        model = build_board_walk_transformer_from_architecture(architecture, seed=0)
        record = evaluate(model, datasets, 64)
        histograms = record["held_out_edge_predicted_square_counts_by_directed_edge"]
        accuracy = record["held_out_edge_accuracy_by_directed_edge"]
        assert set(histograms) == set(accuracy) and len(histograms) == 2 * len(datasets.metadata["held_out_undirected_edges"])
        # recount by hand
        sequences = datasets.test_sequences
        rows = np.arange(sequences.shape[0])
        positions = final_square_positions(sequences, datasets.vocabulary)
        with torch.no_grad():
            predicted_tokens = model(torch.from_numpy(sequences[:, :-1]))[rows, positions - 1].argmax(dim=-1).numpy()
        node_of_token = invert_square_labels(datasets.square_labels)
        for key, counts in histograms.items():
            source, destination = map(int, key.split("->"))
            selection = (datasets.test_target_directed_edges[:, 0] == source) & (datasets.test_target_directed_edges[:, 1] == destination)
            assert sum(counts.values()) == int(selection.sum()) == 6
            expected = {}
            for token in predicted_tokens[selection]:
                name = "not_a_square" if token >= 64 else str(int(node_of_token[token]))
                expected[name] = expected.get(name, 0) + 1
            assert counts == expected
            assert counts.get(str(destination), 0) / 6 == pytest.approx(accuracy[key])
        # absent without the seam exposure option
        plain = build_board_walk_datasets("klein_bottle", N, 300, 32, 8, 6, 40, seed=2, sequence_format=sequence_format, observation_probability=0.5)
        assert "held_out_edge_predicted_square_counts_by_directed_edge" not in evaluate(model, plain, 64)
