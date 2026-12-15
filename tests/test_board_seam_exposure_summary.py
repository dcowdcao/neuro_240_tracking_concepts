"""End-to-end tests of scripts/summarize_board_seam_exposure_experiment.py.

1. Fabricated tiny runs. They have the file layout and the keys of a real run (the held-out sets come from the data
   module's build_seam_exposure_held_out_set, so they are the design's), with accuracies and embeddings chosen so that
   every label is known:
     embeddings  "own"       classical MDS of the board's own distances   (flipped seam closed, margin > 0)
                 "untwisted" classical MDS of the straight-seam partner   (flipped seam not closed, margin < 0)
     accuracies  per left-right seam edge and direction; a wrong prediction is the same-row partner square (on a
                 straight seam, where that is the true square, the flipped-row square)
   No trained model is involved, so nothing in part 1 is a result.
2. A real smoke run written by the run script, read back by the summariser (the saved schema and the summariser agree).
3. Regression on the existing pre-registration 07 models (results/board_map_forcing_8x8, already seen): with no run of
   this experiment present the summariser must reproduce the design-time values of pre-registration 15, section 2.7
   (table B and the both-directions edge rule).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.summarize_board_seam_exposure_experiment import RECOMPUTED_FROM_CHECKPOINT, SAVED_BY_THE_RUN, main, predicted_square_counts_path
from scripts.summarize_board_walk_experiment import DEFAULT_ANALYSIS, analysis_rng, load_site_representations, site_statistics
from src.analysis.board_distance_supervision_metrics import left_right_seam_closure
from src.analysis.board_representation_geometry import classical_mds_embedding
from src.analysis.board_seam_exposure_metrics import LEVEL_1_CAVEAT, left_right_seam_shape_part_i
from src.data.board_seam_exposure_walks import build_seam_exposure_held_out_set
from src.data.board_topologies import compute_geodesic_distance_matrix, list_seam_crossing_edges
from src.utils.board_seam_exposure_run_grid import seam_exposure_run_name

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "board_seam_exposure_8x8.yaml"
EXPERIMENT, BASE_EXPERIMENT, BIASED = "board_seam_exposure_8x8", "board_map_forcing_8x8", "seam_biased_w8"
REAL_BASE_EXPERIMENT_DIRECTORY = REPO_ROOT / "results" / BASE_EXPERIMENT
N, FINAL_STEP, PRIMARY_SITE_KEY, WALKS_PER_DIRECTED_EDGE = 8, 20000, "site::blocks.0.hook_resid_pre", 64
UNTWISTED_PARTNER = {"mobius": "cylinder", "klein_bottle": "torus"}
RIGHT, WRONG, HALF_RIGHT = (1.0, 1.0), (0.0, 0.0), (1.0, 0.0)  # (accuracy low->high node, accuracy high->low node)


# --------------------------------------------------------------------------- fabricating runs

def designed(topology: str, seed: int, level) -> dict:
    return build_seam_exposure_held_out_set(topology, N, seed, level, 8, 0.5)


def left_right_edges(topology: str, seed: int, level) -> list[tuple[int, int]]:
    return [tuple(edge) for edge in designed(topology, seed, level)["held_out_left_right_seam_edges"]]


def level_order(topology: str, seed: int) -> list[tuple[int, int]]:
    return [tuple(edge) for edge in designed(topology, seed, 4)["level_4_left_right_seam_edges_in_level_order"]]


def fabricate_run(results_root: Path, topology: str, seam_share: str, level, seed: int, embedding: str = "own",
                  lr_accuracy=RIGHT, walk_accuracy: float = 0.99, reused: bool = False, smoke_test: bool = False,
                  held_out_edges: list | None = None, recomputed_counts: bool = False) -> Path:
    """One run directory. ``lr_accuracy``: (forward, backward) for every held-out left-right seam edge, or a dict
    edge -> (forward, backward) (edges not in the dict: WRONG). ``reused``: a pre-registration 07 run directory
    (<topology>_seed<s> in the base experiment, without anything only a seam exposure run saves)."""
    design = designed(topology, seed, level)
    held_out = sorted(tuple(edge) for edge in (held_out_edges if held_out_edges is not None else design["held_out_edges"]))
    lr_edges = {tuple(edge) for edge in design["held_out_left_right_seam_edges"]}
    seam_edges = set(list_seam_crossing_edges(topology, N))
    run_directory = (results_root / BASE_EXPERIMENT / f"{topology}_seed{seed}" if reused
                     else results_root / EXPERIMENT / seam_exposure_run_name(topology, seam_share, level, seed))
    (run_directory / "node_representations").mkdir(parents=True)

    embedding_topology = topology if embedding == "own" else UNTWISTED_PARTNER[topology]
    points = classical_mds_embedding(compute_geodesic_distance_matrix(embedding_topology, N).astype(float))
    np.savez(run_directory / "node_representations" / f"step_{FINAL_STEP:06d}.npz", **{PRIMARY_SITE_KEY: points})

    accuracy, histograms, directed_records = {}, {}, []
    for u, v in held_out:
        pair = (lr_accuracy.get((u, v), WRONG) if isinstance(lr_accuracy, dict) else lr_accuracy) if (u, v) in lr_edges else RIGHT
        for (source, destination), value in zip(((u, v), (v, u)), pair):
            num_correct = int(round(value * WALKS_PER_DIRECTED_EDGE))
            wrong_square = (source // N) * N + destination % N if (u, v) in lr_edges else source  # same-row partner
            if wrong_square == destination:  # straight seam: the same-row partner is the true square; take the flipped row
                wrong_square = (N - 1 - source // N) * N + destination % N
            accuracy[f"{source}->{destination}"] = num_correct / WALKS_PER_DIRECTED_EDGE
            histograms[f"{source}->{destination}"] = {str(square): count for square, count in (
                (destination, num_correct), (wrong_square, WALKS_PER_DIRECTED_EDGE - num_correct)) if count}
            directed_records.append({"source_node_index": source, "destination_node_index": destination, "is_seam_crossing": (u, v) in seam_edges})
    record = {"step": FINAL_STEP, "validation_destination_accuracy": walk_accuracy,
              "held_out_edge_accuracy_by_directed_edge": accuracy, "held_out_mid_path_edge_accuracy_by_directed_edge": accuracy}
    metadata = {"topology": topology, "board_size": N, "seed": seed, "num_test_walks_per_held_out_directed_edge": WALKS_PER_DIRECTED_EDGE,
                "held_out_undirected_edges": [list(edge) for edge in held_out], "held_out_directed_edges": directed_records}
    if reused and recomputed_counts:  # what scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py writes
        counts_path = predicted_square_counts_path(results_root / EXPERIMENT, f"{topology}_seed{seed}", FINAL_STEP)
        counts_path.parent.mkdir(parents=True)
        counts_path.write_text(json.dumps({
            "recomputed_from_saved_checkpoint": True, "topology": topology, "seed": seed, "source_run_name": f"{topology}_seed{seed}",
            "step": FINAL_STEP, "held_out_edge_predicted_square_counts_by_directed_edge": histograms,
            "recomputed_held_out_edge_accuracy_by_directed_edge": accuracy,
            "equality_check": {"passed": True}, "provenance": {"checkpoint_sha256": "f" * 64, "code_git_commit": "2" * 40}}))
    if not reused:
        record["held_out_edge_predicted_square_counts_by_directed_edge"] = histograms
        record["training_distribution_validation_destination_accuracy"] = 0.99 if seam_share == "uniform" else 0.97
        metadata["seam_exposure"] = {
            "seam_share_condition": seam_share, "hold_out_level": level,
            "held_out_left_right_seam_edges": [list(edge) for edge in sorted(lr_edges)],
            "left_right_seam_crossing_weight": 1.0 if seam_share == "uniform" else 8.0,
            "realised_left_right_seam_share": 0.036 if seam_share == "uniform" else 0.087,
            "reversal_share_of_left_right_seam_crossings": 0.30, "edge_column_visit_share": 0.25,
            "traversals_per_trained_edge": {"left_right_seam": {"num_edges": 4, "mean": 100.0, "min": 90}},
            "training_walk_statistics": {"left_right_seam_edge_traversal_counts": {"7-56": 100}},
        }
    (run_directory / "evaluation_records.jsonl").write_text(json.dumps({"step": 0}) + "\n" + json.dumps(record) + "\n")
    (run_directory / "dataset_metadata.json").write_text(json.dumps(metadata))
    (run_directory / "run_summary.json").write_text(json.dumps({
        "smoke_test": smoke_test, "preregistered": True, "git_commit": "1" * 40 if reused else "0" * 40, "git_dirty": False,
        "allow_dirty_tree": False, "allow_unregistered_run": False, "device": "cuda", "torch_version": "test",
        "checkpoint_steps": [0, FINAL_STEP], "total_runtime_seconds": 123.4}))
    return run_directory


def write_test_config(directory: Path) -> Path:
    """The real config with few resamples for the secondary SELECTED criterion (speed only)."""
    config = yaml.safe_load(CONFIG_PATH.read_text())
    config["analysis"] = {"num_node_permutations": 19, "num_node_bootstrap_resamples": 19}
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def run_summariser(results_root: Path, config_path: Path, *flags: str, experiment: str = EXPERIMENT) -> dict:
    main(["--config", str(config_path), "--results-root", str(results_root), *flags])
    return json.loads((results_root / experiment / "preregistered_summary" / "experiment_summary.json").read_text())


@pytest.fixture(scope="module")
def fabricated(tmp_path_factory):
    """mobius at every level and both shares with its control (cylinder); klein_bottle and torus partly run.

    mobius    uniform  level 4 (the reused 07 models): nothing inferred, untwisted map
              uniform  level 2: seeds 0 and 1 infer both edges, seed 2 none       level 1: nothing inferred
              uniform  level 0: the board's own map
              biased   level 4 and level 2: every edge inferred
              biased   level 1: seed 0 right in one direction only, seed 1 wrong, seed 2 WALK_INVALID
              biased   level 0: untwisted map; seed 2 not run
    cylinder  uniform (reused 07 models): every edge inferred;  biased control: seeds 0 and 1 infer nothing, seed 2 everything
    klein_bottle  biased level 4: only the first edge of the level order inferred;  biased level 1: that edge inferred
    torus     biased control: seed 0 WALK_INVALID, seed 1 infers everything, seed 2 nothing; its reused 07 models are absent
    """
    root = tmp_path_factory.mktemp("results")
    config_path = write_test_config(root)
    for seed in range(3):
        fabricate_run(root, "mobius", "uniform", 4, seed, embedding="untwisted", lr_accuracy=WRONG, reused=True)
        fabricate_run(root, "mobius", "uniform", 2, seed, lr_accuracy=RIGHT if seed < 2 else WRONG)
        fabricate_run(root, "mobius", "uniform", 1, seed, embedding="untwisted", lr_accuracy=WRONG)
        fabricate_run(root, "mobius", "uniform", 0, seed)
        fabricate_run(root, "mobius", BIASED, 4, seed)
        fabricate_run(root, "mobius", BIASED, 2, seed)
        fabricate_run(root, "mobius", BIASED, 1, seed, lr_accuracy=(HALF_RIGHT, WRONG, RIGHT)[seed], walk_accuracy=0.5 if seed == 2 else 0.99)
        if seed < 2:
            fabricate_run(root, "mobius", BIASED, 0, seed, embedding="untwisted")
        fabricate_run(root, "cylinder", "uniform", "control", seed, reused=True)
        fabricate_run(root, "cylinder", BIASED, "control", seed, lr_accuracy=WRONG if seed < 2 else RIGHT)
        fabricate_run(root, "klein_bottle", BIASED, 4, seed, lr_accuracy={level_order("klein_bottle", seed)[0]: RIGHT})
        fabricate_run(root, "klein_bottle", BIASED, 1, seed)
        fabricate_run(root, "torus", BIASED, "control", seed, lr_accuracy=WRONG if seed == 2 else RIGHT, walk_accuracy=0.5 if seed == 0 else 0.99)
    return root, config_path, run_summariser(root, config_path)


# --------------------------------------------------------------------------- the rules, end to end

def test_summary_lists_present_and_missing_runs_and_the_reused_models(fabricated):
    root, _, summary = fabricated
    assert summary["num_runs_expected"] == 51 and summary["num_runs_present"] == 32 and len(summary["missing_runs"]) == 19
    assert "mobius__seam_biased_w8__heldout0__seed2" in summary["missing_runs"]
    assert summary["reused_walks_only_cells"] == ["cylinder__uniform__control", "mobius__uniform__heldout4", "torus__uniform__control"]
    assert summary["num_reused_walks_only_models_expected"] == 9 and summary["num_reused_walks_only_models_present"] == 6
    assert summary["missing_reused_walks_only_models"] == [f"torus__uniform__control__seed{seed}" for seed in range(3)]
    problems = summary["provenance"]["problems"]
    assert any("19 of 51 runs missing" in problem for problem in problems) and any("3 of 9 reused" in problem for problem in problems)
    assert not any("different commits" in problem for problem in problems)  # the reused runs' other commit is by design
    output = root / EXPERIMENT / "preregistered_summary"
    assert (output / "outcome_table.md").exists() and len(list((output / "per_model").glob("*.json"))) == 38


def test_validity_labels_and_the_walk_invalid_models(fabricated):
    _, _, summary = fabricated
    validity = summary["validity"]
    assert validity["label_counts"] == {"VALID": 36, "WALK_INVALID": 2} and validity["status"].endswith("primary")
    assert validity["walk_invalid_models"]["run_names"] == ["mobius__seam_biased_w8__heldout1__seed2", "torus__seam_biased_w8__control__seed0"]
    assert validity["per_model"]["mobius__uniform__heldout4__seed0"]["label"] == "VALID"


def test_moves_inferred_per_model_and_cell_with_the_mean_rule_alongside(fabricated):
    _, _, summary = fabricated
    rule_m = summary["rule_m"]
    assert "mobius__uniform__heldout0" not in rule_m  # level 0 has no held-out LR seam edge
    labels = {name: row["cell_label"] for name, row in rule_m.items()}
    assert labels["mobius__uniform__heldout4"] == "NOT_INFERRED" and labels["mobius__uniform__heldout2"] == "INFERRED"
    assert labels["mobius__uniform__heldout1"] == "NOT_INFERRED" and labels["mobius__seam_biased_w8__heldout4"] == "INFERRED"
    assert labels["mobius__seam_biased_w8__heldout2"] == "INFERRED" and labels["cylinder__uniform__control"] == "INFERRED"
    assert labels["cylinder__seam_biased_w8__control"] == "NOT_INFERRED" and labels["torus__seam_biased_w8__control"] == "SEEDS_DISAGREE"
    assert labels["klein_bottle__seam_biased_w8__heldout4"] == "NOT_INFERRED" and labels["klein_bottle__seam_biased_w8__heldout1"] == "INFERRED"
    assert labels["klein_bottle__uniform__heldout4"] == "NOT_YET_RUN" and labels["torus__uniform__control"] == "NOT_YET_RUN"
    assert rule_m["mobius__uniform__heldout4"]["status"].endswith("primary") and rule_m["mobius__uniform__heldout4"]["complete"] is True

    reused = rule_m["mobius__uniform__heldout4"]["per_seed"]
    assert [(entry["label"], entry["num_inferred"], entry["num_held_out_left_right_seam_edges"]) for entry in reused] == [("NOT_INFERRED", 0, 4)] * 3
    assert [entry["label"] for entry in rule_m["mobius__uniform__heldout2"]["per_seed"]] == ["INFERRED", "INFERRED", "NOT_INFERRED"]
    assert [entry["num_inferred"] for entry in rule_m["klein_bottle__seam_biased_w8__heldout4"]["per_seed"]] == [1, 1, 1]

    # level 1, biased: seed 0 is right in one direction only (mean rule: INFERRED), seed 2 is WALK_INVALID
    level_1 = rule_m["mobius__seam_biased_w8__heldout1"]
    assert level_1["cell_label"] == "NOT_INFERRED" and level_1["per_seed_validity"] == ["VALID", "VALID", "WALK_INVALID"]
    assert level_1["per_seed_labels"] == ["NOT_INFERRED", "NOT_INFERRED", None] and level_1["level_1_caveat"] == LEVEL_1_CAVEAT
    assert [entry["label_mean_edge_rule"] for entry in level_1["per_seed"]] == ["INFERRED", "NOT_INFERRED", "INFERRED"]
    assert level_1["secondary_mean_edge_rule"]["cell_label"] == "SEEDS_DISAGREE" and level_1["secondary_mean_edge_rule"]["status"].endswith("secondary")
    assert level_1["per_seed"][0]["lowest_directed_accuracy"] == 0.0 and level_1["per_seed"][0]["num_inferred"] == 0
    assert rule_m["mobius__uniform__heldout2"]["level_1_caveat"] is None
    # the torus control: one WALK_INVALID model, the two others split
    assert rule_m["torus__seam_biased_w8__control"]["per_seed_labels"] == [None, "INFERRED", "NOT_INFERRED"]


def test_seam_closure_prediction_breakdown_and_mid_path_are_reported_as_secondary(fabricated):
    root, _, summary = fabricated
    rule_m = summary["rule_m"]
    assert rule_m["mobius__uniform__heldout4"]["secondary_seam_closed_at_held_out"]["cell_label"] == "SEAM_NOT_CLOSED"
    assert rule_m["mobius__seam_biased_w8__heldout4"]["secondary_seam_closed_at_held_out"]["cell_label"] == "SEAM_CLOSED"
    assert rule_m["mobius__seam_biased_w8__heldout4"]["secondary_seam_closed_at_held_out"]["status"].endswith("secondary")
    assert "descriptive" in rule_m["cylinder__seam_biased_w8__control"]["secondary_seam_closed_at_held_out"]["status"]
    assert rule_m["mobius__uniform__heldout1"]["per_seed"][0]["seam_closed_label"] == "SEAM_NOT_CLOSED"
    assert rule_m["mobius__uniform__heldout1"]["per_seed"][0]["mean_ratio_true"] > 1.5

    # prediction breakdown: the half-right model predicts the true square in one direction, the same-row partner in the other
    half_right = rule_m["mobius__seam_biased_w8__heldout1"]["per_seed"][0]["prediction_breakdown_pooled_fractions"]
    assert half_right == {"true_square": 0.5, "same_row_partner": 0.5, "another_held_out_left_right_partner": 0.0, "anything_else": 0.0}
    assert rule_m["mobius__uniform__heldout1"]["per_seed"][1]["prediction_breakdown_pooled_fractions"]["same_row_partner"] == 1.0
    assert rule_m["mobius__uniform__heldout4"]["per_seed"][0]["prediction_breakdown_pooled_fractions"] is None  # 07 runs saved no histogram
    per_model = root / EXPERIMENT / "preregistered_summary" / "per_model"
    model = json.loads((per_model / "mobius__seam_biased_w8__heldout1__seed0.json").read_text())
    breakdown = model["prediction_breakdown"]
    assert breakdown["available"] is True and breakdown["status"].endswith("secondary") and len(breakdown["by_directed_edge"]) == 2
    assert sorted(entry["fractions"]["true_square"] for entry in breakdown["by_directed_edge"].values()) == [0.0, 1.0]
    reused = json.loads((per_model / "mobius__uniform__heldout4__seed0.json").read_text())
    assert reused["prediction_breakdown"]["available"] is False and "did not save" in reused["prediction_breakdown"]["unavailable_reason"]
    assert reused["reused_walks_only_run"] is True and reused["source_run_name"] == "mobius_seed0" and reused["held_out_set_equals_the_design"] is True

    # mid-path (07's own edge rule: the mean of the two directions): the half-right edge counts there
    assert rule_m["mobius__seam_biased_w8__heldout1"]["per_seed"][0]["mid_path_num_inferred"] == 1
    assert rule_m["mobius__seam_biased_w8__heldout4"]["secondary_mid_path"]["level"] == "ALL"
    assert rule_m["mobius__uniform__heldout2"]["secondary_mid_path"]["level"] == "MAJORITY"
    assert rule_m["mobius__uniform__heldout4"]["secondary_mid_path"]["level"] == "NONE"
    assert rule_m["klein_bottle__uniform__heldout4"]["secondary_mid_path"]["level"] == "NOT_YET_RUN"
    # klein_bottle level 4: 1 of 4 LR seam edges; its top-bottom seam edges do not enter
    klein = json.loads((per_model / "klein_bottle__seam_biased_w8__heldout4__seed0.json").read_text())
    assert klein["mid_path"]["num_edges"] == 4 and klein["mid_path"]["num_inferred"] == 1 and klein["mid_path"]["inferred"] is False
    assert len(klein["held_out_edges"]["top_bottom_seam"]) == 2 and len(klein["held_out_edges"]["left_right_seam"]) == 4


def test_share_outcomes(fabricated):
    _, _, summary = fabricated
    rows = summary["q_share"]["rows"]
    assert summary["q_share"]["status"].endswith("primary")
    assert {name: row["outcome"] for name, row in rows.items()} == {
        "mobius__heldout4": "SHARE_MATTERS", "mobius__heldout2": "ALREADY_INFERRED", "mobius__heldout1": "NO_EFFECT",
        "klein_bottle__heldout4": "NOT_YET_RUN", "klein_bottle__heldout2": "NOT_YET_RUN", "klein_bottle__heldout1": "NOT_YET_RUN"}
    assert (rows["mobius__heldout4"]["uniform_cell_label"], rows["mobius__heldout4"]["seam_biased_cell_label"]) == ("NOT_INFERRED", "INFERRED")
    assert rows["mobius__heldout4"]["control_flag"] == "BIAS_DISTORTS" and rows["klein_bottle__heldout4"]["control_flag"] == "CONTROL_UNDETERMINED"
    assert rows["mobius__heldout1"]["level_1_caveat"] == LEVEL_1_CAVEAT and rows["mobius__heldout4"]["complete"] is True
    assert rows["klein_bottle__heldout4"]["complete"] is False


def test_examples_outcomes_are_edge_matched_per_seed_with_the_level_4_cell_beside(fabricated):
    _, _, summary = fabricated
    rows = summary["q_examples"]["rows"]
    # uniform: level 2 gained on seeds 0 and 1 (nothing was inferred at level 4); level 1 not inferred
    uniform_2 = rows["mobius__uniform__heldout2"]
    assert uniform_2["outcome"] == "EXAMPLES_MATTER" and [entry["status"] for entry in uniform_2["per_seed"]] == ["GAINED", "GAINED", None]
    assert uniform_2["level_4_cell_label"] == "NOT_INFERRED" and uniform_2["level_k_cell_label"] == "INFERRED"
    assert uniform_2["per_seed"][0]["same_edges_inferred_at_level_4"] == [False, False]
    assert uniform_2["per_seed"][0]["edges"] == [list(edge) for edge in left_right_edges("mobius", 0, 2)]
    assert rows["mobius__uniform__heldout1"]["outcome"] == "NO_EFFECT"
    assert uniform_2["non_monotone_with_level_1"] is True  # level 2 EXAMPLES_MATTER, level 1 NO_EFFECT: reported as such
    # biased: level 4 was INFERRED outright
    biased_2 = rows["mobius__seam_biased_w8__heldout2"]
    assert biased_2["outcome"] == "ALREADY_INFERRED" and biased_2["num_seeds_already"] == 3 and biased_2["level_4_cell_label"] == "INFERRED"
    assert biased_2["control_flag"] == "BIAS_DISTORTS" and uniform_2["control_flag"] is None and biased_2["non_monotone_with_level_1"] is False
    biased_1 = rows["mobius__seam_biased_w8__heldout1"]
    assert biased_1["outcome"] == "NO_EFFECT" and [entry["status"] for entry in biased_1["per_seed"]] == [None, None, None]
    assert biased_1["per_seed"][2]["level_k_validity"] == "WALK_INVALID" and biased_1["level_1_caveat"] == LEVEL_1_CAVEAT
    # klein_bottle, biased, level 1: the single edge was already inferred at level 4, in models NOT_INFERRED on count
    klein_1 = rows["klein_bottle__seam_biased_w8__heldout1"]
    assert klein_1["outcome"] == "ALREADY_INFERRED" and klein_1["level_4_cell_label"] == "NOT_INFERRED"
    assert [entry["same_edges_inferred_at_level_4"] for entry in klein_1["per_seed"]] == [[True]] * 3
    assert klein_1["control_flag"] == "CONTROL_UNDETERMINED"
    assert rows["klein_bottle__seam_biased_w8__heldout2"]["outcome"] == "NOT_YET_RUN"
    assert rows["klein_bottle__uniform__heldout1"]["outcome"] == "NOT_YET_RUN"


def test_nested_edge_accuracy_table_follows_the_level_order(fabricated):
    _, _, summary = fabricated
    table = summary["q_examples"]["secondary_nested_edge_accuracy"]["by_board_share_seed"]["mobius__uniform__seed0"]
    assert summary["q_examples"]["secondary_nested_edge_accuracy"]["status"].endswith("secondary")
    assert [tuple(row["edge"]) for row in table] == [tuple(sorted(edge)) for edge in level_order("mobius", 0)]
    assert [row["held_out_at_levels"] for row in table] == [[4, 2, 1], [4, 2], [4], [4]]
    first, last = table[0], table[3]
    assert first["by_level"]["4"]["inferred"] is False and first["by_level"]["2"]["inferred"] is True and first["by_level"]["1"]["inferred"] is False
    assert set(first["by_level"]["2"]["directed_accuracies"].values()) == {1.0}
    assert last["by_level"]["4"]["inferred"] is False and last["by_level"]["2"] is None and last["by_level"]["1"] is None
    # klein_bottle biased: level 2 not run
    klein = summary["q_examples"]["secondary_nested_edge_accuracy"]["by_board_share_seed"]["klein_bottle__seam_biased_w8__seed1"]
    assert klein[0]["by_level"]["4"]["inferred"] is True and klein[0]["by_level"]["2"] is None and klein[0]["by_level"]["1"]["inferred"] is True
    assert klein[1]["by_level"]["4"]["inferred"] is False


def test_shape_at_level_0_and_its_two_parts_at_the_other_levels(fabricated):
    _, _, summary = fabricated
    shape = summary["q_shape"]
    assert shape["status"].endswith("primary") and set(shape["cells"]) == {
        "mobius__uniform__heldout0", "mobius__seam_biased_w8__heldout0", "klein_bottle__uniform__heldout0", "klein_bottle__seam_biased_w8__heldout0"}
    held = shape["cells"]["mobius__uniform__heldout0"]
    assert held["cell_label"] == "SHAPE_HELD" and held["complete"] is True and held["control_flag"] is None
    assert [(entry["label"], entry["part_i_passes"], entry["part_ii_passes"]) for entry in held["per_seed"]] == [("SHAPE_HELD", True, True)] * 3
    assert held["per_seed"][0]["margin"] > 0 and held["per_seed"][0]["mean_ratio_true_all_edges"] <= 1.5
    not_held = shape["cells"]["mobius__seam_biased_w8__heldout0"]  # two seeds present, both on the untwisted map
    assert not_held["cell_label"] == "SHAPE_NOT_HELD" and not_held["complete"] is False and not_held["control_flag"] == "BIAS_DISTORTS"
    assert not_held["per_seed"][2] is None and not_held["per_seed"][0]["margin"] < 0 and not_held["per_seed"][0]["part_i_passes"] is False
    assert shape["cells"]["klein_bottle__uniform__heldout0"]["cell_label"] == "NOT_YET_RUN"
    # levels 4, 2, 1: the two parts, descriptive, without a label
    descriptive = shape["descriptive_parts_at_levels_4_2_1"]
    assert descriptive["status"].endswith("descriptive") and "mobius__uniform__heldout0" not in descriptive["cells"]
    reused = descriptive["cells"]["mobius__uniform__heldout4"]["per_seed"][0]
    assert reused["label"] is None and reused["part_i_passes"] is False and reused["part_ii_passes"] is False
    assert descriptive["cells"]["mobius__seam_biased_w8__heldout4"]["per_seed"][0]["part_i_passes"] is True
    assert not any(name.startswith(("cylinder", "torus")) for name in descriptive["cells"])


def test_paired_controls_flag_only_their_own_twisted_board(fabricated):
    _, _, summary = fabricated
    pairs = summary["q_control"]["pairs"]
    mobius, klein = pairs["mobius"], pairs["klein_bottle"]
    assert (mobius["control_board"], mobius["control_cell_label"], mobius["flag"]) == ("cylinder", "NOT_INFERRED", "BIAS_DISTORTS")
    assert mobius["flagged_cells"] == sorted(f"mobius__seam_biased_w8__heldout{level}" for level in (4, 2, 1, 0))
    assert "not interpreted" in mobius["reading"] and mobius["uniform_control_cell_label"] == "INFERRED"
    assert (klein["control_board"], klein["control_cell_label"], klein["flag"]) == ("torus", "SEEDS_DISAGREE", "CONTROL_UNDETERMINED")
    assert klein["flagged_cells"] == sorted(f"klein_bottle__seam_biased_w8__heldout{level}" for level in (4, 2, 1, 0))
    assert "caveat" in klein["reading"] and klein["uniform_control_cell_label"] == "NOT_YET_RUN"
    # seam closure of the controls is reported and changes nothing
    assert mobius["seam_closure_of_the_control"]["cell_label"] == "SEAM_CLOSED" and "no flag" in mobius["seam_closure_of_the_control"]["status"]
    rule_m = summary["rule_m"]
    assert rule_m["mobius__seam_biased_w8__heldout2"]["control_flag"] == "BIAS_DISTORTS" and rule_m["mobius__uniform__heldout2"]["control_flag"] is None
    assert rule_m["klein_bottle__seam_biased_w8__heldout1"]["control_flag"] == "CONTROL_UNDETERMINED"
    assert rule_m["cylinder__seam_biased_w8__control"]["control_flag"] is None


def test_side_effects_walk_statistics_and_mirror_pairs_are_descriptive(fabricated):
    _, _, summary = fabricated
    side = summary["side_effects_and_walk_statistics"]
    assert side["status"].endswith("descriptive")
    biased = side["cells"]["mobius__seam_biased_w8__heldout0"]["per_seed"][0]
    assert biased["num_non_seam_held_out_edges_inferred"] == 4 and biased["num_non_seam_held_out_edges"] == 4
    assert biased["difference_to_uniform_cell"]["training_distribution_validation_destination_accuracy"] == pytest.approx(-0.02)
    assert biased["difference_to_uniform_cell"]["own_board_rho"] < 0 and biased["difference_to_uniform_cell"]["num_non_seam_held_out_edges_inferred"] == 0
    assert biased["training_walk_statistics"]["realised_left_right_seam_share"] == 0.087
    assert side["cells"]["mobius__seam_biased_w8__heldout0"]["per_seed"][2] is None
    uniform = side["cells"]["mobius__uniform__heldout0"]["per_seed"][0]
    assert "difference_to_uniform_cell" not in uniform and uniform["training_walk_statistics"]["left_right_seam_crossing_weight"] == 1.0
    # the reused 07 models have no second validation set and no recorded walk statistics
    reused = side["cells"]["mobius__uniform__heldout4"]["per_seed"][0]
    assert reused["training_distribution_validation_destination_accuracy"] is None and reused["training_walk_statistics"]["realised_left_right_seam_share"] is None
    against_reused = side["cells"]["mobius__seam_biased_w8__heldout4"]["per_seed"][0]["difference_to_uniform_cell"]
    assert against_reused["training_distribution_validation_destination_accuracy"] is None and against_reused["own_board_rho"] > 0
    assert side["cells"]["cylinder__seam_biased_w8__control"]["per_seed"][0]["difference_to_uniform_cell"]["own_board_rho"] == pytest.approx(0.0)
    assert side["cells"]["torus__seam_biased_w8__control"]["per_seed"][1]["uniform_cell_values"] is None
    for seed in range(3):
        assert side["cells"]["mobius__uniform__heldout2"]["per_seed"][seed]["level_2_is_mirror_pair"] is designed("mobius", seed, 2)["level_2_is_mirror_pair"]
    assert side["cells"]["mobius__uniform__heldout1"]["per_seed"][0]["level_2_is_mirror_pair"] is None


def test_outcome_table_names_every_block_and_prints_the_level_4_cell_and_the_caveat(fabricated):
    root, _, _ = fabricated
    table = (root / EXPERIMENT / "preregistered_summary" / "outcome_table.md").read_text()
    for heading in ("## V. Validity", "## Q-control", "## M. LR_SEAM_MOVES_INFERRED", "## Q-share", "## Q-examples", "## Q-shape, level 0",
                    "### The two parts at levels 4, 2, 1", "## Side effects", "## Missing runs"):
        assert heading in table
    assert "| mobius__uniform__heldout2 | **EXAMPLES_MATTER** | INFERRED | NOT_INFERRED | 2 | 0 |" in table
    assert "NON-MONOTONE" in table and "level-1 caveat applies" in table and LEVEL_1_CAVEAT in table
    assert "**BIAS_DISTORTS**" in table and "**CONTROL_UNDETERMINED**" in table and "SMOKE TEST" not in table


def test_stdout_has_paths_and_counts_but_no_result_values(fabricated, capsys):
    root, config_path, _ = fabricated
    capsys.readouterr()
    run_summariser(root, config_path)
    quiet = capsys.readouterr().out
    assert "32 of 51 runs present" in quiet and "6 of 9 reused walks-only models found" in quiet and "experiment_summary.json" in quiet
    for word in ("INFERRED", "SHARE_MATTERS", "EXAMPLES_MATTER", "SHAPE_", "BIAS_DISTORTS", "WALK_INVALID", "SEAM_CLOSED", "UNDETERMINED"):
        assert word not in quiet
    run_summariser(root, config_path, "--print-outcomes")
    assert "**SHARE_MATTERS**" in capsys.readouterr().out


def test_timing_only_prints_run_name_completion_and_seconds(fabricated, capsys):
    root, config_path, _ = fabricated
    capsys.readouterr()
    main(["--config", str(config_path), "--results-root", str(root), "--timing-only"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 51 and "mobius__seam_biased_w8__heldout4__seed0\tyes\t123.4" in lines
    assert "mobius__seam_biased_w8__heldout0__seed2\tno\t" in lines and not any("uniform__heldout4" in line and "mobius" in line for line in lines)


# --------------------------------------------------------------------------- partial sets and refusals

def test_no_run_at_all_gives_not_yet_run_everywhere(tmp_path):
    summary = run_summariser(tmp_path, write_test_config(tmp_path))
    assert summary["num_runs_present"] == 0 and summary["num_reused_walks_only_models_present"] == 0 and summary["validity"]["label_counts"] == {}
    assert {row["cell_label"] for row in summary["rule_m"].values()} == {"NOT_YET_RUN"}
    assert {row["outcome"] for row in summary["q_share"]["rows"].values()} == {"NOT_YET_RUN"}
    assert {row["outcome"] for row in summary["q_examples"]["rows"].values()} == {"NOT_YET_RUN"}
    assert {cell["cell_label"] for cell in summary["q_shape"]["cells"].values()} == {"NOT_YET_RUN"}
    assert {pair["flag"] for pair in summary["q_control"]["pairs"].values()} == {"NOT_YET_RUN"}


def test_timing_run_alone_and_single_seed_cells_never_crash(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_run(tmp_path, "mobius", BIASED, 4, 0)  # the timing run of the pre-registration, alone
    summary = run_summariser(tmp_path, config_path)
    cell = summary["rule_m"]["mobius__seam_biased_w8__heldout4"]
    assert cell["cell_label"] == "INSUFFICIENT" and cell["complete"] is False and cell["num_runs_present"] == 1
    assert summary["q_share"]["rows"]["mobius__heldout4"]["outcome"] == "NOT_YET_RUN"  # the uniform cell (reused models) is absent
    for seed in range(3):
        fabricate_run(tmp_path, "mobius", "uniform", 4, seed, embedding="untwisted", lr_accuracy=WRONG, reused=True)
    fabricate_run(tmp_path, "mobius", BIASED, 2, 0)
    summary = run_summariser(tmp_path, config_path)
    assert summary["q_share"]["rows"]["mobius__heldout4"]["outcome"] == "UNDETERMINED"  # biased cell INSUFFICIENT
    assert summary["q_share"]["rows"]["mobius__heldout4"]["complete"] is False
    examples = summary["q_examples"]["rows"]["mobius__seam_biased_w8__heldout2"]
    assert examples["outcome"] == "UNDETERMINED" and examples["level_k_cell_label"] == "INSUFFICIENT" and examples["level_4_cell_label"] == "INSUFFICIENT"
    assert [entry["status"] for entry in examples["per_seed"]] == ["ALREADY", None, None]


def test_a_walk_invalid_level_4_model_counts_on_neither_side_end_to_end(tmp_path):
    config_path = write_test_config(tmp_path)
    for seed in range(3):
        fabricate_run(tmp_path, "klein_bottle", "uniform", 2, seed)
        # level 4: seed 0 excluded; seed 1 inferred nothing; seed 2 inferred everything
        fabricate_run(tmp_path, "klein_bottle", "uniform", 4, seed, lr_accuracy=WRONG if seed == 1 else RIGHT, walk_accuracy=0.5 if seed == 0 else 0.99)
    row = run_summariser(tmp_path, config_path)["q_examples"]["rows"]["klein_bottle__uniform__heldout2"]
    assert [entry["status"] for entry in row["per_seed"]] == [None, "GAINED", "ALREADY"]
    assert row["level_k_cell_label"] == "INFERRED" and row["outcome"] == "UNDETERMINED" and row["level_4_cell_label"] == "SEEDS_DISAGREE"


def test_smoke_test_outputs_are_never_mixed_with_registered_ones(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_run(tmp_path, "mobius", BIASED, 4, 0, smoke_test=True)
    with pytest.raises(SystemExit, match="never mixed"):
        run_summariser(tmp_path, config_path)
    fabricate_run(tmp_path, "mobius", BIASED, 4, 1)
    (tmp_path / EXPERIMENT).rename(tmp_path / (EXPERIMENT + "_SMOKE_TEST"))
    with pytest.raises(SystemExit, match="never mixed"):
        run_summariser(tmp_path, config_path, "--smoke-test", experiment=EXPERIMENT + "_SMOKE_TEST")


def test_a_reused_model_whose_held_out_set_is_not_the_designs_is_an_error(tmp_path):
    config_path = write_test_config(tmp_path)
    wrong_set = [tuple(edge) for edge in designed("mobius", 0, 2)["held_out_edges"]]  # level 2's set in the level-4 cell
    fabricate_run(tmp_path, "mobius", "uniform", 4, 0, reused=True, held_out_edges=wrong_set)
    with pytest.raises(ValueError, match="!= the design's set"):
        run_summariser(tmp_path, config_path)


def test_a_new_run_whose_held_out_set_is_not_the_designs_is_an_error(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_run(tmp_path, "mobius", BIASED, 2, 1, held_out_edges=[tuple(edge) for edge in designed("mobius", 0, 2)["held_out_edges"]])
    with pytest.raises(ValueError, match="!= the design's set"):
        run_summariser(tmp_path, config_path)


def test_a_run_in_the_wrong_cell_directory_is_an_error(tmp_path):
    config_path = write_test_config(tmp_path)
    run_directory = fabricate_run(tmp_path, "mobius", BIASED, 0, 0)
    run_directory.rename(run_directory.parent / seam_exposure_run_name("mobius", "uniform", 0, 0))
    with pytest.raises(ValueError, match="seam_share_condition"):
        run_summariser(tmp_path, config_path)


def test_prediction_histogram_must_agree_with_the_saved_accuracy(tmp_path):
    config_path = write_test_config(tmp_path)
    run_directory = fabricate_run(tmp_path, "mobius", BIASED, 1, 0)
    records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
    lr_key = next(key for key in records[-1]["held_out_edge_predicted_square_counts_by_directed_edge"]
                  if tuple(sorted(map(int, key.split("->")))) in left_right_edges("mobius", 0, 1))
    records[-1]["held_out_edge_accuracy_by_directed_edge"][lr_key] = 0.75
    (run_directory / "evaluation_records.jsonl").write_text("\n".join(json.dumps(record) for record in records) + "\n")
    with pytest.raises(ValueError, match="true-square share"):
        run_summariser(tmp_path, config_path)


def test_reused_models_prediction_breakdown_uses_the_counts_recomputed_from_the_checkpoint_when_present(tmp_path):
    config_path = write_test_config(tmp_path)
    for seed in range(3):  # seed 2 has no recomputed file: unavailable, as before
        fabricate_run(tmp_path, "mobius", "uniform", 4, seed, embedding="untwisted", lr_accuracy=WRONG, reused=True, recomputed_counts=seed < 2)
    fabricate_run(tmp_path, "mobius", BIASED, 4, 0)
    summary = run_summariser(tmp_path, config_path)
    per_seed = summary["rule_m"]["mobius__uniform__heldout4"]["per_seed"]
    assert [entry["prediction_breakdown_source"] for entry in per_seed] == [RECOMPUTED_FROM_CHECKPOINT, RECOMPUTED_FROM_CHECKPOINT, None]
    assert per_seed[0]["prediction_breakdown_pooled_fractions"] == {
        "true_square": 0.0, "same_row_partner": 1.0, "another_held_out_left_right_partner": 0.0, "anything_else": 0.0}
    assert per_seed[2]["prediction_breakdown_pooled_fractions"] is None
    assert summary["rule_m"]["mobius__seam_biased_w8__heldout4"]["per_seed"][0]["prediction_breakdown_source"] == SAVED_BY_THE_RUN
    per_model = tmp_path / EXPERIMENT / "preregistered_summary" / "per_model"
    breakdown = json.loads((per_model / "mobius__uniform__heldout4__seed0.json").read_text())["prediction_breakdown"]
    assert breakdown["available"] is True and breakdown["recomputed_from_saved_checkpoint"] is True and len(breakdown["by_directed_edge"]) == 8
    assert breakdown["recomputed_counts_provenance"]["checkpoint_sha256"] == "f" * 64
    assert breakdown["recomputed_counts_file"].endswith("reused_walks_only_models/mobius_seed0/held_out_edge_predicted_square_counts_step_020000.json")
    absent = json.loads((per_model / "mobius__uniform__heldout4__seed2.json").read_text())["prediction_breakdown"]
    assert absent["available"] is False and "no file with counts" in absent["unavailable_reason"]
    new_run = json.loads((per_model / "mobius__seam_biased_w8__heldout4__seed0.json").read_text())["prediction_breakdown"]
    assert new_run["recomputed_from_saved_checkpoint"] is False and "recomputed_counts_file" not in new_run
    table = (tmp_path / EXPERIMENT / "preregistered_summary" / "outcome_table.md").read_text()
    assert f"predictions 0.00/1.00/0.00/0.00 ({RECOMPUTED_FROM_CHECKPOINT})" in table and "predictions not saved" in table


def test_recomputed_counts_must_be_this_models_and_agree_with_its_saved_accuracy(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_run(tmp_path, "mobius", "uniform", 4, 0, embedding="untwisted", lr_accuracy=WRONG, reused=True, recomputed_counts=True)
    counts_path = predicted_square_counts_path(tmp_path / EXPERIMENT, "mobius_seed0", FINAL_STEP)
    original = json.loads(counts_path.read_text())
    counts_path.write_text(json.dumps({**original, "seed": 1}))
    with pytest.raises(ValueError, match="seed = 1, expected 0"):
        run_summariser(tmp_path, config_path)
    counts_path.write_text(json.dumps({**original, "equality_check": {"passed": False}}))
    with pytest.raises(ValueError, match="equality check"):
        run_summariser(tmp_path, config_path)
    key = "0->63"  # a held-out left-right seam edge of mobius seed 0: the saved accuracy is 0, these counts say 1
    tampered = {**original["held_out_edge_predicted_square_counts_by_directed_edge"], key: {"63": WALKS_PER_DIRECTED_EDGE}}
    counts_path.write_text(json.dumps({**original, "held_out_edge_predicted_square_counts_by_directed_edge": tampered}))
    with pytest.raises(ValueError, match="true-square share"):
        run_summariser(tmp_path, config_path)


def test_reused_model_margin_is_checked_against_the_base_experiments_own_summary(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_run(tmp_path, "mobius", "uniform", 4, 0, embedding="untwisted", lr_accuracy=WRONG, reused=True)
    summary = run_summariser(tmp_path, config_path)
    assert summary["num_reused_models_checked_against_the_base_experiment_summary"] == 0  # no 07 summary to compare with
    margin = json.loads((tmp_path / EXPERIMENT / "preregistered_summary" / "per_model" / "mobius__uniform__heldout4__seed0.json").read_text())[
        "shape"]["part_ii"]["margin"]
    per_model = tmp_path / BASE_EXPERIMENT / "preregistered_summary" / "per_model"
    per_model.mkdir(parents=True)
    (per_model / "mobius_seed0.json").write_text(json.dumps({"q1": {"final_primary_site_statistics": {"global": {"margin": margin}}}}))
    assert run_summariser(tmp_path, config_path)["num_reused_models_checked_against_the_base_experiment_summary"] == 1
    (per_model / "mobius_seed0.json").write_text(json.dumps({"q1": {"final_primary_site_statistics": {"global": {"margin": margin + 0.01}}}}))
    with pytest.raises(ValueError, match="margin recomputed"):
        run_summariser(tmp_path, config_path)


# --------------------------------------------------------------------------- a real smoke run, read back

def test_summariser_reads_the_smoke_runs_the_run_script_writes(tmp_path):
    spec = importlib.util.spec_from_file_location("run_board_walk_experiment", REPO_ROOT / "scripts" / "run_board_walk_experiment.py")
    run_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_script)
    for topology, seam_share, level in (("mobius", BIASED, 2), ("klein_bottle", "uniform", 0), ("torus", BIASED, "control")):
        run_script.main(["--config", str(CONFIG_PATH), "--smoke-test", "--topology", topology, "--seam-share", seam_share,
                         "--hold-out-level", str(level), "--results-root", str(tmp_path)])
    smoke_experiment = EXPERIMENT + "_SMOKE_TEST"
    summary = run_summariser(tmp_path, CONFIG_PATH, "--smoke-test", experiment=smoke_experiment)
    assert summary["smoke_test"] is True and summary["num_runs_present"] == 3 and "smoke-test runs" in summary["provenance"]["problems"]
    per_model = tmp_path / smoke_experiment / "preregistered_summary" / "per_model"
    mobius = json.loads((per_model / "mobius__seam_biased_w8__heldout2__seed0.json").read_text())
    assert mobius["prediction_breakdown"]["available"] is True and len(mobius["prediction_breakdown"]["by_directed_edge"]) == 4
    assert mobius["prediction_breakdown"]["pooled"]["num_walks"] == 4 * mobius["held_out_edges"]["num_test_walks_per_directed_edge"]
    assert mobius["lr_seam_moves_inferred"]["num_held_out_left_right_seam_edges"] == 2 and mobius["mid_path"]["available"] is True
    assert mobius["side_effects"]["training_distribution_validation_destination_accuracy"] is not None
    assert mobius["training_walk_statistics"]["left_right_seam_crossing_weight"] == 8.0
    assert 0 < mobius["training_walk_statistics"]["realised_left_right_seam_share"] < 1
    assert mobius["training_walk_statistics"]["left_right_seam_edge_traversal_counts"] and mobius["level_2_is_mirror_pair"]["value"] in (True, False)
    assert mobius["shape"]["part_i"]["num_left_right_seam_edges"] == 8 and mobius["shape"]["secondary_persistent_homology"]["readout"] is not None
    klein = json.loads((per_model / "klein_bottle__uniform__heldout0__seed0.json").read_text())
    assert klein["lr_seam_moves_inferred"]["label"] is None and klein["shape"]["status"].endswith("primary")
    assert klein["shape"]["label"] in ("SHAPE_HELD", "SHAPE_NOT_HELD") and len(klein["held_out_edges"]["top_bottom_seam"]) == 2
    torus = json.loads((per_model / "torus__seam_biased_w8__control__seed0.json").read_text())
    assert torus["lr_seam_moves_inferred"]["num_held_out_left_right_seam_edges"] == 2 and torus["shape"]["label"] is None
    assert (tmp_path / smoke_experiment / "preregistered_summary" / "outcome_table.md").read_text().count("SMOKE TEST") == 1


# --------------------------------------------------------------------------- regression on the existing 07 models

# pre-registration 15, section 2.7, table B: mean ratio_true over all 8 LR seam edges; unflagged true, other; part (i);
# margin M, bootstrap lower bound L, permutation p; SELECTED; mean ratio_true over the trained LR seam edges
TABLE_B = {
    ("cylinder", 0): (1.12, 1.12, 1.65, True, 0.053, 0.012, 0.001, True, 1.04),
    ("cylinder", 1): (1.10, 1.12, 1.78, True, 0.010, -0.014, 0.037, False, 1.02),
    ("cylinder", 2): (1.15, 1.15, 1.87, True, 0.041, 0.003, 0.001, True, 1.03),
    ("torus", 0): (1.03, 1.02, 1.58, True, 0.128, 0.065, 0.001, True, 0.99),
    ("torus", 1): (1.07, 1.09, 1.93, True, 0.130, 0.066, 0.001, True, 1.01),
    ("torus", 2): (0.98, 0.99, 1.87, True, 0.136, 0.069, 0.001, True, 0.96),
    ("mobius", 0): (1.67, 1.84, 1.92, False, -0.085, -0.159, 1.000, False, 1.21),
    ("mobius", 1): (1.77, 1.81, 1.95, False, -0.088, -0.148, 1.000, False, 1.45),
    ("mobius", 2): (1.65, 1.67, 2.04, False, -0.064, -0.140, 0.999, False, 1.22),
    ("klein_bottle", 0): (1.53, 1.61, 1.45, False, -0.075, -0.128, 1.000, False, 1.44),
    ("klein_bottle", 1): (1.72, 1.72, 1.70, False, -0.077, -0.125, 1.000, False, 1.53),
    ("klein_bottle", 2): (1.66, 1.63, 1.74, False, -0.055, -0.094, 0.986, False, 1.56),
}
TWO_DECIMALS, THREE_DECIMALS = 0.0051, 0.00051  # a printed value against the unrounded one
needs_the_existing_models = pytest.mark.skipif(
    not (REAL_BASE_EXPERIMENT_DIRECTORY / "mobius_seed0" / "run_summary.json").exists(),
    reason="results/board_map_forcing_8x8 (the pre-registration 07 models) is not on this machine")


@pytest.fixture(scope="module")
def existing_models_summary(tmp_path_factory):
    """The summariser pointed at the existing pre-registration 07 results (a symlink), with no run of this experiment
    and the registered number of resamples."""
    root = tmp_path_factory.mktemp("existing_models")
    (root / BASE_EXPERIMENT).symlink_to(REAL_BASE_EXPERIMENT_DIRECTORY, target_is_directory=True)
    summary = run_summariser(root, CONFIG_PATH)
    per_model = root / EXPERIMENT / "preregistered_summary" / "per_model"
    return summary, {path.stem: json.loads(path.read_text()) for path in per_model.glob("*.json")}


@needs_the_existing_models
def test_existing_mobius_models_are_the_uniform_level_4_cell_and_infer_no_held_out_seam_edge(existing_models_summary):
    summary, _ = existing_models_summary
    assert summary["num_runs_present"] == 0 and summary["num_reused_walks_only_models_present"] == 9
    assert summary["num_reused_models_checked_against_the_base_experiment_summary"] == 9  # margins equal 07's own summary
    assert summary["validity"]["label_counts"] == {"VALID": 9}
    cell = summary["rule_m"]["mobius__uniform__heldout4"]
    assert cell["cell_label"] == "NOT_INFERRED" and cell["complete"] is True
    assert [(entry["label"], entry["num_inferred"], entry["num_held_out_left_right_seam_edges"]) for entry in cell["per_seed"]] == [("NOT_INFERRED", 0, 4)] * 3
    assert all(set(edge["directed_accuracies"].values()) == {0.0} for entry in cell["per_seed"] for edge in entry["edges"])
    assert cell["secondary_mean_edge_rule"]["cell_label"] == "NOT_INFERRED"
    # labels that cannot occur: Q-share on mobius at level 4 has no biased cell yet
    assert summary["q_share"]["rows"]["mobius__heldout4"]["uniform_cell_label"] == "NOT_INFERRED"
    assert summary["q_examples"]["rows"]["mobius__uniform__heldout2"]["level_4_cell_label"] == "NOT_INFERRED"


@needs_the_existing_models
def test_existing_cylinder_and_torus_models_infer_every_held_out_seam_edge_under_the_both_directions_rule(existing_models_summary):
    summary, _ = existing_models_summary
    lowest, num_edges = [], []
    for name in ("cylinder__uniform__control", "torus__uniform__control"):
        cell = summary["rule_m"][name]
        assert cell["cell_label"] == "INFERRED" and cell["secondary_mean_edge_rule"]["cell_label"] == "INFERRED"
        for entry in cell["per_seed"]:
            assert entry["label"] == "INFERRED" and entry["num_inferred"] == entry["num_held_out_left_right_seam_edges"]
            assert entry["label_mean_edge_rule"] == "INFERRED" and entry["num_inferred_mean_edge_rule"] == entry["num_inferred"]
            lowest.append(entry["lowest_directed_accuracy"])
            num_edges.append(entry["num_held_out_left_right_seam_edges"])
    assert num_edges == [4, 4, 4, 2, 3, 2]                # the held-out LR seam edges of the 07 sets
    assert min(lowest) == 63 / 64                         # "the lowest single-direction accuracy is 0.984 (63 of 64 walks)"


@needs_the_existing_models
def test_design_time_table_b_is_reproduced_on_the_existing_models(existing_models_summary):
    _, per_model = existing_models_summary
    config = yaml.safe_load(CONFIG_PATH.read_text())
    analysis = {**DEFAULT_ANALYSIS, **config.get("analysis", {})}
    primary_site, candidates = config["geometry"]["primary_site"], tuple(config["geometry"]["candidate_topologies"])
    for (topology, seed), expected in TABLE_B.items():
        level = 4 if topology == "mobius" else "control"
        model = per_model.get(seam_exposure_run_name(topology, "uniform", level, seed))
        if model is not None:  # mobius, cylinder, torus: a cell of the design, read by the summariser
            part_i, margin = model["shape"]["part_i"], model["shape"]["part_ii"]["margin"]
            lower, p_value = model["shape"]["secondary_selected"]["margin_bootstrap_lower"], model["shape"]["secondary_selected"]["margin_permutation_p_value"]
            selected, trained = model["shape"]["secondary_selected"]["selected"], model["seam_closed_at_held_out"]["mean_ratio_true_trained_edges"]
            assert model["shape"]["part_ii_passes"] is (margin > 0) and model["shape"]["part_i_passes"] is part_i["passes"]
        else:  # klein_bottle: no existing model is a cell of the design; the same functions on its saved representations
            run_directory = REAL_BASE_EXPERIMENT_DIRECTORY / f"{topology}_seed{seed}"
            representations = load_site_representations(run_directory, FINAL_STEP)
            points = np.asarray(representations[primary_site], dtype=np.float64)
            part_i = left_right_seam_shape_part_i(points, topology, N)
            statistics = site_statistics(points, topology, N, candidates, analysis,
                                         analysis_rng(analysis, topology, seed, FINAL_STEP, list(representations).index(primary_site)))
            margin, lower = statistics["global"]["margin"], statistics["global"]["margin_bootstrap_lower"]
            p_value, selected = statistics["global"]["margin_permutation_p_value"], statistics["selected"]
            held_out = json.loads((run_directory / "dataset_metadata.json").read_text())["held_out_undirected_edges"]
            trained = left_right_seam_closure(points, topology, N, held_out)["mean_ratio_true_trained_edges"]
        got = (part_i["mean_ratio_true_all_edges"], part_i["mean_ratio_true_unflagged_edges"], part_i["mean_ratio_other_unflagged_edges"],
               part_i["passes"], margin, lower, p_value, selected, trained)
        tolerances = (TWO_DECIMALS,) * 3 + (None,) + (THREE_DECIMALS,) * 3 + (None, TWO_DECIMALS)
        for index, (value, target, tolerance) in enumerate(zip(got, expected, tolerances)):
            if tolerance is None:
                assert value is target, f"{topology} seed {seed}, column {index}: {value} != {target}"
            else:
                assert abs(value - target) <= tolerance, f"{topology} seed {seed}, column {index}: {value} != {target}"
        assert (margin > 0) is expected[3]  # part (ii) passes exactly where part (i) does, on all 12 models
