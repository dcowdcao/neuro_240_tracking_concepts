"""End-to-end tests of scripts/summarize_board_distance_supervision_experiment.py on fabricated tiny runs.

The fabricated runs have the file layout and the metadata of a real run (the metadata comes from the data module's
build_board_distance_supervision, the evaluation record's accuracies from the training module's
summarize_distance_predictions_by_pair_class), with embeddings and predictions chosen so that every label is known:
  embeddings   "own"   classical MDS of the board's own distances      (seam closed; carries the metric)
               "twin"  classical MDS of the untwisted twin's distances (flipped seam not closed)
  predictions  "true"    bin(d_true) for every pair
               "detour"  bin(d_train_graph) for every pair (differs from "true" on held-out-dependent pairs only)
               "far"     bin(d_true) + 5 for every pair (a model that has not learned the distances)
No trained model is involved, so nothing here is a result.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.summarize_board_distance_supervision_experiment import NOT_YET_RUN, main
from src.analysis.board_representation_geometry import classical_mds_embedding
from src.data.board_edge_lengths_and_distance_queries import (
    UNTWISTED_TWIN_TOPOLOGY,
    build_board_distance_supervision,
    distance_to_bin,
)
from src.data.board_topologies import compute_geodesic_distance_matrix, list_seam_crossing_edges
from src.training.board_distance_query_training import summarize_distance_predictions_by_pair_class
from src.utils.board_distance_supervision_run_grid import distance_supervision_run_name

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "board_distance_supervision_8x8.yaml"
EXPERIMENT = "board_distance_supervision_8x8"
WALKS_ONLY_EXPERIMENT = "board_map_forcing_8x8"
N, FINAL_STEP, PRIMARY_SITE_KEY = 8, 20000, "site::blocks.0.hook_resid_pre"
HELD_OUT_EDGES = {  # 8 per board (the same for every seed here); 4 across the left-right seam where there is one
    "flat_grid": [(2, 3), (19, 27), (31, 39), (44, 45), (9, 17), (50, 51), (13, 14), (36, 37)],
    "cylinder": [(0, 7), (16, 23), (40, 47), (48, 55), (2, 3), (19, 27), (26, 34), (52, 53)],
    "mobius": [(0, 63), (15, 48), (16, 47), (23, 40), (2, 3), (19, 27), (31, 39), (39, 47)],  # pre-registration 07, seed 0
}


# --------------------------------------------------------------------------- fabricating runs

def _directed_edge_records(topology: str) -> list[dict]:
    seam = set(list_seam_crossing_edges(topology, N))
    return [{"source_node_index": a, "destination_node_index": b, "is_seam_crossing": (min(u, v), max(u, v)) in seam}
            for u, v in HELD_OUT_EDGES[topology] for a, b in ((u, v), (v, u))]


def _walk_metadata(topology: str, seed: int) -> dict:
    return {"topology": topology, "board_size": N, "seed": seed, "num_test_walks_per_held_out_directed_edge": 64,
            "held_out_undirected_edges": [list(edge) for edge in HELD_OUT_EDGES[topology]],
            "held_out_directed_edges": _directed_edge_records(topology)}


def _run_summary(smoke_test: bool = False) -> dict:
    return {"smoke_test": smoke_test, "preregistered": True, "git_commit": "0" * 40, "git_dirty": False, "allow_dirty_tree": False,
            "allow_unregistered_run": False, "device": "cuda", "torch_version": "test", "checkpoint_steps": [0, FINAL_STEP],
            "total_runtime_seconds": 123.4}


def _embedding(distances: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    points = classical_mds_embedding(np.asarray(distances, dtype=float))
    return points + np.random.default_rng(seed).normal(scale=noise, size=points.shape)


def fabricate_distance_run(results_root: Path, topology: str, metric: str, arm: str, seed: int, embedding: str = "own",
                           predictions: str = "true", walk_accuracy: float = 0.99, seam_moves_inferred: bool = True,
                           smoke_test: bool = False) -> Path:
    supervision = build_board_distance_supervision(topology, N, metric, arm, HELD_OUT_EDGES[topology], np.arange(N * N), 66, seed)
    run_directory = results_root / EXPERIMENT / distance_supervision_run_name(topology, metric, arm, seed)
    (run_directory / "node_representations").mkdir(parents=True)
    (run_directory / "distance_predictions").mkdir()

    distances = {"own": supervision.true_distances, "twin": supervision.untwisted_twin_distances}[embedding]
    np.savez(run_directory / "node_representations" / f"step_{FINAL_STEP:06d}.npz", **{PRIMARY_SITE_KEY: _embedding(distances)})

    true_bins = supervision.true_distance_bins()
    predicted = {"true": true_bins,
                 "detour": distance_to_bin(supervision.training_graph_distances),
                 "far": np.minimum(true_bins + 5, 31)}[predictions].astype(np.int16).copy()
    np.fill_diagonal(predicted, -1)
    arrays = {"predicted_bin": predicted, "unrestricted_argmax_is_bin_token": np.ones((N * N, N * N), dtype=bool),
              "query_loss": np.zeros((N * N, N * N), dtype=np.float32)}
    np.savez(run_directory / "distance_predictions" / f"step_{FINAL_STEP:06d}.npz", **arrays)

    seam = set(list_seam_crossing_edges(topology, N))
    edge_accuracy = {f"{r['source_node_index']}->{r['destination_node_index']}":
                     (1.0 if (seam_moves_inferred or not r["is_seam_crossing"]) else 0.0) for r in _directed_edge_records(topology)}
    assert seam or topology == "flat_grid"
    record = {"step": FINAL_STEP, "validation_destination_accuracy": walk_accuracy,
              "held_out_edge_accuracy_by_directed_edge": edge_accuracy,
              "distance_by_pair_class": summarize_distance_predictions_by_pair_class(arrays, supervision)}
    (run_directory / "evaluation_records.jsonl").write_text(json.dumps({"step": 0}) + "\n" + json.dumps(record) + "\n")
    (run_directory / "dataset_metadata.json").write_text(json.dumps({**_walk_metadata(topology, seed), "distance_supervision": supervision.metadata}))
    (run_directory / "run_summary.json").write_text(json.dumps(_run_summary(smoke_test)))
    return run_directory


def fabricate_walks_only_model(results_root: Path, topology: str, seed: int, seam_moves_inferred: bool, noise: float = 0.5) -> None:
    """Arm A0: a pre-registration 07 run directory and its per-model summary (only the keys the summariser reads)."""
    from src.analysis.board_distance_supervision_metrics import rsa_against_distance_matrix

    geodesic = compute_geodesic_distance_matrix(topology, N).astype(float)
    embedding = _embedding(geodesic, noise=noise, seed=100 + seed)
    run_directory = results_root / WALKS_ONLY_EXPERIMENT / f"{topology}_seed{seed}"
    (run_directory / "node_representations").mkdir(parents=True)
    np.savez(run_directory / "node_representations" / f"step_{FINAL_STEP:06d}.npz", **{PRIMARY_SITE_KEY: embedding})
    (run_directory / "dataset_metadata.json").write_text(json.dumps(_walk_metadata(topology, seed)))
    seam = set(list_seam_crossing_edges(topology, N))
    edges = {"seam": [], "non_seam": []}
    for u, v in HELD_OUT_EDGES[topology]:
        is_seam = (min(u, v), max(u, v)) in seam
        edges["seam" if is_seam else "non_seam"].append({"edge": [u, v], "inferred": bool(seam_moves_inferred or not is_seam)})
    summary = {"provenance": {"smoke_test": False}, "checkpoint_steps": [0, FINAL_STEP], "final_validation_destination_accuracy": 0.99,
               "q1": {"final_primary_site_statistics": {"global": {"rho_by_candidate": {topology: rsa_against_distance_matrix(embedding, geodesic)}}}},
               "q3": {name: ({"edges": records} if records else None) for name, records in edges.items()}}
    per_model = results_root / WALKS_ONLY_EXPERIMENT / "preregistered_summary" / "per_model"
    per_model.mkdir(parents=True, exist_ok=True)
    (per_model / f"{topology}_seed{seed}.json").write_text(json.dumps(summary))


def write_test_config(directory: Path) -> Path:
    """The real config with few resamples for the secondary margin criterion (speed only)."""
    config = yaml.safe_load(CONFIG_PATH.read_text())
    config["analysis"] = {"num_node_permutations": 19, "num_node_bootstrap_resamples": 19}
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def run_summariser(results_root: Path, config_path: Path, *flags: str) -> dict:
    main(["--config", str(config_path), "--results-root", str(results_root), *flags])
    return json.loads((results_root / EXPERIMENT / "preregistered_summary" / "experiment_summary.json").read_text())


@pytest.fixture(scope="module")
def fabricated(tmp_path_factory):
    """One results tree: stage 1 partly run (flat_grid, cylinder, mobius), stage 2 partly run (mobius), A0 for three boards."""
    root = tmp_path_factory.mktemp("results")
    config_path = write_test_config(root)
    for seed in range(3):
        # Q1 boards, arm A1: clean maps; the paired A0 maps are noisy, so own-board rho goes up in every pair
        fabricate_distance_run(root, "flat_grid", "uniform", "leak_free", seed)
        fabricate_distance_run(root, "cylinder", "uniform", "leak_free", seed)
        # Q2, arm A2: uniform mobius holds its board on every seed
        fabricate_distance_run(root, "mobius", "uniform", "all_pairs", seed)
        # Q3, arm A1, uniform mobius: answers the detour distance; seed 2 has not learned the distances at all
        fabricate_distance_run(root, "mobius", "uniform", "leak_free", seed, embedding="twin", seam_moves_inferred=False,
                               predictions="detour" if seed < 2 else "far")
        # Q3 / Q4, arm A1, curved mobius: answers the true distance and carries the metric
        fabricate_distance_run(root, "mobius", "curved", "leak_free", seed)
        for topology in ("flat_grid", "cylinder", "mobius"):
            fabricate_walks_only_model(root, topology, seed, seam_moves_inferred=topology != "mobius")
    for seed in range(2):  # Q2, arm A2, curved mobius: untwisted map, seam moves not inferred; seed 2 not run
        fabricate_distance_run(root, "mobius", "curved", "all_pairs", seed, embedding="twin", seam_moves_inferred=False)
    return root, config_path, run_summariser(root, config_path)


# --------------------------------------------------------------------------- the rules, end to end

def test_summary_lists_present_and_missing_runs(fabricated):
    root, _, summary = fabricated
    assert summary["num_runs_expected"] == 54 and summary["num_runs_present"] == 17 and len(summary["missing_runs"]) == 37
    assert summary["stages"] == {"stage_1_uniform_boards": {"num_expected": 30, "num_present": 12},
                                 "stage_2_curved_boards": {"num_expected": 24, "num_present": 5}}
    assert summary["num_walks_only_models_present"] == 9 and summary["smoke_test"] is False
    assert "mobius__curved__all_pairs__seed2" in summary["missing_runs"]
    assert any("runs missing" in problem for problem in summary["provenance"]["problems"])
    output = root / EXPERIMENT / "preregistered_summary"
    assert (output / "outcome_table.md").exists()
    assert len(list((output / "per_model").glob("*.json"))) == 17


def test_validity_labels(fabricated):
    _, _, summary = fabricated
    per_model = summary["validity"]["per_model"]
    assert summary["validity"]["label_counts"] == {"VALID": 16, "DISTANCE_NOT_LEARNED": 1}
    # the detour model is right on every pair that does not depend on a held-out edge, so it passes on ordinary held-out
    # pairs ... and those are exactly the pairs its arm trained, so it is VALID
    assert per_model["mobius__uniform__leak_free__seed0"]["label"] == "VALID"
    assert per_model["mobius__uniform__leak_free__seed0"]["ordinary_held_out_within_one_bin_accuracy"] == 1.0
    assert per_model["mobius__uniform__leak_free__seed2"]["label"] == "DISTANCE_NOT_LEARNED"
    assert per_model["mobius__uniform__leak_free__seed2"]["ordinary_held_out_within_one_bin_accuracy"] == 0.0


def test_q1_sign_test_on_the_pairs_present(fabricated):
    _, _, summary = fabricated
    q1 = summary["q1"]
    assert q1["num_pairs_expected"] == 9 and q1["num_pairs_present"] == 6 and q1["complete"] is False
    assert [pair["missing"] for pair in q1["pairs"] if pair["topology"] == "torus"] == [["A1", "A0"]] * 3
    assert q1["all_pairs"]["increases"] == 6 and q1["all_pairs"]["decreases"] == 0
    assert q1["all_pairs"]["sign_test_p_value"] == pytest.approx(2 / 64)
    assert q1["outcome"] == "Distance supervision increases own-board rho"
    assert q1["all_pairs"]["status"].endswith("primary") and q1["valid_pairs"]["status"].endswith("secondary")
    assert q1["valid_pairs"]["num_pairs"] == 6 and q1["all_pairs"]["mean_difference"] > 0


def test_q2_cell_outcomes(fabricated):
    _, _, summary = fabricated
    cells = summary["q2"]["cells"]
    assert set(cells) == {"mobius__uniform", "klein_bottle__uniform", "mobius__curved", "klein_bottle__curved"}
    held = cells["mobius__uniform"]
    assert held["cell_label"] == "HELD" and held["complete"] is True
    assert [seed["outcome"] for seed in held["per_seed"]] == ["HELD"] * 3
    assert all(seed["seam_closed"] and seed["lr_seam_moves_inferred"] and seed["num_lr_seam_edges_inferred"] == 4 for seed in held["per_seed"])
    not_held = cells["mobius__curved"]  # two seeds present and agreeing; the third not run
    assert not_held["cell_label"] == "NOT_HELD" and not_held["complete"] is False and not_held["num_runs_missing"] == 1
    assert not_held["per_seed"][2] is None and not_held["per_seed"][0]["seam_closed"] is False
    assert cells["klein_bottle__uniform"]["cell_label"] == NOT_YET_RUN and cells["klein_bottle__curved"]["cell_label"] == NOT_YET_RUN


def test_q3_labels_and_cells(fabricated):
    root, _, summary = fabricated
    cells = summary["q3"]["cells"]
    assert len(cells) == 9 and set(cells["flat_grid__uniform"]["labels"]) == {"non_seam"}
    detour = cells["mobius__uniform"]
    assert [seed["labels"]["lr_seam"] for seed in detour["per_seed"]][:2] == ["DETOUR", "DETOUR"]
    assert detour["per_seed"][2]["validity"] == "DISTANCE_NOT_LEARNED"
    assert detour["labels"]["lr_seam"]["cell_label"] == "DETOUR"  # seed 2 is excluded by RV and carries no label
    assert detour["labels"]["lr_seam"]["per_seed_labels"] == ["DETOUR", "DETOUR", None]
    assert detour["labels"]["non_seam"]["cell_label"] == "TOO_FEW_PAIRS"  # 7 pairs enter (pre-registration 14, section 2.8)
    assert detour["per_seed"][0]["ordinary_held_out_mean_signed_bin_error"] == 0.0
    assert detour["per_seed"][2]["ordinary_held_out_mean_signed_bin_error"] == pytest.approx(5.0)
    true_cell = cells["mobius__curved"]
    assert true_cell["labels"]["lr_seam"]["cell_label"] == "TRUE"
    assert true_cell["per_seed"][0]["by_sub_label"]["lr_seam"]["fractions"]["TRUE"] == 1.0
    assert cells["flat_grid__uniform"]["labels"]["non_seam"]["cell_label"] == "TRUE"
    assert cells["torus__uniform"]["labels"]["lr_seam"]["cell_label"] == NOT_YET_RUN
    # arm A2 runs get the classification too, marked exploratory, and enter no Q3 cell
    a2 = json.loads((root / EXPERIMENT / "preregistered_summary" / "per_model" / "mobius__uniform__all_pairs__seed0.json").read_text())
    assert a2["q3"]["status"].startswith("exploratory")


def test_q4_paired_statistic_unpaired_models_and_cells(fabricated):
    root, _, summary = fabricated
    cells = summary["q4"]["cells"]
    assert len(cells) == 8
    carried = cells["mobius__curved__leak_free"]
    # seeds 0 and 1: paired with a VALID uniform model; seed 2: its uniform twin is DISTANCE_NOT_LEARNED -> UNPAIRED, no label
    assert [seed["label"] for seed in carried["per_seed"]] == ["METRIC_CARRIED", "METRIC_CARRIED", None]
    assert carried["per_seed"][2]["label_status"] == "UNPAIRED" and carried["per_seed"][2]["paired_spearman_rho"] >= 0.5
    assert carried["cell_label"] == "METRIC_CARRIED" and carried["num_models_with_a_label"] == 2
    assert all(0.0 < seed["row_permutation_p_value"] <= 1.0 for seed in carried["per_seed"])
    assert all(seed["rsa_curved_minus_uniform"] > 0 for seed in carried["per_seed"])
    # arm A2, curved mobius (cylinder-shaped maps of the curved twin): both present seeds are paired with VALID models
    other_arm = cells["mobius__curved__all_pairs"]
    assert other_arm["num_runs_present"] == 2 and other_arm["cell_label"] in ("METRIC_CARRIED", "METRIC_NOT_CARRIED")
    assert cells["torus__curved__leak_free"]["cell_label"] == NOT_YET_RUN
    model = json.loads((root / EXPERIMENT / "preregistered_summary" / "per_model" / "mobius__curved__leak_free__seed0.json").read_text())
    paired = model["q4"]["paired_log_ratio"]
    assert paired["paired_uniform_run"] == "mobius__uniform__leak_free__seed0" and paired["statistic"]["num_edges"] == 56
    assert "not a significance test" in paired["row_permutation_p_value_status"]
    assert model["q4"]["descriptive_old_single_model_statistic"]["status"].endswith("descriptive")
    assert set(summary["q4"]["descriptive_old_single_model_statistic_walks_only"]["rho"]) == {
        f"{topology}__seed{seed}" for topology in ("cylinder", "mobius") for seed in range(3)}


def test_q5_table_includes_the_walks_only_models(fabricated):
    _, _, summary = fabricated
    rows = {(row["topology"], row["metric"], row["arm_code"]): row for row in summary["q5"]["rows"]}
    assert len(rows) == 4 * 3 + 4 * 2  # uniform glued boards in A0, A1, A2; curved ones in A1, A2
    assert ("flat_grid", "uniform", "A1") not in rows and ("mobius", "curved", "A0") not in rows
    a0 = rows[("mobius", "uniform", "A0")]["per_seed"]
    assert [seed["lr_seam_moves_inferred"] for seed in a0] == [False] * 3 and all(seed["validity"] == "VALID" for seed in a0)
    assert [seed["outcome"] for seed in rows[("cylinder", "uniform", "A0")]["per_seed"]] == ["HELD"] * 3
    assert [seed["outcome"] for seed in rows[("mobius", "uniform", "A2")]["per_seed"]] == ["HELD"] * 3
    assert rows[("torus", "uniform", "A0")]["per_seed"] == [None] * 3
    assert summary["q5"]["status"].endswith("descriptive")


def test_per_model_file_has_every_rule_and_the_checked_accuracies(fabricated):
    root, _, _ = fabricated
    model = json.loads((root / EXPERIMENT / "preregistered_summary" / "per_model" / "mobius__uniform__all_pairs__seed0.json").read_text())
    assert model["validity"]["label"] == "VALID" and model["final_step"] == FINAL_STEP and model["arm_code"] == "A2"
    accuracy = model["distance_accuracy_by_pair_class"]
    assert set(accuracy) >= {"held_out_dependent", "ordinary_held_out", "trained_ordinary", "trained_pairs"}
    assert accuracy["trained_pairs"]["num_pairs"] == accuracy["trained_ordinary"]["num_pairs"] + accuracy["held_out_dependent"]["num_pairs"]
    closure = model["q2_q5"]["seam_closure"]
    assert closure["seam_closed"] is True and len(closure["held_out_edges"]) == 4 and closure["criterion_ii"] is True
    assert model["q2_q5"]["secondary_margin_criterion"]["status"].endswith("secondary")
    assert set(model["q2_q5"]["secondary_margin_criterion"]["rho_by_candidate"]) == {"flat_grid", "cylinder", "mobius", "torus", "klein_bottle"}
    assert model["q2_q5"]["top_bottom_seam"]["status"].endswith("descriptive") and model["q4"] is None
    curved = json.loads((root / EXPERIMENT / "preregistered_summary" / "per_model" / "mobius__curved__all_pairs__seed0.json").read_text())
    assert curved["q2_q5"]["secondary_margin_criterion"]["own_candidate"] == "mobius"
    assert curved["q2_q5"]["secondary_margin_criterion"]["argmax_candidate"] == "cylinder"  # the embedding is the untwisted twin's


# --------------------------------------------------------------------------- what is printed

def test_stdout_has_paths_and_status_but_no_result_values(fabricated, capsys):
    root, config_path, _ = fabricated
    capsys.readouterr()
    main(["--config", str(config_path), "--results-root", str(root)])
    printed = capsys.readouterr().out
    assert "17 of 54 runs present" in printed and "outcome_table.md" in printed
    for word in ("HELD", "DETOUR", "METRIC_CARRIED", "VALID", "increases", "INSUFFICIENT", "rho ="):
        assert word not in printed
    main(["--config", str(config_path), "--results-root", str(root), "--print-outcomes"])
    printed = capsys.readouterr().out
    assert "**HELD**" in printed and "Distance supervision increases own-board rho" in printed and "## Q5" in printed


def test_timing_only_prints_run_name_completion_and_seconds(fabricated, capsys):
    root, config_path, _ = fabricated
    capsys.readouterr()
    main(["--config", str(config_path), "--results-root", str(root), "--timing-only"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 54 and all(len(line.split("\t")) in (2, 3) for line in lines)
    by_run = {line.split("\t")[0]: line.split("\t")[1:] for line in lines}
    assert by_run["mobius__uniform__all_pairs__seed0"] == ["yes", "123.4"]
    assert by_run["torus__uniform__all_pairs__seed0"][0] == "no"
    assert sum(fields[0] == "yes" for fields in by_run.values()) == 17


# --------------------------------------------------------------------------- partial sets and refusals

def test_no_run_at_all_gives_not_yet_run_everywhere(tmp_path):
    summary = run_summariser(tmp_path, write_test_config(tmp_path))
    assert summary["num_runs_present"] == 0 and summary["q1"]["outcome"] == NOT_YET_RUN
    assert all(cell["cell_label"] == NOT_YET_RUN for cell in summary["q2"]["cells"].values())
    assert all(cell["cell_label"] == NOT_YET_RUN for cell in summary["q4"]["cells"].values())
    assert all(label["cell_label"] == NOT_YET_RUN for cell in summary["q3"]["cells"].values() for label in cell["labels"].values())
    assert summary["validity"]["label_counts"] == {}


def test_stage_one_only_and_a_single_seed_cell(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_distance_run(tmp_path, "mobius", "uniform", "all_pairs", 0)
    fabricate_distance_run(tmp_path, "mobius", "uniform", "leak_free", 0)
    summary = run_summariser(tmp_path, config_path)
    assert summary["stages"]["stage_2_curved_boards"]["num_present"] == 0
    cell = summary["q2"]["cells"]["mobius__uniform"]
    assert cell["cell_label"] == "INSUFFICIENT" and cell["complete"] is False and cell["per_seed"][0]["outcome"] == "HELD"
    assert all(cell["cell_label"] == NOT_YET_RUN for cell in summary["q4"]["cells"].values())
    assert summary["q1"]["outcome"] == NOT_YET_RUN and summary["num_walks_only_models_present"] == 0
    # a curved run whose uniform twin has not been run: no label, no crash
    fabricate_distance_run(tmp_path, "mobius", "curved", "all_pairs", 1)
    summary = run_summariser(tmp_path, config_path)
    seed_one = summary["q4"]["cells"]["mobius__curved__all_pairs"]["per_seed"][1]
    assert seed_one["label"] is None and "not present" in seed_one["no_label_reason"]
    assert summary["q4"]["cells"]["mobius__curved__all_pairs"]["cell_label"] == "INSUFFICIENT"


def test_smoke_test_outputs_are_never_mixed_with_registered_ones(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_distance_run(tmp_path, "mobius", "uniform", "all_pairs", 0)
    fabricate_distance_run(tmp_path, "mobius", "uniform", "all_pairs", 1, smoke_test=True)
    with pytest.raises(SystemExit, match="REFUSED"):
        main(["--config", str(config_path), "--results-root", str(tmp_path)])
    # and the other way round: registered runs in a smoke-test directory
    shutil.move(str(tmp_path / EXPERIMENT), str(tmp_path / (EXPERIMENT + "_SMOKE_TEST")))
    with pytest.raises(SystemExit, match="REFUSED"):
        main(["--config", str(config_path), "--results-root", str(tmp_path), "--smoke-test"])


def test_recomputed_accuracy_must_equal_the_evaluation_record(tmp_path):
    config_path = write_test_config(tmp_path)
    run_directory = fabricate_distance_run(tmp_path, "mobius", "uniform", "all_pairs", 0)
    records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
    records[-1]["distance_by_pair_class"]["ordinary_held_out"]["exact_bin_accuracy"] = 0.5
    (run_directory / "evaluation_records.jsonl").write_text("\n".join(json.dumps(record) for record in records) + "\n")
    with pytest.raises(ValueError, match="recomputed from the saved predictions"):
        main(["--config", str(config_path), "--results-root", str(tmp_path)])


def test_broken_pairing_with_the_walks_only_model_is_an_error(tmp_path):
    config_path = write_test_config(tmp_path)
    fabricate_distance_run(tmp_path, "cylinder", "uniform", "leak_free", 0)
    fabricate_walks_only_model(tmp_path, "cylinder", 0, seam_moves_inferred=True)
    metadata_path = tmp_path / WALKS_ONLY_EXPERIMENT / "cylinder_seed0" / "dataset_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["held_out_undirected_edges"][0] = [8, 15]
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="pairing is broken"):
        main(["--config", str(config_path), "--results-root", str(tmp_path)])
