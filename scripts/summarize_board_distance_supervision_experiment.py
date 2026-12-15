"""Pre-registered analysis of the distance-supervised board experiment
(docs/preregistration/14_board_distance_supervision_flat_and_curved.md, section 4, rules after Revision 4).

Every rule is a pure function in src/analysis/board_distance_supervision_metrics.py; this script only reads the runs,
calls those functions and writes the outcome. Final checkpoint only (step 20,000).

  RV   validity label of every model (primary)
  R0   cell label = the label shared by >= 2 of the 3 seeds; SEEDS_DISAGREE; INSUFFICIENT (< 2 label-carrying models)
  Q1   own-board RSA rho, arm A1 (leak_free) minus the paired walks-only model A0, on uniform flat_grid / cylinder /
       torus: sign test on all pairs (primary) and on the pairs whose A1 model is VALID (secondary)
  Q2   arm A2 (all_pairs), mobius and klein_bottle: SEAM_CLOSED, LR_SEAM_MOVES_INFERRED, four-way outcome (primary);
       margin criterion and persistent homology (secondary); top-bottom seam (descriptive)
  Q3   arm A1, all boards: which distance the model gives for held-out-dependent pairs; two labels per model (primary)
  Q4   curved boards, arms A1 and A2: paired log-ratio statistic against the paired uniform-form model (primary);
       row-permutation p-value and RSA(curved) - RSA(uniform) (secondary); old single-model statistic (descriptive)
  Q5   table of SEAM_CLOSED and LR_SEAM_MOVES_INFERRED for the 8 glued boards in every arm (descriptive)

Reads
  results/<experiment_name>/<topology>__<metric>__<arm>__seed<k>/     (scripts/download_board_distance_supervision_from_modal_volume.py)
      run_summary.json, dataset_metadata.json ("distance_supervision"), evaluation_records.jsonl,
      geometry_metrics.jsonl, node_representations/step_XXXXXX.npz, distance_predictions/step_XXXXXX.npz
  results/<paired_walk_only_experiment>/<topology>_seed<k>/ and its preregistered_summary/per_model/*.json   (arm A0)
Writes results/<experiment_name>/preregistered_summary/
  per_model/<run name>.json    every per-model quantity
  experiment_summary.json      RV, Q1-Q5 with cell labels, missing runs, provenance
  outcome_table.md             the same as tables, each block marked primary / secondary / descriptive

It works on a PARTIAL set of runs (e.g. stage 1 only): missing runs are listed; a cell with no run is NOT_YET_RUN; a
cell with some runs is aggregated by R0 with its missing seeds carrying no label (so one present seed gives
INSUFFICIENT) and is marked incomplete. The accuracies are recomputed from the saved predictions and must equal the
evaluation record. Smoke-test outputs and registered outputs are never mixed (the script stops).

It prints only paths and a short status, never a result value, unless --print-outcomes is given.

Usage:
  .venv/bin/python scripts/summarize_board_distance_supervision_experiment.py --config configs/board_distance_supervision_8x8.yaml
  ... --timing-only       print only: run name, completed yes/no, wall-clock seconds (reads run_summary.json only)
  ... --print-outcomes    also print outcome_table.md
  ... --smoke-test        summarize the *_SMOKE_TEST runs with few resamples (pipeline check only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_board_walk_experiment import (  # noqa: E402
    DEFAULT_ANALYSIS,
    SMOKE_TEST_NUM_RESAMPLES,
    SMOKE_TEST_SUFFIX,
    homology_readout,
    read_jsonl,
)
from src.analysis.board_distance_supervision_metrics import (  # noqa: E402
    LR_SEAM_SUB_LABEL,
    NON_SEAM_SUB_LABEL,
    VALID,
    WALK_INVALID,
    aggregate_cell_label,
    classify_held_out_dependent_pair_predictions,
    classify_metric_carried,
    classify_model_validity,
    classify_twisted_board_model_outcome,
    distance_accuracy_by_pair_class,
    distance_supervision_effect_on_own_board_rho,
    interior_horizontal_edge_length_correlation,
    left_right_seam_closure,
    left_right_seam_moves_inferred,
    paired_log_ratio_edge_length_correlation,
    rsa_against_distance_matrix,
    rsa_margin_over_candidate_distance_matrices,
    top_bottom_seam_closure,
)
from src.analysis.board_walk_preregistered_decisions import held_out_edge_inference  # noqa: E402
from src.data.board_edge_lengths_and_distance_queries import (  # noqa: E402
    PAIR_CLASS_NAMES,
    build_board_edge_lengths,
    build_edge_length_matrix,
    compute_weighted_shortest_path_distances,
    distance_to_bin,
)
from src.data.board_topologies import SUPPORTED_TOPOLOGIES, compute_geodesic_distance_matrix  # noqa: E402
from src.utils.board_distance_supervision_run_grid import (  # noqa: E402
    STAGE_NAMES_BY_NUMBER,
    all_boards,
    distance_supervision_run_name,
    list_distance_supervision_runs,
)

LEAK_FREE_ARM, ALL_PAIRS_ARM, WALKS_ONLY_ARM = "leak_free", "all_pairs", "walks_only"  # A1, A2, A0
ARM_CODES = {WALKS_ONLY_ARM: "A0", LEAK_FREE_ARM: "A1", ALL_PAIRS_ARM: "A2"}
GLUED_TOPOLOGIES = ("cylinder", "mobius", "torus", "klein_bottle")
TWISTED_TOPOLOGIES = ("mobius", "klein_bottle")
Q1_TOPOLOGIES = ("flat_grid", "cylinder", "torus")
NOT_YET_RUN = "NOT_YET_RUN"
PRIMARY, SECONDARY, DESCRIPTIVE = "pre-registered, primary", "pre-registered, secondary", "pre-registered, descriptive"
EXPLORATORY = "exploratory (not in pre-registration 14, section 4)"
ACCURACY_TOLERANCE = 1e-9
METRIC_INDEX = {"uniform": 0, "curved": 1}


# --------------------------------------------------------------------------- reading runs

def final_checkpoint_step(run_summary: dict, config: dict, smoke_test: bool, run_directory: Path) -> int:
    """The last checkpoint; for a registered run it must be the pre-registered number of steps."""
    final_step = int(run_summary["checkpoint_steps"][-1])
    if not smoke_test and final_step != int(config["training"]["num_steps"]):
        raise ValueError(f"{run_directory}: last checkpoint {final_step} != pre-registered {config['training']['num_steps']} steps")
    return final_step


def stop_if_smoke_and_registered_outputs_are_mixed(run_summary: dict, smoke_test: bool, where: Path) -> None:
    if bool(run_summary.get("smoke_test")) != smoke_test:
        kind = "a smoke-test run" if run_summary.get("smoke_test") else "a registered (non-smoke) run"
        sys.exit(f"[summary] REFUSED: {where} is {kind}, but this summary is {'--smoke-test' if smoke_test else 'not --smoke-test'}; "
                 "smoke-test outputs and registered outputs are never mixed.")


def load_primary_site_embeddings(run_directory: Path, step: int, primary_site: str) -> np.ndarray:
    with np.load(run_directory / "node_representations" / f"step_{step:06d}.npz") as arrays:
        return np.asarray(arrays[f"site::{primary_site}"], dtype=np.float64)


def ordered_pair_class_matrix(distance_metadata: dict, num_nodes: int) -> np.ndarray:
    """[V, V] object array: the pair class of every ordered pair (None on the diagonal)."""
    classes = np.full((num_nodes, num_nodes), None, dtype=object)
    for class_name in PAIR_CLASS_NAMES:
        for a, b in distance_metadata["pair_classes"][class_name]:
            if classes[a, b] is not None:
                raise ValueError(f"pair ({a}, {b}) is in two pair classes")
            classes[a, b] = classes[b, a] = class_name
    if any(classes[a, b] is None for a in range(num_nodes) for b in range(num_nodes) if a != b):
        raise ValueError("some pair of squares is in no pair class")
    return classes


def recompute_and_check_distance_accuracy(predicted_bins: np.ndarray, true_bins: np.ndarray, pair_classes: np.ndarray,
                                          distance_metadata: dict, evaluation_record: dict, run_directory: Path) -> dict:
    """Accuracy per pair class from the saved predictions; it must equal the run's evaluation record."""
    off_diagonal = ~np.eye(predicted_bins.shape[0], dtype=bool)
    if np.any(predicted_bins[off_diagonal] < 0) or np.any(predicted_bins[off_diagonal] >= int(distance_metadata["num_bins"])):
        raise ValueError(f"{run_directory}: a predicted bin is outside 0..{int(distance_metadata['num_bins']) - 1}")
    recomputed = distance_accuracy_by_pair_class(
        predicted_bins[off_diagonal], true_bins[off_diagonal], pair_classes[off_diagonal],
        pooled_classes={"trained_pairs": tuple(distance_metadata["trained_pair_classes"])},
        bin_width=float(distance_metadata["bin_width"]),
    )
    recorded = evaluation_record["distance_by_pair_class"]
    for class_name in PAIR_CLASS_NAMES:
        for key in ("num_pairs", "exact_bin_accuracy", "mean_absolute_error_edge_units"):
            ours, theirs = recomputed[class_name][key], recorded[class_name][key]
            if (ours is None) != (theirs is None) or (ours is not None and abs(ours - theirs) > ACCURACY_TOLERANCE):
                raise ValueError(f"{run_directory}: {class_name}.{key} recomputed from the saved predictions ({ours}) "
                                 f"!= evaluation record ({theirs})")
    return recomputed


def margin_candidate_matrices(topology: str, metric: str, board_size: int, distance_metadata: dict, config: dict) -> dict:
    """Q2 item 7. Uniform boards: 07's five uniform boards. Curved boards: the four glued topologies with the model's
    own profile lengths, plus the uniform flat_grid."""
    if metric == "uniform":
        return {name: compute_geodesic_distance_matrix(name, board_size).astype(float)
                for name in config["geometry"]["candidate_topologies"]}
    vertical = float(distance_metadata["edge_lengths"]["v"])
    horizontal = np.asarray(distance_metadata["edge_lengths"]["h_r"], dtype=float)
    candidates = {name: compute_weighted_shortest_path_distances(build_edge_length_matrix(name, board_size, vertical, horizontal))
                  for name in GLUED_TOPOLOGIES}
    candidates["flat_grid"] = compute_geodesic_distance_matrix("flat_grid", board_size).astype(float)
    return candidates


def q2_quantities(embeddings: np.ndarray, topology: str, board_size: int, held_out_edges: list, held_out_edge_records: list[dict]) -> dict:
    """SEAM_CLOSED, LR_SEAM_MOVES_INFERRED and the four-way outcome of one model (rule Q2 items 1-5; also Q5)."""
    closure = left_right_seam_closure(embeddings, topology, board_size, held_out_edges)
    moves = left_right_seam_moves_inferred(held_out_edge_records, topology, board_size)
    return {
        "seam_closure": closure,
        "lr_seam_moves_inferred": moves,
        "seam_closed": closure["seam_closed"],
        "moves_inferred": moves["inferred"],
        "outcome": classify_twisted_board_model_outcome(closure["seam_closed"], moves["inferred"]),
        "top_bottom_seam": {"status": DESCRIPTIVE, **top_bottom_seam_closure(embeddings, topology, board_size, held_out_edges)},
    }


def q3_classification(predicted_bins: np.ndarray, distance_metadata: dict, topology: str) -> dict:
    """Rule Q3 for one model: classification of its held-out-dependent ordered pairs, and the two labels."""
    bin_arguments = (float(distance_metadata["bin_width"]), int(distance_metadata["num_bins"]))
    details = distance_metadata["held_out_dependent_pair_details"]
    first = np.array([d["pair"][0] for d in details] + [d["pair"][1] for d in details], dtype=np.int64)
    second = np.array([d["pair"][1] for d in details] + [d["pair"][0] for d in details], dtype=np.int64)
    sub_labels = [d["sub_label"] for d in details] * 2

    def bins_of(key: str):
        if distance_metadata.get(key) is None:
            return None
        return distance_to_bin(np.asarray(distance_metadata[key], dtype=float)[first, second], *bin_arguments)

    with_a_label = (NON_SEAM_SUB_LABEL,) if topology == "flat_grid" else (LR_SEAM_SUB_LABEL, NON_SEAM_SUB_LABEL)
    result = classify_held_out_dependent_pair_predictions(
        predicted_bins[first, second], bins_of("d_true"), bins_of("d_train_graph"),
        bins_of("d_twin") if topology in TWISTED_TOPOLOGIES else None, sub_labels, sub_labels_with_a_label=with_a_label,
    )
    del result["pair_classes"], result["entering"]  # per-pair arrays; everything reported is in by_sub_label
    result["labels"] = {name: result["by_sub_label"][name]["label"] for name in with_a_label}
    return result


def summarize_distance_run(run_directory: Path, run: dict, config: dict, analysis: dict, smoke_test: bool) -> tuple[dict, np.ndarray]:
    """(per-model record, primary-site embeddings) of one distance-supervised run at the final checkpoint.

    Q4's paired statistic needs a second model and is added by add_q4_to_models.
    """
    topology, metric, arm, seed = run["topology"], run["metric"], run["arm"], run["seed"]
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    stop_if_smoke_and_registered_outputs_are_mixed(run_summary, smoke_test, run_directory)
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    distance_metadata = metadata["distance_supervision"]
    for key, expected in (("topology", topology), ("seed", seed)):
        if metadata[key] != expected:
            raise ValueError(f"{run_directory}: dataset_metadata {key} = {metadata[key]!r}, expected {expected!r}")
    for key, expected in (("metric", metric), ("arm", arm)):
        if distance_metadata[key] != expected:
            raise ValueError(f"{run_directory}: distance_supervision {key} = {distance_metadata[key]!r}, expected {expected!r}")
    primary_site = config["geometry"]["primary_site"]
    board_size = int(metadata["board_size"])
    num_nodes = board_size * board_size
    final_step = final_checkpoint_step(run_summary, config, smoke_test, run_directory)
    evaluation_record = next(record for record in read_jsonl(run_directory / "evaluation_records.jsonl") if int(record["step"]) == final_step)
    embeddings = load_primary_site_embeddings(run_directory, final_step, primary_site)
    with np.load(run_directory / "distance_predictions" / f"step_{final_step:06d}.npz") as arrays:
        predicted_bins = np.asarray(arrays["predicted_bin"], dtype=np.int64)

    # ---- RV
    d_true = np.asarray(distance_metadata["d_true"], dtype=float)
    true_bins = distance_to_bin(d_true, float(distance_metadata["bin_width"]), int(distance_metadata["num_bins"]))
    accuracy = recompute_and_check_distance_accuracy(predicted_bins, true_bins, ordered_pair_class_matrix(distance_metadata, num_nodes),
                                                     distance_metadata, evaluation_record, run_directory)
    validity = classify_model_validity(
        float(evaluation_record["validation_destination_accuracy"]),
        accuracy["ordinary_held_out"]["within_one_bin_accuracy"],
        accuracy["trained_pairs"]["within_one_bin_accuracy"],
    )

    # ---- Q2 / Q5
    inference = held_out_edge_inference(
        evaluation_record, metadata["held_out_directed_edges"], int(metadata["num_test_walks_per_held_out_directed_edge"]), num_nodes,
        edge_accuracy_threshold=float(analysis["held_out_edge_inferred_threshold"]),
        class_inferred_fraction=float(analysis["held_out_class_inferred_fraction"]),
        significance_level=float(analysis["significance_level"]),
    )
    edge_records = [record for class_name in ("seam", "non_seam") if inference[class_name] for record in inference[class_name]["edges"]]
    q2 = q2_quantities(embeddings, topology, board_size, metadata["held_out_undirected_edges"], edge_records)
    rng = np.random.default_rng([int(analysis["analysis_random_seed"]), SUPPORTED_TOPOLOGIES.index(topology), seed, final_step,
                                 METRIC_INDEX[metric], list(ARM_CODES).index(arm)])
    q2["secondary_margin_criterion"] = {"status": SECONDARY, **rsa_margin_over_candidate_distance_matrices(
        embeddings, margin_candidate_matrices(topology, metric, board_size, distance_metadata, config), topology,
        num_permutations=int(analysis["num_node_permutations"]), num_bootstrap_resamples=int(analysis["num_node_bootstrap_resamples"]),
        confidence_level=float(analysis["bootstrap_confidence_level"]), significance_level=float(analysis["significance_level"]), rng=rng)}
    q2["secondary_persistent_homology"] = {"status": SECONDARY, "readout": None}
    geometry_path = run_directory / "geometry_metrics.jsonl"
    if geometry_path.exists():
        geometry = {int(record["step"]): record for record in read_jsonl(geometry_path)}
        if final_step in geometry:
            q2["secondary_persistent_homology"]["readout"] = homology_readout(
                geometry[final_step], primary_site, topology, float(config["geometry"]["persistent_homology"]["persistence_threshold_fraction"]))

    # ---- Q4 parts that need one model only
    q4 = None
    if metric == "curved":
        uniform_distances = compute_weighted_shortest_path_distances(build_board_edge_lengths(topology, board_size, "uniform").edge_length_matrix)
        rsa_curved, rsa_uniform = rsa_against_distance_matrix(embeddings, d_true), rsa_against_distance_matrix(embeddings, uniform_distances)
        q4 = {
            "secondary_rsa_curved_minus_uniform": {"status": SECONDARY, "rsa_curved": rsa_curved, "rsa_uniform": rsa_uniform,
                                                   "difference": rsa_curved - rsa_uniform},
            "descriptive_old_single_model_statistic": {"status": DESCRIPTIVE, **interior_horizontal_edge_length_correlation(
                embeddings, board_size, distance_metadata["edge_lengths"]["h_r"])},
        }

    record = {
        "run_name": run["run_name"], "topology": topology, "metric": metric, "arm": arm, "arm_code": ARM_CODES[arm], "seed": seed,
        "stage": run["stage"], "run_directory": str(run_directory),
        "provenance": {key: run_summary.get(key) for key in (
            "smoke_test", "preregistered", "git_commit", "git_dirty", "allow_dirty_tree", "allow_unregistered_run", "device", "torch_version")},
        "primary_site": primary_site, "final_step": final_step, "total_runtime_seconds": run_summary.get("total_runtime_seconds"),
        "edge_length_profile": distance_metadata["profile"],
        "horizontal_edge_length_by_row": distance_metadata["edge_lengths"]["h_r"],
        "held_out_undirected_edges": metadata["held_out_undirected_edges"],
        "validity": {"status": PRIMARY, **validity},
        "valid": validity["valid"],
        "distance_accuracy_by_pair_class": {"note": "recomputed from distance_predictions; checked equal to the evaluation record",
                                            **accuracy},
        "ordinary_held_out_mean_signed_bin_error": accuracy["ordinary_held_out"]["mean_signed_bin_error"],
        "own_board_rho": rsa_against_distance_matrix(embeddings, d_true),
        "held_out_edge_inference": inference,
        "q2_q5": q2,
        "q3": {"status": PRIMARY if arm == LEAK_FREE_ARM else EXPLORATORY + ": rule Q3 is for arm A1",
               **q3_classification(predicted_bins, distance_metadata, topology)},
        "q4": q4,
    }
    return record, embeddings


def summarize_walks_only_model(experiment_directory: Path, topology: str, seed: int, config: dict, smoke_test: bool) -> tuple[dict, np.ndarray] | None:
    """Arm A0: the pre-registration 07 model of (topology, seed), from its run directory and its per-model summary."""
    run_directory = experiment_directory / f"{topology}_seed{seed}"
    summary_path = experiment_directory / "preregistered_summary" / "per_model" / f"{topology}_seed{seed}.json"
    if not (run_directory / "dataset_metadata.json").exists() or not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    stop_if_smoke_and_registered_outputs_are_mixed(summary["provenance"], smoke_test, summary_path)
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    board_size = int(metadata["board_size"])
    final_step = int(summary["checkpoint_steps"][-1])
    if not smoke_test and final_step != int(config["training"]["num_steps"]):
        raise ValueError(f"{run_directory}: last checkpoint {final_step} != {config['training']['num_steps']} steps")
    embeddings = load_primary_site_embeddings(run_directory, final_step, config["geometry"]["primary_site"])
    own_rho = rsa_against_distance_matrix(embeddings, compute_geodesic_distance_matrix(topology, board_size).astype(float))
    recorded_rho = summary["q1"]["final_primary_site_statistics"].get("global", {}).get("rho_by_candidate", {}).get(topology)
    if recorded_rho is not None and abs(recorded_rho - own_rho) > 1e-6:
        raise ValueError(f"{run_directory}: own-board rho recomputed ({own_rho}) != pre-registration 07 summary ({recorded_rho})")
    q3 = summary["q3"]
    edge_records = [record for class_name in ("seam", "non_seam") if q3.get(class_name) for record in q3[class_name]["edges"]]
    validity = classify_model_validity(float(summary["final_validation_destination_accuracy"]), None, None)
    record = {
        "run_name": f"walks_only__{topology}__seed{seed}", "topology": topology, "metric": "uniform", "arm": WALKS_ONLY_ARM,
        "arm_code": "A0", "seed": seed, "run_directory": str(run_directory), "per_model_summary": str(summary_path),
        "final_step": final_step, "held_out_undirected_edges": metadata["held_out_undirected_edges"],
        "validity": validity, "valid": validity["valid"], "own_board_rho": own_rho,
        "q2_q5": q2_quantities(embeddings, topology, board_size, metadata["held_out_undirected_edges"], edge_records),
    }
    return record, embeddings


# --------------------------------------------------------------------------- cells (R0)

def cell_label(models: list[dict | None], label_of) -> dict:
    """R0 over the seeds of one cell. ``models`` has one entry per seed (None = run not present).

    No run present -> NOT_YET_RUN. Otherwise R0 with the missing seeds carrying no label; ``complete`` is False.
    A model that is not VALID carries no label.
    """
    present = [model for model in models if model is not None]
    if not present:
        return {"cell_label": NOT_YET_RUN, "complete": False, "num_runs_present": 0, "num_runs_missing": len(models)}
    labels = [None if model is None else label_of(model) for model in models]
    result = aggregate_cell_label(labels, [model is not None and model["valid"] for model in models])
    return {**result, "complete": len(present) == len(models), "num_runs_present": len(present), "num_runs_missing": len(models) - len(present),
            "per_seed_validity": [None if model is None else model["validity"]["label"] for model in models],
            "per_seed_labels_before_exclusion": labels}


# --------------------------------------------------------------------------- experiment-level rules

def summarize_validity(models: dict) -> dict:
    present = {name: model for name, model in models.items() if model is not None}
    counts: dict[str, int] = {}
    for model in present.values():
        counts[model["validity"]["label"]] = counts.get(model["validity"]["label"], 0) + 1
    return {
        "status": PRIMARY, "label_counts": counts,
        "per_model": {name: {key: model["validity"][key] for key in (
            "label", "walk_validation_destination_accuracy", "ordinary_held_out_within_one_bin_accuracy", "trained_pairs_within_one_bin_accuracy")}
            | {"ordinary_held_out_exact_bin_accuracy": model["distance_accuracy_by_pair_class"]["ordinary_held_out"]["exact_bin_accuracy"]}
            for name, model in present.items()},
        "exact_bin_accuracy_status": SECONDARY,
    }


def summarize_q1(models: dict, walks_only: dict, seeds: list[int], significance_level: float = 0.05) -> dict:
    pairs, a1_rhos, a0_rhos, labels, a0_valid = [], [], [], [], []
    for topology in Q1_TOPOLOGIES:
        for seed in seeds:
            a1 = models.get(distance_supervision_run_name(topology, "uniform", LEAK_FREE_ARM, seed))
            a0 = walks_only.get((topology, seed))
            entry = {"topology": topology, "seed": seed, "missing": [name for name, model in (("A1", a1), ("A0", a0)) if model is None]}
            if not entry["missing"]:
                if sorted(map(sorted, a1["held_out_undirected_edges"])) != sorted(map(sorted, a0["held_out_undirected_edges"])):
                    raise ValueError(f"{topology} seed {seed}: held-out edges differ from the walks-only model's; the pairing is broken")
                entry.update(a1_own_board_rho=a1["own_board_rho"], a0_own_board_rho=a0["own_board_rho"],
                             difference=a1["own_board_rho"] - a0["own_board_rho"], a1_validity=a1["validity"]["label"],
                             a0_validity=a0["validity"]["label"])
                a1_rhos.append(a1["own_board_rho"])
                a0_rhos.append(a0["own_board_rho"])
                labels.append(a1["validity"]["label"])
                a0_valid.append(a0["validity"]["label"] != WALK_INVALID)
            pairs.append(entry)
    num_expected, num_present = len(pairs), len(a1_rhos)
    result = {"statistic": "own-board RSA rho at the primary site, A1 (leak_free) minus the paired A0 (walks only)",
              "num_pairs_expected": num_expected, "num_pairs_present": num_present, "complete": num_present == num_expected, "pairs": pairs}
    if num_present == 0:
        return {**result, "outcome": NOT_YET_RUN}
    tests = distance_supervision_effect_on_own_board_rho(a1_rhos, a0_rhos, labels, a0_valid, significance_level)
    return {**result, "outcome": tests["all_pairs"]["outcome_wording"],
            "all_pairs": {"status": PRIMARY, **tests["all_pairs"]},
            "valid_pairs": {"status": SECONDARY, **tests["valid_pairs"]},
            "mean_difference_status": SECONDARY,
            "num_pairs_dropped_for_a_walk_invalid_model": tests["num_pairs_dropped_for_a_walk_invalid_model"]}


def models_of_cell(models: dict, topology: str, metric: str, arm: str, seeds: list[int]) -> list[dict | None]:
    return [models.get(distance_supervision_run_name(topology, metric, arm, seed)) for seed in seeds]


def summarize_q2(models: dict, boards: list[tuple[str, str]], seeds: list[int]) -> dict:
    cells = {}
    for topology, metric in boards:
        if topology not in TWISTED_TOPOLOGIES:
            continue
        entries = models_of_cell(models, topology, metric, ALL_PAIRS_ARM, seeds)
        cells[f"{topology}__{metric}"] = {
            "topology": topology, "metric": metric, "arm": ALL_PAIRS_ARM,
            **cell_label(entries, lambda model: model["q2_q5"]["outcome"]),
            "per_seed": [None if model is None else {
                "seed": model["seed"], "validity": model["validity"]["label"], "outcome": model["q2_q5"]["outcome"],
                "seam_closed": model["q2_q5"]["seam_closed"], "lr_seam_moves_inferred": model["q2_q5"]["moves_inferred"],
                "mean_ratio_true": model["q2_q5"]["seam_closure"]["mean_ratio_true"],
                "criterion_ii": model["q2_q5"]["seam_closure"]["criterion_ii"],
                "num_lr_seam_edges_inferred": model["q2_q5"]["lr_seam_moves_inferred"]["num_inferred"],
                "num_held_out_lr_seam_edges": model["q2_q5"]["lr_seam_moves_inferred"]["num_edges"],
                "secondary_margin_selected": model["q2_q5"]["secondary_margin_criterion"]["selected"],
                "secondary_margin": model["q2_q5"]["secondary_margin_criterion"]["margin"],
            } for model in entries],
        }
    return {"status": PRIMARY, "cells": cells}


def summarize_q3(models: dict, boards: list[tuple[str, str]], seeds: list[int]) -> dict:
    cells = {}
    for topology, metric in boards:
        entries = models_of_cell(models, topology, metric, LEAK_FREE_ARM, seeds)
        label_names = (NON_SEAM_SUB_LABEL,) if topology == "flat_grid" else (LR_SEAM_SUB_LABEL, NON_SEAM_SUB_LABEL)
        cells[f"{topology}__{metric}"] = {
            "topology": topology, "metric": metric, "arm": LEAK_FREE_ARM,
            "labels": {name: cell_label(entries, lambda model, name=name: model["q3"]["labels"][name]) for name in label_names},
            "per_seed": [None if model is None else {
                "seed": model["seed"], "validity": model["validity"]["label"], "labels": model["q3"]["labels"],
                "ordinary_held_out_mean_signed_bin_error": model["ordinary_held_out_mean_signed_bin_error"],
                "by_sub_label": {name: {key: row[key] for key in ("num_entering", "denominator", "num_ambiguous", "fractions")}
                                 for name, row in model["q3"]["by_sub_label"].items()},
            } for model in entries],
        }
    return {"status": PRIMARY, "signed_bin_error_status": SECONDARY, "cells": cells}


def add_q4_to_models(models: dict, embeddings: dict, board_size: int) -> None:
    """Rule Q4 items 1-4 and 9 for every curved-board model present: the paired statistic against its uniform twin."""
    for name, model in models.items():
        if model is None or model["metric"] != "curved":
            continue
        twin_name = distance_supervision_run_name(model["topology"], "uniform", model["arm"], model["seed"])
        twin = models.get(twin_name)
        paired = {"status": PRIMARY, "paired_uniform_run": twin_name, "paired_uniform_run_present": twin is not None,
                  "paired_uniform_validity": None if twin is None else twin["validity"]["label"], "label": None, "statistic": None}
        if twin is None:
            paired["no_label_reason"] = "the paired uniform-form run is not present"
        else:
            if sorted(map(sorted, model["held_out_undirected_edges"])) != sorted(map(sorted, twin["held_out_undirected_edges"])):
                raise ValueError(f"{name}: held-out edges differ from {twin_name}'s; the pairing is broken")
            statistic = paired_log_ratio_edge_length_correlation(embeddings[name], embeddings[twin_name], board_size,
                                                                 model["horizontal_edge_length_by_row"])
            decision = classify_metric_carried(statistic["spearman_rho"], twin["valid"])
            paired.update(statistic=statistic, label=decision["label"], label_status=decision["status"],
                          no_label_reason=decision["no_label_reason"], row_permutation_p_value_status=
                          SECONDARY + "; not calibrated on the null, not a significance test")
        model["q4"]["paired_log_ratio"] = paired


def summarize_q4(models: dict, walks_only: dict, walks_only_embeddings: dict, boards: list[tuple[str, str]], arms: list[str],
                 seeds: list[int], board_size: int) -> dict:
    cells = {}
    for topology, metric in boards:
        if metric != "curved":
            continue
        for arm in arms:
            entries = models_of_cell(models, topology, metric, arm, seeds)
            cells[f"{topology}__{metric}__{arm}"] = {
                "topology": topology, "metric": metric, "arm": arm,
                **cell_label(entries, lambda model: model["q4"]["paired_log_ratio"]["label"]),
                "per_seed": [None if model is None else {
                    "seed": model["seed"], "validity": model["validity"]["label"],
                    "label": model["q4"]["paired_log_ratio"]["label"],
                    "label_status": model["q4"]["paired_log_ratio"].get("label_status"),
                    "no_label_reason": model["q4"]["paired_log_ratio"].get("no_label_reason"),
                    "paired_spearman_rho": (model["q4"]["paired_log_ratio"]["statistic"] or {}).get("spearman_rho"),
                    "row_permutation_p_value": (model["q4"]["paired_log_ratio"]["statistic"] or {}).get("row_permutation_p_value"),
                    "rsa_curved_minus_uniform": model["q4"]["secondary_rsa_curved_minus_uniform"]["difference"],
                    "old_single_model_rho": model["q4"]["descriptive_old_single_model_statistic"]["spearman_rho"],
                } for model in entries],
            }
    # descriptive: the old single-model statistic of the walks-only models against each topology's curved lengths
    walks_only_old_statistic = {}
    for (topology, seed), model in walks_only.items():
        if model is not None and topology in GLUED_TOPOLOGIES:
            lengths = build_board_edge_lengths(topology, board_size, "curved").horizontal_edge_length_by_row
            walks_only_old_statistic[f"{topology}__seed{seed}"] = interior_horizontal_edge_length_correlation(
                walks_only_embeddings[(topology, seed)], board_size, lengths)["spearman_rho"]
    return {"status": PRIMARY, "cells": cells,
            "descriptive_old_single_model_statistic_walks_only": {"status": DESCRIPTIVE, "rho": walks_only_old_statistic}}


def summarize_q5(models: dict, walks_only: dict, boards: list[tuple[str, str]], arms: list[str], seeds: list[int]) -> dict:
    rows = []
    for topology, metric in boards:
        if topology not in GLUED_TOPOLOGIES:
            continue
        for arm in [WALKS_ONLY_ARM] + arms:
            if arm == WALKS_ONLY_ARM:
                if metric != "uniform":
                    continue  # A0 exists for the uniform boards only
                entries = [walks_only.get((topology, seed)) for seed in seeds]
            else:
                entries = models_of_cell(models, topology, metric, arm, seeds)
            rows.append({
                "topology": topology, "metric": metric, "arm": arm, "arm_code": ARM_CODES[arm],
                "per_seed": [None if model is None else {
                    "seed": model["seed"], "validity": model["validity"]["label"], "seam_closed": model["q2_q5"]["seam_closed"],
                    "lr_seam_moves_inferred": model["q2_q5"]["moves_inferred"], "outcome": model["q2_q5"]["outcome"],
                    "mean_ratio_true": model["q2_q5"]["seam_closure"]["mean_ratio_true"],
                } for model in entries],
            })
    return {"status": DESCRIPTIVE, "rows": rows}


def provenance_problems(models: dict, walks_only: dict, smoke_test: bool) -> list[str]:
    present = [model for model in models.values() if model is not None]
    problems = []
    if len(present) < len(models):
        problems.append(f"{len(models) - len(present)} of {len(models)} runs missing")
    if any(model is None for model in walks_only.values()):
        problems.append(f"{sum(model is None for model in walks_only.values())} of {len(walks_only)} walks-only (A0) models missing")
    if smoke_test:
        problems.append("smoke-test runs")
    if any(model["provenance"]["git_dirty"] for model in present):
        problems.append("runs from a dirty working tree")
    if any(not model["provenance"]["preregistered"] for model in present):
        problems.append("runs of a config with preregistered: false")
    if len({model["provenance"]["git_commit"] for model in present}) > 1:
        problems.append("runs from different commits")
    if len({model["provenance"]["device"] for model in present}) > 1:
        problems.append("runs on different devices")
    return problems


# --------------------------------------------------------------------------- outcome table

def _show(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _per_seed(entries: list, render) -> str:
    return "; ".join("not run" if entry is None else render(entry) for entry in entries)


def write_outcome_table(path: Path, summary: dict) -> None:
    lines = [f"# {summary['experiment_name']}: pre-registered outcomes (pre-registration 14, final checkpoint)", ""]
    if summary["smoke_test"]:
        lines += ["**SMOKE TEST: a pipeline check, not a result.**", ""]
    lines += [f"- Runs present: {summary['num_runs_present']} of {summary['num_runs_expected']}; by stage: "
              + ", ".join(f"{name} {stage['num_present']}/{stage['num_expected']}" for name, stage in summary["stages"].items()),
              f"- Walks-only (A0) models found: {summary['num_walks_only_models_present']} of {summary['num_walks_only_models_expected']}",
              f"- Provenance problems: {summary['provenance']['problems'] or 'none'}",
              "- A cell is one (board, arm) with 3 seeds. NOT_YET_RUN = no run of the cell is present. A cell with missing runs is "
              "aggregated by R0 with the missing seeds carrying no label, and is marked incomplete.", ""]

    validity = summary["validity"]
    lines += [f"## RV. Validity ({validity['status']})", "", f"Label counts: {validity['label_counts'] or 'no run present'}", "",
              "| run | label | walk accuracy | within-one-bin, ordinary held-out | within-one-bin, trained pairs | exact-bin, ordinary held-out (secondary) |",
              "|---|---|---|---|---|---|"]
    for name, row in validity["per_model"].items():
        lines.append(f"| {name} | {row['label']} | {_show(row['walk_validation_destination_accuracy'])} | "
                     f"{_show(row['ordinary_held_out_within_one_bin_accuracy'])} | {_show(row['trained_pairs_within_one_bin_accuracy'])} | "
                     f"{_show(row['ordinary_held_out_exact_bin_accuracy'])} |")

    q1 = summary["q1"]
    lines += ["", "## Q1. Distance supervision on boards that already form a map", "",
              f"Pairs present: {q1['num_pairs_present']} of {q1['num_pairs_expected']}" + ("" if q1["complete"] else " (INCOMPLETE)"), ""]
    if q1["outcome"] == NOT_YET_RUN:
        lines.append(f"Outcome: {NOT_YET_RUN}")
    else:
        for key, title in (("all_pairs", "All pairs"), ("valid_pairs", "Pairs whose A1 model is VALID")):
            test = q1[key]
            lines.append(f"- {title} ({test['status']}): **{test['outcome_wording']}** (n = {test['num_pairs']}, +{test['increases']} / "
                         f"-{test['decreases']} / ={test['ties']}, p = {_show(test['sign_test_p_value'])}; mean difference "
                         f"{_show(test['mean_difference'])}, secondary)")
        lines.append("- Stated in advance: A0 own-board rho is near ceiling (flat_grid 0.90-0.93, cylinder 0.84-0.87, torus 0.97-0.98); "
                     "the test needs 8 of 9 differences of one sign.")

    q2 = summary["q2"]
    lines += ["", f"## Q2. Holding the twisted boards with all distances given (arm A2; {q2['status']})", "",
              "| board | cell outcome | complete | per seed: validity, outcome, mean ratio_true, criterion (ii), LR seam edges inferred | margin criterion (secondary) |",
              "|---|---|---|---|---|"]
    for name, cell in q2["cells"].items():
        lines.append(f"| {name} | **{cell['cell_label']}** | {_show(cell['complete'])} | " + _per_seed(cell.get("per_seed", []), lambda e: (
            f"s{e['seed']} {e['validity']}, {e['outcome']}, {_show(e['mean_ratio_true'])}, {_show(e['criterion_ii'])}, "
            f"{e['num_lr_seam_edges_inferred']}/{e['num_held_out_lr_seam_edges']}")) + " | " + _per_seed(
            cell.get("per_seed", []), lambda e: f"s{e['seed']} {_show(e['secondary_margin_selected'])} ({_show(e['secondary_margin'])})") + " |")

    q3 = summary["q3"]
    lines += ["", f"## Q3. Which distance for held-out-dependent pairs, without leakage (arm A1; {q3['status']})", "",
              "Per seed: validity, label (denominator, AMBIGUOUS), and the mean signed bin error on ordinary held-out pairs (secondary).", "",
              "| board | LR-seam cell label | non-seam cell label | complete | per seed |", "|---|---|---|---|---|"]
    for name, cell in q3["cells"].items():
        def render(entry: dict) -> str:
            parts = [f"{label_name} {label} ({entry['by_sub_label'][label_name]['denominator']}, {entry['by_sub_label'][label_name]['num_ambiguous']})"
                     for label_name, label in entry["labels"].items()]
            return f"s{entry['seed']} {entry['validity']}: " + ", ".join(parts) + f"; signed error {_show(entry['ordinary_held_out_mean_signed_bin_error'])}"
        lr_cell = cell["labels"].get(LR_SEAM_SUB_LABEL)
        non_seam_cell = cell["labels"][NON_SEAM_SUB_LABEL]
        lines.append(f"| {name} | {'–' if lr_cell is None else '**' + lr_cell['cell_label'] + '**'} | **{non_seam_cell['cell_label']}** | "
                     f"{_show(non_seam_cell['complete'])} | {_per_seed(cell['per_seed'], render)} |")

    q4 = summary["q4"]
    lines += ["", f"## Q4. The metric on curved boards ({q4['status']})", "",
              "Per seed: validity, label, paired rho; then secondary: row-permutation p (not calibrated on the null, not a significance "
              "test) and RSA(curved) - RSA(uniform); then descriptive: the old single-model rho.", "",
              "| board, arm | cell label | complete | per seed |", "|---|---|---|---|"]
    for name, cell in q4["cells"].items():
        lines.append(f"| {name} | **{cell['cell_label']}** | {_show(cell['complete'])} | " + _per_seed(cell.get("per_seed", []), lambda e: (
            f"s{e['seed']} {e['validity']}, {e['label'] or e['label_status'] or 'no label'}, {_show(e['paired_spearman_rho'])}; "
            f"p {_show(e['row_permutation_p_value'])}, {_show(e['rsa_curved_minus_uniform'])}; old {_show(e['old_single_model_rho'])}")) + " |")
    old = q4["descriptive_old_single_model_statistic_walks_only"]["rho"]
    lines += ["", "Descriptive, walks-only (A0) models, old single-model statistic against the topology's curved lengths: "
              + (", ".join(f"{name} {_show(value)}" for name, value in old.items()) or "no A0 model found")]

    q5 = summary["q5"]
    lines += ["", f"## Q5. Orientability x curvature ({q5['status']}; no outcome label)", "",
              "| board | arm | per seed: validity, SEAM_CLOSED, LR_SEAM_MOVES_INFERRED, mean ratio_true |", "|---|---|---|"]
    for row in q5["rows"]:
        lines.append(f"| {row['topology']}, {row['metric']} | {row['arm_code']} | " + _per_seed(row["per_seed"], lambda e: (
            f"s{e['seed']} {e['validity']}, {_show(e['seam_closed'])}, {_show(e['lr_seam_moves_inferred'])}, {_show(e['mean_ratio_true'])}")) + " |")

    lines += ["", "## Missing runs", "", ", ".join(summary["missing_runs"]) or "none", ""]
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- main

def print_timing_only(experiment_directory: Path, runs: list[dict]) -> None:
    """run name, completed yes/no, wall-clock seconds from run_summary.json; nothing else."""
    for run in runs:
        summary_path = experiment_directory / run["run_name"] / "run_summary.json"
        if summary_path.exists():
            seconds = json.loads(summary_path.read_text()).get("total_runtime_seconds")
            print(f"{run['run_name']}\tyes\t{'' if seconds is None else f'{float(seconds):.1f}'}")
        else:
            print(f"{run['run_name']}\tno\t")


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--smoke-test", action="store_true", help=f"summarize *{SMOKE_TEST_SUFFIX} runs with {SMOKE_TEST_NUM_RESAMPLES} resamples")
    parser.add_argument("--timing-only", action="store_true", help="print only run name, completed yes/no, wall-clock seconds")
    parser.add_argument("--print-outcomes", action="store_true", help="also print outcome_table.md (result values)")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    analysis = {**DEFAULT_ANALYSIS, **config.get("analysis", {})}
    experiment_name = config["experiment_name"]
    walks_only_experiment = config["distance_supervision"]["paired_walk_only_experiment"]
    if args.smoke_test:
        analysis.update(num_node_permutations=SMOKE_TEST_NUM_RESAMPLES, num_node_bootstrap_resamples=SMOKE_TEST_NUM_RESAMPLES)
        experiment_name += "" if SMOKE_TEST_SUFFIX in experiment_name else SMOKE_TEST_SUFFIX
        walks_only_experiment += "" if SMOKE_TEST_SUFFIX in walks_only_experiment else SMOKE_TEST_SUFFIX
    experiment_directory = args.results_root / experiment_name
    runs = list_distance_supervision_runs(config)
    if args.timing_only:
        print_timing_only(experiment_directory, runs)
        return

    output_directory = experiment_directory / "preregistered_summary"
    (output_directory / "per_model").mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in config["data"]["seeds"]]
    boards, arms = all_boards(config), [str(arm) for arm in config["distance_supervision"]["arms"]]
    board_size = int(config["data"]["board_size"])

    models: dict[str, dict | None] = {}
    embeddings: dict[str, np.ndarray] = {}
    for run in runs:
        run_directory = experiment_directory / run["run_name"]
        if not (run_directory / "run_summary.json").exists():
            models[run["run_name"]] = None
            print(f"[summary] missing: {run_directory}", flush=True)
            continue
        models[run["run_name"]], embeddings[run["run_name"]] = summarize_distance_run(run_directory, run, config, analysis, args.smoke_test)

    walks_only: dict[tuple[str, int], dict | None] = {}
    walks_only_embeddings: dict[tuple[str, int], np.ndarray] = {}
    for topology in config["data"]["topologies"]:
        for seed in seeds:
            loaded = summarize_walks_only_model(args.results_root / walks_only_experiment, topology, seed, config, args.smoke_test)
            walks_only[(topology, seed)] = None if loaded is None else loaded[0]
            if loaded is None:
                print(f"[summary] walks-only (A0) model not found: {args.results_root / walks_only_experiment / f'{topology}_seed{seed}'}", flush=True)
            else:
                walks_only_embeddings[(topology, seed)] = loaded[1]
                paired = [model for model in models.values() if model is not None and (model["topology"], model["seed"]) == (topology, seed)]
                for model in paired:
                    if sorted(map(sorted, model["held_out_undirected_edges"])) != sorted(map(sorted, loaded[0]["held_out_undirected_edges"])):
                        raise ValueError(f"{model['run_name']}: held-out edges differ from the walks-only model's; the pairing is broken")

    add_q4_to_models(models, embeddings, board_size)
    for name, model in models.items():
        if model is not None:
            model_path = output_directory / "per_model" / f"{name}.json"
            model_path.write_text(json.dumps(model, indent=1, default=json_default))
            print(f"[summary] {name} -> {model_path}", flush=True)

    missing = [name for name, model in models.items() if model is None]
    problems = provenance_problems(models, walks_only, args.smoke_test)
    summary = {
        "experiment_name": experiment_name,
        "config_path": str(args.config),
        "preregistration": "docs/preregistration/14_board_distance_supervision_flat_and_curved.md (section 4, rules after Revision 4)",
        "smoke_test": bool(args.smoke_test),
        "analysis": analysis,
        "primary_site": config["geometry"]["primary_site"],
        "num_runs_expected": len(models),
        "num_runs_present": len(models) - len(missing),
        "missing_runs": missing,
        "stages": {name: {"num_expected": len(stage_runs), "num_present": sum(models[run["run_name"]] is not None for run in stage_runs)}
                   for name in STAGE_NAMES_BY_NUMBER.values() for stage_runs in [[run for run in runs if run["stage"] == name]]},
        "walks_only_experiment": walks_only_experiment,
        "num_walks_only_models_expected": len(walks_only),
        "num_walks_only_models_present": sum(model is not None for model in walks_only.values()),
        "provenance": {"ok": not problems, "problems": problems},
        "validity": summarize_validity(models),
        "q1": summarize_q1(models, walks_only, seeds),
        "q2": summarize_q2(models, boards, seeds),
        "q3": summarize_q3(models, boards, seeds),
        "q4": summarize_q4(models, walks_only, walks_only_embeddings, boards, arms, seeds, board_size),
        "q5": summarize_q5(models, walks_only, boards, arms, seeds),
        "walks_only_models": {f"{topology}__seed{seed}": model for (topology, seed), model in walks_only.items()},
    }
    summary_path = output_directory / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1, default=json_default))
    table_path = output_directory / "outcome_table.md"
    write_outcome_table(table_path, summary)
    note = " (SMOKE TEST: not a result)" if args.smoke_test else ""
    print(f"[summary] {summary['num_runs_present']} of {summary['num_runs_expected']} runs present; "
          f"{summary['num_walks_only_models_present']} of {summary['num_walks_only_models_expected']} walks-only models found")
    print(f"[summary] wrote {summary_path} and {table_path}{note}")
    if args.print_outcomes:
        print(table_path.read_text())


if __name__ == "__main__":
    main()
