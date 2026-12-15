"""Pre-registered analysis of the seam exposure board experiment
(docs/preregistration/15_board_seam_exposure_share_and_hold_out.md, section 4; Q-examples and the prediction breakdown
as in the final rule revision, Revision 2).

Every rule is a pure function in src/analysis/board_seam_exposure_metrics.py (and, where pre-registration 14 already
defined it, src/analysis/board_distance_supervision_metrics.py); this script only reads the runs, calls those functions
and writes the outcome. Final checkpoint only (step 20,000). A cell is one (board, seam share, hold-out level) x 3 seeds.

  V          VALID / WALK_INVALID of every model (primary)
  R0         cell label = the label shared by >= 2 of the 3 seeds; SEEDS_DISAGREE; INSUFFICIENT
  M          LR_SEAM_MOVES_INFERRED per model and cell, edge rule "both directions >= 0.5" (primary); the count of
             INFERRED edges, the same under pre-registration 07's mean edge rule, the prediction breakdown (secondary)
  S          SEAM_CLOSED_AT_HELD_OUT per model, with per-edge ratios and flags (secondary)
  Q-share    uniform against seam-biased cell, per twisted board and level 4, 2, 1 (primary)
  Q-examples per twisted board, share and k in 2, 1: per-seed GAINED / ALREADY on the same edges at level 4 (primary);
             the accuracy of every nested edge at every level (secondary)
  Q-shape    level 0: part (i) seam ratios over all 8 LR seam edges, part (ii) margin > 0; SHAPE_HELD / SHAPE_NOT_HELD
             (primary); SELECTED and persistent homology (secondary); the two parts at levels 4, 2, 1 (descriptive)
  Q-control  cylinder for mobius, torus for klein_bottle, at the biased share: BIAS_DISTORTS / CONTROL_UNDETERMINED
  mid-path   pre-registration 07's mid-path result on the held-out LR seam edges (secondary)
  side effects, walk statistics, mirror pairs (descriptive)

Reads
  results/<experiment_name>/<topology>__<seam share>__heldout<k>__seed<s>/ and ...__control__seed<s>/
      (scripts/download_board_seam_exposure_from_modal_volume.py): run_summary.json, dataset_metadata.json,
      evaluation_records.jsonl, geometry_metrics.jsonl, node_representations/step_XXXXXX.npz
  results/<experiment_name>/reused_walks_only_models/<topology>_seed<s>/held_out_edge_predicted_square_counts_step_XXXXXX.json
      (scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py; optional): the reused models'
      predicted squares, recomputed from their saved checkpoints; the breakdown is then marked as recomputed
  results/<seam_exposure.base_experiment>/<topology>_seed<s>/   the cells that are existing pre-registration 07 runs
      (config: seam_exposure.reused_walks_only_cells): (mobius, uniform, level 4) and the uniform cylinder / torus
      controls. They are read from their run directories by the SAME function as every new run.
Writes results/<experiment_name>/preregistered_summary/
  per_model/<cell run name>.json   every per-model quantity (a reused model is named like a cell of this design)
  experiment_summary.json          every rule with cell labels and outcomes, missing runs, provenance
  outcome_table.md                 the same as tables, each block marked primary / secondary / descriptive

Checks (the script stops with an error if one fails): every model's held-out set equals what the design specifies for
its cell (src/data/board_seam_exposure_walks.py; this is the check that the reused pre-registration 07 models are the
cells the design says they are); the edges held out at level k are held out at level 4 of the same seed; the true-square
share of a saved prediction histogram equals the saved directed accuracy; a reused model's margin equals the one in
pre-registration 07's own summary (when that summary is present); smoke-test and registered outputs are never mixed.

It works on a PARTIAL set of runs: missing runs are listed; a cell with no run is NOT_YET_RUN (and so is every outcome
that needs it); a cell with some runs is aggregated by R0 with its missing seeds carrying no label and is marked
incomplete. It prints only paths and counts, never a result value, unless --print-outcomes is given.

Usage:
  .venv/bin/python scripts/summarize_board_seam_exposure_experiment.py --config configs/board_seam_exposure_8x8.yaml
  ... --timing-only       print only: run name, completed yes/no, wall-clock seconds (reads run_summary.json only)
  ... --print-outcomes    also print outcome_table.md
  ... --smoke-test        summarize the *_SMOKE_TEST runs with few resamples (pipeline check only)
"""

from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_board_distance_supervision_experiment import (  # noqa: E402
    DESCRIPTIVE,
    PRIMARY,
    SECONDARY,
    _per_seed,
    _show,
    cell_label,
    final_checkpoint_step,
    json_default,
    print_timing_only,
    stop_if_smoke_and_registered_outputs_are_mixed,
)
from scripts.summarize_board_walk_experiment import (  # noqa: E402
    DEFAULT_ANALYSIS,
    SMOKE_TEST_NUM_RESAMPLES,
    SMOKE_TEST_SUFFIX,
    analysis_rng,
    homology_readout,
    load_site_representations,
    read_jsonl,
    site_statistics,
)
from src.analysis.board_distance_supervision_metrics import left_right_seam_closure  # noqa: E402
from src.analysis.board_map_forcing_decisions import mid_path_inference  # noqa: E402
from src.analysis.board_seam_exposure_metrics import (  # noqa: E402
    BOTH_DIRECTIONS_KEY,
    INFERRED,
    LEVEL_1_CAVEAT,
    MEAN_RULE_KEY,
    NOT_YET_RUN,
    PREDICTION_CATEGORIES,
    classify_control_flag,
    classify_left_right_seam_moves_inferred,
    classify_seam_closed_at_held_out,
    classify_seam_examples_outcome,
    classify_seam_examples_seed_status,
    classify_seam_share_outcome,
    classify_shape_held,
    classify_walk_validity,
    held_out_edge_records_under_both_edge_rules,
    is_non_monotone_examples_pattern,
    left_right_seam_prediction_breakdown,
    left_right_seam_shape_part_i,
    pool_prediction_breakdowns,
    restrict_edge_records_to_left_right_seam,
)
from src.analysis.board_walk_preregistered_decisions import aggregate_over_seeds  # noqa: E402
from src.data.board_seam_exposure_walks import build_seam_exposure_held_out_set  # noqa: E402
from src.utils.board_seam_exposure_run_grid import (  # noqa: E402
    CONTROL_HOLD_OUT_LEVEL,
    hold_out_level_label,
    list_reused_walks_only_runs,
    list_seam_exposure_runs,
    seam_exposure_run_name,
)

UNIFORM_SHARE = "uniform"
CONTROL_BOARD_OF_TWISTED_BOARD = {"mobius": "cylinder", "klein_bottle": "torus"}  # Q-control item 1
FULL_LEVEL, SHAPE_LEVEL = 4, 0
SHARE_LEVELS = (4, 2, 1)       # Q-share
EXAMPLES_LEVELS = (2, 1)       # Q-examples
EXPLORATORY = "exploratory (not in pre-registration 15, section 4)"
ACCURACY_TOLERANCE = 1e-9
MARGIN_TOLERANCE = 1e-9
PREDICTION_HISTOGRAM_KEY = "held_out_edge_predicted_square_counts_by_directed_edge"
MID_PATH_ACCURACY_KEY = "held_out_mid_path_edge_accuracy_by_directed_edge"
REUSED_MODELS_FOLDER = "reused_walks_only_models"  # written by scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py
SAVED_BY_THE_RUN = "saved by the run"
RECOMPUTED_FROM_CHECKPOINT = "recomputed from the saved checkpoint"
TRAINING_DISTRIBUTION_ACCURACY_KEY = "training_distribution_validation_destination_accuracy"
WALK_STATISTIC_KEYS = ("left_right_seam_crossing_weight", "realised_left_right_seam_share",
                       "reversal_share_of_left_right_seam_crossings", "edge_column_visit_share", "traversals_per_trained_edge")


def cell_name(topology: str, seam_share: str, level) -> str:
    return f"{topology}__{seam_share}__{hold_out_level_label(level)}"


def _sorted_edges(edges) -> list[list[int]]:
    return sorted(sorted((int(edge[0]), int(edge[1]))) for edge in edges)


# --------------------------------------------------------------------------- the design's held-out sets

@lru_cache(maxsize=None)
def _designed_held_out_set(topology: str, board_size: int, seed: int, level, num_held_out_edges: int, seam_edge_fraction: float) -> dict:
    return build_seam_exposure_held_out_set(topology, board_size, seed, level, num_held_out_edges, seam_edge_fraction)


def designed_held_out_set(config: dict, topology: str, seed: int, level) -> dict:
    """What the design specifies for the cell (pre-registration 15 section 2.2), from the data module."""
    data = config["data"]
    return _designed_held_out_set(topology, int(data["board_size"]), int(seed), level, int(data["num_held_out_edges"]),
                                  float(data["seam_edge_fraction"]))


# --------------------------------------------------------------------------- one model

def predicted_square_counts_path(experiment_directory: Path, source_run_name: str, step: int) -> Path:
    """The file with a reused model's predicted-square counts recomputed from its saved checkpoint."""
    return experiment_directory / REUSED_MODELS_FOLDER / source_run_name / f"held_out_edge_predicted_square_counts_step_{step:06d}.json"


def load_recomputed_predicted_square_counts(path: Path, cell_run: dict, final_step: int) -> dict | None:
    """The recomputed counts of a reused model, or None if the file is not there. The file must be this model's."""
    if not path.exists():
        return None
    recomputed = json.loads(path.read_text())
    expected = {"topology": cell_run["topology"], "seed": cell_run["seed"], "source_run_name": cell_run["source_run_name"],
                "step": final_step, "recomputed_from_saved_checkpoint": True}
    for key, value in expected.items():
        if recomputed.get(key) != value:
            raise ValueError(f"{path}: {key} = {recomputed.get(key)!r}, expected {value!r}")
    if not recomputed["equality_check"]["passed"]:
        raise ValueError(f"{path}: the equality check with the run's saved accuracies did not pass")
    return {**recomputed, "file": str(path)}


def prediction_breakdown_of_model(evaluation_record: dict, lr_edge_records: list[dict], topology: str, board_size: int,
                                  num_walks_per_directed_edge: int, run_directory: Path, recomputed: dict | None = None) -> dict:
    """Rule M item 6 from the saved histograms; the true-square share must equal the saved directed accuracy.

    ``recomputed`` (reused pre-registration 07 models only): the counts recomputed from the saved checkpoint, used
    when the run's own evaluation record has none; the breakdown is then marked as recomputed.
    """
    histograms = evaluation_record.get(PREDICTION_HISTOGRAM_KEY)
    counts_source = {"source": SAVED_BY_THE_RUN, "recomputed_from_saved_checkpoint": False}
    if histograms is None and recomputed is not None:
        histograms = recomputed[PREDICTION_HISTOGRAM_KEY]
        counts_source = {"source": RECOMPUTED_FROM_CHECKPOINT, "recomputed_from_saved_checkpoint": True, "recomputed_counts_file": recomputed["file"],
                  "recomputed_counts_provenance": recomputed["provenance"], "recomputed_counts_equality_check": recomputed["equality_check"]}
    if histograms is None:
        return {"status": SECONDARY, "available": False, "source": None, "by_directed_edge": None, "pooled": None,
                "unavailable_reason": f"the run's evaluation record has no {PREDICTION_HISTOGRAM_KEY} "
                                      "(pre-registration 07 runs did not save the predicted squares) and no file with counts "
                                      "recomputed from the saved checkpoint is present "
                                      "(scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py)"}
    lr_edges = [record["edge"] for record in lr_edge_records]
    by_directed_edge = {}
    for record in lr_edge_records:
        for key, accuracy in record["directed_accuracies"].items():
            source, destination = (int(node) for node in key.split("->"))
            if key not in histograms:
                raise ValueError(f"{run_directory}: no predicted-square histogram for the held-out directed edge {key}")
            breakdown = left_right_seam_prediction_breakdown(histograms[key], source, destination, topology, board_size, lr_edges)
            if breakdown["num_walks"] != num_walks_per_directed_edge:
                raise ValueError(f"{run_directory}: histogram of {key} has {breakdown['num_walks']} walks, expected {num_walks_per_directed_edge}")
            if abs(breakdown["fractions"]["true_square"] - accuracy) > ACCURACY_TOLERANCE:
                raise ValueError(f"{run_directory}: true-square share of the histogram of {key} ({breakdown['fractions']['true_square']}) "
                                 f"!= saved directed accuracy ({accuracy})")
            by_directed_edge[key] = breakdown
    return {"status": SECONDARY, "available": True, **counts_source, "categories_in_order_of_precedence": list(PREDICTION_CATEGORIES),
            "by_directed_edge": by_directed_edge, "pooled": pool_prediction_breakdowns(by_directed_edge.values()) if by_directed_edge else None}


def mid_path_of_model(evaluation_record: dict, metadata: dict, topology: str, board_size: int, analysis: dict) -> dict:
    """Pre-registration 07's mid-path result (its section 4.8), restricted to the held-out LR seam edges.

    Edge rule and class rule are pre-registration 07's own: an edge is INFERRED if the mean of its two directed
    mid-path accuracies is >= 0.5; the class is INFERRED if at least half of its edges are.
    """
    if MID_PATH_ACCURACY_KEY not in evaluation_record:
        return {"status": SECONDARY, "available": False, "inferred": None, "num_edges": 0, "num_inferred": 0, "edges": []}
    fraction = float(analysis["held_out_class_inferred_fraction"])
    inference = mid_path_inference(
        evaluation_record, metadata["held_out_directed_edges"], int(metadata["num_test_walks_per_held_out_directed_edge"]),
        board_size * board_size, edge_accuracy_threshold=float(analysis["held_out_edge_inferred_threshold"]),
        class_inferred_fraction=fraction, significance_level=float(analysis["significance_level"]))
    edges = restrict_edge_records_to_left_right_seam((inference.get("seam") or {}).get("edges", []), topology, board_size)
    num_inferred = int(sum(bool(edge["inferred"]) for edge in edges))
    return {"status": SECONDARY, "available": True, "edge_rule": "pre-registration 07: mean of the two directed accuracies >= 0.5",
            "class_rule": f"pre-registration 07: at least {fraction:g} of the edges INFERRED",
            "num_edges": len(edges), "num_inferred": num_inferred,
            "inferred": bool(num_inferred >= fraction * len(edges)) if edges else None, "edges": edges}


def summarize_seam_exposure_model(run_directory: Path, cell_run: dict, config: dict, analysis: dict, smoke_test: bool) -> dict:
    """Every per-model quantity of one model at the final checkpoint, from its run directory.

    The same function reads the runs of this experiment and the reused pre-registration 07 runs; what a 07 run did
    not save (the seam_exposure metadata, the training-distribution validation set) is reported as not available;
    its prediction histograms are read from the file of counts recomputed from its saved checkpoint, when present.
    """
    topology, seam_share, level, seed = cell_run["topology"], cell_run["seam_share"], cell_run["hold_out_level"], cell_run["seed"]
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    stop_if_smoke_and_registered_outputs_are_mixed(run_summary, smoke_test, run_directory)
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    for key, expected in (("topology", topology), ("seed", seed)):
        if metadata[key] != expected:
            raise ValueError(f"{run_directory}: dataset_metadata {key} = {metadata[key]!r}, expected {expected!r}")
    seam_metadata = metadata.get("seam_exposure")
    if seam_metadata is not None:
        for key, expected in (("seam_share_condition", seam_share), ("hold_out_level", level)):
            if seam_metadata[key] != expected:
                raise ValueError(f"{run_directory}: seam_exposure {key} = {seam_metadata[key]!r}, expected {expected!r}")
    board_size = int(metadata["board_size"])
    if board_size != int(config["data"]["board_size"]):
        raise ValueError(f"{run_directory}: board_size {board_size} != the config's {config['data']['board_size']}")
    primary_site = config["geometry"]["primary_site"]
    candidates = tuple(config["geometry"]["candidate_topologies"])
    run_candidates = (run_summary.get("resolved_config") or {}).get("geometry", {}).get("candidate_topologies")
    if run_candidates is not None and tuple(run_candidates) != candidates:
        raise ValueError(f"{run_directory}: the run's candidate boards {run_candidates} != the pre-registered {list(candidates)}")
    final_step = final_checkpoint_step(run_summary, config, smoke_test, run_directory)
    evaluation_record = next(record for record in read_jsonl(run_directory / "evaluation_records.jsonl") if int(record["step"]) == final_step)

    # ---- the held-out set must be the one the design specifies for this cell
    design = designed_held_out_set(config, topology, seed, level)
    held_out_edges = _sorted_edges(metadata["held_out_undirected_edges"])
    if held_out_edges != _sorted_edges(design["held_out_edges"]):
        raise ValueError(f"{run_directory}: held-out edges {held_out_edges} != the design's set for cell "
                         f"({topology}, {seam_share}, {level}), seed {seed}: {_sorted_edges(design['held_out_edges'])}")
    lr_edges = _sorted_edges(design["held_out_left_right_seam_edges"])
    if seam_metadata is not None and _sorted_edges(seam_metadata["held_out_left_right_seam_edges"]) != lr_edges:
        raise ValueError(f"{run_directory}: the metadata's held-out left-right seam edges differ from the design's")

    # ---- V
    validity = classify_walk_validity(float(evaluation_record["validation_destination_accuracy"]))

    # ---- M: held-out edges under both edge rules
    edge_records = held_out_edge_records_under_both_edge_rules(evaluation_record["held_out_edge_accuracy_by_directed_edge"], held_out_edges)
    lr_edge_records = restrict_edge_records_to_left_right_seam(edge_records, topology, board_size)
    if [record["edge"] for record in lr_edge_records] != lr_edges:
        raise ValueError(f"{run_directory}: the held-out edges that cross the left-right seam are not the design's {lr_edges}")
    records_by_kind = {
        kind: [record for record in edge_records if record["edge"] in _sorted_edges(design[f"held_out_{kind}_edges"])]
        for kind in ("left_right_seam", "top_bottom_seam", "non_seam")
    }
    moves = classify_left_right_seam_moves_inferred(edge_records, topology, board_size, BOTH_DIRECTIONS_KEY)
    moves_mean_rule = classify_left_right_seam_moves_inferred(edge_records, topology, board_size, MEAN_RULE_KEY)

    # ---- S and Q-shape part (i): seam ratios
    representations = load_site_representations(run_directory, final_step)
    embeddings = np.asarray(representations[primary_site], dtype=np.float64)
    closure = left_right_seam_closure(embeddings, topology, board_size, held_out_edges)
    has_left_right_seam = closure["has_seam"]
    part_i = left_right_seam_shape_part_i(embeddings, topology, board_size)

    # ---- Q-shape part (ii): margin over pre-registration 07's five uniform candidates (07's own code and rng stream)
    statistics = site_statistics(embeddings, topology, board_size, candidates, analysis,
                                 analysis_rng(analysis, topology, seed, final_step, list(representations).index(primary_site)))
    global_statistics = statistics.get("global", {})
    shape = classify_shape_held(part_i["passes"], global_statistics.get("margin"))
    if level == SHAPE_LEVEL:
        shape_status = PRIMARY
    elif level == CONTROL_HOLD_OUT_LEVEL:
        shape_status = EXPLORATORY + ": Q-shape is defined for the twisted boards"
    else:
        shape_status = DESCRIPTIVE + ": the two parts at levels 4, 2, 1; no label"
    homology = None
    geometry_path = run_directory / "geometry_metrics.jsonl"
    if geometry_path.exists():
        geometry = {int(record["step"]): record for record in read_jsonl(geometry_path)}
        if final_step in geometry:
            homology = homology_readout(geometry[final_step], primary_site, topology,
                                        float(config["geometry"]["persistent_homology"]["persistence_threshold_fraction"]))

    num_walks_per_directed_edge = int(metadata["num_test_walks_per_held_out_directed_edge"])
    recomputed_counts = None
    if cell_run["reused"] and cell_run.get("experiment_directory") is not None:
        recomputed_counts = load_recomputed_predicted_square_counts(
            predicted_square_counts_path(cell_run["experiment_directory"], cell_run["source_run_name"], final_step), cell_run, final_step)
    level_4_order = design["level_4_left_right_seam_edges_in_level_order"]
    return {
        "run_name": cell_run["run_name"], "topology": topology, "seam_share": seam_share, "hold_out_level": level, "seed": seed,
        "cell": cell_name(topology, seam_share, level),
        "reused_walks_only_run": bool(cell_run["reused"]), "source_experiment": cell_run["source_experiment"],
        "source_run_name": cell_run["source_run_name"], "run_directory": str(run_directory),
        "provenance": {key: run_summary.get(key) for key in (
            "smoke_test", "preregistered", "git_commit", "git_dirty", "allow_dirty_tree", "allow_unregistered_run", "device", "torch_version")},
        "primary_site": primary_site, "final_step": final_step, "total_runtime_seconds": run_summary.get("total_runtime_seconds"),
        "held_out_undirected_edges": held_out_edges,
        "held_out_set_equals_the_design": True,
        "held_out_left_right_seam_edges": lr_edges,
        "level_4_left_right_seam_edges_in_level_order": None if level_4_order is None else [list(map(int, edge)) for edge in level_4_order],
        "level_2_is_mirror_pair": {"status": DESCRIPTIVE, "value": design["level_2_is_mirror_pair"]},
        "validity": {"status": PRIMARY, **validity},
        "valid": validity["valid"],
        "held_out_edges": {"num_test_walks_per_directed_edge": num_walks_per_directed_edge, **records_by_kind},
        "lr_seam_moves_inferred": {"status": PRIMARY, **moves},
        "lr_seam_moves_inferred_mean_edge_rule": {"status": SECONDARY, **moves_mean_rule},
        "prediction_breakdown": prediction_breakdown_of_model(evaluation_record, lr_edge_records, topology, board_size,
                                                              num_walks_per_directed_edge, run_directory, recomputed_counts),
        "seam_closed_at_held_out": {"status": SECONDARY, "label": classify_seam_closed_at_held_out(closure["seam_closed"]), **closure},
        "shape": {
            "status": shape_status, **shape,
            "label": shape["label"] if level == SHAPE_LEVEL else None,
            "part_i": part_i if has_left_right_seam else None,
            "part_ii": {"margin": global_statistics.get("margin"), "passes": shape["part_ii_passes"],
                        "rho_by_candidate": global_statistics.get("rho_by_candidate"), "error": statistics.get("error")},
            "secondary_selected": {"status": SECONDARY, "selected": bool(statistics.get("selected")) if "global" in statistics else None,
                                   "margin_bootstrap_lower": global_statistics.get("margin_bootstrap_lower"),
                                   "margin_permutation_p_value": global_statistics.get("margin_permutation_p_value"),
                                   "num_permutations": global_statistics.get("num_permutations"),
                                   "num_bootstrap_resamples": global_statistics.get("num_bootstrap_resamples")},
            "secondary_persistent_homology": {"status": SECONDARY, "readout": homology},
        },
        "mid_path": mid_path_of_model(evaluation_record, metadata, topology, board_size, analysis),
        "side_effects": {
            "status": DESCRIPTIVE,
            "num_non_seam_held_out_edges": len(records_by_kind["non_seam"]),
            "num_non_seam_held_out_edges_inferred": int(sum(record[BOTH_DIRECTIONS_KEY] for record in records_by_kind["non_seam"])),
            "num_non_seam_held_out_edges_inferred_mean_edge_rule": int(sum(record[MEAN_RULE_KEY] for record in records_by_kind["non_seam"])),
            "own_board_rho": (global_statistics.get("rho_by_candidate") or {}).get(topology),
            "training_distribution_validation_destination_accuracy": evaluation_record.get(TRAINING_DISTRIBUTION_ACCURACY_KEY),
            "uniform_walk_validation_destination_accuracy": float(evaluation_record["validation_destination_accuracy"]),
            "top_bottom_seam_held_out_edges": {
                "status": EXPLORATORY, "num_edges": len(records_by_kind["top_bottom_seam"]),
                "num_inferred": int(sum(record[BOTH_DIRECTIONS_KEY] for record in records_by_kind["top_bottom_seam"]))},
        },
        "training_walk_statistics": {
            "status": DESCRIPTIVE, "available": seam_metadata is not None,
            **{key: None if seam_metadata is None else seam_metadata.get(key) for key in WALK_STATISTIC_KEYS},
            "left_right_seam_edge_traversal_counts": None if seam_metadata is None else
            (seam_metadata.get("training_walk_statistics") or {}).get("left_right_seam_edge_traversal_counts"),
        },
    }


def check_reused_model_against_its_own_summary(model: dict, base_experiment_directory: Path) -> bool:
    """A reused pre-registration 07 model: the margin computed here must equal the one in 07's own per-model summary.

    Returns False when that summary is not present (nothing to compare with).
    """
    summary_path = base_experiment_directory / "preregistered_summary" / "per_model" / f"{model['source_run_name']}.json"
    if not summary_path.exists():
        return False
    recorded = json.loads(summary_path.read_text())["q1"]["final_primary_site_statistics"].get("global", {}).get("margin")
    ours = model["shape"]["part_ii"]["margin"]
    if recorded is not None and (ours is None or abs(recorded - ours) > MARGIN_TOLERANCE):
        raise ValueError(f"{model['run_directory']}: margin recomputed ({ours}) != pre-registration 07 summary ({recorded})")
    return True


# --------------------------------------------------------------------------- rules over cells

def _label_of_moves(model: dict) -> str | None:
    return model["lr_seam_moves_inferred"]["label"]


def control_flags(cells: dict, biased_share: str) -> dict:
    """Q-control: twisted board -> the control cell's rule-M label and the flag it puts on that board's biased cells."""
    flags = {}
    for twisted, control in CONTROL_BOARD_OF_TWISTED_BOARD.items():
        models = cells.get((control, biased_share, CONTROL_HOLD_OUT_LEVEL))
        label = NOT_YET_RUN if models is None else cell_label(models, _label_of_moves)["cell_label"]
        flags[twisted] = {"control_board": control, "control_cell": cell_name(control, biased_share, CONTROL_HOLD_OUT_LEVEL),
                          "control_cell_label": label, "flag": classify_control_flag(label)}
    return flags


def summarize_validity(cells: dict) -> dict:
    present = {model["run_name"]: model for models in cells.values() for model in models if model is not None}
    counts: dict[str, int] = {}
    for model in present.values():
        counts[model["validity"]["label"]] = counts.get(model["validity"]["label"], 0) + 1
    return {"status": PRIMARY, "label_counts": counts,
            "walk_invalid_models": {"status": DESCRIPTIVE, "run_names": sorted(name for name, model in present.items() if not model["valid"])},
            "per_model": {name: {"label": model["validity"]["label"],
                                 "uniform_walk_validation_destination_accuracy": model["validity"]["walk_validation_destination_accuracy"]}
                          for name, model in present.items()}}


def summarize_rule_m_and_s(cells: dict, flags: dict, biased_share: str) -> dict:
    """Rule M (primary) and rule S (secondary) for every cell that has held-out LR seam edges."""
    rows = {}
    for (topology, seam_share, level), models in cells.items():
        if level == SHAPE_LEVEL:
            continue
        flag = flags[topology]["flag"] if (topology in flags and seam_share == biased_share) else None
        rows[cell_name(topology, seam_share, level)] = {
            "topology": topology, "seam_share": seam_share, "hold_out_level": level,
            "status": PRIMARY, **cell_label(models, _label_of_moves),
            "control_flag": flag,
            "level_1_caveat": LEVEL_1_CAVEAT if level == 1 else None,
            "secondary_mean_edge_rule": {"status": SECONDARY, **cell_label(models, lambda m: m["lr_seam_moves_inferred_mean_edge_rule"]["label"])},
            "secondary_seam_closed_at_held_out": {
                "status": SECONDARY if level != CONTROL_HOLD_OUT_LEVEL else DESCRIPTIVE + ": seam closure of the controls triggers no flag",
                **cell_label(models, lambda m: m["seam_closed_at_held_out"]["label"])},
            "per_seed": [None if model is None else {
                "seed": model["seed"], "validity": model["validity"]["label"], "label": _label_of_moves(model),
                "num_inferred": model["lr_seam_moves_inferred"]["num_inferred"],
                "num_held_out_left_right_seam_edges": model["lr_seam_moves_inferred"]["num_held_out_left_right_seam_edges"],
                "label_mean_edge_rule": model["lr_seam_moves_inferred_mean_edge_rule"]["label"],
                "num_inferred_mean_edge_rule": model["lr_seam_moves_inferred_mean_edge_rule"]["num_inferred"],
                "lowest_directed_accuracy": min((record["lowest_directed_accuracy"] for record in model["held_out_edges"]["left_right_seam"]),
                                                default=None),
                "edges": model["held_out_edges"]["left_right_seam"],
                "seam_closed_label": model["seam_closed_at_held_out"]["label"],
                "mean_ratio_true": model["seam_closed_at_held_out"]["mean_ratio_true"],
                "mean_ratio_true_unflagged": model["seam_closed_at_held_out"]["mean_ratio_true_unflagged"],
                "mean_ratio_other_unflagged": model["seam_closed_at_held_out"]["mean_ratio_other_unflagged"],
                "criterion_ii": model["seam_closed_at_held_out"]["criterion_ii"],
                "seam_closed_rests_on_criterion_i_alone": model["seam_closed_at_held_out"]["seam_closed_rests_on_criterion_i_alone"],
                "prediction_breakdown_pooled_fractions": (model["prediction_breakdown"]["pooled"] or {}).get("fractions"),
                "prediction_breakdown_source": model["prediction_breakdown"]["source"],
                "mid_path_num_inferred": model["mid_path"]["num_inferred"], "mid_path_inferred": model["mid_path"]["inferred"],
            } for model in models],
            "secondary_mid_path": {
                "status": SECONDARY, "rule": "pre-registration 07 section 4.8, held-out LR seam edges only; 07's own edge, class and "
                                             "seed rules (ALL / MAJORITY / NONE; invalid or missing models count as not inferred)",
                "level": NOT_YET_RUN if all(model is None for model in models) else aggregate_over_seeds(
                    [bool(model is not None and model["valid"] and model["mid_path"]["inferred"]) for model in models]),
            },
        }
    return rows


def summarize_q_share(rule_m: dict, flags: dict, biased_share: str) -> dict:
    rows = {}
    for topology in CONTROL_BOARD_OF_TWISTED_BOARD:
        for level in SHARE_LEVELS:
            uniform = rule_m.get(cell_name(topology, UNIFORM_SHARE, level), {"cell_label": NOT_YET_RUN, "complete": False})
            biased = rule_m.get(cell_name(topology, biased_share, level), {"cell_label": NOT_YET_RUN, "complete": False})
            rows[f"{topology}__{hold_out_level_label(level)}"] = {
                "topology": topology, "hold_out_level": level,
                "uniform_cell_label": uniform["cell_label"], "seam_biased_cell_label": biased["cell_label"],
                "outcome": classify_seam_share_outcome(uniform["cell_label"], biased["cell_label"]),
                "complete": bool(uniform["complete"] and biased["complete"]),
                "control_flag": flags[topology]["flag"],
                "level_1_caveat": LEVEL_1_CAVEAT if level == 1 else None,
            }
    return {"status": PRIMARY, "rows": rows}


def _edge_record_lookup(model: dict) -> dict[tuple[int, int], dict]:
    return {tuple(record["edge"]): record for record in model["held_out_edges"]["left_right_seam"]}


def summarize_q_examples(cells: dict, rule_m: dict, flags: dict, shares: list[str], seeds: list[int], biased_share: str, config: dict) -> dict:
    rows, nested_edge_accuracy = {}, {}
    for topology in CONTROL_BOARD_OF_TWISTED_BOARD:
        for seam_share in shares:
            level_4_models = cells.get((topology, seam_share, FULL_LEVEL), [None] * len(seeds))
            level_4_cell = rule_m.get(cell_name(topology, seam_share, FULL_LEVEL), {"cell_label": NOT_YET_RUN, "complete": False})
            outcomes = {}
            for level in EXAMPLES_LEVELS:
                level_k_models = cells.get((topology, seam_share, level), [None] * len(seeds))
                level_k_cell = rule_m.get(cell_name(topology, seam_share, level), {"cell_label": NOT_YET_RUN, "complete": False})
                per_seed = []
                for seed, level_k_model, level_4_model in zip(seeds, level_k_models, level_4_models):
                    edges = _sorted_edges(designed_held_out_set(config, topology, seed, level)["held_out_left_right_seam_edges"])
                    flags_at_level_4 = None
                    if level_4_model is not None:
                        lookup = _edge_record_lookup(level_4_model)
                        missing = [edge for edge in edges if tuple(edge) not in lookup]
                        if missing:
                            raise ValueError(f"{topology} {seam_share} seed {seed}: edges {missing} held out at level {level} are not held "
                                             "out at level 4; the nesting is broken")
                        flags_at_level_4 = [bool(lookup[tuple(edge)][BOTH_DIRECTIONS_KEY]) for edge in edges]
                    status = classify_seam_examples_seed_status(
                        None if level_k_model is None else level_k_model["valid"],
                        None if level_k_model is None else _label_of_moves(level_k_model),
                        None if level_4_model is None else level_4_model["valid"],
                        flags_at_level_4)
                    per_seed.append({
                        "seed": seed, "status": status, "edges": edges,
                        "level_k_validity": None if level_k_model is None else level_k_model["validity"]["label"],
                        "level_k_model_label": None if level_k_model is None else _label_of_moves(level_k_model),
                        "level_4_validity": None if level_4_model is None else level_4_model["validity"]["label"],
                        "same_edges_inferred_at_level_4": flags_at_level_4,
                    })
                result = classify_seam_examples_outcome(level_k_cell["cell_label"], [entry["status"] for entry in per_seed])
                outcomes[level] = result["outcome"]
                rows[f"{topology}__{seam_share}__{hold_out_level_label(level)}"] = {
                    "topology": topology, "seam_share": seam_share, "hold_out_level": level,
                    "outcome": result["outcome"], "level_k_cell_label": level_k_cell["cell_label"],
                    "level_4_cell_label": level_4_cell["cell_label"],
                    "num_seeds_gained": result["num_seeds_gained"], "num_seeds_already": result["num_seeds_already"],
                    "complete": bool(level_k_cell["complete"] and level_4_cell["complete"]),
                    "control_flag": flags[topology]["flag"] if seam_share == biased_share else None,
                    "level_1_caveat": LEVEL_1_CAVEAT if level == 1 else None,
                    "per_seed": per_seed,
                }
            rows[f"{topology}__{seam_share}__{hold_out_level_label(2)}"]["non_monotone_with_level_1"] = \
                is_non_monotone_examples_pattern(outcomes[2], outcomes[1])
            # secondary: the accuracy of each nested edge, per direction, at every level where it is held out
            for seed_index, seed in enumerate(seeds):
                order = designed_held_out_set(config, topology, seed, FULL_LEVEL)["level_4_left_right_seam_edges_in_level_order"]
                table = []
                for position, edge in enumerate(order):
                    by_level = {}
                    for level in SHARE_LEVELS:
                        model = cells.get((topology, seam_share, level), [None] * len(seeds))[seed_index]
                        held_out_here = position < level
                        record = None if (model is None or not held_out_here) else _edge_record_lookup(model).get(tuple(sorted(map(int, edge))))
                        by_level[str(level)] = None if record is None else {
                            "directed_accuracies": record["directed_accuracies"], "inferred": record[BOTH_DIRECTIONS_KEY],
                            "validity": model["validity"]["label"]}
                    table.append({"edge": sorted(map(int, edge)), "position_in_level_order": position, "held_out_at_levels":
                                  [level for level in SHARE_LEVELS if position < level], "by_level": by_level})
                nested_edge_accuracy[f"{topology}__{seam_share}__seed{seed}"] = table
    return {"status": PRIMARY, "rows": rows, "secondary_nested_edge_accuracy": {"status": SECONDARY, "by_board_share_seed": nested_edge_accuracy}}


def summarize_q_shape(cells: dict, flags: dict, biased_share: str) -> dict:
    primary, descriptive = {}, {}
    for (topology, seam_share, level), models in cells.items():
        if topology not in CONTROL_BOARD_OF_TWISTED_BOARD:
            continue
        per_seed = [None if model is None else {
            "seed": model["seed"], "validity": model["validity"]["label"], "label": model["shape"]["label"],
            "part_i_passes": model["shape"]["part_i_passes"], "part_ii_passes": model["shape"]["part_ii_passes"],
            "mean_ratio_true_all_edges": model["shape"]["part_i"]["mean_ratio_true_all_edges"],
            "mean_ratio_true_unflagged_edges": model["shape"]["part_i"]["mean_ratio_true_unflagged_edges"],
            "mean_ratio_other_unflagged_edges": model["shape"]["part_i"]["mean_ratio_other_unflagged_edges"],
            "margin": model["shape"]["primary_site_margin"],
            "secondary_selected": model["shape"]["secondary_selected"]["selected"],
            "secondary_homology_matches_all_fields": (model["shape"]["secondary_persistent_homology"]["readout"] or {}).get("matches_all_fields"),
            "secondary_homology_by_field": (model["shape"]["secondary_persistent_homology"]["readout"] or {}).get("by_field"),
        } for model in models]
        name = cell_name(topology, seam_share, level)
        if level == SHAPE_LEVEL:
            primary[name] = {"topology": topology, "seam_share": seam_share, "hold_out_level": level,
                             **cell_label(models, lambda m: m["shape"]["label"]),
                             "control_flag": flags[topology]["flag"] if seam_share == biased_share else None, "per_seed": per_seed}
        else:
            descriptive[name] = {"topology": topology, "seam_share": seam_share, "hold_out_level": level, "per_seed": per_seed}
    return {"status": PRIMARY, "cells": primary,
            "stated_in_advance": "Part (i) is close to given on mobius (the walks-only models already score 1.21-1.45 on their trained "
                                 "edges), so SHAPE_HELD there rests mainly on part (ii).",
            "descriptive_parts_at_levels_4_2_1": {"status": DESCRIPTIVE, "cells": descriptive}}


def summarize_q_control(cells: dict, rule_m: dict, flags: dict, biased_share: str) -> dict:
    pairs = {}
    for twisted, entry in flags.items():
        control = entry["control_board"]
        uniform_name = cell_name(control, UNIFORM_SHARE, CONTROL_HOLD_OUT_LEVEL)
        biased_row = rule_m.get(entry["control_cell"])
        pairs[twisted] = {
            **entry,
            "complete": bool(biased_row and biased_row["complete"]),
            "flagged_cells": [] if entry["flag"] is None else sorted(
                cell_name(*key) for key in cells if key[0] == twisted and key[1] == biased_share),
            "reading": {None: "no flag", "BIAS_DISTORTS": "labels of the flagged cells are reported but not interpreted",
                        "CONTROL_UNDETERMINED": "the flagged cells are interpreted with that caveat",
                        NOT_YET_RUN: "the control cell has no run yet"}[entry["flag"]],
            "uniform_control_cell": uniform_name,
            "uniform_control_cell_label": rule_m.get(uniform_name, {"cell_label": NOT_YET_RUN})["cell_label"],
            "seam_closure_of_the_control": {
                "status": DESCRIPTIVE + ": reported, triggers no flag",
                "cell_label": None if biased_row is None else biased_row["secondary_seam_closed_at_held_out"]["cell_label"],
                "per_seed": None if biased_row is None else [
                    None if seed_row is None else {key: seed_row[key] for key in ("seed", "validity", "seam_closed_label", "mean_ratio_true", "criterion_ii")}
                    for seed_row in biased_row["per_seed"]]},
        }
    return {"status": PRIMARY, "pairs": pairs}


def summarize_side_effects_and_walk_statistics(cells: dict, seeds: list[int]) -> dict:
    """Descriptive: per cell and seed the side-effect quantities, and for a non-uniform cell the difference to the uniform
    cell of the same board and level; the recorded statistics of the training walks; mirror pairs."""
    keys = ("num_non_seam_held_out_edges_inferred", "own_board_rho", "training_distribution_validation_destination_accuracy")
    rows = {}
    for (topology, seam_share, level), models in cells.items():
        uniform_models = cells.get((topology, UNIFORM_SHARE, level), [None] * len(seeds))
        per_seed = []
        for model, uniform_model in zip(models, uniform_models):
            if model is None:
                per_seed.append(None)
                continue
            entry = {"seed": model["seed"], "validity": model["validity"]["label"],
                     "num_non_seam_held_out_edges": model["side_effects"]["num_non_seam_held_out_edges"],
                     **{key: model["side_effects"][key] for key in keys},
                     "training_walk_statistics": {key: model["training_walk_statistics"][key] for key in WALK_STATISTIC_KEYS},
                     "level_2_is_mirror_pair": model["level_2_is_mirror_pair"]["value"] if level == 2 else None}
            if seam_share != UNIFORM_SHARE:
                entry["uniform_cell_values"] = None if uniform_model is None else {key: uniform_model["side_effects"][key] for key in keys}
                entry["difference_to_uniform_cell"] = None if uniform_model is None else {
                    key: None if model["side_effects"][key] is None or uniform_model["side_effects"][key] is None
                    else model["side_effects"][key] - uniform_model["side_effects"][key] for key in keys}
            per_seed.append(entry)
        rows[cell_name(topology, seam_share, level)] = {"topology": topology, "seam_share": seam_share, "hold_out_level": level, "per_seed": per_seed}
    return {"status": DESCRIPTIVE, "non_seam_edge_rule": "both directed accuracies >= 0.5 (this experiment's edge rule)", "cells": rows}


def provenance_problems(new_models: dict, reused_models: dict, smoke_test: bool) -> list[str]:
    present = [model for model in new_models.values() if model is not None]
    problems = []
    if len(present) < len(new_models):
        problems.append(f"{len(new_models) - len(present)} of {len(new_models)} runs missing")
    if any(model is None for model in reused_models.values()):
        problems.append(f"{sum(model is None for model in reused_models.values())} of {len(reused_models)} reused walks-only models missing")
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

def _flag_text(flag) -> str:
    return "–" if flag is None else f"**{flag}**"


def _fractions_text(fractions) -> str:
    if fractions is None:
        return "not saved"
    return "/".join(f"{fractions[name]:.2f}" for name in PREDICTION_CATEGORIES)


def write_outcome_table(path: Path, summary: dict) -> None:
    lines = [f"# {summary['experiment_name']}: pre-registered outcomes (pre-registration 15, final checkpoint)", ""]
    if summary["smoke_test"]:
        lines += ["**SMOKE TEST: a pipeline check, not a result.**", ""]
    lines += [
        f"- Runs present: {summary['num_runs_present']} of {summary['num_runs_expected']}",
        f"- Reused walks-only (pre-registration 07) models found: {summary['num_reused_walks_only_models_present']} of "
        f"{summary['num_reused_walks_only_models_expected']} (cells: {', '.join(summary['reused_walks_only_cells'])}); each one's "
        "held-out set was checked against the design",
        f"- Provenance problems: {summary['provenance']['problems'] or 'none'}",
        "- A cell is one (board, seam share, hold-out level) with 3 seeds. NOT_YET_RUN = no run of the cell is present. A cell with "
        "missing runs is aggregated by R0 with the missing seeds carrying no label, and is marked incomplete.",
        "- Edge INFERRED: both directed accuracies >= 0.5. Model INFERRED: more than half of its held-out LR seam edges INFERRED.", ""]

    validity = summary["validity"]
    lines += [f"## V. Validity ({validity['status']})", "", f"Label counts: {validity['label_counts'] or 'no run present'}",
              f"WALK_INVALID models (descriptive): {', '.join(validity['walk_invalid_models']['run_names']) or 'none'}", ""]

    control = summary["q_control"]
    lines += [f"## Q-control ({control['status']})", "",
              "| twisted board | control cell | control cell label (rule M) | complete | flag on the board's biased cells | reading | "
              "uniform control (walks-only) | control seam closure (descriptive, no flag) |", "|---|---|---|---|---|---|---|---|"]
    for twisted, pair in control["pairs"].items():
        lines.append(f"| {twisted} | {pair['control_cell']} | **{pair['control_cell_label']}** | {_show(pair['complete'])} | "
                     f"{_flag_text(pair['flag'])} | {pair['reading']} | {pair['uniform_control_cell_label']} | "
                     f"{_show(pair['seam_closure_of_the_control']['cell_label'])} |")

    lines += ["", f"## M. LR_SEAM_MOVES_INFERRED per cell ({PRIMARY}); S. SEAM_CLOSED_AT_HELD_OUT ({SECONDARY})", "",
              "Per seed: validity, label, INFERRED edges / held-out LR seam edges, lowest directed accuracy; then secondary: the label "
              "under pre-registration 07's mean edge rule, seam closure with the mean ratio_true, the mid-path INFERRED edges (07's edge "
              "rule), and the prediction breakdown pooled over the model's held-out LR seam directed edges as fractions "
              "true / same-row partner / another held-out LR partner / anything else.", "",
              "| cell | cell label | complete | control flag | per seed | mean-rule cell label (secondary) | seam-closure cell label (secondary) | "
              "mid-path level (secondary) |", "|---|---|---|---|---|---|---|---|"]
    for name, row in summary["rule_m"].items():
        lines.append(
            f"| {name} | **{row['cell_label']}** | {_show(row['complete'])} | {_flag_text(row['control_flag'])} | "
            + _per_seed(row.get("per_seed", []), lambda e: (
                f"s{e['seed']} {e['validity']}, {e['label']}, {e['num_inferred']}/{e['num_held_out_left_right_seam_edges']}, "
                f"{_show(e['lowest_directed_accuracy'])}; mean rule {e['label_mean_edge_rule']}; {e['seam_closed_label']} "
                f"({_show(e['mean_ratio_true'])}); mid-path {e['mid_path_num_inferred']}/{e['num_held_out_left_right_seam_edges']}; "
                f"predictions {_fractions_text(e['prediction_breakdown_pooled_fractions'])}"
                + (f" ({RECOMPUTED_FROM_CHECKPOINT})" if e["prediction_breakdown_source"] == RECOMPUTED_FROM_CHECKPOINT else "")))
            + f" | {row['secondary_mean_edge_rule']['cell_label']} | {row['secondary_seam_closed_at_held_out']['cell_label']} | "
              f"{row['secondary_mid_path']['level']} |")
    lines += ["", f"Level-1 caveat: {LEVEL_1_CAVEAT}"]

    share = summary["q_share"]
    lines += ["", f"## Q-share ({share['status']})", "",
              "| board, level | uniform cell | seam-biased cell | outcome | complete | control flag |", "|---|---|---|---|---|---|"]
    for name, row in share["rows"].items():
        lines.append(f"| {name} | {row['uniform_cell_label']} | {row['seam_biased_cell_label']} | **{row['outcome']}** | "
                     f"{_show(row['complete'])} | {_flag_text(row['control_flag'])} |")

    examples = summary["q_examples"]
    lines += ["", f"## Q-examples ({examples['status']}; edge-matched against level 4, per seed)", "",
              "Per seed: GAINED / ALREADY / – (counts on neither side), with the level-k model's label and how many of the same edges are "
              "INFERRED in that seed's level-4 model.", "",
              "| board, share, level k | outcome | level-k cell | level-4 cell | seeds GAINED | seeds ALREADY | per seed | complete | "
              "control flag | note |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, row in examples["rows"].items():
        notes = []
        if row.get("non_monotone_with_level_1"):
            notes.append("NON-MONOTONE: level 2 EXAMPLES_MATTER, level 1 NO_EFFECT")
        if row["hold_out_level"] == 1:
            notes.append("level-1 caveat applies (elimination)")
        lines.append(
            f"| {name} | **{row['outcome']}** | {row['level_k_cell_label']} | {row['level_4_cell_label']} | {row['num_seeds_gained']} | "
            f"{row['num_seeds_already']} | " + "; ".join(
                f"s{e['seed']} {e['status'] or '–'} ({e['level_k_validity'] or 'not run'} {e['level_k_model_label'] or '–'}; level 4 "
                + ("not run" if e["level_4_validity"] is None else
                   f"{e['level_4_validity']} {sum(e['same_edges_inferred_at_level_4'])}/{len(e['same_edges_inferred_at_level_4'])}") + ")"
                for e in row["per_seed"])
            + f" | {_show(row['complete'])} | {_flag_text(row['control_flag'])} | {'; '.join(notes) or '–'} |")
    lines += ["", f"Accuracy of each nested edge at every level ({SECONDARY}): experiment_summary.json, "
                  "q_examples.secondary_nested_edge_accuracy."]

    shape = summary["q_shape"]
    lines += ["", f"## Q-shape, level 0 ({shape['status']})", "", shape["stated_in_advance"], "",
              "Per seed: validity, label, part (i) [mean ratio_true over all 8 edges; unflagged true vs other], part (ii) [margin]; then "
              "secondary: SELECTED, persistent homology matches in every field.", "",
              "| cell | cell label | complete | control flag | per seed |", "|---|---|---|---|---|"]

    def render_shape(entry: dict) -> str:
        return (f"s{entry['seed']} {entry['validity']}, {entry['label'] or 'no label'}, (i) {_show(entry['part_i_passes'])} "
                f"[{_show(entry['mean_ratio_true_all_edges'])}; {_show(entry['mean_ratio_true_unflagged_edges'])} vs "
                f"{_show(entry['mean_ratio_other_unflagged_edges'])}], (ii) {_show(entry['part_ii_passes'])} [{_show(entry['margin'])}]; "
                f"SELECTED {_show(entry['secondary_selected'])}, homology {_show(entry['secondary_homology_matches_all_fields'])}")

    for name, cell in shape["cells"].items():
        lines.append(f"| {name} | **{cell['cell_label']}** | {_show(cell['complete'])} | {_flag_text(cell['control_flag'])} | "
                     f"{_per_seed(cell.get('per_seed', []), render_shape)} |")
    lines += ["", f"### The two parts at levels 4, 2, 1 ({DESCRIPTIVE}; no label)", "", "| cell | per seed |", "|---|---|"]
    for name, cell in shape["descriptive_parts_at_levels_4_2_1"]["cells"].items():
        lines.append(f"| {name} | {_per_seed(cell['per_seed'], render_shape)} |")

    side = summary["side_effects_and_walk_statistics"]
    lines += ["", f"## Side effects and training-walk statistics ({side['status']})", "",
              "Per seed: non-seam held-out edges INFERRED, own-board rho, accuracy on the training-distribution validation set "
              "(difference to the uniform cell of the same board and level in brackets); then the realised LR-seam share, the share of "
              "crossings that reverse the previous move, the edge-column visit share; for a level-2 cell whether its set is a mirror pair.",
              "", "| cell | per seed |", "|---|---|"]

    def render_side(entry: dict) -> str:
        difference = entry.get("difference_to_uniform_cell") or {}
        walks = entry["training_walk_statistics"]

        def with_difference(key: str) -> str:
            return _show(entry[key]) + (f" [{_show(difference[key])}]" if difference.get(key) is not None else "")
        mirror = "" if entry["level_2_is_mirror_pair"] is None else f"; mirror pair {_show(entry['level_2_is_mirror_pair'])}"
        return (f"s{entry['seed']} {with_difference('num_non_seam_held_out_edges_inferred')}/{entry['num_non_seam_held_out_edges']}, "
                f"rho {with_difference('own_board_rho')}, {with_difference('training_distribution_validation_destination_accuracy')}; share "
                f"{_show(walks['realised_left_right_seam_share'])}, reversing {_show(walks['reversal_share_of_left_right_seam_crossings'])}, "
                f"edge columns {_show(walks['edge_column_visit_share'])}{mirror}")

    for name, cell in side["cells"].items():
        lines.append(f"| {name} | {_per_seed(cell['per_seed'], render_side)} |")

    lines += ["", "## Missing runs", "", ", ".join(summary["missing_runs"]) or "none", "",
              "Everything not listed in pre-registration 15, section 4 is exploratory and must be labelled so.", ""]
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- main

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
    base_experiment = config["seam_exposure"]["base_experiment"]
    if args.smoke_test:
        analysis.update(num_node_permutations=SMOKE_TEST_NUM_RESAMPLES, num_node_bootstrap_resamples=SMOKE_TEST_NUM_RESAMPLES)
        experiment_name += "" if SMOKE_TEST_SUFFIX in experiment_name else SMOKE_TEST_SUFFIX
        base_experiment += "" if SMOKE_TEST_SUFFIX in base_experiment else SMOKE_TEST_SUFFIX
    experiment_directory = args.results_root / experiment_name
    base_experiment_directory = args.results_root / base_experiment
    runs = list_seam_exposure_runs(config)
    if args.timing_only:
        print_timing_only(experiment_directory, runs)
        return

    shares = [str(name) for name in config["seam_exposure"]["seam_share_conditions"]]
    biased_shares = [name for name in shares if name != UNIFORM_SHARE]
    if UNIFORM_SHARE not in shares or len(biased_shares) != 1:
        raise ValueError(f"The rules need the 'uniform' share and exactly one biased share (config has {shares}).")
    biased_share = biased_shares[0]
    seeds = [int(seed) for seed in config["data"]["seeds"]]
    output_directory = experiment_directory / "preregistered_summary"
    (output_directory / "per_model").mkdir(parents=True, exist_ok=True)

    # every model of the design: the runs of this experiment and the reused walks-only runs, read by the same function
    cell_runs = [{**run, "reused": False, "source_experiment": experiment_name, "source_run_name": run["run_name"],
                  "directory": experiment_directory / run["run_name"]} for run in runs]
    cell_runs += [{**run, "reused": True, "source_experiment": base_experiment, "source_run_name": run["run_name"],
                   "run_name": seam_exposure_run_name(run["topology"], run["seam_share"], run["hold_out_level"], run["seed"]),
                   "directory": base_experiment_directory / run["run_name"], "experiment_directory": experiment_directory}
                  for run in list_reused_walks_only_runs(config)]
    if len({run["run_name"] for run in cell_runs}) != len(cell_runs):
        raise ValueError("A cell of the design is both a run of this experiment and a reused walks-only run.")
    models: dict[str, dict | None] = {}
    num_checked_against_base_summary = 0
    for cell_run in cell_runs:
        name = cell_run["run_name"]
        if not (cell_run["directory"] / "run_summary.json").exists():
            models[name] = None
            print(f"[summary] missing{' (reused walks-only run)' if cell_run['reused'] else ''}: {cell_run['directory']}", flush=True)
            continue
        models[name] = summarize_seam_exposure_model(cell_run["directory"], cell_run, config, analysis, args.smoke_test)
        if cell_run["reused"]:
            num_checked_against_base_summary += check_reused_model_against_its_own_summary(models[name], base_experiment_directory)
        model_path = output_directory / "per_model" / f"{name}.json"
        model_path.write_text(json.dumps(models[name], indent=1, default=json_default))
        print(f"[summary] {name} -> {model_path}", flush=True)

    cells: dict[tuple, list] = {}
    for cell_run in cell_runs:
        key = (cell_run["topology"], cell_run["seam_share"], cell_run["hold_out_level"])
        cells.setdefault(key, [None] * len(seeds))[seeds.index(cell_run["seed"])] = models[cell_run["run_name"]]
    # the uniform and the biased cell of a (board, level, seed) must test the same held-out edges
    for (topology, seam_share, level), cell_models in cells.items():
        for model, uniform_model in zip(cell_models, cells.get((topology, UNIFORM_SHARE, level), [None] * len(seeds))):
            if model is not None and uniform_model is not None and model["held_out_undirected_edges"] != uniform_model["held_out_undirected_edges"]:
                raise ValueError(f"{model['run_name']}: held-out edges differ from the uniform cell's; the pairing is broken")

    new_models = {run["run_name"]: models[run["run_name"]] for run in cell_runs if not run["reused"]}
    reused_models = {run["run_name"]: models[run["run_name"]] for run in cell_runs if run["reused"]}
    missing = [name for name, model in new_models.items() if model is None]
    problems = provenance_problems(new_models, reused_models, args.smoke_test)
    flags = control_flags(cells, biased_share)
    rule_m = summarize_rule_m_and_s(cells, flags, biased_share)
    summary = {
        "experiment_name": experiment_name,
        "config_path": str(args.config),
        "preregistration": "docs/preregistration/15_board_seam_exposure_share_and_hold_out.md (section 4; Q-examples and the "
                           "prediction breakdown as in Revision 2)",
        "smoke_test": bool(args.smoke_test),
        "analysis": analysis,
        "primary_site": config["geometry"]["primary_site"],
        "seam_shares": shares,
        "num_runs_expected": len(new_models),
        "num_runs_present": len(new_models) - len(missing),
        "missing_runs": missing,
        "base_experiment": base_experiment,
        "reused_walks_only_cells": sorted({cell_name(run["topology"], run["seam_share"], run["hold_out_level"]) for run in cell_runs if run["reused"]}),
        "num_reused_walks_only_models_expected": len(reused_models),
        "num_reused_walks_only_models_present": sum(model is not None for model in reused_models.values()),
        "missing_reused_walks_only_models": [name for name, model in reused_models.items() if model is None],
        "num_reused_models_checked_against_the_base_experiment_summary": num_checked_against_base_summary,
        "reused_walks_only_models_provenance": {name: model["provenance"] for name, model in reused_models.items() if model is not None},
        "provenance": {"ok": not problems, "problems": problems},
        "validity": summarize_validity(cells),
        "q_control": summarize_q_control(cells, rule_m, flags, biased_share),
        "rule_m": rule_m,
        "q_share": summarize_q_share(rule_m, flags, biased_share),
        "q_examples": summarize_q_examples(cells, rule_m, flags, shares, seeds, biased_share, config),
        "q_shape": summarize_q_shape(cells, flags, biased_share),
        "side_effects_and_walk_statistics": summarize_side_effects_and_walk_statistics(cells, seeds),
    }
    summary_path = output_directory / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1, default=json_default))
    table_path = output_directory / "outcome_table.md"
    write_outcome_table(table_path, summary)
    note = " (SMOKE TEST: not a result)" if args.smoke_test else ""
    print(f"[summary] {summary['num_runs_present']} of {summary['num_runs_expected']} runs present; "
          f"{summary['num_reused_walks_only_models_present']} of {summary['num_reused_walks_only_models_expected']} reused walks-only models found")
    print(f"[summary] wrote {summary_path} and {table_path}{note}")
    if args.print_outcomes:
        print(table_path.read_text())


if __name__ == "__main__":
    main()
