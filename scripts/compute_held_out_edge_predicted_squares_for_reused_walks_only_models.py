"""Predicted-square counts on the held-out-edge test walks of the REUSED walks-only (pre-registration 07) models of the
seam exposure experiment (pre-registration 15, section 4, rule M item 6: the prediction breakdown; secondary).

The runs of pre-registration 15 save, per held-out directed edge, which square the model predicts on that edge's
final-move test walks (``held_out_edge_predicted_square_counts_by_directed_edge`` in evaluation_records.jsonl). The
pre-registration 07 runs that pre-registration 15 reuses as cells ((mobius, uniform, level 4) and the uniform cylinder
and torus controls; config: seam_exposure.reused_walks_only_cells) saved only the accuracies. This script recomputes
the counts for those models from their saved final checkpoint:

  1. it rebuilds the model's datasets with the pipeline's own code (build_board_walk_datasets, the run's own resolved
     data settings and seed streams, as the cell of the seam exposure design that the model is), and checks that the
     held-out edges and the square labels equal the ones saved in the run's dataset_metadata.json;
  2. it loads checkpoints/step_<final step>.pt and runs the SAME evaluation function the new runs use
     (src/training/train_board_walk_transformer.py), on CPU;
  3. it ASSERTS that the recomputed accuracy of every held-out directed edge (final-move and mid-path test) equals the
     accuracy saved in the run's own evaluation record, and that the true-square share of every histogram equals that
     accuracy. Any difference stops the script with an error and nothing is written for that model.

Nothing under results/<base experiment>/ is modified. Writes, per model,
  results/<experiment_name>/reused_walks_only_models/<topology>_seed<k>/held_out_edge_predicted_square_counts_step_<step>.json
with the counts in exactly the format of the new runs' evaluation records, the recomputed accuracies, and provenance
(checkpoint path and SHA-256, code commit, device). scripts/summarize_board_seam_exposure_experiment.py reads that file
for a reused model's prediction breakdown and marks it as recomputed from the saved checkpoint.

It prints only paths and the number of directed edges checked, never a result value.

Usage:
  .venv/bin/python scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py \
      --config configs/board_seam_exposure_8x8.yaml
  ... --smoke-test   the *_SMOKE_TEST runs of both experiments (pipeline check only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_board_walk_experiment import read_git_state  # noqa: E402
from scripts.summarize_board_walk_experiment import SMOKE_TEST_SUFFIX, read_jsonl  # noqa: E402
from src.data.board_seam_exposure_walks import SeamExposureCondition  # noqa: E402
from src.training.train_board_walk_transformer import (  # noqa: E402
    build_board_walk_datasets,
    checkpoint_path_for_step,
    evaluate_board_walk_model,
    evaluate_sparse_observation_board_walk_model,
    load_board_walk_checkpoint,
)
from src.utils.board_seam_exposure_run_grid import list_reused_walks_only_runs  # noqa: E402

REUSED_MODELS_FOLDER = "reused_walks_only_models"
PREDICTION_HISTOGRAM_KEY = "held_out_edge_predicted_square_counts_by_directed_edge"
ACCURACY_KEYS = ("held_out_edge_accuracy_by_directed_edge", "held_out_mid_path_edge_accuracy_by_directed_edge")
ACCURACY_TOLERANCE = 1e-12  # both sides are (number correct) / (number of walks)


def predicted_square_counts_path(experiment_directory: Path, source_run_name: str, step: int) -> Path:
    """Where the recomputed counts of one reused model are written (and where the summariser looks for them)."""
    return experiment_directory / REUSED_MODELS_FOLDER / source_run_name / f"held_out_edge_predicted_square_counts_step_{step:06d}.json"


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rebuild_datasets_of_reused_run(run_summary: dict, saved_metadata: dict, reused_run: dict, run_directory: Path):
    """The datasets of the reused run, rebuilt as the cell of the seam exposure design that it is.

    The data settings are the run's own (run_summary["resolved_config"]["data"]). The held-out edges and the square
    labels must equal the saved dataset_metadata.json; otherwise the rebuilt test walks are not the run's.
    """
    data = run_summary["resolved_config"]["data"]
    topology, seed = reused_run["topology"], int(reused_run["seed"])
    for key, expected in (("topology", topology), ("seed", seed)):
        if saved_metadata[key] != expected:
            raise ValueError(f"{run_directory}: dataset_metadata {key} = {saved_metadata[key]!r}, expected {expected!r}")
    sequence_format_options = {}
    if data.get("sequence_format", "dense") != "dense":
        sequence_format_options = dict(
            sequence_format=data["sequence_format"],
            observation_probability=float(data["observation_probability"]),
            mid_path_num_moves_after_held_out_move=int(data.get("mid_path_num_moves_after_held_out_move", 1)),
        )
    datasets = build_board_walk_datasets(
        topology=topology,
        board_size=int(data["board_size"]),
        num_train_walks=int(data["num_train_walks"]),
        walk_length_in_moves=int(data["walk_length_in_moves"]),
        num_held_out_edges=int(data["num_held_out_edges"]),
        num_test_walks_per_held_out_directed_edge=int(data["num_test_walks_per_held_out_directed_edge"]),
        num_validation_walks=int(data["num_validation_walks"]),
        seed=seed,
        seam_edge_fraction=float(data["seam_edge_fraction"]),
        seam_exposure=SeamExposureCondition(
            seam_share_condition=reused_run["seam_share"], left_right_seam_crossing_weight=None,
            hold_out_level=reused_run["hold_out_level"], base_experiment=reused_run["experiment_name"]),
        **sequence_format_options,
    )

    def edges(values) -> list[list[int]]:
        return sorted(sorted((int(edge[0]), int(edge[1]))) for edge in values)

    if edges(datasets.metadata["held_out_undirected_edges"]) != edges(saved_metadata["held_out_undirected_edges"]):
        raise ValueError(f"{run_directory}: the rebuilt held-out edges differ from the saved dataset_metadata.json")
    if [int(label) for label in datasets.square_labels] != [int(label) for label in saved_metadata["square_labels"]]:
        raise ValueError(f"{run_directory}: the rebuilt square labels differ from the saved dataset_metadata.json")
    for key in ("test_walk_seed", "num_test_walks_per_held_out_directed_edge"):
        if key in saved_metadata and datasets.metadata.get(key) != saved_metadata[key]:
            raise ValueError(f"{run_directory}: rebuilt {key} = {datasets.metadata.get(key)!r}, saved {saved_metadata[key]!r}")
    return datasets


def assert_recomputed_accuracies_equal_the_saved_record(recomputed: dict, saved: dict, run_directory: Path) -> int:
    """Every held-out directed edge: recomputed accuracy == the run's own evaluation record, and the true-square share of
    its histogram == that accuracy. Returns the number of (test, directed edge) accuracies compared."""
    num_compared = 0
    for key in ACCURACY_KEYS:
        if key not in saved:
            continue
        if set(recomputed.get(key, {})) != set(saved[key]):
            raise AssertionError(f"{run_directory}: {key}: the recomputed directed edges differ from the saved ones")
        for edge, saved_accuracy in saved[key].items():
            if abs(float(recomputed[key][edge]) - float(saved_accuracy)) > ACCURACY_TOLERANCE:
                raise AssertionError(f"{run_directory}: {key}[{edge}] recomputed from the checkpoint ({recomputed[key][edge]}) "
                                     f"!= saved evaluation record ({saved_accuracy})")
            num_compared += 1
    histograms, accuracies = recomputed[PREDICTION_HISTOGRAM_KEY], saved[ACCURACY_KEYS[0]]
    if set(histograms) != set(accuracies):
        raise AssertionError(f"{run_directory}: the histograms' directed edges differ from the saved ones")
    for edge, counts in histograms.items():
        destination = edge.split("->")[1]
        share = counts.get(destination, 0) / sum(counts.values())
        if abs(share - float(accuracies[edge])) > ACCURACY_TOLERANCE:
            raise AssertionError(f"{run_directory}: true-square share of the histogram of {edge} ({share}) != saved accuracy ({accuracies[edge]})")
    return num_compared


def compute_predicted_square_counts_of_reused_run(run_directory: Path, reused_run: dict, smoke_test: bool, git_state: dict) -> dict:
    """The content of the output file for one reused run (see the module docstring); raises if any check fails."""
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    if bool(run_summary.get("smoke_test")) != smoke_test:
        raise ValueError(f"{run_directory}: smoke-test and registered outputs are never mixed")
    saved_metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    final_step = int(run_summary["checkpoint_steps"][-1])
    saved_record = next(record for record in read_jsonl(run_directory / "evaluation_records.jsonl") if int(record["step"]) == final_step)
    datasets = rebuild_datasets_of_reused_run(run_summary, saved_metadata, reused_run, run_directory)
    checkpoint_path = checkpoint_path_for_step(run_directory / "checkpoints", final_step)
    model, checkpoint_step = load_board_walk_checkpoint(checkpoint_path, device="cpu")
    if checkpoint_step != final_step:
        raise ValueError(f"{checkpoint_path}: holds step {checkpoint_step}, expected {final_step}")
    evaluate = evaluate_board_walk_model if datasets.sequence_format == "dense" else evaluate_sparse_observation_board_walk_model
    recomputed = evaluate(model, datasets)
    if PREDICTION_HISTOGRAM_KEY not in recomputed:
        raise ValueError(f"{run_directory}: the evaluation function returned no {PREDICTION_HISTOGRAM_KEY}")
    num_compared = assert_recomputed_accuracies_equal_the_saved_record(recomputed, saved_record, run_directory)
    saved_validation = float(saved_record["validation_destination_accuracy"])
    return {
        "what": "predicted-square counts on the held-out-edge final-move test walks, recomputed from the saved checkpoint "
                "(pre-registration 15, section 4, rule M item 6; secondary)",
        "recomputed_from_saved_checkpoint": True,
        "topology": reused_run["topology"], "seed": int(reused_run["seed"]),
        "seam_share": reused_run["seam_share"], "hold_out_level": reused_run["hold_out_level"],
        "source_experiment": reused_run["experiment_name"], "source_run_name": reused_run["run_name"],
        "source_run_directory": str(run_directory),
        "step": final_step,
        PREDICTION_HISTOGRAM_KEY: recomputed[PREDICTION_HISTOGRAM_KEY],
        "recomputed_held_out_edge_accuracy_by_directed_edge": recomputed[ACCURACY_KEYS[0]],
        "equality_check": {
            "passed": True,
            "statement": "every recomputed per-directed-edge accuracy equals the accuracy saved in the run's own evaluation record "
                         f"(|difference| <= {ACCURACY_TOLERANCE}), and every histogram's true-square share equals it",
            "accuracy_keys_compared": [key for key in ACCURACY_KEYS if key in saved_record],
            "num_accuracies_compared": num_compared,
            "num_held_out_directed_edges": len(recomputed[PREDICTION_HISTOGRAM_KEY]),
            # reported, not asserted: CPU against the run's device can differ in the last bits
            "recomputed_minus_saved_validation_destination_accuracy": float(recomputed["validation_destination_accuracy"]) - saved_validation,
        },
        "provenance": {
            "checkpoint_path": str(checkpoint_path), "checkpoint_sha256": sha256_of_file(checkpoint_path),
            "source_run_git_commit": run_summary.get("git_commit"), "source_run_device": run_summary.get("device"),
            "code_git_commit": git_state["git_commit"], "code_git_dirty": git_state["git_dirty"],
            "device": "cpu", "torch_version": torch.__version__, "numpy_version": np.__version__,
            "script": "scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py",
            "evaluation_function": f"src.training.train_board_walk_transformer.{evaluate.__name__}",
        },
    }


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the seam exposure config (configs/board_seam_exposure_8x8.yaml)")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--smoke-test", action="store_true", help=f"use the *{SMOKE_TEST_SUFFIX} runs of both experiments")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    experiment_name, base_experiment = config["experiment_name"], config["seam_exposure"]["base_experiment"]
    if args.smoke_test:
        experiment_name += "" if SMOKE_TEST_SUFFIX in experiment_name else SMOKE_TEST_SUFFIX
        base_experiment += "" if SMOKE_TEST_SUFFIX in base_experiment else SMOKE_TEST_SUFFIX
    experiment_directory, base_directory = args.results_root / experiment_name, args.results_root / base_experiment
    if experiment_directory.resolve() == base_directory.resolve():
        sys.exit("The output experiment is the base experiment; nothing may be written into the reused runs' results.")
    git_state = read_git_state(REPO_ROOT)
    written, num_missing = [], 0
    for reused_run in list_reused_walks_only_runs(config):
        run_directory = base_directory / reused_run["run_name"]
        if not (run_directory / "run_summary.json").exists():
            num_missing += 1
            print(f"[predicted-squares] missing: {run_directory}", flush=True)
            continue
        result = compute_predicted_square_counts_of_reused_run(run_directory, {**reused_run, "experiment_name": base_experiment},
                                                               args.smoke_test, git_state)
        path = predicted_square_counts_path(experiment_directory, reused_run["run_name"], result["step"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        written.append(path)
        print(f"[predicted-squares] {reused_run['run_name']}: {result['equality_check']['num_accuracies_compared']} saved accuracies "
              f"reproduced exactly -> {path}", flush=True)
    print(f"[predicted-squares] wrote {len(written)} files; {num_missing} reused runs missing")
    return written


if __name__ == "__main__":
    main()
