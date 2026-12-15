"""Tests of scripts/compute_held_out_edge_predicted_squares_for_reused_walks_only_models.py on a real tiny model.

A pre-registration 07 smoke run (cylinder, written by the run script: a few training steps on CPU, with checkpoints)
stands in for a reused walks-only model. The script must rebuild that run's own test walks, reproduce every saved
per-directed-edge accuracy from the final checkpoint, write the predicted-square counts in the format of the new runs'
evaluation records, leave the run's own results untouched, and fail loudly when a saved accuracy is not reproduced.
No registered model is involved, so nothing here is a result.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
import yaml

import scripts.compute_held_out_edge_predicted_squares_for_reused_walks_only_models as compute_script
import scripts.summarize_board_seam_exposure_experiment as summariser

REPO_ROOT = Path(__file__).resolve().parents[1]
SEAM_EXPOSURE_CONFIG_PATH = REPO_ROOT / "configs" / "board_seam_exposure_8x8.yaml"
WALKS_ONLY_CONFIG_PATH = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"
BASE_SMOKE, EXPERIMENT_SMOKE = "board_map_forcing_8x8_SMOKE_TEST", "board_seam_exposure_8x8_SMOKE_TEST"
HISTOGRAM_KEY = "held_out_edge_predicted_square_counts_by_directed_edge"


def file_hashes(directory: Path) -> dict[str, str]:
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(directory.rglob("*")) if path.is_file()}


def write_config_with_one_reused_cell(directory: Path) -> Path:
    """The seam exposure config with the cylinder control as its only reused cell and seed 0 only (the smoke run)."""
    config = yaml.safe_load(SEAM_EXPOSURE_CONFIG_PATH.read_text())
    config["seam_exposure"]["reused_walks_only_cells"] = [{"topology": "cylinder", "seam_share": "uniform", "hold_out_level": "control"}]
    config["data"]["seeds"] = [0]
    path = directory / "seam_exposure_config.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def walks_only_smoke_run(tmp_path_factory):
    """results root with one pre-registration 07 smoke run (cylinder seed 0) written by the run script."""
    root = tmp_path_factory.mktemp("results")
    spec = importlib.util.spec_from_file_location("run_board_walk_experiment", REPO_ROOT / "scripts" / "run_board_walk_experiment.py")
    run_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_script)
    run_script.main(["--config", str(WALKS_ONLY_CONFIG_PATH), "--smoke-test", "--topology", "cylinder", "--results-root", str(root),
                     "--skip-geometry"])
    run_directory = root / BASE_SMOKE / "cylinder_seed0"
    records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines()]
    assert HISTOGRAM_KEY not in records[-1]  # a walks-only run saves the accuracies only
    return root, write_config_with_one_reused_cell(root), run_directory, records[-1]


def test_counts_are_recomputed_in_the_new_runs_format_and_reproduce_every_saved_accuracy(walks_only_smoke_run):
    root, config_path, run_directory, saved_record = walks_only_smoke_run
    before = file_hashes(root / BASE_SMOKE)
    written = compute_script.main(["--config", str(config_path), "--results-root", str(root), "--smoke-test"])
    final_step = saved_record["step"]
    expected_path = root / EXPERIMENT_SMOKE / "reused_walks_only_models" / "cylinder_seed0" / f"held_out_edge_predicted_square_counts_step_{final_step:06d}.json"
    assert written == [expected_path] and expected_path.exists()
    assert file_hashes(root / BASE_SMOKE) == before  # nothing under the walks-only results is modified or added

    result = json.loads(expected_path.read_text())
    saved_accuracy = saved_record["held_out_edge_accuracy_by_directed_edge"]
    counts = result[HISTOGRAM_KEY]
    assert set(counts) == set(saved_accuracy) and result["recomputed_held_out_edge_accuracy_by_directed_edge"] == saved_accuracy
    walks_per_edge = json.loads((run_directory / "dataset_metadata.json").read_text())["num_test_walks_per_held_out_directed_edge"]
    for edge, histogram in counts.items():  # {"<node index>": count} per "u->v", as the new runs save it
        assert all(key == "not_a_square" or 0 <= int(key) < 64 for key in histogram) and all(isinstance(value, int) for value in histogram.values())
        assert sum(histogram.values()) == walks_per_edge
        assert histogram.get(edge.split("->")[1], 0) / walks_per_edge == saved_accuracy[edge]
    check = result["equality_check"]
    assert check["passed"] is True and check["num_held_out_directed_edges"] == len(saved_accuracy)
    assert check["accuracy_keys_compared"] == ["held_out_edge_accuracy_by_directed_edge", "held_out_mid_path_edge_accuracy_by_directed_edge"]
    assert check["num_accuracies_compared"] == 2 * len(saved_accuracy)
    provenance = result["provenance"]
    checkpoint = run_directory / "checkpoints" / f"step_{final_step:06d}.pt"
    assert provenance["checkpoint_path"] == str(checkpoint) and provenance["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert provenance["device"] == "cpu" and len(provenance["code_git_commit"]) == 40 and "evaluate_sparse_observation_board_walk_model" in provenance["evaluation_function"]
    assert (result["topology"], result["seed"], result["source_run_name"], result["step"]) == ("cylinder", 0, "cylinder_seed0", final_step)
    assert (result["seam_share"], result["hold_out_level"], result["recomputed_from_saved_checkpoint"]) == ("uniform", "control", True)


def test_the_summariser_finds_and_accepts_the_file_the_script_writes(walks_only_smoke_run):
    root, config_path, run_directory, saved_record = walks_only_smoke_run
    compute_script.main(["--config", str(config_path), "--results-root", str(root), "--smoke-test"])
    final_step = saved_record["step"]
    path = summariser.predicted_square_counts_path(root / EXPERIMENT_SMOKE, "cylinder_seed0", final_step)
    assert path == compute_script.predicted_square_counts_path(root / EXPERIMENT_SMOKE, "cylinder_seed0", final_step)
    assert summariser.REUSED_MODELS_FOLDER == compute_script.REUSED_MODELS_FOLDER and summariser.PREDICTION_HISTOGRAM_KEY == compute_script.PREDICTION_HISTOGRAM_KEY
    cell_run = {"topology": "cylinder", "seed": 0, "source_run_name": "cylinder_seed0"}
    recomputed = summariser.load_recomputed_predicted_square_counts(path, cell_run, final_step)
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    edge_records = summariser.held_out_edge_records_under_both_edge_rules(saved_record["held_out_edge_accuracy_by_directed_edge"],
                                                                          metadata["held_out_undirected_edges"])
    lr_records = summariser.restrict_edge_records_to_left_right_seam(edge_records, "cylinder", 8)
    breakdown = summariser.prediction_breakdown_of_model(saved_record, lr_records, "cylinder", 8,
                                                         metadata["num_test_walks_per_held_out_directed_edge"], run_directory, recomputed)
    assert breakdown["available"] is True and breakdown["source"] == summariser.RECOMPUTED_FROM_CHECKPOINT
    assert len(breakdown["by_directed_edge"]) == 2 * len(lr_records) > 0
    assert summariser.load_recomputed_predicted_square_counts(path.with_name("absent.json"), cell_run, final_step) is None
    with pytest.raises(ValueError, match="step"):
        summariser.load_recomputed_predicted_square_counts(path, cell_run, final_step + 1)


def test_a_saved_accuracy_that_the_checkpoint_does_not_reproduce_stops_the_script_and_nothing_is_written(walks_only_smoke_run, tmp_path):
    root, config_path, run_directory, saved_record = walks_only_smoke_run
    shutil.copytree(root / BASE_SMOKE, tmp_path / BASE_SMOKE)
    records_path = tmp_path / BASE_SMOKE / "cylinder_seed0" / "evaluation_records.jsonl"
    records = [json.loads(line) for line in records_path.read_text().splitlines()]
    edge = next(iter(records[-1]["held_out_edge_accuracy_by_directed_edge"]))
    records[-1]["held_out_edge_accuracy_by_directed_edge"][edge] = 1.0 - records[-1]["held_out_edge_accuracy_by_directed_edge"][edge] + 0.25
    records_path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    with pytest.raises(AssertionError, match="!= saved evaluation record"):
        compute_script.main(["--config", str(config_path), "--results-root", str(tmp_path), "--smoke-test"])
    assert not (tmp_path / EXPERIMENT_SMOKE).exists()


def test_a_rebuilt_dataset_that_is_not_the_runs_own_and_mixed_smoke_outputs_are_errors(walks_only_smoke_run, tmp_path):
    root, config_path, _, _ = walks_only_smoke_run
    shutil.copytree(root / BASE_SMOKE, tmp_path / BASE_SMOKE)
    metadata_path = tmp_path / BASE_SMOKE / "cylinder_seed0" / "dataset_metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata_path.write_text(json.dumps({**metadata, "square_labels": metadata["square_labels"][::-1]}))
    with pytest.raises(ValueError, match="square labels differ"):
        compute_script.main(["--config", str(config_path), "--results-root", str(tmp_path), "--smoke-test"])
    metadata_path.write_text(json.dumps(metadata))
    (tmp_path / BASE_SMOKE).rename(tmp_path / "board_map_forcing_8x8")  # a smoke run where a registered one is expected
    with pytest.raises(ValueError, match="never mixed"):
        compute_script.main(["--config", str(config_path), "--results-root", str(tmp_path)])


def test_missing_reused_runs_are_listed_and_nothing_is_written(tmp_path, capsys):
    assert compute_script.main(["--config", str(SEAM_EXPOSURE_CONFIG_PATH), "--results-root", str(tmp_path)]) == []
    output = capsys.readouterr().out
    assert output.count("missing:") == 9 and "wrote 0 files; 9 reused runs missing" in output and not list(tmp_path.iterdir())
