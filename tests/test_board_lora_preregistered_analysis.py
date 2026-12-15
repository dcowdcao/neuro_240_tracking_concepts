"""Pre-registration 10's pre-registered analysis (src/analysis/board_lora_preregistered_decisions.py,
scripts/summarize_board_lora_experiment.py) and its download helper
(scripts/download_board_lora_results_from_modal_volume.py), on SYNTHETIC runs and a FAKE volume only: no real
board_lora run is read (the analysis is written blind), and nothing contacts Modal."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.download_board_lora_results_from_modal_volume as download_helper
import scripts.summarize_board_lora_experiment as summarize_script
from src.analysis import board_lora_preregistered_decisions as analysis_module
from src.analysis.board_representation_geometry import _cached_geodesic_distance_matrix
from src.training.train_board_walk_transformer import build_board_walk_datasets

REPO_ROOT = Path(__file__).resolve().parents[1]
# 99 permutations: the smallest count whose minimum p-value (0.01) can pass alpha = 0.01; few bootstrap resamples
FAST_ANALYSIS = {**analysis_module.ANALYSIS, "num_node_permutations": 99, "num_node_bootstrap_resamples": 19}
CHEAP_ANALYSIS = {**analysis_module.ANALYSIS, "num_node_permutations": 9, "num_node_bootstrap_resamples": 9}  # plumbing only
EXPECTED, GRID = analysis_module.expected_runs()
STEPS = list(EXPECTED[0].checkpoint_steps)
DIMENSIONS = 8
HEAD = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


# ----------------------------------------------------------------------------------------------- synthetic world

def _board_coordinates(topology: str) -> np.ndarray:
    """Classical-MDS coordinates of the board's geodesic distances (64 x DIMENSIONS): a representation with the board's
    own geometry."""
    distances = _cached_geodesic_distance_matrix(topology, 8).astype(np.float64)
    centering = np.eye(64) - 1.0 / 64
    gram = -0.5 * centering @ (distances ** 2) @ centering
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:DIMENSIONS]
    return vectors[:, order] * np.sqrt(np.maximum(values[order], 0.0))


def _geometry(topology: str, step: int, rng: np.random.Generator) -> dict:
    strength = 0.0 if step == 0 else min(1.0, step / 1000)
    board = _board_coordinates(topology)
    out = {"site_names": np.array(analysis_module.SITES)}
    for key in (analysis_module.PRIMARY_REPRESENTATION, analysis_module.ISOLATED_REPRESENTATION,
                analysis_module.LOCATION_REPRESENTATION):
        noise = rng.normal(size=(13, 64, DIMENSIONS))
        out[key] = (strength * board[None] + 0.3 * noise).astype(np.float32)
    return out


def _directed_keys(metadata: dict) -> list[tuple[str, bool]]:
    return [(f"{e['source_node_index']}->{e['destination_node_index']}", bool(e["is_seam_crossing"]))
            for e in metadata["held_out_directed_edges"]]


def _behaviour_record(step: int, metadata: dict, seam_accuracy: float, non_seam_accuracy: float) -> dict:
    progress = 0.0 if step == 0 else min(1.0, step / 1000)
    keys = _directed_keys(metadata)
    accuracy = {k: (seam_accuracy if seam else non_seam_accuracy) * progress for k, seam in keys}
    walks = int(metadata["num_test_walks_per_held_out_directed_edge"])
    counts = {k: [int(round(a * walks)), walks] for k, a in accuracy.items()}
    return {"step": step, "validation_destination_accuracy": 0.2 + 0.75 * progress,
            "validation_destination_forced_choice_accuracy": 0.3 + 0.68 * progress,
            "held_out_edge_accuracy_by_directed_edge": accuracy, "held_out_mid_path_edge_accuracy_by_directed_edge": accuracy,
            "held_out_edge_run_length_1_correct_and_total_by_directed_edge": counts,
            "held_out_edge_forced_choice_run_length_1_correct_and_total_by_directed_edge": counts,
            "held_out_seam_edge_forced_choice_accuracy": seam_accuracy, "wikitext2_validation_perplexity": 50.0 + 5 * progress}


METHOD_ACCURACY = {"lora16": (0.8, 0.8), "full": (0.1, 0.6)}  # (seam, non-seam) at step >= 1000
TWIN_ACCURACY = {3000: (0.0, 0.0), 20000: (0.9, 0.9)}


def _metadata(topology: str) -> dict:
    datasets = build_board_walk_datasets(topology, 8, 10, 32, 8, 4, 4, 0, 0.5, sequence_format="sparse_observation",
                                         observation_probability=0.5, mid_path_num_moves_after_held_out_move=1)
    return json.loads(json.dumps(datasets.metadata))


def build_world(root: Path) -> dict:
    runs_root, twin_root, records = root / "runs", root / "twins", root / "launch_records"
    rng = np.random.default_rng(7)
    metadata_by_topology = {}
    for run in EXPECTED:
        metadata = metadata_by_topology.setdefault(run.topology, _metadata(run.topology))
        directory = runs_root / run.run_name
        directory.mkdir(parents=True)
        config = {**run.config, "device": "cuda", "stop_after_step": None}
        (directory / "config.json").write_text(json.dumps({
            "config": config, "checkpoint_steps": STEPS, "dataset_metadata": metadata,
            "provenance": {"git_commit": HEAD, "git_tree_dirty": False,
                           "modal": {"gpu_name": "NVIDIA A100-SXM4-40GB", "smoke_test": False}}}))
        (directory / "run_complete.json").write_text(json.dumps({"final_step": STEPS[-1], "checkpoint_steps": STEPS}))
        seam, non_seam = METHOD_ACCURACY[run.method_name]
        (directory / "behaviour_by_checkpoint.jsonl").write_text(
            "".join(json.dumps(_behaviour_record(step, metadata, seam, non_seam)) + "\n" for step in STEPS))
        for step in STEPS:
            np.savez(directory / f"geometry_step{step:05d}.npz", **_geometry(run.topology, step, rng))
    for topology, metadata in metadata_by_topology.items():
        directory = twin_root / f"{topology}_seed0"
        directory.mkdir(parents=True)
        (directory / "dataset_metadata.json").write_text(json.dumps(metadata))
        (directory / "run_summary.json").write_text(json.dumps({"smoke_test": False}))
        twin_records = []
        for step in (0, 3000, 20000):
            seam, non_seam = TWIN_ACCURACY.get(step, (0.0, 0.0))
            accuracy = {k: (seam if is_seam else non_seam) for k, is_seam in _directed_keys(metadata)}
            twin_records.append({"step": step, "validation_destination_accuracy": 0.95 if step else 0.1,
                                 "held_out_edge_accuracy_by_directed_edge": accuracy,
                                 "held_out_mid_path_edge_accuracy_by_directed_edge": accuracy})
        (directory / "evaluation_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in twin_records))
        per_model = twin_root / "preregistered_summary" / "per_model" / f"{topology}_seed0.json"
        per_model.parent.mkdir(parents=True, exist_ok=True)
        per_model.write_text(json.dumps({"provenance": {"smoke_test": False}, "primary_site_by_checkpoint": [
            {"step": step, "global": {"margin": 0.01 * (step > 0)}, "selected": False, "seam_selected": False}
            for step in (0, 3000, 20000)]}))
    records.mkdir()
    (records / "20261130T070000Z.json").write_text(json.dumps({
        "smoke_test": False, "git_commit": HEAD, "status": "finished", "runs": [{"run_name": r.run_name} for r in EXPECTED],
        "results": [{"run_name": r.run_name, "status": "completed"} for r in EXPECTED]}))
    return {"runs_root": runs_root, "twin_root": twin_root, "launch_records_dir": records}


@pytest.fixture(scope="module")
def base_world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("board_lora_world"))


@pytest.fixture
def world(base_world, tmp_path):
    copied = {}
    for key, path in base_world.items():
        shutil.copytree(path, tmp_path / key)
        copied[key] = tmp_path / key
    return copied


def _analyse(world: dict, analysis: dict = CHEAP_ANALYSIS) -> dict:
    return analysis_module.run_board_lora_analysis(world["runs_root"], world["twin_root"], provenance={"git_commit": HEAD},
                                                   analysis=analysis, launch_records_dir=world["launch_records_dir"])


@pytest.fixture(scope="module")
def result(base_world):
    return _analyse(base_world, FAST_ANALYSIS)


# ----------------------------------------------------------------------------------------------- the analysis

def test_expected_runs_are_the_10_lean_runs_of_the_frozen_grid():
    assert GRID["preregistered"] is True and len(EXPECTED) == 10
    assert {(r.topology, r.method_name, r.seed) for r in EXPECTED} == {
        (t, m, 0) for t in ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle") for m in ("lora16", "full")}
    assert STEPS[-1] == 3000 and len(STEPS) == 20
    assert analysis_module.SITES.index(analysis_module.PRIMARY_SITE) == 7 and analysis_module.ANALYSIS["analysis_random_seed"] == 20261130


def test_synthetic_end_to_end_outcomes(result):
    assert result["num_runs"] == 10 and not result["step0_sanity_check"]["flag_pipeline_problem"]
    assert [f["code"] for f in result["flags"]] == []  # clean synthetic provenance, all valid
    lora, full = result["per_method"]["lora16"], result["per_method"]["full"]
    # every synthetic model carries its own board's geometry at step 3,000 -> D1 outcome A for both methods
    assert lora["q1_outcome"] == full["q1_outcome"] == "A"
    assert all(m["q1"]["selected"] and m["valid"] for m in result["models"].values())
    # D2 per method has 5 models: INSUFFICIENT by 02's minimum of 6 (interpretation choice 1); pooled has 10
    assert lora["q2"]["outcome"] == "INSUFFICIENT" and result["q2_pooled_over_methods_descriptive"]["num_models_with_both_steps"] == 10
    # D3: LoRA infers every class, full only the non-seam class
    assert lora["q3"]["infers_non_seam_edges"] and lora["q3"]["infers_seam_edges"]
    assert full["q3"]["infers_non_seam_edges"] and not full["q3"]["infers_seam_edges"]
    assert lora["q3_secondary_mid_path"]["infers_seam_edges"]


def test_twin_contrasts_follow_section_4_4(result):
    primary = result["q4_pretrained_vs_from_scratch"]["primary_matched_data"]
    secondary = result["q4_pretrained_vs_from_scratch"]["secondary_twin_final"]
    assert primary["twin_step"] == 3000 and secondary["twin_step"] == 20000
    # twins infer nothing at step 3,000: both methods increase in 5 of 5 pairs -> the descriptive claim
    for method in ("lora16", "full"):
        test = primary["by_method"][method]["sign_tests"]["inferred_edges"]
        assert (test["increases"], test["decreases"], test["num_pairs"]) == (5, 0, 5)
        assert test["sign_test_p_value"] == pytest.approx(0.0625) and test["outcome"] == "NO_CONSISTENT_PAIRED_CHANGE"
        assert primary["by_method"][method]["mcnemar_final_move_edges"]["num_pairs"] == 40
    assert primary["claim"]["outcome"] == "PRETRAINING_INCREASES_HELD_OUT_INFERENCE" and "0.0625" in primary["claim"]["label"]
    # at step 20,000 the twins infer everything: LoRA ties, full decreases -> no consistent change
    assert secondary["claim"]["outcome"] == "NO_CONSISTENT_PAIRED_CHANGE"
    assert secondary["by_method"]["lora16"]["sign_tests"]["inferred_edges"]["ties"] == 5
    row = next(r for r in primary["by_method"]["lora16"]["pairs"] if r["topology"] == "torus")
    assert row["inferred_edges"] == [8, 0] and row["embedding_margin"][1] == pytest.approx(0.01)
    assert row["embedding_seam_pair_selected"] is not None and row["steps"] == [3000, 3000]


def test_lora_minus_full_and_secondary_outputs(result):
    q5 = result["q5_lora_minus_full"]
    assert len(q5["pairs"]) == 5 and q5["mcnemar_final_move_edges"]["num_pairs"] == 40
    flat = next(r for r in q5["pairs"] if r["topology"] == "flat_grid")
    assert flat["seam_class_inferred"] == [None, None]  # flat_grid has no seam edges
    assert q5["sign_tests"]["inferred_edges"]["increases"] == 4  # the 4 glued boards (LoRA also infers the seam edges)
    model = result["models"]["lean__mobius__lora16__seed0"]
    assert set(model["all_sites_step0_and_final"]) == {"square_walk_context", "square_isolated_context",
                                                       "location_direction_positions"}
    assert len(model["all_sites_step0_and_final"]["square_walk_context"]) == 13
    assert analysis_module.EMBEDDING_SITE not in model["map_forcing"]["location_sites"]  # as 07
    assert len(model["primary_site_by_checkpoint"]) == len(model["embedding_site_by_checkpoint"]) == 20
    assert "step0_corrected_seam_selected" in model["step0_corrected_primary_site"]
    assert model["forgetting"]["final_over_step0_ratio"] == pytest.approx(55 / 50)
    assert set(model["local_structure_walk_context"]) == {"0", "3000"}


def test_outputs_are_strict_json_with_input_hashes_and_print_no_metric(result, tmp_path):
    json_path, report_path = analysis_module.write_analysis_outputs(result, tmp_path / "decision")
    decision = json.loads(json_path.read_text(), parse_constant=lambda c: pytest.fail(f"non-strict JSON {c}"))
    assert len(decision["input_files"]) == 10 * 3 + 10 * 20 + 5 * 4 + 2 + 1
    assert all(len(entry["sha256"]) == 64 for entry in decision["input_files"])
    report = report_path.read_text()
    for heading in ("## lora16", "## full", "## Q4'", "## Q5", "## Flags", "## Interpretation choices"):
        assert heading in report


# ----------------------------------------------------------------------------------------------- refusals

def _edit_json(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def _edit_behaviour(path: Path, keep) -> None:
    lines = [line for line in path.read_text().splitlines() if keep(json.loads(line))]
    path.write_text("\n".join(lines) + "\n")


RUN = "lean__torus__full__seed0"
REFUSALS = {
    "smoke": (lambda w: _edit_json(w["runs_root"] / RUN / "config.json",
                                   lambda d: d["provenance"]["modal"].update(smoke_test=True)), "smoke-test run"),
    "config": (lambda w: _edit_json(w["runs_root"] / RUN / "config.json",
                                    lambda d: d["config"].update(learning_rate=1e-4)), "learning_rate"),
    "steps": (lambda w: _edit_json(w["runs_root"] / RUN / "run_complete.json",
                                   lambda d: d.update(final_step=2500)), "pre-registered 20-checkpoint"),
    "behaviour": (lambda w: _edit_behaviour(w["runs_root"] / RUN / "behaviour_by_checkpoint.jsonl",
                                            lambda r: r["step"] != 750), "behaviour checkpoints differ"),
    "geometry": (lambda w: (w["runs_root"] / RUN / "geometry_step01500.npz").unlink(), "geometry_step01500.npz"),
    "stopped": (lambda w: _edit_json(w["runs_root"] / RUN / "config.json",
                                     lambda d: d["config"].update(stop_after_step=10)), "stop_after_step"),
    "twin_pairing": (lambda w: _edit_json(w["twin_root"] / "torus_seed0" / "dataset_metadata.json",
                                          lambda d: d.update(square_labels=list(reversed(d["square_labels"])))),
                     "pairing is broken"),
    "twin_missing": (lambda w: (w["twin_root"] / "preregistered_summary" / "per_model" / "torus_seed0.json").unlink(),
                     "missing"),
    "twin_step": (lambda w: _edit_behaviour(w["twin_root"] / "torus_seed0" / "evaluation_records.jsonl",
                                            lambda r: r["step"] != 3000), "no evaluation record at step 3000"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_the_analysis_refuses_inputs_that_are_not_the_preregistered_runs(world, case):
    corrupt, message = REFUSALS[case]
    corrupt(world)
    with pytest.raises(analysis_module.BoardLoraInputError, match=message):
        _analyse(world)


def test_provenance_problems_are_flagged(world):
    _edit_json(world["runs_root"] / RUN / "config.json", lambda d: d["provenance"].update(git_tree_dirty=True))
    (world["launch_records_dir"] / "20261130T070000Z.json").unlink()
    flags = {f["code"] for f in _analyse(world)["flags"]}
    assert {"provenance_dirty_tree", "launch_record"} <= flags


def test_the_script_refuses_a_dirty_tree_unless_overridden_and_records_the_override(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(summarize_script, "collect_run_provenance",
                        lambda: {"git_tree_dirty": True, "git_dirty_paths": ["x"], "git_commit": HEAD})
    arguments = ["--runs-root", str(world["runs_root"]), "--twin-root", str(world["twin_root"]),
                 "--output", str(tmp_path / "out")]
    assert summarize_script.main(arguments) == 2 and not (tmp_path / "out").exists()
    real = summarize_script.run_board_lora_analysis
    monkeypatch.setattr(summarize_script, "run_board_lora_analysis", lambda *a: real(
        *a, analysis=CHEAP_ANALYSIS, launch_records_dir=world["launch_records_dir"]))
    capsys.readouterr()
    assert summarize_script.main(arguments + ["--allow-dirty-tree"]) == 0
    printed = capsys.readouterr().out.strip().splitlines()
    assert all(line.startswith("wrote ") for line in printed) and len(printed) == 2  # paths only, no metric values
    decision = json.loads((tmp_path / "out" / "decision.json").read_text())
    assert decision["provenance"]["allow_dirty_tree_flag"] is True


def test_the_real_preregistration_07_twins_pair_with_the_frozen_runs_data():
    """The pairing check passes on the real twin files with the frozen grid's data settings (metadata only)."""
    from src.utils.board_lora_run_settings import PREREGISTRATION_10_SETTINGS as S

    run = next(r for r in EXPECTED if r.topology == "klein_bottle")
    datasets = build_board_walk_datasets(
        "klein_bottle", S["board_size"], S["num_train_walks"], S["walk_length_in_moves"], S["num_held_out_edges"],
        S["num_test_walks_per_held_out_directed_edge"], S["num_validation_walks"], 0, S["seam_edge_fraction"],
        sequence_format="sparse_observation", observation_probability=S["observation_probability"],
        mid_path_num_moves_after_held_out_move=S["mid_path_num_moves_after_held_out_move"])
    loaded = analysis_module.LoadedRun(run, {"dataset_metadata": json.loads(json.dumps(datasets.metadata, default=str))},
                                       {}, [], {})
    twin, problems = analysis_module.check_and_load_twin(analysis_module.DEFAULT_TWIN_ROOT, loaded)
    assert problems == [] and twin is not None and {3000, 20000} <= set(twin.records_by_step)


# ----------------------------------------------------------------------------------------------- download helper

class FakeVolume:
    def __init__(self, files: dict[str, bytes]):
        self.files, self.reads = files, []

    def listdir(self, path, recursive=False):
        from modal.volume import FileEntryType

        assert recursive and path == download_helper.REMOTE_ROOT
        return [SimpleNamespace(path=p, type=FileEntryType.FILE, size=len(b)) for p, b in self.files.items()]

    def read_file(self, path):
        self.reads.append(path)
        yield self.files[path]


def _volume_files(drop: str | None = None) -> dict[str, bytes]:
    files = {}
    for run_name, steps in download_helper.expected_runs().items():
        base = f"{download_helper.REMOTE_ROOT}/{run_name}"
        for name in download_helper.SMALL_FILES:
            files[f"{base}/{name}"] = b"{}"
        files[f"{base}/resume_state.pt"] = b"r" * 30
        for step in steps:
            files[f"{base}/geometry_step{step:05d}.npz"] = b"g" * 20
            if step:
                files[f"{base}/checkpoint_weights/step{step:05d}/adapter_model.safetensors"] = b"w" * 10
    files[f"{download_helper.REMOTE_ROOT}/lean__torus__lora16__seed0_SMOKE_TEST/run_complete.json"] = b"{}"
    if drop:
        files.pop(f"{download_helper.REMOTE_ROOT}/lean__mobius__full__seed0/{drop}")
    return files


def test_download_copies_small_files_and_every_geometry_file_but_no_weights(tmp_path):
    volume = FakeVolume(_volume_files())
    outcome = download_helper.download(volume, tmp_path / "runs")
    assert outcome["runs"] == 10 and outcome["copied"] == {"small": 10 * 5, "geometry": 10 * 20}
    assert outcome["left_on_volume"] == {"weights": 10 * 19, "resume_state": 10, "other_runs": 1, "other": 0}
    assert not any("checkpoint_weights" in p or "SMOKE" in p or "resume_state" in p for p in volume.reads)
    manifest = json.loads((tmp_path / "runs" / download_helper.MANIFEST_FILENAME).read_text())
    assert len(manifest["files"]) == 10 * 25 and all(len(f["sha256"]) == 64 for f in manifest["files"])
    with_weights = download_helper.download(FakeVolume(_volume_files()), tmp_path / "w", include_weights=True)
    assert with_weights["copied"]["weights"] == 10 * 19


@pytest.mark.parametrize("missing", ["run_complete.json", "behaviour_by_checkpoint.jsonl", "geometry_step02500.npz"])
def test_download_refuses_before_copying_when_a_run_is_incomplete(tmp_path, missing):
    volume = FakeVolume(_volume_files(drop=missing))
    with pytest.raises(SystemExit, match=missing):
        download_helper.download(volume, tmp_path / "runs")
    assert volume.reads == [] and not (tmp_path / "runs").exists()


def test_download_refuses_a_non_empty_local_root(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "old.json").write_text("{}")
    with pytest.raises(SystemExit, match="not empty"):
        download_helper.download(FakeVolume(_volume_files()), tmp_path / "runs")


def test_a_square_never_observed_gives_no_statistic_instead_of_a_crash(world):
    path = world["runs_root"] / RUN / "geometry_step03000.npz"
    with np.load(path) as arrays:
        geometry = {key: arrays[key].copy() for key in arrays.files}
    geometry["square_walk_context"][:, 5, :] = np.nan  # square 5 never the current token in the validation walks
    np.savez(path, **geometry)
    model = _analyse(world)["models"][RUN]
    assert "error" in model["q1"]["final_primary_site_statistics"] and model["q1"]["selected"] is False
    assert "error" in model["step0_corrected_primary_site"]["paired_step0_margin"]
    assert "error" in model["local_structure_walk_context"]["3000"][analysis_module.PRIMARY_SITE]
