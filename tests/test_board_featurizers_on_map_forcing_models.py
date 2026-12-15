"""Pre-registration 03, Amendment 2: the board featurizer pipeline on the map-forcing (sparse-observation) models.

Featurizer walks in the sparse format, padding-free caching, the training script's labels / guards / resumability, the
local schedule runner (with a fake launcher) and the featurizer device check. Everything runs on UNTRAINED tiny models,
random tensors or files written here; no trained checkpoint is read and no real fit is made."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from scripts import run_board_featurizer_schedule_locally as runner
from scripts import train_featurizers_on_board_checkpoints as script
from src.featurizers.activation_caching import (
    board_featurizer_walk_seeds,
    build_board_featurizer_walks,
    cache_board_residual_activations,
    collect_board_node_occurrence_activations,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MAP_FORCING_CONFIG = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"


@pytest.fixture(scope="module")
def sparse_model_and_data():
    from src.models.build_board_walk_transformer import build_board_walk_transformer
    from src.training.train_board_walk_transformer import build_board_walk_datasets

    datasets = build_board_walk_datasets("torus", board_size=4, num_train_walks=200, walk_length_in_moves=6, num_held_out_edges=2,
                                         num_test_walks_per_held_out_directed_edge=2, num_validation_walks=300, seed=5,
                                         sequence_format="sparse_observation", observation_probability=0.5)
    model = build_board_walk_transformer(datasets.vocabulary.vocab_size, datasets.train_sequences.shape[1], n_layers=2,
                                         d_model=16, n_heads=2, d_mlp=32, seed=11)
    return model, datasets


# ----------------------------------------------------------------------------------------- featurizer walks and caching

def test_sparse_featurizer_walks_reuse_the_dense_paths_and_hide_squares(sparse_model_and_data):
    from src.data.generate_board_random_walks import build_board_vocabulary, decode_walk_transitions, held_out_edges_to_directed_edges

    _, datasets = sparse_model_and_data
    held_out = datasets.metadata["held_out_undirected_edges"]
    dense_train, dense_heldout = build_board_featurizer_walks("torus", 4, 6, datasets.square_labels, held_out, 400, 50, seed=5)
    sparse_train, sparse_heldout = build_board_featurizer_walks("torus", 4, 6, datasets.square_labels, held_out, 400, 50, seed=5,
                                                                sequence_format="sparse_observation", observation_probability=0.5)
    again, _ = build_board_featurizer_walks("torus", 4, 6, datasets.square_labels, held_out, 400, 50, seed=5,
                                            sequence_format="sparse_observation", observation_probability=0.5)
    vocabulary = build_board_vocabulary(4)
    assert np.array_equal(sparse_train, again) and sparse_train.shape == dense_train.shape
    # the sparse walks are the dense walks with hidden squares deleted: direction tokens and the shown squares agree
    for dense, sparse in zip(dense_train[:50], sparse_train[:50]):
        real = sparse[sparse != vocabulary.bos_token_id]
        assert real[0] == dense[1] and real[-1] == dense[-1]  # start and final squares always shown
        directions = lambda tokens: tokens[(tokens >= vocabulary.num_node_tokens) & (tokens < vocabulary.bos_token_id)]
        assert np.array_equal(directions(real), directions(dense[1:]))
        assert sparse[0] == vocabulary.bos_token_id and np.all(sparse[1 + len(real):] == vocabulary.bos_token_id)
    shown = (sparse_train[:, 1:] < vocabulary.num_node_tokens).sum(axis=1) - 2  # intermediate squares shown (5 per walk)
    assert 0.4 < shown.mean() / 5 < 0.6
    excluded = held_out_edges_to_directed_edges([tuple(edge) for edge in held_out])
    for walk in dense_train:
        for source, _, destination in decode_walk_transitions(walk, datasets.square_labels):
            assert (source, destination) not in excluded
    assert not np.array_equal(sparse_train[:50], sparse_heldout)


def test_the_dense_featurizer_walk_stream_is_unchanged():
    seeds = board_featurizer_walk_seeds(3)
    old = [int(child.generate_state(1)[0]) for child in np.random.SeedSequence([20261130, 3]).spawn(2)]
    assert [seeds["train_walks"], seeds["heldout_walks"]] == old  # pre-registration 03 section 2.2's stream
    assert len(set(seeds.values())) == 4


def test_caching_drops_padding_and_equals_the_full_forward_pass(sparse_model_and_data):
    model, datasets = sparse_model_and_data
    sequences = datasets.validation_sequences[:60]
    bos = datasets.vocabulary.bos_token_id
    sites = ["blocks.0.hook_resid_pre", "blocks.1.hook_resid_post"]
    cached = cache_board_residual_activations(model, sequences, sites, padding_token_id=bos)
    with torch.no_grad():
        _, full = model.run_with_cache(torch.as_tensor(sequences, dtype=torch.long), names_filter=lambda name: name in sites)
    keep = sequences[:, 1:] != bos
    for site in sites:
        expected = full[site][:, 1:, :][torch.as_tensor(keep)].float()
        assert cached[site].shape == (int(keep.sum()), 16)
        torch.testing.assert_close(cached[site], expected, rtol=0, atol=1e-6)
    unpadded = cache_board_residual_activations(model, sequences, sites[:1])  # the default keeps every position >= 1
    assert unpadded[sites[0]].shape[0] == 60 * (sequences.shape[1] - 1)


def test_node_occurrences_on_sparse_walks_match_the_preregistered_extraction(sparse_model_and_data):
    from src.analysis.board_representation_geometry import extract_node_token_representations

    model, datasets = sparse_model_and_data
    site = "blocks.0.hook_resid_pre"
    occurrences, node_index = collect_board_node_occurrence_activations(model, datasets.validation_sequences, datasets.square_labels, 4, site)
    reference = extract_node_token_representations(model, datasets.validation_sequences, datasets.square_labels, 4, sites=[site])
    means = np.stack([occurrences[node_index == node].mean(axis=0) for node in range(16)])
    np.testing.assert_allclose(means, reference.representations_by_site[site], rtol=1e-5, atol=1e-5)


# ----------------------------------------------------------------------------------------- training script helpers and guards

def test_output_names_carry_the_representation_space():
    assert script.featurizer_output_name(20000, "vanilla_bsf", 4, 0) == "step_020000__bsf_vanilla__l4__fseed0"
    assert script.featurizer_output_name(0, "batchtopk_sae", 2, 1) == "step_000000__sae_batchtopk__l2__fseed1"
    steps = list(range(54))
    names = script.expected_trajectory_names(steps, 53, 4, 0, [1, 2])
    assert len(names) == 54 * 2 + 2 * 2 and len(set(names)) == len(names)


def test_board_amendment_gate(tmp_path):
    path = tmp_path / "prereg.md"
    path.write_text("## Amendments\n### Amendment 1 (2026-11-29): x\n")
    assert script.board_amendment_status(path) == "missing"
    path.write_text(f"### Amendment 1\n{script.BOARD_AMENDMENT_HEADING}: boards\n**Status: DRAFT, to be committed**\ntext\n")
    assert script.board_amendment_status(path) == "draft"
    with pytest.raises(SystemExit, match="draft"):
        script.check_board_fits_allowed("board_map_forcing_8x8", path)
    path.write_text(f"{script.BOARD_AMENDMENT_HEADING}: boards\nfinal text\n### Amendment 3 (later): DRAFT elsewhere\n")
    assert script.board_amendment_status(path) == "final"
    script.check_board_fits_allowed("board_map_forcing_8x8", path)
    with pytest.raises(SystemExit, match="out of scope"):
        script.check_board_fits_allowed("board_walk_experiment_8x8", path)


def test_the_preregistration_contains_the_board_amendment():
    """The gate reads Amendment 2 from pre-registration 03 itself (draft until the lead commits it in final form)."""
    assert script.board_amendment_status() in ("draft", "final")
    assert "board_map_forcing_8x8" in script.EXPERIMENTS_IN_SCOPE and len(script.EXPERIMENTS_IN_SCOPE) == 1


def test_dataset_options_follow_the_config():
    map_forcing = yaml.safe_load(MAP_FORCING_CONFIG.read_text())
    dense = yaml.safe_load((REPO_ROOT / "configs" / "board_walk_experiment_8x8.yaml").read_text())
    assert script.dataset_format_options(dense) == {}
    assert script.dataset_format_options(map_forcing) == {"sequence_format": "sparse_observation", "observation_probability": 0.5,
                                                          "mid_path_num_moves_after_held_out_move": 1}
    assert map_forcing["geometry"]["primary_site"] == "blocks.0.hook_resid_pre"


def test_smoke_test_runs_on_the_map_forcing_config_and_labels_every_output():
    completed = subprocess.run([sys.executable, "scripts/train_featurizers_on_board_checkpoints.py", "--smoke-test"],
                               capture_output=True, text=True, timeout=300, cwd=REPO_ROOT)
    assert completed.returncode == 0, completed.stderr[-3000:]
    root = REPO_ROOT / "results" / "featurizers_board_SMOKE_TEST" / "board_map_forcing_8x8" / "flat_grid_seed0"
    trajectory = sorted((root / "trajectory").glob("*.json"))
    assert {path.name for path in trajectory} == {f"step_000000__{space}__l2__fseed{seed}.json"
                                                  for space in ("sae_batchtopk", "bsf_vanilla") for seed in (0, 1)}
    for path in trajectory + sorted((root / "sweep_fits").glob("*.json")):
        payload = json.loads(path.read_text())
        assert payload["representation_space"] in path.name and payload["sequence_format"] == "sparse_observation"
        assert payload["schedule_block"] in ("B1", "B3", "B4") and payload["settings"]["warm_started"] is False
    sweep = json.loads((root / "sparsity_sweep.json").read_text())
    assert sweep["by_level"]["2"]["vanilla_bsf"]["representation_space"] == "bsf_vanilla"
    for line in completed.stdout.splitlines():  # timings and paths only
        assert "fvu" not in line.lower() and "margin" not in line.lower()


# ----------------------------------------------------------------------------------------- local schedule runner

def fake_runs_root(tmp_path: Path, steps=(0, 10, 20000)) -> Path:
    config = yaml.safe_load(MAP_FORCING_CONFIG.read_text())
    for name in runner.model_names(config):
        directory = tmp_path / "runs" / name / "checkpoints"
        directory.mkdir(parents=True)
        for step in steps:
            (directory / f"step_{step:06d}.pt").write_bytes(b"")
    return tmp_path / "runs"


class FakeProcess:
    """Popen stand-in: writes the job's expected outputs and exits 0 (or fails for one job)."""

    launched: list = []

    def __init__(self, command, stdout=None, stderr=None, cwd=None, env=None):
        FakeProcess.launched.append((command, env))
        self.command = command
        self.code = 1 if "klein_bottle" in " ".join(command) and "--stage trajectory" in " ".join(command) else 0
        if self.code == 0:
            for path in FakeProcess.outputs.get(tuple(command[2:command.index("--device")]), []):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}")

    def poll(self):
        return self.code

    def terminate(self):
        pass


def test_runner_plans_resumes_and_keeps_each_model_on_one_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "POLL_SECONDS", 0.0)
    config = yaml.safe_load(MAP_FORCING_CONFIG.read_text())
    args = type("Args", (), {"config": MAP_FORCING_CONFIG, "runs_root": fake_runs_root(tmp_path), "output_root": tmp_path / "out",
                             "untrained_step_0_timing": False, "only": ""})()
    b1 = runner.plan_b1_jobs(args, config)
    assert [job.model_name for job in b1] == runner.sweep_model_names(config)
    assert len(b1[0].expected_outputs) == 3 * 2 + 1 and "step_020000__sae_batchtopk__l2__fseed0" in str(b1[0].expected_outputs[0])
    trajectory = runner.plan_trajectory_jobs(args, config, selected_level=4)
    assert len(trajectory) == 15 and len(trajectory[0].expected_outputs) == 3 * 2 + 2 * 2
    workers = runner.parse_workers("mps:1,cpu:2")
    FakeProcess.outputs = {tuple(job.arguments): job.expected_outputs for job in b1 + trajectory}
    FakeProcess.launched = []
    for path in b1[0].expected_outputs:  # one sweep already finished: skipped
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    outcome = runner.run_jobs_on_workers(b1, workers, args.output_root, launcher=FakeProcess)
    assert outcome["skipped"] == [b1[0].job_id] and len(outcome["completed"]) == 4 and not outcome["failed"]
    outcome = runner.run_jobs_on_workers(trajectory, workers, args.output_root, launcher=FakeProcess)
    assert sorted(outcome["failed"]) == sorted(job.job_id for job in trajectory if "klein_bottle" in job.job_id)
    command, environment = FakeProcess.launched[-1]
    assert command[command.index("--device") + 1] in ("mps", "cpu") and command.count("--topology") == 1
    assert environment["OMP_NUM_THREADS"] in ("1", "2")
    progress = [json.loads(line) for line in (args.output_root / "schedule_progress.jsonl").read_text().splitlines()]
    ends = [p for p in progress if p["event"] == "end"]
    assert len(ends) == 4 + 15 and {p["device"] for p in ends} <= {"mps", "cpu"}
    assert runner.run_jobs_on_workers(trajectory, workers, args.output_root, launcher=FakeProcess)["skipped"]  # resumable


def test_parse_workers_and_wall_clock_projection():
    workers = runner.parse_workers("mps:1,mps:1,cpu:2")
    assert [w.name for w in workers] == ["worker0_mpsx1", "worker1_mpsx1", "worker2_cpux2"]
    with pytest.raises(ValueError):
        runner.parse_workers("gpu:1")
    projection = runner.project_wall_clock({"mps": 10.0, "cpu": 25.0}, workers, num_jobs=5)
    # t = 0: jobs 1-3 start (two on mps, one on cpu); t = 10: jobs 4-5 on mps, done at 20; the cpu job ends at 25
    assert projection["wall_clock_seconds"] == pytest.approx(25.0)
    assert projection["jobs_per_worker"] == {"worker0_mpsx1": 2, "worker1_mpsx1": 2, "worker2_cpux2": 1}


def test_runner_refuses_timing_outputs_inside_results_and_real_runs_while_the_amendment_is_not_final(tmp_path, monkeypatch):
    runs_root = fake_runs_root(tmp_path)
    with pytest.raises(SystemExit, match="outside results"):
        runner.main(["--untrained-step-0-timing", "--runs-root", str(runs_root), "--output-root", str(REPO_ROOT / "results" / "x")])
    monkeypatch.setattr(runner, "board_amendment_status", lambda: "draft")
    monkeypatch.setattr("src.utils.run_provenance.collect_run_provenance", lambda: {"git_tree_dirty": False})
    with pytest.raises(SystemExit, match="Amendment 2 is draft"):
        runner.main(["--runs-root", str(runs_root), "--output-root", str(tmp_path / "out")])
    assert runner.main(["--dry-run", "--runs-root", str(runs_root), "--output-root", str(tmp_path / "out")]) == 0


# ----------------------------------------------------------------------------------------- featurizer device check

def test_featurizer_device_check_on_the_cpu_matches_itself():
    from src.featurizers.featurizer_device_equivalence import compare_featurizers_across_devices

    result = compare_featurizers_across_devices("cpu", num_rows=4096, batch_size=512, num_steps=3, num_blocks=40, num_sae_latents=120)
    assert result["matches"] and all(entry["max_abs_forward_reconstruction_difference"] == 0.0 for entry in result["per_kind"].values())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_featurizer_device_check_on_mps():
    from src.featurizers.featurizer_device_equivalence import compare_featurizers_across_devices

    result = compare_featurizers_across_devices("mps", num_rows=8192, batch_size=1024, num_steps=5)
    assert result["matches"], result
