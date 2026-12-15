"""Pre-registration 03 Amendment 2 on Modal A100s: the board job plan, commands, completion, cost, and the container op."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.featurizers import board_modal_launch_plan as board
from src.featurizers.modal_launch_plan import VolumeState, estimate_jobs, job_complete, required_gate_checkpoint_dirs, total_usd

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_jobs_cover_every_model_checkpoint_once_within_the_gpu_limit():
    jobs = board.board_jobs()
    sweep, trajectory = jobs[0], jobs[1:]
    assert sweep.operation == "board_sweep_select" and [l.label_template for l in sweep.links] == list(board.SWEEP_MODELS)
    assert len(trajectory) <= 10 and all(job.depends_on == (sweep.job_id,) for job in trajectory)
    pairs = [(link.label_template, link.step) for job in trajectory for link in job.links]
    assert sorted(pairs) == sorted((m, s) for m in board.MODELS for s in board.CHECKPOINT_STEPS) and len(pairs) == 810
    assert {job.budget_item for job in jobs} == {"board_sae_bsf"} and {job.resource for job in jobs} == {"gpu_board"}
    assert required_gate_checkpoint_dirs(trajectory[0])[0] == f"{board.RUNS_ROOT}/flat_grid_seed0/checkpoints"
    timing = board.board_timing_jobs()[0]
    assert timing.budget_item == "smoke" and timing.output_dir.startswith("featurizers_board_TIMING_RUN")


def test_checkpoint_list_matches_the_campaign():
    local = REPO_ROOT / "results/board_map_forcing_8x8/torus_seed0/node_representations"
    if not local.exists():
        pytest.skip("pre-registration 07 node representations not synced")
    steps = sorted(int(p.stem.split("_")[1]) for p in local.glob("step_*.npz"))
    assert tuple(steps) == board.CHECKPOINT_STEPS and board.FINAL_STEP == steps[-1] == 20000


def test_output_names_equal_the_board_scripts():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import train_featurizers_on_board_checkpoints as script

    for kind in board.KINDS:
        assert board.featurizer_output_name(300, kind, 4, 0) == script.featurizer_output_name(300, kind, 4, 0)
    assert board.link_output_names(20000, 4) == [script.featurizer_output_name(20000, kind, 4, seed)
                                                 for seed in (0, 1, 2) for kind in board.KINDS]
    assert board.link_output_names(10, 4) == script.expected_trajectory_names([10], 20000, 4, 0, [])


def test_lanes_round_robin_and_commands_parse_with_the_board_script():
    links = [{"label_template": model, "step": step} for model in ("torus_seed2", "klein_bottle_seed0") for step in (10, 20, 30)]
    lanes = board.trajectory_lanes(links, 4)
    assert len(lanes) == 4 and sorted(s for lane in lanes for _, steps in lane for s in steps) == [10, 10, 20, 20, 30, 30]
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import train_featurizers_on_board_checkpoints as script

    command = board.board_script_command("python", "trajectory", "klein_bottle_seed0", runs_root="/r", output_root="/o",
                                         steps=[10, 20], threads=2, device="cuda")
    args = script.build_parser().parse_args(command[3:])
    assert (args.topology, args.seed, args.steps, args.device, args.num_threads) == ("klein_bottle", 0, [10, 20], "cuda", 2)
    assert args.runs_root == Path("/r") and args.output_root == Path("/o") and args.stage == "trajectory"
    untrained = script.build_parser().parse_args(board.board_script_command(
        "python", "select", "torus_seed0", runs_root="/r", output_root="/o", sweep_models=("torus_seed0",), untrained=True)[3:])
    assert untrained.untrained_step_0_only and untrained.sweep_models == ["torus_seed0"]


def test_completion_needs_the_selection_and_every_b3_b4_fit():
    sweep, first = board.board_jobs()[:2]
    assert not job_complete(sweep, VolumeState()) and job_complete(sweep, VolumeState(selected_active_blocks=4))
    names = {f"{link.label_template}/trajectory/{name}" for link in first.links for name in board.link_output_names(link.step, 4)}
    assert not job_complete(first, VolumeState(fit_labels=frozenset(names)))  # no selection yet
    assert job_complete(first, VolumeState(selected_active_blocks=4, fit_labels=frozenset(names)))
    assert not job_complete(first, VolumeState(selected_active_blocks=4, fit_labels=frozenset(sorted(names)[1:])))


def test_estimates_profiles_and_the_cap():
    from modal_apps.run_featurizers_on_modal import dry_estimate
    from src.utils.modal_budget_guard import compute_budget_check

    full = dry_estimate(experiment="prereg03_boards")
    timing = dry_estimate(experiment="prereg03_boards", timing_run=True)
    assert full["worst_case_total_usd"] < 35 and timing["worst_case_total_usd"] < 2.0
    assert compute_budget_check("board_sae_bsf", full["worst_case_total_usd"]).item_cap_usd == pytest.approx(35.0)
    measured = board.board_profile_from_timing({"container_start_seconds": 70, "levels": {
        "1": {"max_lane_compute_seconds": 120.0, "max_lane_wall_seconds": 180.0},
        "2": {"max_lane_compute_seconds": 150.0, "max_lane_wall_seconds": 210.0},
        "4": {"max_lane_compute_seconds": 300.0, "max_lane_wall_seconds": 360.0}}}, "MEASURED: test")
    assert measured.per_link_seconds == {1: 20.0, 2: 25.0, 4: 50.0} and measured.process_start_seconds == pytest.approx(20.0)
    assert board.best_processes(measured) == 2  # throughput 1/20 < 2/25 = 4/50: the tie goes to fewer processes
    assert board.best_processes(board.extrapolated_board_profile()) == board.PROCESSES_PER_CONTAINER
    with pytest.raises(SystemExit, match="no measured board timing profile"):
        board.load_board_timing_profile(REPO_ROOT / "does_not_exist.json", required=True)
    jobs = board.board_jobs(processes=board.best_processes(measured))
    assert total_usd(estimate_jobs(jobs, measured)) > 0


def test_container_op_builds_lanes_injects_provenance_and_reports_timing(tmp_path, monkeypatch):
    import modal_apps.run_featurizers_on_modal as launcher
    from src.utils.run_provenance import INJECTED_PROVENANCE_VARIABLE

    recorded = []

    def fake_lanes(lanes, env, log_dir):
        recorded.append((lanes, env))
        for commands in lanes:  # the timing op reads the script's timings files
            for command in commands:
                if "--untrained-step-0-only" in command:
                    root = Path(command[command.index("--output-root") + 1])
                    model = f"{command[command.index('--topology') + 1]}_seed{command[command.index('--seed') + 1]}"
                    stage = command[command.index("--stage") + 1]
                    path = root / model / f"timings__{stage}__untrained_step_0_timing.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps({"total_seconds": 10.0}) + "\n")
        return [{"lane": i, "wall_seconds": 40.0, "exit_codes": [0] * len(c), "log": str(log_dir / "x.log")} for i, c in enumerate(lanes)]

    monkeypatch.setattr(launcher, "RESULTS_MOUNT", str(tmp_path))
    monkeypatch.setattr(launcher, "BOARD_DEVICE", "cpu")
    monkeypatch.setattr(launcher, "_board_run_lanes", fake_lanes)
    monkeypatch.setattr(launcher, "BOARD_COMMIT_EVERY_SECONDS", 3600)
    monkeypatch.setattr(launcher, "results_volume", SimpleNamespace(commit=lambda: None, reload=lambda: None))
    provenance = {"git_commit": "abc", "git_tree_dirty": False}
    chunk = board.board_jobs(processes=3)[1]
    result = launcher._op_board(chunk.to_dict(), provenance)
    lanes, env = recorded[-1]
    assert result["status"] == "completed" and result["device_equivalence"]["matches"] and len(lanes) == 3
    assert json.loads(env[INJECTED_PROVENANCE_VARIABLE])["git_commit"] == "abc" and env["PYTHONPATH"] == launcher.CONTAINER_REPO_ROOT
    assert all("--device" in command and command[command.index("--device") + 1] == "cpu" for lane in lanes for command in lane)
    steps = sorted(int(s) for lane in lanes for command in lane for s in command[command.index("--steps") + 1:command.index("--steps") + 1 + 100] if s.isdigit())
    assert len(steps) == len(chunk.links)
    sweep = launcher._op_board(board.board_jobs()[0].to_dict(), provenance)
    assert sweep["status"] == "completed" and len(recorded[-2][0]) == 5 and len(recorded[-1][0]) == 1  # 5 sweeps, then select
    timing = launcher._op_board(board.board_timing_jobs()[0].to_dict(), provenance)["timing"]["levels"]
    assert sorted(timing) == ["1", "2", "4"] and timing["4"]["max_lane_compute_seconds"] == pytest.approx(30.0)


def test_download_categories():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import download_board_featurizer_results_from_modal_volume as downloader

    assert downloader.category_of("sparsity_selection.json", False, False) == "top_level"
    assert downloader.category_of("torus_seed1/trajectory/step_000010__sae_batchtopk__l4__fseed0.json", False, False) == "trajectory"
    assert downloader.category_of("torus_seed1/featurizer_states/x.pt", False, False) is None
    assert downloader.category_of("torus_seed1/sweep_featurizer_states/x.pt", True, False) == "sweep_featurizer_states"
    assert downloader.category_of("_modal_logs/BOARD_B34_chunk01/lane00.log", False, False) is None


def test_injected_provenance_is_returned_inside_a_container(monkeypatch):
    from src.utils.run_provenance import INJECTED_PROVENANCE_VARIABLE, collect_run_provenance

    monkeypatch.setenv(INJECTED_PROVENANCE_VARIABLE, json.dumps({"git_commit": "f00", "git_tree_dirty": False, "utc_timestamp": "t"}))
    provenance = collect_run_provenance()
    assert provenance["git_commit"] == "f00" and provenance["launcher_utc_timestamp"] == "t" and "provenance_source" in provenance
    monkeypatch.delenv(INJECTED_PROVENANCE_VARIABLE)
    assert len(collect_run_provenance()["git_commit"]) == 40 and os.environ.get(INJECTED_PROVENANCE_VARIABLE) is None
