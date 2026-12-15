"""Distance-supervised board experiment: the Modal launcher's plan, estimates and refusals, the `board_distance`
budget item, and the Volume download plan. Nothing here contacts Modal."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from modal_apps import run_board_campaign_on_modal as map_forcing_launcher
from modal_apps import run_board_distance_supervision_on_modal as launcher
from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, append_pending_launch_row, compute_budget_check, parse_budget_caps

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "board_distance_supervision_8x8.yaml"
CONTAINER_USD_PER_SECOND = 0.000583 + 2 * 0.0000131 + 8 * 0.00000222
CLEAN = {"git_commit": "0" * 40, "git_tree_dirty": False, "git_dirty_paths": [], "git_untracked_paths": []}
DIRTY = {"git_commit": "0" * 40, "git_tree_dirty": True, "git_dirty_paths": ["x.py"], "git_untracked_paths": []}


def campaign_config(preregistered: bool = True) -> dict:
    """The real config with the freeze flag set as the test needs (the file itself is frozen: preregistered true)."""
    config = yaml.safe_load(CONFIG_PATH.read_text())
    config["preregistered"] = preregistered
    return config


def ledger_copy(tmp_path, spent_usd: float = 0.0) -> Path:
    """A copy of the live ledger without its real `board_distance` rows; `spent_usd` adds a synthetic pending row."""
    path = tmp_path / f"COMPUTE_LEDGER_{spent_usd}.md"
    lines = COMPUTE_LEDGER_PATH.read_text().splitlines(keepends=True)
    path.write_text("".join(line for line in lines if not line.startswith("| 2026") or line.split(" | ")[1].strip() != "board_distance"))
    if spent_usd:
        append_pending_launch_row("board_distance", "earlier launch", "Modal / A100", spent_usd, ledger_path=path)
    return path


def prepare(tmp_path, mode="stage_1", config=None, provenance=CLEAN, confirm=None, only="", max_containers=8, ledger_path=None):
    config = config or campaign_config()
    worst = launcher.estimate_summary(launcher.plan_board_distance_jobs(mode, config, only))["worst_case_total_usd"]
    return launcher.prepare_launch(
        mode=mode, config=config, only=only, max_containers=max_containers, provenance=provenance,
        confirm_estimate_usd=worst if confirm is None else confirm, ledger_path=ledger_path or ledger_copy(tmp_path),
        out=lambda _line: None)


def load_download_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "download_board_distance_supervision", REPO_ROOT / "scripts" / "download_board_distance_supervision_from_modal_volume.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_imports_only_modal_and_the_standard_library_at_module_level():
    tree = ast.parse((REPO_ROOT / "modal_apps" / "run_board_distance_supervision_on_modal.py").read_text())
    top_level = {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    top_level |= {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)}
    assert top_level <= {"__future__", "dataclasses", "datetime", "fnmatch", "json", "math", "re", "sys", "time", "pathlib", "modal"}


def test_container_is_the_preregistration_07_container():
    for name in ("BOARD_GPU", "CONTAINER_CPU_CORES", "CONTAINER_MEMORY_GIB", "ACCOUNT_GPU_CAP", "DEFAULT_MAX_CONTAINERS",
                 "RESULTS_VOLUME_NAME", "RESULTS_MOUNT", "EXCLUDED_FROM_CONTAINER"):
        assert getattr(launcher, name) == getattr(map_forcing_launcher, name), name
    assert launcher.BOARD_GPU == "A100" and launcher.DEFAULT_MAX_CONTAINERS == 8
    assert launcher.pinned_requirements_for_board_container() == map_forcing_launcher.pinned_requirements_for_board_container()
    assert launcher.container_usd_per_second() == pytest.approx(CONTAINER_USD_PER_SECOND)
    for stage in ("stage_1", "stage_2"):  # the per-run timeout of the pre-registration 07 campaign
        assert launcher.MODE_SETTINGS[stage]["timeout_minutes"] == map_forcing_launcher.MODE_SETTINGS["campaign"]["timeout_minutes"] == 22.0
    assert launcher.MODE_SETTINGS["smoke"] == map_forcing_launcher.MODE_SETTINGS["smoke"]
    assert launcher.APP_NAME != map_forcing_launcher.APP_NAME and launcher.LAUNCH_RECORDS_DIR != map_forcing_launcher.LAUNCH_RECORDS_DIR


def test_stage_plans_are_30_uniform_and_24_curved_cuda_runs():
    config = campaign_config()
    stage_1 = launcher.plan_board_distance_jobs("stage_1", config)
    stage_2 = launcher.plan_board_distance_jobs("stage_2", config)
    assert len(stage_1) == 30 and len(stage_2) == 24
    assert {job["metric"] for job in stage_1} == {"uniform"} and {job["metric"] for job in stage_2} == {"curved"}
    assert {job["topology"] for job in stage_1} == {"flat_grid", "cylinder", "mobius", "torus", "klein_bottle"}
    assert {job["topology"] for job in stage_2} == {"cylinder", "mobius", "torus", "klein_bottle"}
    names = [job["run_name"] for job in stage_1 + stage_2]
    assert len(set(names)) == 54 and names[0] == "flat_grid__uniform__leak_free__seed0" and names[1] == "flat_grid__uniform__all_pairs__seed0"
    for job in stage_1 + stage_2:
        assert job["run_name"] == f"{job['topology']}__{job['metric']}__{job['arm']}__seed{job['seed']}"
        assert job["run_directory_on_volume"] == f"board_runs/board_distance_supervision_8x8/{job['run_name']}"
        argv = job["argv"]
        assert argv[argv.index("--config") + 1] == "/root/configs/board_distance_supervision_8x8.yaml"
        assert argv[argv.index("--device") + 1] == "cuda" and argv[argv.index("--results-root") + 1] == "/results/board_runs"
        assert (argv[argv.index("--topology") + 1], argv[argv.index("--metric") + 1], argv[argv.index("--arm") + 1],
                argv[argv.index("--seed") + 1]) == (job["topology"], job["metric"], job["arm"], str(job["seed"]))
        assert "--smoke-test" not in argv and "--skip-geometry" not in argv and job["budget_item"] == "board_distance"
        assert job["arm"] in ("leak_free", "all_pairs") and job["seed"] in (0, 1, 2)
    only = launcher.plan_board_distance_jobs("stage_2", config, "mobius__*__seed1")
    assert [job["run_name"] for job in only] == ["mobius__curved__leak_free__seed1", "mobius__curved__all_pairs__seed1"]
    with pytest.raises(SystemExit):
        launcher.plan_board_distance_jobs("stage_1", config, "*__curved__*")


def test_smoke_plan_is_one_uniform_and_one_curved_condition_on_the_smoke_item():
    smoke = launcher.plan_board_distance_jobs("smoke", campaign_config(preregistered=False))
    assert [(job["topology"], job["metric"], job["arm"], job["seed"]) for job in smoke] == \
        [("torus", "uniform", "all_pairs", 0), ("mobius", "curved", "leak_free", 0)]
    for job in smoke:
        assert "--smoke-test" in job["argv"] and job["budget_item"] == "smoke"
        assert job["run_directory_on_volume"] == f"board_runs/smoke_tests/board_distance_supervision_8x8_SMOKE_TEST/{job['run_name']}"
    assert launcher.mode_for(1) == "stage_1" and launcher.mode_for(2) == "stage_2" and launcher.mode_for(smoke_test=True) == "smoke"
    for arguments in ({}, {"stage": 3}, {"stage": 1, "smoke_test": True}):
        with pytest.raises(SystemExit):
            launcher.mode_for(**arguments)


def test_estimates_and_the_board_distance_budget_item():
    config = campaign_config()
    stage_1 = launcher.estimate_summary(launcher.plan_board_distance_jobs("stage_1", config))
    stage_2 = launcher.estimate_summary(launcher.plan_board_distance_jobs("stage_2", config))
    smoke = launcher.estimate_summary(launcher.plan_board_distance_jobs("smoke", config))
    assert stage_1["worst_case_total_usd"] == round(30 * 22 * 60 * CONTAINER_USD_PER_SECOND, 2) == 24.83
    assert stage_2["worst_case_total_usd"] == round(24 * 22 * 60 * CONTAINER_USD_PER_SECOND, 2) == 19.86
    assert stage_1["typical_total_usd"] == 9.03 and stage_2["typical_total_usd"] == 7.22 and smoke["worst_case_total_usd"] == 0.38
    assert (stage_1["waves"], stage_2["waves"], stage_1["max_containers"]) == (4, 3, 8)
    # David's approval: $14-19 typical, about $45 worst case for the 54 runs; cap $45
    assert 14.0 <= stage_1["typical_total_usd"] + stage_2["typical_total_usd"] <= 19.0
    caps = parse_budget_caps(COMPUTE_LEDGER_PATH.read_text())
    assert caps["board_distance"] == 45.0
    assert stage_1["worst_case_total_usd"] + stage_2["worst_case_total_usd"] <= caps["board_distance"]
    check = compute_budget_check("board_distance", stage_1["worst_case_total_usd"])  # the live ledger knows the item
    assert check.item_cap_usd == 45.0
    assert any("4 wave(s) of <= 8 containers" in line for line in launcher.estimate_lines(launcher.plan_board_distance_jobs("stage_1", config)))


def test_stage_launch_is_ready_with_the_exact_worst_case_and_both_stages_fit_the_cap(tmp_path):
    prepared = prepare(tmp_path, mode="stage_1")
    assert prepared.mode == "stage_1" and len(prepared.jobs) == 30 and prepared.estimate["worst_case_total_usd"] == 24.83
    assert prepared.budget.item == "board_distance" and prepared.budget.violations == []
    with pytest.raises(SystemExit, match="--confirm-estimate-usd 24.83"):
        prepare(tmp_path, mode="stage_1", confirm=24.82)
    with pytest.raises(SystemExit, match="--confirm-estimate-usd 24.83"):
        prepare(tmp_path, mode="stage_1", confirm=0.0)
    # stage 2 still fits with stage 1's pending row counted at its worst case
    assert prepare(tmp_path, mode="stage_2", ledger_path=ledger_copy(tmp_path, spent_usd=24.83)).budget.violations == []


def test_refusals_draft_config_dirty_tree_container_cap_and_budget(tmp_path):
    assert yaml.safe_load(CONFIG_PATH.read_text())["preregistered"] is True  # frozen 2026-12-02 (tag prereg-14-frozen)
    draft = campaign_config(preregistered=False)  # a draft copy: stages must be refused, smoke runs allowed
    with pytest.raises(SystemExit, match="preregistered: false"):
        prepare(tmp_path, mode="stage_1", config=draft)
    assert prepare(tmp_path, mode="smoke", config=draft, provenance=DIRTY).mode == "smoke"  # smoke runs are allowed
    with pytest.raises(SystemExit, match="dirty"):
        prepare(tmp_path, mode="stage_2", provenance=DIRTY)
    for cap in (0, 11):
        with pytest.raises(SystemExit, match="max-containers"):
            prepare(tmp_path, mode="stage_1", max_containers=cap)
    with pytest.raises(SystemExit, match="budget guard"):
        prepare(tmp_path, mode="stage_1", ledger_path=ledger_copy(tmp_path, spent_usd=21.0))
    without_item = tmp_path / "ledger_without_item.md"
    without_item.write_text("".join(line for line in COMPUTE_LEDGER_PATH.read_text().splitlines(keepends=True)
                                    if not line.startswith("| `board_distance`")))
    with pytest.raises(SystemExit, match="unknown budget item"):
        prepare(tmp_path, mode="stage_1", ledger_path=without_item)


def test_result_lines_print_timing_only():
    job = launcher.plan_board_distance_jobs("stage_1", campaign_config())[0]
    lines = []
    launcher.print_result_line({"run_name": job["run_name"], "status": "completed", "wall_clock_seconds": 600.0,
                                "training_runtime_seconds": 500.0}, job, out=lines.append)
    assert lines == ["  flat_grid__uniform__leak_free__seed0: completed, 10.00 min wall clock"]
    lines.clear()
    launcher.print_result_line({"run_name": job["run_name"], "status": "completed", "wall_clock_seconds": 23 * 60.0}, job, out=lines.append)
    assert len(lines) == 2 and "WARNING" in lines[1]
    assert {launcher.launch_record_suffix(mode) for mode in launcher.MODES} == {"_STAGE_1", "_STAGE_2", "_SMOKE_TEST"}


def test_download_plan_matches_the_launcher(tmp_path):
    downloader = load_download_script()
    config = campaign_config()
    for stage, mode, num_runs in ((1, "stage_1", 30), (2, "stage_2", 24)):
        entries = downloader.plan_downloads(config, stage=stage, results_root=tmp_path)
        assert len(entries) == num_runs * (5 + 3)
        assert {entry["remote"].rsplit("/", 1)[0] for entry in entries} == \
            {job["run_directory_on_volume"] for job in launcher.plan_board_distance_jobs(mode, config)}
        assert all(entry["local"].parent == tmp_path / "board_distance_supervision_8x8" / entry["run"] for entry in entries)
        assert sum(entry["remote"].endswith("/distance_predictions") and entry["kind"] == "folder" for entry in entries) == num_runs
        assert not any("checkpoints" in entry["remote"] for entry in entries)
    assert len(downloader.plan_downloads(config, results_root=tmp_path)) == 54 * 8
    assert sum("checkpoints" in entry["remote"] for entry in downloader.plan_downloads(config, include_checkpoints=True, results_root=tmp_path)) == 54
    smoke = downloader.plan_downloads(config, smoke_test=True, results_root=tmp_path)
    assert {entry["remote"].rsplit("/", 1)[0] for entry in smoke} == \
        {job["run_directory_on_volume"] for job in launcher.plan_board_distance_jobs("smoke", config)}
    assert all(entry["local"].parents[1] == tmp_path / "board_distance_supervision_8x8_SMOKE_TEST" for entry in smoke)
    assert downloader.SMOKE_TEST_CONDITIONS == launcher.SMOKE_TEST_CONDITIONS


def test_download_fetches_distance_predictions_and_skips_unfinished_runs(tmp_path):
    import subprocess

    downloader = load_download_script()

    def fake_modal(arguments):
        remote, local = arguments[-2], Path(arguments[-1])
        if "/torus__uniform__all_pairs__seed1/" in remote:
            raise subprocess.CalledProcessError(1, "modal", stderr="not found")
        if remote.endswith(("node_representations", "persistence_diagrams", "distance_predictions")):
            (local / Path(remote).name).mkdir(parents=True, exist_ok=True)
            (local / Path(remote).name / "step_000000.npz").write_bytes(b"x")
        else:
            local.write_text("{}")

    entries = [entry for entry in downloader.plan_downloads(campaign_config(), stage=1, results_root=tmp_path)
               if entry["run"].startswith("torus__uniform__all_pairs__seed")]
    outcome = downloader.download(entries, runner=fake_modal)
    assert outcome["missing_runs"] == ["torus__uniform__all_pairs__seed1"]
    assert outcome["fetched_files_by_run"] == {"torus__uniform__all_pairs__seed0": 8, "torus__uniform__all_pairs__seed2": 8}
    assert (tmp_path / "board_distance_supervision_8x8" / "torus__uniform__all_pairs__seed0" / "distance_predictions" / "step_000000.npz").exists()
