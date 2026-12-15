"""Seam exposure board experiment: the Modal launcher's plan, estimates and refusals, the `board_seam_exposure` budget
item, and the Volume download plan. Nothing here contacts Modal.

The config file is a DRAFT (`preregistered: false`) until the lead freezes it; every test sets the flag it needs on a
copy of the config, so flipping the file's flag breaks nothing here."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from modal_apps import run_board_campaign_on_modal as map_forcing_launcher
from modal_apps import run_board_distance_supervision_on_modal as distance_launcher
from modal_apps import run_board_seam_exposure_on_modal as launcher
from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, append_pending_launch_row, compute_budget_check, parse_budget_caps

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "board_seam_exposure_8x8.yaml"
CONTAINER_USD_PER_SECOND = 0.000583 + 2 * 0.0000131 + 8 * 0.00000222
CLEAN = {"git_commit": "0" * 40, "git_tree_dirty": False, "git_dirty_paths": [], "git_untracked_paths": []}
DIRTY = {"git_commit": "0" * 40, "git_tree_dirty": True, "git_dirty_paths": ["x.py"], "git_untracked_paths": []}
BUDGET_ITEM = "board_seam_exposure"


def campaign_config(preregistered: bool = True) -> dict:
    """The real config with the freeze flag set as the test needs (independent of the file's current flag)."""
    config = yaml.safe_load(CONFIG_PATH.read_text())
    config["preregistered"] = preregistered
    return config


def ledger_copy(tmp_path, spent_usd: float = 0.0) -> Path:
    """A copy of the live ledger without any real `board_seam_exposure` rows; `spent_usd` adds a synthetic pending row."""
    path = tmp_path / f"COMPUTE_LEDGER_{spent_usd}.md"
    lines = COMPUTE_LEDGER_PATH.read_text().splitlines(keepends=True)
    path.write_text("".join(line for line in lines if not line.startswith("| 2026") or line.split(" | ")[1].strip() != BUDGET_ITEM))
    if spent_usd:
        append_pending_launch_row(BUDGET_ITEM, "earlier launch", "Modal / A100", spent_usd, ledger_path=path)
    return path


def prepare(tmp_path, mode="campaign", config=None, provenance=CLEAN, confirm=None, only="", max_containers=8, ledger_path=None):
    config = config or campaign_config()
    worst = launcher.estimate_summary(launcher.plan_board_seam_exposure_jobs(mode, config, only))["worst_case_total_usd"]
    return launcher.prepare_launch(
        mode=mode, config=config, only=only, max_containers=max_containers, provenance=provenance,
        confirm_estimate_usd=worst if confirm is None else confirm, ledger_path=ledger_path or ledger_copy(tmp_path),
        out=lambda _line: None)


def load_download_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "download_board_seam_exposure", REPO_ROOT / "scripts" / "download_board_seam_exposure_from_modal_volume.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_launcher_imports_only_modal_and_the_standard_library_at_module_level():
    tree = ast.parse((REPO_ROOT / "modal_apps" / "run_board_seam_exposure_on_modal.py").read_text())
    top_level = {alias.name.split(".")[0] for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    top_level |= {node.module.split(".")[0] for node in tree.body if isinstance(node, ast.ImportFrom)}
    assert top_level <= {"__future__", "dataclasses", "datetime", "fnmatch", "json", "math", "re", "sys", "time", "pathlib", "modal"}


def test_container_is_the_preregistration_07_and_14_container():
    for other in (map_forcing_launcher, distance_launcher):
        for name in ("BOARD_GPU", "CONTAINER_CPU_CORES", "CONTAINER_MEMORY_GIB", "ACCOUNT_GPU_CAP", "DEFAULT_MAX_CONTAINERS",
                     "RESULTS_VOLUME_NAME", "RESULTS_MOUNT", "EXCLUDED_FROM_CONTAINER"):
            assert getattr(launcher, name) == getattr(other, name), name
        assert launcher.pinned_requirements_for_board_container() == other.pinned_requirements_for_board_container()
        assert launcher.APP_NAME != other.APP_NAME and launcher.LAUNCH_RECORDS_DIR != other.LAUNCH_RECORDS_DIR
        assert launcher.MODE_SETTINGS["smoke"] == other.MODE_SETTINGS["smoke"]
    assert launcher.BOARD_GPU == "A100" and launcher.DEFAULT_MAX_CONTAINERS == 8
    assert launcher.container_usd_per_second() == pytest.approx(CONTAINER_USD_PER_SECOND) == pytest.approx(0.00062696)
    assert launcher.MODE_SETTINGS["campaign"]["timeout_minutes"] == map_forcing_launcher.MODE_SETTINGS["campaign"]["timeout_minutes"] == 22.0
    assert launcher.BUDGET_ITEM == BUDGET_ITEM == launcher.MODE_SETTINGS["campaign"]["budget_item"]
    assert launcher.LAUNCH_RECORDS_DIR == REPO_ROOT / "results" / "board_seam_exposure_launch_records"


def test_campaign_plan_is_51_cuda_runs_with_the_run_grids_names():
    config = campaign_config()
    jobs = launcher.plan_board_seam_exposure_jobs("campaign", config)
    names = [job["run_name"] for job in jobs]
    assert len(jobs) == 51 and len(set(names)) == 51
    assert sum(job["seam_share"] == "uniform" for job in jobs) == 21 and sum(job["hold_out_level"] == "control" for job in jobs) == 6
    assert {job["topology"] for job in jobs} == {"mobius", "klein_bottle", "cylinder", "torus"}
    assert "mobius__uniform__heldout4__seed0" not in names  # the existing pre-registration 07 models; not rerun
    for job in jobs:
        level = job["hold_out_level"]
        assert job["run_name"] == f"{job['topology']}__{job['seam_share']}__{'control' if level == 'control' else f'heldout{level}'}__seed{job['seed']}"
        assert job["run_directory_on_volume"] == f"board_runs/board_seam_exposure_8x8/{job['run_name']}"
        argv = job["argv"]
        assert argv[argv.index("--config") + 1] == "/root/configs/board_seam_exposure_8x8.yaml"
        assert argv[argv.index("--device") + 1] == "cuda" and argv[argv.index("--results-root") + 1] == "/results/board_runs"
        assert (argv[argv.index("--topology") + 1], argv[argv.index("--seam-share") + 1], argv[argv.index("--hold-out-level") + 1],
                argv[argv.index("--seed") + 1]) == (job["topology"], job["seam_share"], str(level), str(job["seed"]))
        assert "--smoke-test" not in argv and "--skip-geometry" not in argv and "--metric" not in argv
        assert job["budget_item"] == BUDGET_ITEM and job["seed"] in (0, 1, 2)
    # --only: a single timing run, or a pattern
    single = launcher.plan_board_seam_exposure_jobs("campaign", config, "mobius__seam_biased_w8__heldout4__seed0")
    assert [job["run_name"] for job in single] == ["mobius__seam_biased_w8__heldout4__seed0"]
    controls = launcher.plan_board_seam_exposure_jobs("campaign", config, "*__control__seed1")
    assert [job["run_name"] for job in controls] == ["cylinder__seam_biased_w8__control__seed1", "torus__seam_biased_w8__control__seed1"]
    with pytest.raises(SystemExit, match="matched no run"):
        launcher.plan_board_seam_exposure_jobs("campaign", config, "mobius__uniform__heldout4__*")
    with pytest.raises(ValueError):
        launcher.plan_board_seam_exposure_jobs("stage_1", config)


def test_smoke_plan_is_one_biased_twisted_cell_and_one_uniform_low_hold_out_cell_on_the_smoke_item():
    smoke = launcher.plan_board_seam_exposure_jobs("smoke", campaign_config(preregistered=False))
    assert [(job["topology"], job["seam_share"], job["hold_out_level"], job["seed"]) for job in smoke] == \
        [("klein_bottle", "seam_biased_w8", 4, 0), ("mobius", "uniform", 0, 0)]
    campaign_names = {job["run_name"] for job in launcher.plan_board_seam_exposure_jobs("campaign", campaign_config())}
    for job in smoke:
        assert "--smoke-test" in job["argv"] and job["budget_item"] == "smoke" and job["run_name"] in campaign_names
        assert job["run_directory_on_volume"] == f"board_runs/smoke_tests/board_seam_exposure_8x8_SMOKE_TEST/{job['run_name']}"
    assert launcher.mode_for() == "campaign" and launcher.mode_for(smoke_test=True) == "smoke"
    with pytest.raises(SystemExit, match="campaign runs only"):
        launcher.plan_board_seam_exposure_jobs("smoke", campaign_config(), "mobius__*")


def test_estimates_and_the_board_seam_exposure_budget_item():
    config = campaign_config()
    campaign = launcher.estimate_summary(launcher.plan_board_seam_exposure_jobs("campaign", config))
    smoke = launcher.estimate_summary(launcher.plan_board_seam_exposure_jobs("smoke", config))
    single = launcher.estimate_summary(launcher.plan_board_seam_exposure_jobs("campaign", config, "mobius__uniform__heldout2__seed0"))
    assert campaign["worst_case_total_usd"] == round(51 * 22 * 60 * CONTAINER_USD_PER_SECOND, 2) == 42.21
    assert campaign["typical_total_usd"] == round(51 * 457 * CONTAINER_USD_PER_SECOND, 2) == 14.61 and smoke["worst_case_total_usd"] == 0.38 and single["worst_case_total_usd"] == 0.83
    assert (campaign["runs"], campaign["waves"], campaign["max_containers"]) == (51, 7, 8)
    # Spec, Revision 1: worst case 51 x 22 min = $42.21, typical about $14.6 at 457 s per run; cap $43, allocated ~$15
    assert campaign["typical_total_usd"] <= 15.0
    caps = parse_budget_caps(COMPUTE_LEDGER_PATH.read_text())
    assert caps[BUDGET_ITEM] == 43.0 and campaign["worst_case_total_usd"] <= caps[BUDGET_ITEM]
    assert caps["board_distance"] == 45.0 and caps["smoke"] == 5.0  # the other items are untouched
    check = compute_budget_check(BUDGET_ITEM, 0.83)  # the live ledger knows the item
    assert check.item_cap_usd == 43.0
    lines = launcher.estimate_lines(launcher.plan_board_seam_exposure_jobs("campaign", config))
    assert any("7 wave(s) of <= 8 containers" in line for line in lines)
    assert any("WORST-CASE ESTIMATE: $42.21" in line for line in lines) and any("TYPICAL ESTIMATE:    $14.61" in line for line in lines)


def test_campaign_launch_is_ready_with_the_exact_worst_case_and_fits_the_cap_after_a_timing_run(tmp_path):
    prepared = prepare(tmp_path)
    assert prepared.mode == "campaign" and len(prepared.jobs) == 51 and prepared.estimate["worst_case_total_usd"] == 42.21
    assert prepared.budget.item == BUDGET_ITEM and prepared.budget.violations == []
    for wrong in (42.20, 0.0, 14.01):
        with pytest.raises(SystemExit, match="--confirm-estimate-usd 42.21"):
            prepare(tmp_path, confirm=wrong)
    timing = prepare(tmp_path, only="mobius__seam_biased_w8__heldout4__seed0")
    assert len(timing.jobs) == 1 and timing.estimate["worst_case_total_usd"] == 0.83
    # After the timing run its ledger row must carry the actual cost: with the row still at its worst case ($0.83) the
    # full campaign ($42.21) would exceed the $43 cap; at a typical actual cost (about $0.35) it fits.
    with pytest.raises(SystemExit, match="budget guard"):
        prepare(tmp_path, ledger_path=ledger_copy(tmp_path, spent_usd=0.83))
    assert prepare(tmp_path, ledger_path=ledger_copy(tmp_path, spent_usd=0.35)).budget.violations == []


def test_refusals_draft_config_dirty_tree_container_cap_and_budget(tmp_path):
    draft = campaign_config(preregistered=False)  # a draft copy: the campaign must be refused, smoke runs allowed
    with pytest.raises(SystemExit, match="preregistered: false"):
        prepare(tmp_path, config=draft)
    with pytest.raises(SystemExit, match="preregistered: false"):
        prepare(tmp_path, config=draft, only="mobius__uniform__heldout2__seed0")
    assert prepare(tmp_path, mode="smoke", config=draft, provenance=DIRTY).mode == "smoke"  # smoke runs are allowed
    with pytest.raises(SystemExit, match="dirty"):
        prepare(tmp_path, provenance=DIRTY)
    for cap in (0, 11):
        with pytest.raises(SystemExit, match="max-containers"):
            prepare(tmp_path, max_containers=cap)
    with pytest.raises(SystemExit, match="budget guard"):
        prepare(tmp_path, ledger_path=ledger_copy(tmp_path, spent_usd=5.0))
    without_item = tmp_path / "ledger_without_item.md"
    without_item.write_text("".join(line for line in COMPUTE_LEDGER_PATH.read_text().splitlines(keepends=True)
                                    if not line.startswith(f"| `{BUDGET_ITEM}`")))
    with pytest.raises(SystemExit, match="unknown budget item"):
        prepare(tmp_path, ledger_path=without_item)


def test_result_lines_print_timing_only():
    job = launcher.plan_board_seam_exposure_jobs("campaign", campaign_config())[0]
    lines = []
    launcher.print_result_line({"run_name": job["run_name"], "status": "completed", "wall_clock_seconds": 600.0,
                                "training_runtime_seconds": 500.0}, job, out=lines.append)
    assert lines == ["  mobius__uniform__heldout2__seed0: completed, 10.00 min wall clock"]
    lines.clear()
    launcher.print_result_line({"run_name": job["run_name"], "status": "completed", "wall_clock_seconds": 23 * 60.0}, job, out=lines.append)
    assert len(lines) == 2 and "WARNING" in lines[1]
    assert {launcher.launch_record_suffix(mode) for mode in launcher.MODES} == {"", "_SMOKE_TEST"}


def test_download_plan_matches_the_launcher(tmp_path):
    downloader = load_download_script()
    config = campaign_config()
    entries = downloader.plan_downloads(config, results_root=tmp_path)
    assert len(entries) == 51 * (5 + 2)
    assert {entry["remote"].rsplit("/", 1)[0] for entry in entries} == \
        {job["run_directory_on_volume"] for job in launcher.plan_board_seam_exposure_jobs("campaign", config)}
    assert all(entry["local"].parent == tmp_path / "board_seam_exposure_8x8" / entry["run"] for entry in entries)
    assert sum(entry["remote"].endswith("/node_representations") and entry["kind"] == "folder" for entry in entries) == 51
    assert not any("checkpoints" in entry["remote"] or "distance_predictions" in entry["remote"] for entry in entries)
    assert sum("checkpoints" in entry["remote"] for entry in downloader.plan_downloads(config, include_checkpoints=True, results_root=tmp_path)) == 51
    smoke = downloader.plan_downloads(config, smoke_test=True, results_root=tmp_path)
    assert {entry["remote"].rsplit("/", 1)[0] for entry in smoke} == \
        {job["run_directory_on_volume"] for job in launcher.plan_board_seam_exposure_jobs("smoke", config)}
    assert all(entry["local"].parents[1] == tmp_path / "board_seam_exposure_8x8_SMOKE_TEST" for entry in smoke)
    assert downloader.SMOKE_TEST_CONDITIONS == launcher.SMOKE_TEST_CONDITIONS


def test_download_skips_unfinished_runs(tmp_path):
    import subprocess

    downloader = load_download_script()

    def fake_modal(arguments):
        remote, local = arguments[-2], Path(arguments[-1])
        if "/torus__seam_biased_w8__control__seed1/" in remote:
            raise subprocess.CalledProcessError(1, "modal", stderr="not found")
        if remote.endswith(("node_representations", "persistence_diagrams")):
            (local / Path(remote).name).mkdir(parents=True, exist_ok=True)
            (local / Path(remote).name / "step_000000.npz").write_bytes(b"x")
        else:
            local.write_text("{}")

    entries = [entry for entry in downloader.plan_downloads(campaign_config(), results_root=tmp_path)
               if entry["run"].startswith("torus__seam_biased_w8__control__seed")]
    outcome = downloader.download(entries, runner=fake_modal)
    assert outcome["missing_runs"] == ["torus__seam_biased_w8__control__seed1"]
    assert outcome["fetched_files_by_run"] == {"torus__seam_biased_w8__control__seed0": 7, "torus__seam_biased_w8__control__seed2": 7}
    assert (tmp_path / "board_seam_exposure_8x8" / "torus__seam_biased_w8__control__seed0" / "node_representations" / "step_000000.npz").exists()
