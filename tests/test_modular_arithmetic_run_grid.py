"""The pre-registration 04 run grid (configs/modular_arithmetic_run_grid.yaml) and the launch safeguards in
modal_apps/run_modular_arithmetic_on_modal.py. Nothing here contacts Modal."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import fields
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from modal_apps import run_gate_on_modal as gate_app
from modal_apps import run_modular_arithmetic_on_modal as modular_app
from src.training.finetune_gpt2_modular_arithmetic import ModularRunConfig
from src.utils.modal_budget_guard import compute_budget_check, parse_budget_caps, COMPUTE_LEDGER_PATH
from src.utils.modular_arithmetic_run_settings import (
    MODAL_TIMING_SMOKE_OVERRIDES,
    PREREGISTRATION_04_SETTINGS,
    STARTING_LEARNING_RATES,
)


@pytest.fixture(scope="module")
def grid():
    return modular_app.load_modular_run_grid()


def test_grid_expands_to_the_20_runs_of_cost_option_c2(grid):
    assert grid["cost_option"] == "C2"
    runs = modular_app.expand_modular_run_grid(grid)
    assert len(runs) == 20
    counts = Counter((r["arm"], r["method"]) for r in runs)
    assert counts == {**{("mod13", m): 3 for m in ("lora4", "lora16", "lora64", "full")},
                      **{(arm, m): 2 for arm in ("plain_addition", "scrambled_table") for m in ("lora16", "full")}}
    assert {r["config"]["seed"] for r in runs if r["arm"] == "mod13"} == {0, 1, 2}
    assert {r["config"]["seed"] for r in runs if r["arm"] != "mod13"} == {0, 1}
    assert "main__mod13__lora64__seed2" in {r["run_name"] for r in runs}


def test_every_run_config_is_a_valid_modular_run_config_with_the_c2_settings(grid):
    field_names = {f.name for f in fields(ModularRunConfig)}
    for run in modular_app.expand_modular_run_grid(grid):
        assert set(run["config"]) <= field_names
        ModularRunConfig(**run["config"])
        for key, value in PREREGISTRATION_04_SETTINGS.items():
            assert run["config"][key] == value
        assert run["config"]["num_steps"] == 3000 and run["config"]["weight_decay"] == 0.1  # David, at the freeze
        assert run["config"]["held_out_train_frames_scored"] == 4
        assert run["config"]["checkpoint_segments"] == [[200, 10], [500, 25], [None, 200]]
        assert run["config"]["save_weights_every_checkpoint"] and run["config"]["extra"]["cost_option"] == "C2"


def test_c4_is_a_one_flag_fallback_with_2000_steps(grid):
    import copy

    c4 = copy.deepcopy(grid)
    c4["cost_option"] = "C4"
    runs_c2, runs_c4 = modular_app.expand_modular_run_grid(grid), modular_app.expand_modular_run_grid(c4)
    assert [r["run_name"] for r in runs_c2] == [r["run_name"] for r in runs_c4]
    for r2, r4 in zip(runs_c2, runs_c4):
        assert r4["config"] == {**r2["config"], "num_steps": 2000, "extra": {**r2["config"]["extra"], "cost_option": "C4"}}
    worst_c2 = gate_app.total_estimate_usd(runs_c2, worst_case=True)
    worst_c4 = gate_app.total_estimate_usd(runs_c4, worst_case=True)
    assert worst_c4 < worst_c2 <= 40.0  # both fit the counterfactual cap; C2 $16.76, C4 about $13.3 (estimates)


def test_grid_minutes_are_the_smoke_test_rates_plus_the_metric_estimate(grid):
    import json

    measured = json.loads((REPO_ROOT / "results" / "modular_arithmetic_cost_estimate" / "measured_minutes_per_run.json").read_text())
    for option in ("C2", "C4"):
        for family in ("lora", "full"):
            assert grid["expected_minutes_per_run"][option][family] == measured[option][family]["typical_minutes"]
            assert grid["worst_case_minutes_per_run"][option][family] == measured[option][family]["worst_case_minutes"]
            assert grid["worst_case_minutes_per_run"][option][family] == pytest.approx(
                1.5 * grid["expected_minutes_per_run"][option][family], abs=0.011)
    record = json.loads((REPO_ROOT / "results" / "modular_arithmetic_launch_records" / "20261129T193650Z_SMOKE_TEST.json").read_text())
    smoke = record["extrapolated_full_runs"]
    assert measured["C2"]["lora"]["training_minutes_measured_rates"] == pytest.approx(
        smoke["main__mod13__lora16__seed0_SMOKE_TEST"]["minutes"])  # ~10.8 min, the launch record's extrapolation
    assert measured["C2"]["full"]["training_minutes_measured_rates"] == pytest.approx(
        smoke["main__scrambled_table__full__seed0_SMOKE_TEST"]["minutes"])  # ~13.1 min


def test_learning_rates_are_the_gates_months_selection(grid):
    months = gate_app.load_gate_run_grid()["selected_learning_rates"]["months"]
    gate_by_method = {"lora4": months["T-lora4"], "lora16": months["T-lora16"], "lora64": months["T-lora64"],
                      "full": months["T-full"]}
    assert {m: float(v) for m, v in gate_by_method.items()} == STARTING_LEARNING_RATES
    for run in modular_app.expand_modular_run_grid(grid):
        assert run["config"]["learning_rate"] == STARTING_LEARNING_RATES[run["method"]]


def test_lora_ranks_and_alpha_follow_the_gate(grid):
    ranks = {name: spec["lora_rank"] for name, spec in grid["methods"].items()}
    assert ranks == {"lora4": 4, "lora16": 16, "lora64": 64, "full": None}


def test_smoke_plan_is_two_short_timing_runs_on_the_smoke_budget(grid):
    runs = modular_app.plan_modular_launch(grid, smoke_test=True, only="")
    assert [r["run_name"] for r in runs] == ["main__mod13__lora16__seed0_SMOKE_TEST", "main__scrambled_table__full__seed0_SMOKE_TEST"]
    for run in runs:
        assert run["budget_item"] == "smoke" and run["config"]["run_name"] == run["run_name"]
        for key, value in MODAL_TIMING_SMOKE_OVERRIDES.items():
            assert run["config"][key] == value
        # a timing run keeps the real batch, every scoring statement, the geometry and the weights
        assert run["config"]["max_statements_per_scoring_set"] is None and run["config"]["relation_examples_per_batch"] == 24
        assert run["config"]["save_weights_every_checkpoint"]
        ModularRunConfig(**run["config"])
    assert {r["config"]["method"] for r in runs} == {"lora", "full"}  # both weight-saving paths
    worst = gate_app.total_estimate_usd(runs, worst_case=True)
    assert worst == pytest.approx(2 * 3.0 * 60 * 0.000583, abs=0.01)
    assert modular_app.SMOKE_TEST_TIMEOUT_SECONDS >= 60 * grid["smoke_test"]["expected_minutes_per_run"]


def test_timing_extrapolation_from_a_smoke_run():
    timing = [
        {"step": 0, "seconds_training_since_last_checkpoint": 0.0, "seconds_behaviour": 3.0, "seconds_geometry": 2.0, "seconds_weights": 0.0},
        {"step": 10, "seconds_training_since_last_checkpoint": 1.0, "seconds_behaviour": 3.0, "seconds_geometry": 2.0, "seconds_weights": 4.0},
        {"step": 20, "seconds_training_since_last_checkpoint": 1.0, "seconds_behaviour": 3.0, "seconds_geometry": 2.0, "seconds_weights": 4.0},
    ]
    in_run = 2.0 + 15.0 + 8.0
    result = modular_app.extrapolate_full_run_minutes(timing, total_seconds=in_run + 5.0, wall_clock_seconds=in_run + 25.0,
                                                      num_steps=3000, num_checkpoints=58)
    assert result["seconds_per_step"] == pytest.approx(0.1) and result["seconds_per_checkpoint"] == pytest.approx(5.0)
    assert result["seconds_per_weight_save"] == pytest.approx(4.0) and result["overhead_seconds"] == pytest.approx(25.0)
    assert result["minutes"] == pytest.approx((300 + 290 + 228 + 25) / 60)
    # in-container metrics (decision 8): 6 s over 3 checkpoints -> 2 s per checkpoint, no longer counted as overhead
    with_metrics = modular_app.extrapolate_full_run_minutes(timing, total_seconds=in_run + 5.0,
                                                            wall_clock_seconds=in_run + 31.0, num_steps=3000,
                                                            num_checkpoints=58, metrics_seconds=6.0)
    assert with_metrics["overhead_seconds"] == pytest.approx(25.0)
    assert with_metrics["minutes"] == pytest.approx((300 + 290 + 228 + 25 + 58 * 2.0) / 60)


class _FakeVolume:
    def __init__(self):
        self.commits = 0

    def commit(self):
        self.commits += 1


def _synthetic_run_directory(directory: Path) -> None:
    import json

    import numpy as np

    rng = np.random.default_rng(0)
    sites = np.array(["blocks.0.hook_resid_pre"] + [f"blocks.{i}.hook_resid_post" for i in range(12)])
    records = []
    for step in (0, 10, 20):
        np.savez(directory / f"geometry_step{step:05d}.npz", site_names=sites,
                 number_activations=rng.normal(size=(13, 13, 24, 32)).astype(np.float32),
                 number_activations_task_context=rng.normal(size=(13, 13, 16, 32)).astype(np.float32))
        records.append({"step": step, "exact_match__trained_facts__test_frames": 0.5,
                        "exact_match__held_out_facts__train_frames__sum_wraps": 0.1,
                        "exact_match__held_out_facts__train_frames__sum_does_not_wrap": 0.1})
    (directory / "behaviour_by_checkpoint.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_metrics_are_computed_in_the_container_and_failures_are_reported_not_raised(tmp_path, monkeypatch):
    fake = _FakeVolume()
    monkeypatch.setattr(modular_app, "results_volume", fake)  # never touches Modal
    _synthetic_run_directory(tmp_path)
    status = modular_app._compute_metrics_and_summary_in_container(tmp_path)
    assert status["metrics_status"] == "completed" and status["metrics_checkpoints"] == 3 and fake.commits == 1
    assert (tmp_path / modular_app.METRICS_FILENAME).is_file() and (tmp_path / modular_app.RUN_SUMMARY_FILENAME).is_file()
    assert set(status) == {"metrics_status", "metrics_checkpoints", "metrics_seconds"}  # no metric values returned
    import json

    metrics = [json.loads(line) for line in (tmp_path / modular_app.METRICS_FILENAME).read_text().splitlines()]
    assert all("min_probe_error_degrees" not in r["primary_site__task_context"] for r in metrics)  # Amendment 1
    broken = tmp_path / "broken"
    broken.mkdir()
    status = modular_app._compute_metrics_and_summary_in_container(broken)  # no behaviour log -> fails
    assert status["metrics_status"] == "failed" and "metrics_error" in status and fake.commits == 2
    assert not (broken / modular_app.METRICS_FILENAME).exists()


def test_frozen_grid_accepts_the_main_launch_and_a_draft_grid_would_refuse(grid):
    import copy

    assert grid["preregistered"] is True  # frozen 2026-11-29 (approved by David)
    modular_app.refuse_unless_preregistered(grid, smoke_test=False)  # accepted
    assert len(modular_app.plan_modular_launch(grid, smoke_test=False, only="main__*")) == 20
    draft = copy.deepcopy(grid)
    draft["preregistered"] = False
    with pytest.raises(SystemExit, match="DRAFT"):
        modular_app.refuse_unless_preregistered(draft, smoke_test=False)
    modular_app.refuse_unless_preregistered(draft, smoke_test=True)  # smoke tests are always allowed


def test_budget_item_is_the_counterfactual_allocation_and_its_cap_bounds_the_worst_case(grid):
    caps = parse_budget_caps(Path(COMPUTE_LEDGER_PATH).read_text())
    assert grid["budget_item"] == "counterfactual" and caps["counterfactual"] == 40.0
    worst_case = gate_app.total_estimate_usd(modular_app.plan_modular_launch(grid, smoke_test=False, only=""), worst_case=True)
    check = compute_budget_check("counterfactual", worst_case)
    assert check.item_cap_usd == 40.0
    assert worst_case <= 40.0  # the grid's worst case fits the item's hard cap
    over_cap = compute_budget_check("counterfactual", 40.0 - check.spent_on_item_usd + 0.01)
    assert over_cap.violations  # the guard refuses anything past the cap


def test_launcher_refuses_an_unknown_budget_item():
    with pytest.raises(ValueError, match="unknown budget item"):
        compute_budget_check("modular_formation", 1.0)


def test_estimate_needs_no_modal_and_worst_case_covers_typical(grid):
    summary = gate_app.estimate_summary(modular_app.plan_modular_launch(grid, smoke_test=False, only=""))
    assert summary["runs"] == 20 and summary["worst_case_total_usd"] >= summary["total_usd"] > 0
    for option in ("C2", "C4"):
        assert modular_app.FULL_RUN_TIMEOUT_SECONDS >= 60 * max(grid["worst_case_minutes_per_run"][option].values())
    assert grid["gpu"] == modular_app.MODULAR_GPU == gate_app.GATE_GPU


def test_wall_clock_estimate_runs_20_runs_in_waves_of_8(grid):
    assert modular_app.MAX_CONCURRENT_CONTAINERS == 8  # <= the account-wide limit of 10 GPUs (COMPUTE_LEDGER.md)
    toy = [{"expected_minutes": 10.0, "worst_case_minutes": 15.0} for _ in range(20)]
    assert modular_app.estimated_wall_clock_minutes(toy) == pytest.approx(30.0)  # waves of 8, 8, 4
    assert modular_app.estimated_wall_clock_minutes(toy, worst_case=True) == pytest.approx(45.0)
    assert modular_app.estimated_wall_clock_minutes(toy, max_containers=10) == pytest.approx(20.0)
    mixed = [{"expected_minutes": m, "worst_case_minutes": m} for m in [20.0] + [5.0] * 8]
    assert modular_app.estimated_wall_clock_minutes(mixed) == pytest.approx(20.0)  # the long run overlaps the rest
    runs = modular_app.plan_modular_launch(grid, smoke_test=False, only="main__*")
    assert len(runs) == 20
    longest = max(r["expected_minutes"] for r in runs)
    assert 2 * min(r["expected_minutes"] for r in runs) <= modular_app.estimated_wall_clock_minutes(runs) <= 3 * longest
    assert "waves" not in modular_app.wall_clock_line(runs) and "10 GPUs" in modular_app.wall_clock_line(runs)


def test_only_patterns_select_runs(grid):
    runs = modular_app.plan_modular_launch(grid, smoke_test=False, only="main__mod13__*")
    assert len(runs) == 12 and all(r["arm"] == "mod13" for r in runs)
    with pytest.raises(SystemExit):
        modular_app.plan_modular_launch(grid, smoke_test=False, only="no_such_run*")


def test_launcher_imports_only_modal_and_the_standard_library_at_module_level():
    tree = ast.parse(Path(modular_app.__file__).read_text())
    allowed = {"__future__", "copy", "dataclasses", "datetime", "json", "sys", "time", "pathlib", "modal"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert {alias.name.split(".")[0] for alias in node.names} <= allowed
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed
