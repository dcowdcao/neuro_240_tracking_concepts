"""Pre-registration 09: configs/gate_dense_timing_grid.yaml through the gate launcher (modal_apps/run_gate_on_modal.py).
No Modal call: only the planning / estimate functions are exercised."""

from __future__ import annotations

import copy
from collections import Counter

import pytest

from modal_apps.run_gate_on_modal import (
    ALLOWED_BLOCK_CONFIG_OVERRIDES,
    MAX_CONCURRENT_CONTAINERS,
    NUM_STEPS_FROM_MATCHED_TREATMENT,
    estimate_summary,
    expand_gate_run_grid,
    load_gate_run_grid,
    plan_gate_launch,
    refuse_draft_grid,
)
from src.utils.modal_wall_clock import estimated_wall_clock_minutes

DENSE_GRID = "configs/gate_dense_timing_grid.yaml"
MAIN_GRID = "configs/gate_run_grid.yaml"
# The only config keys in which a dense run may differ from its main seeds-phase twin.
SCHEDULE_KEYS = ALLOWED_BLOCK_CONFIG_OVERRIDES | {"run_name", "extra"}


@pytest.fixture(scope="module")
def dense_runs():
    return expand_gate_run_grid(load_gate_run_grid(DENSE_GRID))


@pytest.fixture(scope="module")
def main_runs_by_name():
    return {r["run_name"]: r for r in expand_gate_run_grid(load_gate_run_grid(MAIN_GRID))}


def test_dense_grid_has_the_22_preregistered_runs(dense_runs):
    assert len(dense_runs) == 22
    assert {r["phase"] for r in dense_runs} == {"dense_timing"}
    keys = Counter((r["condition"], r["config"]["extra"]["arm_label"]) for r in dense_runs)
    assert keys == {**{(c, "april_august"): 3 for c in ("T-lora4", "T-lora16", "T-lora64", "T-full")},
                    **{(c, "tuesday_friday"): 3 for c in ("T-lora16", "T-full")},
                    **{(c, "months"): 2 for c in ("NC-true-full", "NC-true-lora64")}}
    assert all(r["config"]["seed"] in (0, 1, 2) for r in dense_runs)
    assert {r["config"]["seed"] for r in dense_runs if r["condition"].startswith("NC-")} == {0, 1}


def test_every_dense_run_uses_its_main_seeds_twin_protocol(dense_runs, main_runs_by_name):
    """Same LR, loss, batch, data, early-stopping rule, warmup, seed as seeds__<same name>; only the schedule differs."""
    for run in dense_runs:
        twin = main_runs_by_name[run["run_name"].replace("dense_timing__", "seeds__", 1)]
        differing = {k for k in set(run["config"]) | set(twin["config"]) if run["config"].get(k) != twin["config"].get(k)}
        assert differing <= SCHEDULE_KEYS | ({"early_stopping"} if run["condition"].startswith("NC-") else set()), (
            run["run_name"], differing)
        assert run["config"]["learning_rate"] == twin["config"]["learning_rate"]
        assert run["config"]["learning_rate"] != "SELECTED_FROM_SWEEP"
        assert run["budget_item"] == "gate"


def test_dense_schedule_and_step_cap(dense_runs):
    for run in dense_runs:
        config = run["config"]
        assert config["checkpoint_segments"] == [[200, 10], [500, 25], [None, 50]]
        assert config["early_stopping_eval_every_steps"] == 100 == config["eval_every_steps"]
        assert config["geometry_every_steps"] is None and config["save_weights_every_evaluation"] is True
        assert config["save_full_weights_with_tied_storage_once"] is True
        if run["condition"].startswith("T-"):
            assert config["early_stopping"] is True and config["num_steps"] == 1200
            assert config["early_stopping_patience_evaluations"] == 5 and config["early_stopping_min_steps"] == 200
        else:  # fixed-length controls: no matched-treatment lookup, so no volume read at launch
            assert config["early_stopping"] is False and config["num_steps"] == 700
            assert config["num_steps"] != NUM_STEPS_FROM_MATCHED_TREATMENT
            assert "matched_treatment_run" not in config["extra"]


def test_grid_minutes_match_the_cost_script(dense_runs):
    from scripts.estimate_gate_dense_timing_cost import PROPOSED_STEP_CAP, price_blocks, proposed_blocks

    priced = price_blocks(proposed_blocks(), PROPOSED_STEP_CAP)
    assert priced["billing_margin"] == 1.21 and priced["totals"]["runs"] == 22
    minutes = {(block["block"].split()[0], condition): v for block in priced["blocks"]
               for condition, v in block["conditions"].items()}
    for run in dense_runs:
        label = run["config"]["extra"]["arm_label"]
        expected = minutes[(label, run["condition"])]
        assert run["expected_minutes"] == pytest.approx(expected["expected_minutes"], abs=0.006)
        assert run["worst_case_minutes"] == pytest.approx(expected["worst_case_minutes"], abs=0.006)


def test_launch_estimate_is_under_the_target(dense_runs):
    summary = estimate_summary(dense_runs)
    assert summary["runs"] == 22
    assert summary["worst_case_total_usd"] <= 12.0 and summary["total_usd"] <= 10.0
    assert MAX_CONCURRENT_CONTAINERS <= 10  # the account-wide GPU limit (COMPUTE_LEDGER.md)
    assert estimated_wall_clock_minutes(dense_runs, MAX_CONCURRENT_CONTAINERS, worst_case=True) < 60


def test_draft_grid_refuses_real_launches_but_allows_smoke():
    # The real grid is frozen (pre-registration 09, 2026-11-30); the refusal is tested on a draft copy of it.
    frozen = load_gate_run_grid(DENSE_GRID)
    assert frozen["preregistered"] is True
    refuse_draft_grid(frozen, smoke_test=False)
    draft = dict(frozen, preregistered=False)
    with pytest.raises(SystemExit, match="DRAFT"):
        refuse_draft_grid(draft, smoke_test=False)
    refuse_draft_grid(draft, smoke_test=True)
    refuse_draft_grid(load_gate_run_grid(MAIN_GRID), smoke_test=False)  # main grid: no `preregistered` key


def test_smoke_plan_exercises_the_dense_path():
    smoke = plan_gate_launch(load_gate_run_grid(DENSE_GRID), smoke_test=True, only="")
    assert [r["run_name"] for r in smoke] == ["dense_timing__T-lora16__april_august__seed0_SMOKE_TEST",
                                              "dense_timing__NC-true-full__months__seed0_SMOKE_TEST"]
    for run in smoke:
        assert run["budget_item"] == "smoke" and run["config"]["num_steps"] == 12
        assert run["config"]["checkpoint_segments"] == [[4, 2], [None, 4]]
        assert run["config"]["early_stopping_eval_every_steps"] == 4 and run["config"]["geometry_every_steps"] is None


def test_inherited_keys_come_from_the_main_grid():
    dense, main = load_gate_run_grid(DENSE_GRID), load_gate_run_grid(MAIN_GRID)
    for key in ("conditions", "selected_learning_rates", "shared_run_config", "protocol", "gpu"):
        assert dense[key] == main[key]
    assert "inherit_from" not in main


def test_block_overrides_outside_the_schedule_are_refused():
    grid = copy.deepcopy(load_gate_run_grid(DENSE_GRID))
    grid["phases"]["dense_timing"][0]["config_overrides"] = {**grid["phases"]["dense_timing"][0]["config_overrides"],
                                                             "learning_rate": 1e-2}
    with pytest.raises(ValueError, match="config_overrides may only set"):
        expand_gate_run_grid(grid)


def test_wall_clock_respects_the_account_limit():
    runs = [{"expected_minutes": 10.0, "worst_case_minutes": 20.0}] * 9
    assert estimated_wall_clock_minutes(runs, 8) == 20.0  # 8 in parallel, then 1
    assert estimated_wall_clock_minutes(runs, 8, worst_case=True) == 40.0
    with pytest.raises(ValueError):
        estimated_wall_clock_minutes(runs, 11)
