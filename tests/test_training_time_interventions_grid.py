"""Pre-registration 12, section 10 (frozen 2026-12-06 for E1 and D3): the stage-1 grid expands to the frozen settings."""

from __future__ import annotations

import pytest

from modal_apps.run_gate_on_modal import estimate_summary, load_gate_run_grid, plan_gate_launch, refuse_draft_grid
from src.interventions.training_interventions import InterventionSpec

GRID = "configs/training_time_interventions_grid.yaml"
STAGE_1 = "baseline__*,e1_calibration__*,d3__*"


@pytest.fixture(scope="module")
def stage_1_runs():
    return plan_gate_launch(load_gate_run_grid(GRID), False, STAGE_1)


def test_stage_1_has_the_frozen_runs(stage_1_runs):
    names = [r["run_name"] for r in stage_1_runs]
    assert len(names) == 18
    assert sum(n.startswith("baseline__") for n in names) == 3
    assert sum(n.startswith("e1_calibration__") and n.endswith("__seed0") for n in names) == 9
    assert sum(n.startswith("d3__") for n in names) == 6
    refuse_draft_grid(load_gate_run_grid(GRID), False, stage_1_runs)  # frozen: no refusal


def test_every_stage_1_run_uses_the_selected_mix_and_schedule(stage_1_runs):
    for run in stage_1_runs:
        config = run["config"]
        assert config["critical_fraction"] == 0.05  # the pilot's selection
        assert (config["num_steps"], config["early_stopping"], config["lora_rank"], config["swap_arm"]) == (
            800, False, 16, "april_august")
        assert config["disable_dropout"] and config["save_training_state"] and config["save_weights_every_evaluation"]
        assert config["checkpoint_segments"] == [[200, 10], [None, 50]] and config["geometry_every_steps"] is None
        assert config.get("resume_from_checkpoint") is None
        assert run["budget_item"] == "interventions" and run["gpu"] == "A100"


def test_e1_and_d3_settings(stage_1_runs):
    e1 = [r["config"] for r in stage_1_runs if r["run_name"].startswith("e1_calibration__")]
    pairs = {(c["intervention"]["concept_source"], c["intervention"]["target"]) for c in e1}
    assert pairs == {(s, t) for s in ("raw", "sae", "bsf") for t in (0.1, 0.01, 0.001)}
    for config in e1:
        spec = InterventionSpec(**config["intervention"])
        assert spec.kind == "expression_shaping" and spec.start_step == 0
        assert config["concept_direction_path"] == f"/results/intervention_concept_directions/{spec.concept_source}.pt"
    d3 = [InterventionSpec(**r["config"]["intervention"]) for r in stage_1_runs if r["run_name"].startswith("d3__")]
    assert sorted(s.injection_trigger for s in d3) == ["fixed"] * 3 + ["formation"] * 3
    for spec in d3:
        assert (spec.kind, spec.burst_steps, spec.burst_extra_rows, spec.formation_band) == (
            "geometry_aware_injection", 50, 4, 0.041)
        assert spec.injection_trigger == "formation" or spec.injection_fixed_step == 300
    baseline = [r["config"] for r in stage_1_runs if r["run_name"].startswith("baseline__")]
    assert all(c.get("intervention") is None for c in baseline)


def test_stage_1_estimate_fits_the_item_cap(stage_1_runs):
    summary = estimate_summary(stage_1_runs)
    assert summary["total_usd"] == pytest.approx(6.93) and summary["worst_case_total_usd"] == pytest.approx(9.13)
    assert summary["worst_case_total_usd"] < 40.0 - 1.58  # the interventions cap minus the pilot's spend
