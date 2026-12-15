"""Pre-registration 12 (DRAFT), stage 0b: the p rule, and the pilot grid as the launcher expands it."""

from __future__ import annotations

from src.analysis.intervention_critical_fraction_pilot import EM_CF_METRIC, select_critical_fraction


def _run(final_value, early_peak=None):
    records = [{"step": 0, EM_CF_METRIC: 0.0}, {"step": 400, EM_CF_METRIC: early_peak or 0.1}]
    return records + ([{"step": 800, EM_CF_METRIC: final_value}] if final_value is not None else [])


def test_the_smallest_qualifying_fraction_is_chosen():
    decision = select_critical_fraction({0.05: _run(0.4), 0.10: _run(0.65), 0.20: _run(0.9)})
    assert decision["outcome"] == "SELECTED" and decision["critical_fraction"] == 0.10


def test_an_early_peak_does_not_count_and_none_reaches():
    decision = select_critical_fraction({0.05: _run(0.3, early_peak=0.7), 0.10: _run(0.5), 0.20: _run(0.59)})
    assert decision["outcome"] == "NONE_REACHES" and decision["critical_fraction"] is None


def test_a_missing_smaller_run_blocks_the_decision():
    decision = select_critical_fraction({0.05: None, 0.10: _run(0.9), 0.20: _run(0.9)})
    assert decision["outcome"] == "INCOMPLETE" and decision["blocked_by"] == 0.05


def test_the_pilot_grid_expands_to_the_preregistered_settings():
    from modal_apps.run_gate_on_modal import load_gate_run_grid, plan_gate_launch, refuse_draft_grid

    grid = load_gate_run_grid("configs/training_time_interventions_grid.yaml")
    runs = plan_gate_launch(grid, False, "p_pilot__*")
    assert [r["config"]["critical_fraction"] for r in runs] == [0.05, 0.10, 0.20]
    for run in runs:
        config = run["config"]
        assert (config["num_steps"], config["early_stopping"], config["lora_rank"]) == (800, False, 16)
        assert config["disable_dropout"] and config["save_training_state"] and config["save_weights_every_evaluation"]
        assert config["checkpoint_segments"] == [[200, 10], [None, 50]] and config["intervention"] is None if "intervention" in config else True
    # The grid is frozen for E1 + D3 since 2026-12-06; the draft rule is tested on a draft copy of it.
    draft = {**grid, "preregistered": False}
    refuse_draft_grid(draft, False, runs)  # the pilot may launch before the freeze; nothing else may
    import pytest

    with pytest.raises(SystemExit):
        refuse_draft_grid(draft, False, [{**runs[0], "phase": "stage1"}])
