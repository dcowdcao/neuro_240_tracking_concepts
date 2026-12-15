"""Pre-registration 13 (DRAFT), the mod-13 rerun: the 85%-trained held-out subset and the rerun grid."""

from __future__ import annotations

import pytest

import src.data.generate_modular_arithmetic_dataset as dataset

RERUN_GRID = "configs/modular_arithmetic_rerun_grid.yaml"


def test_the_subset_is_fixed_stratified_and_inside_prereg04s_held_out_pairs():
    subset = dataset.select_held_out_subset()
    assert subset == ((0, 5), (1, 3), (1, 8), (2, 5), (4, 4), (4, 5), (4, 6), (4, 12), (5, 5), (6, 9), (7, 8),
                      (7, 11), (8, 9), (9, 9), (10, 10))  # frozen before any pre-registration 13 run
    assert set(subset) <= set(dataset.HELD_OUT_UNORDERED_PAIRS)
    held_out = dataset.held_out_ordered_pairs("prereg13_85pct_trained")
    assert len(held_out) == 26 and sum(dataset.sum_wraps(a, b) for a, b in held_out) == 12
    assert dataset.training_coverage_problems(set(held_out)) == []
    assert dataset.held_out_ordered_pairs() == dataset.held_out_ordered_pairs("prereg04")  # pre-registration 04 unchanged
    with pytest.raises(ValueError):
        dataset.held_out_ordered_pairs("nope")


def test_the_dataset_tags_143_trained_and_26_held_out_facts():
    statements = dataset.build_arm_statements("mod13", held_out_set="prereg13_85pct_trained")
    trained = {(s.a, s.b) for s in statements if s.fact_split == "trained"}
    held_out = {(s.a, s.b) for s in statements if s.fact_split == "held_out"}
    assert (len(trained), len(held_out)) == (143, 26) and not trained & held_out


def test_the_rerun_grid_expands_and_gates_the_main_runs_on_the_selected_learning_rates():
    from modal_apps.run_modular_arithmetic_on_modal import expand_modular_run_grid, load_modular_run_grid, plan_modular_launch

    grid = load_modular_run_grid(RERUN_GRID)
    runs = {r["run_name"]: r for r in expand_modular_run_grid(grid)}
    sweep = [r for r in runs.values() if r["phase"] == "lr_sweep"]
    assert len(sweep) == 6 and {r["config"]["num_steps"] for r in sweep} == {5000}
    assert sorted(r["config"]["learning_rate"] for r in sweep if r["config"]["method"] == "lora") == [3e-4, 1e-3, 3e-3]
    assert sorted(r["config"]["learning_rate"] for r in sweep if r["config"]["method"] == "full") == [1e-5, 3e-5, 1e-4]
    main = [r for r in runs.values() if r["phase"] in ("main", "line_control")]
    assert len(main) == 8 and {r["config"]["num_steps"] for r in main} == {20000}
    assert all(r["config"]["held_out_set"] == "prereg13_85pct_trained" for r in runs.values())
    assert all(r["config"]["weight_decay"] == 0.1 for r in runs.values())
    # the committed selection (lr_sweep, 2026-12-01) resolves into the main runs
    assert {r["config"]["learning_rate"] for r in plan_modular_launch(grid, False, "main__*")} == {3e-4, 3e-5}
    grid["selected_learning_rates"] = {"lora16": None, "full": None}
    with pytest.raises(SystemExit):
        plan_modular_launch(grid, False, "main__*")  # unselected learning rates still block a launch


def test_prereg04s_grid_is_unchanged():
    from modal_apps.run_modular_arithmetic_on_modal import expand_modular_run_grid, load_modular_run_grid

    runs = expand_modular_run_grid(load_modular_run_grid())
    assert all("held_out_set" not in r["config"] or r["config"]["held_out_set"] == "prereg04" for r in runs)
    assert {r["config"]["num_steps"] for r in runs} == {3000}


def test_the_learning_rate_rule_needs_trained_facts_then_maximises_held_out():
    from src.analysis.modular_rerun_learning_rate_selection import HELD_OUT_METRIC, TRAINED_METRIC, select_learning_rate

    def run(trained, held_out):
        return [{"step": 5000, TRAINED_METRIC: trained, HELD_OUT_METRIC: held_out}]

    decision = select_learning_rate("lora16", {3e-4: run(0.95, 0.30), 1e-3: run(0.99, 0.30), 3e-3: run(0.85, 0.90)})
    assert decision["outcome"] == "SELECTED" and decision["learning_rate"] == 3e-4  # 3e-3 inadmissible; tie -> smaller
    assert select_learning_rate("full", {1e-5: run(0.5, 0.1), 3e-5: run(0.6, 0.1), 1e-4: run(0.7, 0.1)})["outcome"] == "NO_ADMISSIBLE_LR"
    assert select_learning_rate("full", {1e-5: run(0.95, 0.1)})["outcome"] == "INCOMPLETE"


def test_only_the_sweep_may_launch_before_the_freeze():
    from modal_apps.run_modular_arithmetic_on_modal import load_modular_run_grid, plan_modular_launch, refuse_unless_preregistered

    grid = load_modular_run_grid(RERUN_GRID)
    refuse_unless_preregistered(grid, False, plan_modular_launch(grid, False, "lr_sweep__*"))
    grid["selected_learning_rates"] = {"lora16": 1e-3, "full": 3e-5}
    with pytest.raises(SystemExit):
        refuse_unless_preregistered(grid, False, plan_modular_launch(grid, False, "main__*"))
