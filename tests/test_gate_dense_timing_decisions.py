"""Pre-registration 09 decision rules (src/analysis/gate_dense_timing_decisions.py) on synthetic run directories."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analysis import gate_dense_timing_decisions as d
from src.analysis.board_walk_preregistered_decisions import BEHAVIOUR_FIRST, GEOMETRY_FIRST, SIMULTANEOUS
from src.analysis.gate_preregistered_decision import PRIMARY_SITE
from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config

ARM_OF_CONCEPT = {"months": ("april_august", "july_august"), "days_of_week": ("tuesday_friday",)}


def _arm_block(S, per_value, delta_rho):
    return {"S": S, "S_per_value": list(per_value), "order_flipped": S > 0.1, "R": 1.0, "delta_rho_local": delta_rho,
            "rho_cyclic_unmoved_values": 0.6}


def _geometry_record(step, S, per_value, delta_rho, rho_all=0.6):
    sites = {PRIMARY_SITE: {}}
    for concept, arms in ARM_OF_CONCEPT.items():
        block = {"rho_cyclic_all": rho_all, "pc12_variance": 0.3, "linear_cka_vs_base": 1.0}
        block.update({arm: _arm_block(S, per_value, delta_rho) for arm in arms})
        sites[PRIMARY_SITE][concept] = block
    return {"step": step, "sites": sites}


def _write_run(root: Path, name: str, steps, S_of, em_of, arm, *, segments=d.EXPECTED_SEGMENTS, num_steps=1500,
               best_step=None, early_stopping=True, per_value_of=None, delta_of=None, history=None, seed=0, condition=None,
               loss_of=None):
    directory = root / name
    directory.mkdir(parents=True)
    config = {"run_name": name, "num_steps": num_steps, "seed": seed, "early_stopping": early_stopping,
              "checkpoint_segments": segments, "early_stopping_eval_every_steps": 100,
              "extra": {"condition": condition or name.split("__")[1]}}
    # the trainer's real format: settings nested under "config", next to "provenance"
    (directory / "config.json").write_text(json.dumps({"config": config, "provenance": {"git_commit": "test"}}))
    final_step = steps[-1]
    if history is None:
        history = [[s, em_of(s)] for s in steps if s % 100 == 0]
    (directory / "run_complete.json").write_text(json.dumps({
        "run_name": name, "final_step": final_step, "best_step": best_step if best_step is not None else final_step,
        "stop_reason": "early stopping: validation metric plateaued", "metric_history": history}))
    key_test = f"exact_match__cf_test__{arm}__answer_differs_from_true_order"
    key_val = f"exact_match__cf_validation__{arm}__answer_differs_from_true_order"
    key_loss = f"answer_loss__cf_validation__{arm}__answer_differs_from_true_order"
    loss_of = loss_of or (lambda s: max(1.0, 7.0 - 0.1 * s))  # below the controls' 6.0 from step 20
    (directory / "behaviour_by_checkpoint.jsonl").write_text("".join(
        json.dumps({"step": s, key_test: em_of(s), key_val: em_of(s), key_loss: loss_of(s)}) + "\n" for s in steps))
    per_value_of = per_value_of or (lambda s: (S_of(s), S_of(s)))
    delta_of = delta_of or (lambda s: -0.9 + 2 * S_of(s))
    (directory / "geometry_metrics_by_checkpoint.jsonl").write_text(
        "".join(json.dumps(_geometry_record(s, S_of(s), per_value_of(s), delta_of(s))) + "\n" for s in steps))


def dense_steps(final_step, num_steps=1500):
    return [s for s in dense_checkpoint_steps(num_steps, segments_from_config(d.EXPECTED_SEGMENTS)) if s <= final_step]


def _write_month_controls(root: Path, S=0.004, em=0.005):
    for name in d.band_control_runs("april_august"):
        if name.startswith("dense_timing"):
            _write_run(root, name, dense_steps(1000, 1000), lambda s: S if s else 0.0, lambda s: em if s else 0.0,
                       "april_august", num_steps=1000, early_stopping=False, loss_of=lambda s: 7.0 if s == 0 else 6.0)
        else:
            _write_run(root, name, list(range(0, 501, 100)), lambda s: S / 2, lambda s: 0.0, "april_august",
                       segments=None, num_steps=500, loss_of=lambda s: 7.0 if s == 0 else 6.5)


def _geometry_then_accuracy(s):  # S leaves the band at 30; exact match >= 0.9 from 200
    return 0.0 if s < 30 else min(0.3, 0.01 * s)


def _accuracy(s):
    return 0.0 if s < 20 else (0.3 if s < 200 else 0.95)


def _write_month_treatments(root: Path, S_of=_geometry_then_accuracy, em_of=_accuracy, final_step=700, best=200,
                            write_main_twin=True, loss_of=None):
    for name in d.expected_treatment_runs("april_august"):
        _write_run(root, name, dense_steps(final_step), S_of, em_of, "april_august", best_step=best, loss_of=loss_of)
        if write_main_twin:
            twin = d.main_twin_name(name)
            _write_run(root, twin, list(range(0, final_step + 1, 100)), S_of, em_of, "april_august", segments=None,
                       num_steps=10000, best_step=best)


# ------------------------------------------------------------------------------------------------ pure functions


def test_bands_pool_every_control_checkpoint():
    series = [[{"S": 0.0, "S_per_value_max": 0.1, "delta_rho_local": -0.9, "test_critical_exact_match": 0.0,
                "rho_cyclic_all": 0.5}],
              [{"S": 0.02, "S_per_value_max": 0.05, "delta_rho_local": -0.7, "test_critical_exact_match": None,
                "rho_cyclic_all": 0.4}]]
    bands = d.compute_bands(series)
    assert bands["B_S"] == 0.02 and bands["B_m"] == 0.1 and bands["B_cyc"] == -0.7 and bands["B_EM"] == 0.0
    assert bands["rho_cyclic_all_min"] == 0.4 and bands["num_control_checkpoints_with_exact_match"] == 1


def test_formation_must_persist_to_the_last_checkpoint():
    bands = {"B_S": 0.05, "B_m": 0.1, "B_cyc": -0.5, "B_EM": 0.0, "rho_cyclic_all_min": 0.3}
    S = {0: 0.0, 10: 0.06, 20: 0.04, 30: 0.07, 40: 0.3, 50: 0.3}  # crosses at 10, dips at 20, persistent from 30
    em = {0: 0.0, 10: 0.0, 20: 0.5, 30: 0.92, 40: 0.95, 50: 0.97}
    series = [{"step": s, "S": S[s], "S_per_value_min": S[s], "S_per_value_max": S[s], "delta_rho_local": 0.0,
               "rho_cyclic_all": 0.5, "test_critical_exact_match": em[s], "validation_critical_exact_match": em[s]}
              for s in S]
    steps = d.timing_steps(series, bands, best_step=40)
    assert steps["F_band"] == 30 and steps["F_band_first_crossing"] == 10
    assert steps["A_90"] == 30 and steps["A_band"] == 20
    assert steps["F_Smin"] == 40 and steps["F_half"] == 40  # half of S(best = 40) = 0.15
    assert steps["A_half"] == 20  # half of 0.95
    comparisons = d.compare(steps)
    assert comparisons["Q1"]["order"] == SIMULTANEOUS and comparisons["Q2"]["order"] == BEHAVIOUR_FIRST
    assert comparisons["S7"]["order"] == BEHAVIOUR_FIRST and comparisons["S7"]["lag_steps"] == 10
    assert steps["F_band_to_best"] == 30 and steps["A_90_to_best"] == 30


def test_undefined_bands_make_formation_undefined():
    series = [{"step": 0, "S": 0.0, "S_per_value_min": 0.0, "S_per_value_max": 0.0, "delta_rho_local": 0.0,
               "rho_cyclic_all": 0.5, "test_critical_exact_match": 1.0, "validation_critical_exact_match": 1.0}]
    bands = d.compute_bands([])
    steps = d.timing_steps(series, bands, best_step=0)
    assert steps["F_band"] is None and steps["A_90"] == 0 and d.compare(steps)["Q1"]["order"] is None
    assert steps["A_loss"] is None  # no control loss band


# ------------------------------------------------------------------------------------------------ end to end


def test_brief_pair_geometry_first_while_matched_onsets_behaviour_first(tmp_path):
    _write_month_controls(tmp_path)
    _write_month_treatments(tmp_path)
    result = d.run_dense_timing_decision(tmp_path)
    arm = result["arms"]["april_august"]
    assert arm["bands"]["B_S"] == pytest.approx(0.004) and arm["bands"]["num_control_runs"] == 16
    assert len(arm["runs"]) == 12
    run = arm["runs"]["dense_timing__T-lora4__april_august__seed0"]
    assert run["steps"]["F_band"] == 30 and run["steps"]["A_90"] == 200 and run["steps"]["A_band"] == 20
    assert run["steps"]["A_loss"] == 20 and arm["bands"]["B_loss"] == 6.0
    assert result["brief_outcome"] == "GEOMETRY_PRECEDES"  # Q1: onset of S vs 90% accuracy
    assert result["brief_sign_test"]["counts"][GEOMETRY_FIRST] == 12
    assert result["brief_sign_test"]["sign_test_p_value"] == pytest.approx(2 * 0.5 ** 12)
    assert result["primary_comparison"] == "Q2"
    assert result["primary_outcome"] == "BEHAVIOUR_PRECEDES"  # exact match leaves its band first (20 < 30)
    assert arm["sign_tests"]["S4"]["outcome"] == "BEHAVIOUR_PRECEDES"  # the answer loss too (20 < 30)
    assert all(level["behaviour_first_level"] == "ALL" for level in arm["per_condition"].values())
    reproducibility = run["reproducibility"]
    assert reproducibility["max_abs_validation_difference"] == 0.0 and reproducibility["same_best_step"]
    # days: no dense runs and no controls in this directory -> descriptive arm is INSUFFICIENT, with flags
    days = result["arms"]["tuesday_friday"]
    assert days["sign_tests"]["Q1"]["outcome"] == "INSUFFICIENT" and days["flags"]


def test_runs_off_the_dense_schedule_are_excluded_and_too_few_runs_is_insufficient(tmp_path):
    _write_month_controls(tmp_path)
    for i, name in enumerate(d.expected_treatment_runs("april_august")):
        segments = d.EXPECTED_SEGMENTS if i < 5 else [[None, 100]]  # 7 runs on the wrong schedule
        steps = dense_steps(700) if i < 5 else list(range(0, 701, 100))
        _write_run(tmp_path, name, steps, _geometry_then_accuracy, _accuracy, "april_august", segments=segments,
                   best_step=200)
    result = d.run_dense_timing_decision(tmp_path)
    arm = result["arms"]["april_august"]
    assert len(arm["runs"]) == 5 and result["primary_outcome"] == "INSUFFICIENT"
    assert sum("excluded" in flag for flag in arm["flags"]) == 7


def test_accuracy_before_geometry_is_behaviour_precedes(tmp_path):
    _write_month_controls(tmp_path)
    _write_month_treatments(tmp_path, S_of=lambda s: 0.0 if s < 300 else 0.3, em_of=lambda s: 0.0 if s < 100 else 0.95,
                            best=400, final_step=900)
    result = d.run_dense_timing_decision(tmp_path)
    assert result["primary_outcome"] == "BEHAVIOUR_PRECEDES"
    assert result["arms"]["april_august"]["runs"]["dense_timing__T-full__april_august__seed2"]["comparisons"]["Q1"][
        "lag_steps"] == 200


def test_script_writes_decision_files(tmp_path):
    from scripts.decide_gate_dense_timing import main

    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    _write_month_controls(runs_root)
    _write_month_treatments(runs_root, write_main_twin=False)
    assert main(["--runs-root", str(runs_root), "--output-dir", str(tmp_path / "out")]) == 0
    decision = json.loads((tmp_path / "out" / "decision.json").read_text())
    assert decision["primary_outcome"] == "BEHAVIOUR_PRECEDES" and decision["brief_outcome"] == "GEOMETRY_PRECEDES"
    assert "PRIMARY (Q2" in (tmp_path / "out" / "decision_report.md").read_text()


def test_onsets_at_the_same_checkpoint_are_concurrent(tmp_path):
    _write_month_controls(tmp_path)
    _write_month_treatments(tmp_path, S_of=lambda s: 0.0 if s < 40 else 0.3, em_of=lambda s: 0.0 if s < 40 else 0.95,
                            loss_of=None)
    result = d.run_dense_timing_decision(tmp_path)
    assert result["primary_outcome"] == "CONCURRENT"
    assert result["primary_sign_test"]["counts"][SIMULTANEOUS] == 12


def test_load_run_reads_the_trainers_nested_config_and_a_flat_config(tmp_path):
    for nested in (True, False):
        directory = tmp_path / f"run_{nested}"
        directory.mkdir()
        settings = {"num_steps": 1200, "checkpoint_segments": d.EXPECTED_SEGMENTS}
        (directory / "config.json").write_text(json.dumps({"config": settings, "provenance": {}} if nested else settings))
        (directory / "run_complete.json").write_text(json.dumps({"final_step": 0}))
        for name in ("behaviour_by_checkpoint.jsonl", "geometry_metrics_by_checkpoint.jsonl"):
            (directory / name).write_text(json.dumps({"step": 0}) + "\n")
        run = d.load_run(tmp_path, directory.name)
        assert run.config["num_steps"] == 1200 and run.config["checkpoint_segments"] == d.EXPECTED_SEGMENTS
