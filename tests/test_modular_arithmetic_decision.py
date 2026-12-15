"""scripts/decide_modular_arithmetic_outcome.py and src/analysis/modular_arithmetic_decision_report.py on SYNTHETIC run
directories in the format of the real pipeline (record keys taken from the metric code run on a local smoke run).
No real result is read."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.analysis import modular_arithmetic_decision_report as report
from src.analysis.modular_arithmetic_geometry_metrics import CIRCULAR_PROBE_FIELDS
from src.analysis.modular_arithmetic_preregistered_decisions import (
    GENERALIZATION_METRICS,
    PRIMARY_KEY,
    SECONDARY_KEY,
    VALIDITY_METRIC,
    add_circular_probe_to_run_directory,
    compute_modular_geometry_metrics_for_run_directory,
    is_circular_probe_anchor_step,
    read_jsonl,
    summarize_run,
)

EXPECTED, GRID = report.expected_main_runs()
TAG_COMMIT = subprocess.run(["git", "rev-parse", f"{report.FROZEN_TAG}^{{commit}}"], cwd=report.REPO_ROOT,
                            capture_output=True, text=True).stdout.strip() or "0" * 40


def write_launch_record(directory: Path, commit: str = TAG_COMMIT, status: str = "completed",
                        name: str = "20261130T000000Z.json") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(json.dumps({"smoke_test": False, "git_commit": commit,
                                "results": [{"run_name": r.run_name, "status": status} for r in EXPECTED]}))
    return path


@pytest.fixture(autouse=True)
def synthetic_launch_records(tmp_path, monkeypatch):
    """The decision reads results/modular_arithmetic_launch_records/; tests use a synthetic record instead."""
    directory = tmp_path / "launch_records"
    write_launch_record(directory)
    monkeypatch.setattr(report, "LAUNCH_RECORDS_DIR", directory)
    return directory


def _family(ring: bool, step: int, final: int, with_probe: bool) -> dict:
    record = {"max_ring_rho": 0.8 if ring else 0.4, "best_ring_step_size_rsa": 1, "rho_number_line": 0.5,
              "ring_minus_line": 0.3 if ring else -0.1, "ring_minus_line_ci_low": 0.1 if ring else -0.3,
              "ring_minus_line_ci_high": 0.5, "ring_rsa_permutation_p": 0.001 if ring else 0.2, "R1_ring_rsa": ring,
              "R2_ring_beats_line": ring, "RING_PRESENT": ring, "rho_ring_by_step_size": {"1": 0.8},
              "rho_descriptive": {}, "fourier_power_fraction_by_frequency": {"1": 0.6}, "fourier_power_gini": 0.5,
              "normalized_dirichlet_energy_ring_by_step_size": {"1": 0.2}, "normalized_dirichlet_energy_number_line": 0.3,
              "wrap_closure_ratio": 2.0, "engels_probe_mean_r_squared_by_step_size": {"1": 0.5},
              "engels_probe_lovo_error_degrees_by_step_size": {"1": 20.0}}
    if with_probe and is_circular_probe_anchor_step(step, final):
        record.update({"probe_error_degrees_by_step_size": {"1": 15.0}, "best_ring_step_size_probe": 1,
                       "min_probe_error_degrees": 15.0, "probe_permutation_p": None,
                       "R3_circular_probe_below_45_degrees_descriptive": True,
                       "circular_probe_computed_by": "local step (Amendment 1)"})
    return record


def _behaviour(step: int, valid_from: int | None, generalizes_from: int | None) -> dict:
    record = {"step": step, "wikitext2_validation_perplexity": 60.0,
              VALIDITY_METRIC: 0.95 if valid_from is not None and step >= valid_from else 0.1,
              "exact_match__held_out_facts__test_frames": 0.3, "top1_is_plain_sum__held_out_facts__train_frames__sum_wraps": 0.1}
    for metric in GENERALIZATION_METRICS:
        record[metric] = 0.95 if generalizes_from is not None and step >= generalizes_from else 0.2
    return record


def write_run(root: Path, expected: report.ExpectedRun, *, ring_from: int | None = None, valid_from: int | None = 200,
              generalizes_from: int | None = None, ring_at_step_0: bool = False, with_probe: bool = True,
              smoke: bool = False, config_changes: dict | None = None, final_step: int | None = None) -> Path:
    directory = root / expected.run_name
    directory.mkdir(parents=True)
    steps = list(expected.checkpoint_steps)
    final = steps[-1]
    saved = {**copy.deepcopy(expected.config), "device": "cuda", **(config_changes or {})}
    provenance = {"git_commit": TAG_COMMIT, "git_tree_dirty": False, "modal": {"smoke_test": smoke}}
    (directory / "config.json").write_text(json.dumps({"config": saved, "provenance": provenance,
                                                       "checkpoint_steps": steps}))
    (directory / "run_complete.json").write_text(json.dumps({
        "run_name": expected.run_name, "final_step": final if final_step is None else final_step, "checkpoint_steps": steps,
        "secondary_analysis_step": 300, "secondary_analysis_metric": "x", "secondary_analysis_metric_value": 0.9}))
    behaviour = [_behaviour(s, valid_from, generalizes_from) for s in steps]
    geometry = []
    for s in steps:
        ring = (ring_from is not None and s >= ring_from) or (s == 0 and ring_at_step_0)
        geometry.append({"step": s, "primary_site": "blocks.6.hook_resid_post", "primary_prompt_family": "task_context",
                         PRIMARY_KEY: _family(ring, s, final, with_probe), SECONDARY_KEY: _family(ring, s, final, with_probe),
                         "all_sites__task_context": {}, "all_sites__neutral": {}})
    (directory / "behaviour_by_checkpoint.jsonl").write_text("".join(json.dumps(r) + "\n" for r in behaviour))
    (directory / "geometry_metrics_by_checkpoint.jsonl").write_text("".join(json.dumps(r) + "\n" for r in geometry))
    (directory / "run_summary.json").write_text(json.dumps(summarize_run(behaviour, geometry)))
    return directory


def write_scenario(root: Path, overrides: dict[str, dict] | None = None, **defaults) -> None:
    """Default: mod13 rings from step 300 and is valid from 200; controls valid, no ring; nobody generalizes."""
    overrides = overrides or {}
    for run in EXPECTED:
        settings = {"ring_from": 300 if run.arm == "mod13" else None, **defaults, **overrides.get(run.run_name, {})}
        write_run(root, run, **settings)


def test_expected_runs_are_the_frozen_grid():
    assert len(EXPECTED) == 20 and GRID["preregistered"] is True
    assert all(len(r.checkpoint_steps) == 46 and r.checkpoint_steps[-1] == 3000 for r in EXPECTED)
    assert sum(r.arm == "mod13" for r in EXPECTED) == 12


def test_ring_in_mod13_only(tmp_path):
    write_scenario(tmp_path)
    result = report.run_modular_decision(tmp_path)
    decision = result["decision"]
    assert decision["D1_ring_by_mod13_method"] == {m: "RING" for m in report.MOD13_METHODS}
    assert decision["D4_lora_vs_full"]["outcome"] == "L-A_LORA_AND_FULL_FORM_THE_RING"
    assert decision["D4_lora_vs_full"]["smallest_lora_rank_with_ring"] == "lora4"
    timing = decision["D3_timing"]["formation_vs_accuracy (primary)"]
    assert timing["outcome"] == "BEHAVIOUR_PRECEDES" and timing["counts"]["BEHAVIOUR_FIRST"] == 12  # A 200 < F 300
    assert timing["sign_test_p_value"] == pytest.approx(2 * 0.5 ** 12)
    assert decision["D3_timing"]["formation_vs_generalization (secondary)"]["outcome"] == "INSUFFICIENT"
    assert all(v["label"] == "RING_WITHOUT_GENERALIZATION" for v in decision["D2_generalization_by_mod13_method"].values())
    assert decision["step0_sanity_check"]["passed"] and not result["flags"]
    assert len(result["input_files"]) == 20 * 5 + 2 and all(len(f["sha256"]) == 64 for f in result["input_files"])


def test_one_ringed_control_seed_blocks_the_lora_ring_claim(tmp_path):
    write_scenario(tmp_path, {"main__plain_addition__lora16__seed1": {"ring_from": 500}})
    decision = report.run_modular_decision(tmp_path)["decision"]
    assert decision["D1_ring_by_mod13_method"] == {"lora4": "RING_ALSO_IN_CONTROL", "lora16": "RING_ALSO_IN_CONTROL",
                                                   "lora64": "RING_ALSO_IN_CONTROL", "full": "RING"}
    assert decision["D4_lora_vs_full"]["outcome"] == "L-B_ONLY_FULL_FT_FORMS_THE_RING"


def test_generalization_specificity_against_the_scrambled_control(tmp_path):
    generalizing = {r.run_name: {"generalizes_from": 1100} for r in EXPECTED if r.arm == "mod13"}
    generalizing["main__scrambled_table__full__seed0"] = {"generalizes_from": 2900}
    write_scenario(tmp_path, generalizing)
    d2 = report.run_modular_decision(tmp_path)["decision"]["D2_generalization_by_mod13_method"]
    assert d2["lora16"] == {"label": "RING_AND_GENERALIZATION", "structure_specific_generalization": True}
    assert d2["full"] == {"label": "RING_AND_GENERALIZATION__ALSO_IN_SCRAMBLED_CONTROL",
                          "structure_specific_generalization": False}


def test_invalid_condition_is_protocol_failure_with_contingency_flag(tmp_path):
    write_scenario(tmp_path, {f"main__mod13__lora4__seed{s}": {"valid_from": None} for s in range(3)})
    result = report.run_modular_decision(tmp_path)
    assert result["decision"]["D1_ring_by_mod13_method"]["lora4"] == "E_PROTOCOL_FAILURE"
    assert any(f["code"] == "learning_rate_contingency" for f in result["flags"])


def test_step0_sanity_check_failure_is_flagged_in_the_report(tmp_path):
    write_scenario(tmp_path, {r.run_name: {"ring_at_step_0": True} for r in EXPECTED[:2]})
    result = report.run_modular_decision(tmp_path)
    assert not result["decision"]["step0_sanity_check"]["passed"]
    assert "NOT TO BE INTERPRETED" in report.render_report(result)


@pytest.mark.parametrize("problem, settings", [
    ("missing", None),
    ("not the pre-registered", {"final_step": 2000}),
    ("config learning_rate", {"config_changes": {"learning_rate": 0.01}}),
    ("smoke-test run", {"smoke": True}),
    ("C3 probe", {"with_probe": False}),
])
def test_refuses_incomplete_or_wrong_inputs(tmp_path, problem, settings):
    broken = EXPECTED[5].run_name
    write_scenario(tmp_path, {} if settings is None else {broken: settings})
    if settings is None:
        (tmp_path / broken / "run_summary.json").unlink()
    with pytest.raises(report.ModularDecisionInputError, match=problem):
        report.run_modular_decision(tmp_path)


def test_missing_probe_allowed_with_a_flag_and_identical_outcomes(tmp_path):
    write_scenario(tmp_path / "with", with_probe=True)
    write_scenario(tmp_path / "without", with_probe=False)
    with_probe = report.run_modular_decision(tmp_path / "with")
    without = report.run_modular_decision(tmp_path / "without", require_probe=False)
    assert without["decision"] == with_probe["decision"]
    assert sum(f["code"] == "circular_probe_missing" for f in without["flags"]) == 20


def test_stored_summary_mismatch_is_flagged(tmp_path):
    write_scenario(tmp_path)
    path = tmp_path / EXPECTED[0].run_name / "run_summary.json"
    stored = json.loads(path.read_text())
    stored["formation_step"] = 10
    path.write_text(json.dumps(stored))
    flags = report.run_modular_decision(tmp_path)["flags"]
    assert any(f["code"] == "stored_run_summary_differs" and "formation_step" in f["message"] for f in flags)


def test_provenance_flags(tmp_path):
    write_scenario(tmp_path)
    config_path = tmp_path / EXPECTED[3].run_name / "config.json"
    config = json.loads(config_path.read_text())
    config["provenance"].update(git_commit="f" * 40, git_tree_dirty=True)
    config_path.write_text(json.dumps(config))
    result = report.run_modular_decision(tmp_path)
    codes = {f["code"] for f in result["flags"]}
    assert {"provenance_commits", "provenance_dirty_tree", "provenance_freeze_tag"} <= codes
    if TAG_COMMIT != "0" * 40:
        assert result["provenance_check"]["run_commit_descends_from_freeze_tag"][TAG_COMMIT] is True


def test_launch_record_commit_and_status_are_checked(tmp_path, synthetic_launch_records):
    write_scenario(tmp_path / "runs")
    write_launch_record(synthetic_launch_records, commit="e" * 40, status="failed", name="20261130T010000Z.json")
    codes = [f["code"] for f in report.run_modular_decision(tmp_path / "runs")["flags"]]
    assert codes.count("launch_record") == 1  # two records cover the runs
    assert "launch_record_commit" in codes and "launch_record_status" in codes


def test_script_refuses_dirty_tree_and_writes_outputs_when_clean(tmp_path, monkeypatch, capsys):
    import scripts.decide_modular_arithmetic_outcome as script

    write_scenario(tmp_path / "runs")
    clean = {"git_commit": "abc", "git_tree_dirty": False, "git_dirty_paths": []}
    monkeypatch.setattr(script, "collect_run_provenance", lambda: {**clean, "git_tree_dirty": True,
                                                                   "git_dirty_paths": ["x.py"]})
    assert script.main(["--runs-root", str(tmp_path / "runs"), "--output", str(tmp_path / "out")]) == 2
    assert not (tmp_path / "out").exists()
    monkeypatch.setattr(script, "collect_run_provenance", lambda: dict(clean))
    assert script.main(["--runs-root", str(tmp_path / "runs"), "--output", str(tmp_path / "out")]) == 0
    decision = json.loads((tmp_path / "out" / "decision.json").read_text())
    assert decision["decision"]["D1_ring_by_mod13_method"]["full"] == "RING" and len(decision["input_files"]) == 102
    text = (tmp_path / "out" / "decision_report.md").read_text()
    assert "## Interpretation choices" in text and "main__scrambled_table__full__seed1" in text
    (tmp_path / "runs" / EXPECTED[0].run_name / "config.json").unlink()
    assert script.main(["--runs-root", str(tmp_path / "runs"), "--output", str(tmp_path / "out2")]) == 2


def test_report_reads_every_d5_field_from_the_real_metric_format(tmp_path):
    """The real metric step + the local probe on synthetic activations (3 checkpoints): every field the report reads
    exists in the record format the pipeline writes."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rng = np.random.default_rng(0)
    sites = np.array([f"blocks.{i}.hook_resid_pre" for i in range(12)] + ["blocks.11.hook_resid_post"])
    sites[7] = "blocks.6.hook_resid_post"
    for step in (0, 100, 3000):
        activations = rng.normal(size=(13, 13, 6, 8)).astype(np.float32)
        np.savez(run_dir / f"geometry_step{step:05d}.npz", site_names=sites, number_activations=activations,
                 number_activations_task_context=activations)
    compute_modular_geometry_metrics_for_run_directory(run_dir, rsa_permutations=100, bootstrap_resamples=50)
    records = add_circular_probe_to_run_directory(run_dir)
    for record in records:
        for key in (PRIMARY_KEY, SECONDARY_KEY):
            missing = [field for field in report.D5_GEOMETRY_FIELDS if field not in record[key]]
            assert not missing, missing
    assert set(CIRCULAR_PROBE_FIELDS) <= set(read_jsonl(run_dir / "geometry_metrics_by_checkpoint.jsonl")[-1][PRIMARY_KEY])
