"""The gate run grid (configs/gate_run_grid.yaml) against pre-registration 01 B.4 + Amendments 1b, 4 and 7, and the
launch safeguards in modal_apps/run_gate_on_modal.py. Nothing here contacts Modal (the volume reader is faked)."""

import copy
from collections import Counter
from dataclasses import fields

import pytest

from modal_apps import run_gate_on_modal as gate_app
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS
from src.training.finetune_gpt2_calendar_gate import GateRunConfig
from src.utils.gate_run_settings import AMENDMENT7_SETTINGS, AMENDMENT7_SMOKE_OVERRIDES, SMOKE_OVERRIDES

# B.4 condition table with Amendment 4 data conditions, written out independently of the YAML.
EXPECTED_CONDITIONS = {
    "T-lora4": ("lora", 4, "counterfactual"),
    "T-lora16": ("lora", 16, "counterfactual"),
    "T-lora64": ("lora", 64, "counterfactual"),
    "T-full": ("full", None, "counterfactual"),
    "NC-true-full": ("full", None, "true_order"),
    "NC-true-lora64": ("lora", 64, "true_order"),
    "NC-unrel-full": ("full", None, "unrelated_capitals"),
    "NC-unrel-lora64": ("lora", 64, "unrelated_capitals"),
}
TREATMENTS = ["T-lora4", "T-lora16", "T-lora64", "T-full"]
NC_TRUE = ["NC-true-full", "NC-true-lora64"]
NC_UNREL = ["NC-unrel-full", "NC-unrel-lora64"]
MATCHED_TREATMENT = {"NC-true-full": "T-full", "NC-unrel-full": "T-full",
                     "NC-true-lora64": "T-lora64", "NC-unrel-lora64": "T-lora64"}
# Deliberately different per concept, so a cross-concept mix-up is detectable (lr_sweep_v2 values).
SELECTED = {
    "months": {"T-lora4": 3.0e-3, "T-lora16": 3.0e-4, "T-lora64": 1.0e-3, "T-full": 3.0e-5},
    "days_of_week": {"T-lora4": 1.0e-3, "T-lora16": 3.0e-3, "T-lora64": 3.0e-4, "T-full": 1.0e-4},
}
PRIMARY_ARM = {"months": "april_august", "days_of_week": "tuesday_friday"}
SWEEP_LORA_LRS, SWEEP_FULL_LRS = [3e-4, 1e-3, 3e-3], [3e-5, 1e-4, 3e-4]  # Amendment 7c (v1 grid moved up one step)
USD_PER_MINUTE = 60 * 0.000583


@pytest.fixture(scope="module")
def grid():
    """The committed grid with its selected learning rates reset to SELECTED_FROM_SWEEP: the pre-selection state
    these tests exercise (refusals, matching). The committed values are checked separately below."""
    reset = copy.deepcopy(gate_app.load_gate_run_grid())
    for concept, by_treatment in reset["selected_learning_rates"].items():
        for treatment in by_treatment:
            by_treatment[treatment] = gate_app.SELECTED_FROM_SWEEP
    return reset


def test_committed_grid_has_the_learning_rates_selected_by_the_script():
    """configs/gate_run_grid.yaml must hold exactly what scripts/select_gate_learning_rates.py selected."""
    import json
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    committed = gate_app.load_gate_run_grid()["selected_learning_rates"]
    selection = json.loads((repo_root / "results" / "gate_lr_sweep_v2" / "selected_learning_rates.json").read_text())
    assert {c: {t: float(v) for t, v in d.items()} for c, d in committed.items()} == selection["selected_learning_rates"]
    resolved = gate_app.expand_gate_run_grid(gate_app.load_gate_run_grid())
    assert not [r["run_name"] for r in resolved if r["config"]["learning_rate"] == gate_app.SELECTED_FROM_SWEEP]


@pytest.fixture(scope="module")
def runs(grid):
    return gate_app.expand_gate_run_grid(grid)


def grid_with_selected_learning_rates(grid, concepts=("months", "days_of_week")):
    filled = copy.deepcopy(grid)
    for concept in concepts:
        filled["selected_learning_rates"][concept] = dict(SELECTED[concept])
    return filled


def key(run):
    return run["condition"], run["config"]["swap_arm"], run["config"]["seed"]


def fake_volume(final_steps: dict[str, int]):
    """run_name -> best_step; any other run is 'not complete'. Mimics run_complete.json (Amendment 9 uses best_step)."""
    def read(run_name):
        if run_name not in final_steps:
            return None
        return {"run_name": run_name, "best_step": final_steps[run_name], "final_step": final_steps[run_name] + 500,
                "stop_reason": "early stopping"}
    return read


def test_grid_has_80_uniquely_named_runs(runs):
    assert len(runs) == 80  # Amendment 11: seed 0 of each primary arm is rerun in the seeds phase (+8)
    assert len({r["run_name"] for r in runs}) == 80
    assert all(r["config"]["run_name"] == r["run_name"] for r in runs)
    assert Counter(r["phase"] for r in runs) == {"diagnostic_v3": 2, "lr_sweep_v2": 24, "seeds": 54}
    # The v1 sweep (outcome E) is on the volume only, not in the active grid.
    assert not any(r["phase"] == "lr_sweep" or r["run_name"].startswith("lr_sweep__") for r in runs)


def test_grid_uses_amendment7_protocol(grid):
    assert grid["protocol"] == "amendment7" == gate_app.grid_protocol(grid)
    bad = copy.deepcopy(grid)
    bad["protocol"] = "amendment8"
    with pytest.raises(ValueError, match="protocol"):
        gate_app.expand_gate_run_grid(bad)


def test_local_runner_imports_the_single_source_of_settings():
    import scripts.run_gate_condition_locally as local_runner

    assert local_runner.AMENDMENT7_SETTINGS is AMENDMENT7_SETTINGS
    assert local_runner.AMENDMENT7_SMOKE_OVERRIDES is AMENDMENT7_SMOKE_OVERRIDES
    assert local_runner.SMOKE_OVERRIDES is SMOKE_OVERRIDES


def test_condition_maps_to_method_rank_data_and_swap_arm(runs):
    assert {r["condition"] for r in runs} == set(EXPECTED_CONDITIONS)
    for run in runs:
        config = run["config"]
        assert (config["method"], config["lora_rank"], config["data_condition"]) == EXPECTED_CONDITIONS[run["condition"]]
        assert config["data_condition"] in gate_app.DATA_CONDITIONS
        assert SWAP_ARMS[config["swap_arm"]][0] == run["concept"] == config["extra"]["concept"]
    assert {r["config"]["swap_arm"] for r in runs} == set(SWAP_ARMS) == {"april_august", "july_august", "tuesday_friday"}


def test_amendment7_settings_on_every_run(runs):
    # Written out independently of src/utils/gate_run_settings.py (Amendment 7a-7c).
    for run in runs:
        config = run["config"]
        assert config["loss_mode"] == "answer_only_separate_means" and config["wikitext_loss_weight"] == 1.0
        assert config["relation_examples_per_batch"] == 24 and config["wikitext_chunks_per_batch"] == 8
        assert config["eval_every_steps"] == 100 and config["geometry_every_steps"] == 100  # Amendment 11 (was 500)
        assert config["warmup_steps"] == 50
        assert config["early_stopping_patience_evaluations"] == 5 and config["early_stopping_min_delta"] == 0.01
        assert config["early_stopping_min_steps"] == 200  # Amendment 9 (was 1000 under Amendment 7a)
        assert config["wikitext_chunk_tokens"] == 64 and config["max_relation_tokens"] == 64
        assert config["num_wikitext_validation_chunks"] == 200
        assert {k: config[k] for k in AMENDMENT7_SETTINGS if k not in ("early_stopping", "num_steps")} == {
            k: v for k, v in AMENDMENT7_SETTINGS.items() if k not in ("early_stopping", "num_steps")}
        if run["condition"] in TREATMENTS:
            assert config["early_stopping"] is True and config["num_steps"] == 10000  # the cap
        else:  # controls: fixed length = matched treatment's stopping step, read at launch time
            assert config["early_stopping"] is False
            assert config["num_steps"] == gate_app.NUM_STEPS_FROM_MATCHED_TREATMENT


def test_diagnostic_phase_is_amendment7d(runs):
    diagnostic = [r for r in runs if r["phase"] == "diagnostic_v3"]
    assert sorted((r["condition"], r["config"]["learning_rate"]) for r in diagnostic) == [
        ("T-full", 1e-4), ("T-lora64", 1e-3)]
    for run in diagnostic:
        config = run["config"]
        assert run["run_name"].startswith("diagnostic_v3__") and run["concept"] == "months"
        assert config["swap_arm"] == "april_august" and config["data_condition"] == "counterfactual"
        assert config["seed"] == 0 and config["early_stopping"] is True and config["num_steps"] == 10000
    assert [r["run_name"] for r in gate_app.select_runs(runs, "diagnostic_v3__*")] == [
        "diagnostic_v3__T-full__april_august__lr1e-04__seed0", "diagnostic_v3__T-lora64__april_august__lr1e-03__seed0"]


def test_diagnostic_learning_rates_are_not_sweep_values(grid):
    swept = gate_app._sweep_learning_rates(grid)
    assert swept[("months", "T-full")] == set(SWEEP_FULL_LRS)
    bad = copy.deepcopy(grid)
    bad["phases"]["diagnostic_v3"][0]["learning_rates"] = [7.0e-5]
    assert 7.0e-5 not in gate_app._sweep_learning_rates(bad)[("months", "T-full")]


@pytest.mark.parametrize("concept", ["months", "days_of_week"])
def test_lr_sweep_v2_per_concept_on_its_primary_arm(runs, concept):
    sweep = [r for r in runs if r["phase"] == "lr_sweep_v2" and r["concept"] == concept]
    assert len(sweep) == 12 and {r["condition"] for r in sweep} == set(TREATMENTS)
    assert all(r["run_name"].startswith("lr_sweep_v2__") for r in sweep)
    assert all(r["config"]["seed"] == 0 and r["config"]["swap_arm"] == PRIMARY_ARM[concept] for r in sweep)
    assert all(r["config"]["data_condition"] == "counterfactual" for r in sweep)
    learning_rates = {c: sorted(r["config"]["learning_rate"] for r in sweep if r["condition"] == c) for c in TREATMENTS}
    for condition in ("T-lora4", "T-lora16", "T-lora64"):
        assert learning_rates[condition] == SWEEP_LORA_LRS
    assert learning_rates["T-full"] == SWEEP_FULL_LRS


def test_lr_sweep_v2_has_24_runs(runs):
    assert len(gate_app.select_runs(runs, "lr_sweep_v2__*")) == 24


def test_seed_phase_treatment_arms_and_seeds(runs):
    seeds = [r for r in runs if r["phase"] == "seeds" and r["condition"] in TREATMENTS]
    expected = Counter({(c, arm, s): 1 for c in TREATMENTS for arm in ("april_august", "july_august", "tuesday_friday")
                        for s in (0, 1, 2)})
    assert Counter(key(r) for r in seeds) == expected
    assert len(seeds) == 36
    # Amendment 11: seed 0 of each primary arm is rerun in the seeds phase (with per-checkpoint weights).
    assert sum(r["config"]["seed"] == 0 and r["config"]["swap_arm"] in PRIMARY_ARM.values() for r in seeds) == 8


def test_true_order_controls_are_per_concept(runs):
    controls = [r for r in runs if r["condition"] in NC_TRUE]
    assert Counter((r["condition"], r["concept"], r["config"]["seed"]) for r in controls) == {
        (c, concept, s): 1 for c in NC_TRUE for concept in ("months", "days_of_week") for s in (0, 1, 2)}
    for run in controls:
        assert run["phase"] == "seeds" and run["config"]["swap_arm"] == PRIMARY_ARM[run["concept"]]
        assert f"__{run['concept']}__" in run["run_name"]


def test_unrelated_controls_run_once_shared_by_both_concepts(runs):
    controls = [r for r in runs if r["condition"] in NC_UNREL]
    assert Counter((r["condition"], r["config"]["seed"]) for r in controls) == {(c, s): 1 for c in NC_UNREL for s in (0, 1, 2)}
    for run in controls:
        assert run["phase"] == "seeds" and "__all_concepts__" in run["run_name"]
        assert run["config"]["swap_arm"] == "april_august"
        assert run["config"]["extra"]["learning_rate_concept"] == "months"
    assert not any(r["config"]["data_condition"] == "unrelated_capitals" and r["concept"] == "days_of_week" for r in runs)


def test_every_run_builds_a_valid_gate_run_config(grid):
    known_fields = {f.name for f in fields(GateRunConfig)}
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    treatments = [r["run_name"] for r in filled if r["condition"] in TREATMENTS]
    resolved = gate_app.resolve_control_num_steps(filled, fake_volume({name: 3200 for name in treatments}))
    gate_app.refuse_unresolved_num_steps(resolved)
    for run in resolved:
        assert set(run["config"]) <= known_fields
        config = GateRunConfig(**run["config"])
        assert config.device == "cpu"  # the Modal function sets "cuda"; the grid never picks a device


def test_expected_and_worst_case_minutes_and_gpu(grid, runs):
    assert grid["expected_minutes_per_run"] == 12.0 and grid["worst_case_minutes_per_run"] == 35.0
    text = gate_app.resolve_repo_path(gate_app.DEFAULT_GRID_PATH).read_text()
    assert "PLACEHOLDER: typical 3-5k steps; measured by the diagnostic" in text
    assert all(r["expected_minutes"] == 12.0 and r["worst_case_minutes"] == 35.0 for r in runs)
    assert all(r["gpu"] == gate_app.GATE_GPU == "A100" and r["budget_item"] == "gate" for r in runs)
    # The Modal timeout covers the 10,000-step cap.
    assert gate_app.FULL_RUN_TIMEOUT_SECONDS == 45 * 60 > 35.0 * 60


def test_selected_learning_rates_start_unresolved_per_concept(grid):
    assert grid["selected_learning_rates"] == {
        concept: {t: gate_app.SELECTED_FROM_SWEEP for t in TREATMENTS} for concept in ("months", "days_of_week")}


def test_runs_with_selected_from_sweep_are_refused(runs):
    sweep = [r for r in runs if r["phase"] in ("lr_sweep_v2", "diagnostic_v3")]
    seeds = [r for r in runs if r["phase"] == "seeds"]
    assert set(gate_app.runs_with_unselected_learning_rate(runs)) == {r["run_name"] for r in seeds}
    with pytest.raises(SystemExit, match="SELECTED_FROM_SWEEP"):
        gate_app.refuse_unselected_learning_rates(seeds)
    with pytest.raises(SystemExit, match="SELECTED_FROM_SWEEP"):  # one unresolved run blocks the whole launch
        gate_app.refuse_unselected_learning_rates(sweep + seeds[:1])
    gate_app.refuse_unselected_learning_rates(sweep)  # does not raise


def test_unresolved_learning_rates_are_refused_per_concept(grid):
    months_only = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid, concepts=("months",)))
    seeds = [r for r in months_only if r["phase"] == "seeds"]
    unresolved = set(gate_app.runs_with_unselected_learning_rate(months_only))
    # Months filled: months treatments, NC-true (months) and NC-unrel (months LRs) resolve; days runs do not.
    assert unresolved == {r["run_name"] for r in seeds if r["concept"] == "days_of_week"}
    assert len(unresolved) == 18  # days: 12 treatments (seeds 0-2, Amendment 11) + 6 NC-true
    gate_app.refuse_unselected_learning_rates([r for r in seeds if r["concept"] == "months"])
    with pytest.raises(SystemExit, match=r"selected_learning_rates\.days_of_week\.T-full"):
        gate_app.refuse_unselected_learning_rates(seeds)

    days_only = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid, concepts=("days_of_week",)))
    unresolved = set(gate_app.runs_with_unselected_learning_rate(days_only))
    assert unresolved == {r["run_name"] for r in days_only if r["phase"] == "seeds" and r["concept"] == "months"}
    assert any("NC-unrel" in name for name in unresolved)  # NC-unrel waits for the MONTHS sweep
    with pytest.raises(SystemExit, match=r"selected_learning_rates\.months\."):
        gate_app.refuse_unselected_learning_rates([r for r in days_only if "NC-unrel" in r["run_name"]])


def test_filled_learning_rates_resolve_per_concept_with_matched_controls(grid, runs):
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    assert [r["run_name"] for r in filled] == [r["run_name"] for r in runs]  # names do not depend on the LR
    gate_app.refuse_unselected_learning_rates(filled)
    for run in filled:
        if run["phase"] != "seeds":
            continue
        lr_concept = "months" if run["condition"] in NC_UNREL else run["concept"]
        matched = MATCHED_TREATMENT.get(run["condition"], run["condition"])
        assert run["config"]["learning_rate"] == SELECTED[lr_concept][matched]


def test_selected_learning_rate_must_be_a_sweep_value(grid):
    bad = grid_with_selected_learning_rates(grid)
    bad["selected_learning_rates"]["days_of_week"]["T-full"] = 3.0e-3  # a LoRA sweep value, not a full-FT one
    with pytest.raises(ValueError, match="not one of its sweep LRs"):
        gate_app.expand_gate_run_grid(bad)


def test_swap_arm_must_belong_to_the_block_concept(grid):
    bad = copy.deepcopy(grid)
    bad["phases"]["seeds"][0]["swap_arm"] = "tuesday_friday"  # a days arm in a months block
    with pytest.raises(ValueError, match="is not an arm of concept"):
        gate_app.expand_gate_run_grid(bad)


def test_smoke_test_plan(grid):
    smoke = gate_app.plan_gate_launch(grid, smoke_test=True, only="")
    assert [(r["condition"], r["config"]["data_condition"], r["config"]["swap_arm"]) for r in smoke] == [
        ("T-lora64", "counterfactual", "april_august"), ("NC-unrel-full", "unrelated_capitals", "april_august")]
    assert [r["config"]["lora_rank"] for r in smoke] == [64, None]
    gate_app.refuse_unselected_learning_rates(smoke)  # the control's smoke entry sets a fixed LR
    gate_app.refuse_unresolved_num_steps(smoke)  # smoke controls need no matched-treatment lookup
    for run in smoke:
        assert run["run_name"].endswith(gate_app.SMOKE_TEST_SUFFIX) and run["config"]["run_name"] == run["run_name"]
        assert run["budget_item"] == "smoke" and run["worst_case_minutes"] == run["expected_minutes"] == 2.0
        # Amendment 7 settings, then SMOKE_OVERRIDES, then AMENDMENT7_SMOKE_OVERRIDES (as the local runner does).
        expected = {"num_steps": 12, "eval_every_steps": 2, "geometry_every_steps": 4, "early_stopping_min_steps": 2,
                    "early_stopping_patience_evaluations": 2, "relation_examples_per_batch": 6,
                    "wikitext_chunks_per_batch": 2, "warmup_steps": 2, "num_wikitext_validation_chunks": 10,
                    "loss_mode": "answer_only_separate_means"}
        for key_, value in expected.items():
            assert run["config"][key_] == value, key_
        assert "matched_treatment_run" not in run["config"]["extra"]
        GateRunConfig(**run["config"])
    assert [r["config"]["early_stopping"] for r in smoke] == [True, False]  # treatment exercises early stopping
    assert gate_app.total_estimate_usd(smoke) == pytest.approx(round(2 * 2.0 * USD_PER_MINUTE, 2))
    assert gate_app.total_estimate_usd(smoke, worst_case=True) == gate_app.total_estimate_usd(smoke)
    assert gate_app.SMOKE_TEST_TIMEOUT_SECONDS == 300
    # The grid itself is untouched by the smoke LR override.
    assert gate_app.runs_with_unselected_learning_rate(
        [r for r in gate_app.expand_gate_run_grid(grid) if r["run_name"] == "seeds__NC-unrel-full__all_concepts__seed0"])


def test_only_patterns_select_runs_and_reject_typos(runs):
    assert len(gate_app.select_runs(runs, "lr_sweep_v2__*")) == 24
    assert len(gate_app.select_runs(runs, "lr_sweep_v2__*__april_august__*")) == 12
    assert len(gate_app.select_runs(runs, "lr_sweep_v2__*__tuesday_friday__*")) == 12
    assert len(gate_app.select_runs(runs, "diagnostic_v3__*")) == 2
    assert len(gate_app.select_runs(runs, "seeds__*july_august*, seeds__NC-*")) == 12 + 18
    assert len(gate_app.select_runs(runs, "")) == 80
    with pytest.raises(SystemExit, match="matched no run"):
        gate_app.select_runs(runs, "lr_sweep__*")  # the v1 sweep is not in the active grid
    with pytest.raises(SystemExit, match="matched no run"):
        gate_app.select_runs(runs, "lr_sweep_v2__*, lr-sweep_v2__*")


def test_confirmation_uses_the_worst_case_total(runs):
    diagnostic = [r for r in runs if r["phase"] == "diagnostic_v3"]
    summary = gate_app.estimate_summary(diagnostic)
    assert summary["total_usd"] == pytest.approx(round(2 * 12.0 * USD_PER_MINUTE, 2))
    assert summary["worst_case_total_usd"] == pytest.approx(round(2 * 35.0 * USD_PER_MINUTE, 2))
    lines = gate_app.estimate_lines(diagnostic)
    assert any(line.startswith("TYPICAL ESTIMATE:") and f"${summary['total_usd']:.2f}" in line for line in lines)
    assert any(line.startswith("WORST-CASE ESTIMATE:") and f"${summary['worst_case_total_usd']:.2f}" in line
               for line in lines)
    # main() confirms against total_estimate_usd(runs, worst_case=True): the typical total is NOT enough.
    worst = gate_app.total_estimate_usd(diagnostic, worst_case=True)
    assert worst == summary["worst_case_total_usd"] > summary["total_usd"]
    assert gate_app.confirmation_matches_estimate(worst, worst)
    assert not gate_app.confirmation_matches_estimate(summary["total_usd"], worst)
    source = gate_app.resolve_repo_path("modal_apps/run_gate_on_modal.py").read_text()
    assert "total_usd = total_estimate_usd(runs), total_estimate_usd(runs, worst_case=True)" in source
    assert "compute_budget_check(budget_item, total_usd)  # worst case" in source


def test_dry_estimate_prints_typical_and_worst_case(capsys):
    summary = gate_app.dry_estimate("lr_sweep_v2__*")
    out = capsys.readouterr().out
    assert summary["runs"] == 24
    assert summary["total_usd"] == pytest.approx(round(24 * 12.0 * USD_PER_MINUTE, 2))
    assert summary["worst_case_total_usd"] == pytest.approx(round(24 * 35.0 * USD_PER_MINUTE, 2))
    assert f"TYPICAL ESTIMATE:    ${summary['total_usd']:.2f}" in out
    assert f"WORST-CASE ESTIMATE: ${summary['worst_case_total_usd']:.2f}" in out


def test_confirm_estimate_must_equal_total_to_the_cent(runs):
    sweep = [r for r in runs if r["phase"] == "lr_sweep_v2"]
    total = gate_app.total_estimate_usd(sweep)
    assert total == pytest.approx(round(24 * 12.0 * USD_PER_MINUTE, 2))
    assert gate_app.confirmation_matches_estimate(total, total)
    assert gate_app.confirmation_matches_estimate(float(f"{total:.2f}"), total)
    assert not gate_app.confirmation_matches_estimate(0.0, total)
    assert not gate_app.confirmation_matches_estimate(total + 0.01, total)
    assert not gate_app.confirmation_matches_estimate(total - 0.01, total)
    assert not gate_app.confirmation_matches_estimate(0.0, 0.0)


def test_estimate_summary_of_the_full_grid(runs):
    summary = gate_app.estimate_summary(runs)
    assert summary["runs"] == 80 and summary["gpu_minutes"] == 80 * 12.0
    assert summary["worst_case_gpu_minutes"] == 80 * 35.0
    assert summary["total_usd"] == pytest.approx(round(80 * 12.0 * USD_PER_MINUTE, 2))
    assert summary["worst_case_total_usd"] == pytest.approx(round(80 * 35.0 * USD_PER_MINUTE, 2))
    assert {p: e["runs"] for p, e in summary["by_phase"].items()} == {"diagnostic_v3": 2, "lr_sweep_v2": 24, "seeds": 54}


# ----------------------------------------------------------------------------------------- Amendment 7a controls

def test_each_control_matches_its_seed_matched_treatment(grid):
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    controls = [r for r in filled if r["condition"] in NC_TRUE + NC_UNREL]
    assert len(controls) == 18
    expected_matches = {}
    for control in controls:
        concept = "months" if control["condition"] in NC_UNREL else control["concept"]
        treatment, seed = MATCHED_TREATMENT[control["condition"]], control["config"]["seed"]
        lr = gate_app._format_learning_rate(SELECTED[concept][treatment])
        del lr  # Amendment 11: every seed (including 0) matches its seeds-phase run, whose name has no LR
        expected = f"seeds__{treatment}__{PRIMARY_ARM[concept]}__seed{seed}"
        expected_matches[control["run_name"]] = expected
        assert control["config"]["extra"]["matched_treatment_run"] == expected
    names = {r["run_name"] for r in filled}
    assert set(expected_matches.values()) <= names
    assert not any(m.startswith(("diagnostic_v3__", "lr_sweep_v2__")) for m in expected_matches.values())

    # Every treatment stops at a different step, so a mix-up is visible.
    final_steps = {r["run_name"]: 1000 + 100 * i for i, r in enumerate(filled) if r["condition"] in TREATMENTS}
    resolved = gate_app.resolve_control_num_steps(filled, fake_volume(final_steps))
    gate_app.refuse_unresolved_num_steps(resolved)
    by_name = {r["run_name"]: r for r in resolved}
    for control_name, treatment_name in expected_matches.items():
        config = by_name[control_name]["config"]
        assert config["num_steps"] == final_steps[treatment_name] and config["early_stopping"] is False
        assert treatment_name in config["extra"]["num_steps_from"]
    for run in resolved:  # treatments untouched
        if run["condition"] in TREATMENTS:
            assert run["config"]["num_steps"] == 10000 and run["config"]["early_stopping"] is True
    # The input runs are not mutated.
    assert all(r["config"]["num_steps"] == gate_app.NUM_STEPS_FROM_MATCHED_TREATMENT for r in controls)


def test_control_with_incomplete_matched_treatment_is_refused(grid):
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    control = next(r for r in filled if r["run_name"] == "seeds__NC-true-lora64__months__seed1")
    matched = control["config"]["extra"]["matched_treatment_run"]
    assert matched == "seeds__T-lora64__april_august__seed1"
    with pytest.raises(SystemExit, match="seeds__T-lora64__april_august__seed1 is not complete"):
        gate_app.resolve_control_num_steps([control], fake_volume({}))
    # A different treatment being complete does not help.
    with pytest.raises(SystemExit, match="not complete"):
        gate_app.resolve_control_num_steps([control], fake_volume({"seeds__T-full__april_august__seed1": 2000}))
    # A malformed run_complete.json is refused too.
    with pytest.raises(SystemExit, match="bad run_complete.json"):
        gate_app.resolve_control_num_steps([control], lambda name: {"run_name": name, "best_step": "3000"})
    assert gate_app.resolve_control_num_steps([control], fake_volume({matched: 2700}))[0]["config"]["num_steps"] == 2700


def test_control_with_unselected_learning_rate_has_no_match_and_is_refused(runs):
    control = next(r for r in runs if r["run_name"] == "seeds__NC-unrel-full__all_concepts__seed0")
    assert control["config"]["extra"]["matched_treatment_run"] is None
    with pytest.raises(SystemExit, match="matched treatment unknown"):
        gate_app.resolve_control_num_steps([control], fake_volume({}))
    with pytest.raises(SystemExit, match="num_steps not resolved"):
        gate_app.refuse_unresolved_num_steps([control])


def test_resolution_reads_only_controls_matched_treatments(grid):
    filled = gate_app.expand_gate_run_grid(grid_with_selected_learning_rates(grid))
    requested = []

    def reader(name):
        requested.append(name)
        return {"run_name": name, "best_step": 1500}

    treatments_only = [r for r in filled if r["condition"] in TREATMENTS]
    assert gate_app.resolve_control_num_steps(treatments_only, reader) == treatments_only
    assert requested == []
    gate_app.resolve_control_num_steps([r for r in filled if r["condition"] in NC_UNREL], reader)
    assert sorted(set(requested)) == sorted(
        [f"seeds__{t}__april_august__seed{s}" for t in ("T-full", "T-lora64") for s in (0, 1, 2)])


def test_geometry_metrics_hook_is_optional():
    function = gate_app._geometry_metrics_function()
    assert function is None or function.__name__ == gate_app.GEOMETRY_METRICS_FUNCTION_NAME


def test_container_pins_are_exact_and_come_from_requirements_txt():
    pins = gate_app.pinned_requirements_for_gate_container()
    requirement_lines = [line.split("#", 1)[0].strip() for line in gate_app.REQUIREMENTS_PATH.read_text().splitlines()]
    requirement_lines = [line for line in requirement_lines if line]
    assert all("==" in pin for pin in pins) and set(pins) <= set(requirement_lines)
    names = {pin.split("==")[0] for pin in pins}
    assert {"torch", "transformer-lens", "peft", "transformers", "datasets", "numpy"} <= names
    assert not names & gate_app.EXCLUDED_FROM_GATE_CONTAINER
    assert len(pins) + len(gate_app.EXCLUDED_FROM_GATE_CONTAINER) == len(requirement_lines)
