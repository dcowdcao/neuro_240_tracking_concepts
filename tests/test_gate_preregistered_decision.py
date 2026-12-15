"""The pre-registered gate decision (src/analysis/gate_preregistered_decision.py, scripts/decide_gate_outcome.py).

SYNTHETIC DATA ONLY. Every run directory here is built in tmp_path from planted per-run swap metrics; no real gate run
(data/gate_runs) and no real geometry is ever read. The only real inputs are the grid (configs/gate_run_grid.yaml, for
the run names) and, in one test, the base-model noise-floor summaries (no fine-tuning involved).

Each fake runs-root has all 54 seeds-phase runs. Treatments get best_step = 200 + 100 x seed and final_step = best + 500;
controls get final_step = their matched treatment's best_step. Records at the analysis step carry the planted values;
records BEFORE it carry decoys (treatments: no movement and accuracy 0; controls: S = 5 and R = 0.01, which would wreck
B_S and R_min) and records AFTER it carry a different decoy (S = 0.77 with a flip, accuracy 1.0), so using any step other
than best_step (treatments) / final_step (controls) changes the answer.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.analysis.gate_preregistered_decision import (
    CONTROLS,
    FROZEN_RULE,
    PRIMARY_SITE,
    PROPOSED_RULE,
    GateDecisionInputError,
    NoiseFloorTerms,
    classify_swap_condition_requiring_both_months,
    compute_arm_thresholds,
    control_runs_of_concept,
    determine_gate_outcome,
    expected_analysis_runs,
    load_noise_floor_terms,
    render_decision_report,
    run_gate_decision,
    select_deciding_months_arm,
    write_decision_outputs,
)
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS

REPO_ROOT = Path(__file__).resolve().parents[1]
SITES = ["blocks.0.hook_resid_pre"] + [f"blocks.{layer}.hook_resid_post" for layer in range(12)]
ARMS = ("april_august", "july_august", "tuesday_friday")
CONCEPT_OF_ARM = {arm: SWAP_ARMS[arm][0] for arm in ARMS}
NUM_VALUES = {"months": 12, "days_of_week": 7}


def geom(per_value, flip=False, R=1.0, delta_rho=0.0):
    return {"per_value": tuple(per_value), "flip": flip, "R": R, "delta_rho": delta_rho}


ZERO = geom((0.0, 0.0), R=1.0)
NONE = geom((0.03, 0.01), R=0.98, delta_rho=0.01)                    # S 0.02 < B_S
SWAP = geom((1.0, 1.0), flip=True, R=1.0, delta_rho=0.8)
PARTIAL = geom((0.35, 0.30), R=0.9, delta_rho=0.3)                   # S 0.325: > B_S, >= 0.25, no flip
COLLAPSE = geom((0.5, 0.5), R=0.1, delta_rho=0.2)                    # merged: R < R_min
ONE_SIDED = geom((0.0, 2.4), flip=True, R=1.1, delta_rho=0.4)        # S 1.2 with a flip, but only one value moved
DECOY_AFTER = geom((0.77, 0.77), flip=True, R=1.0, delta_rho=0.5)
DECOY_CONTROL_BEFORE = geom((5.0, 5.0), R=0.01, delta_rho=3.0)


def control_index(condition: str, seed: int) -> int:
    return CONTROLS.index(condition) * 3 + seed


def control_default(condition: str, seed: int) -> dict:
    """Index 0..11 -> S = (0.03 + 0.005 k) / 2, max per-value 0.02 + 0.005 k, R = 0.9 + 0.005 k."""
    k = control_index(condition, seed)
    return geom((0.02 + 0.005 * k, 0.01), R=0.9 + 0.005 * k, delta_rho=0.02 + 0.001 * k)


EXPECTED_B_S = (0.02 + 0.005 * 11 + 0.01) / 2  # 0.0425
EXPECTED_B_M = 0.02 + 0.005 * 11  # 0.075


@pytest.fixture(scope="module")
def expected_runs():
    return expected_analysis_runs()


class Scenario:
    """Planted analysis-step metrics. Unset treatments: NONE geometry, test critical exact match 0.95 (valid)."""

    def __init__(self):
        self.geometry: dict[tuple[str, str], list[dict]] = {}
        self.accuracy: dict[tuple[str, str], list[float]] = {}
        self.control_geometry: dict[tuple[str, int], dict] = {}

    def treat(self, condition: str, arm: str, geometry=None, accuracy=None) -> "Scenario":
        if geometry is not None:
            self.geometry[(condition, arm)] = geometry if isinstance(geometry, list) else [geometry] * 3
        if accuracy is not None:
            self.accuracy[(condition, arm)] = accuracy if isinstance(accuracy, list) else [accuracy] * 3
        return self


def _arm_block(g: dict) -> dict:
    a, b = g["per_value"]
    return {"S": (a + b) / 2, "S_per_value": [a, b], "order_flipped": g["flip"], "R": g["R"],
            "delta_rho_local": g["delta_rho"], "rho_cyclic_unmoved_values": 0.9}


def _geometry_record(step: int, geometry_by_arm: dict[str, dict]) -> dict:
    sites = {}
    for site in SITES:
        site_block = {}
        for concept in ("months", "days_of_week"):
            block = {"angles_degrees": [0.0] * NUM_VALUES[concept], "plane_alpha": 1000.0, "rho_cyclic_all": 0.8,
                     "pc12_variance": 0.5, "linear_cka_vs_base": 0.99}
            for arm in ARMS:
                if CONCEPT_OF_ARM[arm] == concept:
                    block[arm] = _arm_block(geometry_by_arm[arm])
            site_block[concept] = block
        sites[site] = site_block
    return {"step": step, "sites": sites}


def _behaviour_record(step: int, accuracy_by_arm: dict[str, float]) -> dict:
    record = {"step": step, "wikitext2_validation_perplexity": 60.0, "exact_match__true_test": 0.7,
              "accuracy__bystander_true_test": 0.08, "exact_match__train_statements_sample": 1.0}
    for arm, accuracy in accuracy_by_arm.items():
        record[f"exact_match__cf_test__{arm}__answer_differs_from_true_order"] = accuracy
        record[f"exact_match__cf_validation__{arm}__answer_differs_from_true_order"] = accuracy
    return record


def write_runs_root(root: Path, expected, scenario: Scenario, skip=(), control_final_step_override=None) -> Path:
    control_final_step_override = control_final_step_override or {}
    best_step = {r.run_name: 200 + 100 * r.seed for r in expected if r.is_treatment}
    for run in expected:
        if run.run_name in skip:
            continue
        directory = root / run.run_name
        directory.mkdir(parents=True)
        config = {"run_name": run.run_name, "method": run.method, "data_condition": run.data_condition,
                  "swap_arm": run.swap_arm, "lora_rank": run.lora_rank, "learning_rate": run.learning_rate,
                  "seed": run.seed, "early_stopping": run.is_treatment,
                  "extra": {"phase": "seeds", "condition": run.condition, "concept": run.concept,
                            "arm_label": run.arm_label, "matched_treatment_run": run.matched_treatment_run}}
        (directory / "config.json").write_text(json.dumps({"config": config, "provenance": None}))
        concept_arms = [a for a in ARMS if CONCEPT_OF_ARM[a] == CONCEPT_OF_ARM[run.swap_arm]]
        if run.is_treatment:
            analysis_step = best_step[run.run_name]
            final_step = analysis_step + 500
            summary = {"run_name": run.run_name, "final_step": final_step, "best_step": analysis_step,
                       "primary_analysis_step": analysis_step, "stop_reason": "early stopping: validation metric plateaued"}
            planted = {a: ZERO for a in ARMS}
            planted[run.swap_arm] = scenario.geometry.get((run.condition, run.swap_arm), [NONE] * 3)[run.seed]
            accuracy = {a: 0.3 for a in concept_arms}
            accuracy[run.swap_arm] = scenario.accuracy.get((run.condition, run.swap_arm), [0.95] * 3)[run.seed]
            before = ({a: ZERO for a in ARMS}, {a: 0.0 for a in concept_arms})
            after = ({a: DECOY_AFTER for a in ARMS}, {a: 1.0 for a in concept_arms})
        else:
            final_step = control_final_step_override.get(run.run_name, best_step[run.matched_treatment_run])
            analysis_step = final_step
            summary = {"run_name": run.run_name, "final_step": final_step, "stop_reason": "reached num_steps"}
            default = scenario.control_geometry.get((run.condition, run.seed), control_default(run.condition, run.seed))
            planted = {a: default for a in ARMS}
            accuracy = {a: 0.1 for a in concept_arms}
            before = ({a: DECOY_CONTROL_BEFORE for a in ARMS}, accuracy)
            after = before
        (directory / "run_complete.json").write_text(json.dumps(summary))
        steps = sorted(set(range(0, final_step + 1, 100)) | {analysis_step, final_step})
        with open(directory / "behaviour_by_checkpoint.jsonl", "w") as behaviour, \
                open(directory / "geometry_metrics_by_checkpoint.jsonl", "w") as geometry:
            for step in steps:
                geometry_by_arm, accuracy_by_arm = (
                    (planted, accuracy) if step == analysis_step else before if step < analysis_step else after)
                behaviour.write(json.dumps(_behaviour_record(step, accuracy_by_arm)) + "\n")
                geometry.write(json.dumps(_geometry_record(step, geometry_by_arm)) + "\n")
    return root


NOISE_DEFAULTS = {
    "april_august": {"G": 119.29, "sd": 0.37, "S_abs": 0.0034, "R_2_5": 0.972},
    "july_august": {"G": 28.69, "sd": 0.31, "S_abs": 0.0123, "R_2_5": 0.972},   # fails the gap criterion (< 30 deg)
    "tuesday_friday": {"G": 154.29, "sd": 0.0037, "S_abs": 0.00003, "R_2_5": 0.980},
}


def write_noise_floor_files(directory: Path, overrides: dict | None = None) -> dict[str, Path]:
    values = {arm: {**v, **(overrides or {}).get(arm, {})} for arm, v in NOISE_DEFAULTS.items()}
    paths = {}
    for concept in ("months", "days_of_week"):
        arms = {}
        for arm, v in values.items():
            if CONCEPT_OF_ARM[arm] != concept:
                continue
            arms[arm] = {"baseline_gap_G_degrees": v["G"], "bootstrap_gap_sd_degrees": v["sd"],
                         "passes_gap_criterion": v["G"] >= 30 and v["G"] >= 4 * v["sd"],
                         "S_bootstrap": {"abs_percentile_97_5": v["S_abs"]}, "R_bootstrap": {"percentile_2_5": v["R_2_5"]}}
        path = directory / f"noise_floor_{concept}.json"
        path.write_text(json.dumps({"smoke_test": False, "analysis_site": "L7", "analysis_site_hook": PRIMARY_SITE,
                                    "arms": arms}))
        paths[concept] = path
    return paths


def decide(tmp_path: Path, expected, scenario: Scenario, noise_overrides=None, **write_kwargs) -> dict:
    root = write_runs_root(tmp_path / "gate_runs", expected, scenario, **write_kwargs)
    noise_paths = write_noise_floor_files(tmp_path, noise_overrides)
    return run_gate_decision(root, noise_floor_paths=noise_paths, expected_runs=expected,
                             provenance={"git_commit": "synthetic-test", "git_tree_dirty": False})


def primary(result: dict, rule: str = FROZEN_RULE) -> dict:
    return result["arms"]["april_august"]["outcome_by_rule"][rule]


def flag_codes(result: dict) -> set[str]:
    return {f["code"] for f in result["flags"]}


# ----------------------------------------------------------------------------------------- grid / run collection

def test_expected_runs_are_the_54_seeds_phase_runs(expected_runs):
    assert len(expected_runs) == 54
    assert all(r.run_name.startswith("seeds__") for r in expected_runs)
    assert sum(r.is_treatment for r in expected_runs) == 36 and sum(r.is_control for r in expected_runs) == 18
    for concept in ("months", "days_of_week"):
        controls = control_runs_of_concept(expected_runs, concept)
        assert len(controls) == 12
        assert sum(r.condition.startswith("NC-unrel") for r in controls) == 6  # shared by both concepts
    assert {r.matched_treatment_run for r in expected_runs if r.condition == "NC-unrel-full"} == {
        f"seeds__T-full__april_august__seed{s}" for s in range(3)}


def test_missing_or_incomplete_runs_are_refused_with_their_names(tmp_path, expected_runs):
    root = write_runs_root(tmp_path / "gate_runs", expected_runs, Scenario(),
                           skip={"seeds__T-lora16__april_august__seed2"})
    (root / "seeds__NC-true-full__days_of_week__seed1" / "run_complete.json").unlink()
    # geometry missing at a treatment's best_step (300 for seed 1)
    path = root / "seeds__T-full__tuesday_friday__seed1" / "geometry_metrics_by_checkpoint.jsonl"
    path.write_text("\n".join(line for line in path.read_text().splitlines() if json.loads(line)["step"] != 300) + "\n")
    with pytest.raises(GateDecisionInputError) as error:
        run_gate_decision(root, noise_floor_paths=write_noise_floor_files(tmp_path), expected_runs=expected_runs,
                          provenance={})
    message = str(error.value)
    assert "3 of 54" in message
    assert "seeds__T-lora16__april_august__seed2: MISSING" in message
    assert "seeds__NC-true-full__days_of_week__seed1: INCOMPLETE (missing run_complete.json)" in message
    assert "seeds__T-full__tuesday_friday__seed1: no geometry record at the analysis step 300" in message


def test_sweep_diagnostic_and_smoke_directories_are_never_analysed(tmp_path, expected_runs):
    root = write_runs_root(tmp_path / "gate_runs", expected_runs, Scenario())
    for name in ("lr_sweep_v2__T-full__april_august__lr3e-05__seed0", "diagnostic_v3__T-full__april_august__lr1e-04__seed0",
                 "seeds__T-full__april_august__seed0_SMOKE_TEST"):
        (root / name).mkdir()  # unreadable junk: would raise if anything tried to load it
    result = run_gate_decision(root, noise_floor_paths=write_noise_floor_files(tmp_path), expected_runs=expected_runs,
                               provenance={})
    assert result["num_analysis_runs"] == 54 and all(n.startswith("seeds__") for n in result["runs"])
    assert "UNEXPECTED_SEEDS_RUN_DIRECTORIES" in flag_codes(result)  # the _SMOKE_TEST directory is listed, not loaded


def test_config_that_does_not_match_the_grid_is_refused(tmp_path, expected_runs):
    root = write_runs_root(tmp_path / "gate_runs", expected_runs, Scenario())
    path = root / "seeds__T-lora4__april_august__seed0" / "config.json"
    config = json.loads(path.read_text())
    config["config"]["learning_rate"] = 123.0
    path.write_text(json.dumps(config))
    with pytest.raises(GateDecisionInputError, match="seeds__T-lora4__april_august__seed0: config.json does not match"):
        run_gate_decision(root, noise_floor_paths=write_noise_floor_files(tmp_path), expected_runs=expected_runs, provenance={})


# ----------------------------------------------------------------------------------------- analysis step

def test_analysis_step_is_best_step_for_treatments_and_final_step_for_controls(tmp_path, expected_runs):
    result = decide(tmp_path, expected_runs, Scenario())
    runs = result["runs"]
    for seed in range(3):
        treatment = runs[f"seeds__T-full__april_august__seed{seed}"]
        assert treatment["analysis_step"] == treatment["best_step"] == 200 + 100 * seed
        assert treatment["final_step"] == treatment["best_step"] + 500
        control = runs[f"seeds__NC-true-lora64__months__seed{seed}"]
        assert control["analysis_step"] == control["final_step"] == runs[f"seeds__T-lora64__april_august__seed{seed}"]["best_step"]
    # The decoys at other steps (treatments: S 0.77 + flip after best_step; controls: S 5, R 0.01 before) are not used:
    assert primary(result)["outcome"] == "D"
    thresholds = result["arms"]["april_august"]["thresholds"]
    assert thresholds["B_S"] == pytest.approx(EXPECTED_B_S) and thresholds["R_min"] == pytest.approx(0.5)
    assert "CONTROL_STEP_MISMATCH" not in flag_codes(result)


def test_control_final_step_not_equal_to_matched_best_step_is_flagged(tmp_path, expected_runs):
    result = decide(tmp_path, expected_runs, Scenario(),
                    control_final_step_override={"seeds__NC-unrel-full__all_concepts__seed0": 400})
    assert result["runs"]["seeds__NC-unrel-full__all_concepts__seed0"]["analysis_step"] == 400
    assert "CONTROL_STEP_MISMATCH" in flag_codes(result)


# ----------------------------------------------------------------------------------------- thresholds

def test_thresholds_come_from_the_twelve_controls_and_the_noise_floor(tmp_path, expected_runs):
    result = decide(tmp_path, expected_runs, Scenario())
    for arm in ARMS:
        t = result["arms"][arm]["thresholds"]
        assert t["components"]["num_control_runs"] == 12
        assert t["B_S"] == pytest.approx(EXPECTED_B_S)
        assert t["B_m"] == pytest.approx(EXPECTED_B_M)
        assert t["S_min"] == 0.25  # noise-floor |S| percentiles are tiny -> the 0.25 floor
        assert t["R_min"] == pytest.approx(0.5)  # min(0.5, NC min R 0.9, noise 0.97)
        assert t["components"]["R_min_control_min_R"] == pytest.approx(0.9)


def test_s_min_uses_the_noise_term_when_larger_and_r_min_takes_the_smallest_term():
    controls = [{"S": 0.1 * k, "S_per_value": [0.2 * k, 0.0], "R": 1.0 - 0.05 * k, "delta_rho_local": 0.0} for k in range(12)]
    noise = NoiseFloorTerms("april_august", "synthetic", 0.4, 0.97, 119.0, 0.4, True, True)
    t = compute_arm_thresholds(controls, noise)
    assert t["B_S"] == pytest.approx(1.1) and t["B_m"] == pytest.approx(2.2)
    assert t["S_min"] == pytest.approx(0.4)
    assert t["R_min"] == pytest.approx(0.45)  # NC min R = 1 - 0.55 is below 0.5
    t = compute_arm_thresholds(controls, NoiseFloorTerms("april_august", "synthetic", 0.0, 0.2, 119.0, 0.4, True, True))
    assert t["S_min"] == 0.25 and t["R_min"] == pytest.approx(0.2)  # the noise-floor R term is the smallest


def test_r_min_from_a_low_control_changes_the_collapse_call(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP).treat("T-lora64", "april_august", geom((0.5, 0.5), R=0.35))
    assert primary(decide(tmp_path / "a", expected_runs, scenario))["outcome"] == "F"  # R 0.35 < R_min 0.5 -> COLLAPSE
    scenario.control_geometry[("NC-true-full", 0)] = geom((0.0, 0.0), R=0.3)
    result = decide(tmp_path / "b", expected_runs, scenario)
    assert result["arms"]["april_august"]["thresholds"]["R_min"] == pytest.approx(0.3)
    # Now R 0.35 >= R_min: no flip, S 0.5 > B_S -> PARTIAL, i.e. LoRA moves geometry (outcome A: 0.5 >= 0.5 x 1.0)
    assert result["arms"]["april_august"]["conditions"]["T-lora64"]["classes"][FROZEN_RULE]["condition"] == "PARTIAL"
    assert primary(result)["outcome"] == "A"


# ----------------------------------------------------------------------------------------- outcomes A-F (frozen rule)

def test_outcome_A(tmp_path, expected_runs):
    scenario = (Scenario().treat("T-full", "april_august", SWAP)
                .treat("T-lora16", "april_august", geom((0.8, 0.8), flip=True))
                .treat("T-lora64", "april_august", geom((0.9, 0.9), flip=True)))
    result = decide(tmp_path, expected_runs, scenario)
    o = primary(result)
    assert o["outcome"] == "A" and o["best_lora_rank"] == "T-lora64"
    assert o["recommended_lora_rank"] == "T-lora16"  # the smallest rank that satisfies A
    assert o["lora_ranks_meeting_A_ratio"] == ["T-lora16", "T-lora64"]
    assert result["decision"]["outcome_by_rule"][FROZEN_RULE]["outcome"] == "A"
    assert primary(result, PROPOSED_RULE)["outcome"] == "A" and result["decision"]["rules_agree"]
    assert "smallest rank" in o["interpretation"]


def test_outcome_B(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP).treat("T-lora64", "april_august", PARTIAL)
    result = decide(tmp_path, expected_runs, scenario)
    conditions = result["arms"]["april_august"]["conditions"]
    assert conditions["T-lora64"]["classes"][FROZEN_RULE]["condition"] == "PARTIAL"
    assert conditions["T-full"]["classes"][FROZEN_RULE]["condition"] == "SWAP"
    o = primary(result)
    assert o["outcome"] == "B" and o["moving_valid_lora_ranks"] == ["T-lora64"] and o["lora_ranks_meeting_A_ratio"] == []


def test_outcome_C(tmp_path, expected_runs):
    result = decide(tmp_path, expected_runs, Scenario().treat("T-full", "april_august", SWAP))
    o = primary(result)
    assert o["outcome"] == "C" and o["moving_valid_lora_ranks"] == [] and o["t_full_moves_geometry"]
    assert "month circle" in o["interpretation"]


def test_outcome_D(tmp_path, expected_runs):
    o = primary(decide(tmp_path, expected_runs, Scenario()))
    assert o["outcome"] == "D" and o["best_lora_class"] == "NONE" and not o["t_full_moves_geometry"]


def test_outcome_E_overrides_geometry(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP, accuracy=[0.95, 0.85, 0.85])  # mean 0.883 < 0.90
    for condition in ("T-lora4", "T-lora16", "T-lora64"):
        scenario.treat(condition, "april_august", SWAP)
    result = decide(tmp_path, expected_runs, scenario)
    full = result["arms"]["april_august"]["conditions"]["T-full"]
    assert full["validity_per_seed"] == [0.95, 0.85, 0.85] and not full["valid"]
    assert primary(result)["outcome"] == "E" and primary(result, PROPOSED_RULE)["outcome"] == "E"


def test_validity_bar_is_inclusive_at_exactly_090(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP, accuracy=[0.9, 0.9, 0.9])
    result = decide(tmp_path, expected_runs, scenario)
    assert result["arms"]["april_august"]["conditions"]["T-full"]["valid"] and primary(result)["outcome"] == "C"


def test_outcome_F_full_ft_moves_acts_as_B(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP).treat("T-lora64", "april_august", COLLAPSE)
    o = primary(decide(tmp_path, expected_runs, scenario))
    assert o["best_lora_rank"] == "T-lora64" and o["best_lora_class"] == "COLLAPSE"
    assert (o["outcome"], o["sub_case"]) == ("F", "full_ft_moves_act_as_B")


def test_outcome_F_full_ft_also_collapses_acts_as_D(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", COLLAPSE).treat("T-lora16", "april_august", COLLAPSE)
    o = primary(decide(tmp_path, expected_runs, scenario))
    assert (o["outcome"], o["sub_case"]) == ("F", "full_ft_also_collapses_act_as_D")
    assert "from-scratch" in o["interpretation"]


def test_invalid_lora_rank_is_excluded_from_best_lora(tmp_path, expected_runs):
    scenario = (Scenario().treat("T-full", "april_august", SWAP)
                .treat("T-lora64", "april_august", SWAP, accuracy=0.5))  # would give A if it counted
    result = decide(tmp_path, expected_runs, scenario)
    o = primary(result)
    assert result["arms"]["april_august"]["conditions"]["T-lora64"]["classes"][FROZEN_RULE]["condition"] == "SWAP"
    assert o["outcome"] == "C"
    assert o["invalid_lora_ranks_did_not_learn_the_counterfactual_behavior"] == ["T-lora64"]
    assert o["best_lora_rank"] != "T-lora64" and "T-lora64" not in o["valid_lora_ranks"]
    assert "LORA_RANK_DID_NOT_LEARN" in flag_codes(result)


# ----------------------------------------------------------------------------------------- frozen vs proposed rule

def test_frozen_rule_swap_but_amendment3_one_sided(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP).treat("T-lora64", "april_august", ONE_SIDED)
    result = decide(tmp_path, expected_runs, scenario)
    arm = result["arms"]["april_august"]
    lora64 = arm["conditions"]["T-lora64"]
    assert lora64["mean_S"] == pytest.approx(1.2)
    assert lora64["classes"][FROZEN_RULE] == {"per_seed": ["SWAP"] * 3, "condition": "SWAP"}
    assert lora64["classes"][PROPOSED_RULE] == {"per_seed": ["ONE_SIDED"] * 3, "condition": "ONE_SIDED"}
    assert primary(result)["outcome"] == "A"
    proposed = primary(result, PROPOSED_RULE)
    assert (proposed["outcome"], proposed["sub_case"]) == ("F", "full_ft_moves_act_as_B")
    assert result["decision"]["rules_agree"] is False
    assert "FROZEN_AND_PROPOSED_RULES_DISAGREE" in flag_codes(result)
    report = render_decision_report(result)
    assert "Amendment 1c (original rule)" in report and "Amendment 3 (ADOPTED, deciding)" in report


def test_amendment3_condition_class():
    assert classify_swap_condition_requiring_both_months(["SWAP"] * 3, [1.0] * 3, 0.25) == "SWAP"
    assert classify_swap_condition_requiring_both_months(["SWAP_WITH_OVERSHOOT"] * 3, [1.5] * 3, 0.25) == "PARTIAL"
    assert classify_swap_condition_requiring_both_months(["SWAP", "SWAP_WITH_OVERSHOOT", "PARTIAL"], [1, 1, 0.3], 0.25) == "PARTIAL"
    assert classify_swap_condition_requiring_both_months(["PARTIAL"] * 3, [0.1] * 3, 0.25) == "NONE"  # mean S < S_min
    assert classify_swap_condition_requiring_both_months(["ONE_SIDED", "ONE_SIDED", "SWAP"], [1.2, 1.2, 1], 0.25) == "ONE_SIDED"
    assert classify_swap_condition_requiring_both_months(["COLLAPSE", "COLLAPSE", "ONE_SIDED"], [0.5] * 3, 0.25) == "COLLAPSE"
    assert classify_swap_condition_requiring_both_months(["ONE_SIDED", "SWAP", "NONE"], [1.2, 1, 0], 0.25) == "NONE"


def _conditions(**classes_and_s):
    base = {c: {"valid": True, "condition_class": "NONE", "mean_S": 0.0} for c in ("T-lora4", "T-lora16", "T-lora64", "T-full")}
    for name, (cls, s, *valid) in classes_and_s.items():
        base[name.replace("_", "-")] = {"condition_class": cls, "mean_S": s, "valid": valid[0] if valid else True}
    return base


def test_outcome_logic_edge_cases_are_literal_and_flagged():
    # A/B applied literally when T-full itself does not move
    o = determine_gate_outcome(_conditions(T_lora64=("PARTIAL", 0.3), T_full=("NONE", 0.1)), FROZEN_RULE)
    assert o["outcome"] == "A" and {f["code"] for f in o["flags"]} >= {"T_FULL_DOES_NOT_MOVE_GEOMETRY"}
    # existential A even though the best rank (by class) misses the ratio; flagged
    o = determine_gate_outcome(_conditions(T_lora4=("PARTIAL", 0.6), T_lora64=("SWAP", 0.4), T_full=("SWAP", 1.0)), FROZEN_RULE)
    assert o["best_lora_rank"] == "T-lora64" and o["outcome"] == "A" and o["recommended_lora_rank"] == "T-lora4"
    assert o["outcome_if_only_the_best_lora_rank_is_compared"] == "B"
    assert "A_B_READING_DIFFERS" in {f["code"] for f in o["flags"]}
    # F with T-full NONE: not pre-specified
    o = determine_gate_outcome(_conditions(T_lora16=("COLLAPSE", 0.4), T_full=("NONE", 0.0)), FROZEN_RULE)
    assert (o["outcome"], o["sub_case"]) == ("F", "sub_case_not_pre_specified")
    # Amendment 3: ONE_SIDED T-full counts with COLLAPSE for the F sub-case; ONE_SIDED beats NONE for best LoRA
    o = determine_gate_outcome(_conditions(T_lora4=("ONE_SIDED", 1.2), T_full=("ONE_SIDED", 1.1)), PROPOSED_RULE)
    assert o["best_lora_rank"] == "T-lora4" and (o["outcome"], o["sub_case"]) == ("F", "full_ft_also_collapses_act_as_D")
    # COLLAPSE and ONE_SIDED tie on class rank under Amendment 3 -> mean S decides
    o = determine_gate_outcome(_conditions(T_lora4=("ONE_SIDED", 1.2), T_lora16=("COLLAPSE", 0.5), T_full=("SWAP", 1.0)),
                               PROPOSED_RULE)
    assert o["best_lora_rank"] == "T-lora4" and o["sub_case"] == "full_ft_moves_act_as_B"
    # D with an invalid LoRA rank is flagged
    o = determine_gate_outcome(_conditions(T_lora4=("SWAP", 1.0, False)), FROZEN_RULE)
    assert o["outcome"] == "D" and "D_WITH_INVALID_LORA_RANKS" in {f["code"] for f in o["flags"]}


# ----------------------------------------------------------------------------------------- gap criterion, arms, replication

def test_gap_failed_arm_is_descriptive_only(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "july_august", SWAP)
    result = decide(tmp_path, expected_runs, scenario)
    july = result["arms"]["july_august"]
    assert july["descriptive_only"] and not july["gap_criterion"]["passes"]
    assert july["outcome_by_rule"][FROZEN_RULE]["outcome"] == "C"  # still computed and reported...
    assert july["outcome_by_rule"][FROZEN_RULE]["descriptive_only"]
    assert result["decision"]["deciding_arm"] == "april_august"  # ...but never decides
    assert result["decision"]["outcome_by_rule"][FROZEN_RULE]["outcome"] == "D"
    assert any(f["code"] == "GAP_CRITERION_FAILED_DESCRIPTIVE_ONLY" and f["arm"] == "july_august" for f in result["flags"])
    assert not result["arms"]["april_august"]["descriptive_only"]
    assert "DESCRIPTIVE ONLY" in render_decision_report(result)


def test_deciding_arm_fallback_under_amendment_1d(tmp_path, expected_runs):
    assert select_deciding_months_arm({"april_august": True, "july_august": False})[0] == "april_august"
    assert select_deciding_months_arm({"april_august": False, "july_august": True})[0] == "july_august"
    arm, flags = select_deciding_months_arm({"april_august": False, "july_august": False})
    assert arm is None and flags[0]["code"] == "BOTH_MONTH_ARMS_FAILED_GAP"
    result = decide(tmp_path, expected_runs, Scenario().treat("T-full", "july_august", SWAP),
                    noise_overrides={"april_august": {"G": 20.0}, "july_august": {"G": 40.0}})
    assert result["decision"]["deciding_arm"] == "july_august"
    assert result["decision"]["outcome_by_rule"][FROZEN_RULE]["outcome"] == "C"


def test_replication_agreement_and_disagreement_are_flagged(tmp_path, expected_runs):
    agree = decide(tmp_path / "agree", expected_runs, Scenario())
    assert agree["decision"]["replication"]["agreement_with_deciding_arm_by_rule"] == {FROZEN_RULE: True, PROPOSED_RULE: True}
    assert "REPLICATION_AGREES" in flag_codes(agree)
    disagree = decide(tmp_path / "disagree", expected_runs, Scenario().treat("T-full", "tuesday_friday", SWAP))
    assert disagree["decision"]["replication"]["outcome_by_rule"][FROZEN_RULE]["outcome"] == "C"
    assert disagree["decision"]["outcome_by_rule"][FROZEN_RULE]["outcome"] == "D"  # the replication cannot override
    assert disagree["decision"]["replication"]["agreement_with_deciding_arm_by_rule"][FROZEN_RULE] is False
    assert "REPLICATION_DISAGREES" in flag_codes(disagree)
    assert "day-of-week circle" not in disagree["arms"]["april_august"]["outcome_by_rule"][FROZEN_RULE]["interpretation"]
    assert "day-of-week circle" in disagree["arms"]["tuesday_friday"]["outcome_by_rule"][FROZEN_RULE]["interpretation"]


# ----------------------------------------------------------------------------------------- secondaries

def test_secondaries_are_reported(tmp_path, expected_runs):
    scenario = Scenario().treat("T-full", "april_august", SWAP, accuracy=[0.95, 0.85, 0.95])
    result = decide(tmp_path, expected_runs, scenario)
    arm = result["arms"]["april_august"]
    assert len(arm["secondary"]["all_sites"]) == 13
    assert arm["secondary"]["all_sites"][PRIMARY_SITE]["site_label"] == "L7"
    assert arm["secondary"]["all_sites"][PRIMARY_SITE]["conditions"]["T-full"]["mean_S"] == pytest.approx(1.0)
    matched = arm["secondary"]["matched_behaviour"]["T-full"]["per_seed"]
    assert [m["step"] for m in matched] == [200, 400, 400]  # seed 1 reached 0.90 only after its best step (decoy 1.0)
    assert matched[1]["S"] == pytest.approx(0.77)
    row = next(r for r in arm["per_run_L7"] if r["run_name"] == "seeds__T-full__april_august__seed0")
    assert row["bystander_geometry"]["concept"] == "days_of_week" and "tuesday_friday_S" in row["bystander_geometry"]
    assert row["linear_cka_vs_base"] == pytest.approx(0.99) and row["rho_cyclic_unmoved_values"] == pytest.approx(0.9)
    assert row["behaviour"]["wikitext2_validation_perplexity"] == 60.0
    assert arm["conditions"]["T-full"]["delta_rho_local_moves_all_seeds_exceed_controls"]


def test_real_base_model_noise_floor_files_parse():
    terms, flags = load_noise_floor_terms()
    assert terms["april_august"].passes_gap_criterion and terms["tuesday_friday"].passes_gap_criterion
    assert not terms["july_august"].passes_gap_criterion  # Amendment 4 note: july_august is descriptive only at L7
    assert all(t.absolute_swap_score_percentile_97_5 < 0.25 for t in terms.values())  # -> S_min = 0.25
    assert not flags


# ----------------------------------------------------------------------------------------- outputs and the CLI

def test_outputs_are_strict_json_with_hashes_and_a_report(tmp_path, expected_runs):
    result = decide(tmp_path, expected_runs, Scenario().treat("T-full", "april_august", SWAP))
    json_path, report_path = write_decision_outputs(result, tmp_path / "out")
    loaded = json.loads(json_path.read_text())
    assert loaded["decision"]["outcome_by_rule"][FROZEN_RULE]["outcome"] == "C"
    assert len(loaded["input_files"]) == 1 + 2 + 54 * 4
    assert all(len(f["sha256"]) == 64 for f in loaded["input_files"])
    report = report_path.read_text()
    for heading in ("## Behavioural validity", "## Thresholds per arm", "## Per-run metrics at L7: april_august",
                    "## Flags", "## Interpretation choices"):
        assert heading in report


def test_cli_writes_outputs_and_refuses_incomplete_inputs(tmp_path, expected_runs):
    root = write_runs_root(tmp_path / "gate_runs", expected_runs, Scenario().treat("T-full", "april_august", SWAP))
    noise = write_noise_floor_files(tmp_path)
    command = [sys.executable, str(REPO_ROOT / "scripts" / "decide_gate_outcome.py"), "--runs-root", str(root),
               "--output", str(tmp_path / "out"), "--months-noise-floor", str(noise["months"]),
               "--days-noise-floor", str(noise["days_of_week"]), "--allow-dirty-tree"]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=REPO_ROOT)
    assert completed.returncode == 0, completed.stderr
    assert "amendment1c (original, reported alongside): outcome C" in completed.stdout
    decision = json.loads((tmp_path / "out" / "decision.json").read_text())
    assert decision["provenance"]["allow_dirty_tree_flag"] is True and "git_commit" in decision["provenance"]
    assert (tmp_path / "out" / "decision_report.md").is_file()
    (root / "seeds__T-full__april_august__seed0" / "run_complete.json").unlink()
    completed = subprocess.run(command[:5] + [str(tmp_path / "out2")] + command[6:], capture_output=True, text=True, cwd=REPO_ROOT)
    assert completed.returncode == 2 and "Refusing to decide" in completed.stderr
    assert "seeds__T-full__april_august__seed0" in completed.stderr
    assert not (tmp_path / "out2").exists()
