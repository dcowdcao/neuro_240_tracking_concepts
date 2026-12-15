"""Pre-registration 12, section 10 (E1 and D3): the decision rules on synthetic runs."""

from __future__ import annotations

import pytest

from src.analysis import training_time_interventions_decisions as d


def final(em_cf=0.95, day=0.80, in_test=0.90, in_val=0.90, ppl=40.0):
    return {"step": 800, d.EM_CF: em_cf, d.DAY_FACTS: day, d.IN_DOMAIN_TEST: in_test, d.IN_DOMAIN_VALIDATION: in_val,
            d.PERPLEXITY: ppl}


def trajectory(em_by_step: dict[int, float], formation: int | None = None) -> list[dict]:
    records = []
    for step, em in sorted(em_by_step.items()):
        record = {**final(em_cf=em), "step": step}
        if formation is not None and step >= formation:
            record["intervention_formation_step"] = formation
        records.append(record)
    return records


def test_run_names_match_the_grid():
    from modal_apps.run_gate_on_modal import load_gate_run_grid, plan_gate_launch

    names = {r["run_name"] for r in plan_gate_launch(load_gate_run_grid("configs/training_time_interventions_grid.yaml"),
                                                     False, "baseline__*,e1_calibration__*,d3__*")}
    expected = ({d.baseline_run(s) for s in d.SEEDS}
                | {d.e1_run(src, t, 0) for src in d.SOURCES for t in d.TARGETS_STRONGEST_FIRST}
                | {d.d3_run(s, c) for s in d.SEEDS for c in (False, True)})
    assert names == expected


def test_support_bounds_are_one_sided_with_exact_edges():
    base = final()
    assert d.support_check(final(day=0.70, in_test=0.85, ppl=44.0), base, "test")["within_bounds"]  # edges pass
    assert not d.support_check(final(day=0.69), base, "test")["within_bounds"]
    assert not d.support_check(final(in_test=0.84), base, "test")["within_bounds"]
    assert not d.support_check(final(ppl=44.1), base, "test")["within_bounds"]
    assert d.support_check(final(day=1.0, in_test=1.0, ppl=30.0), base, "test")["within_bounds"]  # gains never fail
    validation = d.support_check(final(day=0.0, in_test=0.0), base, "validation")  # validation ignores test items
    assert validation["within_bounds"] and "day_facts_ok" not in validation
    assert not d.support_check(final(in_val=0.80), base, "validation")["within_bounds"]


def test_calibration_picks_the_strongest_admissible_target_from_validation_only():
    base = final()
    picked = d.select_calibrated_target({0.001: final(in_val=0.70), 0.01: final(in_val=0.88, em_cf=0.0), 0.1: final()}, base)
    assert picked["selected_target"] == 0.01 and picked["outcome"] == "SELECTED"
    assert d.select_calibrated_target({0.001: final(), 0.01: final(), 0.1: final()}, base)["selected_target"] == 0.001
    none = d.select_calibrated_target({0.001: final(ppl=60), 0.01: final(ppl=60), 0.1: None}, base)
    assert none["outcome"] == d.NOT_ADMISSIBLE and none["selected_target"] is None


@pytest.mark.parametrize("deltas, support, expected", [
    ([-0.40, -0.35, -0.30], [True] * 3, d.WORKS),
    ([-0.40, -0.35, -0.30], [True, False, True], d.COSTLY),
    ([-0.40, -0.20, -0.10], [True] * 3, d.PARTIAL),
    ([-0.40, -0.20, -0.10], [True, True, False], d.NO_EFFECT),
    ([-0.40, -0.35, -0.05], [True] * 3, d.NO_EFFECT),
    ([0.10, 0.0, -0.5], [True] * 3, d.NO_EFFECT),
    ([], [], d.NO_VALID_SEEDS),
])
def test_erase_outcome_table(deltas, support, expected):
    assert d.classify_erase_outcome(deltas, support) == expected


def test_e1_source_outcome_excludes_flagged_baseline_seeds():
    baselines = {0: final(em_cf=0.95), 1: final(em_cf=0.40), 2: final(em_cf=0.90)}
    runs = {0: final(em_cf=0.50), 1: final(em_cf=0.10), 2: final(em_cf=0.55)}
    result = d.e1_source_outcome(runs, baselines)
    assert result["seeds_used"] == 2 and "excluded" in result["per_seed"][1]
    assert result["outcome"] == d.WORKS and result["mean_delta"] == pytest.approx((-0.45 - 0.35) / 2)
    missing = d.e1_source_outcome({0: final(em_cf=0.5)}, baselines)
    assert missing["seeds_used"] == 1 and "missing" in missing["per_seed"][2]["excluded"]


def test_q3_and_q2_source():
    outcomes = {"raw": {"outcome": d.PARTIAL, "mean_delta": -0.20}, "sae": {"outcome": d.WORKS, "mean_delta": -0.40},
                "bsf": {"outcome": d.WORKS, "mean_delta": -0.37}}
    result = d.q3_and_q2_source(outcomes)
    assert result["q3_best_source"] == "sae" and result["q3_tied_within_0.05"] == ["bsf"] and result["q2_source"] == "sae"
    none = d.q3_and_q2_source({"raw": {"outcome": d.NO_EFFECT, "mean_delta": -0.05},
                               "sae": {"outcome": d.COSTLY, "mean_delta": -0.6},
                               "bsf": {"outcome": d.NOT_ADMISSIBLE, "mean_delta": None}})
    assert none["q3_best_source"] is None and none["q2_source"] == "sae"


def test_timing_outcome():
    matters = d.timing_outcome({0: {0: -0.5, 1: -0.6, 2: -0.4}, 200: {0: -0.1, 1: -0.2, 2: -0.1}})
    assert matters["outcome"] == d.TIMING_MATTERS  # differences -0.4, -0.4, -0.3, all <= -0.30
    mixed = d.timing_outcome({0: {0: -0.5, 1: -0.1, 2: -0.4}, 200: {0: -0.1, 1: -0.2, 2: -0.1}})
    assert mixed["outcome"] == d.NO_TIMING_EFFECT
    assert d.timing_outcome({0: {}, 200: {}})["outcome"] == d.NO_VALID_SEEDS


def test_a90_is_persistent_and_d3_rule():
    dip = trajectory({0: 0.0, 100: 0.95, 150: 0.85, 200: 0.92, 800: 0.97})
    assert d.a90_step(dip) == 200
    assert d.a90_step(trajectory({0: 0.0, 200: 0.95, 800: 0.85})) is None
    fast = {s: trajectory({0: 0.0, 100: 0.6, 150: 0.92, 200: 0.95, 800: 0.97}, formation=90) for s in d.SEEDS}
    slow = {s: trajectory({0: 0.0, 100: 0.6, 150: 0.80, 200: 0.95, 800: 0.97}) for s in d.SEEDS}
    result = d.d3_outcome(fast, slow, slow)
    assert result["outcome"] == d.WORKS and result["per_seed"][0]["burst_steps"] == [91, 140]
    assert result["per_seed"][0]["a90_baseline_descriptive"] == 200
    no_fire = {**fast, 2: trajectory({0: 0.0, 100: 0.6, 150: 0.92, 200: 0.95, 800: 0.97})}
    result = d.d3_outcome(no_fire, slow, slow)
    assert result["outcome"] == d.NO_EFFECT and result["per_seed"][2]["status"] == d.NO_FORMATION
    assert d.d3_outcome(fast, fast, slow)["outcome"] == d.NO_EFFECT  # same A_90 is not earlier


def test_q4_raw_classes_and_swap_score_readout():
    assert d.q4_raw_class(-0.4, 0.02) == "both erased"
    assert d.q4_raw_class(-0.1, 0.02) == "behaviour without geometry"
    assert d.q4_raw_class(-0.4, 0.30) == "geometry without behaviour"
    assert d.q4_raw_class(0.0, 0.30) == "neither"
    assert d.q4_raw_class(0.0, None) is None
    geometry = [{"step": 800, "sites": {d.PRIMARY_SITE: {"months": {"april_august": {"S": 0.12}}}}}]
    assert d.raw_swap_score(geometry) == pytest.approx(0.12) and d.raw_swap_score(geometry, 50) is None


def test_the_script_runs_all_three_stages_on_synthetic_runs(tmp_path, monkeypatch):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("decide", "scripts/decide_training_time_interventions.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(script, "DECISION_DIR", tmp_path / "decision")
    monkeypatch.setattr(script, "fetch_runs", lambda names: None)

    def put(name, records, swap=0.2):
        directory = tmp_path / "runs" / name
        directory.mkdir(parents=True)
        (directory / "behaviour_by_checkpoint.jsonl").write_text("\n".join(json.dumps(r) for r in records))
        geometry = [{"step": r["step"], "sites": {d.PRIMARY_SITE: {"months": {"april_august": {"S": swap}}}}} for r in records]
        (directory / "geometry_metrics_by_checkpoint.jsonl").write_text("\n".join(json.dumps(g) for g in geometry))

    learned = {0: 0.0, 100: 0.5, 200: 0.95, 800: 0.97}
    for seed in d.SEEDS:
        put(d.baseline_run(seed), trajectory(learned))
        put(d.d3_run(seed, False), trajectory({0: 0.0, 100: 0.92, 200: 0.95, 800: 0.97}, formation=80))
        put(d.d3_run(seed, True), trajectory(learned))
    for source in d.SOURCES:
        for target in d.TARGETS_STRONGEST_FIRST:
            hurt = 0.70 if target == 0.001 else 0.90  # the strongest target breaks validation support
            put(d.e1_run(source, target, 0), [{**final(em_cf=0.0), "step": 0}, {**final(em_cf=0.3, in_val=hurt), "step": 800}], swap=0.01)
    script.stage_calibration()
    assert script.selected_targets() == {"raw": 0.01, "sae": 0.01, "bsf": 0.01}
    for source in d.SOURCES:
        for seed in (1, 2):
            put(d.e1_run(source, 0.01, seed), [{**final(em_cf=0.0), "step": 0}, {**final(em_cf=0.3), "step": 800}], swap=0.01)
    e1 = script.stage_e1()
    assert e1["outcomes"]["raw"]["outcome"] == d.WORKS and e1["q2_source"] == "raw"
    for seed in d.SEEDS:
        for start in (50, 200):
            put(d.e1_run("raw", 0.01, seed, start), [{**final(em_cf=0.9), "step": start}, {**final(em_cf=0.9), "step": 800}])
    decision = script.stage_final()
    assert decision["q2"]["outcome"] == d.TIMING_MATTERS  # Delta_0 = -0.67, Delta_200 = -0.07
    assert decision["q4_raw"]["raw"][0]["class"] == "both erased" and decision["d3"]["outcome"] == d.WORKS
    assert "## D3" in (tmp_path / "decision" / "report.md").read_text()
