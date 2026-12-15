"""Pre-registration 16, sections 6-7 (month-token activation patching): the decision rules on synthetic summaries.

Every summary here is synthetic (tmp_path); no result of any trained model is read.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.analysis import month_token_activation_patching_decisions as d

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "month_token_activation_patching_models.yaml"
ENTRIES = d.load_model_entries(CONFIG)
LABEL = {(entry["group"], entry["seed"]): entry["label"] for entry in ENTRIES}

DEFAULT_WHOLE = [1.0] * 7 + [0.2] * 6  # H = 6 (L6)
DEFAULT_RANDOM = [i / 100 for i in range(20)]  # band = 0.18 + 0.05 * 0.01 = 0.1805


def _curve(values, default: float) -> list:
    if values is None:
        return [default] * len(d.SITE_NAMES)
    if isinstance(values, dict):
        return [values.get(site, default) for site in d.SITE_NAMES]
    return list(values)


def _patch_row(patch: str, site: str, rate, random_index=None, num_pairs: int = 1000, num_scored: int = 900) -> dict:
    scored = 0 if rate is None else num_scored
    return {"patch": patch, "site": site, "random_index": random_index, "num_pairs": num_pairs, "num_scored": scored,
            "follows_source_cf": rate, "keeps_original": None if rate is None else round(1.0 - rate, 6),
            "follows_source_true": None if rate is None else 0.0,
            "real_answer_for_target": rate, "other": None if rate is None else 0.0,
            "em_cf": None, "em_true": None, "em_cf_clean": None, "em_true_clean": None}


def _ablation_row(site: str, em_cf, em_cf_clean: float) -> dict:
    return {"patch": d.ABLATE_RAW, "site": site, "random_index": None, "num_pairs": 192, "num_scored": 192,
            "follows_source_cf": None, "keeps_original": None, "follows_source_true": None,
            "real_answer_for_target": None, "other": None, "em_cf": em_cf, "em_true": 0.02,
            "em_cf_clean": em_cf_clean, "em_true_clean": 0.01}


def synthetic_summary(entry: dict, *, ia_whole=None, ia_raw=None, ia_raw_l7: float = 0.1, ia_sae: float | None = 0.0,
                      ia_bsf: float | None = 0.0, random_l7=None, ablated_em_cf=None, em_cf_clean: float = 0.95,
                      validity: dict | None = None, smoke_test: bool = False, schema_version: int = 1) -> dict:
    """A schema-valid patching_summary.json for one config entry (pre-registration 16 runner schema, version 1).

    ia_whole / ia_raw / ablated_em_cf: 13 values or {site: value}; random_l7: the 20 random IAs at L7 (elsewhere the
    default 0.00..0.19). An IA of None writes a row with num_scored 0 and follows_source_cf null."""
    whole = _curve(ia_whole, 0.2) if ia_whole is not None else list(DEFAULT_WHOLE)
    raw = _curve(ia_raw, 0.1)
    if ia_raw is None or (isinstance(ia_raw, dict) and d.DIRECTION_SITE not in ia_raw):
        raw[d.site_index(d.DIRECTION_SITE)] = ia_raw_l7
    ablated = _curve(ablated_em_cf, em_cf_clean)
    rows = []
    for index, site in enumerate(d.SITE_NAMES):
        rows.append(_patch_row(d.WHOLE, site, whole[index], num_pairs=12672, num_scored=11000))
        rows.append(_patch_row(d.DIRECTION_RAW, site, raw[index]))
        randoms = list(random_l7) if site == d.DIRECTION_SITE and random_l7 is not None else DEFAULT_RANDOM
        rows += [_patch_row(d.DIRECTION_RANDOM, site, randoms[i], random_index=i) for i in range(20)]
        rows.append(_ablation_row(site, ablated[index], em_cf_clean))
    rows.append(_patch_row(d.DIRECTION_SAE, d.DIRECTION_SITE, ia_sae))
    rows.append(_patch_row(d.DIRECTION_BSF, d.DIRECTION_SITE, ia_bsf))
    checks = {"v1_against_plain_forward_max_abs_logit_difference": 2e-4, "fast_path_check_max_abs_logit_difference": 1e-4,
              "fast_path_check_num_top1_mismatches": 0, "fast_path_check_num_passes_checked": 4000,
              "v1_l0_whole_max_abs_logit_difference": 3e-6, "v1_num_pairs_checked": 12672,
              "v2_l12_whole_num_changed_answers": 0, "v2_num_pairs_checked": 12672,
              "v3_raw_l7_cosine_with_committed": 0.99995}
    checks.update(validity or {})
    model = {field: entry[field] for field in ("label", "group", "seed", "e1_source", "run_name", "step")}
    model["checkpoint_directory"] = f"gate_runs/{entry['run_name']}/checkpoint_weights/step{entry['step']:05d}/"
    return {"schema_version": schema_version, "preregistration": d.PREREGISTRATION, "smoke_test": smoke_test,
            "model": model, "site_names": list(d.SITE_NAMES),
            "clean": {"num_target_statements": 1152, "em_cf_all": 0.97, "em_cf_critical": 0.95,
                      "em_cf_april_august_start": em_cf_clean, "em_true_april_august_start": 0.01},
            "rows": rows, "validity": checks, "timing": {"seconds": 1.0}, "provenance": {"synthetic": True}}


def scenario_overrides() -> dict[str, dict]:
    """One synthetic data set that reaches a different outcome in each slot of Q1-Q4 (see the expected values in
    test_full_decision_on_the_scenario)."""
    overrides = {entry["label"]: {} for entry in ENTRIES}

    def put(group, seed, **kwargs):
        overrides[LABEL[(group, seed)]].update(kwargs)

    for seed in d.SEEDS:
        # Q1: baseline H = 6 (default); E1 raw H = 8 -> LATER; E1 sae H = 4 -> EARLIER; E1 bsf 8, 8, 7 -> NO_SHIFT
        put("prereg12_e1_raw", seed, ia_whole=[1.0] * 9 + [0.1] * 4)
        put("prereg12_e1_sae", seed, ia_whole=[1.0] * 5 + [0.1] * 8)
        put("prereg12_e1_bsf", seed, ia_whole=[1.0] * (9 if seed < 2 else 8) + [0.1] * (4 if seed < 2 else 5))
        # Q2 / Q3 on direction_raw at L7 (band 0.1805 unless set): baseline 0.6 -> USES
        put("prereg12_baseline", seed, ia_raw_l7=0.6)
        put("prereg12_e1_raw", seed, ia_raw_l7=0.3)  # Delta -0.30 -> REDUCES; Q2 NOT_USED
        put("prereg12_e1_sae", seed, ia_raw_l7=0.9)  # Delta +0.30 -> INCREASES; Q2 USES
        put("prereg12_e1_bsf", seed, ia_raw_l7=0.9 if seed < 2 else 0.7)  # Delta 0.3, 0.3, 0.1 -> NO_DIFFERENCE
        put("prereg09_lora16", seed, ia_raw_l7=0.7, ia_sae=0.9)  # raw PARTLY (seed 1 band 0.88), sae USES
        put("prereg09_full", seed, ia_raw_l7=0.45, ia_bsf=0.9 if seed == 0 else 0.2)  # raw NOT_USED, bsf PARTLY
    put("prereg09_lora16", 1, random_l7=[0.70 + i / 100 for i in range(20)])  # band 0.8805 > 0.7
    # Q4: baseline erases at L3 and L4 (L4 seed 0 exactly 0.30), not at L5 (seed 2 drop 0.25)
    for seed in d.SEEDS:
        put("prereg12_baseline", seed, ablated_em_cf={"L3": 0.60, "L4": 0.65 if seed == 0 else 0.55,
                                                       "L5": 0.70 if seed == 2 else 0.60})
    # E1 bsf: one undefined ablation readout at L9 (seed 0), drops of 0.5 elsewhere at L9 -> not erased
    for seed in d.SEEDS:
        put("prereg12_e1_bsf", seed, ablated_em_cf={"L9": None if seed == 0 else 0.45})
    return overrides


def build_summaries(overrides: dict[str, dict] | None = None) -> dict[str, dict]:
    overrides = overrides or {}
    return {entry["label"]: synthetic_summary(entry, **overrides.get(entry["label"], {})) for entry in ENTRIES}


def write_summaries(root: Path, summaries: dict[str, dict]) -> Path:
    for label, summary in summaries.items():
        directory = root / label
        directory.mkdir(parents=True, exist_ok=True)
        (directory / d.SUMMARY_FILENAME).write_text(json.dumps(summary))
    return root


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------------------- config and refusal

def test_config_is_the_eighteen_model_list_of_section_2():
    assert d.config_problems(ENTRIES) == []
    assert len(ENTRIES) == 18 and {entry["group"] for entry in ENTRIES} == set(d.GROUPS)
    broken = [dict(entry) for entry in ENTRIES[:-1]]
    broken[9]["e1_source"] = "sae"
    problems = d.config_problems(broken)
    assert any("17 models" in p for p in problems) and any("prereg12_e1_bsf has seeds [0, 1]" in p for p in problems)
    assert any("e1_source 'sae'" in p for p in problems)


def test_a_schema_valid_synthetic_summary_has_no_problems():
    summary = synthetic_summary(ENTRIES[0])
    assert d.summary_problems(ENTRIES[0], summary) == []
    assert len(summary["rows"]) == 13 * (1 + 1 + 20 + 1) + 2


@pytest.mark.parametrize("change, expected", [
    (lambda s: s.update(smoke_test=True), "smoke_test is True"),
    (lambda s: s.update(schema_version=2), "schema_version is 2"),
    (lambda s: s.pop("smoke_test"), "smoke_test is None"),
    (lambda s: s["model"].update(step=800), "model.step is 800"),
    (lambda s: s["model"].update(label="someone_else"), "model.label"),
    (lambda s: s.update(site_names=list(d.SITE_NAMES[:-1])), "site_names"),
    (lambda s: s.update(rows=[r for r in s["rows"] if not (r["patch"] == d.DIRECTION_RANDOM and r["random_index"] == 19
                                                          and r["site"] == "L7")]), "1 required rows are missing"),
    (lambda s: s.update(rows=[r for r in s["rows"] if r["patch"] != d.DIRECTION_SAE]), "('direction_sae', 'L7', None)"),
    (lambda s: s["rows"].append(dict(s["rows"][0])), "appears more than once"),
])
def test_refusal_reasons(change, expected):
    summaries = build_summaries()
    change(summaries[ENTRIES[0]["label"]])
    with pytest.raises(d.PatchingDecisionRefused) as refusal:
        d.decide_month_token_patching(ENTRIES, summaries)
    assert any(ENTRIES[0]["label"] in reason and expected in reason for reason in refusal.value.reasons), refusal.value.reasons


def test_refusal_when_a_config_label_has_no_summary():
    summaries = build_summaries()
    del summaries[ENTRIES[5]["label"]]
    with pytest.raises(d.PatchingDecisionRefused) as refusal:
        d.decide_month_token_patching(ENTRIES, summaries)
    assert refusal.value.reasons == [f"{ENTRIES[5]['label']}: no {d.SUMMARY_FILENAME}"]


def test_unreadable_summary_is_refused(tmp_path):
    write_summaries(tmp_path, build_summaries())
    (tmp_path / ENTRIES[3]["label"] / d.SUMMARY_FILENAME).write_text("{not json")
    with pytest.raises(d.PatchingDecisionRefused, match="not valid JSON"):
        d.decide_from_files(tmp_path, CONFIG)


# ----------------------------------------------------------------------------------------- readouts and validity

def test_interchange_rate_is_undefined_without_scored_pairs():
    assert d.interchange_rate({"num_scored": 10, "follows_source_cf": 0.4}) == pytest.approx(0.4)
    assert d.interchange_rate({"num_scored": 0, "follows_source_cf": 0.0}) is None
    assert d.interchange_rate({"num_scored": None, "follows_source_cf": 0.7}) is None
    assert d.interchange_rate({"num_scored": 5, "follows_source_cf": None}) is None
    assert d.interchange_rate({"num_scored": 5, "follows_source_cf": float("nan")}) is None
    assert d.interchange_rate(None) is None
    assert d.ablation_drop({"em_cf": 0.65, "em_cf_clean": 0.95}) == pytest.approx(0.30)
    assert d.ablation_drop({"em_cf": None, "em_cf_clean": 0.95}) is None


@pytest.mark.parametrize("override, check, passed", [
    ({}, "v1", True),
    ({"v1_l0_whole_max_abs_logit_difference": 1e-4}, "v1", True),  # the edge passes
    ({"v1_l0_whole_max_abs_logit_difference": 1.01e-4}, "v1", False),
    ({"v1_l0_whole_max_abs_logit_difference": None}, "v1", False),
    ({"v1_l0_whole_max_abs_logit_difference": float("nan")}, "v1", False),
    ({"v1_num_pairs_checked": 0}, "v1", False),
    ({"v1_num_pairs_checked": 12671}, "v1", False),  # must cover every pair of whole at L0_embed (section 6)
    ({}, "v2", True),
    ({"v2_l12_whole_num_changed_answers": 1}, "v2", False),
    ({"v2_l12_whole_num_changed_answers": None}, "v2", False),
    ({"v2_num_pairs_checked": 0}, "v2", False),
    ({"v2_num_pairs_checked": 12671}, "v2", False),  # must cover every pair of whole at L12
    ({"v3_raw_l7_cosine_with_committed": 0.999}, "v3", True),  # the edge passes
    ({"v3_raw_l7_cosine_with_committed": 0.9989}, "v3", False),
    ({"v3_raw_l7_cosine_with_committed": None}, "v3", False),
    ({}, "v4", True),
    ({"fast_path_check_max_abs_logit_difference": 1e-3}, "v4", True),  # the edge passes
    ({"fast_path_check_max_abs_logit_difference": 1.1e-3}, "v4", False),
    ({"v1_against_plain_forward_max_abs_logit_difference": 1.1e-3}, "v4", False),
    ({"fast_path_check_num_top1_mismatches": 4}, "v4", True),  # 0.1% of 4,000
    ({"fast_path_check_num_top1_mismatches": 5}, "v4", False),
    ({"fast_path_check_num_passes_checked": 0}, "v4", False),
    ({"fast_path_check_max_abs_logit_difference": None}, "v4", False),
])
def test_validity_checks_and_edges(override, check, passed):
    result = d.validity_checks(synthetic_summary(ENTRIES[0], validity=override))
    assert result[check]["passed"] is passed
    assert result["passed"] is passed and (result["failures"] == []) is passed
    if not passed:
        assert result["failures"][0].startswith(check.upper())


def test_a_failed_check_in_any_model_makes_the_analysis_invalid_and_reports_no_outcome():
    summaries = build_summaries(scenario_overrides())
    label = LABEL[("prereg12_e1_sae", 2)]
    summaries[label]["validity"]["v2_l12_whole_num_changed_answers"] = 3
    summaries[LABEL[("prereg09_full", 0)]]["validity"].pop("v3_raw_l7_cosine_with_committed")
    decision = d.decide_month_token_patching(ENTRIES, summaries)
    assert decision["status"] == d.INVALID
    assert all(decision[key] is None for key in ("q1", "q2", "q3", "q4", "descriptive", "undefined_readouts"))
    assert decision["invalid_reasons"] == [f"{LABEL[('prereg09_full', 0)]}: V3 cosine is None (not a number)",
                                           f"{label}: V2 whole at L12 changed 3 answers (must be 0)"]
    assert decision["validity"][label]["v2"]["passed"] is False and decision["validity"][LABEL[("prereg09_full", 1)]]["passed"]


# ----------------------------------------------------------------------------------------- Q1

def _sites(values) -> dict:
    return dict(zip(d.SITE_NAMES, values))


def test_handoff_site_is_the_last_site_meeting_the_threshold():
    assert d.handoff_site_index(_sites(DEFAULT_WHOLE)) == 6
    assert d.handoff_site_index(_sites([1.0, 0.9, 0.3, 0.6] + [0.1] * 9)) == 3  # not contiguous from L0: still the last
    assert d.handoff_site_index(_sites([1.0] * 5 + [0.5] + [0.49999] * 7)) == 5  # exactly 0.5 counts
    assert d.handoff_site_index(_sites([1.0] * 4 + [None] * 9)) == 3  # undefined IA does not meet it
    assert d.handoff_site_index(_sites([0.4] * 13)) is None
    assert d.handoff_site_index(_sites([None] * 13)) is None
    assert d.handoff_site_index(_sites([0.2] * 12 + [0.9])) == 12


@pytest.mark.parametrize("differences, expected", [
    ({0: 2, 1: 3, 2: 2}, d.E1_MOVES_HANDOFF_LATER),
    ({0: -2, 1: -5, 2: -2}, d.E1_MOVES_HANDOFF_EARLIER),
    ({0: 2, 1: 2, 2: 1}, d.NO_HANDOFF_SHIFT),
    ({0: 2, 1: -2, 2: 2}, d.NO_HANDOFF_SHIFT),
    ({0: 0, 1: 0, 2: 0}, d.NO_HANDOFF_SHIFT),
    ({0: 3, 1: 3, 2: None}, d.NO_HANDOFF_SHIFT),  # an undefined H: the rule needs all 3 seeds
    ({0: 3, 1: 3}, d.NO_HANDOFF_SHIFT),
])
def test_handoff_shift_rule(differences, expected):
    assert d.classify_handoff_shift(differences) == expected


# ----------------------------------------------------------------------------------------- Q2

def test_band_is_the_numpy_linear_95th_percentile_of_all_20_random_directions():
    assert d.random_direction_band(DEFAULT_RANDOM) == pytest.approx(0.1805)
    values = list(np.random.default_rng(0).uniform(size=20))
    assert d.random_direction_band(values) == pytest.approx(float(np.percentile(values, 95)))
    assert d.random_direction_band(DEFAULT_RANDOM[:19]) is None
    assert d.random_direction_band(DEFAULT_RANDOM[:19] + [None]) is None


@pytest.mark.parametrize("rate, band, used", [
    (0.5, 0.4, True),  # exactly 0.5 counts
    (0.9, 0.1805, True),
    (0.6, 0.6, False),  # equal to the band is not above it
    (0.7, 0.8805, False),
    (0.45, 0.1, False),  # above the band but below 0.5
    (None, 0.1, False),
    (0.9, None, False),
])
def test_direction_used_by_one_run(rate, band, used):
    assert d.direction_used(rate, band) is used


@pytest.mark.parametrize("used, expected", [
    ([True, True, True], d.USES_THE_DIRECTION),
    ([True, False, True], d.PARTLY),
    ([False, True, False], d.PARTLY),
    ([False, False, False], d.NOT_USED),
    ([], d.NOT_USED),
])
def test_direction_use_classes(used, expected):
    assert d.classify_direction_use(used) == expected


# ----------------------------------------------------------------------------------------- Q3 and Q4

@pytest.mark.parametrize("deltas, expected", [
    ({0: 0.1 - 0.4, 1: -0.5, 2: -0.31}, d.E1_REDUCES_DIRECTION_USE),  # 0.1 - 0.4 = -0.30000000000000004
    ({0: 0.3 - 0.6, 1: -0.3, 2: -0.9}, d.E1_REDUCES_DIRECTION_USE),
    ({0: 0.7 - 0.4, 1: 0.5, 2: 0.30}, d.E1_INCREASES_DIRECTION_USE),  # 0.7 - 0.4 = 0.29999999999999993
    ({0: -0.5, 1: -0.5, 2: -0.29}, d.NO_DIFFERENCE),
    ({0: -0.5, 1: 0.5, 2: -0.5}, d.NO_DIFFERENCE),
    ({0: -0.5, 1: -0.5, 2: None}, d.NO_DIFFERENCE),
])
def test_direction_use_change_rule(deltas, expected):
    assert d.classify_direction_use_change(deltas) == expected


@pytest.mark.parametrize("drops, erased", [
    ([0.95 - 0.65, 0.4, 0.31], True),  # 0.95 - 0.65 = 0.29999999999999993 counts
    ([0.4, 0.4, 0.29], False),
    ([0.4, None, 0.4], False),
    ([], False),
])
def test_ablation_rule(drops, erased):
    assert d.ablation_erases_swap(drops) is erased


# ----------------------------------------------------------------------------------------- the whole decision

def test_full_decision_on_the_scenario():
    decision = d.decide_month_token_patching(ENTRIES, build_summaries(scenario_overrides()))
    assert decision["status"] == d.DECIDED and decision["invalid_reasons"] == []

    q1 = decision["q1"]
    assert q1["per_model"][LABEL[("prereg12_baseline", 0)]]["H"] == 6
    assert q1["per_model"][LABEL[("prereg12_baseline", 0)]]["H_site"] == "L6"
    assert {source: r["outcome"] for source, r in q1["e1_vs_baseline"].items()} == {
        "raw": d.E1_MOVES_HANDOFF_LATER, "sae": d.E1_MOVES_HANDOFF_EARLIER, "bsf": d.NO_HANDOFF_SHIFT}
    assert [q1["e1_vs_baseline"]["bsf"]["per_seed"][s]["difference"] for s in d.SEEDS] == [2, 2, 1]

    q2 = decision["q2"]["outcomes"]
    assert {group: q2[group][d.DIRECTION_RAW]["outcome"] for group in d.GROUPS} == {
        "prereg09_lora16": d.PARTLY, "prereg09_full": d.NOT_USED, "prereg12_baseline": d.USES_THE_DIRECTION,
        "prereg12_e1_raw": d.NOT_USED, "prereg12_e1_sae": d.USES_THE_DIRECTION, "prereg12_e1_bsf": d.USES_THE_DIRECTION}
    assert q2["prereg09_lora16"][d.DIRECTION_RAW]["runs_using"] == 2
    assert q2["prereg09_lora16"][d.DIRECTION_SAE]["outcome"] == d.USES_THE_DIRECTION
    assert q2["prereg09_full"][d.DIRECTION_BSF]["outcome"] == d.PARTLY
    assert q2["prereg12_baseline"][d.DIRECTION_SAE]["outcome"] == d.NOT_USED
    assert decision["q2"]["per_model"][LABEL[("prereg09_lora16", 1)]]["band_L7"] == pytest.approx(0.8805)
    assert decision["q2"]["limitation_section_8"].startswith("The April↔August pairs cannot separate two readings.")

    q3 = decision["q3"]
    assert {source: r["outcome"] for source, r in q3.items()} == {
        "raw": d.E1_REDUCES_DIRECTION_USE, "sae": d.E1_INCREASES_DIRECTION_USE, "bsf": d.NO_DIFFERENCE}
    assert q3["raw"]["per_seed"][0]["delta"] == pytest.approx(-0.30)

    q4 = decision["q4"]
    assert q4["prereg12_baseline"]["sites_where_ablation_erases_swap"] == ["L3", "L4"]
    assert q4["prereg12_baseline"]["per_site"]["L5"]["outcome"] == d.SWAP_NOT_ERASED
    assert all(q4[group]["sites_where_ablation_erases_swap"] == [] for group in d.GROUPS if group != "prereg12_baseline")

    undefined = decision["undefined_readouts"]
    assert [(u["model"], u["patch"], u["site"]) for u in undefined] == [(LABEL[("prereg12_e1_bsf", 0)], d.ABLATE_RAW, "L9")]
    means = decision["descriptive"]["group_seed_means"]["prereg12_e1_bsf"]
    assert means["ablation_em_cf_by_site"]["L9"] is None and means["ablation_em_cf_by_site"]["L8"] == pytest.approx(0.95)


def test_undefined_interchange_rates_never_meet_a_threshold_and_are_listed():
    overrides = scenario_overrides()
    for seed in d.SEEDS:  # baseline: no scored pairs for direction_raw at L7, and one random direction undefined
        overrides[LABEL[("prereg12_baseline", seed)]].update(ia_raw_l7=None)
    overrides[LABEL[("prereg12_e1_sae", 0)]]["random_l7"] = DEFAULT_RANDOM[:19] + [None]
    decision = d.decide_month_token_patching(ENTRIES, build_summaries(overrides))
    assert decision["q2"]["outcomes"]["prereg12_baseline"][d.DIRECTION_RAW]["outcome"] == d.NOT_USED
    assert decision["q2"]["per_model"][LABEL[("prereg12_e1_sae", 0)]]["band_L7"] is None
    assert decision["q2"]["outcomes"]["prereg12_e1_sae"][d.DIRECTION_RAW]["outcome"] == d.PARTLY
    assert all(decision["q3"][source]["outcome"] == d.NO_DIFFERENCE for source in d.E1_SOURCES)
    assert all(decision["q3"][source]["per_seed"][0]["delta"] is None for source in d.E1_SOURCES)
    listed = {(u["model"], u["patch"], u["site"], u["random_index"]) for u in decision["undefined_readouts"]}
    assert (LABEL[("prereg12_baseline", 1)], d.DIRECTION_RAW, "L7", None) in listed
    assert (LABEL[("prereg12_e1_sae", 0)], d.DIRECTION_RANDOM, "L7", 19) in listed


# ----------------------------------------------------------------------------------------- the scripts, end to end

def test_decision_script_and_plot_script_end_to_end(tmp_path):
    results = write_summaries(tmp_path / "results", build_summaries(scenario_overrides()))
    output = tmp_path / "decision"
    decide = load_script("decide_month_token_activation_patching_outcomes")
    argv = ["--results-root", str(results), "--config", str(CONFIG), "--output-directory", str(output)]
    assert decide.main(argv) == 0
    decision = json.loads((output / "decision.json").read_text())
    assert decision["status"] == d.DECIDED
    assert decision["q3"]["raw"]["outcome"] == d.E1_REDUCES_DIRECTION_USE
    assert decision["q1"]["e1_vs_baseline"]["sae"]["per_seed"]["0"]["H_e1"] == 4
    report = (output / "report.md").read_text()
    for heading in ("## Validity (section 6)", "## Q1:", "## Q2:", "## Q3:", "## Q4 (secondary)",
                    "## Descriptive per-site curves", "## Undefined readouts"):
        assert heading in report
    assert "**Status: DECIDED**" in report and d.LIMITATION_APRIL_AUGUST_PAIRS in report
    q2_section = report.split("## Q2:")[1].split("## Q3:")[0]
    assert "The April↔August pairs cannot separate two readings." in q2_section
    assert "| prereg12_baseline | L3, L4 |" in report

    plot = load_script("plot_month_token_activation_patching_curves")
    figures = tmp_path / "figures"
    assert plot.main(["--results-root", str(results), "--config", str(CONFIG), "--output-directory", str(figures)]) == 0
    for suffix in (".png", ".pdf"):
        path = figures / f"{plot.OUTPUT_STEM}{suffix}"
        assert path.exists() and path.stat().st_size > 10_000


def test_scripts_on_invalid_and_refused_inputs(tmp_path):
    decide = load_script("decide_month_token_activation_patching_outcomes")
    plot = load_script("plot_month_token_activation_patching_curves")

    invalid = build_summaries()
    invalid[ENTRIES[0]["label"]]["validity"]["v1_l0_whole_max_abs_logit_difference"] = 0.01
    results = write_summaries(tmp_path / "invalid", invalid)
    argv = ["--results-root", str(results), "--config", str(CONFIG)]
    assert decide.main(argv + ["--output-directory", str(tmp_path / "invalid_decision")]) == 1
    report = (tmp_path / "invalid_decision" / "report.md").read_text()
    assert "**Status: INVALID**" in report and "## Validity failures" in report and "## Q1:" not in report
    assert json.loads((tmp_path / "invalid_decision" / "decision.json").read_text())["q2"] is None
    assert plot.main(argv + ["--output-directory", str(tmp_path / "invalid_figures")]) == 1
    assert not (tmp_path / "invalid_figures").exists()

    smoke = build_summaries()
    smoke[ENTRIES[7]["label"]]["smoke_test"] = True
    results = write_summaries(tmp_path / "smoke", smoke)
    argv = ["--results-root", str(results), "--config", str(CONFIG)]
    assert decide.main(argv + ["--output-directory", str(tmp_path / "smoke_decision")]) == 2
    assert not (tmp_path / "smoke_decision").exists()
    assert plot.main(argv + ["--output-directory", str(tmp_path / "smoke_figures")]) == 2
    assert not (tmp_path / "smoke_figures").exists()
