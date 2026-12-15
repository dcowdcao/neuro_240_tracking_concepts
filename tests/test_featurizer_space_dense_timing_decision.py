"""Pre-registration 11 decision rules on synthetic readouts (and the raw window on the real synced dense runs)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analysis import featurizer_space_dense_timing_decision as decision

REPO_ROOT = Path(__file__).resolve().parents[1]
STEPS = decision.WINDOW_STEPS


def _write_readouts(root: Path, config_id: str, run: str, s_values: dict[int, float | None], status_at: dict | None = None):
    for step in STEPS:
        if step == 0 and run != decision.BASE_MODEL_RUN:
            continue
        label = decision.link_label(config_id, run, step)
        months = {}
        for support in decision.SUPPORTS:
            value = s_values.get(step)
            months[support] = {"status": (status_at or {}).get(step)} if (status_at or {}).get(step) else {"S": value}
        path = root / "swap_metrics" / f"{label}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"label": label, "months": months}))


def _raw(onset: int, level: float = 0.3, em_onset: int | None = None):
    em_onset = onset if em_onset is None else em_onset
    return [{"step": s, "S": (level if s >= onset else 0.0), "test_critical_exact_match": (0.9 if s >= em_onset else 0.0)} for s in STEPS]


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    raw_onsets = {"T-lora4": 60, "T-lora16": 50, "T-lora64": 40, "T-full": 80}
    raw = {f"dense_timing__{c}__april_august__seed0": _raw(o) for c, o in raw_onsets.items()}
    raw.update({run: [{"step": s, "S": 0.01, "test_critical_exact_match": 0.0} for s in STEPS] for run in decision.CONTROL_RUNS})
    monkeypatch.setattr(decision, "raw_rows", lambda runs_root, run: raw[run])
    gate09 = tmp_path / "decision09.json"
    gate09.write_text(json.dumps({"arms": {"april_august": {"bands": {"B_S": 0.04, "B_EM": 0.03},
                                                              "runs": {run: {"steps": {"F_band": 50}} for run in raw}}}}))
    return tmp_path, raw, gate09


def _write_all(root, feature_onsets: dict, control_value=0.02, base_value=0.0, level=0.32, sae_only=False):
    for config_id in decision.FEATURIZERS:
        _write_readouts(root, config_id, decision.BASE_MODEL_RUN, {0: base_value})
        for run in decision.CONTROL_RUNS:
            _write_readouts(root, config_id, run, {s: control_value for s in STEPS})
        for condition, onset in feature_onsets.items():
            run = f"dense_timing__{condition}__april_august__seed0"
            _write_readouts(root, config_id, run, {s: (level if onset is not None and s >= onset else 0.0) for s in STEPS})


def test_same_onset_and_tracking(setup):
    root, _, gate09 = setup
    _write_all(root, {"T-lora4": 60, "T-lora16": 60, "T-lora64": 40, "T-full": 80})  # T-lora16: one checkpoint later
    result = decision.run_featurizer_space_dense_timing_decision(root, root, gate09)
    sae = result["analyses"]["sae_k48_owt|statistical"]
    assert sae["B_feat"] == pytest.approx(0.02) and sae["W"] == pytest.approx(0.10)
    assert [sae["runs"][r]["Q1_class"] for r in decision.TREATMENT_RUNS] == ["same", "same", "same", "same"]
    # T-lora16 at step 50: S_feat 0 vs S_raw 0.3 > W -> one non-tracking link of 80 (98.75%): TRACKS_MOSTLY
    assert result["primary"]["sae_k48_owt"] == {"representation_space": "sae_batchtopk", "Q1": "SAME_ONSET", "Q2": "TRACKS_MOSTLY"}
    assert sae["Q2"]["links"] == 80 and sae["Q2"]["links_tracking"] == 79


def test_tracking_outcomes():
    assert decision.q2_outcome([0.01] * 80, 0.1)["outcome"] == "TRACKS"
    assert decision.q2_outcome([0.01] * 72 + [0.5] * 8, 0.1)["outcome"] == "TRACKS_MOSTLY"
    assert decision.q2_outcome([0.01] * 71 + [0.5] * 9, 0.1)["outcome"] == "DOES_NOT_TRACK"
    assert decision.q2_outcome([0.01] * 79 + [None], 0.1)["outcome"] == "TRACKS_MOSTLY"  # uncomputable = not tracking


def test_lags_misses_leads_mixed_and_insufficient():
    assert decision.classify_onsets(None, 40) == "misses" and decision.classify_onsets(50, None) == "raw_undefined"
    assert decision.classify_onsets(50, 40) == "same" and decision.classify_onsets(60, 40) == "featurizer_later"
    assert decision.classify_onsets(20, 40) == "featurizer_earlier"
    assert decision.q1_outcome(["same", "same", "same", "misses"]) == "MIXED"
    assert decision.q1_outcome(["featurizer_later", "misses", "featurizer_later", "same"]) == "LAGS"
    assert decision.q1_outcome(["featurizer_earlier"] * 3 + ["same"]) == "LEADS"
    assert decision.q1_outcome(["same", "same", "raw_undefined", "raw_undefined"]) == "INSUFFICIENT"


def test_band_from_controls_and_base_link_delays_the_featurizer_onset(setup):
    root, _, gate09 = setup
    _write_all(root, {"T-lora4": 60, "T-lora16": 50, "T-lora64": 40, "T-full": 80}, base_value=0.35)  # noisy base refit
    sae = decision.run_featurizer_space_dense_timing_decision(root, root, gate09)["analyses"]["sae_k48_owt|statistical"]
    assert sae["B_feat"] == pytest.approx(0.35)  # the base-model link is in the band
    assert {sae["runs"][r]["Q1_class"] for r in decision.TREATMENT_RUNS} == {"misses"}  # 0.32 never exceeds 0.35
    assert sae["Q1"]["outcome"] == "LAGS"


def test_missing_readout_excludes_the_run_and_a_status_breaks_persistence(setup):
    root, _, gate09 = setup
    _write_all(root, {"T-lora4": 60, "T-lora16": 50, "T-lora64": 40, "T-full": 80})
    (root / "swap_metrics" / f"{decision.link_label('sae_k48_owt', 'dense_timing__T-full__april_august__seed0', 120)}.json").unlink()
    _write_readouts(root, "sae_k48_owt", "dense_timing__T-lora4__april_august__seed0",
                    {s: (0.32 if s >= 60 else 0.0) for s in STEPS}, status_at={150: "empty support"})
    sae = decision.run_featurizer_space_dense_timing_decision(root, root, gate09)["analyses"]["sae_k48_owt|statistical"]
    assert "excluded" in sae["runs"]["dense_timing__T-full__april_august__seed0"]
    assert sae["runs"]["dense_timing__T-lora4__april_august__seed0"]["F_feat"] == 160  # persists only after the gap
    assert sum(sae["Q1"]["counts"].values()) == 3


def test_raw_window_rows_from_the_real_synced_dense_runs():
    runs_root = REPO_ROOT / "data/gate_runs"
    if not (runs_root / decision.TREATMENT_RUNS[0]).exists():
        pytest.skip("pre-registration 09 runs not synced")
    for run in (*decision.TREATMENT_RUNS, *decision.CONTROL_RUNS):
        rows = decision.raw_rows(runs_root, run)
        assert [row["step"] for row in rows] == list(STEPS)
        assert all(isinstance(row["S"], float) for row in rows)


def test_report_renders(setup):
    root, _, gate09 = setup
    _write_all(root, {"T-lora4": 60, "T-lora16": 50, "T-lora64": 40, "T-full": None})
    result = decision.run_featurizer_space_dense_timing_decision(root, root, gate09)
    report = decision.render_report(result)
    assert "## Primary (statistical support)" in report and "misses" in report
