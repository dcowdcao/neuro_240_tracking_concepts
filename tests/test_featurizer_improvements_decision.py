"""Pre-registration 08 decision code on SYNTHETIC inputs only (generated files in the formats of
scripts/train_featurizer_configurations_on_gpt2.py and the gate's geometry records)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analysis import featurizer_improvements_preregistered_decision as decision
from src.featurizers import prereg08_plan as plan


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def concept(plateau=0.8, reached=None, preserves=True, fvu=0.4, unit_size=1):
    curve = [plateau * (i + 1) / 256 for i in range(256)]
    capture = {"selected_units": list(range(256)), "variance_curve": curve, "units_to_threshold": reached, "unit_size": unit_size}
    circle = lambda present: {"circle_present": present}  # noqa: E731
    return {"fvu_on_concept_prompts": fvu,
            "capture": {"statistical": capture, "geometric": dict(capture), "pca_dimensions_to_threshold": 8,
                        "random_dictionary": {"mean_units_to_threshold": 100.0}},
            "geometry": {"raw": circle(True), "full_reconstruction": circle(True),
                         "restricted_to_statistical_support": circle(preserves), "restricted_to_geometric_support": circle(preserves)}}


def build(tmp_path, months=None, swap_error=None, control_error=0.05, raw_s=0.4):
    """months[config_id] = concept() kwargs; swap_error[config_id] = |S_feat - S_raw| at the treatments."""
    months, swap_error = months or {}, swap_error or {}
    root, prereg03 = tmp_path / "featurizers_gpt2_prereg08", tmp_path / "featurizers_gpt2"
    for config in plan.configurations():
        fit = {"heldout_reconstruction": {"fvu": 0.2, "dead_fraction": 0.01}, "plateau_check": {"under_trained": False}}
        write((prereg03 / "fits" / f"{config.reuse_label}.json") if config.reuse_label else root / "fits" / f"{config.label}.json", fit)
        kwargs = {"unit_size": config.unit_size, **months.get(config.config_id, {})}
        write(root / "manifold_metrics" / f"{config.label}.json", {
            "label": config.label, "representation_space": "synthetic", "max_units": 256,
            "months": concept(**kwargs), "days_of_week": concept(unit_size=config.unit_size),
            "detector_selectivity": {"months|statistical": {"first_P_units": {"median_selectivity": 0.3, "distinct_top_values": 7}}}})
        if config.role != "candidate":
            continue
        for checkpoint in plan.swap_checkpoints():
            error = control_error if checkpoint["role"] == "control" else swap_error.get(config.config_id, 0.02)
            s_raw = raw_s if checkpoint["role"] == "treatment" else 0.0
            readout = {"S": s_raw + error, "S_per_value": [s_raw, s_raw], "order_flipped": False, "R": 1.0}
            write(root / "swap_metrics" / f"{plan.link_label(config, checkpoint['run'], checkpoint['step'])}.json",
                  {"months": {m: dict(readout) for m in decision.SWAP_METHODS}})
    gate = tmp_path / "gate_runs"
    for checkpoint in plan.swap_checkpoints():
        s_raw = raw_s if checkpoint["role"] == "treatment" else 0.0
        lines = [json.dumps({"step": step, "sites": {decision.PRIMARY_SITE: {"months": {"april_august": {"S": s_raw}}}}})
                 for step in range(0, checkpoint["step"] + 1, 100)]
        write(gate / checkpoint["run"] / "geometry_metrics_by_checkpoint.jsonl", None)
        (gate / checkpoint["run"] / "geometry_metrics_by_checkpoint.jsonl").write_text("\n".join(lines) + "\n")
    return root, prereg03, gate


def test_swap_tracking_band_and_missing_readouts():
    rows = {(c["run"], c["step"]): {"S": 0.5 + (0.08 if c["role"] == "treatment" else 0.15)} for c in plan.swap_checkpoints()}
    raw = {(c["run"], c["step"]): 0.5 for c in plan.swap_checkpoints()}
    result = decision.swap_tracking(rows, raw)
    assert result["control_band"] == pytest.approx(0.15) and result["tracks"]  # 0.08 <= max(0.10, 0.15)
    quiet = {k: ({"S": 0.5} if c["role"] == "control" else {"S": 0.62}) for c, k in zip(plan.swap_checkpoints(), rows)}
    assert decision.swap_tracking(quiet, raw)["control_band"] == 0.10 and not decision.swap_tracking(quiet, raw)["tracks"]
    missing = dict(rows)
    missing[next(iter(missing))] = {"status": "empty support"}
    assert not decision.swap_tracking(missing, raw)["tracks"]


def test_ranking_is_lexicographic():
    def readout(cid, preserves, tracks, plateau, fvu=0.4, d90=771, dims=48, data="owt"):
        return {"config_id": cid, "preserves": preserves, "tracks": tracks, "active_dimensions": dims, "data": data,
                "concepts": {"months": {"plateau_statistical": plateau, "concept_prompt_fvu": fvu, "D90_statistical": d90}}}

    rows = [readout("a", False, True, 0.99), readout("b", True, False, 0.99), readout("c", True, True, 0.70),
            readout("d", True, True, 0.80, fvu=0.5), readout("e", True, True, 0.80, fvu=0.3)]
    assert decision.decide_family(rows)["ranking"] == ["e", "d", "c", "b", "a"]
    tie = [readout("x", True, True, 0.8, dims=48, data="cal5"), readout("y", True, True, 0.8, dims=48, data="owt"),
           readout("z", True, True, 0.8, dims=24, data="cal5")]
    assert decision.decide_family(tie)["ranking"] == ["z", "y", "x"]


def test_end_to_end_family_winners_stage2_and_contrasts(tmp_path):
    months = {cid: {"plateau": 0.85} for cid in ("sae_k48_cal5", "bsf2_l24_cal5")}
    months["bsf3_l16_cal5"] = {"plateau": 0.95, "preserves": False}  # highest plateau but loses the circle
    months["sae_k96_owt"] = {"plateau": 0.99}  # a reference: never ranked
    root, prereg03, gate = build(tmp_path, months, swap_error={"sae_k48_cal5": 0.30})  # SAE winner candidate fails tracking
    result = decision.run_featurizer_improvements_decision(root, prereg03, gate, {"git_commit": "synthetic"})
    assert result["families"]["bsf"]["best_config_id"] == "bsf2_l24_cal5"
    assert result["families"]["sae"]["best_config_id"] != "sae_k48_cal5"  # it does not track: ranked below trackers
    assert result["configurations"]["sae_k48_cal5"]["tracks"] is False
    assert "sae_k96_owt" not in result["families"]["sae"]["ranking"] and len(result["configurations"]) == 15
    assert result["stage2"]["winner_config_id"] == "bsf2_l24_cal5" and result["stage2"]["run"] is False
    factors = {c["factor"]: c for c in result["factor_contrasts"]}
    assert factors["block size 3 -> 2 (48 dims, cal5)"]["plateau_statistical_b_minus_a"] == pytest.approx(0.85 - 0.95)
    assert "BatchTopK -> Matryoshka (k = 48, owt)" in factors
    assert result["configurations"]["bsf2_l24_cal5"]["concepts"]["months"]["U90_statistical"] == 257
    assert result["configurations"]["bsf2_l24_cal5"]["concepts"]["months"]["D90_statistical"] == 514
    assert len(result["inputs"]) == 6 + 15 + 15 + 13 * 6
    report = decision.render_report(result)
    assert "## Best configuration per family" in report and "bsf2_l24_cal5" in report


def test_stage2_readout_included_when_present(tmp_path):
    root, prereg03, gate = build(tmp_path)
    config = plan.config_by_id()["bsf2_l24_cal5_t100m"]
    write(root / "fits" / f"{config.label}.json", {"heldout_reconstruction": {"fvu": 0.15, "dead_fraction": 0.0}, "plateau_check": {}})
    write(root / "manifold_metrics" / f"{config.label}.json", {"max_units": 256, "months": concept(unit_size=2), "days_of_week": concept(unit_size=2)})
    for checkpoint in plan.swap_checkpoints():
        s_raw = 0.4 if checkpoint["role"] == "treatment" else 0.0
        write(root / "swap_metrics" / f"{plan.link_label(config, checkpoint['run'], checkpoint['step'])}.json",
              {"months": {m: {"S": s_raw} for m in decision.SWAP_METHODS}})
    result = decision.run_featurizer_improvements_decision(root, prereg03, gate)
    assert result["stage2"]["run"] and result["stage2"]["readout"]["train_tokens"] == 100_000_000
    assert any(c["factor"] == "tokens 30M -> 100M" for c in result["factor_contrasts"])


def test_refusals(tmp_path):
    root, prereg03, gate = build(tmp_path)
    label = plan.config_by_id()["bsf3_l8_cal5"].label
    metrics = json.loads((root / "manifold_metrics" / f"{label}.json").read_text())
    metrics["max_units"] = 64
    write(root / "manifold_metrics" / f"{label}.json", metrics)
    (prereg03 / "fits" / "base__vanilla_bsf__l8__seed0.json").unlink()
    with pytest.raises(decision.FeaturizerImprovementsInputError) as refusal:
        decision.run_featurizer_improvements_decision(root, prereg03, gate)
    assert "max_units 64" in str(refusal.value) and "base__vanilla_bsf__l8__seed0.json" in str(refusal.value)
    with pytest.raises(decision.FeaturizerImprovementsInputError, match="geometry_metrics_by_checkpoint.jsonl"):
        root2, prereg03_2, _ = build(tmp_path / "b")
        decision.run_featurizer_improvements_decision(root2, prereg03_2, tmp_path / "no_gate_runs")


def test_cli_refuses_dirty_tree_and_writes_outputs(tmp_path, capsys):
    import scripts.decide_featurizer_improvements_outcome as cli

    root, prereg03, gate = build(tmp_path)
    common = ["--metrics-root", str(root), "--prereg03-root", str(prereg03), "--gate-runs-root", str(gate), "--output", str(tmp_path / "out")]
    assert cli.main(common, provenance={"git_tree_dirty": True, "git_dirty_paths": ["x"]}) == 2
    assert cli.main(common, provenance={"git_tree_dirty": False, "git_commit": "c"}) == 0
    written = json.loads((tmp_path / "out" / "decision.json").read_text())
    assert written["stage2"]["winner_config_id"] in [c.config_id for c in plan.configurations() if c.role == "candidate"]
    assert "stage 2 (100M tokens)" in capsys.readouterr().out
