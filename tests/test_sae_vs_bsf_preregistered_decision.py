"""Pre-registration 03 decision code (src/analysis/sae_vs_bsf_preregistered_decision.py) on SYNTHETIC inputs only:
a generated metrics root with the file formats of scripts/train_featurizers_on_gpt2.py and a generated gate record."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.analysis import sae_vs_bsf_preregistered_decision as decision
from src.featurizers import modal_launch_plan as plan

KINDS = ("batchtopk_sae", "vanilla_bsf")
UNIT_SIZE = {"batchtopk_sae": 1, "vanilla_bsf": 3}


# ----------------------------------------------------------------------------------------- synthetic builders

def circle(present: bool) -> dict:
    return {"rho_cyclic": 0.8 if present else 0.1, "rho_linear": 0.2, "rho_cyclic_minus_linear": 0.6, "c1_p_value": 0.001,
            "c2_ci_low": 0.1, "c2_ci_high": 0.9, "c3_mean_angular_error_degrees": 20.0, "c3_p_value": 0.001,
            "c3_chosen_alphas": [1.0] * 12, "passes_c1": present, "passes_c2": present, "passes_c3": present,
            "circle_present": present}


def capture(method: str, units: int | None, unit_size: int, first_unit: int = 0) -> dict:
    count = units if units is not None else 64
    return {"method": method, "unit_size": unit_size, "selected_units": list(range(first_unit, first_unit + count)),
            "variance_curve": [min(1.0, 0.95 * (i + 1) / count) for i in range(count)], "variance_threshold": 0.9,
            "units_to_threshold": units, "elbow_units": 1, "implementation": "synthetic",
            "dimensions_to_threshold": None if units is None else units * unit_size}


def concept_payload(kind, u_stat=3, u_geom=2, raw=True, preserves_stat=True, preserves_geom=True, first_unit=0):
    size = UNIT_SIZE[kind]
    alignment = {"matched_dimensions": {"units": [0], "principal_angles_degrees": [1.0, 4.0], "max_angle_degrees": 4.0},
                 "two_dimensions": None}
    return {"num_values": 12, "num_templates": 24, "fvu_on_concept_prompts": 0.1,
            "capture": {"statistical": capture("statistical", u_stat, size, first_unit),
                        "geometric": capture("geometric", u_geom, size, first_unit),
                        "pca_dimensions_to_threshold": 2,
                        "random_dictionary": {"units_to_threshold_per_seed": [10], "mean_units_to_threshold": 10.0, "num_seeds_not_reached": 0}},
            "geometry": {"raw": circle(raw), "full_reconstruction": circle(True),
                         "restricted_to_geometric_support": circle(preserves_geom),
                         "restricted_to_statistical_support": circle(preserves_stat)},
            "plane_alignment": {"ridge_alpha": 1.0, **{f"{p}__{m}_support": alignment for p in ("probe_plane", "encoding_plane")
                                                     for m in ("statistical", "geometric")}}}


def metric_file(label, kind, months=None, days=None):
    return {"representation_space": decision.REPRESENTATION_SPACE.get(kind, kind), "label": label, "model": "base",
            "months": months or concept_payload(kind), "days_of_week": days or concept_payload(kind)}


def fit_file(label, kind, steps, warm, fvu=0.1, under_trained=False, dead=0.01):
    return {"representation_space": decision.REPRESENTATION_SPACE[kind], "label": label,
            "spec": {"kind": kind, "input_dimension": 768, "num_units": 6144 if kind == "batchtopk_sae" else 2048,
                     "active_units": 48, "unit_size": UNIT_SIZE[kind], "aux_loss_coefficient": 1 / 32},
            "settings": {"lr": 3e-4, "seed": 0, "batch_size": 4096, "warm_started": warm, "device": "cuda"},
            "steps_trained": steps, "tokens_seen": steps * 4096, "runtime_seconds": 1.0,
            "heldout_reconstruction": {"fvu": fvu, "dead_fraction": dead, "num_dead_units": 0, "mean_active_units": 16.0,
                                       "mean_active_dimensions": 48.0, "num_samples": 1000},
            "plateau_check": {"under_trained": under_trained, "relative_drop": 0.0, "reference_step": 1, "final_step": steps},
            "training_curve": [], "model": "base", "text_source": "openwebtext"}


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def gate_record(moved: dict | None = None) -> dict:
    """Raw-activation gate decision record: per-run classes at best_step and per-arm thresholds."""
    moved = moved or {}
    arms = {}
    for arm in ("april_august", "tuesday_friday"):
        rows, conditions = [], {}
        for run, last in {**plan.G5_TREATMENT_CHAINS, **plan.CONTROL_CHAINS}.items():
            if decision.GATE_RUN_ARM[run] != arm:
                continue
            condition = run.split("__")[1]
            cls = moved.get(condition, "NONE")
            rows.append({"run_name": run, "condition": condition, "seed": 0, "analysis_step": last,
                         "class": {"amendment3": cls, "amendment1c": cls}})
            conditions[condition] = {"classes": {"amendment3": {"condition": cls, "per_seed": [cls] * 3},
                                                 "amendment1c": {"condition": cls, "per_seed": [cls] * 3}}}
        arms[arm] = {"thresholds": {"B_S": 0.2, "B_m": 0.3, "S_min": 0.25, "R_min": 0.5}, "per_run_L7": rows, "conditions": conditions}
    return {"arms": arms}


def build_root(tmp_path, level=16, seed_overrides=None, fit_overrides=None, link_overrides=None, gate_moved=None):
    """A complete synthetic metrics root. seed_overrides[(seed, kind, concept)] = concept_payload kwargs;
    fit_overrides[label] = fit_file kwargs; link_overrides[(chain block, kind)] = callable(index) -> concept kwargs."""
    root = tmp_path / "featurizers_gpt2"
    seed_overrides, fit_overrides, link_overrides = seed_overrides or {}, fit_overrides or {}, link_overrides or {}
    sweep_fvu = {8: 0.30, 16: 0.15, 32: 0.10} if level == 16 else {8: 0.15, 16: 0.12, 32: 0.10}
    for lvl in plan.ACTIVE_BLOCKS_GRID:
        for kind in KINDS:
            label = plan.base_fit_label(kind, lvl, 0)
            write_json(root / "fits" / f"{label}.json", fit_file(label, kind, 7324, False, **{"fvu": sweep_fvu[lvl], **fit_overrides.get(label, {})}))
    for seed in (1, 2):
        for kind in KINDS:
            label = plan.base_fit_label(kind, level, seed)
            write_json(root / "fits" / f"{label}.json", fit_file(label, kind, 7324, False, **fit_overrides.get(label, {})))
    write_json(root / "sparsity_selection.json", {"selected_active_blocks": level, "rule_applied": "1", "seed": 0})
    for seed in (0, 1, 2):
        for kind in KINDS:
            label = plan.base_fit_label(kind, level, seed)
            write_json(root / "manifold_metrics" / f"{label}.json", metric_file(
                label, kind, concept_payload(kind, **seed_overrides.get((seed, kind, "months"), {})),
                concept_payload(kind, **seed_overrides.get((seed, kind, "days_of_week"), {}))))
    write_json(root / "manifold_metrics" / "sae_pretrained_jb.json", metric_file("sae_pretrained_jb", "batchtopk_sae"))
    for job in plan.preregistered_jobs():
        if job.operation != "chain_fits":
            continue
        for link in job.links:
            for kind in KINDS:
                label = f"{link.label_prefix(level)}__{kind}"
                write_json(root / "fits" / f"{label}.json", fit_file(label, kind, 1220, True, **fit_overrides.get(label, {})))
                kwargs = link_overrides.get((job.block, kind), lambda index: {})(link.index)
                write_json(root / "manifold_metrics" / f"{label}.json",
                           metric_file(label, kind, concept_payload(kind, **kwargs), concept_payload(kind, **kwargs)))
    gate_path = tmp_path / "gate_decision.json"
    write_json(gate_path, gate_record(gate_moved))
    return root, gate_path


def decide(tmp_path, **kwargs):
    root, gate = build_root(tmp_path, **kwargs)
    return decision.run_sae_vs_bsf_decision(root, gate, provenance={"git_commit": "synthetic", "git_tree_dirty": False})


# ----------------------------------------------------------------------------------------- unit rules

def test_u90_cap_and_d90():
    assert decision.units_to_threshold_or_cap({"units_to_threshold": None}) == 65
    row = decision.replicate_comparison(concept_payload("batchtopk_sae", u_stat=None), concept_payload("vanilla_bsf", u_stat=None), "statistical")
    assert row["U90"] == {"batchtopk_sae": 65, "vanilla_bsf": 65} and row["D90"] == {"batchtopk_sae": 65, "vanilla_bsf": 195}
    assert row["compactness"] == "TIE" and row["dimension_efficiency"] == "SAE_LEANER"


def test_replicate_comparison_directions_and_preservation():
    row = decision.replicate_comparison(concept_payload("batchtopk_sae", u_stat=6, preserves_stat=False),
                                        concept_payload("vanilla_bsf", u_stat=1), "statistical")
    assert (row["compactness"], row["dimension_efficiency"]) == ("BSF_FEWER", "BSF_LEANER")  # D90 3 < 6
    assert row["preserves"] == {"batchtopk_sae": False, "vanilla_bsf": True} and row["preserves_only_in"] == "bsf"
    row = decision.replicate_comparison(concept_payload("batchtopk_sae", u_stat=4), concept_payload("vanilla_bsf", u_stat=2), "statistical")
    assert (row["compactness"], row["dimension_efficiency"]) == ("BSF_FEWER", "SAE_LEANER")  # D90 4 < 6
    skipped = concept_payload("vanilla_bsf")
    skipped["geometry"]["restricted_to_statistical_support"] = {"skipped": "empty support"}
    assert decision.preserves_geometry(skipped["geometry"], "statistical") is False


def test_aggregation_all_and_majority():
    reps = [{"c": "BSF_FEWER"}, {"c": "BSF_FEWER"}, {"c": "TIE"}]
    agg = decision.aggregate_directions(reps, "c", ("BSF_FEWER", "SAE_FEWER", "TIE"))
    assert agg["BSF_FEWER"] == {"seeds": 2, "of": 3, "level": "MAJORITY"} and agg["SAE_FEWER"]["level"] is None
    assert decision.aggregate_directions(reps[:2], "c", ("BSF_FEWER",))["BSF_FEWER"]["level"] == "ALL"


def levels(**values):
    return {d: {"seeds": 3, "of": 3, "level": values.get(d)} for d in values} | {
        d: {"seeds": 0, "of": 3, "level": None} for d in ("BSF_FEWER", "SAE_FEWER", "TIE", "BSF_LEANER", "SAE_LEANER") if d not in values}


@pytest.mark.parametrize("quality, compactness, dimension, preserves, expected", [
    (True, {"BSF_FEWER": "ALL"}, {}, (3, 0), "Q"),  # Q is checked first
    (False, {"BSF_FEWER": "ALL"}, {"BSF_LEANER": "ALL"}, (2, 2), "B1"),
    (False, {"BSF_FEWER": "ALL"}, {}, (2, 1), "B1"),  # D90 tie does not favour the SAE
    (False, {"BSF_FEWER": "ALL"}, {"SAE_LEANER": "ALL"}, (3, 0), "B2"),
    (False, {"BSF_FEWER": "ALL"}, {}, (1, 2), "E"),  # BSF fewer units but preserves less: neither B row nor S
    (False, {"SAE_FEWER": "ALL"}, {"SAE_LEANER": "ALL"}, (3, 3), "S"),
    (False, {"BSF_FEWER": "MAJORITY"}, {"SAE_LEANER": "ALL"}, (1, 2), "S"),  # compactness not significant + D90 SAE + SAE preserves more
    (False, {"BSF_FEWER": "MAJORITY"}, {"SAE_LEANER": "ALL"}, (2, 2), "E"),
    (False, {}, {}, (3, 3), "E"),
])
def test_rq2_decision_table_first_row_that_applies(quality, compactness, dimension, preserves, expected):
    bsf, sae = preserves
    row = decision.rq2_decision_row(quality, levels(**compactness), levels(**dimension), {"vanilla_bsf": bsf, "batchtopk_sae": sae})
    assert row == expected


def test_quality_failure_by_median_fvu_or_majority_under_trained():
    good = [{"heldout_reconstruction": {"fvu": 0.1}, "plateau_check": {"under_trained": False}}] * 3
    assert not decision.quality_check({"batchtopk_sae": good, "vanilla_bsf": good})["quality_failure"]
    high = [{"heldout_reconstruction": {"fvu": f}, "plateau_check": {"under_trained": False}} for f in (0.1, 0.25, 0.3)]
    assert decision.quality_check({"batchtopk_sae": good, "vanilla_bsf": high})["quality_failure"]  # median 0.25 > 0.20
    flagged = [{"heldout_reconstruction": {"fvu": 0.1}, "plateau_check": {"under_trained": u}} for u in (True, True, None)]
    result = decision.quality_check({"batchtopk_sae": flagged, "vanilla_bsf": good})
    assert result["quality_failure"] and result["per_kind"]["batchtopk_sae"]["num_plateau_check_missing"] == 1


def test_noise_bands_and_outside():
    points = [{"heldout_fvu": 1.0, "circle_present_raw": True}, {"heldout_fvu": 3.0, "circle_present_raw": True},
              {"heldout_fvu": None, "circle_present_raw": None}]
    band = decision.noise_band(points, "heldout_fvu")
    assert band == {"min": 1.0, "max": 3.0, "num_links": 2}
    assert decision.outside_band(4.0, band) and not decision.outside_band(2.0, band) and decision.outside_band(None, band) is None
    boolean_band = decision.noise_band(points, "circle_present_raw")
    assert boolean_band == {"values_seen": [True], "num_links": 2}
    assert decision.outside_band(False, boolean_band) and not decision.outside_band(True, boolean_band)
    assert decision.jaccard([1, 2, 3], [2, 3, 4]) == 0.5 and decision.jaccard([], []) == 1.0


# ----------------------------------------------------------------------------------------- featurizer-space swap metrics

def planted_months(rng, swap=False, scale=1.0, d=8, templates=24):
    """12 months on a circle in a fixed plane of R^d plus template noise; swap exchanges April (3) and August (7)."""
    basis = np.linalg.qr(np.random.default_rng(0).standard_normal((d, d)))[0][:, :2]
    order = list(range(12))
    if swap:
        order[3], order[7] = order[7], order[3]
    angles = 2 * np.pi * np.asarray(order) / 12
    centroids = scale * np.stack([np.cos(angles), np.sin(angles)], axis=1) @ basis.T
    return centroids[:, None, :] + 0.05 * rng.standard_normal((12, templates, d))


def test_featurizer_space_swap_metrics_detect_a_planted_swap():
    rng = np.random.default_rng(1)
    plane = decision.build_featurizer_space_base_plane(planted_months(rng))
    unchanged = decision.featurizer_space_swap_metrics(plane, planted_months(rng), (3, 7))
    swapped = decision.featurizer_space_swap_metrics(plane, planted_months(rng, swap=True), (3, 7))
    assert abs(unchanged["S"]) < 0.1 and not unchanged["order_flipped"] and unchanged["R"] == pytest.approx(1.0, abs=0.1)
    assert swapped["S"] == pytest.approx(1.0, abs=0.1) and swapped["order_flipped"]
    assert all(f == pytest.approx(1.0, abs=0.1) for f in swapped["S_per_value"])
    thresholds = {"B_S": 0.2, "B_m": 0.3, "S_min": 0.25, "R_min": 0.5}
    assert decision.featurizer_space_classes(swapped, thresholds, b_feat=0.1)["amendment3"] == "SWAP"
    assert decision.featurizer_space_classes(unchanged, thresholds, b_feat=0.1)["amendment3"] == "NONE"
    collapsed = decision.featurizer_space_swap_metrics(plane, planted_months(rng, scale=0.2), (3, 7))
    assert collapsed["R"] == pytest.approx(0.2, abs=0.1)
    assert decision.featurizer_space_classes(collapsed, thresholds, b_feat=0.1)["amendment3"] == "COLLAPSE"
    # B_feat above a moved fraction turns the move into noise (B_m -> max(B_m, B_feat))
    partial = {"S": 0.6, "S_per_value": [0.6, 0.6], "order_flipped": False, "R": 1.0}
    assert decision.featurizer_space_classes(partial, thresholds, b_feat=0.1)["amendment3"] == "PARTIAL"
    assert decision.featurizer_space_classes(partial, thresholds, b_feat=0.7)["amendment3"] == "NONE"
    assert decision.featurizer_space_classes(partial, thresholds, b_feat=0.7)["B_m_featurizer"] == 0.7


# ----------------------------------------------------------------------------------------- end to end (synthetic root)

def bsf_better_overrides():
    """BSF needs 1 block (3 dims), SAE 6 atoms, in every seed; both preserve: months -> B1."""
    return {(seed, kind, "months"): {"u_stat": 1 if kind == "vanilla_bsf" else 6} for seed in (0, 1, 2) for kind in KINDS}


def test_end_to_end_b1_on_months_with_days_disagreement_flagged(tmp_path):
    result = decide(tmp_path, seed_overrides=bsf_better_overrides())
    rq2 = result["rq2"]["gpt2"]
    assert rq2["outcome"] == "B1" and rq2["decided_by"] == "months, statistical capture"
    assert rq2["replication_days_outcome"] == "E"  # days left equal (U90 3 vs 3; D90 3 < 9 favours the SAE in all seeds)
    assert {f["code"] for f in result["flags"]} >= {"days_disagree_with_months", "featurizer_space_swap_inputs_missing", "rq4_gpt2_descriptive"}
    assert result["rq2"]["boards"]["status"].startswith("not run") and result["rq4"]["boards"]["status"].startswith("not run")
    assert set(result["representation_spaces"]) == {"raw_activations", "sae_batchtopk", "bsf_vanilla", "sae_pretrained_jb"}
    assert len(result["interpretation_choices"]) == len(decision.INTERPRETATION_CHOICES)
    assert len(result["inputs"]) == 1 + 108 + 105 + 1 and all(len(i["sha256"]) == 64 for i in result["inputs"])


def test_end_to_end_quality_failure_wins(tmp_path):
    overrides = {plan.base_fit_label("vanilla_bsf", 16, s): {"under_trained": True} for s in (1, 2)}
    result = decide(tmp_path, seed_overrides=bsf_better_overrides(), fit_overrides=overrides)
    assert result["rq2"]["gpt2"]["outcome"] == "Q"
    assert {"under_trained_fits", "rq2_depends_on_flagged_fits"} <= {f["code"] for f in result["flags"]}


def test_invalid_replicates_do_not_count_as_preserving(tmp_path):
    # seed 2: raw circle absent; SAE preserves there and the BSF does not, which must not count for the SAE
    overrides = bsf_better_overrides()
    overrides[(2, "batchtopk_sae", "months")] = {"u_stat": 6, "raw": False}
    overrides[(2, "vanilla_bsf", "months")] = {"u_stat": 1, "raw": False, "preserves_stat": False}
    result = decide(tmp_path, seed_overrides=overrides)
    table = result["rq2"]["gpt2"]["tables"]["months|statistical"]
    assert table["invalid_replicate_seeds"] == [2] and table["num_valid_replicates"] == 2
    assert table["preserves_counts_valid_replicates"] == {"batchtopk_sae": 2, "vanilla_bsf": 2}
    assert result["rq2"]["gpt2"]["outcome"] == "B1"


def test_rq4_trajectories_bands_and_raw_class_comparison(tmp_path):
    # G5 links need more units than every control link: outside the pooled control band
    links = {("G5", kind): (lambda i: {"u_stat": 20 + i}) for kind in KINDS}
    links |= {("NC", kind): (lambda i: {"u_stat": 3 + (i % 2)}) for kind in KINDS}
    links |= {("G6", kind): (lambda i: {"u_stat": 3, "first_unit": 1}) for kind in KINDS}
    result = decide(tmp_path, link_overrides=links, gate_moved={"T-full": "PARTIAL"})
    rq4 = result["rq4"]["gpt2"]
    assert rq4["rule_applies"] and rq4["moved_conditions_with_g5_chain"] == [{"arm": "april_august", "condition": "T-full", "class": "PARTIAL"}]
    band = rq4["noise_bands"]["batchtopk_sae|months|U90_statistical"]
    assert band["controls_pooled"] == {"min": 3.0, "max": 4.0, "num_links": 20} and band["null_chain"]["num_links"] == 7
    chain = rq4["chains"]["G5_chain__T-full__april_august"]
    assert [link["step"] for link in chain["links_by_kind"]["vanilla_bsf"]] == list(range(100, 701, 100))
    point = chain["links_by_kind"]["vanilla_bsf"][0]["concepts"]["months"]
    assert point["U90_statistical"] == 21 and point["D90_statistical"] == 63
    assert point["outside_bands"]["U90_statistical"]["controls_pooled"] is True
    null_point = rq4["chains"]["G6_chain__base_null"]["links_by_kind"]["batchtopk_sae"][0]["concepts"]["months"]
    assert null_point["support_stability_statistical"] == pytest.approx(2 / 4)  # {1,2,3} vs base {0,1,2}
    comparison = {(c["chain"], c["kind"]): c for c in rq4["best_step_class_comparison"]}
    entry = comparison[("G5_chain__T-full__april_august", "batchtopk_sae")]
    assert entry["step"] == 700 == entry["raw_analysis_step"] and entry["raw_class"]["amendment3"] == "PARTIAL"
    assert entry["featurizer_space"]["statistical"] == {"status": "not computed (inputs missing)"}
    assert rq4["tracks_labels"].startswith("not assigned")


def test_rq4_rule_does_not_apply_when_no_condition_moved(tmp_path):
    result = decide(tmp_path)
    assert not result["rq4"]["gpt2"]["rule_applies"]
    assert "rq4_gpt2_descriptive" in {f["code"] for f in result["flags"]}


def test_swap_geometry_inputs_give_b_feat_and_featurizer_space_classes(tmp_path):
    root, gate = build_root(tmp_path)
    rng = np.random.default_rng(3)
    days = lambda: planted_months(rng)[:7]  # noqa: E731 (shape [7, T, d]; geometry is irrelevant for this check)
    labels = [plan.base_fit_label(kind, 16, 0) for kind in KINDS] + [
        f"{link.label_prefix(16)}__{kind}" for job in plan.preregistered_jobs() if job.operation == "chain_fits"
        for link in job.links for kind in KINDS]
    for label in labels:
        swapped = "g5__seeds__T-full__april_august__seed0__step00700" in label
        arrays = {f"{c}__{m}": (planted_months(rng, swap=swapped) if c == "months" else days()) for c in decision.CONCEPTS for m in decision.METHODS}
        (root / decision.SWAP_GEOMETRY_DIR).mkdir(exist_ok=True)
        np.savez(root / decision.SWAP_GEOMETRY_DIR / f"{label}.npz", **arrays)
    result = decision.run_sae_vs_bsf_decision(root, gate, provenance={})
    rq4 = result["rq4"]["gpt2"]
    assert rq4["swap_metrics_computed"] and rq4["B_feat"]["batchtopk_sae|statistical|april_august"] < 0.2
    comparison = {(c["chain"], c["kind"]): c for c in rq4["best_step_class_comparison"]}
    assert comparison[("G5_chain__T-full__april_august", "vanilla_bsf")]["featurizer_space"]["statistical"]["classes"]["amendment3"] == "SWAP"
    assert comparison[("G5_chain__T-lora4__april_august", "vanilla_bsf")]["featurizer_space"]["statistical"]["classes"]["amendment3"] == "NONE"
    (root / decision.SWAP_GEOMETRY_DIR / f"{labels[-1]}.npz").unlink()
    with pytest.raises(decision.SaeVsBsfDecisionInputError, match="npz is missing"):
        decision.run_sae_vs_bsf_decision(root, gate)


# ----------------------------------------------------------------------------------------- refusals

def test_refuses_missing_and_incomplete_inputs(tmp_path):
    root, gate = build_root(tmp_path)
    (root / "manifold_metrics" / "sae_pretrained_jb.json").unlink()
    chain_label = next(p.stem for p in (root / "fits").glob("g6__*__batchtopk_sae.json"))
    (root / "fits" / f"{chain_label}.json").unlink()
    with pytest.raises(decision.SaeVsBsfDecisionInputError) as refusal:
        decision.run_sae_vs_bsf_decision(root, gate)
    assert "missing manifold_metrics/sae_pretrained_jb.json" in str(refusal.value)
    assert f"missing fits/{chain_label}.json" in str(refusal.value)


def test_refuses_null_permutation_results_wrong_steps_and_inconsistent_selection(tmp_path):
    root, gate = build_root(tmp_path)
    label = plan.base_fit_label("vanilla_bsf", 16, 1)
    metrics = json.loads((root / "manifold_metrics" / f"{label}.json").read_text())
    metrics["months"]["geometry"]["raw"]["circle_present"] = None  # smoke-style point estimates only
    write_json(root / "manifold_metrics" / f"{label}.json", metrics)
    fit = json.loads((root / "fits" / f"{label}.json").read_text())
    fit["steps_trained"] = 24
    write_json(root / "fits" / f"{label}.json", fit)
    with pytest.raises(decision.SaeVsBsfDecisionInputError) as refusal:
        decision.run_sae_vs_bsf_decision(root, gate)
    assert "circle_present is null" in str(refusal.value) and "steps_trained 24" in str(refusal.value)
    root2, gate2 = build_root(tmp_path / "other")
    write_json(root2 / "sparsity_selection.json", {"selected_active_blocks": 32})
    with pytest.raises(decision.SaeVsBsfDecisionInputError):  # files for l = 32 are absent and the rule gives 16
        decision.run_sae_vs_bsf_decision(root2, gate2)


def test_refuses_without_selection_or_gate_record(tmp_path):
    root, gate = build_root(tmp_path)
    with pytest.raises(decision.SaeVsBsfDecisionInputError, match="gate decision record"):
        decision.run_sae_vs_bsf_decision(root, tmp_path / "no_gate.json")
    (root / "sparsity_selection.json").unlink()
    with pytest.raises(decision.SaeVsBsfDecisionInputError, match="sparsity_selection.json is missing"):
        decision.run_sae_vs_bsf_decision(root, gate)


def test_report_has_every_section_and_labels(tmp_path):
    result = decide(tmp_path, seed_overrides=bsf_better_overrides())
    json_path, report_path = decision.write_decision_outputs(result, tmp_path / "out")
    report = report_path.read_text()
    for heading in ("## RQ2 (GPT-2): outcome", "### Sparsity sweep", "### Decision table: months, statistical capture -> **B1**",
                    "## Pretrained reference `sae_pretrained_jb`", "## RQ4 (GPT-2 fine-tuning trajectories)",
                    "### G6_chain__base_null", "## Flags", "## Interpretation choices", "## Inputs (sha256)"):
        assert heading in report, heading
    assert "`sae_batchtopk`" in report and "`bsf_vanilla`" in report and "`raw_activations`" in report
    assert json.loads(json_path.read_text())["rq2"]["gpt2"]["outcome"] == "B1"


def write_gate_runs(tmp_path) -> Path:
    """Synthetic geometry_metrics_by_checkpoint.jsonl (raw S at L7) for every gate run with a chain."""
    root = tmp_path / "gate_runs"
    for run, last in {**plan.G5_TREATMENT_CHAINS, **plan.CONTROL_CHAINS}.items():
        arm = decision.GATE_RUN_ARM[run]
        concept = decision.ARM_CONCEPT[arm]
        lines = [json.dumps({"step": step, "sites": {decision.PRIMARY_SITE: {concept: {arm: {
            "S": step / 1000, "S_per_value": [step / 1000] * 2, "order_flipped": False, "R": 1.0}}}}})
            for step in range(0, last + 1, 100)]
        (root / run).mkdir(parents=True)
        (root / run / "geometry_metrics_by_checkpoint.jsonl").write_text("\n".join(lines) + "\n")
    return root


def test_raw_s_by_checkpoint_from_gate_runs(tmp_path):
    root, gate = build_root(tmp_path)
    without = decision.run_sae_vs_bsf_decision(root, gate)
    assert "raw_s_by_checkpoint_not_read" in {f["code"] for f in without["flags"]}
    result = decision.run_sae_vs_bsf_decision(root, gate, write_gate_runs(tmp_path))
    raw = result["rq4"]["gpt2"]["raw_S_by_checkpoint"]
    assert raw["G5_chain__T-lora64__april_august"]["500"]["S"] == 0.5 and len(raw["G5_chain__T-lora64__april_august"]) == 5
    assert "G6_chain__base_null" not in raw
    with pytest.raises(decision.SaeVsBsfDecisionInputError, match="geometry_metrics_by_checkpoint.jsonl is missing"):
        decision.run_sae_vs_bsf_decision(root, gate, tmp_path / "empty_gate_runs")


def test_decision_script_refuses_dirty_tree_and_missing_inputs_then_writes_outputs(tmp_path, capsys):
    import scripts.decide_sae_vs_bsf_outcome as cli

    root, gate = build_root(tmp_path)
    common = ["--metrics-root", str(root), "--gate-decision", str(gate), "--output", str(tmp_path / "out")]
    dirty = {"git_commit": "x", "git_tree_dirty": True, "git_dirty_paths": ["a.py"]}
    assert cli.main(common, provenance=dirty) == 2
    assert "dirty" in capsys.readouterr().err
    clean = {"git_commit": "x", "git_tree_dirty": False, "git_dirty_paths": []}
    assert cli.main(["--metrics-root", str(tmp_path / "nowhere"), "--gate-decision", str(gate)], provenance=clean) == 2
    assert "sparsity_selection.json is missing" in capsys.readouterr().err
    assert cli.main(common + ["--gate-runs-root", str(write_gate_runs(tmp_path))], provenance=clean) == 0
    assert (tmp_path / "out" / "decision.json").exists() and (tmp_path / "out" / "decision_report.md").exists()
    assert cli.main(common + ["--allow-dirty-tree"], provenance=dirty) == 0
    assert json.loads((tmp_path / "out" / "decision.json").read_text())["provenance"]["allow_dirty_tree_flag"] is True


def write_swap_geometry(root, level=16, swapped_label_part="g5__seeds__T-full__april_august__seed0__step00700",
                        empty=None, seed=3):
    """featurizer_space_geometry/<label>.npz in the producer's format (scripts/train_featurizers_on_gpt2.py)."""
    rng = np.random.default_rng(seed)
    empty = empty or {}
    labels = [plan.base_fit_label(kind, level, 0) for kind in KINDS] + [
        f"{link.label_prefix(level)}__{kind}" for job in plan.preregistered_jobs() if job.operation == "chain_fits"
        for link in job.links for kind in KINDS]
    (root / decision.SWAP_GEOMETRY_DIR).mkdir(exist_ok=True)
    for label in labels:
        arrays = {"label": np.asarray(label), "model": np.asarray("base")}
        for concept in decision.CONCEPTS:
            for method in decision.METHODS:
                months = planted_months(rng, swap=swapped_label_part in label)
                arrays[f"{concept}__{method}"] = (months if concept == "months" else months[:7]).astype(np.float32)
                arrays[f"support_units__{concept}__{method}"] = np.arange(3)
                if (label, concept, method) in empty:
                    arrays[f"empty_support__{concept}__{method}"] = np.asarray(True)
        np.savez(root / decision.SWAP_GEOMETRY_DIR / f"{label}.npz", **arrays)
    return labels


def test_producer_and_decision_agree_on_the_geometry_file_format():
    import scripts.train_featurizers_on_gpt2 as script

    assert script.GEOMETRY_DIR == decision.SWAP_GEOMETRY_DIR
    assert script.GEOMETRY_CONCEPTS == decision.CONCEPTS and script.GEOMETRY_METHODS == decision.METHODS


def test_empty_supports_and_missing_base_planes_are_reported_not_guessed(tmp_path):
    root, gate = build_root(tmp_path)
    t_full_last = "g5__seeds__T-full__april_august__seed0__step00700__l16__fseed0"
    empty = {(f"{t_full_last}__batchtopk_sae", "months", "statistical"),
             (plan.base_fit_label("vanilla_bsf", 16, 0), "months", "geometric")}
    write_swap_geometry(root, empty=empty)
    result = decision.run_sae_vs_bsf_decision(root, gate)
    rq4 = result["rq4"]["gpt2"]
    assert rq4["swap_metrics_computed"]
    flagged = [f for f in result["flags"] if f["code"] == "featurizer_space_base_plane_missing"]
    assert len(flagged) == 1 and "bsf_vanilla months geometric" in flagged[0]["message"]
    comparison = {(c["chain"], c["kind"]): c for c in rq4["best_step_class_comparison"]}
    sae = comparison[("G5_chain__T-full__april_august", "batchtopk_sae")]["featurizer_space"]
    assert sae["statistical"] == {"status": "link support empty (restricted test skipped)"}
    assert sae["geometric"]["classes"]["amendment3"] == "SWAP"
    bsf = comparison[("G5_chain__T-full__april_august", "vanilla_bsf")]["featurizer_space"]
    assert bsf["geometric"] == {"status": "base support empty: no base plane"}
    assert bsf["statistical"]["classes"]["amendment3"] == "SWAP"
    link = rq4["chains"]["G5_chain__T-full__april_august"]["links_by_kind"]["batchtopk_sae"][-1]["concepts"]["months"]
    assert link["S_feat_geometric"] == pytest.approx(1.0, abs=0.1) and "S_feat_statistical" not in link
    assert rq4["B_feat"]["vanilla_bsf|geometric|april_august"] is None  # no plane, so no null-chain fraction


def test_decision_script_computes_featurizer_space_classes_when_the_files_are_present(tmp_path, capsys):
    import scripts.decide_sae_vs_bsf_outcome as cli

    root, gate = build_root(tmp_path)
    write_swap_geometry(root)
    clean = {"git_commit": "x", "git_tree_dirty": False, "git_dirty_paths": []}
    assert cli.main(["--metrics-root", str(root), "--gate-decision", str(gate), "--output", str(tmp_path / "out")], provenance=clean) == 0
    assert "featurizer-space swap metrics computed: True" in capsys.readouterr().out
    result = json.loads((tmp_path / "out" / "decision.json").read_text())
    rq4 = result["rq4"]["gpt2"]
    assert all(value is not None for value in rq4["B_feat"].values()) and len(rq4["B_feat"]) == 2 * 2 * 2
    assert "featurizer_space_swap_inputs_missing" not in {f["code"] for f in result["flags"]}
    classes = [c["featurizer_space"][m]["classes"]["amendment3"] for c in rq4["best_step_class_comparison"] for m in ("statistical", "geometric")]
    assert len(classes) == 9 * 2 * 2 and set(classes) <= {"SWAP", "PARTIAL", "COLLAPSE", "ONE_SIDED", "NONE", "SWAP_WITH_OVERSHOOT"}
    point = rq4["chains"]["G6_chain__base_null"]["links_by_kind"]["vanilla_bsf"][0]["concepts"]["days_of_week"]
    assert point["swap_statistical"]["arm"] == "tuesday_friday" and point["S_feat_statistical"] is not None
    report = (tmp_path / "out" / "decision_report.md").read_text()
    assert "S_feat_statistical" in report and "B_feat" in report
