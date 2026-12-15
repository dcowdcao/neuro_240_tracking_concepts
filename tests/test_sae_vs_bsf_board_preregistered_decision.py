"""Pre-registration 03, Amendment 2: the board decision code (src/analysis/sae_vs_bsf_board_preregistered_decision.py)
on SYNTHETIC inputs only: generated featurizer result files with the formats of scripts/train_featurizers_on_board_checkpoints.py
and generated pre-registration 07 per-model summaries. No trained model and no real fit is involved."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.analysis import sae_vs_bsf_board_preregistered_decision as board
from src.analysis import sae_vs_bsf_preregistered_decision as gpt2_decision

TOPOLOGIES = ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle")
MODELS = [f"{t}_seed{s}" for s in (0, 1, 2) for t in TOPOLOGIES]
SWEEP_MODELS = [f"{t}_seed0" for t in TOPOLOGIES]
STEPS = [0, 10, 20, 50, 100, 200, 500]  # a short grid; the code reads the grid from the summaries
KINDS = ("batchtopk_sae", "vanilla_bsf")
SPACE = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}


# ----------------------------------------------------------------------------------------- synthetic builders

def rsa(selected: bool, gluing: bool | None = None, margin: float = 0.1) -> dict:
    entry = {"own_topology": "x", "margin": margin, "margin_permutation_p_value": 0.001 if selected else 0.5,
             "margin_bootstrap_lower": 0.01 if selected else -0.1, "own_topology_selected": selected}
    if gluing is not None:
        entry["own_gluing_selected"] = gluing
    return entry


def capture(units: int | None, unit_size: int) -> dict:
    count = units or 64
    return {"unit_size": unit_size, "selected_units": list(range(count)), "variance_curve": [0.95] * count,
            "units_to_threshold": units, "dimensions_to_threshold": None if units is None else units * unit_size}


def record(kind: str, step: int, model: str, *, level: int = 4, seed: int = 0, u_stat: int | None = 3, u_geom: int | None = 2,
           selected_stat: bool = True, selected_geom: bool = True, gluing: bool = True, raw_selected: bool = True,
           fvu: float = 0.05, under_trained: bool = False, margin: float = 0.1, steps_trained: int = 2000,
           warm_started: bool = False, timing: bool = False, manifold: bool = True, device: str = "mps") -> dict:
    topology = model.rsplit("_seed", 1)[0]
    glued = topology != "flat_grid"
    unit_size = 1 if kind == "batchtopk_sae" else 3
    payload = {"representation_space": SPACE[kind], "kind": kind, "active_blocks": level, "featurizer_seed": seed,
               "steps_trained": steps_trained, "settings": {"warm_started": warm_started, "device": device},
               "heldout_reconstruction": {"fvu": fvu, "dead_fraction": 0.2}, "checkpoint_step": step,
               "plateau_check": {"under_trained": under_trained}, "model_name": model, "untrained_step_0_timing": timing,
               "device": device, "git_commit": "abc", "git_tree_dirty": False}
    if manifold:
        payload["manifold_metrics"] = {
            "capture": {"statistical": capture(u_stat, unit_size), "geometric": capture(u_geom, unit_size),
                        "pca_dimensions_to_threshold": 2},
            "geometry": {"raw": rsa(raw_selected, True if glued else None, margin), "full_reconstruction": rsa(True),
                         "restricted_to_statistical_support": rsa(selected_stat, gluing if glued else None),
                         "restricted_to_geometric_support": rsa(selected_geom, gluing if glued else None)}}
    return payload


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def build_inputs(tmp_path: Path, per_model=None, per_model_step=None, sweep=None, level: int = 4, raw=None) -> tuple[Path, Path]:
    """A complete synthetic featurizer root and raw-summary root.

    per_model(model, kind) -> dict of record() overrides at the FINAL checkpoint (fseed 0, B4 seeds too);
    per_model_step(model, kind, step) -> dict of overrides at every checkpoint (applied first);
    sweep(model, level, kind) -> (fvu, dead_fraction) of the B1 fits; raw(model) -> summary overrides."""
    featurizer_root, raw_root = tmp_path / "featurizers_board", tmp_path / "per_model"
    sweep = sweep or (lambda model, lvl, kind: (0.05 if lvl >= level else 0.3, 0.2))
    for model in MODELS:
        topology, seed = model.rsplit("_seed", 1)
        summary = {"topology": topology, "seed": int(seed), "valid": True, "checkpoint_steps": STEPS,
                   "q1": {"selected": True, "seam_selected": True}, "q2": {"formation_step": 50}}
        if raw:
            summary = {**summary, **raw(model)}
        write(raw_root / f"{model}.json", summary)
        for kind in KINDS:
            for step in STEPS:
                overrides = dict(per_model_step(model, kind, step) if per_model_step else {})
                if step == STEPS[-1] and per_model:
                    overrides.update(per_model(model, kind))
                write(featurizer_root / model / "trajectory" / f"{board.output_name(step, kind, level, 0)}.json",
                      record(kind, step, model, level=level, **overrides))
            for seed in (1, 2):
                overrides = dict(per_model(model, kind) if per_model else {})
                write(featurizer_root / model / "trajectory" / f"{board.output_name(STEPS[-1], kind, level, seed)}.json",
                      record(kind, STEPS[-1], model, level=level, seed=seed, **overrides))
    for model in SWEEP_MODELS:
        for lvl in (2, 4, 8):
            for kind in KINDS:
                fvu, dead = sweep(model, lvl, kind)
                payload = record(kind, STEPS[-1], model, level=lvl, manifold=False)
                payload["heldout_reconstruction"] = {"fvu": fvu, "dead_fraction": dead}
                write(featurizer_root / model / "sweep_fits" / f"{board.output_name(STEPS[-1], kind, lvl, 0)}.json", payload)
    write(featurizer_root / "sparsity_selection.json", {"selected_active_blocks": level, "rule_applied": "1"})
    return featurizer_root, raw_root


def decide(tmp_path, **kwargs) -> dict:
    featurizer_root, raw_root = build_inputs(tmp_path, **kwargs)
    return board.run_board_sae_vs_bsf_decision(featurizer_root, raw_root, MODELS, SWEEP_MODELS, {"git_commit": "test"})


def compactness_pattern(bsf_wins: int, sae_wins: int):
    """Per-model statistical U90: the first bsf_wins models BSF 2 vs SAE 5, the next sae_wins SAE 2 vs BSF 5, rest tied."""
    def overrides(model, kind):
        index = MODELS.index(model)
        if index < bsf_wins:
            return {"u_stat": 2 if kind == "vanilla_bsf" else 7}
        if index < bsf_wins + sae_wins:
            return {"u_stat": 2 if kind == "batchtopk_sae" else 7}
        return {"u_stat": 4}
    return overrides


# ----------------------------------------------------------------------------------------- statistics and helpers

def test_sign_test_needs_12_of_15_and_6_untied():
    assert board.sign_test(12, 3)["favours"] == "a" and board.sign_test(3, 12)["favours"] == "b"
    assert board.sign_test(11, 4)["favours"] is None
    assert board.sign_test(5, 0)["favours"] == "INSUFFICIENT"
    assert board.sign_test(6, 0)["favours"] == "a"  # p = 2 / 64 < 0.05


def test_lag_classes_and_persistence():
    steps = [0, 10, 20, 50, 100]
    same = board.featurizer_formation(steps, [False, False, True, True, True], 20)
    assert (same["F_feat"], same["lag_checkpoints"], same["class"]) == (20, 0, "SAME")
    later = board.featurizer_formation(steps, [True, False, False, True, True], 20)  # not persistent before 50
    assert (later["F_feat"], later["lag_checkpoints"], later["class"]) == (50, 1, "LATER")
    earlier = board.featurizer_formation(steps, [False, True, True, True, True], 50)
    assert (earlier["lag_checkpoints"], earlier["class"]) == (-2, "EARLIER")
    never = board.featurizer_formation(steps, [True, True, True, True, False], 20)
    assert (never["F_feat"], never["class"]) == (None, "NEVER") and board.absolute_lag(never) == float("inf")
    undefined = board.featurizer_formation(steps, [True] * 5, None)
    assert undefined["class"] is None and undefined["F_feat"] == 0


def test_restricted_selection_requires_gluing_on_glued_boards_and_skips_count_as_not_selected():
    geometry = {"restricted_to_statistical_support": rsa(True, gluing=False), "restricted_to_geometric_support": {"skipped": "empty"}}
    assert board.restricted_selected(geometry, "statistical", require_gluing=False)
    assert not board.restricted_selected(geometry, "statistical", require_gluing=True)
    assert not board.restricted_selected(geometry, "geometric", require_gluing=False)


# ----------------------------------------------------------------------------------------- RQ2 decision rows

def test_rq2_b1_when_bsf_is_more_compact_in_every_model(tmp_path):
    result = decide(tmp_path, per_model=lambda m, k: {"u_stat": 1 if k == "vanilla_bsf" else 5})  # D90 3 vs 5
    rq2 = result["rq2"]["boards"]
    assert rq2["outcome"] == "B1"
    assert rq2["tables"]["statistical"]["compactness"]["favours"] == "BSF_FEWER"
    assert rq2["tables"]["statistical"]["dimension_efficiency"]["favours"] == "BSF_LEANER"
    assert json.loads(json.dumps(result))  # strict JSON


def test_rq2_b2_when_bsf_groups_but_the_sae_is_leaner(tmp_path):
    result = decide(tmp_path, per_model=lambda m, k: {"u_stat": 3 if k == "vanilla_bsf" else 5})  # D90 9 vs 5
    assert result["rq2"]["boards"]["outcome"] == "B2"


def test_rq2_s_when_the_sae_is_more_compact(tmp_path):
    result = decide(tmp_path, per_model=lambda m, k: {"u_stat": 4 if k == "vanilla_bsf" else 2})
    assert result["rq2"]["boards"]["outcome"] == "S"


def test_rq2_threshold_12_of_15_decides_and_11_does_not(tmp_path):
    assert decide(tmp_path / "a", per_model=compactness_pattern(12, 3))["rq2"]["boards"]["outcome"] == "B1"
    result = decide(tmp_path / "b", per_model=compactness_pattern(11, 4))
    assert result["rq2"]["boards"]["outcome"] == "E"
    assert result["rq2"]["boards"]["tables"]["statistical"]["compactness"]["favours"] is None


def test_rq2_insufficient_untied_models_count_as_not_significant(tmp_path):
    result = decide(tmp_path, per_model=compactness_pattern(5, 0))
    table = result["rq2"]["boards"]["tables"]["statistical"]
    assert table["compactness"]["favours"] == "INSUFFICIENT" and result["rq2"]["boards"]["outcome"] == "E"


def test_rq2_b1_needs_bsf_to_preserve_at_least_as_often(tmp_path):
    def overrides(model, kind):
        return {"u_stat": 1 if kind == "vanilla_bsf" else 5, "selected_stat": kind == "batchtopk_sae"}
    result = decide(tmp_path, per_model=overrides)
    table = result["rq2"]["boards"]["tables"]["statistical"]
    assert table["preserves_counts_models_with_raw_geometry"] == {"batchtopk_sae": 15, "vanilla_bsf": 0}
    assert result["rq2"]["boards"]["outcome"] == "E"  # BSF fewer and leaner, but preserves less: not B1, not B2, not S


def test_rq2_preservation_counts_only_models_with_raw_geometry(tmp_path):
    raw = lambda model: {"q1": {"selected": not model.startswith(("mobius", "klein_bottle")), "seam_selected": False}}
    result = decide(tmp_path, raw=raw)
    table = result["rq2"]["boards"]["tables"]["statistical"]
    assert table["num_with_raw_geometry"] == 9 and table["preserves_counts_models_with_raw_geometry"]["vanilla_bsf"] == 9
    assert sorted(table["models_without_raw_geometry"]) == sorted(m for m in MODELS if m.startswith(("mobius", "klein_bottle")))
    assert table["num_behaviourally_valid"] == 15  # compactness and D90 use every behaviourally valid model
    assert any(f["code"] == "raw_selected_differs" for f in result["flags"])  # synthetic file raw says SELECTED
    descriptive = result["rq2"]["boards_models_with_raw_geometry_only"]
    assert len(descriptive["models"]) == 9 and descriptive["tables"]["statistical"]["num_behaviourally_valid"] == 9


def test_rq2_glued_board_preservation_needs_the_gluing(tmp_path):
    result = decide(tmp_path, per_model=lambda m, k: {"gluing": False})
    table = result["rq2"]["boards"]["tables"]["statistical"]
    assert table["preserves_counts_models_with_raw_geometry"] == {"batchtopk_sae": 3, "vanilla_bsf": 3}  # flat_grid only


def test_rq2_quality_failure_by_median_fvu_or_majority_under_trained(tmp_path):
    result = decide(tmp_path / "fvu", per_model=lambda m, k: {"u_stat": 1 if k == "vanilla_bsf" else 5,
                                                              "fvu": 0.2 if k == "vanilla_bsf" else 0.05})
    assert result["rq2"]["boards"]["outcome"] == "Q"
    assert result["rq2"]["boards"]["quality"]["per_kind"]["vanilla_bsf"]["median_fvu_exceeds_tau"]
    flagged = lambda m, k: {"under_trained": k == "batchtopk_sae" and MODELS.index(m) < 8}
    assert decide(tmp_path / "flag", per_model=flagged)["rq2"]["boards"]["outcome"] == "Q"
    seven = lambda m, k: {"under_trained": k == "batchtopk_sae" and MODELS.index(m) < 7}
    assert decide(tmp_path / "seven", per_model=seven)["rq2"]["boards"]["outcome"] != "Q"


def test_rq2_is_also_reported_without_the_pilot_overlap_models_and_per_featurizer_seed(tmp_path):
    result = decide(tmp_path, per_model=compactness_pattern(12, 3))  # the first two models are the pilot overlap ones
    assert result["rq2"]["boards_without_pilot_overlap_models"]["models"] == [m for m in MODELS if m not in board.PILOT_OVERLAP_MODELS]
    assert result["rq2"]["boards_without_pilot_overlap_models"]["outcome"] == "E"  # 10 of 13 is not significant
    assert any(f["code"] == "pilot_overlap_changes_rq2" for f in result["flags"])
    assert set(result["rq2"]["boards_featurizer_seed_variability"]) == {"1", "2"}
    assert set(result["rq2"]["b4_per_model"]["torus_seed1"]["bsf_vanilla"]) == {"0", "1", "2"}


# ----------------------------------------------------------------------------------------- RQ4

def formation_series(f_feat_index: dict):
    """Restricted statistical SELECTED from the given grid index on (None: never persistent) per (model, kind)."""
    def overrides(model, kind, step):
        start = f_feat_index(model, kind)
        return {"selected_stat": start is not None and STEPS.index(step) >= start}
    return overrides


def test_rq4_tracks_formation_and_sae_vs_bsf_sign_test(tmp_path):
    raw = lambda model: {"q2": {"formation_step": None if model.startswith(("mobius", "klein_bottle")) else 50}}  # 9 models
    def f_feat(model, kind):
        if kind == "batchtopk_sae":
            return STEPS.index(50)  # SAME everywhere
        return None if MODELS.index(model) % 2 == 0 else STEPS.index(500)  # NEVER or LATER by 3
    result = decide(tmp_path, raw=raw, per_model_step=formation_series(f_feat))
    rq4 = result["rq4"]["boards"]["by_method"]["statistical"]
    assert len(rq4["models_with_raw_formation"]) == 9
    assert rq4["tracking"]["batchtopk_sae"]["tracks_formation"] is True
    assert rq4["tracking"]["vanilla_bsf"]["tracks_formation"] is False
    assert rq4["tracking"]["batchtopk_sae"]["class_counts"]["SAME"] == 9
    assert rq4["sae_vs_bsf"]["outcome"] == "SAE_TRACKS_CLOSER"  # 9 of 9 untied
    entry = result["rq4"]["boards"]["formation_per_model"]["torus_seed0"]["vanilla_bsf"]["statistical"]
    assert entry["representation_space"] == "bsf_vanilla"


def test_rq4_insufficient_when_fewer_than_six_models_are_untied(tmp_path):
    raw = lambda model: {"q2": {"formation_step": 50 if MODELS.index(model) < 5 else None}}
    result = decide(tmp_path, raw=raw, per_model_step=formation_series(lambda m, k: STEPS.index(50) if k == "batchtopk_sae" else None))
    assert result["rq4"]["boards"]["by_method"]["statistical"]["sae_vs_bsf"]["outcome"] == "INSUFFICIENT"


def test_rq4_trajectory_spearman_and_report(tmp_path):
    def series(model, kind, step):
        index = STEPS.index(step)
        return {"u_stat": 10 - index, "margin": 0.01 * index}
    result = decide(tmp_path, per_model_step=series)
    trajectory = result["rq4"]["boards"]["trajectories"]["torus_seed0"]
    assert trajectory["sae_batchtopk"]["spearman_U90_statistical_vs_raw_margin"] == pytest.approx(-1.0)
    report = board.render_board_decision_report(result)
    assert "`sae_batchtopk`" in report and "`bsf_vanilla`" in report and "`raw_activations`" in report
    assert "## RQ4 (boards)" in report


# ----------------------------------------------------------------------------------------- refusals

def test_refuses_on_a_missing_fit(tmp_path):
    featurizer_root, raw_root = build_inputs(tmp_path)
    (featurizer_root / "torus_seed2" / "trajectory" / f"{board.output_name(100, 'vanilla_bsf', 4, 0)}.json").unlink()
    with pytest.raises(board.BoardDecisionInputError, match="missing B3"):
        board.run_board_sae_vs_bsf_decision(featurizer_root, raw_root, MODELS, SWEEP_MODELS)


def test_refuses_a_selection_that_is_not_the_preregistered_rule(tmp_path):
    featurizer_root, raw_root = build_inputs(tmp_path, sweep=lambda model, lvl, kind: (0.05, 0.2))  # rule 1 picks l = 2
    with pytest.raises(board.BoardDecisionInputError, match="gives l = 2"):
        board.run_board_sae_vs_bsf_decision(featurizer_root, raw_root, MODELS, SWEEP_MODELS)


@pytest.mark.parametrize("override, message", [({"warm_started": True}, "warm-started"), ({"timing": True}, "timing record"),
                                               ({"steps_trained": 1000}, "steps_trained")])
def test_refuses_records_outside_the_amendment(tmp_path, override, message):
    featurizer_root, raw_root = build_inputs(tmp_path, per_model=lambda m, k: override if m == "cylinder_seed1" else {})
    with pytest.raises(board.BoardDecisionInputError, match=message):
        board.run_board_sae_vs_bsf_decision(featurizer_root, raw_root, MODELS, SWEEP_MODELS)


def test_flags_mixed_devices_within_a_model(tmp_path):
    result = decide(tmp_path, per_model_step=lambda m, k, s: {"device": "cpu" if (m == "torus_seed1" and s == 0) else "mps"})
    assert any(f["code"] == "mixed_devices_within_model" and "torus_seed1" in f["message"] for f in result["flags"])


# ----------------------------------------------------------------------------------------- CLI and the GPT-2 report

def test_cli_writes_the_decision_and_refuses_incomplete_inputs(tmp_path, capsys):
    from scripts.decide_sae_vs_bsf_board_outcome import main

    featurizer_root, raw_root = build_inputs(tmp_path)
    output = tmp_path / "decision"
    code = main(["--featurizer-root", str(featurizer_root), "--raw-summary-root", str(raw_root), "--output", str(output)],
                provenance={"git_commit": "test", "git_tree_dirty": False})
    assert code == 0 and (output / "decision.json").is_file() and (output / "decision_report.md").is_file()
    assert main(["--featurizer-root", str(tmp_path / "missing"), "--raw-summary-root", str(raw_root), "--output", str(output)],
                provenance={"git_commit": "test", "git_tree_dirty": False}) == 2
    assert main(["--featurizer-root", str(featurizer_root), "--raw-summary-root", str(raw_root), "--output", str(output)],
                provenance={"git_commit": "test", "git_tree_dirty": True}) == 2


def test_gpt2_report_embeds_the_board_decision_only_when_given(tmp_path):
    rq2, rq4 = gpt2_decision.board_entries(None)
    assert rq2["status"].startswith("not run: deferred") and rq4["status"].startswith("not run: deferred")
    result = decide(tmp_path, per_model=lambda m, k: {"u_stat": 1 if k == "vanilla_bsf" else 5})
    rq2, rq4 = gpt2_decision.board_entries(result)
    assert rq2["rq2_outcome"] == "B1" and "RQ2 outcome B1" in rq2["status"]
    assert set(rq4["rq4_tracks_formation"]) == {"sae_batchtopk", "bsf_vanilla"}
