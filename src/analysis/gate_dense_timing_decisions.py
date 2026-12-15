"""Decision rules of pre-registration 09 (docs/preregistration/09_gate_dense_checkpoint_timing.md): does the GPT-2
calendar gate's swap geometry move before or after its counterfactual accuracy, at dense checkpoints?

Reuses the gate's metrics and keys (src/analysis/gate_preregistered_decision.py: L7, the swap metrics S / S_per_value /
delta_rho_local, the critical test exact match) and pre-registration 02's timing helpers (first_persistent_step,
classify_order, log10_lag, the exact sign test classify_q2_outcome, aggregate_over_seeds). Pure functions plus one
loader; scripts/decide_gate_dense_timing.py does the I/O. Section numbers refer to the pre-registration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from src.analysis.board_walk_preregistered_decisions import (
    BEHAVIOUR_FIRST,
    GEOMETRY_FIRST,
    SIMULTANEOUS,
    aggregate_over_seeds,
    classify_order,
    classify_q2_outcome,
    first_crossing_step,
    first_persistent_step,
    log10_lag,
)
from src.analysis.gate_preregistered_decision import (
    MINIMUM_SWAP_SCORE_FLOOR,
    PRIMARY_SITE,
    TREATMENTS,
    VALIDITY_BAR,
    arm_metrics_from_geometry_record,
    validity_metric_key,
)
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS
from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config

PREREGISTRATION = "docs/preregistration/09_gate_dense_checkpoint_timing.md"
DENSE_PHASE = "dense_timing"
MAIN_PHASE = "seeds"
PRIMARY_ARM = "april_august"  # section 4: the sign test is over this arm's 12 runs
DESCRIPTIVE_ARM = "tuesday_friday"  # section 5: dense trajectories only (the main gate found scrambling, not a swap)
DENSE_TREATMENTS = {PRIMARY_ARM: TREATMENTS, DESCRIPTIVE_ARM: ("T-lora16", "T-full")}
SEEDS = (0, 1, 2)
DENSE_CONTROL_CONDITIONS = ("NC-true-full", "NC-true-lora64")
DENSE_CONTROL_SEEDS = (0, 1)
MAIN_BAND_CONTROLS = {  # the main gate's B.6.2 noise-band runs (all their every-100-step checkpoints are pooled in)
    "months": [f"{MAIN_PHASE}__{c}__months__seed{s}" for c in DENSE_CONTROL_CONDITIONS for s in SEEDS]
    + [f"{MAIN_PHASE}__{c}__all_concepts__seed{s}" for c in ("NC-unrel-full", "NC-unrel-lora64") for s in SEEDS],
    "days_of_week": [f"{MAIN_PHASE}__{c}__days_of_week__seed{s}" for c in DENSE_CONTROL_CONDITIONS for s in SEEDS]
    + [f"{MAIN_PHASE}__{c}__all_concepts__seed{s}" for c in ("NC-unrel-full", "NC-unrel-lora64") for s in SEEDS],
}
EXPECTED_SEGMENTS = [[200, 10], [500, 25], [None, 50]]
EXPECTED_EARLY_STOPPING_EVERY = 100
MINIMUM_RUNS_FOR_SIGN_TEST = 6  # pre-registration 02 D2
SIGNIFICANCE_LEVEL = 0.05
HALF_OF_BEST = 0.5
VALIDATION_METRIC_TEMPLATE = "exact_match__cf_validation__{arm}__answer_differs_from_true_order"
VALIDATION_ANSWER_LOSS_TEMPLATE = "answer_loss__cf_validation__{arm}__answer_differs_from_true_order"

# Section 3: formation (geometry) and accuracy (behaviour) steps; section 4: which pairs are compared.
FORMATION_STEP_NAMES = ("F_band", "F_month", "F_cyc", "F_Smin", "F_half")
ACCURACY_STEP_NAMES = ("A_band", "A_loss", "A_half", "A_90")
COMPARISONS: dict[str, tuple[str, str, str]] = {
    "Q1": ("F_band", "A_90", "the brief's pair: S above its control band vs critical test exact match >= 0.90"),
    "Q2": ("F_band", "A_band", "matched onsets: S above its control band vs critical test exact match above its band"),
    "S1": ("F_month", "A_band", "both per-month fractions above the per-month band vs exact-match onset"),
    "S2": ("F_cyc", "A_band", "local cyclic fit (delta_rho_local) above its band vs exact-match onset"),
    "S3": ("F_half", "A_half", "matched half-way points: half of the best-step value, S vs exact match"),
    "S4": ("F_band", "A_loss", "continuous onsets: S above its band vs critical answer loss below its band"),
    "S5": ("F_month", "A_90", "both per-month fractions above the per-month band vs A_90"),
    "S6": ("F_cyc", "A_90", "local cyclic fit above its band vs A_90"),
    "S7": ("F_Smin", "A_90", "S >= 0.25 (the gate's S_min) vs A_90"),
    "R1": ("F_band_to_best", "A_band_to_best", "Q2 with persistence required only up to best_step"),
    "R2": ("F_band_to_best", "A_90_to_best", "Q1 with persistence required only up to best_step"),
}
# Section 4.1. The brief named Q1; at the main gate's every-100-step resolution Q1 is already GEOMETRY_PRECEDES (12 of
# 12, p = 0.0005) and Q2 is 12 ties at step 100, so the DRAFT proposes Q2 as primary (freeze decision 1).
PRIMARY_COMPARISON = "Q2"
BRIEF_COMPARISON = "Q1"


def dense_run_name(condition: str, arm_label: str, seed: int) -> str:
    return f"{DENSE_PHASE}__{condition}__{arm_label}__seed{seed}"


def main_twin_name(dense_name: str) -> str:
    return dense_name.replace(f"{DENSE_PHASE}__", f"{MAIN_PHASE}__", 1)


def expected_treatment_runs(arm: str) -> list[str]:
    return [dense_run_name(c, arm, s) for c in DENSE_TREATMENTS[arm] for s in SEEDS]


def band_control_runs(arm: str) -> list[str]:
    """Section 3.1: the dense month controls (months only) plus the main gate's 12 noise-band controls."""
    concept = SWAP_ARMS[arm][0]
    dense = [dense_run_name(c, "months", s) for c in DENSE_CONTROL_CONDITIONS for s in DENSE_CONTROL_SEEDS]
    return (dense if concept == "months" else []) + MAIN_BAND_CONTROLS[concept]


# ------------------------------------------------------------------------------------------------ loading


@dataclass
class LoadedRun:
    run_name: str
    config: dict
    run_complete: dict
    behaviour: list[dict]
    geometry: list[dict]


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_run(runs_root: Path, run_name: str) -> LoadedRun | None:
    directory = runs_root / run_name
    files = {name: directory / name for name in ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl",
                                                 "geometry_metrics_by_checkpoint.jsonl")}
    if not all(path.exists() for path in files.values()):
        return None
    config_payload = json.loads(files["config.json"].read_text())
    # the trainer writes {"config": {...}, "provenance": {...}}; read the run settings from "config" (a flat file also works)
    config = config_payload["config"] if isinstance(config_payload.get("config"), dict) else config_payload
    return LoadedRun(run_name, config,
                     json.loads(files["run_complete.json"].read_text()),
                     _read_jsonl(files["behaviour_by_checkpoint.jsonl"]),
                     _read_jsonl(files["geometry_metrics_by_checkpoint.jsonl"]))


def dense_schedule_problems(run: LoadedRun) -> list[str]:
    """Section 6 validity: the run used the pre-registered dense schedule, with every checkpoint evaluated + measured."""
    problems = []
    config = run.config
    if config.get("checkpoint_segments") != EXPECTED_SEGMENTS:
        problems.append(f"checkpoint_segments {config.get('checkpoint_segments')} != {EXPECTED_SEGMENTS}")
    if config.get("early_stopping") and config.get("early_stopping_eval_every_steps") != EXPECTED_EARLY_STOPPING_EVERY:
        problems.append(f"early_stopping_eval_every_steps {config.get('early_stopping_eval_every_steps')} != 100")
    final_step = run.run_complete.get("final_step")
    if not isinstance(final_step, int) or "num_steps" not in config:
        return problems + ["run_complete.json has no integer final_step"]
    expected = [s for s in dense_checkpoint_steps(int(config["num_steps"]), segments_from_config(EXPECTED_SEGMENTS))
                if s <= final_step]
    if [r["step"] for r in run.behaviour] != expected:
        problems.append("behaviour checkpoints differ from the dense schedule")
    if sorted(r["step"] for r in run.geometry) != expected:
        problems.append("geometry metric checkpoints differ from the dense schedule")
    return problems


# ------------------------------------------------------------------------------------------------ series and bands


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def run_series(run: LoadedRun, arm: str, site: str = PRIMARY_SITE) -> list[dict]:
    """One row per checkpoint: step, S, min / max per-month fraction, delta_rho_local, rho_cyclic_all, critical test and
    validation exact match (None where the run's behaviour log does not score this arm)."""
    behaviour = {int(r["step"]): r for r in run.behaviour}
    rows = []
    for record in sorted(run.geometry, key=lambda r: r["step"]):
        step = int(record["step"])
        metrics = arm_metrics_from_geometry_record(record, arm, site)
        per_value = [float(v) for v in metrics["S_per_value"]]
        scored = behaviour.get(step, {})
        rows.append({
            "step": step, "S": float(metrics["S"]), "S_per_value_min": min(per_value), "S_per_value_max": max(per_value),
            "delta_rho_local": float(metrics["delta_rho_local"]), "rho_cyclic_all": metrics.get("rho_cyclic_all"),
            "test_critical_exact_match": scored.get(validity_metric_key(arm)),
            "validation_critical_exact_match": scored.get(VALIDATION_METRIC_TEMPLATE.format(arm=arm)),
            "validation_critical_answer_loss": scored.get(VALIDATION_ANSWER_LOSS_TEMPLATE.format(arm=arm)),
        })
    return rows


def _max_finite(values) -> float | None:
    values = [float(v) for v in values if _finite(v)]
    return max(values) if values else None


def _min_finite(values) -> float | None:
    values = [float(v) for v in values if _finite(v)]
    return min(values) if values else None


def compute_bands(control_series: list[list[dict]]) -> dict:
    """Section 3.1: maxima over EVERY checkpoint of every control run (a band that does not depend on the step)."""
    rows = [row for series in control_series for row in series]
    return {
        "B_S": _max_finite(r["S"] for r in rows),
        "B_m": _max_finite(r["S_per_value_max"] for r in rows),
        "B_cyc": _max_finite(r["delta_rho_local"] for r in rows),
        "B_EM": _max_finite(r["test_critical_exact_match"] for r in rows),
        "B_loss": _min_finite(r.get("validation_critical_answer_loss") for r in rows),  # lowest control loss
        "rho_cyclic_all_min": _min_finite(r["rho_cyclic_all"] for r in rows),
        "num_control_runs": len(control_series),
        "num_control_checkpoints": len(rows),
        "num_control_checkpoints_with_exact_match": sum(_finite(r["test_critical_exact_match"]) for r in rows),
    }


def _above(value, threshold) -> bool:
    return _finite(value) and threshold is not None and float(value) > threshold


def _at_least(value, threshold) -> bool:
    return _finite(value) and threshold is not None and float(value) >= threshold


def _value_at(series: list[dict], step: int, key: str):
    for row in series:
        if row["step"] == step:
            return row[key]
    return None


def timing_steps(series: list[dict], bands: dict, best_step: int | None) -> dict:
    """Section 3.2-3.3: every formation and accuracy step of one run (None = never persistently true)."""
    steps = [row["step"] for row in series]
    best_s = _value_at(series, best_step, "S") if best_step is not None else None
    best_em = _value_at(series, best_step, "test_critical_exact_match") if best_step is not None else None
    half_s = HALF_OF_BEST * best_s if _above(best_s, bands["B_S"]) else None
    half_em = HALF_OF_BEST * best_em if _above(best_em, bands["B_EM"]) else None
    flags = {
        "F_band": [_above(r["S"], bands["B_S"]) for r in series],
        "F_month": [_above(r["S_per_value_min"], bands["B_m"]) for r in series],
        "F_cyc": [_above(r["delta_rho_local"], bands["B_cyc"]) for r in series],
        "F_Smin": [_at_least(r["S"], MINIMUM_SWAP_SCORE_FLOOR) for r in series],
        "F_half": [_at_least(r["S"], half_s) for r in series],
        "A_band": [_above(r["test_critical_exact_match"], bands["B_EM"]) for r in series],
        "A_loss": [_finite(r.get("validation_critical_answer_loss")) and bands.get("B_loss") is not None
                   and r["validation_critical_answer_loss"] < bands["B_loss"] for r in series],
        "A_half": [_at_least(r["test_critical_exact_match"], half_em) for r in series],
        "A_90": [_at_least(r["test_critical_exact_match"], VALIDITY_BAR) for r in series],
    }
    result = {name: first_persistent_step(steps, values) for name, values in flags.items()}
    result.update({f"{name}_first_crossing": first_crossing_step(steps, values) for name, values in flags.items()})
    upto = [i for i, step in enumerate(steps) if best_step is not None and step <= best_step]
    for name, values in flags.items():  # R1 / R2: persistence only up to the analysis checkpoint (best_step)
        result[f"{name}_to_best"] = (first_persistent_step([steps[i] for i in upto], [values[i] for i in upto])
                                     if upto else None)
    result["half_of_best_S"], result["half_of_best_exact_match"] = half_s, half_em
    return result


def compare(steps: dict) -> dict:
    """Every section 4 comparison for one run: order, lag in steps, log10 lag (pre-registration 02 D2)."""
    out = {}
    for name, (formation, accuracy, _description) in COMPARISONS.items():
        f, a = steps.get(formation), steps.get(accuracy)
        out[name] = {"formation_step": f, "accuracy_step": a, "order": classify_order(f, a),
                     "lag_steps": None if f is None or a is None else f - a, "log10_lag": log10_lag(f, a)}
    return out


def disruption_step(series: list[dict], bands: dict) -> int | None:
    """Section 5 (days, descriptive): first checkpoint from which rho_cyclic_all stays below every control's."""
    threshold = bands["rho_cyclic_all_min"]
    return first_persistent_step([r["step"] for r in series],
                                 [_finite(r["rho_cyclic_all"]) and threshold is not None and r["rho_cyclic_all"] < threshold
                                  for r in series])


def reproducibility_against_main_run(dense: LoadedRun, main: LoadedRun | None) -> dict | None:
    """Section 6 (descriptive): the dense rerun against the main seeds run at the shared every-100-step evaluations."""
    if main is None:
        return None
    dense_history = {int(s): v for s, v in dense.run_complete.get("metric_history", [])}
    main_history = {int(s): v for s, v in main.run_complete.get("metric_history", [])}
    shared = sorted(set(dense_history) & set(main_history))
    differences = [abs(dense_history[s] - main_history[s]) for s in shared]
    return {"shared_evaluations": len(shared), "max_abs_validation_difference": max(differences) if differences else None,
            "same_best_step": dense.run_complete.get("best_step") == main.run_complete.get("best_step"),
            "same_final_step": dense.run_complete.get("final_step") == main.run_complete.get("final_step"),
            "dense_best_step": dense.run_complete.get("best_step"), "main_best_step": main.run_complete.get("best_step")}


# ------------------------------------------------------------------------------------------------ decision


def sign_tests(per_run: dict[str, dict]) -> dict:
    """Section 4: pooled two-sided exact sign test per comparison (classify_q2_outcome, INSUFFICIENT below 6 runs)."""
    out = {}
    for name in COMPARISONS:
        orders = [run["comparisons"][name]["order"] for run in per_run.values()]
        out[name] = classify_q2_outcome(orders, MINIMUM_RUNS_FOR_SIGN_TEST, SIGNIFICANCE_LEVEL)
        out[name]["num_runs_analysed"] = len(orders)
    return out


def per_condition_summary(per_run: dict[str, dict], arm: str) -> dict:
    """Section 4.3 (descriptive): per condition, how many seeds put geometry first (ALL / MAJORITY / NONE)."""
    out = {}
    for condition in DENSE_TREATMENTS[arm]:
        names = [dense_run_name(condition, arm, s) for s in SEEDS]
        orders = [per_run[n]["comparisons"][PRIMARY_COMPARISON]["order"] if n in per_run else None for n in names]
        out[condition] = {"orders": orders,
                          "geometry_first_level": aggregate_over_seeds([o == GEOMETRY_FIRST for o in orders]),
                          "behaviour_first_level": aggregate_over_seeds([o == BEHAVIOUR_FIRST for o in orders])}
    return out


def analyse_arm(runs_root: Path, arm: str) -> dict:
    flags: list[str] = []
    controls = []
    for name in band_control_runs(arm):
        run = load_run(runs_root, name)
        if run is None:
            flags.append(f"control {name} missing: left out of the band")
            continue
        if name.startswith(DENSE_PHASE):
            problems = dense_schedule_problems(run)
            if problems:
                flags.append(f"control {name} left out of the band: {problems}")
                continue
        controls.append(run_series(run, arm))
    bands = compute_bands(controls)
    if bands["B_S"] is None:
        flags.append("no control checkpoints: no band, every formation step is undefined")
    per_run = {}
    for name in expected_treatment_runs(arm):
        run = load_run(runs_root, name)
        if run is None:
            flags.append(f"treatment {name} missing")
            continue
        problems = dense_schedule_problems(run)
        if problems:
            flags.append(f"treatment {name} excluded: {problems}")
            continue
        series = run_series(run, arm)
        best_step = run.run_complete.get("best_step")
        steps = timing_steps(series, bands, best_step)
        per_run[name] = {
            "condition": run.config.get("extra", {}).get("condition"), "seed": run.config.get("seed"),
            "best_step": best_step, "final_step": run.run_complete.get("final_step"),
            "stop_reason": run.run_complete.get("stop_reason"),
            "reached_step_cap": run.run_complete.get("final_step") == run.config.get("num_steps"),
            "steps": steps, "comparisons": compare(steps),
            "disruption_step_rho_cyclic_all": disruption_step(series, bands),
            "reproducibility": reproducibility_against_main_run(run, load_run(runs_root, main_twin_name(name))),
            "series": series,
        }
        if per_run[name]["reached_step_cap"]:
            flags.append(f"{name} reached the step cap ({run.config.get('num_steps')}) before early stopping")
    return {"arm": arm, "concept": SWAP_ARMS[arm][0], "role": "primary" if arm == PRIMARY_ARM else "descriptive",
            "bands": bands, "runs": per_run, "sign_tests": sign_tests(per_run),
            "per_condition": per_condition_summary(per_run, arm), "flags": flags}


def run_dense_timing_decision(runs_root: Path) -> dict:
    primary = analyse_arm(runs_root, PRIMARY_ARM)
    descriptive = analyse_arm(runs_root, DESCRIPTIVE_ARM)
    test = primary["sign_tests"][PRIMARY_COMPARISON]
    brief = primary["sign_tests"][BRIEF_COMPARISON]
    return {"preregistration": PREREGISTRATION, "runs_root": str(runs_root), "primary_comparison": PRIMARY_COMPARISON,
            "primary_outcome": test["outcome"], "primary_sign_test": test,
            "brief_comparison": BRIEF_COMPARISON, "brief_outcome": brief["outcome"], "brief_sign_test": brief,
            "comparisons": {name: description for name, (_f, _a, description) in COMPARISONS.items()},
            "arms": {PRIMARY_ARM: primary, DESCRIPTIVE_ARM: descriptive}}


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def render_report(result: dict) -> str:
    lines = [f"# Pre-registration 09: dense-checkpoint gate timing ({result['preregistration']})", "",
             f"PRIMARY ({result['primary_comparison']}, {PRIMARY_ARM}, exact sign test): **{result['primary_outcome']}** "
             f"(counts {result['primary_sign_test']['counts']}, p = {_fmt(result['primary_sign_test']['sign_test_p_value'])}, "
             f"{result['primary_sign_test']['num_models_with_both_steps']} runs with both steps); "
             f"{result['brief_comparison']} (the brief's pair): **{result['brief_outcome']}**", ""]
    for arm, block in result["arms"].items():
        bands = block["bands"]
        lines += [f"## {arm} ({block['role']})", "",
                  f"Bands over {bands['num_control_runs']} control runs / {bands['num_control_checkpoints']} checkpoints: "
                  f"B_S {_fmt(bands['B_S'])}, B_m {_fmt(bands['B_m'])}, B_cyc {_fmt(bands['B_cyc'])}, "
                  f"B_EM {_fmt(bands['B_EM'])}, B_loss {_fmt(bands['B_loss'])}", "",
                  "| comparison | outcome | GEOMETRY_FIRST | SIMULTANEOUS | BEHAVIOUR_FIRST | p |", "|---|---|---|---|---|---|"]
        for name, test in block["sign_tests"].items():
            counts = test["counts"]
            lines.append(f"| {name} | {test['outcome']} | {counts[GEOMETRY_FIRST]} | {counts[SIMULTANEOUS]} | "
                         f"{counts[BEHAVIOUR_FIRST]} | {_fmt(test['sign_test_p_value'])} |")
        lines += ["", "| run | best | final | " + " | ".join(FORMATION_STEP_NAMES + ACCURACY_STEP_NAMES)
                  + f" | {PRIMARY_COMPARISON} order |",
                  "|---" * (4 + len(FORMATION_STEP_NAMES) + len(ACCURACY_STEP_NAMES)) + "|"]
        for name, run in block["runs"].items():
            cells = [_fmt(run["steps"][k]) for k in FORMATION_STEP_NAMES + ACCURACY_STEP_NAMES]
            lines.append(f"| {name} | {_fmt(run['best_step'])} | {_fmt(run['final_step'])} | " + " | ".join(cells)
                         + f" | {_fmt(run['comparisons'][PRIMARY_COMPARISON]['order'])} |")
        if block["flags"]:
            lines += ["", "Flags:", ""] + [f"- {flag}" for flag in block["flags"]]
        lines.append("")
    return "\n".join(lines)
