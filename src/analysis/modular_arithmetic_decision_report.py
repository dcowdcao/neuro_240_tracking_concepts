"""The pre-registration 04 decision, end to end: load and check the 20 main runs, apply the FROZEN rules of
src/analysis/modular_arithmetic_preregistered_decisions.py (pre-registration 04 section 5 + Decisions at freeze +
Amendment 1) unchanged, and write decision.json + decision_report.md. scripts/decide_modular_arithmetic_outcome.py is
the command-line entry point.

Nothing here changes a rule. This module adds only: the input checks (refuse on missing / incomplete / wrong-protocol
inputs), the recomputation of every run summary from the per-checkpoint records (cross-checked against the stored
run_summary.json), the provenance checks of section 5 D5, the descriptive D5 tables and the report.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis.board_walk_preregistered_decisions import BEHAVIOUR_FIRST, GEOMETRY_FIRST, NONE, SIMULTANEOUS
from src.analysis.gate_preregistered_decision import json_safe, sha256_of_file
from src.analysis.modular_arithmetic_preregistered_decisions import (
    GENERALIZATION_METRICS,
    MATCHED_CONTROL_METHOD,
    PRIMARY_KEY,
    SECONDARY_KEY,
    VALIDITY_METRIC,
    circular_probe_completeness,
    classify_generalization_outcome,
    classify_lora_vs_full_outcome,
    classify_ring_outcome,
    classify_timing_outcome,
    condition_levels,
    read_jsonl,
    summarize_run,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREREGISTRATION = "docs/preregistration/04_modular_arithmetic_concept_formation.md"
FROZEN_TAG = "prereg-04-frozen"
DEFAULT_GRID_PATH = REPO_ROOT / "configs" / "modular_arithmetic_run_grid.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "modular_arithmetic_launch_records"
RUN_FILES = ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl", "geometry_metrics_by_checkpoint.jsonl",
             "run_summary.json")
MOD13_ARM = "mod13"
CONTROL_ARMS = ("plain_addition", "scrambled_table")
MOD13_METHODS = ("lora4", "lora16", "lora64", "full")
LORA_RANK_ORDER = ("lora4", "lora16", "lora64")
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
STEP0_RING_RUNS_ALLOWED = 1  # section 5: more than 1 of the 20 runs ringed at step 0 is a pipeline flag
# Section 4.3 / D2 / D5 baselines (computed at design time; pre-registration 04 sections 2.3 and 10.3).
MOD13_ELIMINATION_BASELINE = {"all_held_out": 0.577, "wrap_items": 0.616}
SCRAMBLED_CHANCE_BASELINES = {"uniform": 0.077, "proportional_guess": 0.098, "best_constant_guess": 0.14}
# D5: ring-geometry fields reported at step 0 and step 3,000 (both prompt families).
D5_GEOMETRY_FIELDS = ("max_ring_rho", "best_ring_step_size_rsa", "rho_number_line", "ring_minus_line",
                      "ring_minus_line_ci_low", "ring_minus_line_ci_high", "ring_rsa_permutation_p", "R1_ring_rsa",
                      "R2_ring_beats_line", "RING_PRESENT", "rho_ring_by_step_size", "fourier_power_fraction_by_frequency",
                      "fourier_power_gini", "normalized_dirichlet_energy_ring_by_step_size",
                      "normalized_dirichlet_energy_number_line", "wrap_closure_ratio", "min_probe_error_degrees",
                      "best_ring_step_size_probe")
D5_BEHAVIOUR_PREFIXES = ("exact_match__", "forced_choice__", "answer_loss__", "top1_is_plain_sum__", "top1_is_mod13_answer__")
INTERPRETATION_CHOICES = (
    "Run summaries are RECOMPUTED here with the frozen summarize_run from behaviour_by_checkpoint.jsonl and "
    "geometry_metrics_by_checkpoint.jsonl; the stored run_summary.json is only cross-checked (a mismatch is flagged and "
    "the recomputed summary is used).",
    "D3 is pre-registration 02's D2 over the 12 mod13 runs exactly as written (section 5 D3). Its outcome is "
    "interpretable only for the methods whose D1 outcome is RING (listed); the per-run orders are reported for all.",
    "D2 'structure-specific' = a generalization label without the __ALSO_IN_SCRAMBLED_CONTROL suffix. GENERALIZED "
    "already requires >= 0.90 in both strata, above the 0.577 (all) / 0.616 (wrap) elimination baselines, so the "
    "'well above the baseline' condition holds by construction; the accuracies are printed next to the baselines.",
    "The descriptive C3 probe (Amendment 1, computed locally) enters no decision. By default the decision refuses to "
    "run without it so that the report is complete; --allow-missing-circular-probe proceeds and records a flag. "
    "Every outcome is identical with or without it (unit-tested).",
    "Step-0 sanity check: if more than 1 of the 20 runs has RING_PRESENT at step 0, all outcomes are still computed "
    "but marked NOT TO BE INTERPRETED until the pipeline is investigated (section 5).",
    "A condition with validity NONE is E_PROTOCOL_FAILURE; the learning-rate contingency (section 2.6) then applies "
    "and needs an amendment with its cost. Nothing is rerun here.",
    "held_out_still_rising_at_end is reported, never acted on (decision 1 at the freeze: no extension).",
)


class ModularDecisionInputError(RuntimeError):
    """Inputs are missing, incomplete or not the pre-registered runs: the decision refuses."""


@dataclass(frozen=True)
class ExpectedRun:
    run_name: str
    arm: str
    method_name: str
    seed: int
    config: dict
    checkpoint_steps: tuple[int, ...]


def expected_main_runs(grid_path: Path = DEFAULT_GRID_PATH) -> tuple[list[ExpectedRun], dict]:
    from modal_apps.run_modular_arithmetic_on_modal import expand_modular_run_grid, load_modular_run_grid
    from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config

    grid = load_modular_run_grid(grid_path)
    out = []
    for run in expand_modular_run_grid(grid):
        if run["phase"] != "main":
            continue
        config = run["config"]
        steps = dense_checkpoint_steps(config["num_steps"], segments_from_config(config["checkpoint_segments"]))
        out.append(ExpectedRun(run["run_name"], config["arm"], config["extra"]["method_name"], int(config["seed"]),
                               config, tuple(steps)))
    return out, grid


# ------------------------------------------------------------------------------------------------ loading and checks


@dataclass
class LoadedRun:
    expected: ExpectedRun
    config: dict
    run_complete: dict
    behaviour: list[dict]
    geometry: list[dict]
    stored_summary: dict


def _config_mismatches(expected: ExpectedRun, saved: dict) -> list[str]:
    return [f"{key}: saved {saved.get(key)!r} != grid {value!r}" for key, value in expected.config.items()
            if key != "device" and saved.get(key) != value]


def check_and_load_run(runs_root: Path, expected: ExpectedRun, require_probe: bool) -> tuple[LoadedRun | None, list[str],
                                                                                            list[dict]]:
    """(run or None, problems that make the decision refuse, flags)."""
    directory = runs_root / expected.run_name
    missing = [name for name in RUN_FILES if not (directory / name).is_file()]
    if missing:
        return None, [f"{expected.run_name}: missing {missing}"], []
    problems, flags = [], []
    config = json.loads((directory / "config.json").read_text())
    run_complete = json.loads((directory / "run_complete.json").read_text())
    behaviour = sorted(read_jsonl(directory / "behaviour_by_checkpoint.jsonl"), key=lambda r: r["step"])
    geometry = sorted(read_jsonl(directory / "geometry_metrics_by_checkpoint.jsonl"), key=lambda r: r["step"])
    stored_summary = json.loads((directory / "run_summary.json").read_text())
    saved_config = config.get("config", {})
    problems += [f"{expected.run_name}: config {m}" for m in _config_mismatches(expected, saved_config)]
    smoke = (saved_config.get("run_name", "").endswith(SMOKE_TEST_SUFFIX)
             or (config.get("provenance", {}).get("modal") or {}).get("smoke_test") is True)
    if smoke:
        problems.append(f"{expected.run_name}: a smoke-test run")
    steps = list(expected.checkpoint_steps)
    if run_complete.get("final_step") != steps[-1] or list(run_complete.get("checkpoint_steps", [])) != steps:
        problems.append(f"{expected.run_name}: run_complete.json is not the pre-registered {len(steps)}-checkpoint, "
                        f"{steps[-1]}-step run (final_step {run_complete.get('final_step')})")
    if [r["step"] for r in behaviour] != steps:
        problems.append(f"{expected.run_name}: behaviour checkpoints differ from the pre-registered schedule")
    if [r["step"] for r in geometry] != steps:
        problems.append(f"{expected.run_name}: geometry-metric checkpoints differ from the pre-registered schedule")
    if any(PRIMARY_KEY not in r or SECONDARY_KEY not in r for r in geometry):
        problems.append(f"{expected.run_name}: geometry records lack {PRIMARY_KEY} / {SECONDARY_KEY}")
    if problems:
        return None, problems, flags
    probe = circular_probe_completeness(geometry)
    if not probe["complete"]:
        message = (f"{expected.run_name}: the descriptive C3 probe (Amendment 1, local step) is missing at "
                   f"{len(probe['anchor_steps']) - len(probe['anchor_steps_with_probe'])} of "
                   f"{len(probe['anchor_steps'])} anchor checkpoints")
        if require_probe:
            return None, [message + " (run scripts/compute_modular_arithmetic_probe_locally.py first, or pass "
                                    "--allow-missing-circular-probe)"], flags
        flags.append({"code": "circular_probe_missing", "message": message})
    return LoadedRun(expected, config, run_complete, behaviour, geometry, stored_summary), [], flags


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def main_launch_records(run_names: set[str], records_dir: Path = LAUNCH_RECORDS_DIR) -> list[Path]:
    """Non-smoke launch records whose runs include every expected run (normally exactly one)."""
    found = []
    for path in sorted(Path(records_dir).glob("*.json")):
        if path.stem.endswith(SMOKE_TEST_SUFFIX):
            continue
        record = json.loads(path.read_text())
        if not record.get("smoke_test") and run_names <= {r.get("run_name") for r in record.get("results", [])}:
            found.append(path)
    return found


def provenance_flags(runs: dict[str, LoadedRun], grid: dict,
                     records_dir: Path = LAUNCH_RECORDS_DIR) -> tuple[dict, list[dict], list[Path]]:
    """Section 5 D5: one commit, a clean tree, no smoke runs, `preregistered: true`, and (added) the runs' commit
    descends from the freeze tag and equals the main launch record's commit, whose every run reports status
    `completed`. Reported as flags; only smoke runs refuse (checked per run). Returns the launch records used."""
    commits = sorted({(r.config.get("provenance") or {}).get("git_commit") for r in runs.values()} - {None})
    dirty = sorted(name for name, r in runs.items() if (r.config.get("provenance") or {}).get("git_tree_dirty"))
    descends = {}
    for commit in commits:
        result = _git("merge-base", "--is-ancestor", FROZEN_TAG, commit)
        descends[commit] = {0: True, 1: False}.get(result.returncode)  # None: unknown (tag or commit not found)
    records = main_launch_records(set(runs), records_dir)
    launch = {}
    for path in records:
        record = json.loads(path.read_text())
        statuses = {r["run_name"]: r.get("status") for r in record.get("results", []) if r.get("run_name") in runs}
        launch[_display(path)] = {"git_commit": record.get("git_commit"),
                                  "runs_not_completed": sorted(n for n, s in statuses.items() if s != "completed")}
    check = {"run_commits": commits, "one_commit": len(commits) == 1, "runs_with_dirty_tree": dirty,
             "no_smoke_runs": True, "grid_preregistered": grid.get("preregistered") is True,
             "run_commit_descends_from_freeze_tag": descends, "main_launch_records": launch}
    flags = []
    if len(records) != 1:
        flags.append({"code": "launch_record", "message": f"{len(records)} main launch records cover these runs "
                      f"(expected 1): {[_display(p) for p in records]}"})
    for name, info in launch.items():
        if info["git_commit"] not in commits or len(commits) != 1:
            flags.append({"code": "launch_record_commit", "message": f"{name} commit {info['git_commit']} vs run "
                          f"commits {commits}"})
        if info["runs_not_completed"]:
            flags.append({"code": "launch_record_status", "message": f"{name}: not `completed`: "
                          f"{info['runs_not_completed']}"})
    if len(commits) != 1:
        flags.append({"code": "provenance_commits", "message": f"the runs come from {len(commits)} commits: {commits}"})
    if dirty:
        flags.append({"code": "provenance_dirty_tree", "message": f"runs launched from a dirty tree: {dirty}"})
    if not check["grid_preregistered"]:
        flags.append({"code": "grid_not_preregistered", "message": "configs/modular_arithmetic_run_grid.yaml lacks "
                                                                   "`preregistered: true`"})
    for commit, ok in descends.items():
        if ok is not True:
            flags.append({"code": "provenance_freeze_tag", "message": f"run commit {commit} "
                          f"{'does not descend' if ok is False else 'could not be checked against'} {FROZEN_TAG}"})
    return check, flags, records


# ------------------------------------------------------------------------------------------------ the decision


def summary_mismatches(recomputed: dict, stored: dict) -> list[str]:
    recomputed = json.loads(json.dumps(json_safe(recomputed)))
    stored = json_safe(stored)
    return sorted(key for key in set(recomputed) | set(stored) if recomputed.get(key) != stored.get(key))


def decide(per_run: dict[str, dict], expected: list[ExpectedRun]) -> dict:
    """D1-D4 and the step-0 check from per-run summaries (frozen rule functions, unchanged)."""
    by_condition: dict[tuple[str, str], list[dict]] = {}
    for run in expected:  # grid order = seed order; missing runs cannot occur here (inputs are complete)
        by_condition.setdefault((run.arm, run.method_name), []).append(per_run[run.run_name]["summary"])
    levels = {condition: condition_levels(summaries) for condition, summaries in by_condition.items()}
    step0_ringed = sorted(name for name, r in per_run.items() if r["summary"]["ring_at_step_0"])
    step0 = {"runs_with_ring_at_step_0": step0_ringed, "allowed": STEP0_RING_RUNS_ALLOWED,
             "passed": len(step0_ringed) <= STEP0_RING_RUNS_ALLOWED}
    d1 = {method: classify_ring_outcome(levels[(MOD13_ARM, method)],
                                        [levels[(arm, MATCHED_CONTROL_METHOD[method])] for arm in CONTROL_ARMS])
          for method in MOD13_METHODS}
    d2 = {}
    for method in MOD13_METHODS:
        label = classify_generalization_outcome(levels[(MOD13_ARM, method)],
                                                levels[("scrambled_table", MATCHED_CONTROL_METHOD[method])])
        d2[method] = {"label": label, "structure_specific_generalization": label in (
            "RING_AND_GENERALIZATION", "GENERALIZATION_WITHOUT_RING")}
    mod13_runs = [r for r in expected if r.arm == MOD13_ARM]
    mod13_summaries = [per_run[r.run_name]["summary"] for r in mod13_runs]
    ring_methods = [m for m in MOD13_METHODS if d1[m] == "RING"]
    d3 = {"formation_vs_accuracy (primary)": classify_timing_outcome(mod13_summaries, "accuracy"),
          "formation_vs_generalization (secondary)": classify_timing_outcome(mod13_summaries, "generalization"),
          "interpretable_for_methods": ring_methods,
          "per_run": {r.run_name: {k: per_run[r.run_name]["summary"][k] for k in (
              "formation_step", "accuracy_step", "generalization_step", "order_formation_vs_accuracy",
              "order_formation_vs_generalization", "log10_lag_formation_vs_accuracy",
              "log10_lag_formation_vs_generalization")} for r in mod13_runs}}
    ring_ranks = [m for m in LORA_RANK_ORDER if d1[m] == "RING"]
    formation_by_method = {m: [per_run[r.run_name]["summary"]["formation_step"] for r in mod13_runs if r.method_name == m]
                           for m in MOD13_METHODS}
    d4 = {"outcome": classify_lora_vs_full_outcome(d1), "smallest_lora_rank_with_ring": ring_ranks[0] if ring_ranks else None,
          "formation_steps_by_method": formation_by_method}
    contingency = sorted(f"{arm}/{method}" for (arm, method), level in levels.items() if level["validity"] == NONE)
    return {"step0_sanity_check": step0, "condition_levels": {f"{a}/{m}": v for (a, m), v in levels.items()},
            "D1_ring_by_mod13_method": d1, "D2_generalization_by_mod13_method": d2, "D3_timing": d3,
            "D4_lora_vs_full": d4, "conditions_with_validity_NONE": contingency}


def _subset(record: dict, fields) -> dict:
    return {field: record.get(field) for field in fields}


def descriptive_d5(runs: dict[str, LoadedRun]) -> dict:
    """D5 (descriptive): per run, step-0 and step-3,000 geometry (both families) and final behaviour."""
    out = {}
    for name, run in runs.items():
        first, last = run.geometry[0], run.geometry[-1]
        final_behaviour = run.behaviour[-1]
        entry = {"arm": run.expected.arm, "method": run.expected.method_name, "seed": run.expected.seed}
        for key, label in ((PRIMARY_KEY, "task_context"), (SECONDARY_KEY, "neutral")):
            entry[f"geometry_step0__{label}"] = _subset(first[key], D5_GEOMETRY_FIELDS)
            entry[f"geometry_final__{label}"] = _subset(last[key], D5_GEOMETRY_FIELDS)
        entry["change_in_rho_number_line__task_context"] = (
            last[PRIMARY_KEY]["rho_number_line"] - first[PRIMARY_KEY]["rho_number_line"])
        entry["behaviour_final"] = {k: v for k, v in final_behaviour.items() if k.startswith(D5_BEHAVIOUR_PREFIXES)
                                    or k == "wikitext2_validation_perplexity"}
        entry["behaviour_step0_wikitext2_validation_perplexity"] = run.behaviour[0].get("wikitext2_validation_perplexity")
        entry["secondary_analysis_checkpoint"] = {k: run.run_complete.get(k) for k in (
            "secondary_analysis_step", "secondary_analysis_metric", "secondary_analysis_metric_value")}
        out[name] = entry
    return out


def run_modular_decision(runs_root: Path, grid_path: Path = DEFAULT_GRID_PATH, provenance: dict | None = None,
                         require_probe: bool = True, launch_records_dir: Path | None = None) -> dict:
    runs_root = Path(runs_root)
    expected, grid = expected_main_runs(grid_path)
    runs, problems, flags = {}, [], []
    for run in expected:
        loaded, run_problems, run_flags = check_and_load_run(runs_root, run, require_probe)
        problems += run_problems
        flags += run_flags
        if loaded is not None:
            runs[run.run_name] = loaded
    if problems:
        raise ModularDecisionInputError("Refusing to decide (pre-registration 04): "
                                        f"{len(problems)} input problem(s):\n  " + "\n  ".join(problems))
    provenance_check, provenance_problems, launch_records = provenance_flags(
        runs, grid, LAUNCH_RECORDS_DIR if launch_records_dir is None else launch_records_dir)
    flags += provenance_problems
    per_run = {}
    for name, run in runs.items():
        summary = summarize_run(run.behaviour, run.geometry)
        mismatches = summary_mismatches(summary, run.stored_summary)
        if mismatches:
            flags.append({"code": "stored_run_summary_differs", "message": f"{name}: run_summary.json differs from the "
                          f"recomputed summary in {mismatches} (the recomputed summary is used)"})
        per_run[name] = {"arm": run.expected.arm, "method": run.expected.method_name, "seed": run.expected.seed,
                         "summary": summary}
    decision = decide(per_run, expected)
    if not decision["step0_sanity_check"]["passed"]:
        flags.append({"code": "step0_sanity_check_failed", "message": (
            f"{len(decision['step0_sanity_check']['runs_with_ring_at_step_0'])} runs have RING_PRESENT at step 0 "
            "(more than 1): a pipeline problem; the outcomes below are NOT TO BE INTERPRETED until it is investigated")})
    if decision["conditions_with_validity_NONE"]:
        flags.append({"code": "learning_rate_contingency", "message": (
            f"validity NONE for {decision['conditions_with_validity_NONE']}: section 2.6's contingency applies "
            "(needs an amendment with its cost)")})
    still_rising = sorted(n for n, r in per_run.items() if r["summary"]["held_out_still_rising_at_end"])
    if still_rising:
        flags.append({"code": "held_out_still_rising", "message": f"held-out exact match still rising at step 3,000 "
                      f"(reported, no extension): {still_rising}"})
    input_files = ([runs_root / name / file for name in sorted(runs) for file in RUN_FILES] + [Path(grid_path)]
                   + launch_records)
    return {
        "preregistration": PREREGISTRATION, "rules_module": "src/analysis/modular_arithmetic_preregistered_decisions.py",
        "runs_root": str(runs_root), "provenance": provenance or {}, "provenance_check": provenance_check,
        "require_circular_probe": require_probe, "num_runs": len(runs), "decision": decision,
        "baselines": {"mod13_elimination": MOD13_ELIMINATION_BASELINE, "scrambled_chance": SCRAMBLED_CHANCE_BASELINES},
        "runs": per_run, "descriptive_D5": descriptive_d5(runs), "flags": flags,
        "interpretation_choices": list(INTERPRETATION_CHOICES),
        "input_files": [{"path": _display(path), "sha256": sha256_of_file(path)} for path in input_files],
    }


def _display(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ------------------------------------------------------------------------------------------------ report


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    if isinstance(value, dict):
        return ", ".join(f"{k}: {_fmt(v, digits)}" for k, v in value.items())
    return str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows])


def render_report(result: dict) -> str:
    decision = result["decision"]
    step0 = decision["step0_sanity_check"]
    lines = [f"# Pre-registration 04 decision: mod-13 ring formation in GPT-2 small", "",
             f"Rules: `{result['rules_module']}` (frozen; {result['preregistration']}, Decisions at freeze, Amendment 1). "
             f"Runs: {result['num_runs']} from `{result['runs_root']}`. Inputs and their sha256: decision.json.", ""]
    if not step0["passed"]:
        lines += ["**STEP-0 SANITY CHECK FAILED: the outcomes below are NOT TO BE INTERPRETED until the pipeline is "
                  "investigated (section 5).**", ""]
    lines += ["## Outcomes", ""]
    lines += _table(["question", "method", "outcome"],
                    [["Q1 / D1 ring", m, decision["D1_ring_by_mod13_method"][m]] for m in MOD13_METHODS]
                    + [["Q2 / D2 generalization", m, decision["D2_generalization_by_mod13_method"][m]["label"]
                        + (" (structure-specific)" if decision["D2_generalization_by_mod13_method"][m][
                            "structure_specific_generalization"] else "")] for m in MOD13_METHODS])
    d3 = decision["D3_timing"]
    lines += ["", "Q3 / D3 timing (pre-registration 02 D2 over the 12 mod13 runs; interpretable only for methods with D1 "
              f"RING: {d3['interpretable_for_methods'] or 'none'}):", ""]
    lines += _table(["test", "outcome", "runs with both steps", GEOMETRY_FIRST, SIMULTANEOUS, BEHAVIOUR_FIRST, "p"],
                    [[name, t["outcome"], t["num_models_with_both_steps"], t["counts"][GEOMETRY_FIRST],
                      t["counts"][SIMULTANEOUS], t["counts"][BEHAVIOUR_FIRST], t["sign_test_p_value"]]
                     for name, t in d3.items() if isinstance(t, dict) and "outcome" in t])
    d4 = decision["D4_lora_vs_full"]
    lines += ["", f"Q4 / D4 LoRA vs full: **{d4['outcome']}**; smallest LoRA rank with RING: "
              f"{_fmt(d4['smallest_lora_rank_with_ring'])}; formation steps by method: {_fmt(d4['formation_steps_by_method'])}",
              "", f"Step-0 sanity check: {len(step0['runs_with_ring_at_step_0'])} run(s) with RING_PRESENT at step 0 "
              f"(allowed {step0['allowed']}): {'passed' if step0['passed'] else 'FAILED'} {step0['runs_with_ring_at_step_0']}",
              "", "## Condition levels (ALL / MAJORITY / NONE; controls: the 2-seed rule uses the seed flags)", ""]
    lines += _table(["condition", "validity", "ring (task context)", "ring (neutral)", "generalization", "ring seed flags",
                     "generalization seed flags"],
                    [[c, v["validity"], v["ring"], v["ring_neutral"], v["generalization"], v["ring_seed_flags"],
                      v["generalization_seed_flags"]] for c, v in decision["condition_levels"].items()])
    lines += ["", "## Per run", ""]
    lines += _table(["run", "valid", "ring@3000", "ring neutral", "generalized", "ring@0", "F", "F neutral",
                     "F first crossing", "A", "G", "F vs A", "F vs G", "log10 lag F-A", "log10 lag F-G",
                     "trained test exact", "held-out wrap", "held-out no wrap", "max ring rho", "ring - line",
                     "probe error (deg)", "still rising"],
                    [[name, s["valid"], s["ring_at_final"], s["ring_at_final_neutral"], s["generalized_at_final"],
                      s["ring_at_step_0"], s["formation_step"], s["formation_step_neutral"],
                      s["formation_first_crossing_step"], s["accuracy_step"], s["generalization_step"],
                      s["order_formation_vs_accuracy"], s["order_formation_vs_generalization"],
                      s["log10_lag_formation_vs_accuracy"], s["log10_lag_formation_vs_generalization"],
                      s["final_trained_facts_test_frames_exact"], s["final_held_out_exact_by_stratum"][GENERALIZATION_METRICS[0]],
                      s["final_held_out_exact_by_stratum"][GENERALIZATION_METRICS[1]], s["final_max_ring_rho"],
                      s["final_ring_minus_line"], s["final_min_probe_error_degrees"], s["held_out_still_rising_at_end"]]
                     for name, r in result["runs"].items() for s in [r["summary"]]])
    lines += ["", f"Baselines: mod13 elimination {_fmt(result['baselines']['mod13_elimination'])}; scrambled chance "
              f"{_fmt(result['baselines']['scrambled_chance'])}. Validity metric: `{VALIDITY_METRIC}` >= 0.90.", "",
              "## D5 (descriptive): step 0 and step 3,000, task-context family at L7", ""]
    d5 = result["descriptive_D5"]
    lines += _table(["run", "max ring rho 0 / 3000", "best k 0 / 3000", "rho(line) 0 / 3000", "change in rho(line)",
                     "ring - line 0 / 3000", "Fourier Gini 0 / 3000", "Dirichlet line 0 / 3000", "wrap closure 0 / 3000",
                     "probe error 0 / 3000", "neutral ring - line 0 / 3000", "WikiText ppl 0 / 3000"],
                    [[name, f"{_fmt(a['max_ring_rho'])} / {_fmt(b['max_ring_rho'])}",
                      f"{_fmt(a['best_ring_step_size_rsa'])} / {_fmt(b['best_ring_step_size_rsa'])}",
                      f"{_fmt(a['rho_number_line'])} / {_fmt(b['rho_number_line'])}",
                      e["change_in_rho_number_line__task_context"],
                      f"{_fmt(a['ring_minus_line'])} / {_fmt(b['ring_minus_line'])}",
                      f"{_fmt(a['fourier_power_gini'])} / {_fmt(b['fourier_power_gini'])}",
                      f"{_fmt(a['normalized_dirichlet_energy_number_line'])} / {_fmt(b['normalized_dirichlet_energy_number_line'])}",
                      f"{_fmt(a['wrap_closure_ratio'])} / {_fmt(b['wrap_closure_ratio'])}",
                      f"{_fmt(a['min_probe_error_degrees'])} / {_fmt(b['min_probe_error_degrees'])}",
                      f"{_fmt(e['geometry_step0__neutral']['ring_minus_line'])} / {_fmt(e['geometry_final__neutral']['ring_minus_line'])}",
                      f"{_fmt(e['behaviour_step0_wikitext2_validation_perplexity'])} / "
                      f"{_fmt(e['behaviour_final'].get('wikitext2_validation_perplexity'))}"]
                     for name, e in d5.items() for a, b in [(e["geometry_step0__task_context"], e["geometry_final__task_context"])]])
    lines += ["", "Final behaviour (every scoring set; held-out facts next to the baselines above):", ""]
    behaviour_keys = sorted({k for e in d5.values() for k in e["behaviour_final"]})
    for name, e in d5.items():
        lines.append(f"- `{name}`: " + "; ".join(f"{k} {_fmt(e['behaviour_final'].get(k))}" for k in behaviour_keys))
    lines += ["", "Per-k profiles, Fourier spectra and Dirichlet energies by k (step 0 and 3,000, both families) are in "
              "decision.json (`descriptive_D5`).", "", "## Provenance", ""]
    check = result["provenance_check"]
    lines += [f"- run commits: {check['run_commits']} (one commit: {_fmt(check['one_commit'])}); descends from "
              f"`{FROZEN_TAG}`: {_fmt(check['run_commit_descends_from_freeze_tag'])}",
              f"- runs launched from a dirty tree: {check['runs_with_dirty_tree'] or 'none'}; smoke runs: none (refused); "
              f"grid `preregistered: true`: {_fmt(check['grid_preregistered'])}",
              f"- main launch record(s): {_fmt(check['main_launch_records']) or 'none'}",
              f"- decision commit: {result['provenance'].get('git_commit')}, dirty tree: "
              f"{_fmt(result['provenance'].get('git_tree_dirty'))}, --allow-dirty-tree: "
              f"{_fmt(result['provenance'].get('allow_dirty_tree_flag'))}; circular probe required: "
              f"{_fmt(result['require_circular_probe'])}", "", "## Flags", ""]
    lines += [f"- [{f['code']}] {f['message']}" for f in result["flags"]] or ["- none"]
    lines += ["", "## Interpretation choices", ""] + [f"{i}. {c}" for i, c in enumerate(result["interpretation_choices"], 1)]
    return "\n".join(lines) + "\n"


def write_decision_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(json_safe(result), indent=2))
    report_path.write_text(render_report(result))
    return json_path, report_path
