"""The pre-registered decision for the GPT-2 LoRA gate (pre-registration 01, Part B.5-B.6 with Amendments 1, 3-7, 9-11).

Everything here is a pure function of files that the gate runs wrote (config.json, run_complete.json,
behaviour_by_checkpoint.jsonl, geometry_metrics_by_checkpoint.jsonl) plus the base-model noise-floor summaries.
`scripts/decide_gate_outcome.py` is the command-line entry point.

What decides, and what is only reported:
  * Analysis runs: the 54 `seeds`-phase runs of configs/gate_run_grid.yaml (Amendment 11). `lr_sweep_v2__*` and
    `diagnostic*` runs are never read. Any missing or incomplete expected run is a refusal, not a warning.
  * Analysis checkpoint (Amendment 9): treatments at run_complete `best_step`; controls at their `final_step`
    (which, by Amendments 7a + 9, is the seed-matched treatment's best_step; a mismatch is flagged).
  * Behavioural validity (B.6.1 + Amendments 5, 7b): mean over 3 seeds of the TEST exact match on
    counterfactual-critical items at the analysis step >= 0.90.
  * Geometry at the primary site L7 = blocks.6.hook_resid_post (Amendment 6), per swap arm:
      B_S   = max S over the concept's 12 negative-control runs (B.6.2, Amendment 1c);
      B_m   = max over those runs of max(S_per_value)          (Amendment 3, PROPOSED);
      S_min = max(0.25, noise-floor 97.5th percentile of |S|)   (Amendment 1c/1d);
      R_min = min(0.5, min R over the 12 controls, noise-floor 2.5th percentile of R).
    Classes under the FROZEN Amendment 1c rule and, reported alongside, the PROPOSED Amendment 3 rule.
  * Gap criterion (Amendment 1d): an arm that fails it has its S/flip classes reported as DESCRIPTIVE ONLY.
    If april_august failed it, july_august would drive the months decision if it passed; if both failed, the
    outcome is not automated (Amendment 1d: Delta-rho_local only, and the user is told before acting).
  * Outcome A-F (B.6.4 + Amendment 1c F) on the PRIMARY arm april_august. tuesday_friday is the pre-specified
    replication (Amendment 4); july_august is the secondary arm (Amendment 1b), descriptive only at L7 because it
    fails the gap criterion there. Neither can override the primary.
  * Secondary, never deciding: the same per-run metrics at all 13 sites, CKA, unmoved-value circle integrity,
    the bystander concept, Delta-rho_local against controls, the matched-behaviour comparison (B.6 + Amendment 5),
    and the behaviour secondaries.
Interpretation choices where the pre-registration text is not explicit are listed in INTERPRETATION_NOTES and
written into every report.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.analysis.circular_geometry_metrics import (
    SWAP_CLASS_RANK,
    SwapClassificationThresholds,
    classify_swap_condition,
    classify_swap_run,
    classify_swap_run_requiring_both_months,
)
from src.data.generate_gate_calendar_arithmetic_dataset import BYSTANDER_CONCEPT, SWAP_ARMS

REPO_ROOT = Path(__file__).resolve().parents[2]

# ----------------------------------------------------------------------------------------- pre-registered constants
PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7 (Amendment 6), the same tensor as blocks.7.hook_resid_pre
PRIMARY_SITE_LABEL = "L7"
ANALYSIS_PHASE = "seeds"  # Amendment 11: only seeds-phase runs are analysed
SEEDS = (0, 1, 2)
LORA_TREATMENTS = ("T-lora4", "T-lora16", "T-lora64")
TREATMENTS = LORA_TREATMENTS + ("T-full",)
CONTROLS = ("NC-true-full", "NC-true-lora64", "NC-unrel-full", "NC-unrel-lora64")
LORA_RANK_OF = {"T-lora4": 4, "T-lora16": 16, "T-lora64": 64}
NUMBER_OF_CONTROL_RUNS_PER_CONCEPT = 12  # B.6.2: NC conditions x 3 seeds
VALIDITY_BAR = 0.90  # Amendment 5
VALIDITY_FLOAT_TOLERANCE = 1e-9  # a seed mean of exactly 0.90 must not fail by float rounding
MINIMUM_SWAP_SCORE_FLOOR = 0.25  # S_min = max(0.25, noise term)
COLLAPSE_RATIO_CAP = 0.5  # R_min = min(0.5, ...)
LORA_TO_FULL_RATIO_FOR_A = 0.5  # B.6.4 A: mean S >= 0.5 x mean S of T-full
GAP_MIN_DEGREES = 30.0  # Amendment 1d
GAP_MIN_BOOTSTRAP_SDS = 4.0

FROZEN_RULE = "amendment1c"
PROPOSED_RULE = "amendment3"
RULES = (FROZEN_RULE, PROPOSED_RULE)
# Amendment 3 was ADOPTED by David on 2026-11-29, before any main-experiment run existed: it is the PRIMARY (deciding)
# rule. The frozen Amendment 1c rule is still computed and reported alongside, for transparency.
PRIMARY_RULE = PROPOSED_RULE
MOVING_CONDITION_CLASSES = ("SWAP", "PARTIAL")  # Amendment 1c: "moves geometry" = SWAP or PARTIAL
# Best-LoRA ranking: Amendment 1c SWAP > PARTIAL > COLLAPSE > NONE. Amendment 3 adds ONE_SIDED, which joins COLLAPSE in
# outcome F, so it ranks with COLLAPSE (ties then broken by mean S). SWAP_WITH_OVERSHOOT never reaches the condition
# level (it counts as PARTIAL).
CONDITION_CLASS_RANK = {FROZEN_RULE: dict(SWAP_CLASS_RANK),
                        PROPOSED_RULE: {"SWAP": 3, "PARTIAL": 2, "COLLAPSE": 1, "ONE_SIDED": 1, "NONE": 0}}
F_CONDITION_CLASSES = {FROZEN_RULE: ("COLLAPSE",), PROPOSED_RULE: ("COLLAPSE", "ONE_SIDED")}

ARM_ROLES = {"april_august": "primary", "july_august": "secondary", "tuesday_friday": "replication"}
MONTHS_ARM_PRIORITY = ("april_august", "july_august")  # Amendment 1d: secondary drives only if the primary fails the gap
REPLICATION_ARM = "tuesday_friday"
DEFAULT_NOISE_FLOOR_PATHS = {
    "months": REPO_ROOT / "results" / "gate_noise_floor_base_model_L7" / "noise_floor_summary.json",
    "days_of_week": REPO_ROOT / "results" / "gate_noise_floor_base_model_L7_days_of_week" / "noise_floor_summary.json",
}
RUN_FILES = ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl", "geometry_metrics_by_checkpoint.jsonl")
ARM_METRIC_KEYS = ("S", "S_per_value", "order_flipped", "R", "delta_rho_local", "rho_cyclic_unmoved_values")
CONCEPT_METRIC_KEYS = ("rho_cyclic_all", "pc12_variance", "linear_cka_vs_base")
CONCEPT_DISPLAY = {"months": "month", "days_of_week": "day-of-week"}

INTERPRETATION_NOTES = (
    "Amendment 3 per-condition class, literal reading: SWAP iff all 3 seeds SWAP; COLLAPSE iff >= 2 COLLAPSE; ONE_SIDED "
    "iff >= 2 ONE_SIDED; PARTIAL iff all 3 seeds are SWAP, SWAP_WITH_OVERSHOOT or PARTIAL (SWAP_WITH_OVERSHOOT 'counted "
    "as PARTIAL') and the seed-mean S (the swap score, as in Amendment 1c) >= S_min; else NONE. A condition whose seeds "
    "are all SWAP_WITH_OVERSHOOT is therefore PARTIAL; there is no condition-level SWAP_WITH_OVERSHOOT class.",
    "Amendment 3 best-LoRA ranking: SWAP > PARTIAL > {COLLAPSE, ONE_SIDED} > NONE, then mean S. ONE_SIDED ranks with "
    "COLLAPSE because Amendment 3 folds both into outcome F; the amendment does not state a rank explicitly.",
    "Amendment 3 outcome F sub-case: 'T-full is also COLLAPSE' is read as 'T-full is also COLLAPSE or ONE_SIDED', "
    "consistent with F becoming 'COLLAPSE or ONE_SIDED'.",
    "Outcome A is existential, as in B.6.4: A iff SOME valid LoRA rank moves geometry with mean S >= 0.5 x T-full mean S; "
    "the recommended rank is the smallest such rank. The alternative reading (only the best LoRA rank by class then mean "
    "S is compared) is also computed, and a flag is raised if it gives a different letter.",
    "Outcome A/B is applied literally even when T-full itself does not move geometry (or has mean S <= 0); this case is "
    "flagged because 'mean S >= 0.5 x T-full' is then a weak comparison.",
    "Outcome B, like A, counts only VALID LoRA ranks (B.6.1: a treatment condition counts only if it is valid). Invalid "
    "ranks are reported as 'did not learn the counterfactual behavior'.",
    "Outcome F is checked after A/B and before C/D: it can only occur when no valid LoRA rank moves geometry. Its "
    "sub-cases are those of Amendment 1c (T-full SWAP/PARTIAL -> act as B; T-full also COLLAPSE -> act as D). If T-full "
    "is NONE the sub-case is not pre-specified and is flagged.",
    "Outcome D requires T-full to be valid (else E); if some LoRA ranks are invalid while D applies, this is flagged.",
    "Behavioural validity uses exact match on the TEST counterfactual-critical items "
    "(exact_match__cf_test__<arm>__answer_differs_from_true_order) at the analysis step, mean over seeds >= 0.90 "
    "(Amendments 5, 7b, 9).",
    "Matched-behaviour secondary (B.6 + Amendment 5): S is read at the first evaluated checkpoint whose test critical "
    "exact match is >= 0.90, using the same thresholds as the primary analysis; it is reported and never decides.",
    "Thresholds use the control's own geometry record for each arm (Amendment 1b: every NC run is scored on both "
    "swapped pairs). Controls of a concept = NC-true-* of that concept + the shared NC-unrel-* (12 runs).",
    "Secondary sites: the base-model noise floor exists only at L7, so all-site tables report metrics and the per-site "
    "B_S (max control S at that site) but no classes.",
)

OUTCOME_LABELS = {
    "A": "LoRA works",
    "B": "LoRA partial",
    "C": "LoRA fails, full FT works",
    "D": "behavior without geometry",
    "E": "protocol failure",
    "F": "collapse",
}


def outcome_interpretation(outcome: str, sub_case: str | None, concept: str) -> str:
    """The pre-registered action for an outcome (B.6.4 and Amendment 1c F), worded for the arm's concept."""
    circle = f"{CONCEPT_DISPLAY[concept]} circle"
    texts = {
        ("A", None): "Use LoRA for all later pretrained-model experiments, at the smallest rank that satisfies this.",
        ("B", None): ("Report it plainly. Use full fine-tuning for later pretrained-model experiments; full FT is affordable "
                      "for GPT-2 small. Keep the best LoRA rank as a secondary arm only where it is cheap."),
        ("C", None): (f"Report plainly that, in GPT-2 small with this protocol, LoRA did not reshape the {circle} beyond "
                      "negative controls while full fine-tuning did. Drop LoRA. Use full FT and from-scratch models."),
        ("D", None): (f"Report that fine-tuning changed behavior without moving the {CONCEPT_DISPLAY[concept]}-token geometry at "
                      "the analysis site (consistent with a 'patch/wrapper' mechanism). Shift the weight of the project to "
                      "from-scratch models. Do not run intervention experiments on the pretrained model."),
        ("E", None): ("No conclusion about geometry. Debug the training protocol (data, LR, steps) before rerunning. "
                      "Report this to the user."),
        ("F", "full_ft_moves_act_as_B"): ("Act as in outcome B: use full fine-tuning, and report LoRA as changing geometry "
                                          "without re-ordering it."),
        ("F", "full_ft_also_collapses_act_as_D"): ("Report that fine-tuning merged (or moved one of) the swapped values "
                                                   "instead of re-ordering them, and shift weight to from-scratch models as "
                                                   "in outcome D."),
        ("F", "sub_case_not_pre_specified"): ("The best LoRA rank is F-class but T-full is neither SWAP/PARTIAL nor F-class; "
                                              "Amendment 1c does not pre-specify the action. Report to the user."),
    }
    return texts[(outcome, sub_case)]


class GateDecisionInputError(RuntimeError):
    """The inputs do not support the pre-registered analysis (missing / incomplete / mismatched runs)."""


# ----------------------------------------------------------------------------------------- small helpers

def short_site_label(site_name: str) -> str:
    """'blocks.0.hook_resid_pre' -> 'L0_embed'; 'blocks.6.hook_resid_post' -> 'L7' (as in extract_concept_token_activations,
    duplicated so this module does not import torch / TransformerLens)."""
    if site_name == "blocks.0.hook_resid_pre":
        return "L0_embed"
    return f"L{int(site_name.split('.')[1]) + 1}"


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _finite(value) -> bool:
    return _is_number(value) and math.isfinite(value)


def _nan_safe_max(values) -> float:
    finite = [float(v) for v in values if _finite(v)]
    return max(finite) if finite else float("nan")


def _nan_safe_min(values) -> float:
    finite = [float(v) for v in values if _finite(v)]
    return min(finite) if finite else float("nan")


def _mean(values) -> float:
    values = [float(v) for v in values]
    return float(np.mean(values)) if values else float("nan")


def _sort_key_number(value) -> float:
    return float(value) if _finite(value) else -math.inf


def sha256_of_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def json_safe(value):
    """Recursively replace non-finite floats with None so decision.json is strict JSON."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _flag(code: str, message: str, **context) -> dict:
    return {"code": code, "message": message, **context}


# ----------------------------------------------------------------------------------------- expected runs (the grid)

@dataclass(frozen=True)
class ExpectedRun:
    run_name: str
    condition: str
    concept: str  # the grid block's concept (NC-unrel: "months", but its controls serve both concepts)
    swap_arm: str  # GateRunConfig.swap_arm (fixes the concept's scoring sets)
    arm_label: str
    seed: int
    method: str
    data_condition: str
    lora_rank: int | None
    learning_rate: float
    matched_treatment_run: str | None

    @property
    def is_treatment(self) -> bool:
        return self.condition in TREATMENTS

    @property
    def is_control(self) -> bool:
        return self.condition in CONTROLS

    @property
    def is_shared_unrelated_control(self) -> bool:
        return self.condition.startswith("NC-unrel")


def expected_analysis_runs(grid: dict | None = None) -> list[ExpectedRun]:
    """The seeds-phase runs of configs/gate_run_grid.yaml, via the launcher's own expansion (same names and configs)."""
    from modal_apps import run_gate_on_modal as gate_app

    grid = gate_app.load_gate_run_grid() if grid is None else grid
    expected = []
    for run in gate_app.expand_gate_run_grid(grid):
        if run["phase"] != ANALYSIS_PHASE:
            continue
        config = run["config"]
        if not _is_number(config["learning_rate"]):
            raise GateDecisionInputError(f"{run['run_name']}: learning rate not selected in the grid ({config['learning_rate']!r})")
        expected.append(ExpectedRun(
            run_name=run["run_name"], condition=run["condition"], concept=run["concept"], swap_arm=config["swap_arm"],
            arm_label=config["extra"]["arm_label"], seed=int(config["seed"]), method=config["method"],
            data_condition=config["data_condition"], lora_rank=config["lora_rank"],
            learning_rate=float(config["learning_rate"]),
            matched_treatment_run=config["extra"].get("matched_treatment_run"),
        ))
    return expected


def treatment_runs_of_arm(expected: list[ExpectedRun], arm: str) -> dict[str, list[ExpectedRun]]:
    """condition -> its 3 seeds (sorted) for one swap arm. Raises if the grid does not give exactly SEEDS."""
    by_condition = {}
    for condition in TREATMENTS:
        runs = sorted((r for r in expected if r.condition == condition and r.swap_arm == arm), key=lambda r: r.seed)
        if tuple(r.seed for r in runs) != SEEDS:
            raise GateDecisionInputError(f"grid: {condition} on {arm} has seeds {[r.seed for r in runs]}, expected {list(SEEDS)}")
        by_condition[condition] = runs
    return by_condition


def control_runs_of_concept(expected: list[ExpectedRun], concept: str) -> list[ExpectedRun]:
    """B.6.2 noise band runs for a concept: its NC-true-* runs and the shared NC-unrel-* runs (12 runs)."""
    runs = sorted((r for r in expected if r.is_control and (r.is_shared_unrelated_control or r.concept == concept)),
                  key=lambda r: (CONTROLS.index(r.condition), r.seed))
    if len(runs) != NUMBER_OF_CONTROL_RUNS_PER_CONCEPT:
        raise GateDecisionInputError(f"grid: {len(runs)} negative-control runs for {concept}, expected "
                                     f"{NUMBER_OF_CONTROL_RUNS_PER_CONCEPT}: {[r.run_name for r in runs]}")
    return runs


# ----------------------------------------------------------------------------------------- loading + validation

@dataclass
class LoadedRun:
    expected: ExpectedRun
    config: dict
    run_complete: dict
    behaviour_by_step: dict[int, dict]
    geometry_by_step: dict[int, dict]
    analysis_step: int
    analysis_step_source: str
    files: dict[str, Path] = field(default_factory=dict)

    @property
    def behaviour(self) -> dict:
        return self.behaviour_by_step[self.analysis_step]

    @property
    def geometry(self) -> dict:
        return self.geometry_by_step[self.analysis_step]


def _config_mismatches(expected: ExpectedRun, config: dict) -> list[str]:
    extra = config.get("extra") or {}
    checks = {
        "run_name": (config.get("run_name"), expected.run_name),
        "method": (config.get("method"), expected.method),
        "data_condition": (config.get("data_condition"), expected.data_condition),
        "swap_arm": (config.get("swap_arm"), expected.swap_arm),
        "seed": (config.get("seed"), expected.seed),
        "lora_rank": (config.get("lora_rank"), expected.lora_rank),
        "extra.phase": (extra.get("phase"), ANALYSIS_PHASE),
        "extra.condition": (extra.get("condition"), expected.condition),
    }
    problems = [f"{key}={got!r} (grid: {want!r})" for key, (got, want) in checks.items() if got != want]
    learning_rate = config.get("learning_rate")
    if not _is_number(learning_rate) or not math.isclose(float(learning_rate), expected.learning_rate, rel_tol=1e-9):
        problems.append(f"learning_rate={learning_rate!r} (grid: {expected.learning_rate!r})")
    return problems


def _geometry_key_problems(record: dict) -> list[str]:
    sites = record.get("sites") or {}
    if PRIMARY_SITE not in sites:
        return [f"no {PRIMARY_SITE} in the geometry record"]
    problems = []
    for arm, (concept, _pair, _order) in SWAP_ARMS.items():
        block = sites[PRIMARY_SITE].get(concept, {}).get(arm)
        if block is None:
            problems.append(f"no {concept}/{arm} at {PRIMARY_SITE}")
            continue
        missing = [k for k in ARM_METRIC_KEYS if k not in block]
        if missing:
            problems.append(f"{concept}/{arm} at {PRIMARY_SITE} lacks {missing}")
    return problems


def load_analysis_runs(runs_root: Path, expected_runs: list[ExpectedRun]) -> tuple[dict[str, LoadedRun], list[dict]]:
    """Load every expected run, or refuse (GateDecisionInputError listing every problem). Returns (runs, flags)."""
    runs_root = Path(runs_root)
    problems: list[str] = []
    loaded: dict[str, LoadedRun] = {}
    flags: list[dict] = []
    if not runs_root.is_dir():
        raise GateDecisionInputError(f"runs root {runs_root} does not exist")
    for expected in expected_runs:
        directory = runs_root / expected.run_name
        if not directory.is_dir():
            problems.append(f"{expected.run_name}: MISSING (no directory {directory})")
            continue
        missing = [name for name in RUN_FILES if not (directory / name).is_file()]
        if missing:
            problems.append(f"{expected.run_name}: INCOMPLETE (missing {', '.join(missing)})")
            continue
        try:
            config = json.loads((directory / "config.json").read_text())["config"]
            run_complete = json.loads((directory / "run_complete.json").read_text())
            behaviour = {int(r["step"]): r for r in _read_jsonl(directory / "behaviour_by_checkpoint.jsonl")}
            geometry = {int(r["step"]): r for r in _read_jsonl(directory / "geometry_metrics_by_checkpoint.jsonl")}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            problems.append(f"{expected.run_name}: UNREADABLE ({type(error).__name__}: {error})")
            continue
        mismatches = _config_mismatches(expected, config)
        if mismatches:
            problems.append(f"{expected.run_name}: config.json does not match the grid: {'; '.join(mismatches)}")
            continue
        if run_complete.get("run_name") != expected.run_name:
            problems.append(f"{expected.run_name}: run_complete.json names {run_complete.get('run_name')!r}")
            continue
        source_key = "best_step" if expected.is_treatment else "final_step"
        step = run_complete.get(source_key)
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            problems.append(f"{expected.run_name}: INCOMPLETE (run_complete.json {source_key}={step!r})")
            continue
        if expected.is_treatment and "primary_analysis_step" in run_complete and run_complete["primary_analysis_step"] != step:
            problems.append(f"{expected.run_name}: run_complete primary_analysis_step "
                            f"{run_complete['primary_analysis_step']!r} != best_step {step}")
            continue
        if step not in behaviour:
            problems.append(f"{expected.run_name}: no behaviour record at the analysis step {step} ({source_key})")
            continue
        if step not in geometry:
            problems.append(f"{expected.run_name}: no geometry record at the analysis step {step} ({source_key})")
            continue
        key_problems = _geometry_key_problems(geometry[step])
        if key_problems:
            problems.append(f"{expected.run_name}: geometry record at step {step}: {'; '.join(key_problems)}")
            continue
        if expected.is_treatment:
            validity_key = validity_metric_key(expected.swap_arm)
            if not _is_number(behaviour[step].get(validity_key)):
                problems.append(f"{expected.run_name}: behaviour record at step {step} lacks {validity_key}")
                continue
        loaded[expected.run_name] = LoadedRun(
            expected=expected, config=config, run_complete=run_complete, behaviour_by_step=behaviour,
            geometry_by_step=geometry, analysis_step=step,
            analysis_step_source=("run_complete.best_step (Amendment 9)" if expected.is_treatment
                                  else "run_complete.final_step (= matched treatment's best_step, Amendments 7a + 9)"),
            files={name: directory / name for name in RUN_FILES},
        )
    if problems:
        raise GateDecisionInputError(
            f"Refusing to decide: {len(problems)} of {len(expected_runs)} expected seeds-phase runs are missing, incomplete "
            "or mismatched:\n  - " + "\n  - ".join(problems))
    for run in loaded.values():
        matched = run.expected.matched_treatment_run
        if run.expected.is_control:
            treatment = loaded.get(matched) if matched else None
            if treatment is None:
                raise GateDecisionInputError(f"{run.expected.run_name}: matched treatment {matched!r} is not an analysis run")
            if run.analysis_step != treatment.analysis_step:
                flags.append(_flag(
                    "CONTROL_STEP_MISMATCH",
                    f"{run.expected.run_name} final_step {run.analysis_step} != matched {matched} best_step "
                    f"{treatment.analysis_step} (Amendments 7a + 9 require equality); analysed at its final step anyway.",
                    run=run.expected.run_name))
    expected_names = {r.run_name for r in expected_runs}
    unexpected = sorted(p.name for p in runs_root.iterdir()
                        if p.is_dir() and p.name.startswith(ANALYSIS_PHASE + "__") and p.name not in expected_names)
    if unexpected:
        flags.append(_flag("UNEXPECTED_SEEDS_RUN_DIRECTORIES",
                           f"ignored {len(unexpected)} seeds__* directories that are not in the grid: {unexpected}",
                           directories=unexpected))
    return loaded, flags


# ----------------------------------------------------------------------------------------- noise floor (Amendment 1d)

@dataclass(frozen=True)
class NoiseFloorTerms:
    arm: str
    source: str
    absolute_swap_score_percentile_97_5: float
    distance_ratio_percentile_2_5: float
    baseline_gap_degrees: float
    bootstrap_gap_sd_degrees: float
    passes_gap_criterion: bool
    gap_criterion_recomputed: bool


def load_noise_floor_terms(paths: dict[str, Path] | None = None) -> tuple[dict[str, NoiseFloorTerms], list[dict]]:
    """Per-arm noise-floor terms from the base-model noise-floor summaries (one file per concept)."""
    paths = {**DEFAULT_NOISE_FLOOR_PATHS, **(paths or {})}
    terms: dict[str, NoiseFloorTerms] = {}
    flags: list[dict] = []
    for concept, path in paths.items():
        path = Path(path)
        if not path.is_file():
            raise GateDecisionInputError(f"noise-floor summary for {concept} not found: {path}")
        summary = json.loads(path.read_text())
        if summary.get("smoke_test"):
            raise GateDecisionInputError(f"{path} is a smoke-test noise floor")
        if summary.get("analysis_site_hook") != PRIMARY_SITE:
            raise GateDecisionInputError(f"{path} is at {summary.get('analysis_site_hook')!r}, not the primary site {PRIMARY_SITE}")
        for arm, arm_summary in summary["arms"].items():
            if SWAP_ARMS.get(arm, (None,))[0] != concept:
                raise GateDecisionInputError(f"{path}: arm {arm!r} is not an arm of {concept}")
            gap, gap_sd = float(arm_summary["baseline_gap_G_degrees"]), float(arm_summary["bootstrap_gap_sd_degrees"])
            recomputed = gap >= GAP_MIN_DEGREES and gap >= GAP_MIN_BOOTSTRAP_SDS * gap_sd
            stored = bool(arm_summary["passes_gap_criterion"])
            if recomputed != stored:
                flags.append(_flag("GAP_CRITERION_RECOMPUTATION_DISAGREES",
                                   f"{arm}: stored passes_gap_criterion={stored} but G={gap:.3f}, sd={gap_sd:.4f} gives "
                                   f"{recomputed}; the stored value is used.", arm=arm))
            terms[arm] = NoiseFloorTerms(
                arm=arm, source=str(path),
                absolute_swap_score_percentile_97_5=float(arm_summary["S_bootstrap"]["abs_percentile_97_5"]),
                distance_ratio_percentile_2_5=float(arm_summary["R_bootstrap"]["percentile_2_5"]),
                baseline_gap_degrees=gap, bootstrap_gap_sd_degrees=gap_sd,
                passes_gap_criterion=stored, gap_criterion_recomputed=recomputed,
            )
    missing = [arm for arm in ARM_ROLES if arm not in terms]
    if missing:
        raise GateDecisionInputError(f"no noise-floor terms for arm(s) {missing}")
    return terms, flags


# ----------------------------------------------------------------------------------------- metrics, thresholds, classes

def validity_metric_key(arm: str) -> str:
    """Amendments 7b + 9: test exact match on counterfactual-critical items."""
    return f"exact_match__cf_test__{arm}__answer_differs_from_true_order"


def arm_metrics_from_geometry_record(record: dict, arm: str, site: str = PRIMARY_SITE) -> dict:
    """One arm's swap metrics (and its concept's global metrics) at one site of one checkpoint record."""
    concept = SWAP_ARMS[arm][0]
    concept_block = record["sites"][site][concept]
    arm_block = concept_block[arm]
    metrics = {key: arm_block[key] for key in ARM_METRIC_KEYS}
    metrics["S_per_value"] = [float(v) for v in metrics["S_per_value"]]
    metrics["order_flipped"] = bool(metrics["order_flipped"])
    metrics.update({key: concept_block.get(key) for key in CONCEPT_METRIC_KEYS})
    return metrics


def compute_arm_thresholds(control_metrics: list[dict], noise: NoiseFloorTerms) -> dict:
    """B_S, B_m, S_min, R_min (Amendments 1c, 1d, 3) from the 12 controls' metrics for this arm, plus components."""
    swap_scores = [m["S"] for m in control_metrics]
    per_value_maxima = [_nan_safe_max(m["S_per_value"]) for m in control_metrics]
    ratios = [m["R"] for m in control_metrics]
    control_min_ratio = _nan_safe_min(ratios)
    return {
        "B_S": _nan_safe_max(swap_scores),
        "B_m": _nan_safe_max(per_value_maxima),
        "S_min": max(MINIMUM_SWAP_SCORE_FLOOR, noise.absolute_swap_score_percentile_97_5),
        "R_min": min(COLLAPSE_RATIO_CAP, control_min_ratio, noise.distance_ratio_percentile_2_5),
        "max_control_delta_rho_local": _nan_safe_max([m["delta_rho_local"] for m in control_metrics]),
        "components": {
            "S_min_floor": MINIMUM_SWAP_SCORE_FLOOR,
            "S_min_noise_floor_abs_S_percentile_97_5": noise.absolute_swap_score_percentile_97_5,
            "R_min_cap": COLLAPSE_RATIO_CAP,
            "R_min_control_min_R": control_min_ratio,
            "R_min_noise_floor_R_percentile_2_5": noise.distance_ratio_percentile_2_5,
            "num_control_runs": len(control_metrics),
            "num_non_finite_control_values": sum(
                not _finite(v) for m in control_metrics for v in [m["S"], m["R"], *m["S_per_value"]]),
        },
    }


def classify_run_under_rule(metrics: dict, thresholds: dict, rule: str) -> str:
    if rule == FROZEN_RULE:
        return classify_swap_run(metrics["S"], metrics["order_flipped"], metrics["R"], SwapClassificationThresholds(
            negative_control_max_swap_score=thresholds["B_S"], minimum_swap_score=thresholds["S_min"],
            collapse_distance_ratio=thresholds["R_min"]))
    if rule == PROPOSED_RULE:
        return classify_swap_run_requiring_both_months(
            tuple(metrics["S_per_value"]), metrics["order_flipped"], metrics["R"],
            negative_control_max_per_month_fraction=thresholds["B_m"], minimum_swap_score=thresholds["S_min"],
            collapse_distance_ratio=thresholds["R_min"])
    raise ValueError(f"unknown rule {rule!r}")


def classify_swap_condition_requiring_both_months(
    per_seed_classes: list[str], per_seed_swap_scores: list[float], minimum_swap_score: float
) -> str:
    """Amendment 3 (PROPOSED) per-condition class: Amendment 1c's rule with ONE_SIDED added (>= 2 of 3 seeds), and
    SWAP_WITH_OVERSHOOT seeds counted as PARTIAL."""
    if all(c == "SWAP" for c in per_seed_classes):
        return "SWAP"
    if sum(c == "COLLAPSE" for c in per_seed_classes) >= 2:
        return "COLLAPSE"
    if sum(c == "ONE_SIDED" for c in per_seed_classes) >= 2:
        return "ONE_SIDED"
    if all(c in ("SWAP", "SWAP_WITH_OVERSHOOT", "PARTIAL") for c in per_seed_classes) \
            and np.mean(per_seed_swap_scores) >= minimum_swap_score:
        return "PARTIAL"
    return "NONE"


def classify_condition_under_rule(per_seed_classes: list[str], per_seed_swap_scores: list[float], minimum_swap_score: float,
                                  rule: str) -> str:
    if rule == FROZEN_RULE:
        return classify_swap_condition(per_seed_classes, per_seed_swap_scores, minimum_swap_score)
    if rule == PROPOSED_RULE:
        return classify_swap_condition_requiring_both_months(per_seed_classes, per_seed_swap_scores, minimum_swap_score)
    raise ValueError(f"unknown rule {rule!r}")


# ----------------------------------------------------------------------------------------- outcome (B.6.4 + 1c F)

def determine_gate_outcome(conditions: dict[str, dict], rule: str, concept: str = "months") -> dict:
    """Outcome A-F for one arm under one rule.

    conditions: for each of TREATMENTS, {"valid": bool, "condition_class": str, "mean_S": float}.
    """
    rank_of_class = CONDITION_CLASS_RANK[rule]
    f_classes = F_CONDITION_CLASSES[rule]
    flags: list[dict] = []
    t_full = conditions["T-full"]
    t_full_moves = t_full["condition_class"] in MOVING_CONDITION_CLASSES
    valid_lora = [c for c in LORA_TREATMENTS if conditions[c]["valid"]]
    invalid_lora = [c for c in LORA_TREATMENTS if not conditions[c]["valid"]]
    result = {
        "rule": rule, "outcome": None, "label": None, "sub_case": None, "interpretation": None,
        "t_full_valid": bool(t_full["valid"]), "t_full_class": t_full["condition_class"], "t_full_mean_S": t_full["mean_S"],
        "t_full_moves_geometry": t_full_moves, "valid_lora_ranks": valid_lora,
        "invalid_lora_ranks_did_not_learn_the_counterfactual_behavior": invalid_lora,
        "best_lora_rank": None, "best_lora_class": None, "best_lora_mean_S": None,
        "moving_valid_lora_ranks": [], "half_t_full_mean_S": LORA_TO_FULL_RATIO_FOR_A * t_full["mean_S"]
        if _is_number(t_full["mean_S"]) else float("nan"),
        "lora_ranks_meeting_A_ratio": [], "recommended_lora_rank": None,
        "outcome_if_only_the_best_lora_rank_is_compared": None, "flags": flags,
    }

    def finish(outcome: str, sub_case: str | None = None) -> dict:
        result.update(outcome=outcome, sub_case=sub_case, label=OUTCOME_LABELS[outcome],
                      interpretation=outcome_interpretation(outcome, sub_case, concept))
        return result

    if not t_full["valid"]:
        return finish("E")
    if invalid_lora:
        flags.append(_flag("LORA_RANK_DID_NOT_LEARN",
                           f"{', '.join(invalid_lora)} did not reach the validity bar: reported as 'did not learn the "
                           "counterfactual behavior' (a capacity/optimization result), excluded from the geometry comparison.",
                           rule=rule))
    if valid_lora:
        def best_key(c):
            return (rank_of_class[conditions[c]["condition_class"]], _sort_key_number(conditions[c]["mean_S"]), -LORA_RANK_OF[c])
        best = max(valid_lora, key=best_key)
        tied = [c for c in valid_lora if c != best and best_key(c)[:2] == best_key(best)[:2]]
        if tied and rank_of_class[conditions[best]["condition_class"]] > 0:  # a tie among NONE ranks decides nothing
            flags.append(_flag("BEST_LORA_RANK_EXACT_TIE", f"{best} ties {tied} on class and mean S; the smaller rank was taken.",
                               rule=rule))
        result.update(best_lora_rank=best, best_lora_class=conditions[best]["condition_class"],
                      best_lora_mean_S=conditions[best]["mean_S"])
    moving = [c for c in valid_lora if conditions[c]["condition_class"] in MOVING_CONDITION_CLASSES]
    result["moving_valid_lora_ranks"] = moving
    if moving:
        half = result["half_t_full_mean_S"]
        meeting = [c for c in moving if _finite(conditions[c]["mean_S"]) and _finite(half) and conditions[c]["mean_S"] >= half]
        result["lora_ranks_meeting_A_ratio"] = meeting
        if not t_full_moves:
            flags.append(_flag("T_FULL_DOES_NOT_MOVE_GEOMETRY",
                               f"a valid LoRA rank moves geometry but T-full is {t_full['condition_class']}; A/B is applied "
                               "literally (mean S >= 0.5 x T-full mean S).", rule=rule))
        if not (_finite(t_full["mean_S"]) and t_full["mean_S"] > 0):
            flags.append(_flag("T_FULL_MEAN_S_NOT_POSITIVE",
                               f"T-full mean S = {t_full['mean_S']}; the 0.5 x T-full comparison is degenerate.", rule=rule))
        best = result["best_lora_rank"]
        result["outcome_if_only_the_best_lora_rank_is_compared"] = "A" if best in meeting else "B"
        if meeting:
            result["recommended_lora_rank"] = min(meeting, key=lambda c: LORA_RANK_OF[c])
            outcome = "A"
        else:
            outcome = "B"
        if result["outcome_if_only_the_best_lora_rank_is_compared"] != outcome:
            flags.append(_flag("A_B_READING_DIFFERS",
                               f"existential reading gives {outcome}; comparing only the best LoRA rank ({best}) gives "
                               f"{result['outcome_if_only_the_best_lora_rank_is_compared']}.", rule=rule))
        return finish(outcome)
    if result["best_lora_class"] in f_classes:
        if t_full_moves:
            return finish("F", "full_ft_moves_act_as_B")
        if t_full["condition_class"] in f_classes:
            return finish("F", "full_ft_also_collapses_act_as_D")
        flags.append(_flag("F_SUB_CASE_NOT_PRE_SPECIFIED",
                           f"best LoRA rank is {result['best_lora_class']} and T-full is {t_full['condition_class']}.",
                           rule=rule))
        return finish("F", "sub_case_not_pre_specified")
    if t_full_moves:
        return finish("C")
    if invalid_lora:
        flags.append(_flag("D_WITH_INVALID_LORA_RANKS",
                           f"outcome D with {', '.join(invalid_lora)} not valid: those ranks are 'did not learn', not "
                           "'behavior without geometry'.", rule=rule))
    return finish("D")


# ----------------------------------------------------------------------------------------- one arm

def _behaviour_secondaries(record: dict, arm: str) -> dict:
    keys = {
        "test_critical_exact_match": validity_metric_key(arm),
        "validation_critical_exact_match": f"exact_match__cf_validation__{arm}__answer_differs_from_true_order",
        "test_critical_forced_choice": f"accuracy__cf_test__{arm}__answer_differs_from_true_order",
        "n3_critical_exact_match": f"exact_match__cf_n3_generalization__{arm}__answer_differs_from_true_order",
        "novel_direction_words_critical_exact_match": f"exact_match__cf_novel_direction_words__{arm}__answer_differs_from_true_order",
        "engels_exact_match": f"exact_match__cf_engels_test__{arm}",
        "engels_critical_exact_match": f"exact_match__cf_engels_test__{arm}__answer_differs_from_true_order",
        "real_calendar_test_exact_match": "exact_match__true_test",
        "bystander_forced_choice": "accuracy__bystander_true_test",
        "bystander_exact_match": "exact_match__bystander_true_test",
        "train_statements_exact_match": "exact_match__train_statements_sample",
        "wikitext2_validation_perplexity": "wikitext2_validation_perplexity",
        "validation_critical_answer_loss": f"answer_loss__cf_validation__{arm}__answer_differs_from_true_order",
    }
    return {name: record.get(key) for name, key in keys.items()}


def _bystander_geometry(record: dict, concept: str) -> dict:
    bystander = BYSTANDER_CONCEPT[concept]
    block = record["sites"][PRIMARY_SITE].get(bystander, {})
    result = {"concept": bystander, **{k: block.get(k) for k in CONCEPT_METRIC_KEYS}}
    for arm, (arm_concept, _pair, _order) in SWAP_ARMS.items():
        if arm_concept == bystander and arm in block:
            result[f"{arm}_S"] = block[arm].get("S")
            result[f"{arm}_order_flipped"] = block[arm].get("order_flipped")
    return result


def _matched_behaviour_checkpoint(run: LoadedRun, arm: str) -> tuple[int | None, str | None]:
    """First evaluated step whose test critical exact match >= 0.90 (B.6 secondary, Amendment 5)."""
    key = validity_metric_key(arm)
    for step in sorted(run.behaviour_by_step):
        value = run.behaviour_by_step[step].get(key)
        if _is_number(value) and value >= VALIDITY_BAR - VALIDITY_FLOAT_TOLERANCE:
            if step not in run.geometry_by_step:
                return step, "geometry missing at the first checkpoint >= 0.90"
            return step, None
    return None, "never reached 0.90"


def analyze_arm(arm: str, runs: dict[str, LoadedRun], expected: list[ExpectedRun], noise: NoiseFloorTerms) -> dict:
    """Validity, thresholds, per-run and per-condition classes (both rules), outcome (both rules), and secondaries."""
    concept = SWAP_ARMS[arm][0]
    treatments = treatment_runs_of_arm(expected, arm)
    controls = control_runs_of_concept(expected, concept)
    flags: list[dict] = []
    descriptive_only = not noise.passes_gap_criterion
    if descriptive_only:
        flags.append(_flag("GAP_CRITERION_FAILED_DESCRIPTIVE_ONLY",
                           f"{arm} fails the Amendment 1d gap criterion at L7 (G = {noise.baseline_gap_degrees:.2f} deg, "
                           f"sd = {noise.bootstrap_gap_sd_degrees:.4f}): its S/flip-based classes and outcome are DESCRIPTIVE "
                           "ONLY.", arm=arm))

    control_metrics = {r.run_name: arm_metrics_from_geometry_record(runs[r.run_name].geometry, arm) for r in controls}
    thresholds = compute_arm_thresholds(list(control_metrics.values()), noise)
    if thresholds["components"]["num_non_finite_control_values"]:
        flags.append(_flag("NON_FINITE_CONTROL_VALUES", f"{arm}: non-finite S/R values among controls were ignored in "
                           "the thresholds.", arm=arm))

    per_run: list[dict] = []

    def run_row(run: LoadedRun, metrics: dict, role: str) -> dict:
        row = {
            "run_name": run.expected.run_name, "condition": run.expected.condition, "seed": run.expected.seed,
            "role": role, "analysis_step": run.analysis_step, "analysis_step_source": run.analysis_step_source,
            "final_step": run.run_complete.get("final_step"), "best_step": run.run_complete.get("best_step"),
            **{k: metrics[k] for k in ARM_METRIC_KEYS + CONCEPT_METRIC_KEYS},
            "class": {rule: classify_run_under_rule(metrics, thresholds, rule) for rule in RULES},
            "delta_rho_local_exceeds_all_controls": bool(_finite(metrics["delta_rho_local"]) and _finite(
                thresholds["max_control_delta_rho_local"]) and metrics["delta_rho_local"] > thresholds["max_control_delta_rho_local"]),
            "bystander_geometry": _bystander_geometry(run.geometry, concept),
            "behaviour": _behaviour_secondaries(run.behaviour, arm),
        }
        return row

    for r in controls:
        per_run.append(run_row(runs[r.run_name], control_metrics[r.run_name], "negative_control"))

    conditions: dict[str, dict] = {}
    for condition, seed_runs in treatments.items():
        rows = []
        for r in seed_runs:
            run = runs[r.run_name]
            rows.append(run_row(run, arm_metrics_from_geometry_record(run.geometry, arm), "treatment"))
        per_run.extend(rows)
        validity_values = [row["behaviour"]["test_critical_exact_match"] for row in rows]
        validity_mean = _mean(validity_values)
        swap_scores = [row["S"] for row in rows]
        summary = {
            "runs": [row["run_name"] for row in rows], "analysis_steps": [row["analysis_step"] for row in rows],
            "validity_metric": validity_metric_key(arm), "validity_per_seed": validity_values,
            "validity_mean": validity_mean, "valid": bool(validity_mean >= VALIDITY_BAR - VALIDITY_FLOAT_TOLERANCE),
            "S_per_seed": swap_scores, "mean_S": _mean(swap_scores),
            "S_per_value_per_seed": [row["S_per_value"] for row in rows],
            "order_flipped_per_seed": [row["order_flipped"] for row in rows],
            "R_per_seed": [row["R"] for row in rows],
            "delta_rho_local_per_seed": [row["delta_rho_local"] for row in rows],
            "delta_rho_local_moves_all_seeds_exceed_controls": all(row["delta_rho_local_exceeds_all_controls"] for row in rows),
            "classes": {},
        }
        for rule in RULES:
            per_seed = [row["class"][rule] for row in rows]
            summary["classes"][rule] = {
                "per_seed": per_seed,
                "condition": classify_condition_under_rule(per_seed, swap_scores, thresholds["S_min"], rule),
            }
        conditions[condition] = summary

    outcomes = {}
    for rule in RULES:
        outcome = determine_gate_outcome(
            {c: {"valid": s["valid"], "condition_class": s["classes"][rule]["condition"], "mean_S": s["mean_S"]}
             for c, s in conditions.items()}, rule, concept)
        outcome["descriptive_only"] = descriptive_only
        for flag in outcome["flags"]:
            flag.setdefault("arm", arm)
        outcomes[rule] = outcome

    return {
        "arm": arm, "concept": concept, "role": ARM_ROLES[arm], "swapped_pair": list(SWAP_ARMS[arm][1]),
        "primary_site": PRIMARY_SITE, "primary_site_label": PRIMARY_SITE_LABEL,
        "gap_criterion": {"passes": noise.passes_gap_criterion, "G_degrees": noise.baseline_gap_degrees,
                          "bootstrap_sd_degrees": noise.bootstrap_gap_sd_degrees,
                          "recomputed_passes": noise.gap_criterion_recomputed, "noise_floor_source": noise.source},
        "descriptive_only": descriptive_only,
        "thresholds": thresholds,
        "control_runs": [r.run_name for r in controls],
        "per_run_L7": per_run,
        "conditions": conditions,
        "outcome_by_rule": outcomes,
        "secondary": {
            "all_sites": _all_sites_secondary(arm, runs, treatments, controls),
            "matched_behaviour": _matched_behaviour_secondary(arm, runs, treatments, thresholds),
        },
        "flags": flags,
    }


def _all_sites_secondary(arm: str, runs: dict[str, LoadedRun], treatments: dict[str, list[ExpectedRun]],
                         controls: list[ExpectedRun]) -> dict:
    """Per site: max control S (B_S at that site), and per condition the seed means of the metrics. No classes."""
    sites = list(runs[controls[0].run_name].geometry["sites"])
    by_site = {}
    for site in sites:
        def metrics_of(run_name: str) -> dict | None:
            try:
                return arm_metrics_from_geometry_record(runs[run_name].geometry, arm, site)
            except KeyError:
                return None
        control_metrics = [m for m in (metrics_of(r.run_name) for r in controls) if m is not None]
        max_control_s = _nan_safe_max([m["S"] for m in control_metrics])
        site_entry = {"site_label": short_site_label(site), "max_control_S": max_control_s,
                      "max_control_delta_rho_local": _nan_safe_max([m["delta_rho_local"] for m in control_metrics]),
                      "conditions": {}, "per_run": {}}
        groups = {**{c: [r.run_name for r in rs] for c, rs in treatments.items()},
                  **{c: [r.run_name for r in controls if r.condition == c] for c in CONTROLS}}
        for condition, names in groups.items():
            metrics_by_run = {n: m for n, m in ((n, metrics_of(n)) for n in names) if m is not None}
            site_entry["per_run"].update(metrics_by_run)
            metrics = list(metrics_by_run.values())
            site_entry["conditions"][condition] = {
                "num_runs": len(metrics),
                "mean_S": _mean([m["S"] for m in metrics]),
                "num_S_above_max_control_S": sum(_finite(m["S"]) and m["S"] > max_control_s for m in metrics),
                "num_order_flipped": sum(m["order_flipped"] for m in metrics),
                "mean_R": _mean([m["R"] for m in metrics]),
                "mean_delta_rho_local": _mean([m["delta_rho_local"] for m in metrics]),
                "mean_rho_cyclic_unmoved_values": _mean([m["rho_cyclic_unmoved_values"] for m in metrics]),
                "mean_linear_cka_vs_base": _mean([m["linear_cka_vs_base"] for m in metrics if _is_number(m["linear_cka_vs_base"])]),
            }
        by_site[site] = site_entry
    return by_site


def _matched_behaviour_secondary(arm: str, runs: dict[str, LoadedRun], treatments: dict[str, list[ExpectedRun]],
                                 thresholds: dict) -> dict:
    """B.6 secondary comparison (Amendment 5 bar): S at the first checkpoint with test critical exact match >= 0.90."""
    result = {}
    for condition, seed_runs in treatments.items():
        rows = []
        for r in seed_runs:
            run = runs[r.run_name]
            step, problem = _matched_behaviour_checkpoint(run, arm)
            row = {"run_name": r.run_name, "seed": r.seed, "step": step, "problem": problem}
            if problem is None:
                try:
                    metrics = arm_metrics_from_geometry_record(run.geometry_by_step[step], arm)
                except KeyError as error:
                    row["problem"] = f"geometry record at step {step} lacks {error}"
                    rows.append(row)
                    continue
                row.update({k: metrics[k] for k in ("S", "S_per_value", "order_flipped", "R", "delta_rho_local")})
                row["class"] = {rule: classify_run_under_rule(metrics, thresholds, rule) for rule in RULES}
            rows.append(row)
        complete = all(row["problem"] is None for row in rows)
        entry = {"per_seed": rows, "all_seeds_reached": complete}
        if complete:
            scores = [row["S"] for row in rows]
            entry["mean_S"] = _mean(scores)
            entry["condition_class"] = {rule: classify_condition_under_rule(
                [row["class"][rule] for row in rows], scores, thresholds["S_min"], rule) for rule in RULES}
        result[condition] = entry
    return result


# ----------------------------------------------------------------------------------------- the whole decision

def select_deciding_months_arm(gap_passes: dict[str, bool]) -> tuple[str | None, list[dict]]:
    """Amendment 1d: april_august decides; if it fails the gap, july_august decides when it passes; if both fail,
    the decision is not automated (Delta-rho_local only, and the user is told before acting)."""
    primary, secondary = MONTHS_ARM_PRIORITY
    if gap_passes[primary]:
        return primary, []
    if gap_passes[secondary]:
        return secondary, [_flag("PRIMARY_ARM_FAILED_GAP_SECONDARY_DECIDES",
                                 f"{primary} fails the gap criterion; {secondary} passes and drives the decision (Amendment 1d).")]
    return None, [_flag("BOTH_MONTH_ARMS_FAILED_GAP",
                        "both month arms fail the gap criterion: Amendment 1d says classification uses Delta-rho_local alone "
                        "(a condition moves if all 3 seeds exceed the largest NC Delta-rho_local) and the user is told before "
                        "acting. The outcome is NOT automated; see conditions[*].delta_rho_local_moves_all_seeds_exceed_controls.")]


def run_gate_decision(runs_root: Path, noise_floor_paths: dict[str, Path] | None = None,
                      expected_runs: list[ExpectedRun] | None = None, grid_path: Path | None = None,
                      provenance: dict | None = None) -> dict:
    """The full pre-registered decision (a JSON-serialisable dict; see write_decision_outputs)."""
    from src.utils.run_provenance import collect_run_provenance

    if expected_runs is None:
        grid = None
        if grid_path is not None:
            import yaml
            grid = yaml.safe_load(Path(grid_path).read_text())
        expected_runs = expected_analysis_runs(grid)
    grid_file = Path(grid_path) if grid_path is not None else REPO_ROOT / "configs" / "gate_run_grid.yaml"
    noise_paths = {**DEFAULT_NOISE_FLOOR_PATHS, **(noise_floor_paths or {})}
    noise_terms, noise_flags = load_noise_floor_terms(noise_paths)
    runs, load_flags = load_analysis_runs(runs_root, expected_runs)

    arms = {arm: analyze_arm(arm, runs, expected_runs, noise_terms[arm]) for arm in ARM_ROLES}
    deciding_arm, decision_flags = select_deciding_months_arm({a: noise_terms[a].passes_gap_criterion for a in MONTHS_ARM_PRIORITY})
    replication = arms[REPLICATION_ARM]
    decision: dict = {
        "frozen_rule": FROZEN_RULE, "proposed_rule_reported_alongside": PROPOSED_RULE,
        "deciding_arm": deciding_arm, "primary_arm": MONTHS_ARM_PRIORITY[0],
        "outcome_by_rule": {}, "rules_agree": None,
        "replication": {"arm": REPLICATION_ARM, "descriptive_only": replication["descriptive_only"],
                        "outcome_by_rule": {}, "agreement_with_deciding_arm_by_rule": {}},
    }
    for rule in RULES:
        rep = replication["outcome_by_rule"][rule]
        decision["replication"]["outcome_by_rule"][rule] = {"outcome": rep["outcome"], "sub_case": rep["sub_case"]}
        if deciding_arm is None:
            decision["outcome_by_rule"][rule] = {"outcome": None, "sub_case": None, "label": "not automated (Amendment 1d)"}
            decision["replication"]["agreement_with_deciding_arm_by_rule"][rule] = None
            continue
        primary = arms[deciding_arm]["outcome_by_rule"][rule]
        decision["outcome_by_rule"][rule] = {k: primary[k] for k in (
            "outcome", "label", "sub_case", "interpretation", "best_lora_rank", "best_lora_class", "recommended_lora_rank")}
        agree = primary["outcome"] == rep["outcome"] and primary["sub_case"] == rep["sub_case"]
        decision["replication"]["agreement_with_deciding_arm_by_rule"][rule] = agree
        decision_flags.append(_flag(
            "REPLICATION_AGREES" if agree else "REPLICATION_DISAGREES",
            f"deciding arm {deciding_arm}: {primary['outcome']}"
            f"{' (' + primary['sub_case'] + ')' if primary['sub_case'] else ''}; replication {REPLICATION_ARM}: "
            f"{rep['outcome']}{' (' + rep['sub_case'] + ')' if rep['sub_case'] else ''}"
            f"{' [replication arm is descriptive only]' if replication['descriptive_only'] else ''}.", rule=rule))
    if deciding_arm is not None:
        frozen, proposed = (decision["outcome_by_rule"][r] for r in RULES)
        decision["primary_rule"] = PRIMARY_RULE
        decision["primary_outcome"] = decision["outcome_by_rule"][PRIMARY_RULE]
        decision["rules_agree"] = (frozen["outcome"], frozen["sub_case"]) == (proposed["outcome"], proposed["sub_case"])
        if not decision["rules_agree"]:
            decision_flags.append(_flag(
                "FROZEN_AND_PROPOSED_RULES_DISAGREE",
                f"{deciding_arm}: frozen Amendment 1c gives {frozen['outcome']}, proposed Amendment 3 gives "
                f"{proposed['outcome']}. Amendment 3 is ADOPTED (2026-11-29) and decides; the frozen rule is reported alongside."))

    flags = noise_flags + load_flags + decision_flags
    for arm_result in arms.values():
        flags.extend(arm_result["flags"])
        for rule in RULES:
            flags.extend(arm_result["outcome_by_rule"][rule]["flags"])

    input_files = [grid_file] + [Path(p) for p in noise_paths.values()] + [
        path for name in sorted(runs) for path in runs[name].files.values()]
    return {
        "preregistration": "docs/preregistration/01_step0_baseline_circles_and_lora_gate.md (B.5, B.6; Amendments 1, 3 "
                           "[ADOPTED 2026-11-29: the deciding rule; 1c reported alongside], 4, 5, 6, 7, 9, 10, 11)",
        "provenance": provenance if provenance is not None else collect_run_provenance(),
        "runs_root": _display_path(Path(runs_root)),
        "analysis_phase": ANALYSIS_PHASE, "num_analysis_runs": len(runs),
        "primary_site": PRIMARY_SITE, "primary_site_label": PRIMARY_SITE_LABEL,
        "validity_bar": VALIDITY_BAR,
        "decision": decision,
        "arms": arms,
        "flags": flags,
        "interpretation_notes": list(INTERPRETATION_NOTES),
        "runs": {name: {"analysis_step": run.analysis_step, "analysis_step_source": run.analysis_step_source,
                        "best_step": run.run_complete.get("best_step"), "final_step": run.run_complete.get("final_step"),
                        "stop_reason": run.run_complete.get("stop_reason"), "condition": run.expected.condition,
                        "seed": run.expected.seed, "concept": run.expected.concept, "swap_arm": run.expected.swap_arm,
                        "learning_rate": run.expected.learning_rate,
                        "matched_treatment_run": run.expected.matched_treatment_run}
                 for name, run in sorted(runs.items())},
        "input_files": [{"path": _display_path(p), "sha256": sha256_of_file(p)} for p in input_files],
    }


# ----------------------------------------------------------------------------------------- report

def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if _is_number(value):
        return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"
    if isinstance(value, (list, tuple)):
        return "(" + ", ".join(_fmt(v, digits) for v in value) + ")"
    return str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines + [""]


def _outcome_text(outcome: dict) -> str:
    if outcome.get("outcome") is None:
        return "not automated"
    sub = f" ({outcome['sub_case']})" if outcome.get("sub_case") else ""
    return f"**{outcome['outcome']}**{sub}"


def render_decision_report(decision_result: dict) -> str:
    d = decision_result
    decision = d["decision"]
    lines = [
        "# GPT-2 LoRA gate: pre-registered decision",
        "",
        f"Pre-registration: {d['preregistration']}.",
        f"Git commit `{d['provenance'].get('git_commit')}`; dirty tracked tree: {_fmt(d['provenance'].get('git_tree_dirty'))}; "
        f"generated {d['provenance'].get('utc_timestamp')}.",
        f"Analysis runs: {d['num_analysis_runs']} `{d['analysis_phase']}`-phase runs from `{d['runs_root']}` "
        "(lr_sweep_v2 and diagnostic runs are not part of the analysis). "
        f"Primary site: {d['primary_site_label']} = `{d['primary_site']}`. "
        "Treatments are analysed at `best_step`, controls at their `final_step` (Amendment 9).",
        "",
        "**Rules.** Amendment 3 (both months must move) was ADOPTED on 2026-11-29 before any main-experiment run "
        "existed and is the PRIMARY, deciding rule. The original Amendment 1c rule is reported alongside.",
        "",
        "## Outcome",
        "",
    ]
    rows = []
    for arm, result in d["arms"].items():
        deciding = "**decides**" if arm == decision["deciding_arm"] else ("replication" if arm == REPLICATION_ARM else "reported")
        rows.append([arm, result["role"], deciding, _fmt(result["gap_criterion"]["passes"]),
                     "DESCRIPTIVE ONLY" if result["descriptive_only"] else "interpretable",
                     _outcome_text(result["outcome_by_rule"][FROZEN_RULE]), _outcome_text(result["outcome_by_rule"][PROPOSED_RULE])])
    lines += _table(["arm", "role", "use", "gap criterion", "S/flip classes", "Amendment 1c (original rule)", "Amendment 3 (ADOPTED, deciding)"], rows)
    if decision["deciding_arm"] is None:
        lines += ["**No automated outcome:** both month arms fail the gap criterion (Amendment 1d). Tell the user before acting.", ""]
    else:
        for rule, title in ((PROPOSED_RULE, "Deciding rule (Amendment 3, adopted)"), (FROZEN_RULE, "Original rule (Amendment 1c, reported alongside)")):
            o = d["arms"][decision["deciding_arm"]]["outcome_by_rule"][rule]
            lines += [f"**{title}, deciding arm {decision['deciding_arm']}: outcome {o['outcome']} ({o['label']})"
                      f"{', ' + o['sub_case'] if o['sub_case'] else ''}.** Pre-registered interpretation: {o['interpretation']}",
                      ""]
        lines += [f"Original (1c) and adopted (3) rules agree on the deciding arm: {_fmt(decision['rules_agree'])}. "
                  f"Replication ({REPLICATION_ARM}) agrees with the deciding arm: "
                  + ", ".join(f"{rule} {_fmt(v)}" for rule, v in decision["replication"]["agreement_with_deciding_arm_by_rule"].items())
                  + ". The replication never overrides the primary.", ""]

    lines += ["## Behavioural validity (test exact match on counterfactual-critical items at the analysis step; bar: 3-seed mean >= 0.90)", ""]
    rows = []
    for arm, result in d["arms"].items():
        for condition, c in result["conditions"].items():
            rows.append([arm, condition, *[_fmt(v) for v in c["validity_per_seed"]], _fmt(c["validity_mean"]),
                         "valid" if c["valid"] else "**not valid** (did not learn the counterfactual behavior)",
                         ", ".join(str(s) for s in c["analysis_steps"])])
    lines += _table(["arm", "condition", "seed 0", "seed 1", "seed 2", "mean", "validity", "analysis steps (best_step)"], rows)

    lines += ["## Thresholds per arm (L7)", ""]
    rows = []
    for arm, result in d["arms"].items():
        t, comp, gap = result["thresholds"], result["thresholds"]["components"], result["gap_criterion"]
        rows.append([arm, _fmt(t["B_S"]), _fmt(t["B_m"]),
                     f"{_fmt(t['S_min'])} = max({_fmt(comp['S_min_floor'], 2)}, {_fmt(comp['S_min_noise_floor_abs_S_percentile_97_5'], 5)})",
                     f"{_fmt(t['R_min'])} = min({_fmt(comp['R_min_cap'], 2)}, {_fmt(comp['R_min_control_min_R'])}, "
                     f"{_fmt(comp['R_min_noise_floor_R_percentile_2_5'])})",
                     _fmt(t["max_control_delta_rho_local"]), f"{_fmt(gap['G_degrees'], 2)} deg (sd {_fmt(gap['bootstrap_sd_degrees'], 4)})",
                     _fmt(gap["passes"])])
    lines += _table(["arm", "B_S (max NC S)", "B_m (max NC per-value S; A3)", "S_min", "R_min = min(cap, NC min R, noise 2.5%)",
                     "max NC delta_rho_local", "baseline gap G", "passes gap"], rows)

    for arm, result in d["arms"].items():
        lines += [f"## Per-run metrics at L7: {arm} ({result['role']}{', DESCRIPTIVE ONLY' if result['descriptive_only'] else ''})", ""]
        rows = []
        for row in result["per_run_L7"]:
            rows.append([row["run_name"], row["condition"], row["seed"], row["analysis_step"], _fmt(row["S"]),
                         _fmt(row["S_per_value"]), _fmt(row["order_flipped"]), _fmt(row["R"]), _fmt(row["delta_rho_local"]),
                         row["class"][FROZEN_RULE], row["class"][PROPOSED_RULE]])
        lines += _table(["run", "condition", "seed", "step", "S", "(S_a, S_b)", "flip", "R", "delta_rho_local",
                         "class 1c", "class A3"], rows)
        lines += [f"Per-condition classes ({arm}):", ""]
        rows = []
        for condition, c in result["conditions"].items():
            rows.append([condition, "valid" if c["valid"] else "not valid", _fmt(c["mean_S"]),
                         ", ".join(c["classes"][FROZEN_RULE]["per_seed"]), f"**{c['classes'][FROZEN_RULE]['condition']}**",
                         ", ".join(c["classes"][PROPOSED_RULE]["per_seed"]), f"**{c['classes'][PROPOSED_RULE]['condition']}**",
                         _fmt(c["delta_rho_local_moves_all_seeds_exceed_controls"])])
        lines += _table(["condition", "validity", "mean S", "seed classes 1c", "condition 1c", "seed classes A3",
                         "condition A3", "delta_rho_local: all seeds > max NC (secondary)"], rows)
        rows = []
        for rule in RULES:
            o = result["outcome_by_rule"][rule]
            rows.append([rule, _outcome_text(o), o["best_lora_rank"] or "none valid", o["best_lora_class"] or "n/a",
                         ", ".join(o["moving_valid_lora_ranks"]) or "none", _fmt(o["half_t_full_mean_S"]),
                         ", ".join(o["lora_ranks_meeting_A_ratio"]) or "none", o["recommended_lora_rank"] or "n/a",
                         f"{o['t_full_class']} (mean S {_fmt(o['t_full_mean_S'])})"])
        lines += _table(["rule", "outcome", "best valid LoRA rank", "its class", "valid LoRA ranks that move",
                         "0.5 x T-full mean S", "moving ranks >= 0.5 x T-full", "recommended rank (A)", "T-full"], rows)

    lines += ["## Secondary (reported, never deciding)", "",
              "### Matched-behaviour comparison: S at the first checkpoint with test critical exact match >= 0.90", ""]
    rows = []
    for arm, result in d["arms"].items():
        for condition, entry in result["secondary"]["matched_behaviour"].items():
            seeds = "; ".join(f"seed {r['seed']}: " + (f"step {r['step']}, S {_fmt(r['S'])}, {r['class'][FROZEN_RULE]}/{r['class'][PROPOSED_RULE]}"
                                                      if r["problem"] is None else r["problem"]) for r in entry["per_seed"])
            classes = (f"{entry['condition_class'][FROZEN_RULE]} / {entry['condition_class'][PROPOSED_RULE]}"
                       if entry["all_seeds_reached"] else "incomplete")
            rows.append([arm, condition, seeds, _fmt(entry.get("mean_S")), classes])
    lines += _table(["arm", "condition", "per seed (class 1c/A3)", "mean S", "condition class 1c / A3"], rows)

    lines += ["### Mean S per condition at all 13 sites (no classes: the noise floor exists only at L7)", ""]
    for arm, result in d["arms"].items():
        sites = result["secondary"]["all_sites"]
        labels = [entry["site_label"] for entry in sites.values()]
        conditions = list(next(iter(sites.values()))["conditions"]) if sites else []
        rows = [["max NC S", *[_fmt(entry["max_control_S"]) for entry in sites.values()]]]
        for condition in conditions:
            rows.append([condition, *[_fmt(entry["conditions"][condition]["mean_S"]) for entry in sites.values()]])
        lines += [f"{arm}:", ""] + _table(["condition", *labels], rows)

    lines += ["### Circle integrity, global change, bystander concept (L7, analysis step)", ""]
    for arm, result in d["arms"].items():
        rows = []
        for row in result["per_run_L7"]:
            b = row["bystander_geometry"]
            bystander_s = "; ".join(f"{k[:-2]} S {_fmt(v)}" for k, v in b.items() if k.endswith("_S"))
            rows.append([row["run_name"], _fmt(row["rho_cyclic_unmoved_values"]), _fmt(row["rho_cyclic_all"]),
                         _fmt(row["pc12_variance"]), _fmt(row["linear_cka_vs_base"]), b["concept"], _fmt(b["rho_cyclic_all"]),
                         _fmt(b["linear_cka_vs_base"]), bystander_s])
        lines += [f"{arm}:", ""] + _table(["run", "rho_cyc unmoved", "rho_cyc all", "PC1+2 var", "CKA vs base",
                                           "bystander", "bystander rho_cyc", "bystander CKA", "bystander swap S"], rows)

    lines += ["### Behaviour secondaries (analysis step)", ""]
    for arm, result in d["arms"].items():
        rows = []
        for row in result["per_run_L7"]:
            b = row["behaviour"]
            rows.append([row["run_name"], _fmt(b["test_critical_exact_match"]), _fmt(b["validation_critical_exact_match"]),
                         _fmt(b["n3_critical_exact_match"]), _fmt(b["novel_direction_words_critical_exact_match"]),
                         _fmt(b["engels_exact_match"]), _fmt(b["real_calendar_test_exact_match"]),
                         _fmt(b["bystander_forced_choice"]), _fmt(b["wikitext2_validation_perplexity"], 1),
                         _fmt(b["validation_critical_answer_loss"])])
        lines += [f"{arm}:", ""] + _table(["run", "test critical", "val critical", "N=3 critical", "novel words critical",
                                           "Engels", "real calendar", "bystander (forced)", "ppl", "val answer loss"], rows)

    lines += ["## Flags", ""]
    lines += [f"- `{f['code']}`{' [' + f['rule'] + ']' if f.get('rule') else ''}{' (' + f['arm'] + ')' if f.get('arm') else ''}: "
              f"{f['message']}" for f in d["flags"]] or ["- none"]
    lines += ["", "## Interpretation choices (where the pre-registration text is not explicit)", ""]
    lines += [f"- {note}" for note in d["interpretation_notes"]]
    lines += ["", f"Inputs: {len(d['input_files'])} files, each with its sha256 in `decision.json`.", ""]
    return "\n".join(lines)


def write_decision_outputs(decision_result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(json_safe(decision_result), indent=2, allow_nan=False) + "\n")
    report_path.write_text(render_decision_report(decision_result))
    return json_path, report_path

