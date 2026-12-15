"""The pre-registered SAE vs BSF decision on the BOARD models (pre-registration 03, sections 3-5, Amendment 2).

Amendment 2 adds the boards deferred at freeze (decision 3): the 15 map-forcing models of pre-registration 07, site
`blocks.0.hook_resid_pre`, every one of their 54 checkpoints, cold-start fits. Everything here is a pure function of
the small result files written by scripts/train_featurizers_on_board_checkpoints.py (run by
scripts/run_board_featurizer_schedule_locally.py) plus pre-registration 07's per-model summary (raw-activation
behaviour, own-topology SELECTED, formation step F_raw). `scripts/decide_sae_vs_bsf_board_outcome.py` is the entry point.

What decides, and what is only reported:
  * B2 check: the sparsity selection must be section 3's rule applied to B1's medians over the 5 seed-0 models
    (tau_FVU 0.10, tau_dead 0.50); the decision refuses otherwise.
  * RQ2, boards (section 5.4): replicates = the behaviourally valid models at the final checkpoint, featurizer seed 0
    (5.1); per model compactness (U90), dimension efficiency (D90) and geometry preservation (own topology SELECTED,
    and own gluing SELECTED for glued boards, on the reconstruction restricted to S90) (5.2); aggregation by a
    two-sided exact sign test over models, ties excluded, alpha = 0.05, INSUFFICIENT below 6 untied models (5.3);
    rows Q, B1, B2, S, E, the first that applies. Statistical capture decides (decision 2); geometric capture is the
    secondary qualifier. Featurizer seeds 1-2 (B4) are reported as variability.
  * RQ4, boards (sections 4.5 / 5.5): per model with F_raw defined and per featurizer, F_feat = pre-registration 02's
    persistent-SELECTED rule on the restricted reconstruction over the 54 checkpoints; lag = F_feat - F_raw in
    checkpoint-grid positions; SAME / LATER / EARLIER / NEVER; "tracks formation" if |lag| <= 1 in a majority of
    those models; SAE vs BSF by a sign test on |lag| (INSUFFICIENT below 6 untied). Descriptive: U90(t) and the
    Spearman correlation over checkpoints of U90_stat(t) with the raw RSA margin(t), per model.
  * Every outcome is also reported without the two pilot-overlap models of pre-registration 07 (flat_grid seed 0,
    torus seed 0), as pre-registration 07's decision at freeze 2 does for its own outcomes (descriptive).
Every result is labelled by representation space (decision 10: `raw_activations`, `sae_batchtopk`, `bsf_vanilla`).
Interpretation choices where the text is not explicit are listed in INTERPRETATION_CHOICES and written into every output.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

from scipy.stats import binomtest, spearmanr

from src.analysis.board_walk_preregistered_decisions import first_persistent_step
from src.analysis.featurizer_manifold_metrics import select_matched_sparsity
from src.analysis.gate_preregistered_decision import json_safe, sha256_of_file

PREREGISTRATION = ("docs/preregistration/03_sae_vs_bsf_concept_manifolds.md (FROZEN, tag prereg-03-frozen; Decisions at "
                   "freeze; Amendment 2: boards on the map-forcing models of pre-registration 07)")
KINDS = ("batchtopk_sae", "vanilla_bsf")
REPRESENTATION_SPACE = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}  # decision 10
RAW_SPACE = "raw_activations"
UNIT_SIZE = {"batchtopk_sae": 1, "vanilla_bsf": 3}
TAU_FVU_BOARDS = 0.10  # section 3 / decision 1
TAU_DEAD_BOARDS = 0.50
ACTIVE_BLOCKS_GRID = (2, 4, 8)
FEATURIZER_SEED, EXTRA_FEATURIZER_SEEDS = 0, (1, 2)
FEATURIZER_STEPS = 2000  # section 2.3 (B1, B3, B4: 2,000 steps each)
NOT_REACHED_UNITS = 65  # section 4.2: "65 if not reached"
METHODS = ("statistical", "geometric")
PRIMARY_METHOD = "statistical"
SIGN_TEST_ALPHA = 0.05  # section 5.3
MINIMUM_UNTIED_MODELS = 6  # sections 5.3 and 5.5
TRACKING_LAG_TOLERANCE = 1  # section 5.5: |lag| <= 1 checkpoint
PILOT_OVERLAP_MODELS = ("flat_grid_seed0", "torus_seed0")  # pre-registration 07, decision at freeze 2
GLUED_TOPOLOGIES = ("cylinder", "mobius", "torus", "klein_bottle")

INTERPRETATION_CHOICES = (
    "U90 is the number of units at which the greedy curve first reaches 90%, or 65 if it is not reached within 64 "
    "units (section 4.2); D90 = U90 x unit size also when not reached (65 for the SAE, 195 for the BSF).",
    "RQ2 replicates (5.1): every behaviourally valid model (pre-registration 07 summary field 'valid') enters the "
    "compactness and D90 sign tests; only those whose raw own topology is SELECTED at the final checkpoint (pre-registration "
    "07 summary q1.selected, i.e. pre-registration 02's analysis) count for 'PRESERVES in at least as many / more "
    "replicates'. Models with raw geometry absent are reported.",
    "PRESERVES for a glued board (5.2) requires own topology SELECTED and own gluing (seam pair) SELECTED on the restricted "
    "reconstruction, literally, even where the raw seam pair is not SELECTED; a restricted test skipped for an empty "
    "support counts as not preserving.",
    "Board aggregation (5.3): a direction 'favours' a featurizer iff the two-sided exact binomial sign test over untied "
    "models has p < 0.05 and that featurizer wins more models; fewer than 6 untied models is INSUFFICIENT and counts as "
    "'TIE/not significant' in the decision table.",
    "Quality failure Q (5.4): the decisive fits of a featurizer are its 15 final-checkpoint fits at the selected l with "
    "featurizer seed 0 (B3, behaviourally valid models); 'median held-out FVU' is over those fits and 'a majority flagged "
    "under-trained' is more than half of them. A plateau check that could not be computed counts as not flagged.",
    "RQ4 (4.5, 5.5): SELECTED on the restricted reconstruction means own topology SELECTED by pre-registration 02 section "
    "4.1 (global RSA), as for the raw formation step; statistical support primary, geometric secondary. F_raw is "
    "pre-registration 07's summary q2.formation_step. A skipped restricted test (empty support) counts as not SELECTED.",
    "Lag is counted in positions of the model's sorted 54-checkpoint grid. NEVER (F_raw defined, F_feat undefined) is "
    "not within 1 checkpoint. In the SAE-vs-BSF sign test on |lag|, NEVER is larger than any finite |lag| and two NEVERs "
    "tie.",
    "The raw RSA margin(t) of the descriptive Spearman correlation is the margin of geometry.raw in the featurizer files "
    "(the same node representations as pre-registration 07's; the point estimate is deterministic).",
    "Featurizer seeds 1-2 (B4) are descriptive: the RQ2 table is recomputed with each of them in place of seed 0 and "
    "reported, never decisive.",
    "Every outcome is also reported without the pre-registration 07 pilot-overlap models (flat_grid seed 0, torus seed 0); "
    "descriptive.",
    "The RQ2 table is also reported over the models whose raw own topology is SELECTED only (compactness and D90 sign "
    "tests over those models); descriptive.",
)


class BoardDecisionInputError(RuntimeError):
    """A required input is missing or inconsistent: the decision refuses rather than deciding on partial data."""


def _flag(code: str, message: str, **context) -> dict:
    return {"code": code, "message": message, **context}


def output_name(step: int, kind: str, level: int, featurizer_seed: int) -> str:
    """The training script's file stem (scripts/train_featurizers_on_board_checkpoints.featurizer_output_name)."""
    return f"step_{int(step):06d}__{REPRESENTATION_SPACE[kind]}__l{int(level)}__fseed{int(featurizer_seed)}"


# ----------------------------------------------------------------------------------------- statistics

def sign_test(wins_a: int, wins_b: int, alpha: float = SIGN_TEST_ALPHA, minimum_untied: int = MINIMUM_UNTIED_MODELS) -> dict:
    """Two-sided exact sign test (ties already excluded). favours: 'a', 'b', None (not significant) or 'INSUFFICIENT'."""
    untied = int(wins_a) + int(wins_b)
    p_value = float(binomtest(int(wins_a), untied, 0.5).pvalue) if untied else None
    if untied < minimum_untied:
        favours = "INSUFFICIENT"
    elif p_value is not None and p_value < alpha:
        favours = "a" if wins_a > wins_b else "b"
    else:
        favours = None
    return {"wins_a": int(wins_a), "wins_b": int(wins_b), "untied": untied, "p_value": p_value, "favours": favours}


def units_to_threshold_or_cap(capture: dict) -> int:
    units = capture.get("units_to_threshold")
    return NOT_REACHED_UNITS if units is None else int(units)


def compare_smaller(bsf: float, sae: float, names: tuple[str, str]) -> str:
    if bsf < sae:
        return names[0]
    if sae < bsf:
        return names[1]
    return "TIE"


def restricted_selected(geometry: dict, method: str, require_gluing: bool) -> bool:
    """Own topology SELECTED (and, if required, own gluing SELECTED) on the reconstruction restricted to S90."""
    entry = geometry.get(f"restricted_to_{method}_support", {})
    if not entry or "skipped" in entry:
        return False
    selected = bool(entry.get("own_topology_selected"))
    if require_gluing:
        selected = selected and bool(entry.get("own_gluing_selected"))
    return selected


# ----------------------------------------------------------------------------------------- RQ2

def board_replicate_comparison(sae_record: dict, bsf_record: dict, method: str, topology: str) -> dict:
    """Section 5.2 for one model: compactness, dimension efficiency, preservation (statistical or geometric support)."""
    glued = topology in GLUED_TOPOLOGIES
    u_sae = units_to_threshold_or_cap(sae_record["manifold_metrics"]["capture"][method])
    u_bsf = units_to_threshold_or_cap(bsf_record["manifold_metrics"]["capture"][method])
    d_sae, d_bsf = u_sae * UNIT_SIZE["batchtopk_sae"], u_bsf * UNIT_SIZE["vanilla_bsf"]
    preserves = {kind: restricted_selected(record["manifold_metrics"]["geometry"], method, glued)
                 for kind, record in (("batchtopk_sae", sae_record), ("vanilla_bsf", bsf_record))}
    return {
        "U90": {"batchtopk_sae": u_sae, "vanilla_bsf": u_bsf}, "D90": {"batchtopk_sae": d_sae, "vanilla_bsf": d_bsf},
        "compactness": compare_smaller(u_bsf, u_sae, ("BSF_FEWER", "SAE_FEWER")),
        "dimension_efficiency": compare_smaller(d_bsf, d_sae, ("BSF_LEANER", "SAE_LEANER")),
        "preserves": preserves,
        "preserves_only_in": ("bsf" if preserves["vanilla_bsf"] and not preserves["batchtopk_sae"] else
                              "sae" if preserves["batchtopk_sae"] and not preserves["vanilla_bsf"] else None),
        "pca_dimensions_to_threshold": sae_record["manifold_metrics"]["capture"].get("pca_dimensions_to_threshold"),
    }


def board_rq2_row(quality_failure: bool, compactness: dict, dimension: dict, preserves_counts: dict) -> str:
    """Section 5.4, the first row that applies ('favours' = significant sign test, see INTERPRETATION_CHOICES)."""
    if quality_failure:
        return "Q"
    bsf_fewer = compactness["favours"] == "BSF_FEWER"
    sae_fewer = compactness["favours"] == "SAE_FEWER"
    d90_favours_sae = dimension["favours"] == "SAE_LEANER"
    bsf_preserves, sae_preserves = preserves_counts["vanilla_bsf"], preserves_counts["batchtopk_sae"]
    if bsf_fewer and not d90_favours_sae and bsf_preserves >= sae_preserves:
        return "B1"
    if bsf_fewer and d90_favours_sae:
        return "B2"
    if sae_fewer or (not bsf_fewer and not sae_fewer and d90_favours_sae and sae_preserves > bsf_preserves):
        return "S"
    return "E"


RQ2_OUTCOME_TEXT = {
    "Q": "quality failure: no RQ2 claim; reconstruction and capture are reported descriptively.",
    "B1": "BSF better: the BSF captures the manifold in fewer units without using more dimensions, and keeps its geometry at least as well.",
    "B2": "BSF groups, SAE leaner: the manifold sits in fewer units but more dimensions; not an efficiency win.",
    "S": "SAE better: dilution is not evident at this width; the SAE is at least as compact.",
    "E": "equivalent: no difference resolvable with these replicates.",
}


def directional_sign_test(replicates: list[dict], key: str, names: tuple[str, str]) -> dict:
    """Sign test over models of one per-model comparison ('BSF_x' vs 'SAE_x'); favours is a name, None or INSUFFICIENT."""
    wins_bsf = sum(r[key] == names[0] for r in replicates)
    wins_sae = sum(r[key] == names[1] for r in replicates)
    test = sign_test(wins_bsf, wins_sae)
    favours = {"a": names[0], "b": names[1]}.get(test["favours"], test["favours"])
    return {"counts": {names[0]: wins_bsf, names[1]: wins_sae, "TIE": sum(r[key] == "TIE" for r in replicates)},
            "untied": test["untied"], "p_value": test["p_value"], "favours": favours}


def board_quality_check(decisive_fits: dict[str, list[dict]]) -> dict:
    per_kind = {}
    for kind, records in decisive_fits.items():
        fvus = [float(r["heldout_reconstruction"]["fvu"]) for r in records]
        flags = [r.get("plateau_check", {}).get("under_trained") for r in records]
        flagged = sum(flag is True for flag in flags)
        median = float(statistics.median(fvus)) if fvus else math.nan
        per_kind[kind] = {"representation_space": REPRESENTATION_SPACE[kind], "num_decisive_fits": len(records),
                          "median_heldout_fvu": median, "median_fvu_exceeds_tau": bool(median > TAU_FVU_BOARDS),
                          "num_under_trained": flagged, "majority_under_trained": flagged > len(records) / 2,
                          "num_plateau_check_missing": sum(flag is None for flag in flags)}
    failed = any(v["median_fvu_exceeds_tau"] or v["majority_under_trained"] for v in per_kind.values())
    return {"tau_fvu": TAU_FVU_BOARDS, "per_kind": per_kind, "quality_failure": failed}


def decide_board_rq2_table(final_records: dict[str, dict[str, dict]], raw: dict[str, dict], method: str, quality: dict,
                           models: list[str]) -> dict:
    """The decision table for one capture method. final_records[model][kind] = the model's final-checkpoint record."""
    replicates = []
    for model in models:
        topology = raw[model]["topology"]
        row = board_replicate_comparison(final_records[model]["batchtopk_sae"], final_records[model]["vanilla_bsf"], method, topology)
        replicates.append({"model": model, "topology": topology, "behaviourally_valid": raw[model]["valid"],
                           "raw_geometry_present": raw[model]["raw_selected"], **row})
    behavioural = [r for r in replicates if r["behaviourally_valid"]]
    with_raw = [r for r in behavioural if r["raw_geometry_present"]]
    preserves_counts = {kind: sum(r["preserves"][kind] for r in with_raw) for kind in KINDS}
    compactness = directional_sign_test(behavioural, "compactness", ("BSF_FEWER", "SAE_FEWER"))
    dimension = directional_sign_test(behavioural, "dimension_efficiency", ("BSF_LEANER", "SAE_LEANER"))
    row = board_rq2_row(quality["quality_failure"], compactness, dimension, preserves_counts)
    return {"method": method, "outcome": row, "interpretation": RQ2_OUTCOME_TEXT[row], "replicates": replicates,
            "num_behaviourally_valid": len(behavioural), "num_with_raw_geometry": len(with_raw),
            "models_without_raw_geometry": [r["model"] for r in behavioural if not r["raw_geometry_present"]],
            "models_not_behaviourally_valid": [r["model"] for r in replicates if not r["behaviourally_valid"]],
            "compactness": compactness, "dimension_efficiency": dimension,
            "preserves_counts_models_with_raw_geometry": preserves_counts,
            "qualifiers": {"preserves_only_in": {r["model"]: r["preserves_only_in"] for r in with_raw if r["preserves_only_in"]}}}


# ----------------------------------------------------------------------------------------- RQ4

def classify_lag(lag: int | None) -> str:
    if lag is None:
        return "NEVER"
    return "SAME" if lag == 0 else "LATER" if lag > 0 else "EARLIER"


def featurizer_formation(steps: list[int], selected_flags: list[bool], raw_formation_step: int | None) -> dict:
    """F_feat (persistent SELECTED), lag in grid positions relative to F_raw, and the section 5.5 class."""
    ordered = sorted(steps)
    f_feat = first_persistent_step(steps, selected_flags)
    if raw_formation_step is None:
        return {"F_feat": f_feat, "F_raw": None, "lag_checkpoints": None, "class": None}
    if raw_formation_step not in ordered:
        raise BoardDecisionInputError(f"F_raw {raw_formation_step} is not a checkpoint of the grid")
    lag = None if f_feat is None else ordered.index(f_feat) - ordered.index(raw_formation_step)
    return {"F_feat": f_feat, "F_raw": int(raw_formation_step), "lag_checkpoints": lag, "class": classify_lag(lag)}


def absolute_lag(entry: dict) -> float:
    return math.inf if entry["lag_checkpoints"] is None else abs(int(entry["lag_checkpoints"]))


def decide_board_rq4(per_model: dict[str, dict], models: list[str], method: str) -> dict:
    """Section 5.5 over the models with F_raw defined. per_model[model][kind][method] = featurizer_formation(...)."""
    with_raw = [m for m in models if per_model[m]["F_raw"] is not None]
    tracking = {}
    for kind in KINDS:
        within = [m for m in with_raw if absolute_lag(per_model[m][kind][method]) <= TRACKING_LAG_TOLERANCE]
        classes = [per_model[m][kind][method]["class"] for m in with_raw]
        tracking[kind] = {"representation_space": REPRESENTATION_SPACE[kind], "models_within_one_checkpoint": within,
                          "num_within": len(within), "of": len(with_raw),
                          "tracks_formation": bool(with_raw) and len(within) > len(with_raw) / 2,
                          "class_counts": {c: classes.count(c) for c in ("SAME", "LATER", "EARLIER", "NEVER")}}
    bsf_closer = [m for m in with_raw if absolute_lag(per_model[m]["vanilla_bsf"][method]) < absolute_lag(per_model[m]["batchtopk_sae"][method])]
    sae_closer = [m for m in with_raw if absolute_lag(per_model[m]["batchtopk_sae"][method]) < absolute_lag(per_model[m]["vanilla_bsf"][method])]
    test = sign_test(len(bsf_closer), len(sae_closer))
    comparison = {"BSF_CLOSER": "BSF_TRACKS_CLOSER", "SAE_CLOSER": "SAE_TRACKS_CLOSER"}
    favours = {"a": "BSF_CLOSER", "b": "SAE_CLOSER"}.get(test["favours"], test["favours"])
    outcome = "INSUFFICIENT" if favours == "INSUFFICIENT" else comparison.get(favours, "NO_SIGNIFICANT_DIFFERENCE")
    return {"method": method, "models_with_raw_formation": with_raw, "tracking": tracking,
            "sae_vs_bsf": {"bsf_closer": bsf_closer, "sae_closer": sae_closer,
                           "ties": [m for m in with_raw if m not in bsf_closer and m not in sae_closer],
                           "p_value": test["p_value"], "untied": test["untied"], "outcome": outcome}}


def spearman_or_none(x: list, y: list) -> float | None:
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3 or len({a for a, _ in pairs}) < 2 or len({b for _, b in pairs}) < 2:
        return None
    return float(spearmanr([a for a, _ in pairs], [b for _, b in pairs]).statistic)


# ----------------------------------------------------------------------------------------- loading inputs

def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise BoardDecisionInputError(f"cannot read {path}: {error}") from None


def _record_problems(record: dict, where: str, *, kind: str, step: int, level: int, seed: int, manifold: bool) -> list[str]:
    problems = []
    required = ["representation_space", "heldout_reconstruction", "plateau_check", "steps_trained", "settings", "checkpoint_step"]
    if manifold:
        required.append("manifold_metrics")
    for key in required:
        if key not in record:
            problems.append(f"{where}: missing {key}")
    if problems:
        return problems
    if record["representation_space"] != REPRESENTATION_SPACE[kind]:
        problems.append(f"{where}: representation_space {record['representation_space']!r} != {REPRESENTATION_SPACE[kind]!r}")
    if int(record["steps_trained"]) != FEATURIZER_STEPS:
        problems.append(f"{where}: steps_trained {record['steps_trained']} != pre-registered {FEATURIZER_STEPS}")
    if record["settings"].get("warm_started"):
        problems.append(f"{where}: warm-started, but Amendment 2 fixes cold starts")
    if int(record["checkpoint_step"]) != int(step):
        problems.append(f"{where}: checkpoint_step {record['checkpoint_step']} != {step}")
    if int(record.get("active_blocks", level)) != int(level) or int(record.get("featurizer_seed", seed)) != int(seed):
        problems.append(f"{where}: active_blocks / featurizer_seed do not match the file name")
    if record.get("untrained_step_0_timing"):
        problems.append(f"{where}: a timing record (--untrained-step-0-only) is not a result")
    if manifold:
        metrics = record["manifold_metrics"]
        for method in METHODS:
            if "units_to_threshold" not in metrics.get("capture", {}).get(method, {}):
                problems.append(f"{where}: missing manifold_metrics.capture.{method}.units_to_threshold")
        for variant in ("raw", "restricted_to_statistical_support", "restricted_to_geometric_support"):
            entry = metrics.get("geometry", {}).get(variant)
            if entry is None:
                problems.append(f"{where}: missing manifold_metrics.geometry.{variant}")
            elif "skipped" not in entry and entry.get("own_topology_selected") is None:
                problems.append(f"{where}: geometry.{variant}.own_topology_selected is null (permutation tests not run)")
    return problems


@dataclass
class BoardDecisionInputs:
    featurizer_root: Path
    selection: dict
    selected_active_blocks: int
    models: list[str]
    sweep_models: list[str]
    raw: dict  # model -> {topology, valid, raw_selected, raw_seam_selected, F_raw, steps}
    sweep_records: dict  # model -> {level: {kind: record}}
    trajectory: dict  # model -> {kind: {step: record}} (featurizer seed 0)
    extra_seeds: dict  # model -> {seed: {kind: record}} (final checkpoint)
    input_files: list


def load_board_decision_inputs(featurizer_root: Path, raw_summary_root: Path, models: list[str], sweep_models: list[str]) -> BoardDecisionInputs:
    """Read and validate every input; raise BoardDecisionInputError listing every problem found."""
    featurizer_root, raw_summary_root = Path(featurizer_root), Path(raw_summary_root)
    problems: list[str] = []
    files: list[Path] = []
    selection_path = featurizer_root / "sparsity_selection.json"
    if not selection_path.is_file():
        raise BoardDecisionInputError(f"{selection_path} is missing")
    selection = _read_json(selection_path)
    files.append(selection_path)
    level = selection.get("selected_active_blocks")
    if level not in ACTIVE_BLOCKS_GRID:
        raise BoardDecisionInputError(f"{selection_path}: selected_active_blocks {level!r} is not in {ACTIVE_BLOCKS_GRID}")
    level = int(level)
    if selection.get("untrained_step_0_timing"):
        problems.append(f"{selection_path}: the selection comes from a timing run, not from B1")
    raw = {}
    for model in models:
        path = raw_summary_root / f"{model}.json"
        if not path.is_file():
            problems.append(f"missing raw summary {path}")
            continue
        summary = _read_json(path)
        files.append(path)
        raw[model] = {"topology": summary["topology"], "valid": bool(summary["valid"]),
                      "raw_selected": bool(summary["q1"]["selected"]), "raw_seam_selected": summary["q1"].get("seam_selected"),
                      "F_raw": summary["q2"]["formation_step"], "steps": sorted(int(s) for s in summary["checkpoint_steps"])}
    sweep_records: dict = {}
    for model in sweep_models:
        if model not in raw:
            continue
        final_step = raw[model]["steps"][-1]
        for sweep_level in ACTIVE_BLOCKS_GRID:
            for kind in KINDS:
                path = featurizer_root / model / "sweep_fits" / f"{output_name(final_step, kind, sweep_level, FEATURIZER_SEED)}.json"
                if not path.is_file():
                    problems.append(f"missing B1 {path.relative_to(featurizer_root)}")
                    continue
                record = _read_json(path)
                files.append(path)
                problems += _record_problems(record, str(path.relative_to(featurizer_root)), kind=kind, step=final_step,
                                             level=sweep_level, seed=FEATURIZER_SEED, manifold=False)
                sweep_records.setdefault(model, {}).setdefault(sweep_level, {})[kind] = record
    trajectory: dict = {}
    extra: dict = {}
    for model in models:
        if model not in raw:
            continue
        steps = raw[model]["steps"]
        for step in steps:
            for kind in KINDS:
                path = featurizer_root / model / "trajectory" / f"{output_name(step, kind, level, FEATURIZER_SEED)}.json"
                if not path.is_file():
                    problems.append(f"missing B3 {path.relative_to(featurizer_root)}")
                    continue
                record = _read_json(path)
                files.append(path)
                problems += _record_problems(record, str(path.relative_to(featurizer_root)), kind=kind, step=step, level=level,
                                             seed=FEATURIZER_SEED, manifold=True)
                trajectory.setdefault(model, {}).setdefault(kind, {})[step] = record
        for seed in EXTRA_FEATURIZER_SEEDS:
            for kind in KINDS:
                path = featurizer_root / model / "trajectory" / f"{output_name(steps[-1], kind, level, seed)}.json"
                if not path.is_file():
                    problems.append(f"missing B4 {path.relative_to(featurizer_root)}")
                    continue
                record = _read_json(path)
                files.append(path)
                problems += _record_problems(record, str(path.relative_to(featurizer_root)), kind=kind, step=steps[-1], level=level,
                                             seed=seed, manifold=True)
                extra.setdefault(model, {}).setdefault(seed, {})[kind] = record
    if not problems:  # B2 must be section 3's rule on B1's medians
        median_by_level = {lvl: {kind: {metric: statistics.median(float(sweep_records[m][lvl][kind]["heldout_reconstruction"][metric])
                                                                  for m in sweep_models)
                                        for metric in ("fvu", "dead_fraction")} for kind in KINDS} for lvl in ACTIVE_BLOCKS_GRID}
        recomputed = select_matched_sparsity(median_by_level, TAU_FVU_BOARDS, TAU_DEAD_BOARDS)
        if recomputed["selected_active_blocks"] != level:
            problems.append(f"sparsity_selection.json selects l = {level} but section 3's rule on the B1 medians gives "
                            f"l = {recomputed['selected_active_blocks']}")
    if problems:
        raise BoardDecisionInputError("Refusing to decide: missing or inconsistent inputs:\n  " + "\n  ".join(problems))
    return BoardDecisionInputs(featurizer_root, selection, level, list(models), list(sweep_models), raw, sweep_records,
                               trajectory, extra, files)


# ----------------------------------------------------------------------------------------- top level

def _rq2_for_models(inputs: BoardDecisionInputs, models: list[str], featurizer_seed: int = FEATURIZER_SEED) -> dict:
    final = {}
    for model in models:
        last = inputs.raw[model]["steps"][-1]
        if featurizer_seed == FEATURIZER_SEED:
            final[model] = {kind: inputs.trajectory[model][kind][last] for kind in KINDS}
        else:
            final[model] = inputs.extra_seeds[model][featurizer_seed]
    decisive = {kind: [final[m][kind] for m in models if inputs.raw[m]["valid"]] for kind in KINDS}
    quality = board_quality_check(decisive)
    tables = {method: decide_board_rq2_table(final, inputs.raw, method, quality, models) for method in METHODS}
    return {"outcome": tables[PRIMARY_METHOD]["outcome"], "interpretation": tables[PRIMARY_METHOD]["interpretation"],
            "secondary_geometric_outcome": tables["geometric"]["outcome"], "quality": quality, "tables": tables,
            "models": list(models), "featurizer_seed": featurizer_seed}


def _formation_per_model(inputs: BoardDecisionInputs) -> dict:
    per_model = {}
    for model in inputs.models:
        steps = inputs.raw[model]["steps"]
        glued = False  # formation uses own topology SELECTED only (pre-registration 02 section 4.3)
        entry = {"topology": inputs.raw[model]["topology"], "F_raw": inputs.raw[model]["F_raw"]}
        for kind in KINDS:
            records = inputs.trajectory[model][kind]
            entry[kind] = {}
            for method in METHODS:
                flags = [restricted_selected(records[s]["manifold_metrics"]["geometry"], method, glued) for s in steps]
                entry[kind][method] = {**featurizer_formation(steps, flags, inputs.raw[model]["F_raw"]),
                                       "representation_space": REPRESENTATION_SPACE[kind]}
        per_model[model] = entry
    return per_model


def _trajectories(inputs: BoardDecisionInputs) -> tuple[dict, list[dict]]:
    """Descriptive per-checkpoint series and the Spearman correlation of U90_stat(t) with the raw margin(t)."""
    out, flags = {}, []
    for model in inputs.models:
        steps = inputs.raw[model]["steps"]
        series = {"steps": steps, "raw_margin": [], RAW_SPACE + "_own_topology_selected": []}
        for step in steps:
            margins = [inputs.trajectory[model][kind][step]["manifold_metrics"]["geometry"]["raw"].get("margin") for kind in KINDS]
            if None not in margins and abs(margins[0] - margins[1]) > 1e-6:
                flags.append(_flag("raw_margin_differs_between_files", f"{model} step {step}: SAE and BSF files disagree on the raw margin"))
            series["raw_margin"].append(margins[0])
            series[RAW_SPACE + "_own_topology_selected"].append(
                inputs.trajectory[model]["batchtopk_sae"][step]["manifold_metrics"]["geometry"]["raw"].get("own_topology_selected"))
        for kind in KINDS:
            records = [inputs.trajectory[model][kind][s] for s in steps]
            space = REPRESENTATION_SPACE[kind]
            series[space] = {
                "heldout_fvu": [float(r["heldout_reconstruction"]["fvu"]) for r in records],
                "dead_fraction": [float(r["heldout_reconstruction"]["dead_fraction"]) for r in records],
                "under_trained": [r["plateau_check"].get("under_trained") for r in records],
                **{f"U90_{m}": [units_to_threshold_or_cap(r["manifold_metrics"]["capture"][m]) for r in records] for m in METHODS},
                **{f"SELECTED_restricted_{m}": [restricted_selected(r["manifold_metrics"]["geometry"], m, False) for r in records] for m in METHODS},
                "device": sorted({str(r.get("device")) for r in records}),
            }
            series[space]["spearman_U90_statistical_vs_raw_margin"] = spearman_or_none(series[space]["U90_statistical"], series["raw_margin"])
        out[model] = series
    return out, flags


def _b4_variability(inputs: BoardDecisionInputs) -> dict:
    out = {}
    for model in inputs.models:
        last = inputs.raw[model]["steps"][-1]
        rows = {}
        for kind in KINDS:
            by_seed = {FEATURIZER_SEED: inputs.trajectory[model][kind][last], **{s: inputs.extra_seeds[model][s][kind] for s in EXTRA_FEATURIZER_SEEDS}}
            rows[REPRESENTATION_SPACE[kind]] = {
                str(seed): {"heldout_fvu": float(r["heldout_reconstruction"]["fvu"]),
                            **{f"U90_{m}": units_to_threshold_or_cap(r["manifold_metrics"]["capture"][m]) for m in METHODS},
                            **{f"preserves_{m}": restricted_selected(r["manifold_metrics"]["geometry"], m,
                                                                     inputs.raw[model]["topology"] in GLUED_TOPOLOGIES) for m in METHODS}}
                for seed, r in by_seed.items()}
        out[model] = rows
    return out


def run_board_sae_vs_bsf_decision(featurizer_root: Path, raw_summary_root: Path, models: list[str], sweep_models: list[str],
                                  provenance: dict | None = None) -> dict:
    inputs = load_board_decision_inputs(featurizer_root, raw_summary_root, models, sweep_models)
    flags: list[dict] = []
    rq2 = _rq2_for_models(inputs, inputs.models)
    without_pilot = [m for m in inputs.models if m not in PILOT_OVERLAP_MODELS]
    rq2_without_pilot = _rq2_for_models(inputs, without_pilot)
    rq2_extra_seeds = {str(seed): _rq2_for_models(inputs, inputs.models, seed) for seed in EXTRA_FEATURIZER_SEEDS}
    with_raw_geometry = [m for m in inputs.models if inputs.raw[m]["valid"] and inputs.raw[m]["raw_selected"]]
    rq2_raw_geometry_only = _rq2_for_models(inputs, with_raw_geometry) if with_raw_geometry else None
    if rq2["secondary_geometric_outcome"] != rq2["outcome"]:
        flags.append(_flag("geometric_capture_differs", f"geometric capture (secondary) gives {rq2['secondary_geometric_outcome']}"))
    for seed, result in rq2_extra_seeds.items():
        if result["outcome"] != rq2["outcome"]:
            flags.append(_flag("featurizer_seed_disagrees", f"with featurizer seed {seed} the RQ2 table gives {result['outcome']} "
                               f"(descriptive; seed 0 decides)"))
    if rq2_without_pilot["outcome"] != rq2["outcome"]:
        flags.append(_flag("pilot_overlap_changes_rq2", f"without the pilot-overlap models RQ2 gives {rq2_without_pilot['outcome']}"))
    for model in inputs.models:
        last = inputs.raw[model]["steps"][-1]
        for kind in KINDS:
            file_raw = inputs.trajectory[model][kind][last]["manifold_metrics"]["geometry"]["raw"].get("own_topology_selected")
            if file_raw is not None and bool(file_raw) != inputs.raw[model]["raw_selected"]:
                flags.append(_flag("raw_selected_differs", f"{model}: pre-registration 07 says raw SELECTED = "
                                   f"{inputs.raw[model]['raw_selected']} but the {REPRESENTATION_SPACE[kind]} file's raw test says "
                                   f"{bool(file_raw)} (different resampling streams); the pre-registration 07 value is used"))
    formation = _formation_per_model(inputs)
    rq4 = {method: decide_board_rq4(formation, inputs.models, method) for method in METHODS}
    rq4_without_pilot = {method: decide_board_rq4(formation, without_pilot, method) for method in METHODS}
    trajectories, trajectory_flags = _trajectories(inputs)
    flags += trajectory_flags
    for model, series in trajectories.items():
        for kind in KINDS:
            devices = series[REPRESENTATION_SPACE[kind]]["device"]
            if len(devices) > 1:
                flags.append(_flag("mixed_devices_within_model", f"{model} {REPRESENTATION_SPACE[kind]}: fits ran on {devices}"))
    all_records = [r for m in inputs.trajectory.values() for k in m.values() for r in k.values()]
    all_records += [r for m in inputs.extra_seeds.values() for s in m.values() for r in s.values()]
    all_records += [r for m in inputs.sweep_records.values() for lvl in m.values() for r in lvl.values()]
    commits = sorted({str(r.get("git_commit")) for r in all_records})
    if len(commits) > 1:
        flags.append(_flag("several_commits", f"the fits come from {len(commits)} commits", commits=commits))
    if any(r.get("git_tree_dirty") for r in all_records):
        flags.append(_flag("dirty_tree", "some fits ran from a dirty tracked tree"))
    under_trained = sorted(f"{r.get('model_name')}:{r.get('checkpoint_step')}:{r.get('representation_space')}:fseed{r.get('featurizer_seed')}"
                           for r in all_records if r.get("plateau_check", {}).get("under_trained") is True)
    if under_trained:
        flags.append(_flag("under_trained_fits", f"{len(under_trained)} fit(s) flagged under-trained (section 4.1)", fits=under_trained))
    sweep = {model: {str(lvl): {REPRESENTATION_SPACE[kind]: {**by_kind[kind]["heldout_reconstruction"],
                                                            "under_trained": by_kind[kind]["plateau_check"].get("under_trained")}
                                for kind in KINDS} for lvl, by_kind in levels.items()}
             for model, levels in inputs.sweep_records.items()}
    return json_safe({
        "preregistration": PREREGISTRATION, "provenance": provenance or {}, "featurizer_root": str(inputs.featurizer_root),
        "interpretation_choices": list(INTERPRETATION_CHOICES),
        "representation_spaces": [RAW_SPACE, "sae_batchtopk", "bsf_vanilla"],
        "models": inputs.models, "sweep_models": inputs.sweep_models, "pilot_overlap_models": list(PILOT_OVERLAP_MODELS),
        "raw_activations": {m: {k: v for k, v in r.items() if k != "steps"} for m, r in inputs.raw.items()},
        "sparsity": {"selection_file": inputs.selection, "selected_active_blocks": inputs.selected_active_blocks,
                     "tau_fvu": TAU_FVU_BOARDS, "tau_dead": TAU_DEAD_BOARDS, "sweep_by_model": sweep},
        "rq2": {"boards": rq2, "boards_without_pilot_overlap_models": rq2_without_pilot,
                "boards_models_with_raw_geometry_only": rq2_raw_geometry_only,
                "boards_featurizer_seed_variability": rq2_extra_seeds, "b4_per_model": _b4_variability(inputs)},
        "rq4": {"boards": {"decided_by": f"{PRIMARY_METHOD} support", "formation_per_model": formation, "by_method": rq4,
                           "without_pilot_overlap_models": rq4_without_pilot, "trajectories": trajectories}},
        "flags": flags,
        "inputs": inputs_digest(inputs.input_files),
    })


def inputs_digest(paths: list[Path]) -> dict:
    """sha256 of every input file, combined into one digest (sorted by path) so ~1,800 files stay one line."""
    per_file = sorted((str(path), sha256_of_file(path)) for path in paths)
    combined = hashlib.sha256("\n".join(f"{path} {digest}" for path, digest in per_file).encode()).hexdigest()
    return {"num_files": len(per_file), "combined_sha256": combined,
            "selection_and_raw_summaries": {path: digest for path, digest in per_file
                                            if path.endswith("sparsity_selection.json") or "/per_model/" in path}}


# ----------------------------------------------------------------------------------------- report

def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows]


def render_board_decision_report(result: dict) -> str:
    rq2 = result["rq2"]["boards"]
    lines = ["# Pre-registration 03 decision: SAE vs BSF on the map-forcing board models (Amendment 2)", "",
             f"Pre-registration: {result['preregistration']}. Representation spaces (decision 10): "
             + ", ".join(f"`{s}`" for s in result["representation_spaces"]) + ".", "",
             f"Commit {result['provenance'].get('git_commit', '?')}, dirty tree: {result['provenance'].get('git_tree_dirty')}. "
             f"Featurizer root: `{result['featurizer_root']}`.", "",
             "## RQ2 (boards): outcome", "",
             f"**{rq2['outcome']}**: {rq2['interpretation']} (statistical capture; geometric capture (secondary): "
             f"{rq2['secondary_geometric_outcome']}; without the pilot-overlap models: "
             f"{result['rq2']['boards_without_pilot_overlap_models']['outcome']}; models with raw geometry only: "
             f"{(result['rq2']['boards_models_with_raw_geometry_only'] or {}).get('outcome')}; featurizer seeds 1 / 2 (descriptive): "
             + " / ".join(v["outcome"] for v in result["rq2"]["boards_featurizer_seed_variability"].values()) + ").", "",
             "### Sparsity sweep (B1, final checkpoint, featurizer seed 0) and selection (B2)", ""]
    sweep_rows = [[model, lvl, space, entry["fvu"], entry["dead_fraction"], entry["under_trained"]]
                  for model, levels in result["sparsity"]["sweep_by_model"].items() for lvl, spaces in levels.items()
                  for space, entry in spaces.items()]
    lines += _table(["model", "l", "space", "held-out FVU", "dead fraction", "under-trained"], sweep_rows)
    selection = result["sparsity"]["selection_file"]
    lines += ["", f"Selected l = {result['sparsity']['selected_active_blocks']} ({selection.get('rule_applied')}; tau_FVU "
              f"{result['sparsity']['tau_fvu']}, tau_dead {result['sparsity']['tau_dead']}).", "", "### Quality (row Q)", ""]
    lines += _table(["space", "decisive fits", "median held-out FVU", "> tau", "under-trained", "majority"],
                    [[e["representation_space"], e["num_decisive_fits"], e["median_heldout_fvu"], e["median_fvu_exceeds_tau"],
                      e["num_under_trained"], e["majority_under_trained"]] for e in rq2["quality"]["per_kind"].values()])
    for method, table in rq2["tables"].items():
        lines += ["", f"### Decision table: {method} capture -> **{table['outcome']}**", ""]
        lines += _table(["model", "valid", "raw SELECTED", "U90 sae_batchtopk", "U90 bsf_vanilla", "D90 sae_batchtopk",
                         "D90 bsf_vanilla", "PCA dims", "compactness", "dimensions", "sae_batchtopk preserves", "bsf_vanilla preserves"],
                        [[r["model"], r["behaviourally_valid"], r["raw_geometry_present"], r["U90"]["batchtopk_sae"],
                          r["U90"]["vanilla_bsf"], r["D90"]["batchtopk_sae"], r["D90"]["vanilla_bsf"], r["pca_dimensions_to_threshold"],
                          r["compactness"], r["dimension_efficiency"], r["preserves"]["batchtopk_sae"], r["preserves"]["vanilla_bsf"]]
                         for r in table["replicates"]])
        lines += ["", f"Compactness sign test: {table['compactness']}. D90 sign test: {table['dimension_efficiency']}. "
                  f"PRESERVES over models with raw geometry: {table['preserves_counts_models_with_raw_geometry']}. "
                  f"Qualifiers: {table['qualifiers']}."]
    lines += ["", "### Featurizer-seed variability (B4; descriptive)", ""]
    b4_rows = [[model, space, seed, e["heldout_fvu"], e["U90_statistical"], e["U90_geometric"], e["preserves_statistical"],
                e["preserves_geometric"]] for model, spaces in result["rq2"]["b4_per_model"].items()
               for space, seeds in spaces.items() for seed, e in seeds.items()]
    lines += _table(["model", "space", "fseed", "held-out FVU", "U90 stat", "U90 geom", "preserves stat", "preserves geom"], b4_rows)
    rq4 = result["rq4"]["boards"]
    lines += ["", "## RQ4 (boards): formation in featurizer space", ""]
    for method, decision in rq4["by_method"].items():
        tracking = "; ".join(f"`{t['representation_space']}` tracks formation: {_fmt(t['tracks_formation'])} "
                             f"({t['num_within']}/{t['of']} within 1 checkpoint; {t['class_counts']})" for t in decision["tracking"].values())
        comparison = decision["sae_vs_bsf"]
        lines += [f"**{method} support{' (decides)' if method == PRIMARY_METHOD else ' (secondary)'}**: {tracking}. SAE vs BSF on "
                  f"|lag|: **{comparison['outcome']}** (BSF closer {comparison['bsf_closer']}, SAE closer {comparison['sae_closer']}, "
                  f"p = {_fmt(comparison['p_value'])}).", ""]
    lines += _table(["model", "F_raw", "space", "F_feat stat", "lag stat", "class stat", "F_feat geom", "lag geom", "class geom"],
                    [[model, entry["F_raw"], REPRESENTATION_SPACE[kind], entry[kind]["statistical"]["F_feat"],
                      entry[kind]["statistical"]["lag_checkpoints"], entry[kind]["statistical"]["class"],
                      entry[kind]["geometric"]["F_feat"], entry[kind]["geometric"]["lag_checkpoints"], entry[kind]["geometric"]["class"]]
                     for model, entry in rq4["formation_per_model"].items() for kind in KINDS])
    lines += ["", "Without the pilot-overlap models: " + "; ".join(
        f"{method}: {d['sae_vs_bsf']['outcome']}, tracks " + ", ".join(f"{t['representation_space']} {_fmt(t['tracks_formation'])}"
                                                                     for t in d["tracking"].values())
        for method, d in rq4["without_pilot_overlap_models"].items()) + ".", "", "### Trajectories (descriptive)", ""]
    for model, series in rq4["trajectories"].items():
        for space in ("sae_batchtopk", "bsf_vanilla"):
            s = series[space]
            lines += [f"- {model} `{space}`: Spearman(U90_stat(t), raw margin(t)) = {_fmt(s['spearman_U90_statistical_vs_raw_margin'])}; "
                      f"U90_stat(t) = {s['U90_statistical']}; SELECTED restricted stat(t) = "
                      f"{''.join('1' if f else '0' for f in s['SELECTED_restricted_statistical'])}; device {s['device']}"]
    lines += ["", "## Flags", ""] + ([f"- **{f['code']}**: {f['message']}" for f in result["flags"]] or ["- none"])
    lines += ["", "## Interpretation choices (literal readings; flagged)", ""] + [f"{i}. {c}" for i, c in enumerate(result["interpretation_choices"], 1)]
    return "\n".join(lines) + "\n"


def write_board_decision_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(result, indent=2))
    report_path.write_text(render_board_decision_report(result))
    return json_path, report_path


def board_decision_summary(result: dict) -> dict:
    """The few lines the GPT-2 decision (src/analysis/sae_vs_bsf_preregistered_decision.py) embeds for the boards."""
    rq2, rq4 = result["rq2"]["boards"], result["rq4"]["boards"]["by_method"][PRIMARY_METHOD]
    return {"status": "decided (Amendment 2: map-forcing models of pre-registration 07)",
            "rq2_outcome": rq2["outcome"], "rq2_secondary_geometric_outcome": rq2["secondary_geometric_outcome"],
            "selected_active_blocks": result["sparsity"]["selected_active_blocks"],
            "rq4_tracks_formation": {t["representation_space"]: t["tracks_formation"] for t in rq4["tracking"].values()},
            "rq4_sae_vs_bsf": rq4["sae_vs_bsf"]["outcome"]}
