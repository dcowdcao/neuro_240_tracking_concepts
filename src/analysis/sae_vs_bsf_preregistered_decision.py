"""The pre-registered decision for SAE vs BSF (pre-registration 03, sections 4-5, "Decisions at freeze", Amendment 1).

Everything here is a pure function of the small result files of the GPT-2 run (fits/*.json, manifold_metrics/*.json,
sparsity_selection.json under one metrics root, as written by scripts/train_featurizers_on_gpt2.py), the gate's
decision record (raw-activation classes and thresholds, pre-registration 01) and, optionally, the gate runs'
per-checkpoint raw geometry and the featurizer-space restricted reconstructions needed for the section 4.5 swap
metrics. `scripts/decide_sae_vs_bsf_outcome.py` is the command-line entry point.

What decides, and what is only reported:
  * RQ2, GPT-2 setting (section 5.4), decided by the MONTH circle with STATISTICAL capture: replicates = featurizer
    seeds 0-2 at the selected l (section 5.1); per replicate compactness (U90), dimension efficiency (D90) and
    geometry preservation (circle present on the reconstruction restricted to S90) (5.2); aggregation ALL / MAJORITY
    (5.3); the decision table Q, B1, B2, S, E, first row that applies (5.4). The day circle is the replication;
    geometric capture is the secondary qualifier; both are computed with the same table and reported.
  * RQ2 / RQ4, boards: deferred at freeze (decision 3) and added by Amendment 2 (map-forcing models of pre-registration
    07). They are decided by src/analysis/sae_vs_bsf_board_preregistered_decision.py; this report embeds that decision's
    outcomes when it is given (``board_decision``), and otherwise reports the boards as not run.
  * RQ4, GPT-2 (section 5.5 with decisions 6-8): per G5 chain, featurizer and checkpoint, the trajectory metrics of
    section 4.5, with noise bands from the four real-calendar control chains (decision 7) and the base-model null
    chain (decision 8). The TRACKS / PARTIALLY TRACKS / MISSES rule applies "only if some condition moved" and
    compares classes over 3 seeds; see INTERPRETATION_CHOICES for how decisions 6-8 interact with it.
  * The pretrained gpt2-small-res-jb reference (decision 9): descriptive only.
Every result is labelled by representation space (decision 10). Interpretation choices where the text is not explicit
are listed in INTERPRETATION_CHOICES and written into every output.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.analysis.gate_preregistered_decision import json_safe, sha256_of_file
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS
from src.featurizers.modal_launch_plan import (
    ACTIVE_BLOCKS_GRID,
    BASE_TRAIN_TOKENS,
    BATCH_SIZE,
    CHECKPOINT_TRAIN_TOKENS,
    EXTRA_FEATURIZER_SEEDS,
    KINDS,
    TRAJECTORY_FEATURIZER_SEED,
    base_fit_label,
    job_fit_labels,
    preregistered_jobs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PREREGISTRATION = "docs/preregistration/03_sae_vs_bsf_concept_manifolds.md (FROZEN, tag prereg-03-frozen; Decisions at freeze; Amendment 1)"

# ----------------------------------------------------------------------------------------- pre-registered constants
TAU_FVU_GPT2 = 0.20  # section 3 / decision 1
TAU_DEAD_GPT2 = 0.10
MAX_UNITS = 64  # section 4.2: up to 64 units
NOT_REACHED_UNITS = 65  # "65 if not reached"
SEEDS = (TRAJECTORY_FEATURIZER_SEED, *EXTRA_FEATURIZER_SEEDS)
CONCEPTS = ("months", "days_of_week")
DECIDING_CONCEPT = "months"  # section 5.4: "Months decide for GPT-2; days are a replication"
METHODS = ("statistical", "geometric")  # decision 2: statistical primary, geometric secondary
PRIMARY_METHOD = "statistical"
UNIT_SIZE = {"batchtopk_sae": 1, "vanilla_bsf": 3}
REPRESENTATION_SPACE = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}  # decision 10
RAW_SPACE = "raw_activations"
PRETRAINED_REFERENCE_LABEL = "sae_pretrained_jb"  # decision 9
PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7
GATE_PRIMARY_RULE = "amendment3"  # adopted rule of pre-registration 01 (deciding)
GATE_FROZEN_RULE = "amendment1c"
MOVING_CLASSES = ("SWAP", "PARTIAL")
GATE_RUN_ARM = {  # decision 6 / 7: arm whose swapped pair is scored for each chain's gate run
    "seeds__T-lora4__april_august__seed0": "april_august", "seeds__T-lora16__april_august__seed0": "april_august",
    "seeds__T-lora64__april_august__seed0": "april_august", "seeds__T-full__april_august__seed0": "april_august",
    "seeds__T-lora16__tuesday_friday__seed0": "tuesday_friday",
    "seeds__NC-true-full__months__seed0": "april_august", "seeds__NC-true-lora64__months__seed0": "april_august",
    "seeds__NC-true-full__days_of_week__seed0": "tuesday_friday",
    "seeds__NC-true-lora64__days_of_week__seed0": "tuesday_friday",
}
ARM_CONCEPT = {"april_august": "months", "july_august": "months", "tuesday_friday": "days_of_week"}
DEFAULT_ARM_OF_CONCEPT = {"months": "april_august", "days_of_week": "tuesday_friday"}  # primary arm of each concept
SWAP_GEOMETRY_DIR = "featurizer_space_geometry"  # optional input: <label>.npz with <concept>__<method> [P, T, d]

INTERPRETATION_CHOICES = (
    "U90 is the number of units at which the greedy curve first reaches 90%, or 65 if it is not reached within 64 "
    "units (section 4.2); D90 = U90 x unit size also when not reached (65 for the SAE, 195 for the BSF).",
    "GPT-2 aggregation (5.3): 'compactness favours X' (rows B1, B2, S) means the direction holds in ALL 3 seeds; "
    "'compactness TIE/not significant' (row S) means no direction holds in all 3 seeds; 'D90 favours the SAE' means "
    "SAE_LEANER in all 3 seeds, and 'D90 does not favour the SAE' its negation. Directions holding in exactly 2 of 3 "
    "seeds are reported as MAJORITY-only qualifiers.",
    "'PRESERVES in at least as many / more replicates' counts only VALID replicates, i.e. seeds whose raw geometry is "
    "present (section 5.1: replicates whose raw geometry is absent 'cannot support preserves geometry'); invalid "
    "replicates are reported.",
    "Raw geometry presence is read from geometry.raw.circle_present of the metrics files. SAE and BSF of one seed were "
    "measured on the same raw activations; if their raw verdicts differ the replicate counts as valid only if both say "
    "present, and a flag is raised.",
    "A restricted reconstruction that was skipped because the support is empty counts as NOT preserving.",
    "Quality failure Q: the decisive fits of a featurizer are its 3 base-model fits at the selected l (G1 seed 0, G3 "
    "seeds 1-2); 'median held-out FVU' is over those 3; 'a majority flagged under-trained' is >= 2 of 3. A plateau "
    "check that could not be computed (under_trained null) counts as not flagged and is reported.",
    "The decision table is applied separately to months (deciding) and days (replication), and to statistical "
    "(primary) and geometric (secondary) capture; only months + statistical gives the RQ2 outcome for GPT-2.",
    "RQ4 GPT-2 (5.5) applies 'only if some condition moved'. A gate condition moved iff its condition-level class under "
    "the adopted Amendment 3 rule of pre-registration 01 is SWAP or PARTIAL (read from the gate decision record). If no "
    "condition with a G5 chain moved, the rule does not apply and every RQ4 GPT-2 result is descriptive (as for gate "
    "outcome D in 5.5).",
    "TRACKS / PARTIALLY TRACKS / MISSES compare classes in 3 seeds; decision 6 fits seed 0 only, so these labels are "
    "never assigned. The seed-0 featurizer-space class at best_step is reported next to the raw seed-0 class.",
    "Noise bands (decision 7): per featurizer, concept and metric, [min, max] over all links of the four control chains "
    "(pooled); the same-concept control band (the two control chains of the chain's concept) and the null-chain band "
    "(decision 8, 7 links) are reported alongside. Boolean metrics: the set of values seen. A G5 value is 'outside' a "
    "band if it is below its min or above its max (not in the set).",
    "Featurizer-space swap metrics (4.5): base plane = C3 probe plane (Amendment 1f alpha) of the G1 seed-0 fit's "
    "restricted reconstruction at the base model; base angles and centroids are that reconstruction's; checkpoint "
    "centroids are each link's own restricted reconstruction. Statistical support primary, geometric secondary.",
    "B_feat (4.5) = the largest per-month fraction max(S_a, S_b) of the arm's swapped pair over the 7 null-chain "
    "links. The featurizer-space Amendment 3 class uses B_m -> max(B_m, B_feat) with the gate's S_min and R_min; the "
    "Amendment 1c class, reported alongside, keeps the gate's B_S (only B_m is named as replaced).",
    "Support stability: Jaccard of S90 at the checkpoint (the units up to the 90% crossing; all selected units if never "
    "crossed) with S90 of the G1 seed-0 base fit of the same kind at the selected l, for the same concept and method.",
    "RQ4 'at best_step' = the last link of each chain (G5: best_step; controls: final step = the matched treatment's "
    "best_step; null chain: link 7).",
    "The pretrained gpt2-small-res-jb reference (decision 9) is descriptive only: no row of the decision table uses it.",
    "Representation-space labels (decision 10) are read from each file's representation_space field when present, "
    "else derived from the featurizer kind (batchtopk_sae -> sae_batchtopk, vanilla_bsf -> bsf_vanilla).",
)


class SaeVsBsfDecisionInputError(RuntimeError):
    """A required input is missing or incomplete: the decision refuses rather than deciding on partial data."""


def _flag(code: str, message: str, **context) -> dict:
    return {"code": code, "message": message, **context}


# ----------------------------------------------------------------------------------------- per-replicate comparisons

def units_to_threshold_or_cap(capture: dict) -> int:
    """U90 of one capture method, 65 if the threshold was not reached within 64 units."""
    units = capture.get("units_to_threshold")
    return NOT_REACHED_UNITS if units is None else int(units)


def support_at_threshold(capture: dict) -> list[int]:
    selected = [int(u) for u in capture["selected_units"]]
    count = capture.get("units_to_threshold")
    return selected[: int(count)] if count is not None else selected


def compare_units(bsf: float, sae: float, fewer: tuple[str, str]) -> str:
    """'BSF_<x>' if the BSF value is smaller, 'SAE_<x>' if the SAE value is, else 'TIE'."""
    if bsf < sae:
        return fewer[0]
    if sae < bsf:
        return fewer[1]
    return "TIE"


def preserves_geometry(geometry: dict, method: str) -> bool:
    """PRESERVES = the reconstruction restricted to the method's S90 passes the circle test (C1, C2 and C3)."""
    restricted = geometry.get(f"restricted_to_{method}_support", {})
    return bool(restricted.get("circle_present")) if "skipped" not in restricted else False


def replicate_comparison(sae_concept: dict, bsf_concept: dict, method: str) -> dict:
    """Section 5.2 for one seed and concept: compactness, dimension efficiency, preservation, validity."""
    u_sae, u_bsf = (units_to_threshold_or_cap(m["capture"][method]) for m in (sae_concept, bsf_concept))
    d_sae, d_bsf = u_sae * UNIT_SIZE["batchtopk_sae"], u_bsf * UNIT_SIZE["vanilla_bsf"]
    raw_sae = bool(sae_concept["geometry"]["raw"].get("circle_present"))
    raw_bsf = bool(bsf_concept["geometry"]["raw"].get("circle_present"))
    preserves = {"batchtopk_sae": preserves_geometry(sae_concept["geometry"], method),
                 "vanilla_bsf": preserves_geometry(bsf_concept["geometry"], method)}
    return {
        "U90": {"batchtopk_sae": u_sae, "vanilla_bsf": u_bsf}, "D90": {"batchtopk_sae": d_sae, "vanilla_bsf": d_bsf},
        "compactness": compare_units(u_bsf, u_sae, ("BSF_FEWER", "SAE_FEWER")),
        "dimension_efficiency": compare_units(d_bsf, d_sae, ("BSF_LEANER", "SAE_LEANER")),
        "preserves": preserves,
        "raw_geometry_present": raw_sae and raw_bsf, "raw_verdicts_agree": raw_sae == raw_bsf,
        "preserves_only_in": ("bsf" if preserves["vanilla_bsf"] and not preserves["batchtopk_sae"] else
                              "sae" if preserves["batchtopk_sae"] and not preserves["vanilla_bsf"] else None),
    }


def aggregate_directions(replicates: list[dict], key: str, directions: tuple[str, ...]) -> dict:
    """Section 5.3 (GPT-2): per direction, the number of seeds and ALL (all seeds) / MAJORITY (a strict majority)."""
    counts = {direction: sum(r[key] == direction for r in replicates) for direction in directions}
    total = len(replicates)
    return {direction: {"seeds": count, "of": total,
                        "level": "ALL" if count == total else "MAJORITY" if count > total / 2 else None}
            for direction, count in counts.items()}


def rq2_decision_row(quality_failure: bool, compactness: dict, dimension: dict, preserves_counts: dict) -> str:
    """Section 5.4, the first row that applies (GPT-2: 'favours' = ALL seeds; see INTERPRETATION_CHOICES)."""
    if quality_failure:
        return "Q"
    bsf_fewer = compactness["BSF_FEWER"]["level"] == "ALL"
    sae_fewer = compactness["SAE_FEWER"]["level"] == "ALL"
    d90_favours_sae = dimension["SAE_LEANER"]["level"] == "ALL"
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


def quality_check(fit_records: dict[str, list[dict]]) -> dict:
    """Q's two conditions per featurizer kind, from its decisive fits' held-out reconstruction and plateau checks."""
    per_kind = {}
    for kind, records in fit_records.items():
        fvus = [float(r["heldout_reconstruction"]["fvu"]) for r in records]
        flags = [r.get("plateau_check", {}).get("under_trained") for r in records]
        flagged = sum(flag is True for flag in flags)
        per_kind[kind] = {"heldout_fvu_per_seed": fvus, "median_heldout_fvu": float(statistics.median(fvus)),
                          "median_fvu_exceeds_tau": float(statistics.median(fvus)) > TAU_FVU_GPT2,
                          "under_trained_per_seed": flags, "num_under_trained": flagged,
                          "majority_under_trained": flagged > len(records) / 2,
                          "num_plateau_check_missing": sum(flag is None for flag in flags)}
    failed = any(v["median_fvu_exceeds_tau"] or v["majority_under_trained"] for v in per_kind.values())
    return {"tau_fvu": TAU_FVU_GPT2, "per_kind": per_kind, "quality_failure": failed}


def decide_rq2_table(per_seed_metrics: dict[int, dict[str, dict]], concept: str, method: str, quality: dict) -> dict:
    """The decision table for one concept and capture method. per_seed_metrics[seed][kind] = metrics file payload."""
    replicates = []
    for seed in sorted(per_seed_metrics):
        row = replicate_comparison(per_seed_metrics[seed]["batchtopk_sae"][concept],
                                   per_seed_metrics[seed]["vanilla_bsf"][concept], method)
        replicates.append({"seed": seed, **row})
    valid = [r for r in replicates if r["raw_geometry_present"]]
    preserves_counts = {kind: sum(r["preserves"][kind] for r in valid) for kind in KINDS}
    compactness = aggregate_directions(replicates, "compactness", ("BSF_FEWER", "SAE_FEWER", "TIE"))
    dimension = aggregate_directions(replicates, "dimension_efficiency", ("BSF_LEANER", "SAE_LEANER", "TIE"))
    row = rq2_decision_row(quality["quality_failure"], compactness, dimension, preserves_counts)
    majority_only = [f"{key}:{direction}" for key, aggregate in (("compactness", compactness), ("dimension_efficiency", dimension))
                     for direction, entry in aggregate.items() if entry["level"] == "MAJORITY" and direction != "TIE"]
    return {"concept": concept, "method": method, "outcome": row, "interpretation": RQ2_OUTCOME_TEXT[row],
            "replicates": replicates, "num_valid_replicates": len(valid), "invalid_replicate_seeds": [r["seed"] for r in replicates if not r["raw_geometry_present"]],
            "compactness": compactness, "dimension_efficiency": dimension, "preserves_counts_valid_replicates": preserves_counts,
            "qualifiers": {"majority_only_patterns": majority_only,
                           "preserves_only_in": {r["seed"]: r["preserves_only_in"] for r in replicates if r["preserves_only_in"]}}}


# ----------------------------------------------------------------------------------------- featurizer-space swap (4.5)

@dataclass
class FeaturizerSpaceBasePlane:
    """The fixed plane of section 4.5 from the base model's restricted reconstruction [P, T, d]."""
    alpha: float
    basis: np.ndarray  # [d, r] span basis of the centred base reconstruction
    flat_mean: np.ndarray  # [d]
    weights: np.ndarray  # [r, 2]
    target_mean: np.ndarray
    feature_mean: np.ndarray
    base_angles_degrees: np.ndarray  # [P]
    base_centroids: np.ndarray  # [P, d]

    def angles_degrees(self, centroids: np.ndarray) -> np.ndarray:
        from src.analysis.circular_geometry_metrics import project_to_circle_plane_angles_degrees

        coordinates = (np.asarray(centroids, dtype=np.float64) - self.flat_mean) @ self.basis
        return project_to_circle_plane_angles_degrees(coordinates, self.weights, self.target_mean, self.feature_mean)


def build_featurizer_space_base_plane(base_restricted_by_value: np.ndarray) -> FeaturizerSpaceBasePlane:
    """C3 probe plane (alpha by the Amendment 1f rule) fitted in exact span coordinates of the base reconstruction
    (the ridge solution lies in that span, so angles equal those of the full-dimensional fit)."""
    from src.analysis.circular_geometry_metrics import fit_circular_probe_on_all_values
    from src.analysis.featurizer_manifold_metrics import amendment_1f_ridge_alpha, coordinates_in_centered_span

    values = np.asarray(base_restricted_by_value, dtype=np.float64)
    coordinates, basis = coordinates_in_centered_span(values)
    alpha = amendment_1f_ridge_alpha(values)
    weights, target_mean, feature_mean = fit_circular_probe_on_all_values(coordinates, alpha)
    flat_mean = values.reshape(-1, values.shape[-1]).mean(axis=0)
    plane = FeaturizerSpaceBasePlane(alpha, basis, flat_mean, weights, target_mean, feature_mean,
                                     np.zeros(values.shape[0]), values.mean(axis=1))
    plane.base_angles_degrees = plane.angles_degrees(plane.base_centroids)
    return plane


def featurizer_space_swap_metrics(plane: FeaturizerSpaceBasePlane, checkpoint_restricted_by_value: np.ndarray,
                                  swapped_pair: tuple[int, int]) -> dict:
    """S, (S_a, S_b), order flip and R of one checkpoint in the fixed base plane (the gate's functions, B.5 + 1c + 3)."""
    from src.analysis.circular_geometry_metrics import (
        swap_fraction_per_month,
        swap_score,
        swapped_pair_centroid_distance_ratio,
        swapped_pair_order_flipped,
    )

    centroids = np.asarray(checkpoint_restricted_by_value, dtype=np.float64).mean(axis=1)
    angles = plane.angles_degrees(centroids)
    return {"S": swap_score(plane.base_angles_degrees, angles, swapped_pair),
            "S_per_value": list(swap_fraction_per_month(plane.base_angles_degrees, angles, swapped_pair)),
            "order_flipped": swapped_pair_order_flipped(plane.base_angles_degrees, angles, swapped_pair),
            "R": swapped_pair_centroid_distance_ratio(plane.base_centroids, centroids, swapped_pair),
            "angles_degrees": [float(a) for a in angles]}


def geometry_support_is_empty(arrays: dict, concept: str, method: str) -> bool:
    """The producer marks a capture support with no unit (whose restricted test the metrics skipped)."""
    marker = arrays.get(f"empty_support__{concept}__{method}")
    return bool(marker) if marker is not None else False


def featurizer_space_classes(metrics: dict, gate_thresholds: dict, b_feat: float) -> dict:
    """Section 4.5: the gate's classes with B_m replaced by max(B_m, B_feat) (Amendment 3); 1c keeps B_S."""
    from src.analysis.circular_geometry_metrics import (
        SwapClassificationThresholds,
        classify_swap_run,
        classify_swap_run_requiring_both_months,
    )

    b_m = max(float(gate_thresholds["B_m"]), float(b_feat))
    amendment3 = classify_swap_run_requiring_both_months(tuple(metrics["S_per_value"]), metrics["order_flipped"], metrics["R"],
                                                         b_m, float(gate_thresholds["S_min"]), float(gate_thresholds["R_min"]))
    amendment1c = classify_swap_run(metrics["S"], metrics["order_flipped"], metrics["R"], SwapClassificationThresholds(
        float(gate_thresholds["B_S"]), float(gate_thresholds["S_min"]), float(gate_thresholds["R_min"])))
    return {GATE_PRIMARY_RULE: amendment3, GATE_FROZEN_RULE: amendment1c, "B_m_featurizer": b_m}


# ----------------------------------------------------------------------------------------- trajectories (RQ4, 4.5)

def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _max_angle(alignment: dict, plane: str, method: str):
    entry = alignment.get(f"{plane}__{method}_support", {}).get("matched_dimensions")
    return None if entry is None else float(entry["max_angle_degrees"])


def trajectory_point(fit_record: dict, metrics: dict, base_metrics: dict, concept: str) -> dict:
    """Section 4.5 GPT-2 metrics of one link (one featurizer, one concept)."""
    payload = metrics[concept]
    point = {"heldout_fvu": float(fit_record["heldout_reconstruction"]["fvu"]),
             "dead_fraction": float(fit_record["heldout_reconstruction"]["dead_fraction"]),
             "under_trained": fit_record.get("plateau_check", {}).get("under_trained")}
    unit_size = int(payload["capture"]["statistical"]["unit_size"])
    for method in METHODS:
        capture = payload["capture"][method]
        units = units_to_threshold_or_cap(capture)
        point[f"U90_{method}"] = units
        point[f"D90_{method}"] = units * unit_size
        point[f"circle_present_restricted_{method}"] = preserves_geometry(payload["geometry"], method)
        point[f"support_stability_{method}"] = jaccard(support_at_threshold(capture),
                                                      support_at_threshold(base_metrics[concept]["capture"][method]))
        for plane in ("probe_plane", "encoding_plane"):
            point[f"theta_max_{plane}_{method}"] = _max_angle(payload["plane_alignment"], plane, method)
    point["circle_present_raw"] = bool(payload["geometry"]["raw"].get("circle_present"))
    point["circle_present_full_reconstruction"] = bool(payload["geometry"]["full_reconstruction"].get("circle_present"))
    return point


TRAJECTORY_NUMERIC_KEYS = ("heldout_fvu", "dead_fraction", "U90_statistical", "D90_statistical", "U90_geometric",
                           "D90_geometric", "support_stability_statistical", "support_stability_geometric",
                           "theta_max_probe_plane_statistical", "theta_max_encoding_plane_statistical",
                           "theta_max_probe_plane_geometric", "theta_max_encoding_plane_geometric",
                           "S_feat_statistical", "S_feat_geometric", "max_per_month_fraction_statistical",
                           "max_per_month_fraction_geometric")
TRAJECTORY_BOOLEAN_KEYS = ("circle_present_restricted_statistical", "circle_present_restricted_geometric",
                           "circle_present_full_reconstruction", "circle_present_raw")


def noise_band(points: list[dict], key: str) -> dict | None:
    values = [p[key] for p in points if p.get(key) is not None]
    if not values:
        return None
    if key in TRAJECTORY_BOOLEAN_KEYS:
        return {"values_seen": sorted({bool(v) for v in values}), "num_links": len(values)}
    return {"min": float(min(values)), "max": float(max(values)), "num_links": len(values)}


def outside_band(value, band: dict | None):
    if value is None or band is None:
        return None
    if "values_seen" in band:
        return bool(value) not in band["values_seen"]
    return bool(value < band["min"] or value > band["max"])


# ----------------------------------------------------------------------------------------- loading inputs

def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise SaeVsBsfDecisionInputError(f"cannot read {path}: {error}") from None


def _require_keys(payload: dict, keys: list[str], where: str, problems: list[str]) -> None:
    for dotted in keys:
        node = payload
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                problems.append(f"{where}: missing {dotted}")
                break
            node = node[part]


def _fit_problems(record: dict, label: str, expected_steps: int, warm_started: bool) -> list[str]:
    problems: list[str] = []
    _require_keys(record, ["spec.kind", "spec.unit_size", "steps_trained", "heldout_reconstruction.fvu",
                           "heldout_reconstruction.dead_fraction", "plateau_check", "settings.warm_started"], f"fits/{label}.json", problems)
    if problems:
        return problems
    if int(record["steps_trained"]) != expected_steps:
        problems.append(f"fits/{label}.json: steps_trained {record['steps_trained']} != pre-registered {expected_steps}")
    if bool(record["settings"]["warm_started"]) != warm_started:
        problems.append(f"fits/{label}.json: warm_started {record['settings']['warm_started']} != {warm_started}")
    if record.get("label", label) != label:
        problems.append(f"fits/{label}.json: label {record.get('label')!r} differs from its file name")
    return problems


def _metric_problems(record: dict, label: str) -> list[str]:
    problems: list[str] = []
    for concept in CONCEPTS:
        _require_keys(record, [f"{concept}.capture.statistical.units_to_threshold", f"{concept}.capture.geometric.units_to_threshold",
                               f"{concept}.capture.statistical.selected_units", f"{concept}.capture.geometric.selected_units",
                               f"{concept}.capture.statistical.unit_size", f"{concept}.capture.pca_dimensions_to_threshold",
                               f"{concept}.geometry.raw.circle_present", f"{concept}.geometry.full_reconstruction",
                               f"{concept}.geometry.restricted_to_statistical_support",
                               f"{concept}.geometry.restricted_to_geometric_support", f"{concept}.plane_alignment"],
                      f"manifold_metrics/{label}.json", problems)
        geometry = record.get(concept, {}).get("geometry", {})
        for variant in ("raw", "full_reconstruction", "restricted_to_statistical_support", "restricted_to_geometric_support"):
            entry = geometry.get(variant, {})
            if isinstance(entry, dict) and "skipped" not in entry and entry and entry.get("circle_present") is None:
                problems.append(f"manifold_metrics/{label}.json: {concept}.geometry.{variant}.circle_present is null "
                                f"(the full permutation tests were not run)")
    return problems


def representation_space_of(record: dict, kind: str | None) -> str:
    if record.get("representation_space"):
        return str(record["representation_space"])
    return REPRESENTATION_SPACE.get(kind, "unknown")


@dataclass
class DecisionInputs:
    metrics_root: Path
    selection: dict
    selected_active_blocks: int
    fits: dict  # label -> record
    metrics: dict  # label -> record
    chain_jobs: list  # FeaturizerJob (chain_fits)
    gate_decision: dict
    gate_checkpoint_geometry: dict  # run_name -> {step: record}
    swap_geometry: dict | None  # label -> {f"{concept}__{method}": [P, T, d]} or None if not provided
    input_files: list  # Path


def expected_labels(selected_active_blocks: int) -> dict:
    jobs = preregistered_jobs()
    base_fits = [base_fit_label(kind, level, TRAJECTORY_FEATURIZER_SEED) for level in ACTIVE_BLOCKS_GRID for kind in KINDS]
    seed_fits = [base_fit_label(kind, selected_active_blocks, seed) for seed in EXTRA_FEATURIZER_SEEDS for kind in KINDS]
    chain_jobs = [job for job in jobs if job.operation == "chain_fits"]
    chain_fits = [label for job in chain_jobs for label in job_fit_labels(job, selected_active_blocks)]
    base_metrics = [base_fit_label(kind, selected_active_blocks, seed) for seed in SEEDS for kind in KINDS]
    return {"base_fits": base_fits, "seed_fits": seed_fits, "chain_fits": chain_fits, "chain_jobs": chain_jobs,
            "base_metrics": base_metrics, "chain_metrics": list(chain_fits), "reference_metrics": [PRETRAINED_REFERENCE_LABEL]}


def load_decision_inputs(metrics_root: Path, gate_decision_path: Path, gate_runs_root: Path | None = None) -> DecisionInputs:
    """Read and validate every input; raise SaeVsBsfDecisionInputError listing every problem found."""
    from src.analysis.featurizer_manifold_metrics import select_matched_sparsity

    metrics_root = Path(metrics_root)
    problems: list[str] = []
    selection_path = metrics_root / "sparsity_selection.json"
    if not selection_path.is_file():
        raise SaeVsBsfDecisionInputError(f"{selection_path} is missing")
    selection = _read_json(selection_path)
    level = selection.get("selected_active_blocks")
    if level not in ACTIVE_BLOCKS_GRID:
        raise SaeVsBsfDecisionInputError(f"{selection_path}: selected_active_blocks {level!r} is not in {ACTIVE_BLOCKS_GRID}")
    expected = expected_labels(int(level))
    files: list[Path] = [selection_path]
    fits, metrics = {}, {}
    fit_specs = ([(label, BASE_TRAIN_TOKENS // BATCH_SIZE, False) for label in expected["base_fits"] + expected["seed_fits"]]
                 + [(label, CHECKPOINT_TRAIN_TOKENS // BATCH_SIZE, True) for label in expected["chain_fits"]])
    for label, steps, warm in fit_specs:
        path = metrics_root / "fits" / f"{label}.json"
        if not path.is_file():
            problems.append(f"missing fits/{label}.json")
            continue
        fits[label] = _read_json(path)
        files.append(path)
        problems += _fit_problems(fits[label], label, steps, warm)
    for label in expected["base_metrics"] + expected["chain_metrics"] + expected["reference_metrics"]:
        path = metrics_root / "manifold_metrics" / f"{label}.json"
        if not path.is_file():
            problems.append(f"missing manifold_metrics/{label}.json")
            continue
        metrics[label] = _read_json(path)
        files.append(path)
        problems += _metric_problems(metrics[label], label)
    if not problems:  # the selection must be the pre-registered rule applied to G1's held-out reconstruction
        by_level = {lvl: {kind: fits[base_fit_label(kind, lvl, TRAJECTORY_FEATURIZER_SEED)]["heldout_reconstruction"] for kind in KINDS}
                    for lvl in ACTIVE_BLOCKS_GRID}
        recomputed = select_matched_sparsity(by_level, TAU_FVU_GPT2, TAU_DEAD_GPT2)
        if recomputed["selected_active_blocks"] != int(level):
            problems.append(f"sparsity_selection.json selects l = {level} but the pre-registered rule on fits/ gives "
                            f"l = {recomputed['selected_active_blocks']}")
    if not Path(gate_decision_path).is_file():
        problems.append(f"gate decision record {gate_decision_path} is missing (raw classes and thresholds for RQ4)")
        gate_decision = {}
    else:
        gate_decision = _read_json(Path(gate_decision_path))
        files.append(Path(gate_decision_path))
        for arm in ("april_august", "tuesday_friday"):
            _require_keys(gate_decision, [f"arms.{arm}.thresholds.B_m", f"arms.{arm}.thresholds.B_S", f"arms.{arm}.thresholds.S_min",
                                          f"arms.{arm}.thresholds.R_min", f"arms.{arm}.per_run_L7", f"arms.{arm}.conditions"],
                          str(gate_decision_path), problems)
    gate_geometry = {}
    if gate_runs_root is not None:
        for job in expected["chain_jobs"]:
            if job.gate_run is None:
                continue
            path = Path(gate_runs_root) / job.gate_run / "geometry_metrics_by_checkpoint.jsonl"
            if not path.is_file():
                problems.append(f"--gate-runs-root given but {path} is missing")
                continue
            files.append(path)
            gate_geometry[job.gate_run] = {int(record["step"]): record for record in
                                           (json.loads(line) for line in path.read_text().splitlines() if line.strip())}
    swap_geometry = None
    swap_dir = metrics_root / SWAP_GEOMETRY_DIR
    if swap_dir.is_dir():
        swap_geometry = {}
        needed = expected["chain_metrics"] + [base_fit_label(kind, int(level), TRAJECTORY_FEATURIZER_SEED) for kind in KINDS]
        for label in needed:
            path = swap_dir / f"{label}.npz"
            if not path.is_file():
                problems.append(f"{SWAP_GEOMETRY_DIR}/ exists but {label}.npz is missing")
                continue
            files.append(path)
            with np.load(path) as data:
                swap_geometry[label] = {key: np.asarray(data[key]) for key in data.files}
            missing_keys = [f"{c}__{m}" for c in CONCEPTS for m in METHODS if f"{c}__{m}" not in swap_geometry[label]]
            if missing_keys:
                problems.append(f"{SWAP_GEOMETRY_DIR}/{label}.npz lacks {missing_keys}")
    if problems:
        raise SaeVsBsfDecisionInputError("Refusing to decide: missing or incomplete inputs:\n  " + "\n  ".join(problems))
    return DecisionInputs(metrics_root, selection, int(level), fits, metrics, expected["chain_jobs"], gate_decision,
                          gate_geometry, swap_geometry, files)


# ----------------------------------------------------------------------------------------- RQ4 GPT-2

def _gate_run_row(gate_decision: dict, run_name: str) -> dict | None:
    arm = GATE_RUN_ARM.get(run_name)
    for row in gate_decision.get("arms", {}).get(arm, {}).get("per_run_L7", []):
        if row.get("run_name") == run_name:
            return row
    return None


def moved_gate_conditions(gate_decision: dict) -> list[dict]:
    moved = []
    for arm, arm_record in gate_decision.get("arms", {}).items():
        for condition, entry in arm_record.get("conditions", {}).items():
            cls = entry.get("classes", {}).get(GATE_PRIMARY_RULE, {}).get("condition")
            if cls in MOVING_CLASSES:
                moved.append({"arm": arm, "condition": condition, "class": cls})
    return moved


def analyze_trajectories(inputs: DecisionInputs) -> tuple[dict, list[dict]]:
    level, flags = inputs.selected_active_blocks, []
    base_metrics = {kind: inputs.metrics[base_fit_label(kind, level, TRAJECTORY_FEATURIZER_SEED)] for kind in KINDS}
    planes = {}  # (kind, concept, method) -> FeaturizerSpaceBasePlane, or a status string if it cannot be fitted
    if inputs.swap_geometry is not None:
        for kind in KINDS:
            base_label = base_fit_label(kind, level, TRAJECTORY_FEATURIZER_SEED)
            for concept in CONCEPTS:
                for method in METHODS:
                    if geometry_support_is_empty(inputs.swap_geometry[base_label], concept, method):
                        planes[(kind, concept, method)] = "base support empty: no base plane"
                    else:
                        try:
                            planes[(kind, concept, method)] = build_featurizer_space_base_plane(
                                inputs.swap_geometry[base_label][f"{concept}__{method}"])
                        except (np.linalg.LinAlgError, ValueError) as error:
                            planes[(kind, concept, method)] = f"base plane not computable: {type(error).__name__}"
                    if isinstance(planes[(kind, concept, method)], str):
                        flags.append(_flag("featurizer_space_base_plane_missing", f"{REPRESENTATION_SPACE[kind]} {concept} "
                                           f"{method}: {planes[(kind, concept, method)]}; S_feat not computed for it"))
    else:
        flags.append(_flag("featurizer_space_swap_inputs_missing",
                           f"{SWAP_GEOMETRY_DIR}/ is not in the metrics root: the section 4.5 featurizer-space swap metrics "
                           "(S_feat, per-month fractions, B_feat, featurizer-space classes) need each link's restricted "
                           "reconstruction of the concept prompts, which the manifold-metrics files do not contain. They are "
                           "NOT computed; every other trajectory metric is."))
    chains = {}
    for job in inputs.chain_jobs:
        arm = GATE_RUN_ARM.get(job.gate_run) if job.gate_run else None
        role = {"G5": "treatment (decision 6)", "NC": "real-calendar control (decision 7)", "G6": "base-model null chain (decision 8)"}[job.block]
        by_kind = {}
        for kind in KINDS:
            links = []
            for link in job.links:
                label = f"{link.label_prefix(level)}__{kind}"
                row = {"link": link.index, "step": link.step, "label": label,
                       "representation_space": representation_space_of(inputs.metrics[label], kind), "concepts": {}}
                for concept in CONCEPTS:
                    point = trajectory_point(inputs.fits[label], inputs.metrics[label], base_metrics[kind], concept)
                    if planes:
                        for method in METHODS:
                            pair_arm = arm if (arm and ARM_CONCEPT[arm] == concept) else DEFAULT_ARM_OF_CONCEPT[concept]
                            plane = planes[(kind, concept, method)]
                            if isinstance(plane, str):
                                point[f"swap_{method}"] = {"arm": pair_arm, "status": plane}
                            elif geometry_support_is_empty(inputs.swap_geometry[label], concept, method):
                                point[f"swap_{method}"] = {"arm": pair_arm, "status": "link support empty (restricted test skipped)"}
                            else:
                                swap = featurizer_space_swap_metrics(plane, inputs.swap_geometry[label][f"{concept}__{method}"],
                                                                     SWAP_ARMS[pair_arm][1])
                                point[f"swap_{method}"] = {"arm": pair_arm, **swap}
                                point[f"S_feat_{method}"] = swap["S"]
                                point[f"max_per_month_fraction_{method}"] = max(swap["S_per_value"])
                    row["concepts"][concept] = point
                links.append(row)
            by_kind[kind] = links
        chains[job.job_id] = {"block": job.block, "role": role, "gate_run": job.gate_run, "arm": arm, "links_by_kind": by_kind}

    # noise bands: pooled controls (decision 7), same-concept controls, null chain (decision 8)
    def points(block: str, kind: str, concept: str, concept_filter: str | None = None) -> list[dict]:
        return [link["concepts"][concept] for chain in chains.values() if chain["block"] == block
                and (concept_filter is None or ARM_CONCEPT.get(chain["arm"]) == concept_filter)
                for link in chain["links_by_kind"][kind]]

    bands = {}
    for kind in KINDS:
        for concept in CONCEPTS:
            for key in TRAJECTORY_NUMERIC_KEYS + TRAJECTORY_BOOLEAN_KEYS:
                bands[f"{kind}|{concept}|{key}"] = {
                    "controls_pooled": noise_band(points("NC", kind, concept), key),
                    "controls_same_concept": {c: noise_band(points("NC", kind, concept, c), key) for c in ("months", "days_of_week")},
                    "null_chain": noise_band(points("G6", kind, concept), key)}
    for chain in chains.values():
        if chain["block"] != "G5":
            continue
        chain_concept = ARM_CONCEPT[chain["arm"]]
        for kind, links in chain["links_by_kind"].items():
            for link in links:
                for concept, point in link["concepts"].items():
                    point["outside_bands"] = {key: {
                        "controls_pooled": outside_band(point.get(key), bands[f"{kind}|{concept}|{key}"]["controls_pooled"]),
                        "controls_same_concept": outside_band(point.get(key), bands[f"{kind}|{concept}|{key}"]["controls_same_concept"][chain_concept]),
                        "null_chain": outside_band(point.get(key), bands[f"{kind}|{concept}|{key}"]["null_chain"])}
                        for key in TRAJECTORY_NUMERIC_KEYS + TRAJECTORY_BOOLEAN_KEYS if point.get(key) is not None}

    # B_feat and featurizer-space classes at best_step vs the raw class (seed 0)
    b_feat = {}
    if planes:
        for kind in KINDS:
            for method in METHODS:
                for arm in ("april_august", "tuesday_friday"):
                    concept = ARM_CONCEPT[arm]
                    values = [link["concepts"][concept][f"swap_{method}"]["S_per_value"] for chain in chains.values()
                              if chain["block"] == "G6" for link in chain["links_by_kind"][kind]
                              if link["concepts"][concept][f"swap_{method}"]["arm"] == arm
                              and "S_per_value" in link["concepts"][concept][f"swap_{method}"]]
                    b_feat[f"{kind}|{method}|{arm}"] = float(max(max(v) for v in values)) if values else None
    moved = moved_gate_conditions(inputs.gate_decision)
    g5_conditions = {(GATE_RUN_ARM[j.gate_run], j.gate_run.split("__")[1]) for j in inputs.chain_jobs if j.block == "G5"}
    moved_with_chain = [m for m in moved if (m["arm"], m["condition"]) in g5_conditions]
    comparisons = []
    for job_id, chain in chains.items():
        if chain["block"] == "G6":
            continue
        raw_row = _gate_run_row(inputs.gate_decision, chain["gate_run"])
        if raw_row is None:
            flags.append(_flag("raw_gate_row_missing", f"no per_run_L7 row for {chain['gate_run']} in the gate decision record"))
        thresholds = inputs.gate_decision["arms"][chain["arm"]]["thresholds"]
        concept = ARM_CONCEPT[chain["arm"]]
        for kind, links in chain["links_by_kind"].items():
            last = links[-1]
            entry = {"chain": job_id, "kind": kind, "representation_space": REPRESENTATION_SPACE[kind],
                     "best_step_link": last["link"], "step": last["step"],
                     "raw_analysis_step": raw_row.get("analysis_step") if raw_row else None,
                     "raw_class": raw_row.get("class") if raw_row else None, "featurizer_space": {}}
            if raw_row and raw_row.get("analysis_step") != last["step"]:
                flags.append(_flag("best_step_mismatch", f"{job_id}: last link step {last['step']} != raw analysis step "
                                   f"{raw_row.get('analysis_step')}"))
            for method in METHODS:
                swap = last["concepts"][concept].get(f"swap_{method}")
                if swap is None or "S" not in swap:
                    entry["featurizer_space"][method] = {"status": (swap or {}).get("status", "not computed (inputs missing)")}
                    continue
                b_feat_arm = b_feat[f"{kind}|{method}|{chain['arm']}"]
                if b_feat_arm is None:
                    entry["featurizer_space"][method] = {"status": "not computed: no null-chain per-month fraction (B_feat)"}
                    continue
                classes = featurizer_space_classes(swap, thresholds, b_feat_arm)
                raw_primary = (raw_row or {}).get("class", {}).get(GATE_PRIMARY_RULE)
                entry["featurizer_space"][method] = {
                    "classes": classes, "matches_raw_class": classes[GATE_PRIMARY_RULE] == raw_primary if raw_primary else None,
                    "change_not_visible_in_featurizer_space": bool(classes[GATE_PRIMARY_RULE] == "NONE" and raw_primary in MOVING_CLASSES)}
            comparisons.append(entry)
    rule_applies = bool(moved_with_chain)
    if not rule_applies:
        flags.append(_flag("rq4_gpt2_descriptive", "no gate condition with a G5 chain is SWAP or PARTIAL under the adopted "
                           "Amendment 3 rule: the section 5.5 TRACKS/MISSES rule does not apply; RQ4 GPT-2 is descriptive.",
                           moved_conditions=moved))
    return {"rule_applies": rule_applies, "moved_gate_conditions": moved, "moved_conditions_with_g5_chain": moved_with_chain,
            "tracks_labels": "not assigned: decision 6 fits seed 0 only (5.5 needs 3 seeds)",
            "swap_metrics_computed": any(not isinstance(plane, str) for plane in planes.values()), "B_feat": b_feat, "chains": chains, "noise_bands": bands,
            "best_step_class_comparison": comparisons,
            "chain_link_metrics": {link["label"]: {"representation_space": link["representation_space"],
                                                   **{c: inputs.metrics[link["label"]][c] for c in CONCEPTS}}
                                   for chain in chains.values() for links in chain["links_by_kind"].values() for link in links},
            "raw_S_by_checkpoint": _raw_s_by_checkpoint(inputs, chains)}, flags


def _raw_s_by_checkpoint(inputs: DecisionInputs, chains: dict) -> dict:
    """S_raw(t) and per-month fractions at L7 from the gate runs (optional input)."""
    out = {}
    for job_id, chain in chains.items():
        records = inputs.gate_checkpoint_geometry.get(chain["gate_run"]) if chain["gate_run"] else None
        if not records:
            continue
        concept = ARM_CONCEPT[chain["arm"]]
        out[job_id] = {str(link["step"]): {k: records[link["step"]]["sites"][PRIMARY_SITE][concept][chain["arm"]][k]
                                           for k in ("S", "S_per_value", "order_flipped", "R")}
                       for link in chain["links_by_kind"][KINDS[0]] if link["step"] in records}
    return out


# ----------------------------------------------------------------------------------------- top level

def _text_sources(fits: dict) -> dict:
    sources = {}
    for label, record in fits.items():
        sources.setdefault(str(record.get("text_source")), []).append(label)
    return {source: len(labels) for source, labels in sources.items()}


BOARDS_DEFERRED_RQ2 = {"status": "not run: deferred (decision 3 at freeze; pre-registration 05/07 map-forcing)"}
BOARDS_DEFERRED_RQ4 = {"status": "not run: deferred (decision 3 at freeze)"}


def board_entries(board_decision: dict | None) -> tuple[dict, dict]:
    """(rq2.boards, rq4.boards) of this report. Without a board decision: deferred, as at freeze. With one (the
    decision.json of scripts/decide_sae_vs_bsf_board_outcome.py, Amendment 2): its outcomes, labelled by space."""
    if board_decision is None:
        return dict(BOARDS_DEFERRED_RQ2), dict(BOARDS_DEFERRED_RQ4)
    from src.analysis.sae_vs_bsf_board_preregistered_decision import board_decision_summary

    summary = board_decision_summary(board_decision)
    rq2 = {**summary, "status": f"{summary['status']}: RQ2 outcome {summary['rq2_outcome']} (geometric capture "
                                f"{summary['rq2_secondary_geometric_outcome']}; l = {summary['selected_active_blocks']})"}
    rq4 = {**summary, "status": f"{summary['status']}: tracks formation {summary['rq4_tracks_formation']}; SAE vs BSF "
                                f"{summary['rq4_sae_vs_bsf']}"}
    return rq2, rq4


def run_sae_vs_bsf_decision(metrics_root: Path, gate_decision_path: Path, gate_runs_root: Path | None = None,
                            provenance: dict | None = None, board_decision: dict | None = None) -> dict:
    inputs = load_decision_inputs(metrics_root, gate_decision_path, gate_runs_root)
    boards_rq2, boards_rq4 = board_entries(board_decision)
    level, flags = inputs.selected_active_blocks, []
    per_seed = {seed: {kind: inputs.metrics[base_fit_label(kind, level, seed)] for kind in KINDS} for seed in SEEDS}
    decisive_fits = {kind: [inputs.fits[base_fit_label(kind, level, seed)] for seed in SEEDS] for kind in KINDS}
    quality = quality_check(decisive_fits)
    tables = {f"{concept}|{method}": decide_rq2_table(per_seed, concept, method, quality) for concept in CONCEPTS for method in METHODS}
    deciding = tables[f"{DECIDING_CONCEPT}|{PRIMARY_METHOD}"]
    for key, table in tables.items():
        for replicate in table["replicates"]:
            if not replicate["raw_verdicts_agree"]:
                flags.append(_flag("raw_verdicts_differ", f"{key} seed {replicate['seed']}: SAE and BSF metrics disagree on the raw circle"))
        if table["invalid_replicate_seeds"]:
            flags.append(_flag("invalid_replicates", f"{key}: raw geometry absent at seeds {table['invalid_replicate_seeds']}"))
    replication = tables[f"days_of_week|{PRIMARY_METHOD}"]
    if replication["outcome"] != deciding["outcome"]:
        flags.append(_flag("days_disagree_with_months", f"RQ2 days outcome {replication['outcome']} differs from the deciding "
                           f"months outcome {deciding['outcome']}"))
    secondary = tables[f"{DECIDING_CONCEPT}|geometric"]
    if secondary["outcome"] != deciding["outcome"]:
        flags.append(_flag("geometric_capture_differs", f"geometric capture (secondary) gives {secondary['outcome']}"))
    under_trained = sorted(label for label, record in inputs.fits.items() if record.get("plateau_check", {}).get("under_trained") is True)
    if under_trained:
        flags.append(_flag("under_trained_fits", f"{len(under_trained)} fit(s) flagged under-trained (section 4.1)", labels=under_trained))
    deciding_flagged = [base_fit_label(kind, level, seed) for kind in KINDS for seed in SEEDS
                        if base_fit_label(kind, level, seed) in under_trained]
    if deciding_flagged:
        flags.append(_flag("rq2_depends_on_flagged_fits", "the RQ2 replicates include under-trained fits", labels=deciding_flagged))
    sources = _text_sources(inputs.fits)
    if set(sources) - {"openwebtext", "None"}:
        flags.append(_flag("text_source_fallback", f"text sources used: {sources} (pre-registered fallback; must be reported)"))
    trajectories, trajectory_flags = analyze_trajectories(inputs)
    flags += trajectory_flags
    if not trajectories["raw_S_by_checkpoint"]:
        flags.append(_flag("raw_s_by_checkpoint_not_read", "no gate runs root was given: S_raw(t) at every checkpoint "
                           "(section 5.5 'also reported') is not in this report; only the best-step raw classes are"))
    reference = inputs.metrics[PRETRAINED_REFERENCE_LABEL]
    reference_summary = {concept: {
        "U90": {m: units_to_threshold_or_cap(reference[concept]["capture"][m]) for m in METHODS},
        "preserves": {m: preserves_geometry(reference[concept]["geometry"], m) for m in METHODS},
        "raw_geometry_present": bool(reference[concept]["geometry"]["raw"].get("circle_present")),
        "pca_dimensions_to_threshold": reference[concept]["capture"]["pca_dimensions_to_threshold"]} for concept in CONCEPTS}
    sweep = {str(lvl): {kind: {**inputs.fits[base_fit_label(kind, lvl, TRAJECTORY_FEATURIZER_SEED)]["heldout_reconstruction"],
                               "under_trained": inputs.fits[base_fit_label(kind, lvl, TRAJECTORY_FEATURIZER_SEED)]["plateau_check"].get("under_trained"),
                               "representation_space": REPRESENTATION_SPACE[kind]} for kind in KINDS} for lvl in ACTIVE_BLOCKS_GRID}
    return json_safe({
        "preregistration": PREREGISTRATION, "provenance": provenance or {}, "metrics_root": str(inputs.metrics_root),
        "interpretation_choices": list(INTERPRETATION_CHOICES),
        "representation_spaces": [RAW_SPACE, "sae_batchtopk", "bsf_vanilla", PRETRAINED_REFERENCE_LABEL],
        "sparsity": {"selection_file": inputs.selection, "selected_active_blocks": level, "sweep": sweep,
                     "tau_fvu": TAU_FVU_GPT2, "tau_dead": TAU_DEAD_GPT2},
        "rq2": {"gpt2": {"outcome": deciding["outcome"], "interpretation": deciding["interpretation"],
                         "decided_by": f"{DECIDING_CONCEPT}, {PRIMARY_METHOD} capture", "quality": quality, "tables": tables,
                         "replication_days_outcome": replication["outcome"], "secondary_geometric_outcome": secondary["outcome"]},
                "boards": boards_rq2},
        "rq4": {"gpt2": trajectories, "boards": boards_rq4},
        "pretrained_reference": {"representation_space": PRETRAINED_REFERENCE_LABEL, "role": "descriptive (decision 9)",
                                 "summary": reference_summary, "metrics": reference},
        "base_model_metrics": {f"{kind}|seed{seed}": {"representation_space": representation_space_of(per_seed[seed][kind], kind),
                                                      **per_seed[seed][kind]} for seed in SEEDS for kind in KINDS},
        "text_sources": sources,
        "flags": flags,
        "inputs": [{"path": str(path), "sha256": sha256_of_file(path)} for path in inputs.input_files],
    })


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


def _circle_row(name: str, entry: dict) -> list:
    if "skipped" in entry:
        return [name, "skipped (empty support)"] + [None] * 7
    return [name, entry.get("rho_cyclic"), entry.get("c1_p_value"), entry.get("c2_ci_low"), entry.get("c2_ci_high"),
            entry.get("c3_mean_angular_error_degrees"), entry.get("c3_p_value"), entry.get("circle_present"),
            f"{_fmt(entry.get('passes_c1'))}/{_fmt(entry.get('passes_c2'))}/{_fmt(entry.get('passes_c3'))}"]


def render_decision_report(result: dict) -> str:
    rq2 = result["rq2"]["gpt2"]
    lines = ["# Pre-registration 03 decision: SAE vs BSF (GPT-2 small, L7)", "",
             f"Pre-registration: {result['preregistration']}. Representation spaces (decision 10): "
             + ", ".join(f"`{s}`" for s in result["representation_spaces"]) + ".", "",
             f"Commit {result['provenance'].get('git_commit', '?')}, dirty tree: {result['provenance'].get('git_tree_dirty')}. "
             f"Metrics root: `{result['metrics_root']}`. Text sources of the fits: {result['text_sources']}.", "",
             "## RQ2 (GPT-2): outcome", "",
             f"**{rq2['outcome']}**: {rq2['interpretation']} (decided by {rq2['decided_by']}; days replication: "
             f"{rq2['replication_days_outcome']}; geometric capture (secondary): {rq2['secondary_geometric_outcome']}).", "",
             "Boards: " + result["rq2"]["boards"]["status"] + ".", "",
             "### Sparsity sweep (G1, featurizer seed 0) and selection", ""]
    sweep_rows = [[lvl, result["representation_spaces"][1 if kind == "batchtopk_sae" else 2], entry["fvu"], entry["dead_fraction"],
                   entry["mean_active_dimensions"], entry["under_trained"]]
                  for lvl, by_kind in result["sparsity"]["sweep"].items() for kind, entry in by_kind.items()]
    lines += _table(["l", "space", "held-out FVU", "dead fraction", "active dims", "under-trained"], sweep_rows)
    selection = result["sparsity"]["selection_file"]
    lines += ["", f"Selected l = {result['sparsity']['selected_active_blocks']} ({selection.get('rule_applied')}; tau_FVU "
              f"{result['sparsity']['tau_fvu']}, tau_dead {result['sparsity']['tau_dead']}).", "", "### Quality (row Q)", ""]
    lines += _table(["space", "held-out FVU per seed", "median", "> tau", "under-trained per seed", "majority"],
                    [[{"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}[kind], ", ".join(_fmt(v) for v in e["heldout_fvu_per_seed"]),
                      e["median_heldout_fvu"], e["median_fvu_exceeds_tau"], ", ".join(_fmt(v) for v in e["under_trained_per_seed"]),
                      e["majority_under_trained"]] for kind, e in rq2["quality"]["per_kind"].items()])
    for key, table in rq2["tables"].items():
        lines += ["", f"### Decision table: {table['concept']}, {table['method']} capture -> **{table['outcome']}**", ""]
        lines += _table(["seed", "U90 SAE", "U90 BSF", "D90 SAE", "D90 BSF", "compactness", "dimensions", "raw circle",
                         "SAE preserves", "BSF preserves"],
                        [[r["seed"], r["U90"]["batchtopk_sae"], r["U90"]["vanilla_bsf"], r["D90"]["batchtopk_sae"], r["D90"]["vanilla_bsf"],
                          r["compactness"], r["dimension_efficiency"], r["raw_geometry_present"], r["preserves"]["batchtopk_sae"],
                          r["preserves"]["vanilla_bsf"]] for r in table["replicates"]])
        aggregates = "; ".join(f"{d}: {e['seeds']}/{e['of']} ({e['level'] or '–'})" for part in ("compactness", "dimension_efficiency")
                               for d, e in table[part].items())
        lines += ["", f"Aggregation: {aggregates}. PRESERVES over valid replicates: {table['preserves_counts_valid_replicates']}. "
                  f"Qualifiers: {table['qualifiers']}."]
    lines += ["", "### Base-model metrics per featurizer and seed (every number)", ""]
    for name, payload in result["base_model_metrics"].items():
        for concept in CONCEPTS:
            capture = payload[concept]["capture"]
            lines += ["", f"**{name} (`{payload['representation_space']}`), {concept}**: FVU on concept prompts "
                      f"{_fmt(payload[concept]['fvu_on_concept_prompts'])}; U90 stat {_fmt(capture['statistical']['units_to_threshold'])}, "
                      f"geom {_fmt(capture['geometric']['units_to_threshold'])}; PCA dims {capture['pca_dimensions_to_threshold']}; "
                      f"random dictionary mean U90 {_fmt((capture.get('random_dictionary') or {}).get('mean_units_to_threshold'))}; "
                      f"stat curve {[round(v, 3) for v in capture['statistical']['variance_curve']]}", ""]
            lines += _table(["variant", "rho_cyc", "C1 p", "C2 low", "C2 high", "C3 error", "C3 p", "circle", "C1/C2/C3"],
                            [_circle_row(v, payload[concept]["geometry"][v]) for v in payload[concept]["geometry"]])
            alignment = payload[concept]["plane_alignment"]
            lines += ["", "theta_max (deg): " + ", ".join(
                f"{k}: {_fmt((v or {}).get('matched_dimensions', {}).get('max_angle_degrees') if isinstance(v, dict) and v.get('matched_dimensions') else None)}"
                for k, v in alignment.items() if k != "ridge_alpha") + f"; ridge alpha {alignment.get('ridge_alpha')}"]
    ref = result["pretrained_reference"]
    lines += ["", f"## Pretrained reference `{ref['representation_space']}` ({ref['role']})", ""]
    lines += _table(["concept", "U90 stat", "U90 geom", "preserves stat", "preserves geom", "raw circle", "PCA dims"],
                    [[c, s["U90"]["statistical"], s["U90"]["geometric"], s["preserves"]["statistical"], s["preserves"]["geometric"],
                      s["raw_geometry_present"], s["pca_dimensions_to_threshold"]] for c, s in ref["summary"].items()])
    rq4 = result["rq4"]["gpt2"]
    lines += ["", "## RQ4 (GPT-2 fine-tuning trajectories)", "",
              f"Rule applies: {_fmt(rq4['rule_applies'])} (moved gate conditions under Amendment 3: {rq4['moved_gate_conditions'] or 'none'}). "
              f"TRACKS labels: {rq4['tracks_labels']}. Featurizer-space swap metrics computed: {_fmt(rq4['swap_metrics_computed'])}. "
              f"B_feat: {rq4['B_feat'] or '–'}. Boards: {result['rq4']['boards']['status']}.", ""]
    keys = ("under_trained",) + TRAJECTORY_NUMERIC_KEYS + TRAJECTORY_BOOLEAN_KEYS
    lines += ["### Noise bands (pooled controls, decision 7 | null chain, decision 8)", ""]
    band_rows = []
    for band_key, band in rq4["noise_bands"].items():
        kind, concept, metric = band_key.split("|")
        def describe(entry):
            if entry is None:
                return None
            return f"{entry['values_seen']}" if "values_seen" in entry else f"[{_fmt(entry['min'])}, {_fmt(entry['max'])}]"
        band_rows.append([REPRESENTATION_SPACE[kind], concept, metric, describe(band["controls_pooled"]),
                          describe(band["controls_same_concept"]["months"]), describe(band["controls_same_concept"]["days_of_week"]),
                          describe(band["null_chain"])])
    lines += _table(["space", "concept", "metric", "controls pooled", "month controls", "day controls", "null chain"], band_rows)
    for job_id, chain in rq4["chains"].items():
        for kind, links in chain["links_by_kind"].items():
            for concept in CONCEPTS:
                lines += ["", f"### {job_id} ({chain['role']}), `{REPRESENTATION_SPACE[kind]}`, {concept}", ""]
                rows = []
                for link in links:
                    point = link["concepts"][concept]
                    outside = point.get("outside_bands", {})
                    rows.append([link["link"], link["step"]] + [point.get(k) for k in keys] + [
                        ", ".join(k for k, v in outside.items() if v.get("controls_pooled")) or ("–" if outside else "n/a")])
                lines += _table(["link", "step", *keys, "outside pooled control band"], rows)
                circle_rows = []
                for link in links:
                    geometry = rq4["chain_link_metrics"][link["label"]][concept]["geometry"]
                    circle_rows += [[link["link"], *_circle_row(variant, geometry[variant])] for variant in geometry]
                lines += ["", "Circle criteria per link (C1-C3 of pre-registration 01 A.4):", ""]
                lines += _table(["link", "variant", "rho_cyc", "C1 p", "C2 low", "C2 high", "C3 error", "C3 p", "circle", "C1/C2/C3"], circle_rows)
    lines += ["", "### Best-step featurizer-space class vs raw class (seed 0)", ""]
    lines += _table(["chain", "space", "step", "raw class (A3 / 1c)", "featurizer-space statistical", "geometric"],
                    [[c["chain"], c["representation_space"], c["step"],
                      f"{(c['raw_class'] or {}).get('amendment3')} / {(c['raw_class'] or {}).get('amendment1c')}",
                      (c["featurizer_space"]["statistical"].get("classes") or c["featurizer_space"]["statistical"]).__str__(),
                      (c["featurizer_space"]["geometric"].get("classes") or c["featurizer_space"]["geometric"]).__str__()]
                     for c in rq4["best_step_class_comparison"]])
    lines += ["", "## Flags", ""] + ([f"- **{f['code']}**: {f['message']}" for f in result["flags"]] or ["- none"])
    lines += ["", "## Interpretation choices (literal readings; flagged)", ""] + [f"{i}. {c}" for i, c in enumerate(result["interpretation_choices"], 1)]
    lines += ["", "## Inputs (sha256)", ""] + [f"- `{entry['path']}` {entry['sha256']}" for entry in result["inputs"]]
    return "\n".join(lines) + "\n"


def write_decision_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(result, indent=2))
    report_path.write_text(render_decision_report(result))
    return json_path, report_path
