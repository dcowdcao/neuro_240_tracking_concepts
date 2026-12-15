"""Pre-registration 06 decision: SAE vs BSF at every pretraining checkpoint of Pythia-160m (L7).

Inputs are the small JSON files written by scripts/train_featurizers_on_pythia_checkpoints.py:
  fits/<label>.json              held-out reconstruction, plateau check
  manifold_metrics/<label>.json  capture (U90 / D90 / S90), circle tests, plane alignment, per concept
and the raw formation step F of pre-registration 05 (results/pythia_160m_pretraining_calendar_circles).

Outputs (pure functions, no I/O apart from `load_records`):
  Q1  per concept and featurizer: F_feat, lag to F_raw in checkpoint-grid positions, SAME / LATER / EARLIER / NEVER /
      UNRELIABLE, "tracks formation" (|lag| <= 1)                                                     (06 section 4)
  Q2  the RQ2 decision table of 03 section 5.4 at step 143000 with featurizer seeds 0, 1, 2          (06 section 4)
  descriptive trajectories, P5 warm-vs-cold, P6 null-chain bands                                     (06 section 4)

The per-replicate comparisons and the decision table are the functions of pre-registration 03
(src/analysis/sae_vs_bsf_preregistered_decision.py), reused unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.analysis.circle_formation_across_checkpoints import first_step_starting_a_run_of_passes
from src.analysis.sae_vs_bsf_preregistered_decision import (
    TAU_FVU_GPT2,
    compare_units,
    decide_rq2_table,
    noise_band,
    quality_check,
    trajectory_point,
)

PREREGISTRATION = "docs/preregistration/06_pythia_sae_vs_bsf_across_pretraining_checkpoints.md"
KINDS = ("batchtopk_sae", "vanilla_bsf")
CONCEPTS = ("months", "days_of_week")
DECIDING_CONCEPT = "months"
FINAL_CHECKPOINT_STEP = 143000
FEATURIZER_SEEDS = (0, 1, 2)
MAXIMUM_HELDOUT_FVU = TAU_FVU_GPT2  # 06 section 4: "held-out FVU <= 0.20"
MAXIMUM_INVALID_SHARE = 0.20  # 06 section 4: more than 20% invalid from F_raw onward -> UNRELIABLE
TRACKS_FORMATION_MAX_LAG = 1
CAPTURE_SHARE_UNIT_COUNTS = (8, 64)  # share of the concept variance held by the best 8 / 64 units (descriptive)
NULL_BAND_KEYS = ("heldout_fvu", "U90_statistical", "D90_statistical", "support_stability_statistical",
                  "theta_max_probe_plane_statistical", "circle_present_restricted_statistical")

# Choices the pre-registration leaves open, fixed here before any trajectory was read.
INTERPRETATION_CHOICES = (
    "F_feat (primary): a checkpoint passes only if its restricted reconstruction is CIRCLE and its fit is valid "
    "(held-out FVU <= 0.20 and not flagged under-trained), because 06 section 4 says an invalid checkpoint's result "
    "does not count. F_feat ignoring validity is reported as a secondary number.",
    "When the 90% threshold is not reached within 64 units, U90 = 65 and S90 = the 64 selected units "
    "(the convention of pre-registration 03's decision code).",
    "The lag is counted in positions on the grid of all 154 saved checkpoints.",
    "The step-143000 point of each trajectory is the seed-0 fit at the selected sparsity level (the chain's start).",
)


# ----------------------------------------------------------------------------------------------------- labels, loading

def final_checkpoint_label(kind: str, active_blocks: int, seed: int) -> str:
    return f"step{FINAL_CHECKPOINT_STEP}__{kind}__l{active_blocks}__seed{seed}"


def trajectory_label(step: int, kind: str, active_blocks: int) -> str:
    if step == FINAL_CHECKPOINT_STEP:
        return final_checkpoint_label(kind, active_blocks, 0)
    return f"chain__step{step:06d}__{kind}"


def load_records(results_root: Path) -> tuple[dict, dict]:
    """(fits, metrics), each a dict label -> payload; the long training curves are dropped."""
    fits, metrics = {}, {}
    for path in sorted((results_root / "fits").glob("*.json")):
        record = json.loads(path.read_text())
        record.pop("training_curve", None)
        fits[path.stem] = record
    for path in sorted((results_root / "manifold_metrics").glob("*.json")):
        metrics[path.stem] = json.loads(path.read_text())
    return fits, metrics


# ----------------------------------------------------------------------------------------------------- trajectories

def fit_is_valid(point: dict) -> bool:
    """06 section 4: the fit's held-out FVU is at most 0.20 and it is not flagged under-trained."""
    return point["heldout_fvu"] <= MAXIMUM_HELDOUT_FVU and point["under_trained"] is not True


def build_trajectory(steps: list[int], kind: str, concept: str, fits: dict, metrics: dict, active_blocks: int) -> list[dict]:
    """One point per saved checkpoint, in training order; support stability is measured against step 143000."""
    base_metrics = metrics[final_checkpoint_label(kind, active_blocks, 0)]
    points = []
    for step in steps:
        label = trajectory_label(step, kind, active_blocks)
        point = trajectory_point(fits[label], metrics[label], base_metrics, concept)
        point.update(step=step, label=label, fvu_on_concept_prompts=float(metrics[label][concept]["fvu_on_concept_prompts"]))
        point["valid"] = fit_is_valid(point)
        for num_units in CAPTURE_SHARE_UNIT_COUNTS:  # descriptive, not a pre-registered number
            for method in ("statistical", "geometric"):
                curve = metrics[label][concept]["capture"][method]["variance_curve"]
                point[f"captured_share_{method}_{num_units}_units"] = float(curve[num_units - 1])
        points.append(point)
    return points


def lag_in_grid_positions(steps: list[int], featurizer_step: int, raw_step: int) -> int:
    return steps.index(featurizer_step) - steps.index(raw_step)


def decide_formation_lag(steps: list[int], points: list[dict], raw_formation_step: int | None, run_length: int) -> dict:
    """Q1 for one concept and featurizer (06 section 4)."""
    circle = [bool(p["circle_present_restricted_statistical"]) for p in points]
    valid = [bool(p["valid"]) for p in points]
    counted = [c and v for c, v in zip(circle, valid)]
    formation = first_step_starting_a_run_of_passes(steps, counted, run_length)
    formation_ignoring_validity = first_step_starting_a_run_of_passes(steps, circle, run_length)
    result = {"F_feat": formation, "F_feat_ignoring_validity": formation_ignoring_validity, "F_raw": raw_formation_step,
              "num_checkpoints_circle_restricted": sum(circle), "num_checkpoints_valid": sum(valid),
              "num_checkpoints_under_trained": sum(p["under_trained"] is True for p in points),
              "num_checkpoints_fvu_above_threshold": sum(p["heldout_fvu"] > MAXIMUM_HELDOUT_FVU for p in points),
              "lag": None, "tracks_formation": None, "invalid_share_from_F_raw": None}
    if raw_formation_step is None:
        result["outcome"] = "RAW_UNDEFINED"
        return result
    from_raw = valid[steps.index(raw_formation_step):]
    invalid_share = 1.0 - sum(from_raw) / len(from_raw)
    result["invalid_share_from_F_raw"] = invalid_share
    if invalid_share > MAXIMUM_INVALID_SHARE:
        result["outcome"] = "UNRELIABLE"
    elif formation is None:
        result["outcome"] = "NEVER"
    else:
        lag = lag_in_grid_positions(steps, formation, raw_formation_step)
        result.update(lag=lag, tracks_formation=abs(lag) <= TRACKS_FORMATION_MAX_LAG,
                      outcome="SAME" if lag == 0 else "LATER" if lag > 0 else "EARLIER")
    if formation_ignoring_validity is not None:
        result["lag_ignoring_validity"] = lag_in_grid_positions(steps, formation_ignoring_validity, raw_formation_step)
    return result


def compactness_shares(sae_points: list[dict], bsf_points: list[dict], raw_circle_by_step: dict[int, bool]) -> dict:
    """Share of raw-CIRCLE checkpoints at which BSF_FEWER / SAE_FEWER / TIE holds (03 section 5.2), units and dimensions."""
    counts = {"units": {"BSF_FEWER": 0, "SAE_FEWER": 0, "TIE": 0}, "dimensions": {"BSF_LEANER": 0, "SAE_LEANER": 0, "TIE": 0}}
    total = neither_reached = 0
    for sae, bsf in zip(sae_points, bsf_points):
        if not raw_circle_by_step[sae["step"]]:
            continue
        total += 1
        neither_reached += sae["U90_statistical"] == 65 and bsf["U90_statistical"] == 65
        counts["units"][compare_units(bsf["U90_statistical"], sae["U90_statistical"], ("BSF_FEWER", "SAE_FEWER"))] += 1
        counts["dimensions"][compare_units(bsf["D90_statistical"], sae["D90_statistical"], ("BSF_LEANER", "SAE_LEANER"))] += 1
    shares = {key: {name: (count / total if total else None) for name, count in group.items()} for key, group in counts.items()}
    return {"num_raw_circle_checkpoints": total, "counts": counts, "shares": shares,
            "num_checkpoints_where_neither_reached_90_percent": int(neither_reached)}


# ----------------------------------------------------------------------------------------------------- Q2, P5, P6

def decide_final_checkpoint_rq2(fits: dict, metrics: dict, active_blocks: int) -> dict:
    """03 section 5.4 at step 143000, featurizer seeds as replicates; statistical capture primary, geometric secondary."""
    per_seed = {seed: {kind: metrics[final_checkpoint_label(kind, active_blocks, seed)] for kind in KINDS}
                for seed in FEATURIZER_SEEDS}
    quality = quality_check({kind: [fits[final_checkpoint_label(kind, active_blocks, seed)] for seed in FEATURIZER_SEEDS]
                             for kind in KINDS})
    tables = {concept: {method: decide_rq2_table(per_seed, concept, method, quality) for method in ("statistical", "geometric")}
              for concept in CONCEPTS}
    deciding, replication = (tables[c]["statistical"]["outcome"] for c in ("months", "days_of_week"))
    return {"quality": quality, "tables": tables, "deciding_concept": DECIDING_CONCEPT, "outcome": deciding,
            "interpretation": tables[DECIDING_CONCEPT]["statistical"]["interpretation"],
            "days_replication_outcome": replication, "days_agree_with_months": replication == deciding}


def warm_versus_cold(cold_steps: list[int], fits: dict, metrics: dict, active_blocks: int) -> list[dict]:
    """P5: the chain's warm-started fit next to the cold-started 30M-token fit at the same checkpoint."""
    rows = []
    for step in cold_steps:
        for kind in KINDS:
            warm, cold = trajectory_label(step, kind, active_blocks), f"cold__step{step:06d}__{kind}"
            row = {"step": step, "kind": kind}
            for name, label in (("warm", warm), ("cold", cold)):
                row[f"{name}_heldout_fvu"] = float(fits[label]["heldout_reconstruction"]["fvu"])
                row[f"{name}_under_trained"] = fits[label].get("plateau_check", {}).get("under_trained")
                for concept in CONCEPTS:
                    point = trajectory_point(fits[label], metrics[label], metrics[label], concept)
                    row[f"{name}_U90_{concept}"] = point["U90_statistical"]
                    row[f"{name}_circle_restricted_{concept}"] = point["circle_present_restricted_statistical"]
            rows.append(row)
    return rows


def null_chain_bands(num_links: int, fits: dict, metrics: dict, active_blocks: int) -> dict:
    """P6: range of each number over refits on the unchanged step-143000 model (drift from refitting alone)."""
    bands = {}
    for kind in KINDS:
        base_metrics = metrics[final_checkpoint_label(kind, active_blocks, 0)]
        labels = [f"null__link{link:02d}__{kind}" for link in range(1, num_links + 1)]
        bands[kind] = {}
        for concept in CONCEPTS:
            points = [trajectory_point(fits[label], metrics[label], base_metrics, concept) for label in labels]
            bands[kind][concept] = {key: noise_band(points, key) for key in NULL_BAND_KEYS}
    return bands


# ----------------------------------------------------------------------------------------------------- everything

def run_decision(fits: dict, metrics: dict, steps: list[int], raw_formation_steps: dict[str, int | None],
                 active_blocks: int, run_length: int, cold_steps: list[int], num_null_links: int) -> dict:
    trajectories = {kind: {concept: build_trajectory(steps, kind, concept, fits, metrics, active_blocks)
                           for concept in CONCEPTS} for kind in KINDS}
    q1, descriptive = {}, {}
    for concept in CONCEPTS:
        q1[concept] = {kind: decide_formation_lag(steps, trajectories[kind][concept], raw_formation_steps[concept], run_length)
                       for kind in KINDS}
        sae_points, bsf_points = (trajectories[kind][concept] for kind in KINDS)
        raw_circle = {p["step"]: bool(p["circle_present_raw"]) for p in sae_points}
        raw_recomputed = first_step_starting_a_run_of_passes(steps, [raw_circle[s] for s in steps], run_length)
        descriptive[concept] = {"compactness_at_raw_circle_checkpoints": compactness_shares(sae_points, bsf_points, raw_circle),
                                "F_raw_recomputed_from_the_metric_files": raw_recomputed,
                                "F_raw_recomputed_matches_pre_registration_05": raw_recomputed == raw_formation_steps[concept]}
    return {"pre_registration": PREREGISTRATION, "interpretation_choices": list(INTERPRETATION_CHOICES),
            "selected_active_blocks": active_blocks, "consecutive_checkpoints_required": run_length,
            "num_checkpoints": len(steps), "q1_formation_lag": q1,
            "q2_final_checkpoint": decide_final_checkpoint_rq2(fits, metrics, active_blocks),
            "descriptive": descriptive, "p5_warm_versus_cold": warm_versus_cold(cold_steps, fits, metrics, active_blocks),
            "p6_null_chain_bands": null_chain_bands(num_null_links, fits, metrics, active_blocks),
            "trajectories": trajectories}
