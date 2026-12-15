"""Decision rules of pre-registration 04 (FROZEN 2026-11-29, Amendment 1;
docs/preregistration/04_modular_arithmetic_concept_formation.md).

Pure functions over per-checkpoint records, plus `compute_modular_geometry_metrics_for_run_directory` (I/O). The
formation-step logic, seed aggregation and the sign test are pre-registration 02's own functions
(src/analysis/board_walk_preregistered_decisions.py), reused unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.analysis.board_walk_preregistered_decisions import (
    NONE,
    aggregate_over_seeds,
    at_least_majority,
    classify_order,
    classify_q2_outcome,
    first_crossing_step,
    first_persistent_step,
    log10_lag,
)
from src.analysis.modular_arithmetic_geometry_metrics import (
    CIRCULAR_PROBE_FIELDS,
    PRIMARY_SITE,
    cheap_ring_metrics,
    circular_probe_fields,
    ring_metrics,
)

VALIDITY_THRESHOLD = 0.90  # trained facts, test frames, exact match, final checkpoint
# Held-out facts in the scored train frames (cost option C2: the first 4 of 16, every fact and core), exact match, BOTH
# wrap strata, final checkpoint.
GENERALIZATION_THRESHOLD = 0.90
PARTIAL_GENERALIZATION_THRESHOLD = 0.50  # descriptive only (below mod13's Latin-elimination chance of 0.577)
VALIDITY_METRIC = "exact_match__trained_facts__test_frames"
GENERALIZATION_METRICS = ("exact_match__held_out_facts__train_frames__sum_wraps",
                          "exact_match__held_out_facts__train_frames__sum_does_not_wrap")
GEOMETRY_METRICS_FILENAME = "geometry_metrics_by_checkpoint.jsonl"
PROMPT_FAMILIES = {"neutral": "number_activations", "task_context": "number_activations_task_context"}
# Frozen (David, 2026-11-29): the task-context operand family is PRIMARY; neutral number contexts are secondary.
PRIMARY_PROMPT_FAMILY, SECONDARY_PROMPT_FAMILY = "task_context", "neutral"
PRIMARY_KEY, SECONDARY_KEY = f"primary_site__{PRIMARY_PROMPT_FAMILY}", f"primary_site__{SECONDARY_PROMPT_FAMILY}"


def is_circular_probe_anchor_step(step: int, final_step: int) -> bool:
    """The descriptive C3 probe (not part of any decision) is computed at step 0, every multiple of 100 and the final
    step (19 of the 46 C2 checkpoints). Amendment 1: computed locally afterwards (add_circular_probe_to_run_directory),
    not in the container."""
    return step == 0 or step % 100 == 0 or step == final_step
# Controls are run with LoRA-16 and full fine-tuning only; LoRA-4 and LoRA-64 are judged against the LoRA-16 controls.
MATCHED_CONTROL_METHOD = {"lora4": "lora16", "lora16": "lora16", "lora64": "lora16", "full": "full"}


# --------------------------------------------------------------------------------------------- geometry over a run

def compute_modular_geometry_metrics_for_run_directory(run_directory, primary_site: str = PRIMARY_SITE,
                                                       rsa_permutations: int = 1000, bootstrap_resamples: int = 1000,
                                                       probe_permutations: int = 0,
                                                       include_circular_probe: bool = False) -> list[dict]:
    """For every geometry_step<N>.npz: the ring statistics (section 4.2) at the primary site for both prompt families
    (record keys primary_site__task_context = PRIMARY, primary_site__neutral = secondary), point estimates at every
    site. Writes geometry_metrics_by_checkpoint.jsonl. Resampling seeds are fixed per step. Run in the Modal container
    after training (decision 8 at the freeze), or locally.

    The descriptive C3 probe: Amendment 1 moves it out of this step (include_circular_probe=False, the default and the
    container's setting, IN_CONTAINER_CIRCULAR_PROBE); add_circular_probe_to_run_directory adds it later from the
    saved activations. include_circular_probe=True computes it here at the same anchor steps (the frozen behaviour)."""
    run_directory = Path(run_directory)
    paths = sorted(run_directory.glob("geometry_step*.npz"))
    final_step = max(int(p.stem.replace("geometry_step", "")) for p in paths) if paths else 0
    records = []
    for path in paths:
        step = int(path.stem.replace("geometry_step", ""))
        with np.load(path) as data:
            sites = [str(s) for s in data["site_names"]]
            primary_index = sites.index(primary_site)
            record = {"step": step, "primary_site": primary_site, "primary_prompt_family": PRIMARY_PROMPT_FAMILY}
            for family, key in PROMPT_FAMILIES.items():
                activations = data[key]
                record[f"primary_site__{family}"] = ring_metrics(
                    activations[primary_index], rsa_permutations=rsa_permutations,
                    bootstrap_resamples=bootstrap_resamples, probe_permutations=probe_permutations, seed=step,
                    circular_probe=include_circular_probe and is_circular_probe_anchor_step(step, final_step))
                record[f"all_sites__{family}"] = {site: cheap_ring_metrics(activations[i]) for i, site in enumerate(sites)}
        records.append(record)
    with (run_directory / GEOMETRY_METRICS_FILENAME).open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return records


def read_jsonl(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def has_circular_probe(family_record: dict) -> bool:
    return all(field in family_record for field in CIRCULAR_PROBE_FIELDS)


def add_circular_probe_to_run_directory(run_directory, primary_site: str = PRIMARY_SITE, probe_permutations: int = 0,
                                        overwrite: bool = False) -> list[dict]:
    """Amendment 1: the descriptive C3 probe, computed locally from the downloaded geometry_step<N>.npz files and added
    to the existing geometry_metrics_by_checkpoint.jsonl records (fields CIRCULAR_PROBE_FIELDS under
    primary_site__<family>), at the same anchor steps and with the same settings as the frozen in-container step
    (no permutations, seed = step). Records of other steps are unchanged. Idempotent: anchors that already have the probe
    are skipped unless `overwrite`. The file is rewritten atomically. Returns the updated records."""
    run_directory = Path(run_directory)
    metrics_path = run_directory / GEOMETRY_METRICS_FILENAME
    records = read_jsonl(metrics_path)
    final_step = max(record["step"] for record in records)
    for record in records:
        step = record["step"]
        if not is_circular_probe_anchor_step(step, final_step):
            continue
        if not overwrite and all(has_circular_probe(record[f"primary_site__{f}"]) for f in PROMPT_FAMILIES):
            continue
        with np.load(run_directory / f"geometry_step{step:05d}.npz") as data:
            sites = [str(s) for s in data["site_names"]]
            primary_index = sites.index(primary_site)
            for family, key in PROMPT_FAMILIES.items():
                record[f"primary_site__{family}"].update(
                    circular_probe_fields(data[key][primary_index], probe_permutations, seed=step))
                record[f"primary_site__{family}"]["circular_probe_computed_by"] = "local step (Amendment 1)"
    temporary = metrics_path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    temporary.replace(metrics_path)
    return records


def circular_probe_completeness(geometry_records: list[dict]) -> dict:
    """Which anchor steps have the descriptive probe (any source). The run summary reports it; nothing depends on it."""
    final_step = max(record["step"] for record in geometry_records)
    anchors = [r["step"] for r in geometry_records if is_circular_probe_anchor_step(r["step"], final_step)]
    present = [r["step"] for r in geometry_records if r["step"] in anchors
               and all(has_circular_probe(r[f"primary_site__{f}"]) for f in PROMPT_FAMILIES)]
    return {"anchor_steps": anchors, "anchor_steps_with_probe": present, "complete": present == anchors}


# --------------------------------------------------------------------------------------------- one run

def is_generalized(behaviour_record: dict, threshold: float = GENERALIZATION_THRESHOLD) -> bool:
    return all(behaviour_record[metric] >= threshold for metric in GENERALIZATION_METRICS)


HELD_OUT_STILL_RISING_WINDOW_STEPS = 1000
HELD_OUT_STILL_RISING_MIN_GAIN = 0.05


def held_out_still_rising(behaviour_records: list[dict]) -> bool:
    """Reported, no extension (decision 1 at the freeze): held-out exact match (mean of the two strata, scored train
    frames) rose by >= 0.05 over the last 1,000 steps, comparing the final checkpoint with the last one at or before
    final - 1,000."""
    behaviour = sorted(behaviour_records, key=lambda r: r["step"])
    final = behaviour[-1]
    earlier = [r for r in behaviour if r["step"] <= final["step"] - HELD_OUT_STILL_RISING_WINDOW_STEPS]
    if not earlier:
        return False

    def held_out(record: dict) -> float:
        return float(np.mean([record[metric] for metric in GENERALIZATION_METRICS]))

    return held_out(final) - held_out(earlier[-1]) >= HELD_OUT_STILL_RISING_MIN_GAIN


def summarize_run(behaviour_records: list[dict], geometry_records: list[dict]) -> dict:
    """Section 4.3 / 5: validity, ring and generalization at the final checkpoint; formation step F, accuracy step A
    and generalization step G (all with persistence, pre-registration 02's rule) and their orders. The ring flags of
    the PRIMARY family (task-context operands) drive everything; the neutral family is reported as `_neutral`."""
    behaviour = sorted(behaviour_records, key=lambda r: r["step"])
    geometry = sorted(geometry_records, key=lambda r: r["step"])
    final_behaviour, final_geometry = behaviour[-1], geometry[-1]
    if final_behaviour["step"] != final_geometry["step"]:
        raise ValueError("behaviour and geometry must end at the same checkpoint")
    behaviour_steps = [r["step"] for r in behaviour]
    geometry_steps = [r["step"] for r in geometry]
    ring_flags = [r[PRIMARY_KEY]["RING_PRESENT"] for r in geometry]
    neutral_ring_flags = [r[SECONDARY_KEY]["RING_PRESENT"] for r in geometry]
    accuracy_flags = [r[VALIDITY_METRIC] >= VALIDITY_THRESHOLD for r in behaviour]
    generalization_flags = [is_generalized(r) for r in behaviour]
    formation_step = first_persistent_step(geometry_steps, ring_flags)
    accuracy_step = first_persistent_step(behaviour_steps, accuracy_flags)
    generalization_step = first_persistent_step(behaviour_steps, generalization_flags)
    valid = final_behaviour[VALIDITY_METRIC] >= VALIDITY_THRESHOLD
    return {
        "final_step": final_behaviour["step"],
        "valid": bool(valid),
        "ring_at_final": bool(valid and ring_flags[-1]),
        "ring_at_final_neutral": bool(valid and neutral_ring_flags[-1]),
        "generalized_at_final": bool(valid and generalization_flags[-1]),
        "ring_at_step_0": bool(ring_flags[0]),
        "formation_step": formation_step,
        "formation_step_neutral": first_persistent_step(geometry_steps, neutral_ring_flags),
        "formation_first_crossing_step": first_crossing_step(geometry_steps, ring_flags),
        "accuracy_step": accuracy_step,
        "generalization_step": generalization_step,
        "order_formation_vs_accuracy": classify_order(formation_step, accuracy_step),
        "order_formation_vs_generalization": classify_order(formation_step, generalization_step),
        "log10_lag_formation_vs_accuracy": log10_lag(formation_step, accuracy_step),
        "log10_lag_formation_vs_generalization": log10_lag(formation_step, generalization_step),
        "final_trained_facts_test_frames_exact": final_behaviour[VALIDITY_METRIC],
        "final_held_out_exact_by_stratum": {m: final_behaviour[m] for m in GENERALIZATION_METRICS},
        "final_max_ring_rho": final_geometry[PRIMARY_KEY]["max_ring_rho"],
        "final_ring_minus_line": final_geometry[PRIMARY_KEY]["ring_minus_line"],
        "step0_max_ring_rho": geometry[0][PRIMARY_KEY]["max_ring_rho"],
        "step0_ring_minus_line": geometry[0][PRIMARY_KEY]["ring_minus_line"],
        "final_neutral_ring_minus_line": final_geometry[SECONDARY_KEY]["ring_minus_line"],
        # descriptive R3 (Amendment 1: from the local probe step); None until that step has run
        "final_min_probe_error_degrees": final_geometry[PRIMARY_KEY].get("min_probe_error_degrees"),
        "step0_min_probe_error_degrees": geometry[0][PRIMARY_KEY].get("min_probe_error_degrees"),
        "circular_probe": circular_probe_completeness(geometry),
        "held_out_still_rising_at_end": held_out_still_rising(behaviour),
    }


# --------------------------------------------------------------------------------------------- conditions and outcomes

def control_shows(seed_flags: list[bool]) -> bool:
    """A CONTROL condition shows an effect if MORE THAN A THIRD of its seeds do: >= 2 of 3 seeds (identical to
    MAJORITY), or >= 1 of 2 seeds (cost option C2 runs controls with 2 seeds; ALL/MAJORITY/NONE would ignore a single
    ringed seed of 2, which would weaken the specificity test). Missing seeds count as not showing it."""
    return bool(seed_flags) and sum(bool(flag) for flag in seed_flags) / len(seed_flags) > 1 / 3


def condition_levels(per_seed: list[dict]) -> dict:
    """ALL / MAJORITY / NONE over the seeds (invalid or missing seeds count as failing), plus the per-seed flags that
    control_shows needs."""
    flags = {key: [bool(s[field]) for s in per_seed] for key, field in (
        ("validity", "valid"), ("ring", "ring_at_final"), ("ring_neutral", "ring_at_final_neutral"),
        ("generalization", "generalized_at_final"))}
    return {**{key: aggregate_over_seeds(values) for key, values in flags.items()},
            **{f"{key}_seed_flags": values for key, values in flags.items()}}


def classify_ring_outcome(mod13_levels: dict, matched_control_levels: list[dict]) -> str:
    """Q1 for one mod13 method (checked in order): E protocol failure; RING (mod13 ring >= MAJORITY in the PRIMARY,
    task-context family and no matched control shows a ring, control_shows); RING_ALSO_IN_CONTROL; NO_RING (with
    sub-label _NEUTRAL_CONTEXT_ONLY when only the secondary, neutral family shows it)."""
    if mod13_levels["validity"] == NONE:
        return "E_PROTOCOL_FAILURE"
    if at_least_majority(mod13_levels["ring"]):
        if not any(control_shows(levels["ring_seed_flags"]) for levels in matched_control_levels):
            return "RING"
        return "RING_ALSO_IN_CONTROL"
    if at_least_majority(mod13_levels["ring_neutral"]):
        return "NO_RING_NEUTRAL_CONTEXT_ONLY"
    return "NO_RING"


def classify_generalization_outcome(mod13_levels: dict, scrambled_levels: dict) -> str:
    """Q2 for one mod13 method: how held-out-fact generalization relates to the ring, and whether it is specific to
    the cyclic structure (the scrambled table has the same Latin-elimination chance but no group structure)."""
    if mod13_levels["validity"] == NONE:
        return "E_PROTOCOL_FAILURE"
    ring, generalizes = at_least_majority(mod13_levels["ring"]), at_least_majority(mod13_levels["generalization"])
    label = {(True, True): "RING_AND_GENERALIZATION", (False, True): "GENERALIZATION_WITHOUT_RING",
             (True, False): "RING_WITHOUT_GENERALIZATION", (False, False): "NEITHER"}[(ring, generalizes)]
    if generalizes and control_shows(scrambled_levels["generalization_seed_flags"]):
        label += "__ALSO_IN_SCRAMBLED_CONTROL"
    return label


def classify_timing_outcome(mod13_run_summaries: list[dict], against: str = "accuracy") -> dict:
    """Q3: pre-registration 02's pooled sign test (D2) of formation vs accuracy (or generalization) steps."""
    key = "order_formation_vs_accuracy" if against == "accuracy" else "order_formation_vs_generalization"
    return classify_q2_outcome([summary[key] for summary in mod13_run_summaries])


def classify_lora_vs_full_outcome(ring_outcome_by_method: dict[str, str]) -> str:
    """Q4 (gate-style A-E): which methods form a structure-specific ring in the mod13 arm."""
    if ring_outcome_by_method.get("full") == "E_PROTOCOL_FAILURE":
        return "L-E_FULL_FT_INVALID"
    lora_ring = any(ring_outcome_by_method.get(m) == "RING" for m in ("lora4", "lora16", "lora64"))
    full_ring = ring_outcome_by_method.get("full") == "RING"
    return {(True, True): "L-A_LORA_AND_FULL_FORM_THE_RING", (False, True): "L-B_ONLY_FULL_FT_FORMS_THE_RING",
            (True, False): "L-C_ONLY_LORA_FORMS_THE_RING", (False, False): "L-D_NEITHER_FORMS_THE_RING"}[(lora_ring, full_ring)]
