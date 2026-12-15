"""The pre-registered analysis of pre-registration 10 (docs/preregistration/10_board_maps_with_lora_on_gpt2.md,
FROZEN 2026-11-30, tag prereg-10-frozen): sections 4 and 5, applied to the 10 lean runs.

Pre-registrations 02 and 07's statistics and rule functions are reused UNCHANGED (imported, not copied):
  * site_statistics / analysis_rng / summarize_topology / mean_confusion_matrix / DEFAULT_ANALYSIS
    (scripts/summarize_board_walk_experiment.py), which call rsa_selection_statistics and seam_pair_statistics
    (src/analysis/board_representation_geometry.py);
  * held_out_edge_inference, first_persistent_step, classify_* , aggregate_over_seeds, seam_vs_non_seam_fisher_test
    (src/analysis/board_walk_preregistered_decisions.py);
  * paired_step0_margin_difference / paired_step0_seam_difference / step0_corrected_selected, mid_path_inference,
    single_move_inference, paired_sign_test, exact_mcnemar_test, count_inferred_edges, inferred_flags_by_edge
    (src/analysis/board_map_forcing_decisions.py);
  * map_forcing_topology_levels (scripts/summarize_board_map_forcing_experiment.py) and local_structure_summary
    (src/analysis/board_map_forcing_metrics.py).

Each run is paired with its pre-registration 07 twin (same topology and seed) from results/board_map_forcing_8x8/:
the twin's evaluation_records.jsonl and dataset_metadata.json, and its pre-registered per-model summary
(preregistered_summary/per_model/<topology>_seed<k>.json; 07's primary site = the embedding site). The twin is compared
at step 3,000 (primary: the same 384,000 walks in the same order) and step 20,000 (secondary).

The refusals (ModelInputError) and the flags follow the pre-registration 04 decision (src/analysis/
modular_arithmetic_decision_report.py). Nothing here prints a metric value; scripts/summarize_board_lora_experiment.py
writes decision.json and decision_report.md.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from scripts.summarize_board_map_forcing_experiment import map_forcing_topology_levels
from scripts.summarize_board_walk_experiment import (
    DEFAULT_ANALYSIS,
    analysis_rng,
    mean_confusion_matrix,
    read_jsonl,
    site_statistics,
    summarize_topology,
)
from src.analysis.board_map_forcing_decisions import (
    count_inferred_edges,
    exact_mcnemar_test,
    inferred_flags_by_edge,
    mid_path_inference,
    paired_sign_test,
    paired_step0_margin_difference,
    paired_step0_seam_difference,
    single_move_inference,
    step0_corrected_selected,
)
from src.analysis.board_map_forcing_metrics import local_structure_summary
from src.analysis.board_walk_preregistered_decisions import (
    GLUED_TOPOLOGIES,
    SEAM_PARTNER,
    accuracy_flags,
    classify_order,
    classify_q1_outcome,
    classify_q2_outcome,
    classify_q3_outcome,
    first_crossing_step,
    first_persistent_step,
    held_out_edge_inference,
    log10_lag,
    seam_vs_non_seam_fisher_test,
)
from src.analysis.extract_concept_token_activations import residual_stream_site_names
from src.analysis.gate_preregistered_decision import json_safe, sha256_of_file

REPO_ROOT = Path(__file__).resolve().parents[2]
PREREGISTRATION = "docs/preregistration/10_board_maps_with_lora_on_gpt2.md"
FROZEN_TAG = "prereg-10-frozen"
DEFAULT_GRID_PATH = REPO_ROOT / "configs" / "board_lora_run_grid.yaml"
DEFAULT_RUNS_ROOT = REPO_ROOT / "data" / "board_lora_runs"
DEFAULT_TWIN_ROOT = REPO_ROOT / "results" / "board_map_forcing_8x8"
DEFAULT_TWIN_CONFIG_PATH = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "board_lora_launch_records"
PREREGISTERED_PHASE = "lean"
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
RUN_FILES = ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl")
TWIN_FILES = ("dataset_metadata.json", "evaluation_records.jsonl", "run_summary.json")
REQUIRED_BEHAVIOUR_KEYS = (
    "validation_destination_accuracy", "validation_destination_forced_choice_accuracy",
    "held_out_edge_accuracy_by_directed_edge", "held_out_mid_path_edge_accuracy_by_directed_edge",
    "held_out_edge_run_length_1_correct_and_total_by_directed_edge",
    "held_out_edge_forced_choice_run_length_1_correct_and_total_by_directed_edge", "wikitext2_validation_perplexity",
)

NUM_SITES = 13
SITES = tuple(residual_stream_site_names(12))
PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7 (section 3.2)
EMBEDDING_SITE = "blocks.0.hook_resid_pre"  # pre-registration 07's primary site
PRIMARY_REPRESENTATION = "square_walk_context"
ISOLATED_REPRESENTATION = "square_isolated_context"
LOCATION_REPRESENTATION = "location_direction_positions"
TWIN_COMPARISON_STEPS = {"primary_matched_data": 3000, "secondary_twin_final": 20000}
METHOD_ORDER = ("lora16", "full")

# Section 4.1: pre-registration 02's resampling settings, with resampling streams seeded from
# SeedSequence([20261130, topology index, seed, step, site index]).
ANALYSIS = {**DEFAULT_ANALYSIS, "analysis_random_seed": 20261130}
# Streams of the secondary representations (site index + offset; distinct from the primary streams = site index)
LOCATION_STREAM_OFFSET = 100  # as pre-registration 07 (scripts/summarize_board_map_forcing_experiment.py)
ISOLATED_STREAM_OFFSET = 200
PAIRED_MARGIN_STREAM_OFFSET, PAIRED_SEAM_STREAM_OFFSET = 50, 75  # as pre-registration 07

INTERPRETATION_CHOICES = (
    "D2 with one seed: pre-registration 02's D2 needs >= 6 models with both steps, so per method (5 models) it is "
    "INSUFFICIENT by construction; it is reported per method as written AND pooled over the 10 models (descriptive).",
    "Validity of a model at a compared checkpoint (Q4', Q5) is 02 section 4.6's rule at that checkpoint (seen-move "
    "accuracy >= 0.90): for this study's runs that is step 3,000 (their final step); for a 07 twin at step 3,000 it "
    "is the twin's step-3,000 accuracy. As in 07's D4, an invalid model counts as 0 inferred edges.",
    "Forced-choice held-out secondary: the trainer records forced-choice per-edge counts only for the single-move "
    "(k = 1) final-move walks, so the forced-choice edge / class rule is applied to those (07's single_move_inference) "
    "and the class-level forced-choice walk accuracies are reported.",
    "Resampling streams: primary (walk-context) statistics use the site index, as section 4.1 states; the location "
    "representation uses site index + 100 (as 07), the isolated-context control site index + 200; the paired step-0 "
    "bootstraps add 50 (margin) and 75 (seam) to the stream (as 07).",
    "The location representation is not analysed at the embedding site (direction-token embeddings, as 07).",
    "The twin's embedding-site statistics are 07's own pre-registered per-checkpoint statistics "
    "(preregistered_summary/per_model), not recomputed.",
    "Persistent homology is not computed (not part of pre-registration 10 section 4).",
    "Local-structure metrics (section 4.6) are computed for the walk-context representation at every site at step 0 "
    "and step 3,000.",
    "The seam-pair cross-tabulation (D3 secondary) is per glued model at the primary site (L7).",
    "Candidate topologies for RSA are pre-registration 07's list (configs/board_map_forcing_8x8.yaml).",
)


class BoardLoraInputError(RuntimeError):
    """Inputs are missing, incomplete or not the pre-registered runs (or their twins): the analysis refuses."""


@dataclass(frozen=True)
class ExpectedRun:
    run_name: str
    topology: str
    method_name: str
    seed: int
    config: dict
    checkpoint_steps: tuple[int, ...]


@dataclass
class LoadedRun:
    expected: ExpectedRun
    config: dict
    run_complete: dict
    behaviour: list[dict]
    geometry_paths: dict[int, Path]


@dataclass
class LoadedTwin:
    topology: str
    seed: int
    directory: Path
    metadata: dict
    records_by_step: dict[int, dict]
    run_summary: dict
    per_model: dict
    per_model_path: Path
    input_files: list[Path] = field(default_factory=list)


# ------------------------------------------------------------------------------------------------ expected inputs

def expected_runs(grid_path: Path = DEFAULT_GRID_PATH) -> tuple[list[ExpectedRun], dict]:
    from modal_apps.run_board_lora_on_modal import expand_board_lora_grid, load_board_lora_grid
    from src.utils.board_lora_run_settings import checkpoint_steps

    grid = load_board_lora_grid(grid_path)
    out = []
    for run in expand_board_lora_grid(grid):
        if run["phase"] != PREREGISTERED_PHASE:
            continue
        config = run["config"]
        out.append(ExpectedRun(run["run_name"], config["topology"], config["extra"]["method_name"], int(config["seed"]),
                               config, tuple(checkpoint_steps(config["num_steps"]))))
    return out, grid


def candidate_topologies(twin_config_path: Path = DEFAULT_TWIN_CONFIG_PATH) -> tuple[str, ...]:
    return tuple(yaml.safe_load(Path(twin_config_path).read_text())["geometry"]["candidate_topologies"])


def _normalised(value):
    return json.loads(json.dumps(value))


def _config_mismatches(expected: ExpectedRun, saved: dict) -> list[str]:
    return [f"{key}: saved {saved.get(key)!r} != frozen grid {value!r}" for key, value in expected.config.items()
            if key != "device" and _normalised(saved.get(key)) != _normalised(value)]


def check_and_load_run(runs_root: Path, expected: ExpectedRun) -> tuple[LoadedRun | None, list[str]]:
    """(run or None, problems that make the analysis refuse)."""
    directory = Path(runs_root) / expected.run_name
    missing = [name for name in RUN_FILES if not (directory / name).is_file()]
    steps = list(expected.checkpoint_steps)
    geometry_paths = {step: directory / f"geometry_step{step:05d}.npz" for step in steps}
    missing += [path.name for path in geometry_paths.values() if not path.is_file()]
    if missing:
        return None, [f"{expected.run_name}: missing {missing}"]
    problems = []
    config = json.loads((directory / "config.json").read_text())
    run_complete = json.loads((directory / "run_complete.json").read_text())
    behaviour = sorted(read_jsonl(directory / "behaviour_by_checkpoint.jsonl"), key=lambda r: r["step"])
    saved = config.get("config", {})
    problems += [f"{expected.run_name}: config {m}" for m in _config_mismatches(expected, saved)]
    if saved.get("stop_after_step") is not None:
        problems.append(f"{expected.run_name}: stop_after_step = {saved['stop_after_step']} (an interrupted test run)")
    if (str(saved.get("run_name", "")).endswith(SMOKE_TEST_SUFFIX)
            or ((config.get("provenance") or {}).get("modal") or {}).get("smoke_test") is True):
        problems.append(f"{expected.run_name}: a smoke-test run")
    if list(config.get("checkpoint_steps", [])) != steps:
        problems.append(f"{expected.run_name}: config.json checkpoint_steps are not the pre-registered schedule")
    if run_complete.get("final_step") != steps[-1] or list(run_complete.get("checkpoint_steps", [])) != steps:
        problems.append(f"{expected.run_name}: run_complete.json is not the pre-registered {len(steps)}-checkpoint, "
                        f"{steps[-1]}-step run (final_step {run_complete.get('final_step')})")
    if [r["step"] for r in behaviour] != steps:
        problems.append(f"{expected.run_name}: behaviour checkpoints differ from the pre-registered schedule")
    lacking = sorted({key for r in behaviour for key in REQUIRED_BEHAVIOUR_KEYS if key not in r})
    if lacking:
        problems.append(f"{expected.run_name}: behaviour records lack {lacking}")
    if "dataset_metadata" not in config:
        problems.append(f"{expected.run_name}: config.json has no dataset_metadata (cannot pair with the 07 twin)")
    if problems:
        return None, problems
    return LoadedRun(expected, config, run_complete, behaviour, geometry_paths), []


PAIRING_IGNORED_METADATA_KEYS = ("vocabulary",)


def check_and_load_twin(twin_root: Path, run: LoadedRun) -> tuple[LoadedTwin | None, list[str]]:
    """The pre-registration 07 twin of a run, with the pairing checks: identical dataset metadata (labels, held-out
    edges, walk seeds), both comparison checkpoints present, not a smoke run."""
    topology, seed = run.expected.topology, run.expected.seed
    directory = Path(twin_root) / f"{topology}_seed{seed}"
    per_model_path = Path(twin_root) / "preregistered_summary" / "per_model" / f"{topology}_seed{seed}.json"
    name = f"07 twin {topology}_seed{seed}"
    missing = [file for file in TWIN_FILES if not (directory / file).is_file()]
    if not per_model_path.is_file():
        missing.append(str(per_model_path.relative_to(twin_root)))
    if missing:
        return None, [f"{name}: missing {missing} under {twin_root}"]
    metadata = json.loads((directory / "dataset_metadata.json").read_text())
    run_summary = json.loads((directory / "run_summary.json").read_text())
    records = {int(r["step"]): r for r in read_jsonl(directory / "evaluation_records.jsonl")}
    per_model = json.loads(per_model_path.read_text())
    problems = []
    ours = run.config["dataset_metadata"]
    differing = sorted(key for key in set(ours) & set(metadata)
                       if key not in PAIRING_IGNORED_METADATA_KEYS and _normalised(ours[key]) != _normalised(metadata[key]))
    if differing:
        problems.append(f"{name}: dataset metadata differs from {run.expected.run_name}'s in {differing}: the pairing "
                        "is broken")
    for key in ("held_out_directed_edges", "square_labels", "train_walk_seed"):
        if key not in ours or key not in metadata:
            problems.append(f"{name}: {key!r} missing from one side's dataset metadata")
    if run_summary.get("smoke_test") or (per_model.get("provenance") or {}).get("smoke_test"):
        problems.append(f"{name}: a smoke-test run")
    by_step = {int(entry["step"]): entry for entry in per_model.get("primary_site_by_checkpoint", [])}
    for step in TWIN_COMPARISON_STEPS.values():
        if step not in records:
            problems.append(f"{name}: no evaluation record at step {step}")
        if step not in by_step:
            problems.append(f"{name}: no primary-site statistics at step {step} in {per_model_path.name}")
    if problems:
        return None, problems
    return LoadedTwin(topology, seed, directory, metadata, records, run_summary, per_model, per_model_path,
                      [directory / file for file in TWIN_FILES] + [per_model_path]), []


# ------------------------------------------------------------------------------------------------ per-run summary

def load_geometry(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as arrays:
        sites = [str(s) for s in arrays["site_names"]]
        if tuple(sites) != SITES:
            raise BoardLoraInputError(f"{path}: site_names {sites} are not the 13 residual sites")
        out = {}
        for key in (PRIMARY_REPRESENTATION, ISOLATED_REPRESENTATION, LOCATION_REPRESENTATION):
            values = np.asarray(arrays[key], dtype=np.float64)
            if values.shape[:2] != (NUM_SITES, 64):
                raise BoardLoraInputError(f"{path}: {key} has shape {values.shape}, expected (13, 64, d)")
            out[key] = values
        return out


def _inference_rule(analysis: dict) -> dict:
    return dict(edge_accuracy_threshold=float(analysis["held_out_edge_inferred_threshold"]),
                class_inferred_fraction=float(analysis["held_out_class_inferred_fraction"]))


def held_out_inference(record: dict, metadata: dict, analysis: dict) -> dict:
    return held_out_edge_inference(record, metadata["held_out_directed_edges"],
                                   int(metadata["num_test_walks_per_held_out_directed_edge"]),
                                   int(metadata["board_size"]) ** 2, **_inference_rule(analysis),
                                   significance_level=float(analysis["significance_level"]))


def mid_path_held_out_inference(record: dict, metadata: dict, analysis: dict) -> dict:
    return mid_path_inference(record, metadata["held_out_directed_edges"],
                              int(metadata["num_test_walks_per_held_out_directed_edge"]),
                              int(metadata["board_size"]) ** 2, **_inference_rule(analysis),
                              significance_level=float(analysis["significance_level"]))


def _paired(function, *args, **kwargs) -> dict | None:
    try:
        return function(*args, **kwargs)
    except ValueError as error:  # a square never observed: no statistic (reported, counts as not selected)
        return {"error": str(error)}


def _step0_corrected(selected: bool, paired) -> bool:
    return bool(not isinstance(paired, dict) and step0_corrected_selected(selected, paired))


def _to_dict(paired):
    return paired if isinstance(paired, dict) else paired.to_dict()


def _local_structure(values: np.ndarray, topology: str, board_size: int) -> dict:
    if not np.all(np.isfinite(values)):
        return {"error": "a square was never observed (NaN row)"}
    return local_structure_summary(values, topology, board_size)


def summarize_board_lora_run(run: LoadedRun, candidates: tuple[str, ...], analysis: dict = ANALYSIS) -> dict:
    """Every per-model quantity of sections 4.1-4.6 for one run (keys mirror pre-registrations 02 / 07)."""
    topology, seed, steps = run.expected.topology, run.expected.seed, list(run.expected.checkpoint_steps)
    metadata = run.config["dataset_metadata"]
    board_size = int(metadata["board_size"])
    primary_index, embedding_index = SITES.index(PRIMARY_SITE), SITES.index(EMBEDDING_SITE)
    final_step = steps[-1]

    def statistics(values: np.ndarray, step: int, stream: int) -> dict:
        return site_statistics(values, topology, board_size, candidates, analysis, analysis_rng(analysis, topology, seed, step, stream))

    # Q1 / Q2: primary site (L7) and the embedding site at every checkpoint, walk-context representation
    primary_by_checkpoint, embedding_by_checkpoint, geometry_cache = [], [], {}
    for step in steps:
        geometry = load_geometry(run.geometry_paths[step])
        if step in (steps[0], final_step):
            geometry_cache[step] = geometry
        walk = geometry[PRIMARY_REPRESENTATION]
        primary_by_checkpoint.append({"step": step, **statistics(walk[primary_index], step, primary_index)})
        embedding_by_checkpoint.append({"step": step, **statistics(walk[embedding_index], step, embedding_index)})
    step0, final = geometry_cache[steps[0]], geometry_cache[final_step]

    # every site at step 0 and step 3,000, all three representations (the step-0 value is the context-mixing baseline)
    all_sites: dict[str, dict] = {}
    for representation, offset in ((PRIMARY_REPRESENTATION, 0), (ISOLATED_REPRESENTATION, ISOLATED_STREAM_OFFSET),
                                   (LOCATION_REPRESENTATION, LOCATION_STREAM_OFFSET)):
        by_site = {}
        for site_index, site in enumerate(SITES):
            if representation == LOCATION_REPRESENTATION and site == EMBEDDING_SITE:
                continue
            entries = {}
            for step, geometry in ((steps[0], step0), (final_step, final)):
                if representation == PRIMARY_REPRESENTATION and site_index in (primary_index, embedding_index):
                    source = primary_by_checkpoint if site_index == primary_index else embedding_by_checkpoint
                    entries[str(step)] = {k: v for k, v in source[steps.index(step)].items() if k != "step"}
                else:
                    entries[str(step)] = statistics(geometry[representation][site_index], step, site_index + offset)
            by_site[site] = entries
        all_sites[representation] = by_site

    behaviour = run.behaviour
    accuracy_steps, accuracy_ok = accuracy_flags(behaviour, float(analysis["accuracy_step_threshold"]))
    if accuracy_steps != steps:
        raise BoardLoraInputError(f"{run.expected.run_name}: behaviour checkpoints differ from the schedule")
    final_record = behaviour[-1]
    valid = final_record["validation_destination_accuracy"] >= float(analysis["behavioural_validity_threshold"])
    forced_ok = [r.get("validation_destination_forced_choice_accuracy", 0.0) >= float(analysis["accuracy_step_threshold"])
                 for r in behaviour]
    final_primary = primary_by_checkpoint[-1]

    # step-0-corrected criterion at L7 (section 3.2, secondary), walk-context representation
    resampling = dict(num_bootstrap_resamples=int(analysis["num_node_bootstrap_resamples"]),
                      confidence_level=float(analysis["bootstrap_confidence_level"]))
    primary_final, primary_step0 = final[PRIMARY_REPRESENTATION][primary_index], step0[PRIMARY_REPRESENTATION][primary_index]
    paired_margin = _paired(paired_step0_margin_difference, primary_final, primary_step0, board_size, topology, candidates,
                            rng=analysis_rng(analysis, topology, seed, final_step, primary_index + PAIRED_MARGIN_STREAM_OFFSET),
                            **resampling)
    step0_corrected = {"paired_step0_margin": _to_dict(paired_margin),
                       "step0_corrected_selected": _step0_corrected(bool(final_primary["selected"]) and valid, paired_margin)}
    if topology in SEAM_PARTNER:
        paired_seam = _paired(paired_step0_seam_difference, primary_final, primary_step0, board_size, topology,
                              SEAM_PARTNER[topology],
                              rng=analysis_rng(analysis, topology, seed, final_step, primary_index + PAIRED_SEAM_STREAM_OFFSET),
                              **resampling)
        step0_corrected.update(paired_step0_seam=_to_dict(paired_seam), step0_corrected_seam_selected=_step0_corrected(
            bool(final_primary["seam_selected"]) and valid, paired_seam))

    # location representation (section 3.3): pre-registration 07 section 4.7 at every block output
    location = {}
    for site_index, site in enumerate(SITES):
        if site == EMBEDDING_SITE:
            continue
        stream = LOCATION_STREAM_OFFSET + site_index
        final_statistics = all_sites[LOCATION_REPRESENTATION][site][str(final_step)]
        values_final, values_step0 = final[LOCATION_REPRESENTATION][site_index], step0[LOCATION_REPRESENTATION][site_index]
        paired = _paired(paired_step0_margin_difference, values_final, values_step0, board_size, topology, candidates,
                         rng=analysis_rng(analysis, topology, seed, final_step, stream + PAIRED_MARGIN_STREAM_OFFSET), **resampling)
        entry = {"final_statistics": final_statistics, "paired_step0_margin": _to_dict(paired),
                 "location_selected": _step0_corrected(bool(final_statistics.get("selected")) and valid, paired)}
        if topology in SEAM_PARTNER:
            paired_seam = _paired(paired_step0_seam_difference, values_final, values_step0, board_size, topology,
                                  SEAM_PARTNER[topology],
                                  rng=analysis_rng(analysis, topology, seed, final_step, stream + PAIRED_SEAM_STREAM_OFFSET),
                                  **resampling)
            entry["paired_step0_seam"] = _to_dict(paired_seam)
            entry["location_seam_selected"] = _step0_corrected(bool(final_statistics.get("seam_selected")) and valid, paired_seam)
        location[site] = entry

    # Q3: held-out tests at every checkpoint (step 3,000 primary)
    inference_by_step = [held_out_inference(record, metadata, analysis) for record in behaviour]
    mid_path_by_step = [mid_path_held_out_inference(record, metadata, analysis) for record in behaviour]
    inference_steps = {c: first_persistent_step(steps, [e[c]["inferred"] for e in inference_by_step])
                       for c in ("seam", "non_seam") if inference_by_step[-1][c] is not None}
    mid_path_steps = {c: first_persistent_step(steps, [e[c]["inferred"] for e in mid_path_by_step])
                      for c in ("seam", "non_seam") if mid_path_by_step[-1][c] is not None}
    held_out = metadata["held_out_directed_edges"]
    forced_k1 = {"held_out_edge_run_length_1_correct_and_total_by_directed_edge":
                 final_record["held_out_edge_forced_choice_run_length_1_correct_and_total_by_directed_edge"]}

    formation_step = first_persistent_step(steps, [bool(r["selected"]) for r in primary_by_checkpoint])
    accuracy_step = first_persistent_step(steps, accuracy_ok)
    seam_formation_step = (first_persistent_step(steps, [bool(r["seam_selected"]) for r in primary_by_checkpoint])
                           if topology in SEAM_PARTNER else None)
    inference_step = inference_steps.get("non_seam")
    perplexities = [r.get("wikitext2_validation_perplexity") for r in behaviour]

    return {
        "run_name": run.expected.run_name,
        "topology": topology,
        "seed": seed,
        "method": run.expected.method_name,
        "provenance": run.config.get("provenance"),
        "primary_site": PRIMARY_SITE,
        "checkpoint_steps": steps,
        "valid": bool(valid),
        "final_validation_destination_accuracy": final_record["validation_destination_accuracy"],
        "final_validation_destination_forced_choice_accuracy": final_record.get("validation_destination_forced_choice_accuracy"),
        "q1": {
            "selected": bool(final_primary["selected"]) and valid,
            "related": bool(final_primary["related"]) and valid,
            "seam_selected": (bool(final_primary["seam_selected"]) and valid) if topology in SEAM_PARTNER else None,
            "argmax_class": final_primary.get("argmax_class"),
            "final_primary_site_statistics": final_primary,
        },
        "q2": {
            "formation_step": formation_step,
            "accuracy_step": accuracy_step,
            "order": classify_order(formation_step, accuracy_step),
            "log10_lag": log10_lag(formation_step, accuracy_step),
            "seam_formation_step": seam_formation_step,
            "seam_order": classify_order(seam_formation_step, accuracy_step),
            "formation_first_crossing_step": first_crossing_step(steps, [bool(r["selected"]) for r in primary_by_checkpoint]),
            "accuracy_first_crossing_step": first_crossing_step(steps, accuracy_ok),
            "relatedness_onset_step": first_persistent_step(steps, [bool(r["related"]) for r in primary_by_checkpoint]),
            "held_out_inference_steps": inference_steps,
            "secondary_forced_choice_accuracy_step": first_persistent_step(steps, forced_ok),
        },
        "q3": {**inference_by_step[-1], "valid": bool(valid)},
        "homology_final_primary_site": None,  # not part of pre-registration 10 (interpretation choice 7)
        "map_forcing": {  # pre-registration 07's per-model additions, same keys (map_forcing_topology_levels reads them)
            "mid_path": {**mid_path_by_step[-1], "valid": bool(valid)},
            "mid_path_inferred_steps": mid_path_steps,
            "single_move_final_move_test": single_move_inference(final_record, held_out, **_inference_rule(analysis)),
            "inference_step_non_seam": inference_step,
            "inference_order": classify_order(inference_step, accuracy_step),
            "location_sites": location,
        },
        "forced_choice_secondary": {
            "single_move_final_move_test": single_move_inference(forced_k1, held_out, **_inference_rule(analysis)),
            "class_walk_accuracy": {key: final_record.get(key) for key in sorted(final_record)
                                    if key.startswith("held_out_") and key.endswith("edge_forced_choice_accuracy")},
        },
        "step0_corrected_primary_site": step0_corrected,
        "primary_site_by_checkpoint": primary_by_checkpoint,
        "embedding_site_by_checkpoint": embedding_by_checkpoint,
        "all_sites_step0_and_final": all_sites,
        "local_structure_walk_context": {
            str(step): {site: _local_structure(geometry[PRIMARY_REPRESENTATION][index], topology, board_size)
                        for index, site in enumerate(SITES)}
            for step, geometry in ((steps[0], step0), (final_step, final))},
        "forgetting": {"wikitext2_validation_perplexity_by_checkpoint": dict(zip(map(str, steps), perplexities)),
                       "final_over_step0_ratio": (perplexities[-1] / perplexities[0]
                                                  if perplexities[0] and perplexities[-1] is not None else None)},
    }


# ------------------------------------------------------------------------------------------------ per-method outcomes

def summarize_method(models: dict[str, dict], topologies: list[str], candidates: tuple[str, ...], analysis: dict = ANALYSIS) -> dict:
    """D1-D3 for one method; `models` is topology -> per-model summary (one seed each)."""
    per_topology = {t: {**summarize_topology([models.get(t)]), **map_forcing_topology_levels([models.get(t)], t)}
                    for t in topologies}
    present = [m for m in models.values() if m is not None]
    glued_valid = [m for m in present if m["topology"] in GLUED_TOPOLOGIES and m["valid"]]
    q2_rule = dict(minimum_models=int(analysis["q2_minimum_models_with_both_steps"]),
                   significance_level=float(analysis["q2_sign_test_significance_level"]))
    cross_tab = {"seam_inferred_and_seam_pair_selected": 0, "seam_inferred_only": 0, "seam_pair_selected_only": 0,
                 "neither": 0}
    for model in present:
        if model["topology"] not in GLUED_TOPOLOGIES:
            continue
        inferred = bool(model["valid"] and model["q3"]["seam"] and model["q3"]["seam"]["inferred"])
        selected = bool(model["q1"]["seam_selected"])
        key = ("seam_inferred_and_seam_pair_selected" if inferred and selected else "seam_inferred_only" if inferred
               else "seam_pair_selected_only" if selected else "neither")
        cross_tab[key] += 1
    return {
        "per_topology": per_topology,
        "q1_outcome": classify_q1_outcome(per_topology),
        "q2": classify_q2_outcome([m["q2"]["order"] for m in present], **q2_rule),
        "q2_secondary_seam_formation": classify_q2_outcome(
            [m["q2"]["seam_order"] for m in present if m["topology"] in GLUED_TOPOLOGIES], **q2_rule),
        "q2_secondary_inference_step": classify_q2_outcome([m["map_forcing"]["inference_order"] for m in present], **q2_rule),
        "q3": classify_q3_outcome({t: {"non_seam_level": row["non_seam_level"], "seam_level": row["seam_inference_level"]}
                                   for t, row in per_topology.items()}),
        "q3_secondary_mid_path": classify_q3_outcome({t: {"non_seam_level": row["mid_path_non_seam_level"],
                                                          "seam_level": row["mid_path_seam_level"]}
                                                      for t, row in per_topology.items()}),
        "q3_seam_vs_non_seam_fisher": seam_vs_non_seam_fisher_test(
            [e["inferred"] for m in glued_valid for e in m["q3"]["seam"]["edges"]],
            [e["inferred"] for m in glued_valid for e in m["q3"]["non_seam"]["edges"]]),
        "q3_secondary_seam_inferred_vs_seam_pair_selected": cross_tab,
        "step0_corrected_primary_site": {t: models[t]["step0_corrected_primary_site"] for t in topologies if t in models},
        "confusion_matrix_final_primary_site": mean_confusion_matrix({(t, m["seed"]): m for t, m in models.items()},
                                                                     topologies, list(candidates)),
    }


# ------------------------------------------------------------------------------------------------ Q4' and Q5

def _inferred_count(inference: dict, valid: bool) -> int:
    return count_inferred_edges(inference) if valid else 0


def _seam_inferred(inference: dict, valid: bool) -> bool | None:
    return None if inference.get("seam") is None else bool(valid and inference["seam"]["inferred"])


def _margin(statistics: dict) -> float | None:
    return (statistics.get("global") or {}).get("margin")


def twin_side(twin: LoadedTwin, step: int, analysis: dict = ANALYSIS) -> dict:
    record = twin.records_by_step[step]
    valid = record["validation_destination_accuracy"] >= float(analysis["behavioural_validity_threshold"])
    embedding = next(e for e in twin.per_model["primary_site_by_checkpoint"] if int(e["step"]) == step)
    return {"step": step, "valid": bool(valid), "final_move": held_out_inference(record, twin.metadata, analysis),
            "mid_path": mid_path_held_out_inference(record, twin.metadata, analysis), "embedding": embedding,
            "primary": embedding}  # 07's primary site is the embedding site


def model_side(model: dict) -> dict:
    return {"step": model["checkpoint_steps"][-1], "valid": model["valid"], "final_move": model["q3"],
            "mid_path": model["map_forcing"]["mid_path"], "embedding": model["embedding_site_by_checkpoint"][-1],
            "primary": model["primary_site_by_checkpoint"][-1]}


def paired_contrast(pairs: dict[str, tuple[dict, dict]], significance_level: float = 0.05) -> dict:
    """Section 4.4's differences (first minus second) per topology, the sign tests over the pairs and McNemar over the
    paired undirected edges. `pairs`: topology -> (side A, side B) from model_side / twin_side."""
    rows, final_flags, mid_flags = [], ([], []), ([], [])
    diffs = {"inferred_edges": [], "mid_path_inferred_edges": [], "embedding_margin": [], "primary_vs_primary_margin": []}
    for topology, (a, b) in pairs.items():
        for test, flags in (("final_move", final_flags), ("mid_path", mid_flags)):
            a_edges, b_edges = inferred_flags_by_edge(a[test]), inferred_flags_by_edge(b[test])
            if set(a_edges) != set(b_edges):
                raise BoardLoraInputError(f"{topology}: held-out edges differ between the paired models ({test})")
            for edge in sorted(a_edges):
                flags[0].append(a_edges[edge])
                flags[1].append(b_edges[edge])
        a_count, b_count = _inferred_count(a["final_move"], a["valid"]), _inferred_count(b["final_move"], b["valid"])
        a_mid, b_mid = _inferred_count(a["mid_path"], a["valid"]), _inferred_count(b["mid_path"], b["valid"])
        a_embed, b_embed = _margin(a["embedding"]), _margin(b["embedding"])
        a_primary, b_primary = _margin(a["primary"]), _margin(b["primary"])
        row = {
            "topology": topology, "steps": [a["step"], b["step"]], "valid": [a["valid"], b["valid"]],
            "inferred_edges": [a_count, b_count], "mid_path_inferred_edges": [a_mid, b_mid],
            "seam_class_inferred": [_seam_inferred(a["final_move"], a["valid"]), _seam_inferred(b["final_move"], b["valid"])],
            "mid_path_seam_class_inferred": [_seam_inferred(a["mid_path"], a["valid"]), _seam_inferred(b["mid_path"], b["valid"])],
            "embedding_margin": [a_embed, b_embed],
            "embedding_selected": [bool(a["embedding"].get("selected")) and a["valid"], bool(b["embedding"].get("selected")) and b["valid"]],
            "embedding_seam_pair_selected": ([bool(a["embedding"].get("seam_selected")) and a["valid"],
                                              bool(b["embedding"].get("seam_selected")) and b["valid"]]
                                             if topology in SEAM_PARTNER else None),
            "primary_vs_primary_margin": [a_primary, b_primary],
        }
        diffs["inferred_edges"].append(a_count - b_count)
        diffs["mid_path_inferred_edges"].append(a_mid - b_mid)
        diffs["embedding_margin"].append(None if a_embed is None or b_embed is None else a_embed - b_embed)
        diffs["primary_vs_primary_margin"].append(None if a_primary is None or b_primary is None else a_primary - b_primary)
        rows.append(row)
    return {"pairs": rows, "differences": diffs,
            "sign_tests": {key: paired_sign_test(values, significance_level) for key, values in diffs.items()},
            "mcnemar_final_move_edges": exact_mcnemar_test(*final_flags),
            "mcnemar_mid_path_edges": exact_mcnemar_test(*mid_flags)}


def pretraining_claim(q4_by_method: dict[str, dict], num_pairs: int) -> dict:
    """Section 4.4: 'pretraining increases held-out inference' only with all pairs in one direction for BOTH methods
    (5 of 5 at seed 0; labelled not significant at 0.05). Mirror rule for decreases."""
    tests = {method: q4["sign_tests"]["inferred_edges"] for method, q4 in q4_by_method.items()}
    complete = all(t["num_pairs"] == num_pairs for t in tests.values()) and len(tests) == len(METHOD_ORDER)
    if complete and all(t["increases"] == num_pairs for t in tests.values()):
        outcome = "PRETRAINING_INCREASES_HELD_OUT_INFERENCE"
    elif complete and all(t["decreases"] == num_pairs for t in tests.values()):
        outcome = "PRETRAINING_DECREASES_HELD_OUT_INFERENCE"
    else:
        outcome = "NO_CONSISTENT_PAIRED_CHANGE"
    return {"outcome": outcome, "rule": f"all {num_pairs} pairs in one direction for both methods",
            "label": "descriptive: with 5 pairs the two-sided exact sign test cannot reach p < 0.05 (5 of 5 gives "
                     "p = 0.0625); not significant at 0.05",
            "per_method": {m: {"increases": t["increases"], "decreases": t["decreases"], "ties": t["ties"],
                               "sign_test_p_value": t["sign_test_p_value"]} for m, t in tests.items()}}


# ------------------------------------------------------------------------------------------------ provenance

def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False)


def main_launch_records(run_names: set[str], records_dir: Path = LAUNCH_RECORDS_DIR) -> list[Path]:
    """Non-smoke launch records whose runs include every expected run."""
    found = []
    for path in sorted(Path(records_dir).glob("*.json")):
        if path.stem.endswith(SMOKE_TEST_SUFFIX):
            continue
        record = json.loads(path.read_text())
        if not record.get("smoke_test") and run_names <= {r.get("run_name") for r in record.get("runs", [])}:
            found.append(path)
    return found


def provenance_flags(runs: dict[str, LoadedRun], grid: dict, records_dir: Path = LAUNCH_RECORDS_DIR) -> tuple[dict, list[dict], list[Path]]:
    """Section 5 Reporting: 10 runs, no smoke test, `preregistered: true`, one commit, a clean tree, one device type;
    plus: the runs' commit descends from the freeze tag and equals the launch record's. Reported as flags (smoke runs
    refuse per run)."""
    provenance = {name: (r.config.get("provenance") or {}) for name, r in runs.items()}
    commits = sorted({p.get("git_commit") for p in provenance.values()} - {None})
    dirty = sorted(name for name, p in provenance.items() if p.get("git_tree_dirty"))
    devices = sorted({str((p.get("modal") or {}).get("gpu_name")) for p in provenance.values()})
    descends = {}
    for commit in commits:
        result = _git("merge-base", "--is-ancestor", FROZEN_TAG, commit)
        descends[commit] = {0: True, 1: False}.get(result.returncode)
    records = main_launch_records(set(runs), records_dir)
    launch = {}
    for path in records:
        record = json.loads(path.read_text())
        statuses = {r.get("run_name"): r.get("status") for r in record.get("results", []) if r.get("run_name") in runs}
        launch[_display(path)] = {"git_commit": record.get("git_commit"), "status": record.get("status"),
                                  "runs_without_completed_result": sorted(n for n in runs if statuses.get(n) != "completed")}
    check = {"num_runs": len(runs), "run_commits": commits, "one_commit": len(commits) == 1,
             "runs_with_dirty_tree": dirty, "no_smoke_runs": True, "grid_preregistered": grid.get("preregistered") is True,
             "device_types": devices, "one_device_type": len(devices) == 1,
             "run_commit_descends_from_freeze_tag": descends, "launch_records": launch}
    flags = []
    if len(records) != 1:
        flags.append({"code": "launch_record", "message": f"{len(records)} non-smoke launch records cover these runs "
                      f"(expected 1): {[_display(p) for p in records]}"})
    for name, info in launch.items():
        if info["git_commit"] not in commits or len(commits) != 1:
            flags.append({"code": "launch_record_commit", "message": f"{name} commit {info['git_commit']} vs run commits {commits}"})
        if info["runs_without_completed_result"]:
            flags.append({"code": "launch_record_status", "message": f"{name} (status {info['status']!r}) has no "
                          f"`completed` result for {info['runs_without_completed_result']} (e.g. a detached launch "
                          "whose client closed; the runs' own files were checked)"})
    if len(commits) != 1:
        flags.append({"code": "provenance_commits", "message": f"the runs come from {len(commits)} commits: {commits}"})
    if dirty:
        flags.append({"code": "provenance_dirty_tree", "message": f"runs launched from a dirty tree: {dirty}"})
    if len(devices) != 1:
        flags.append({"code": "provenance_devices", "message": f"the runs used {len(devices)} device types: {devices}"})
    if not check["grid_preregistered"]:
        flags.append({"code": "grid_not_preregistered", "message": "configs/board_lora_run_grid.yaml lacks `preregistered: true`"})
    for commit, ok in descends.items():
        if ok is not True:
            flags.append({"code": "provenance_freeze_tag", "message": f"run commit {commit} "
                          f"{'does not descend' if ok is False else 'could not be checked against'} {FROZEN_TAG}"})
    return check, flags, records


def _display(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ------------------------------------------------------------------------------------------------ the analysis

def run_board_lora_analysis(runs_root: Path = DEFAULT_RUNS_ROOT, twin_root: Path = DEFAULT_TWIN_ROOT,
                            grid_path: Path = DEFAULT_GRID_PATH, twin_config_path: Path = DEFAULT_TWIN_CONFIG_PATH,
                            provenance: dict | None = None, analysis: dict = ANALYSIS,
                            launch_records_dir: Path | None = None) -> dict:
    """Load and check every input (refusing with BoardLoraInputError), then compute sections 4-5."""
    runs_root, twin_root = Path(runs_root), Path(twin_root)
    expected, grid = expected_runs(grid_path)
    candidates = candidate_topologies(twin_config_path)
    runs, twins, problems = {}, {}, []
    for run in expected:
        loaded, run_problems = check_and_load_run(runs_root, run)
        problems += run_problems
        if loaded is None:
            continue
        runs[run.run_name] = loaded
        if (run.topology, run.seed) not in twins:
            twin, twin_problems = check_and_load_twin(twin_root, loaded)
            problems += twin_problems
            if twin is not None:
                twins[(run.topology, run.seed)] = twin
    if problems:
        raise BoardLoraInputError("Refusing to analyse (pre-registration 10): "
                                  f"{len(problems)} input problem(s):\n  " + "\n  ".join(problems))
    provenance_check, flags, launch_records = provenance_flags(
        runs, grid, LAUNCH_RECORDS_DIR if launch_records_dir is None else launch_records_dir)

    topologies = list(dict.fromkeys(run.topology for run in expected))
    models = {name: summarize_board_lora_run(run, candidates, analysis) for name, run in runs.items()}
    by_method = {method: {m["topology"]: m for m in models.values() if m["method"] == method} for method in METHOD_ORDER}
    per_method = {method: summarize_method(by_method[method], topologies, candidates, analysis) for method in METHOD_ORDER}
    q2_rule = dict(minimum_models=int(analysis["q2_minimum_models_with_both_steps"]),
                   significance_level=float(analysis["q2_sign_test_significance_level"]))
    selected_at_step0 = sorted(name for name, m in models.items() if m["primary_site_by_checkpoint"][0]["selected"])

    q4 = {}
    for label, step in TWIN_COMPARISON_STEPS.items():
        by_method_q4 = {}
        for method in METHOD_ORDER:
            pairs = {t: (model_side(m), twin_side(twins[(t, m["seed"])], step, analysis)) for t, m in by_method[method].items()}
            by_method_q4[method] = paired_contrast(pairs, float(analysis.get("q4_sign_test_significance_level", 0.05)))
        q4[label] = {"twin_step": step, "by_method": by_method_q4,
                     "claim": pretraining_claim(by_method_q4, num_pairs=len(topologies))}
    q5 = paired_contrast({t: (model_side(by_method["lora16"][t]), model_side(by_method["full"][t]))
                          for t in topologies if t in by_method["lora16"] and t in by_method["full"]})

    invalid = sorted(name for name, m in models.items() if not m["valid"])
    if invalid:
        flags.append({"code": "behavioural_validity", "message": f"final seen-move accuracy < 0.90 (reported with the "
                      f"flag next to the geometry; no learning-rate contingency within this budget): {invalid}"})
    if len(selected_at_step0) > 1:
        flags.append({"code": "step0_sanity_check_failed", "message": f"{len(selected_at_step0)} models are SELECTED at "
                      "step 0 at the primary site (more than 1): a pipeline problem; investigate before interpreting"})
    input_files = ([runs_root / name / file for name in sorted(runs) for file in RUN_FILES]
                   + [path for name in sorted(runs) for path in runs[name].geometry_paths.values()]
                   + [path for key in sorted(twins) for path in twins[key].input_files]
                   + [Path(grid_path), Path(twin_config_path)] + launch_records)
    return {
        "preregistration": PREREGISTRATION, "frozen_tag": FROZEN_TAG,
        "runs_root": _display(runs_root), "twin_root": _display(twin_root), "provenance": provenance or {},
        "provenance_check": provenance_check, "analysis": analysis, "primary_site": PRIMARY_SITE,
        "embedding_site": EMBEDDING_SITE, "primary_step": max(max(r.expected.checkpoint_steps) for r in runs.values()),
        "candidate_topologies": list(candidates), "num_runs": len(runs),
        "per_method": per_method,
        "q2_pooled_over_methods_descriptive": classify_q2_outcome([m["q2"]["order"] for m in models.values()], **q2_rule),
        "step0_sanity_check": {"models_selected_at_step_0": selected_at_step0,
                               "flag_pipeline_problem": len(selected_at_step0) > 1},
        "q4_pretrained_vs_from_scratch": q4,
        "q5_lora_minus_full": q5,
        "models": models,
        "flags": flags,
        "interpretation_choices": list(INTERPRETATION_CHOICES),
        "input_files": [{"path": _display(path), "sha256": sha256_of_file(path)} for path in input_files],
    }


# ------------------------------------------------------------------------------------------------ report

def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(_fmt(cell) for cell in row) + " |" for row in rows])


def _short(site: str) -> str:
    from src.analysis.extract_concept_token_activations import short_site_label

    return short_site_label(site)


def render_report(result: dict) -> str:
    lines = [f"# Pre-registration 10: pre-registered analysis (board maps with LoRA on GPT-2 small)", "",
             f"Frozen document: `{result['preregistration']}` (tag `{result['frozen_tag']}`). Runs: {result['num_runs']} "
             f"from `{result['runs_root']}`; twins: pre-registration 07 from `{result['twin_root']}`. Primary: step "
             f"{result['primary_step']} at {_short(result['primary_site'])} (`{result['primary_site']}`), walk-context "
             "square representation. Inputs and their sha256: decision.json.", ""]
    if result["step0_sanity_check"]["flag_pipeline_problem"]:
        lines += ["**STEP-0 SANITY CHECK FAILED: more than 1 model is SELECTED at step 0; the outcomes below are NOT TO "
                  "BE INTERPRETED until the pipeline is investigated.**", ""]
    check = result["provenance_check"]
    lines += ["## Provenance (section 5, Reporting)", "",
              f"- runs: {check['num_runs']}; one commit: {_fmt(check['one_commit'])} ({check['run_commits']}); dirty-tree "
              f"runs: {check['runs_with_dirty_tree'] or 'none'}; grid preregistered: {_fmt(check['grid_preregistered'])}; "
              f"device types: {check['device_types']}; descends from {result['frozen_tag']}: "
              f"{check['run_commit_descends_from_freeze_tag']}",
              f"- analysis run from commit {(result['provenance'] or {}).get('git_commit')} (dirty tree allowed by flag: "
              f"{_fmt((result['provenance'] or {}).get('allow_dirty_tree_flag'))})", ""]
    for method in METHOD_ORDER:
        block = result["per_method"][method]
        models = {m["topology"]: m for m in result["models"].values() if m["method"] == method}
        lines += [f"## {method}", "",
                  f"**D1 (Q1) outcome: {block['q1_outcome']}** | **D2 (Q2): {block['q2']['outcome']}** "
                  f"(counts {block['q2']['counts']}; 02's minimum of 6 models) | **D3 (Q3): GPT-2 infers held-out "
                  f"edges = {_fmt(block['q3']['infers_non_seam_edges'])}, infers seam-crossing edges = "
                  f"{_fmt(block['q3']['infers_seam_edges'])}**", ""]
        rows = []
        for topology, row in block["per_topology"].items():
            model = models.get(topology)
            rows.append([topology, row["valid_level"], row["global_level"], row["seam_level"], row["related_level"],
                         ", ".join(map(str, row["argmax_classes"])), row["non_seam_level"], row["seam_inference_level"],
                         None if model is None else model["q2"]["formation_step"],
                         None if model is None else model["q2"]["accuracy_step"],
                         None if model is None else model["q2"]["order"],
                         None if model is None else model["step0_corrected_primary_site"]["step0_corrected_selected"]])
        lines += _table(["topology", "valid", "L7 SELECTED", "seam-pair SELECTED", "related", "argmax class",
                         "non-seam INFERRED", "seam INFERRED", "formation step F", "accuracy step A", "order",
                         "L7 step-0-corrected"], rows)
        lines += ["", f"- Secondary: mid-path D3 {block['q3_secondary_mid_path']}; inference-step order "
                      f"{block['q2_secondary_inference_step']['outcome']} {block['q2_secondary_inference_step']['counts']}; "
                      f"seam formation order {block['q2_secondary_seam_formation']['outcome']}",
                  f"- Seam vs non-seam (Fisher): {block['q3_seam_vs_non_seam_fisher']}",
                  f"- Seam INFERRED vs seam-pair SELECTED (glued models): {block['q3_secondary_seam_inferred_vs_seam_pair_selected']}",
                  ""]
        rows = []
        for topology in block["per_topology"]:
            model = models.get(topology)
            if model is None:
                continue
            stats = model["all_sites_step0_and_final"]
            final_key = str(model["checkpoint_steps"][-1])
            selected = {rep: [_short(s) for s, e in by_site.items() if e[final_key].get("selected")]
                        for rep, by_site in stats.items()}
            step0_selected = [_short(s) for s, e in stats[PRIMARY_REPRESENTATION].items() if e["0"].get("selected")]
            location = [_short(s) for s, e in model["map_forcing"]["location_sites"].items() if e["location_selected"]]
            rows.append([topology, ", ".join(selected[PRIMARY_REPRESENTATION]) or "-", ", ".join(step0_selected) or "-",
                         ", ".join(selected[ISOLATED_REPRESENTATION]) or "-", ", ".join(location) or "-",
                         model["forgetting"]["final_over_step0_ratio"]])
        lines += _table(["topology", "walk-context SELECTED sites (step 3,000)", "walk-context SELECTED at step 0",
                         "isolated-context SELECTED sites", "LOCATION-SELECTED sites (step-0 corrected)",
                         "WikiText ppl ratio (final / step 0)"], rows) + [""]
    lines += ["## Q4' pretrained (this study) vs from scratch (pre-registration 07 twin), section 4.4", ""]
    for label, block in result["q4_pretrained_vs_from_scratch"].items():
        lines += [f"### {label.replace('_', ' ')}: this study's step {result['primary_step']} vs the twin's step "
                  f"{block['twin_step']}", "", f"**Claim: {block['claim']['outcome']}** ({block['claim']['label']})", ""]
        for method in METHOD_ORDER:
            contrast = block["by_method"][method]
            rows = [[r["topology"], r["inferred_edges"], r["mid_path_inferred_edges"], r["seam_class_inferred"],
                     r["embedding_margin"], r["embedding_selected"], r["embedding_seam_pair_selected"],
                     r["primary_vs_primary_margin"], r["valid"]] for r in contrast["pairs"]]
            lines += [f"{method} (each cell: [this study, twin]):", ""]
            lines += _table(["topology", "INFERRED edges", "mid-path INFERRED edges", "seam class INFERRED",
                             "embedding margin M", "embedding SELECTED", "embedding seam-pair SELECTED",
                             "L7 margin vs twin's primary", "valid"], rows)
            tests = contrast["sign_tests"]
            lines += ["", "- sign tests (+/-/=, p): " + "; ".join(
                f"{key} {t['increases']}/{t['decreases']}/{t['ties']}, p = {_fmt(t['sign_test_p_value'])}" for key, t in tests.items()),
                f"- McNemar over paired edges: final-move {contrast['mcnemar_final_move_edges']}; mid-path "
                f"{contrast['mcnemar_mid_path_edges']}", ""]
    q5 = result["q5_lora_minus_full"]
    lines += ["## Q5 LoRA-16 minus full fine-tuning (step 3,000; descriptive), section 4.5", ""]
    lines += _table(["topology", "INFERRED edges [LoRA, full]", "mid-path", "seam class INFERRED", "embedding margin",
                     "L7 margin", "valid"],
                    [[r["topology"], r["inferred_edges"], r["mid_path_inferred_edges"], r["seam_class_inferred"],
                      r["embedding_margin"], r["primary_vs_primary_margin"], r["valid"]] for r in q5["pairs"]])
    lines += ["", "- sign tests (+/-/=, p): " + "; ".join(
        f"{key} {t['increases']}/{t['decreases']}/{t['ties']}, p = {_fmt(t['sign_test_p_value'])}" for key, t in q5["sign_tests"].items()),
        f"- McNemar over paired edges: final-move {q5['mcnemar_final_move_edges']}", "",
        f"D2 pooled over both methods (descriptive, interpretation choice 1): {result['q2_pooled_over_methods_descriptive']}", "",
        f"Step-0 sanity check: {result['step0_sanity_check']}", "", "## Flags", ""]
    lines += [f"- [{f['code']}] {f['message']}" for f in result["flags"]] or ["- none"]
    lines += ["", "## Interpretation choices (made before any result was seen)", ""]
    lines += [f"{i}. {c}" for i, c in enumerate(result["interpretation_choices"], 1)]
    return "\n".join(lines) + "\n"


def write_analysis_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(json_safe(result), indent=1))
    report_path.write_text(render_report(result))
    return json_path, report_path
