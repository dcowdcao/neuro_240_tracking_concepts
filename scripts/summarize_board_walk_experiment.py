"""Pre-registered analysis of the board experiment (docs/preregistration/02_board_manifold_formation.md).

Reads every run directory results/<experiment_name>/<topology>_seed<k>/ named by the config
(run_summary.json, dataset_metadata.json, evaluation_records.jsonl, geometry_metrics.jsonl,
node_representations/step_XXXXXX.npz) and writes results/<experiment_name>/preregistered_summary/:

  per_model/<topology>_seed<k>.json  primary-site RSA statistics at every checkpoint (node-permutation p,
                                     node-bootstrap interval), formation / accuracy steps, held-out-edge
                                     inference, homology readout, all-site statistics at step 0 and final
  experiment_summary.json            per-topology seed aggregates and the Q1 / Q2 / Q3 outcomes (D1-D3)
  outcome_table.md                   the same as tables

Like the run script, it prints only paths, never metric values.

Usage:
  .venv/bin/python scripts/summarize_board_walk_experiment.py --config configs/board_walk_experiment_8x8.yaml
  ... --smoke-test   summarize the *_SMOKE_TEST runs with few permutations (pipeline check only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.board_representation_geometry import (  # noqa: E402
    ground_truth_betti_numbers,
    rsa_selection_statistics,
    seam_pair_statistics,
)
from src.analysis.board_walk_preregistered_decisions import (  # noqa: E402
    GLUED_TOPOLOGIES,
    SEAM_PARTNER,
    accuracy_flags,
    aggregate_over_seeds,
    classify_argmax_candidate,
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
from src.data.board_topologies import SUPPORTED_TOPOLOGIES  # noqa: E402

SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
SMOKE_TEST_NUM_RESAMPLES = 49
DEFAULT_ANALYSIS = {
    "significance_level": 0.01,
    "num_node_permutations": 1000,
    "num_node_bootstrap_resamples": 1000,
    "bootstrap_confidence_level": 0.95,
    "analysis_random_seed": 20261129,
    "accuracy_step_threshold": 0.90,
    "behavioural_validity_threshold": 0.90,
    "held_out_edge_inferred_threshold": 0.5,
    "held_out_class_inferred_fraction": 0.5,
    "q2_minimum_models_with_both_steps": 6,
    "q2_sign_test_significance_level": 0.05,
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_site_representations(run_directory: Path, step: int) -> dict[str, np.ndarray]:
    with np.load(run_directory / "node_representations" / f"step_{step:06d}.npz") as arrays:
        return {key.split("::", 1)[1]: arrays[key] for key in arrays.files if key.startswith("site::")}


def analysis_rng(analysis: dict, topology: str, seed: int, step: int, site_index: int) -> np.random.Generator:
    return np.random.default_rng([int(analysis["analysis_random_seed"]), SUPPORTED_TOPOLOGIES.index(topology), seed, step, site_index])


def site_statistics(representations: np.ndarray, topology: str, board_size: int, candidates: tuple[str, ...], analysis: dict, rng) -> dict:
    """Global RSA selection statistics and (glued topologies) seam-pair statistics, plus the per-model flags."""
    alpha = float(analysis["significance_level"])
    resampling = dict(
        num_permutations=int(analysis["num_node_permutations"]),
        num_bootstrap_resamples=int(analysis["num_node_bootstrap_resamples"]),
        confidence_level=float(analysis["bootstrap_confidence_level"]),
        rng=rng,
    )
    try:
        global_statistics = rsa_selection_statistics(representations, board_size, topology, candidates, **resampling)
    except ValueError as error:  # e.g. a square never visited in the representation walks
        return {"error": str(error), "selected": False, "related": False, "seam_selected": None if topology not in SEAM_PARTNER else False}
    record = {
        "global": global_statistics.to_dict(),
        "selected": global_statistics.own_topology_selected(alpha),
        "related": global_statistics.own_rho_related(alpha),
        "argmax_class": classify_argmax_candidate(topology, global_statistics.argmax_candidate, board_size),
        "seam_selected": None,
    }
    if topology in SEAM_PARTNER:
        seam = seam_pair_statistics(representations, board_size, topology, SEAM_PARTNER[topology], **resampling)
        record["seam"] = seam.to_dict()
        record["seam_selected"] = seam.own_gluing_selected(alpha)
    return record


def homology_readout(geometry_record: dict, site: str, topology: str, expected_fraction: float) -> dict | None:
    site_record = geometry_record["by_site"].get(site, {})
    homology = site_record.get("persistent_homology")
    if homology is None:
        return None
    if abs(float(homology["persistence_threshold_fraction"]) - expected_fraction) > 1e-12:
        raise ValueError(f"homology was computed at threshold {homology['persistence_threshold_fraction']}, config says {expected_fraction}")
    readout = {"persistence_threshold_fraction": expected_fraction, "by_field": {}}
    for field, summary in homology["by_field"].items():
        maxdim = int(homology["maxdim"])
        estimated = [int(summary["num_bars_above_threshold"][str(dimension)]) for dimension in range(1, maxdim + 1)]
        truth = list(ground_truth_betti_numbers(topology, int(field))[1 : maxdim + 1])
        readout["by_field"][field] = {"estimated_b1_to_bmaxdim": estimated, "ground_truth": truth, "matches": estimated == truth}
    readout["matches_all_fields"] = all(entry["matches"] for entry in readout["by_field"].values())
    return readout


def summarize_model(run_directory: Path, topology: str, seed: int, preregistered_config: dict, analysis: dict) -> dict:
    """All per-model quantities. Candidates come from the run's own resolved config (what was computed); the
    primary site and the homology threshold come from the pre-registered config and are checked against the run."""
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    config = run_summary["resolved_config"]
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    evaluation_records = sorted(read_jsonl(run_directory / "evaluation_records.jsonl"), key=lambda record: record["step"])
    geometry_records = {record["step"]: record for record in read_jsonl(run_directory / "geometry_metrics.jsonl")}
    geometry_config = config["geometry"]
    board_size = int(metadata["board_size"])
    candidates = tuple(geometry_config["candidate_topologies"])
    primary_site = preregistered_config["geometry"]["primary_site"]
    if geometry_config.get("primary_site", primary_site) != primary_site:
        raise ValueError(f"{run_directory}: run primary_site {geometry_config['primary_site']!r} != pre-registered {primary_site!r}")
    steps = [int(step) for step in run_summary["checkpoint_steps"]]
    final_step = steps[-1]

    # Q1 / Q2: primary-site statistics at every checkpoint
    per_checkpoint = []
    for step in steps:
        representations = load_site_representations(run_directory, step)
        sites = list(representations)
        per_checkpoint.append({
            "step": step,
            **site_statistics(representations[primary_site], topology, board_size, candidates, analysis,
                              analysis_rng(analysis, topology, seed, step, sites.index(primary_site))),
        })
    selected_flags = [record["selected"] for record in per_checkpoint]
    related_flags = [record["related"] for record in per_checkpoint]
    final_primary = per_checkpoint[-1]

    # secondary: every site at step 0 and at the final checkpoint (the step-0 value is the context-mixing baseline)
    all_sites = {}
    for step in sorted({steps[0], final_step}):
        representations = load_site_representations(run_directory, step)
        for site_index, (site, values) in enumerate(representations.items()):
            all_sites.setdefault(site, {})[str(step)] = site_statistics(
                values, topology, board_size, candidates, analysis, analysis_rng(analysis, topology, seed, step, site_index)
            )

    accuracy_steps, accuracy_ok = accuracy_flags(evaluation_records, float(analysis["accuracy_step_threshold"]))
    final_evaluation = evaluation_records[-1]
    if final_evaluation["step"] != final_step or accuracy_steps != steps:
        raise ValueError(f"{run_directory}: evaluation checkpoints do not match run_summary checkpoint_steps.")
    valid = final_evaluation["validation_destination_accuracy"] >= float(analysis["behavioural_validity_threshold"])

    formation_step = first_persistent_step(steps, selected_flags)
    accuracy_step = first_persistent_step(steps, accuracy_ok)
    seam_formation_step = (
        first_persistent_step(steps, [bool(record["seam_selected"]) for record in per_checkpoint]) if topology in SEAM_PARTNER else None
    )

    # Q3: held-out edges at every checkpoint (final checkpoint is primary)
    def inference_at(record: dict) -> dict:
        return held_out_edge_inference(
            record,
            metadata["held_out_directed_edges"],
            int(metadata["num_test_walks_per_held_out_directed_edge"]),
            board_size * board_size,
            edge_accuracy_threshold=float(analysis["held_out_edge_inferred_threshold"]),
            class_inferred_fraction=float(analysis["held_out_class_inferred_fraction"]),
            significance_level=float(analysis["significance_level"]),
        )

    inference_by_step = [inference_at(record) for record in evaluation_records]
    inference_steps = {}
    for class_name in ("seam", "non_seam"):
        if inference_by_step[-1][class_name] is not None:
            inference_steps[class_name] = first_persistent_step(steps, [entry[class_name]["inferred"] for entry in inference_by_step])

    homology_fraction = float(preregistered_config["geometry"]["persistent_homology"]["persistence_threshold_fraction"])
    return {
        "topology": topology,
        "seed": seed,
        "run_directory": str(run_directory),
        "provenance": {key: run_summary.get(key) for key in (
            "smoke_test", "preregistered", "git_commit", "git_dirty", "allow_dirty_tree", "allow_unregistered_run", "device", "torch_version"
        )},
        "primary_site": primary_site,
        "checkpoint_steps": steps,
        "valid": bool(valid),
        "final_validation_destination_accuracy": final_evaluation["validation_destination_accuracy"],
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
            "formation_first_crossing_step": first_crossing_step(steps, selected_flags),
            "accuracy_first_crossing_step": first_crossing_step(steps, accuracy_ok),
            "relatedness_onset_step": first_persistent_step(steps, related_flags),
            "held_out_inference_steps": inference_steps,
        },
        "q3": {**inference_by_step[-1], "valid": bool(valid)},
        "homology_final_primary_site": homology_readout(geometry_records[final_step], primary_site, topology, homology_fraction),
        "homology_final_by_site": {
            site: homology_readout(geometry_records[final_step], site, topology, homology_fraction) for site in geometry_records[final_step]["by_site"]
        },
        "primary_site_by_checkpoint": per_checkpoint,
        "all_sites_step0_and_final": all_sites,
    }


def summarize_topology(models: list[dict | None]) -> dict:
    """Seed aggregates; a missing or invalid model counts as failing every criterion."""
    def flags(getter) -> list[bool]:
        return [bool(model is not None and model["valid"] and getter(model)) for model in models]

    topology = next((model["topology"] for model in models if model is not None), None)
    glued = topology in GLUED_TOPOLOGIES
    argmax_omitted = flags(lambda model: model["q1"]["argmax_class"] == "gluing_omitted")
    return {
        "num_seeds": len(models),
        "num_present": sum(model is not None for model in models),
        "valid_level": aggregate_over_seeds([model is not None and model["valid"] for model in models]),
        "global_level": aggregate_over_seeds(flags(lambda model: model["q1"]["selected"])),
        "seam_level": aggregate_over_seeds(flags(lambda model: model["q1"]["seam_selected"])) if glued else None,
        "related_level": aggregate_over_seeds(flags(lambda model: model["q1"]["related"])),
        "argmax_gluing_omitted_majority": 2 * sum(argmax_omitted) > len(models),
        "argmax_classes": [None if model is None else model["q1"]["argmax_class"] for model in models],
        "non_seam_level": aggregate_over_seeds(flags(lambda model: model["q3"]["non_seam"]["inferred"])),
        "seam_inference_level": aggregate_over_seeds(flags(lambda model: model["q3"]["seam"]["inferred"])) if glued else None,
        "homology_match_count": sum(
            bool(model is not None and model["homology_final_primary_site"] and model["homology_final_primary_site"]["matches_all_fields"])
            for model in models
        ),
        "formation_steps": [None if model is None else model["q2"]["formation_step"] for model in models],
        "accuracy_steps": [None if model is None else model["q2"]["accuracy_step"] for model in models],
        "orders": [None if model is None else model["q2"]["order"] for model in models],
    }


def mean_confusion_matrix(models: dict, topologies: list[str], candidates: list[str]) -> dict:
    """Mean final-checkpoint primary-site rho per (trained topology, candidate) over present models (descriptive)."""
    matrix = {}
    for topology in topologies:
        rows = [
            model["q1"]["final_primary_site_statistics"]["global"]["rho_by_candidate"]
            for (model_topology, _seed), model in models.items()
            if model_topology == topology and model is not None and "global" in model["q1"]["final_primary_site_statistics"]
        ]
        matrix[topology] = {candidate: float(np.mean([row[candidate] for row in rows])) if rows else None for candidate in candidates}
    return matrix


def write_outcome_table(path: Path, summary: dict) -> None:
    lines = [
        f"# Pre-registered outcomes: {summary['experiment_name']}",
        "",
        f"Primary site: `{summary['primary_site']}`. Provenance OK: {summary['provenance']['ok']} "
        f"({summary['provenance']['problems'] or 'no problems'}).",
        "",
        f"**Q1 outcome: {summary['q1_outcome']}**  |  **Q2 outcome: {summary['q2']['outcome']}**  |  "
        f"**Q3: non-seam inferred = {summary['q3']['infers_non_seam_edges']}, seam inferred = {summary['q3']['infers_seam_edges']}**",
        "",
        "| topology | present | valid | global RSA | seam RSA | related | argmax classes | non-seam inferred | seam inferred | homology match | formation steps | accuracy steps | order |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for topology, row in summary["per_topology"].items():
        lines.append(
            f"| {topology} | {row['num_present']}/{row['num_seeds']} | {row['valid_level']} | {row['global_level']} | {row['seam_level']} | "
            f"{row['related_level']} | {', '.join(map(str, row['argmax_classes']))} | {row['non_seam_level']} | {row['seam_inference_level']} | "
            f"{row['homology_match_count']} | {row['formation_steps']} | {row['accuracy_steps']} | {row['orders']} |"
        )
    lines += ["", f"Step-0 sanity check (D1): {summary['step0_sanity_check']}",
              f"Q2 counts: {summary['q2']['counts']}, sign-test p = {summary['q2']['sign_test_p_value']}",
              f"Seam vs non-seam (secondary, Fisher): {summary['q3_seam_vs_non_seam_fisher']}", ""]
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--smoke-test", action="store_true", help=f"summarize *{SMOKE_TEST_SUFFIX} runs with {SMOKE_TEST_NUM_RESAMPLES} resamples")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    analysis = {**DEFAULT_ANALYSIS, **config.get("analysis", {})}
    experiment_name = config["experiment_name"]
    if args.smoke_test:
        analysis.update(num_node_permutations=SMOKE_TEST_NUM_RESAMPLES, num_node_bootstrap_resamples=SMOKE_TEST_NUM_RESAMPLES)
        if SMOKE_TEST_SUFFIX not in experiment_name:
            experiment_name += SMOKE_TEST_SUFFIX
    experiment_directory = args.results_root / experiment_name
    output_directory = experiment_directory / "preregistered_summary"
    (output_directory / "per_model").mkdir(parents=True, exist_ok=True)

    topologies = list(config["data"]["topologies"])
    seeds = [int(seed) for seed in config["data"]["seeds"]]
    models: dict[tuple[str, int], dict | None] = {}
    for topology in topologies:
        for seed in seeds:
            run_directory = experiment_directory / f"{topology}_seed{seed}"
            if not (run_directory / "run_summary.json").exists():
                models[(topology, seed)] = None
                print(f"[summary] missing: {run_directory}", flush=True)
                continue
            model = summarize_model(run_directory, topology, seed, config, analysis)
            models[(topology, seed)] = model
            model_path = output_directory / "per_model" / f"{topology}_seed{seed}.json"
            model_path.write_text(json.dumps(model, indent=1))
            print(f"[summary] {topology} seed={seed} -> {model_path}", flush=True)

    present = [model for model in models.values() if model is not None]
    problems = []
    if len(present) < len(models):
        problems.append(f"{len(models) - len(present)} of {len(models)} runs missing")
    if any(model["provenance"]["smoke_test"] for model in present):
        problems.append("smoke-test runs")
    if any(not model["provenance"]["preregistered"] for model in present):
        problems.append("runs of a config with preregistered: false")
    if any(model["provenance"]["git_dirty"] for model in present):
        problems.append("runs from a dirty working tree")
    if len({model["provenance"]["git_commit"] for model in present}) > 1:
        problems.append("runs from different commits")
    if len({model["provenance"]["device"] for model in present}) > 1:
        problems.append("runs on different devices")

    per_topology = {topology: summarize_topology([models[(topology, seed)] for seed in seeds]) for topology in topologies}
    glued_valid = [model for model in present if model["topology"] in GLUED_TOPOLOGIES and model["valid"]]
    summary = {
        "experiment_name": experiment_name,
        "config_path": str(args.config),
        "analysis": analysis,
        "primary_site": config["geometry"]["primary_site"],
        "provenance": {"ok": not problems, "problems": problems},
        "per_topology": per_topology,
        "q1_outcome": classify_q1_outcome(per_topology),
        "q2": classify_q2_outcome(
            [model["q2"]["order"] for model in present],
            minimum_models=int(analysis["q2_minimum_models_with_both_steps"]),
            significance_level=float(analysis["q2_sign_test_significance_level"]),
        ),
        "q2_secondary_seam_formation": classify_q2_outcome(
            [model["q2"]["seam_order"] for model in present if model["topology"] in GLUED_TOPOLOGIES],
            minimum_models=int(analysis["q2_minimum_models_with_both_steps"]),
            significance_level=float(analysis["q2_sign_test_significance_level"]),
        ),
        "q3": classify_q3_outcome({
            topology: {"non_seam_level": row["non_seam_level"], "seam_level": row["seam_inference_level"]}
            for topology, row in per_topology.items()
        }),
        "q3_seam_vs_non_seam_fisher": seam_vs_non_seam_fisher_test(
            [edge["inferred"] for model in glued_valid for edge in model["q3"]["seam"]["edges"]],
            [edge["inferred"] for model in glued_valid for edge in model["q3"]["non_seam"]["edges"]],
        ),
        "step0_sanity_check": {
            "num_models_selected_at_step_0": sum(bool(model["primary_site_by_checkpoint"][0]["selected"]) for model in present),
            "flag_pipeline_problem": sum(bool(model["primary_site_by_checkpoint"][0]["selected"]) for model in present) > 1,
        },
        "mean_confusion_matrix_final_primary_site": mean_confusion_matrix(models, topologies, list(config["geometry"]["candidate_topologies"])),
    }
    summary_path = output_directory / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1))
    write_outcome_table(output_directory / "outcome_table.md", summary)
    note = " (SMOKE TEST: not a result)" if args.smoke_test else ""
    print(f"[summary] wrote {summary_path} and {output_directory / 'outcome_table.md'}{note}")


if __name__ == "__main__":
    main()
