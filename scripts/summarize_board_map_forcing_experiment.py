"""Pre-registered analysis of the board map-forcing experiment (docs/preregistration/07_board_map_forcing.md).

Pre-registration 07 keeps pre-registration 02's statistics and decision rules D1-D3 unchanged, so every per-model
quantity of pre-registration 02 comes from scripts/summarize_board_walk_experiment.py (summarize_model, imported, not
copied). This script adds pre-registration 07's new parts:
  * mid-path test (section 4.8): edge / class INFERRED, levels per topology, D3 rules (secondary);
  * single-move (k = 1) final-move test walks: INFERRED on the subset identical to pre-registration 02's test step;
  * step-0-corrected location criterion (section 4.7) at every block output: LOCATION-SELECTED and its seam analogue
    (secondary);
  * inference step (section 4.9) and its D2-style order against the accuracy step (secondary);
  * Q4 (section 4.10, D4): the paired contrast with the dense pre-registration 02 twin of each (topology, seed),
    from that experiment's preregistered_summary/per_model/*.json: sign test on INFERRED-edge counts and on the
    primary-site margin, exact McNemar over paired edges, and the k = 1 contrast;
  * decision at freeze 2: everything again WITHOUT the two pilot-overlap models (flat_grid seed 0, torus seed 0).

Reads results/<experiment_name>/<topology>_seed<k>/ (scripts/download_board_campaign_from_modal_volume.py puts them
there) and writes results/<experiment_name>/preregistered_summary/:
  per_model/<topology>_seed<k>.json   pre-registration 02's per-model record + "map_forcing" (the parts above)
  experiment_summary.json             outcomes (all models, and without the pilot-overlap models)
  outcome_table.md                    pre-registration 02's table + the pre-registration 07 lines
Like the pre-registration 02 summary, it prints only paths, never metric values.

Usage:
  .venv/bin/python scripts/summarize_board_map_forcing_experiment.py --config configs/board_map_forcing_8x8.yaml
  ... --smoke-test   summarize the *_SMOKE_TEST runs with few resamples (pipeline check only)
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

from scripts.summarize_board_walk_experiment import (  # noqa: E402
    DEFAULT_ANALYSIS,
    SMOKE_TEST_NUM_RESAMPLES,
    SMOKE_TEST_SUFFIX,
    analysis_rng,
    mean_confusion_matrix,
    read_jsonl,
    site_statistics,
    summarize_model,
    summarize_topology,
    write_outcome_table,
)
from src.analysis.board_map_forcing_decisions import (  # noqa: E402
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
from src.analysis.board_walk_preregistered_decisions import (  # noqa: E402
    GLUED_TOPOLOGIES,
    SEAM_PARTNER,
    aggregate_over_seeds,
    classify_order,
    classify_q1_outcome,
    classify_q2_outcome,
    classify_q3_outcome,
    first_persistent_step,
    seam_vs_non_seam_fisher_test,
)

PILOT_OVERLAP_MODELS = (("flat_grid", 0), ("torus", 0))  # pre-registration 07 decision at freeze 2
LOCATION_SITE_STREAM_OFFSET = 100  # resampling streams for location sites: site index + 100 (distinct from token sites)


def load_location_representations(run_directory: Path, step: int) -> dict[str, np.ndarray]:
    with np.load(run_directory / "node_representations" / f"step_{step:06d}.npz") as arrays:
        return {key.split("::", 1)[1]: arrays[key] for key in arrays.files if key.startswith("location_site::")}


def map_forcing_model_extras(run_directory: Path, base: dict, analysis: dict) -> dict:
    """Pre-registration 07's per-model additions (see the module docstring) for one run."""
    topology, seed = base["topology"], base["seed"]
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    evaluation_records = sorted(read_jsonl(run_directory / "evaluation_records.jsonl"), key=lambda record: record["step"])
    board_size, steps = int(metadata["board_size"]), base["checkpoint_steps"]
    candidates = tuple(run_summary["resolved_config"]["geometry"]["candidate_topologies"])
    rule = dict(edge_accuracy_threshold=float(analysis["held_out_edge_inferred_threshold"]),
                class_inferred_fraction=float(analysis["held_out_class_inferred_fraction"]))
    walks_per_edge, num_nodes = int(metadata["num_test_walks_per_held_out_directed_edge"]), board_size * board_size
    held_out = metadata["held_out_directed_edges"]

    mid_path_by_step = [mid_path_inference(record, held_out, walks_per_edge, num_nodes, **rule,
                                           significance_level=float(analysis["significance_level"]))
                        for record in evaluation_records]
    mid_path_steps = {class_name: first_persistent_step(steps, [entry[class_name]["inferred"] for entry in mid_path_by_step])
                      for class_name in ("seam", "non_seam") if mid_path_by_step[-1][class_name] is not None}
    inference_step = base["q2"]["held_out_inference_steps"].get("non_seam")

    final_step = steps[-1]
    final_locations = load_location_representations(run_directory, final_step)
    step0_locations = load_location_representations(run_directory, steps[0])
    resampling = dict(num_bootstrap_resamples=int(analysis["num_node_bootstrap_resamples"]),
                      confidence_level=float(analysis["bootstrap_confidence_level"]))
    location = {}
    for site_index, site in enumerate(final_locations):
        if site == "blocks.0.hook_resid_pre":
            continue  # direction-token embeddings: not a location representation
        stream = LOCATION_SITE_STREAM_OFFSET + site_index
        statistics = site_statistics(final_locations[site], topology, board_size, candidates, analysis,
                                     analysis_rng(analysis, topology, seed, final_step, stream))
        paired = paired_step0_margin_difference(final_locations[site], step0_locations[site], board_size, topology, candidates,
                                                rng=analysis_rng(analysis, topology, seed, final_step, stream + 50), **resampling)
        entry = {"final_statistics": statistics, "paired_step0_margin": paired.to_dict(),
                 "location_selected": step0_corrected_selected(bool(statistics.get("selected")) and base["valid"], paired)}
        if topology in SEAM_PARTNER:
            paired_seam = paired_step0_seam_difference(final_locations[site], step0_locations[site], board_size, topology,
                                                       SEAM_PARTNER[topology],
                                                       rng=analysis_rng(analysis, topology, seed, final_step, stream + 75), **resampling)
            entry["paired_step0_seam"] = paired_seam.to_dict()
            entry["location_seam_selected"] = step0_corrected_selected(bool(statistics.get("seam_selected")) and base["valid"], paired_seam)
        location[site] = entry
    return {
        "mid_path": {**mid_path_by_step[-1], "valid": base["valid"]},
        "mid_path_inferred_steps": mid_path_steps,
        "single_move_final_move_test": single_move_inference(evaluation_records[-1], held_out, **rule),
        "inference_step_non_seam": inference_step,
        "inference_order": classify_order(inference_step, base["q2"]["accuracy_step"]),
        "location_sites": location,
    }


def _level(models: list[dict | None], getter) -> str:
    return aggregate_over_seeds([bool(model is not None and model["valid"] and getter(model)) for model in models])


def map_forcing_topology_levels(models: list[dict | None], topology: str) -> dict:
    glued = topology in GLUED_TOPOLOGIES
    present = [model for model in models if model is not None]
    sites = sorted({site for model in present for site in model["map_forcing"]["location_sites"]})
    levels = {
        "mid_path_non_seam_level": _level(models, lambda m: m["map_forcing"]["mid_path"]["non_seam"]["inferred"]),
        "mid_path_seam_level": _level(models, lambda m: m["map_forcing"]["mid_path"]["seam"]["inferred"]) if glued else None,
        "single_move_non_seam_level": _level(models, lambda m: m["map_forcing"]["single_move_final_move_test"]["non_seam"]["inferred"]),
        "single_move_seam_level": _level(models, lambda m: m["map_forcing"]["single_move_final_move_test"]["seam"]["inferred"]) if glued else None,
        "location_selected_level_by_site": {
            site: _level(models, lambda m, s=site: m["map_forcing"]["location_sites"].get(s, {}).get("location_selected")) for site in sites},
    }
    if glued:
        levels["location_seam_selected_level_by_site"] = {
            site: _level(models, lambda m, s=site: m["map_forcing"]["location_sites"].get(s, {}).get("location_seam_selected"))
            for site in sites}
    return levels


def paired_q4(models: dict, dense_models: dict, significance_level: float) -> dict:
    """D4 over the (topology, seed) pairs present in both experiments. A missing twin gives a None difference."""
    pairs, inferred_differences, single_move_differences, margin_differences = [], [], [], []
    sparse_flags, dense_flags = [], []
    for key, model in models.items():
        dense = dense_models.get(key)
        if model is None or dense is None:
            pairs.append({"topology": key[0], "seed": key[1], "missing": "sparse" if model is None else "dense twin"})
            inferred_differences.append(None)
            single_move_differences.append(None)
            margin_differences.append(None)
            continue
        sparse_q3, dense_q3 = model["q3"], dense["q3"]
        sparse_by_edge, dense_by_edge = inferred_flags_by_edge(sparse_q3), inferred_flags_by_edge(dense_q3)
        if set(sparse_by_edge) != set(dense_by_edge):
            raise ValueError(f"{key}: held-out edges differ from the dense twin's; the pairing is broken")
        for edge in sorted(sparse_by_edge):
            sparse_flags.append(sparse_by_edge[edge])
            dense_flags.append(dense_by_edge[edge])
        # invalid models fail every criterion (pre-registration 02 section 4.6): they count as 0 inferred edges
        sparse_count = count_inferred_edges(sparse_q3) if model["valid"] else 0
        dense_count = count_inferred_edges(dense_q3) if dense["valid"] else 0
        single_move_count = count_inferred_edges(model["map_forcing"]["single_move_final_move_test"]) if model["valid"] else 0
        sparse_margin = model["q1"]["final_primary_site_statistics"].get("global", {}).get("margin")
        dense_margin = dense["q1"]["final_primary_site_statistics"].get("global", {}).get("margin")
        margin_difference = None if sparse_margin is None or dense_margin is None else sparse_margin - dense_margin
        inferred_differences.append(sparse_count - dense_count)
        single_move_differences.append(single_move_count - dense_count)
        margin_differences.append(margin_difference)
        pairs.append({"topology": key[0], "seed": key[1], "sparse_inferred_edges": sparse_count, "dense_inferred_edges": dense_count,
                      "sparse_single_move_inferred_edges": single_move_count, "sparse_margin": sparse_margin,
                      "dense_margin": dense_margin, "margin_difference": margin_difference})
    return {
        "pairs": pairs,
        "inferred_edges": paired_sign_test(inferred_differences, significance_level),
        "primary_site_margin": paired_sign_test(margin_differences, significance_level),
        "secondary_single_move_inferred_edges": paired_sign_test(single_move_differences, significance_level),
        "secondary_mcnemar_over_edges": exact_mcnemar_test(sparse_flags, dense_flags),
    }


def summarize_map_forcing_experiment(models: dict, topologies: list[str], seeds: list[int], dense_models: dict,
                                     analysis: dict, candidates: list[str]) -> dict:
    """Every pre-registered outcome over the given models ((topology, seed) -> model or None)."""
    by_topology = {topology: [models[(topology, seed)] for seed in seeds if (topology, seed) in models] for topology in topologies}
    per_topology = {topology: {**summarize_topology(entries), **map_forcing_topology_levels(entries, topology)}
                    for topology, entries in by_topology.items()}
    present = [model for model in models.values() if model is not None]
    glued_valid = [model for model in present if model["topology"] in GLUED_TOPOLOGIES and model["valid"]]
    q2_rule = dict(minimum_models=int(analysis["q2_minimum_models_with_both_steps"]),
                   significance_level=float(analysis["q2_sign_test_significance_level"]))
    return {
        "num_models": len(models),
        "num_present": len(present),
        "per_topology": per_topology,
        "q1_outcome": classify_q1_outcome(per_topology),
        "q2": classify_q2_outcome([model["q2"]["order"] for model in present], **q2_rule),
        "q2_secondary_seam_formation": classify_q2_outcome(
            [model["q2"]["seam_order"] for model in present if model["topology"] in GLUED_TOPOLOGIES], **q2_rule),
        "q2_secondary_inference_step": classify_q2_outcome([model["map_forcing"]["inference_order"] for model in present], **q2_rule),
        "q3": classify_q3_outcome({t: {"non_seam_level": row["non_seam_level"], "seam_level": row["seam_inference_level"]}
                                   for t, row in per_topology.items()}),
        "q3_secondary_mid_path": classify_q3_outcome({t: {"non_seam_level": row["mid_path_non_seam_level"],
                                                          "seam_level": row["mid_path_seam_level"]} for t, row in per_topology.items()}),
        "q3_seam_vs_non_seam_fisher": seam_vs_non_seam_fisher_test(
            [edge["inferred"] for model in glued_valid for edge in model["q3"]["seam"]["edges"]],
            [edge["inferred"] for model in glued_valid for edge in model["q3"]["non_seam"]["edges"]]),
        "q4": paired_q4(models, dense_models, float(analysis.get("q4_sign_test_significance_level", 0.05))),
        "step0_sanity_check": {
            "num_models_selected_at_step_0": sum(bool(model["primary_site_by_checkpoint"][0]["selected"]) for model in present),
            "flag_pipeline_problem": sum(bool(model["primary_site_by_checkpoint"][0]["selected"]) for model in present) > 1,
        },
        "mean_confusion_matrix_final_primary_site": mean_confusion_matrix(models, topologies, candidates),
    }


def provenance_problems(models: dict) -> list[str]:
    present = [model for model in models.values() if model is not None]
    problems = []
    if len(present) < len(models):
        problems.append(f"{len(models) - len(present)} of {len(models)} runs missing")
    for flag, message in (("smoke_test", "smoke-test runs"), ("git_dirty", "runs from a dirty working tree")):
        if any(model["provenance"][flag] for model in present):
            problems.append(message)
    if any(not model["provenance"]["preregistered"] for model in present):
        problems.append("runs of a config with preregistered: false")
    if len({model["provenance"]["git_commit"] for model in present}) > 1:
        problems.append("runs from different commits")
    if len({model["provenance"]["device"] for model in present}) > 1:
        problems.append("runs on different devices")
    return problems


def load_dense_twins(results_root: Path, dense_experiment: str | None, keys: list[tuple[str, int]]) -> dict:
    """(topology, seed) -> pre-registration 02's per-model summary, for the pairs whose file exists."""
    if not dense_experiment:
        return {}
    directory = results_root / dense_experiment / "preregistered_summary" / "per_model"
    return {key: json.loads((directory / f"{key[0]}_seed{key[1]}.json").read_text())
            for key in keys if (directory / f"{key[0]}_seed{key[1]}.json").exists()}


def append_map_forcing_lines(path: Path, summary: dict) -> None:
    lines = ["", "## Pre-registration 07 additions", ""]
    for label, block in (("All models", summary), ("Without the pilot-overlap models (flat_grid seed 0, torus seed 0)",
                                                    summary["without_pilot_overlap_models"])):
        q4 = block["q4"]
        lines += [
            f"### {label}", "",
            f"- Q1 outcome: **{block['q1_outcome']}**; Q2: **{block['q2']['outcome']}**; Q3: non-seam inferred = "
            f"{block['q3']['infers_non_seam_edges']}, seam inferred = {block['q3']['infers_seam_edges']}",
            f"- Q4 (D4): inferred edges **{q4['inferred_edges']['outcome']}** (+{q4['inferred_edges']['increases']} / "
            f"-{q4['inferred_edges']['decreases']} / ={q4['inferred_edges']['ties']}, p = {q4['inferred_edges']['sign_test_p_value']}); "
            f"primary-site margin **{q4['primary_site_margin']['outcome']}** (+{q4['primary_site_margin']['increases']} / "
            f"-{q4['primary_site_margin']['decreases']}, p = {q4['primary_site_margin']['sign_test_p_value']})",
            f"- Secondary: mid-path {block['q3_secondary_mid_path']}; inference-step order {block['q2_secondary_inference_step']['outcome']} "
            f"{block['q2_secondary_inference_step']['counts']}; k = 1 contrast {q4['secondary_single_move_inferred_edges']['outcome']}; "
            f"McNemar over edges {q4['secondary_mcnemar_over_edges']}",
            "",
            "| topology | mid-path non-seam | mid-path seam | k=1 non-seam | k=1 seam | LOCATION-SELECTED by site | location seam by site |",
            "|---|---|---|---|---|---|---|",
        ]
        for topology, row in block["per_topology"].items():
            lines.append(f"| {topology} | {row['mid_path_non_seam_level']} | {row['mid_path_seam_level']} | "
                         f"{row['single_move_non_seam_level']} | {row['single_move_seam_level']} | "
                         f"{row['location_selected_level_by_site']} | {row.get('location_seam_selected_level_by_site')} |")
        lines.append("")
    with path.open("a") as handle:
        handle.write("\n".join(lines))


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
        experiment_name += "" if SMOKE_TEST_SUFFIX in experiment_name else SMOKE_TEST_SUFFIX
    experiment_directory = args.results_root / experiment_name
    output_directory = experiment_directory / "preregistered_summary"
    (output_directory / "per_model").mkdir(parents=True, exist_ok=True)

    topologies = list(config["data"]["topologies"])
    seeds = [int(seed) for seed in config["data"]["seeds"]]
    candidates = list(config["geometry"]["candidate_topologies"])
    models: dict[tuple[str, int], dict | None] = {}
    for topology in topologies:
        for seed in seeds:
            run_directory = experiment_directory / f"{topology}_seed{seed}"
            if not (run_directory / "run_summary.json").exists():
                models[(topology, seed)] = None
                print(f"[summary] missing: {run_directory}", flush=True)
                continue
            base = summarize_model(run_directory, topology, seed, config, analysis)
            model = {**base, "map_forcing": map_forcing_model_extras(run_directory, base, analysis)}
            models[(topology, seed)] = model
            model_path = output_directory / "per_model" / f"{topology}_seed{seed}.json"
            model_path.write_text(json.dumps(model, indent=1))
            print(f"[summary] {topology} seed={seed} -> {model_path}", flush=True)

    dense_experiment = analysis.get("paired_dense_experiment")
    if args.smoke_test and dense_experiment and SMOKE_TEST_SUFFIX not in dense_experiment:
        dense_experiment += SMOKE_TEST_SUFFIX  # pair smoke runs with the dense experiment's smoke runs
    analysis["paired_dense_experiment"] = dense_experiment
    dense_models = load_dense_twins(args.results_root, dense_experiment, list(models))
    summary = {
        "experiment_name": experiment_name,
        "config_path": str(args.config),
        "analysis": analysis,
        "primary_site": config["geometry"]["primary_site"],
        "provenance": {"ok": not provenance_problems(models), "problems": provenance_problems(models)},
        "paired_dense_experiment": analysis.get("paired_dense_experiment"),
        "num_dense_twins_found": len(dense_models),
        **summarize_map_forcing_experiment(models, topologies, seeds, dense_models, analysis, candidates),
    }
    without_overlap = {key: model for key, model in models.items() if key not in PILOT_OVERLAP_MODELS}
    summary["without_pilot_overlap_models"] = {
        "excluded": [list(key) for key in PILOT_OVERLAP_MODELS],
        **summarize_map_forcing_experiment(without_overlap, topologies, seeds, dense_models, analysis, candidates),
    }
    summary_path = output_directory / "experiment_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1))
    table_path = output_directory / "outcome_table.md"
    write_outcome_table(table_path, summary)
    append_map_forcing_lines(table_path, summary)
    note = " (SMOKE TEST: not a result)" if args.smoke_test else ""
    print(f"[summary] wrote {summary_path} and {table_path}{note}")


if __name__ == "__main__":
    main()
