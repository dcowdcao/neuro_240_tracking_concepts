"""Pre-registration 05, step 2: circle criteria at every extracted Pythia checkpoint, then the formation decision.

Reads   results/<experiment>/checkpoint_activations/step*.npz and behaviour_by_checkpoint.jsonl
        (written by scripts/extract_pythia_checkpoint_activations_and_behaviour.py).
Writes  results/<experiment>/geometry_metrics_by_checkpoint.jsonl   one line per checkpoint (cached; reruns skip
                                                                    checkpoints already analyzed)
        results/<experiment>/formation_summary.json / .md           formation step F, behaviour step A, order
        results/<experiment>/figures/*.png

At the primary site (L7) the full C1/C2/C3 tests run at every checkpoint. At the other sites the point estimates
run at every checkpoint and the full tests at the steps listed in the config.

Usage:
  .venv/bin/python scripts/analyze_pythia_calendar_circle_formation.py --config configs/pythia_160m_calendar_circle_formation.yaml
  ... --smoke-test     # reads the *_SMOKE_TEST folder, few permutations, run length 1
"""

from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")  # one BLAS thread per worker process
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import yaml  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.circle_formation_across_checkpoints import (  # noqa: E402
    circle_criteria_with_tests,
    circle_point_estimates,
    first_step_passing,
    first_step_passing_ever_after,
    first_step_starting_a_run_of_passes,
    geometry_versus_behaviour_order,
    half_rise_step,
    share_of_last_checkpoints_passing,
)
from src.analysis.extract_concept_token_activations import short_site_label  # noqa: E402
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402


def read_jsonl_by_step(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    return {record["step"]: record for record in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def analyze_one_checkpoint(job: tuple[str, int, dict]) -> dict:
    """All geometry statistics of one checkpoint (runs in a worker process)."""
    activation_path, step, config = job
    record: dict = {"step": step, "concepts": {}}
    with np.load(activation_path) as data:
        site_names = [str(name) for name in data["site_names"]]
        c1_threshold = config["c1_alpha_family"] / len(site_names)
        for concept in config["concepts"]:
            activations = data[f"activations__{concept}"]  # [sites, values, templates, d_model]
            sites = {}
            for site_index, site_name in enumerate(site_names):
                statistics = circle_point_estimates(activations[site_index], tuple(config["ridge_alphas"]))
                is_primary = site_name == config["primary_site"]
                if is_primary or step in config["full_test_steps_at_secondary_sites"]:
                    statistics["tests"] = circle_criteria_with_tests(
                        activations[site_index], config, c1_threshold, config["random_seed"]
                    )
                sites[short_site_label(site_name)] = statistics
            concept_record = {"sites": sites}
            without_bos_key = f"activations_without_bos__{concept}"
            if without_bos_key in data:
                primary_index = site_names.index(config["primary_site"])
                without_bos = data[without_bos_key][primary_index]
                concept_record["primary_site_without_bos"] = {
                    **circle_point_estimates(without_bos, tuple(config["ridge_alphas"])),
                    "tests": circle_criteria_with_tests(without_bos, config, c1_threshold, config["random_seed"]),
                }
            record["concepts"][concept] = concept_record
    return record


def summarize_concept(concept: str, steps: list[int], geometry: dict[int, dict], behaviour: dict[int, dict],
                      config: dict, primary_label: str) -> dict:
    run_length = config["consecutive_checkpoints_required"]
    last = config["half_rise_reference_last_checkpoints"]
    primary = [geometry[step]["concepts"][concept]["sites"][primary_label] for step in steps]
    tests = [entry["tests"] for entry in primary]
    is_circle = [bool(test["is_circle"]) for test in tests]
    continuation = [behaviour[step]["concepts"][concept]["sequence_continuation"]["exact_match"] for step in steps]
    behaviour_passes = [value >= config["behaviour_exact_match_threshold"] for value in continuation]
    formation_step = first_step_starting_a_run_of_passes(steps, is_circle, run_length)
    behaviour_step = first_step_starting_a_run_of_passes(steps, behaviour_passes, run_length)
    site_labels = list(geometry[steps[0]]["concepts"][concept]["sites"])
    return {
        "formation_step_F": formation_step,
        "behaviour_step_A": behaviour_step,
        "order": geometry_versus_behaviour_order(formation_step, behaviour_step),
        "secondary": {
            "first_checkpoint_that_is_circle": first_step_passing(steps, is_circle),
            "circle_at_every_later_checkpoint_from": first_step_passing_ever_after(steps, is_circle),
            "share_of_last_checkpoints_that_are_circle": share_of_last_checkpoints_passing(is_circle, last),
            "num_checkpoints_that_are_circle": int(sum(is_circle)),
            "first_run_start_per_criterion": {
                name: first_step_starting_a_run_of_passes(steps, [bool(test[f"passes_{name}"]) for test in tests], run_length)
                for name in ("c1", "c2", "c3")
            },
            "half_rise_step_rho_cyclic": half_rise_step(steps, [entry["rho_cyclic"] for entry in primary], last),
            "half_rise_step_continuation_exact_match": half_rise_step(steps, continuation, last),
            "first_checkpoint_passing_behaviour_threshold": first_step_passing(steps, behaviour_passes),
            "max_continuation_exact_match": float(max(continuation)),
            "half_rise_step_rho_cyclic_by_site": {
                label: half_rise_step(steps, [geometry[s]["concepts"][concept]["sites"][label]["rho_cyclic"] for s in steps], last)
                for label in site_labels
            },
        },
        "final_checkpoint": {
            "step": steps[-1],
            **{key: primary[-1][key] for key in ("rho_cyclic", "rho_linear", "c3_mean_angular_error_degrees", "pc12_variance")},
            "tests": tests[-1],
            "continuation_exact_match": continuation[-1],
        },
    }


def write_summary_markdown(path: Path, summary: dict, config: dict, primary_label: str) -> None:
    steps = summary["steps"]
    lines = [
        f"# Circle formation during pretraining: {config['repository']}"
        + (" (SMOKE TEST: not a result)" if summary["smoke_test"] else ""),
        "",
        f"Pre-registration 05. {len(steps)} of 154 checkpoints analyzed (steps {steps[0]} to {steps[-1]})"
        + (" - **INTERIM**: the pre-registered decision uses all 154." if len(steps) < 154 else ".")
        + f" Primary site {primary_label}; a checkpoint is CIRCLE when C1, C2 and C3 all pass.",
        "",
        f"Formation step F / behaviour step A = first of {config['consecutive_checkpoints_required']} consecutive "
        f"checkpoints that are CIRCLE / have sequence-continuation exact match >= {config['behaviour_exact_match_threshold']}.",
        "",
        "| concept | formation step F | behaviour step A | order | first CIRCLE checkpoint | CIRCLE at every later checkpoint from | "
        "CIRCLE in last 20 | half-rise: cyclic fit | half-rise: continuation | best continuation accuracy |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def show(value) -> str:
        return "never" if value is None else str(value)

    for concept, result in summary["concepts"].items():
        secondary = result["secondary"]
        lines.append(
            f"| {concept} | {show(result['formation_step_F'])} | {show(result['behaviour_step_A'])} | {result['order']} | "
            f"{show(secondary['first_checkpoint_that_is_circle'])} | {show(secondary['circle_at_every_later_checkpoint_from'])} | "
            f"{100 * secondary['share_of_last_checkpoints_that_are_circle']:.0f}% | {show(secondary['half_rise_step_rho_cyclic'])} | "
            f"{show(secondary['half_rise_step_continuation_exact_match'])} | {secondary['max_continuation_exact_match']:.2f} |"
        )
    lines += ["", f"## Final analyzed checkpoint (step {steps[-1]}), {primary_label}", "",
              "| concept | cyclic fit | linear fit | C1 p | C2 cyclic - linear (95% CI) | C3 error (deg), p | CIRCLE |", "|---|---|---|---|---|---|---|"]
    for concept, result in summary["concepts"].items():
        final, test = result["final_checkpoint"], result["final_checkpoint"]["tests"]
        lines.append(
            f"| {concept} | {final['rho_cyclic']:.3f} | {final['rho_linear']:.3f} | {test['c1_p_value']:.4g} | "
            f"{test['c2_difference']:.3f} ({test['c2_ci_low']:.3f} to {test['c2_ci_high']:.3f}) | "
            f"{test['c3_mean_angular_error_degrees']:.1f}, {test['c3_p_value']:.3g} | {test['is_circle']} |"
        )
    lines += ["", "## Criteria taken one at a time (first of 5 consecutive passing checkpoints)", "",
              "| concept | C1 | C2 | C3 |", "|---|---|---|---|"]
    for concept, result in summary["concepts"].items():
        runs = result["secondary"]["first_run_start_per_criterion"]
        lines.append(f"| {concept} | {show(runs['c1'])} | {show(runs['c2'])} | {show(runs['c3'])} |")
    lines += ["", "## Half-rise step of the cyclic fit by site (descriptive, Q3)", "",
              "| concept | " + " | ".join(summary["site_labels"]) + " |", "|---|" + "---|" * len(summary["site_labels"])]
    for concept, result in summary["concepts"].items():
        by_site = result["secondary"]["half_rise_step_rho_cyclic_by_site"]
        lines.append(f"| {concept} | " + " | ".join(show(by_site[label]) for label in summary["site_labels"]) + " |")
    if summary["without_bos_check"]:
        lines += ["", f"## Without a BOS token ({primary_label}; secondary check)", "",
                  "| step | concept | cyclic fit with BOS | without BOS | CIRCLE with BOS | without BOS |", "|---|---|---|---|---|---|"]
        for row in summary["without_bos_check"]:
            lines.append(f"| {row['step']} | {row['concept']} | {row['rho_cyclic_with_bos']:.3f} | {row['rho_cyclic_without_bos']:.3f} | "
                         f"{row['is_circle_with_bos']} | {row['is_circle_without_bos']} |")
    provenance = summary["provenance"]
    lines += ["", f"Code: commit {provenance['git_commit']} (dirty tree: {provenance['git_tree_dirty']}). "
              f"Figures: `figures/`. All numbers: `formation_summary.json`, `geometry_metrics_by_checkpoint.jsonl`, "
              "`behaviour_by_checkpoint.jsonl`."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.smoke_test:
        config.update(c1_num_permutations=50, c2_num_bootstrap=50, c3_num_permutations=20,
                      consecutive_checkpoints_required=1, half_rise_reference_last_checkpoints=1)
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    output_directory = REPO_ROOT / "results" / (config["experiment_name"] + ("_SMOKE_TEST" if args.smoke_test else ""))
    geometry_path = output_directory / "geometry_metrics_by_checkpoint.jsonl"
    behaviour = read_jsonl_by_step(output_directory / "behaviour_by_checkpoint.jsonl")
    activation_files = {
        int(re.search(r"step(\d+)", path.stem).group(1)): path
        for path in sorted((output_directory / "checkpoint_activations").glob("step*.npz"))
    }
    steps = sorted(step for step in activation_files if step in behaviour)
    geometry = read_jsonl_by_step(geometry_path)
    pending = [step for step in steps if step not in geometry]
    print(f"{len(steps)} checkpoints extracted; {len(pending)} to analyze with {args.workers} workers", flush=True)

    started = time.time()
    if pending:
        jobs = [(str(activation_files[step]), step, config) for step in pending]
        with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool, geometry_path.open("a") as handle:
            for done, record in enumerate(pool.imap_unordered(analyze_one_checkpoint, jobs), start=1):
                record["provenance_git_commit"] = provenance["git_commit"]
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                geometry[record["step"]] = record
                print(f"  analyzed step {record['step']} ({done}/{len(jobs)}, {(time.time() - started) / 60:.1f} min)", flush=True)

    primary_label = short_site_label(config["primary_site"])
    site_labels = list(geometry[steps[0]]["concepts"][config["concepts"][0]]["sites"])
    without_bos_rows = []
    for step in steps:
        for concept in config["concepts"]:
            entry = geometry[step]["concepts"][concept]
            if "primary_site_without_bos" in entry:
                with_bos = entry["sites"][primary_label]
                without_bos_rows.append({
                    "step": step, "concept": concept,
                    "rho_cyclic_with_bos": with_bos["rho_cyclic"],
                    "rho_cyclic_without_bos": entry["primary_site_without_bos"]["rho_cyclic"],
                    "is_circle_with_bos": with_bos["tests"]["is_circle"],
                    "is_circle_without_bos": entry["primary_site_without_bos"]["tests"]["is_circle"],
                })
    summary = {
        "provenance": provenance,
        "config": config,
        "smoke_test": args.smoke_test,
        "steps": steps,
        "num_checkpoints_analyzed": len(steps),
        "interim": len(steps) < 154,
        "primary_site_label": primary_label,
        "site_labels": site_labels,
        "concepts": {
            concept: summarize_concept(concept, steps, geometry, behaviour, config, primary_label)
            for concept in config["concepts"]
        },
        "without_bos_check": without_bos_rows,
    }
    (output_directory / "formation_summary.json").write_text(json.dumps(summary, indent=2))
    write_summary_markdown(output_directory / "formation_summary.md", summary, config, primary_label)

    from src.analysis.plot_circle_formation_across_checkpoints import plot_all_formation_figures

    plot_all_formation_figures(summary, geometry, behaviour, output_directory / "figures", config["repository"])
    print((output_directory / "formation_summary.md").read_text())


if __name__ == "__main__":
    main()
