"""Step 0: do GPT-2 small residual-stream activations represent months / days of the week as circles?

Implements pre-registration 01, Part A exactly (docs/preregistration/01_step0_baseline_circles_and_lora_gate.md).
Writes results/<experiment_name>/: step0_summary.json (all numbers), step0_summary.md (verdicts), figures/*.png.

Usage:
  .venv/bin/python scripts/run_step0_baseline_calendar_circles.py --config configs/step0_baseline_calendar_circles.yaml
  .venv/bin/python scripts/run_step0_baseline_calendar_circles.py --config ... --smoke-test   # <2 min pipeline check
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.circular_geometry_metrics import (  # noqa: E402
    LeaveOneValueOutCircularProbe,
    bootstrap_cyclic_minus_linear_rsa,
    centered_value_centroids,
    cyclic_distance_matrix,
    describe_top2_pca_of_centroids,
    rsa_with_label_permutation_test,
)
from src.analysis.extract_concept_token_activations import (  # noqa: E402
    check_concept_words_are_single_tokens,
    concept_choice_accuracy,
    extract_concept_activations_by_value,
    residual_stream_site_names,
    short_site_label,
)
from src.analysis.plot_calendar_circle_figures import plot_metric_by_site, plot_top2_pca_grid  # noqa: E402
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402
from src.data.calendar_prompt_templates import (  # noqa: E402
    CONCEPT_CONTEXT_TEMPLATES,
    CONCEPT_NAMES,
    DAY_PREDECESSOR_PROBE_TEMPLATES,
    DAY_SUCCESSOR_PROBE_TEMPLATES,
    MONTH_PREDECESSOR_PROBE_TEMPLATES,
    MONTH_SUCCESSOR_PROBE_TEMPLATES,
    split_templates_into_development_and_confirmation,
)

BEHAVIOR_PROBES = {
    "months": {"successor": MONTH_SUCCESSOR_PROBE_TEMPLATES, "predecessor": MONTH_PREDECESSOR_PROBE_TEMPLATES},
    "days_of_week": {"successor": DAY_SUCCESSOR_PROBE_TEMPLATES, "predecessor": DAY_PREDECESSOR_PROBE_TEMPLATES},
}


def evaluate_circle_criteria(
    activations_by_value: np.ndarray, config: dict, c1_threshold: float, seed: int
) -> dict:
    """C1, C2, C3 (and descriptive PCA) for one site on one template subset."""
    num_values = activations_by_value.shape[0]
    centroids = centered_value_centroids(activations_by_value)
    c1 = rsa_with_label_permutation_test(
        centroids, cyclic_distance_matrix(num_values), num_permutations=config["c1_num_permutations"], seed=seed
    )
    c2 = bootstrap_cyclic_minus_linear_rsa(activations_by_value, num_bootstrap=config["c2_num_bootstrap"], seed=seed)
    c3 = LeaveOneValueOutCircularProbe(activations_by_value, alphas=tuple(config["ridge_alphas"])).run(
        num_permutations=config["c3_num_permutations"], seed=seed
    )
    pca = describe_top2_pca_of_centroids(centroids)
    passes_c1 = c1.p_value < c1_threshold
    passes_c2 = c2.ci_low > 0
    passes_c3 = (
        c3.mean_absolute_angular_error_degrees < config["c3_max_mean_angular_error_degrees"]
        and c3.permutation_p_value < config["c3_alpha"]
    )
    return {
        "c1_rsa_cyclic": asdict(c1),
        "c2_cyclic_minus_linear": asdict(c2),
        "c3_leave_one_value_out_probe": asdict(c3),
        "pca_descriptive": {
            "explained_variance_ratio_top2": pca.explained_variance_ratio_top2,
            "cyclic_adjacency_preserved_fraction": pca.cyclic_adjacency_preserved_fraction,
            "top2_coordinates": pca.top2_coordinates.tolist(),
        },
        "c1_threshold": c1_threshold,
        "passes_c1": bool(passes_c1),
        "passes_c2": bool(passes_c2),
        "passes_c3": bool(passes_c3),
        "passes_all": bool(passes_c1 and passes_c2 and passes_c3),
    }


def decide_concept_verdict(development_by_site: dict, confirmation_at_selected: dict | None, selected_site: str | None) -> str:
    """Pre-registration A.4 verdict: PRESENT / WEAK / ABSENT."""
    if selected_site is not None and confirmation_at_selected is not None:
        if confirmation_at_selected["passes_all"]:
            return "PRESENT"
        return "WEAK"
    if any(result["passes_c1"] and result["passes_c2"] for result in development_by_site.values()):
        return "WEAK"
    return "ABSENT"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true", help="few permutations, 3 sites; checks the pipeline only")
    parser.add_argument("--model-name", type=str, default=None, help="override config model_name (e.g. Pythia fallback)")
    parser.add_argument(
        "--exclude-sites-from-selection", nargs="*", default=[],
        help="site labels (e.g. L0_embed) not eligible as the analysis site (pre-registration 01, Amendment 2, proposed); "
             "all criteria are still computed and reported for every site",
    )
    parser.add_argument(
        "--analysis-site-override", type=str, default=None,
        help="use this site label (e.g. L7) as the analysis site instead of the selection rule (pre-registration 01, "
             "Amendment 6); the site must pass C1-C3 on development templates and is confirmed on confirmation templates",
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.model_name:
        config["model_name"] = args.model_name
    experiment_name = config["experiment_name"] + ("_SMOKE_TEST" if args.smoke_test else "")
    if args.model_name:
        experiment_name += "_" + args.model_name.replace("/", "_")
    if args.exclude_sites_from_selection:
        experiment_name += "__selection_excludes_" + "_".join(args.exclude_sites_from_selection)
    if args.analysis_site_override:
        experiment_name += "__analysis_site_" + args.analysis_site_override
    if args.smoke_test:
        config.update(c1_num_permutations=50, c2_num_bootstrap=50, c3_num_permutations=20)
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    output_directory = REPO_ROOT / "results" / experiment_name
    (output_directory / "figures").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config["random_seed"])
    np.random.seed(config["random_seed"])
    started = time.time()

    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained(config["model_name"], device=config["device"])
    model.eval()
    all_site_names = residual_stream_site_names(model.cfg.n_layers)
    if args.smoke_test:
        all_site_names = [all_site_names[0], all_site_names[len(all_site_names) // 2], all_site_names[-1]]
    site_labels = [short_site_label(name) for name in all_site_names]
    c1_threshold = config["c1_alpha_family"] / len(residual_stream_site_names(model.cfg.n_layers))

    summary: dict = {
        "provenance": provenance,
        "config": config,
        "smoke_test": args.smoke_test,
        "sites": site_labels,
        "c1_bonferroni_threshold_development": c1_threshold,
        "sites_excluded_from_analysis_site_selection": args.exclude_sites_from_selection,
        "analysis_site_override": args.analysis_site_override,
        "concepts": {},
    }

    for concept in config["concepts"]:
        concept_words = CONCEPT_NAMES[concept]
        templates = CONCEPT_CONTEXT_TEMPLATES[concept]
        token_ids = check_concept_words_are_single_tokens(model, concept_words)
        development_templates, confirmation_templates = split_templates_into_development_and_confirmation(
            templates, seed=config["template_split_seed"]
        )
        activations = extract_concept_activations_by_value(model, concept_words, templates, all_site_names)

        development_by_site, pca_coordinates, pca_variance = {}, {}, {}
        for site_name, site_label in zip(all_site_names, site_labels):
            development_activations = activations[site_name][:, development_templates, :]
            result = evaluate_circle_criteria(development_activations, config, c1_threshold, config["random_seed"])
            development_by_site[site_label] = result
            pca_coordinates[site_label] = np.array(result["pca_descriptive"]["top2_coordinates"])
            pca_variance[site_label] = tuple(result["pca_descriptive"]["explained_variance_ratio_top2"])
            print(
                f"[{concept}] {site_label}: rho_cyc={result['c1_rsa_cyclic']['observed_rho']:.3f} "
                f"p={result['c1_rsa_cyclic']['p_value']:.4g} | cyc-lin={result['c2_cyclic_minus_linear']['observed_difference']:.3f} "
                f"CI=[{result['c2_cyclic_minus_linear']['ci_low']:.3f},{result['c2_cyclic_minus_linear']['ci_high']:.3f}] | "
                f"LOVO err={result['c3_leave_one_value_out_probe']['mean_absolute_angular_error_degrees']:.1f}deg "
                f"p={result['c3_leave_one_value_out_probe']['permutation_p_value']:.3g} | pass={result['passes_all']}",
                flush=True,
            )

        passing_sites = [
            label for label, result in development_by_site.items()
            if result["passes_all"] and label not in args.exclude_sites_from_selection
        ]
        selected_site, confirmation_result = None, None
        if args.analysis_site_override:
            # Amendment 6: a fixed site; it still has to pass on development AND confirmation templates.
            passing_sites = [args.analysis_site_override] if development_by_site[args.analysis_site_override]["passes_all"] else []
        if passing_sites:
            selected_site = min(
                passing_sites,
                key=lambda label: development_by_site[label]["c3_leave_one_value_out_probe"]["mean_absolute_angular_error_degrees"],
            )
            selected_site_name = all_site_names[site_labels.index(selected_site)]
            confirmation_result = evaluate_circle_criteria(
                activations[selected_site_name][:, confirmation_templates, :], config, 0.05, config["random_seed"] + 1
            )
        verdict = decide_concept_verdict(development_by_site, confirmation_result, selected_site)

        behavior = {
            direction: concept_choice_accuracy(model, probe_templates, concept_words, +1 if direction == "successor" else -1)
            for direction, probe_templates in BEHAVIOR_PROBES[concept].items()
        }

        summary["concepts"][concept] = {
            "token_ids": token_ids,
            "development_template_indices": development_templates,
            "confirmation_template_indices": confirmation_templates,
            "development_by_site": development_by_site,
            "passing_sites_development": passing_sites,
            "selected_analysis_site": selected_site,
            "confirmation_at_selected_site": confirmation_result,
            "verdict": verdict,
            "baseline_behavior": behavior,
        }

        plot_top2_pca_grid(
            pca_coordinates, pca_variance, list(concept_words), concept,
            output_directory / "figures" / f"{concept}_top2_pca_by_site.png",
            title=f"GPT-2 small: {concept} centroids, top-2 PCs per site (development templates)",
        )

    for metric_key, metric_field, ylabel, filename, reference, reference_label in (
        ("c1_rsa_cyclic", "observed_rho", "Spearman rho (cyclic RSA)", "c1_cyclic_rsa_by_site.png", None, None),
        ("c2_cyclic_minus_linear", "observed_difference", "rho_cyclic - rho_linear", "c2_cyclic_minus_linear_by_site.png", 0.0, "0"),
        ("c3_leave_one_value_out_probe", "mean_absolute_angular_error_degrees", "held-out angular error (deg)",
         "c3_probe_error_by_site.png", 45.0, "pre-registered threshold 45 deg (reference = permutation null)"),
    ):
        plot_metric_by_site(
            site_labels,
            {concept: [summary["concepts"][concept]["development_by_site"][s][metric_key][metric_field] for s in site_labels]
             for concept in config["concepts"]},
            ylabel, output_directory / "figures" / filename, title=f"{ylabel} by residual-stream site (development templates)",
            reference_line=reference, reference_label=reference_label,
        )

    month_verdict = summary["concepts"].get("months", {}).get("verdict")
    day_verdict = summary["concepts"].get("days_of_week", {}).get("verdict")
    if month_verdict == "PRESENT":
        decision = "Months PRESENT: gate concept = months on this model."
    elif day_verdict == "PRESENT":
        decision = "Months not PRESENT, days PRESENT: gate concept = days (Thu/Fri swap); tell user before proceeding."
    else:
        decision = "Neither PRESENT: rerun Step 0 on EleutherAI/pythia-160m and report to the user."
    summary["step0_decision"] = decision
    summary["runtime_seconds"] = time.time() - started

    (output_directory / "step0_summary.json").write_text(json.dumps(summary, indent=2))
    lines = [f"# Step 0 summary: {config['model_name']}{' (SMOKE TEST: not a result)' if args.smoke_test else ''}", ""]
    for concept, concept_summary in summary["concepts"].items():
        lines.append(f"## {concept}: **{concept_summary['verdict']}**")
        lines.append(f"- sites passing C1+C2+C3 on development templates: {concept_summary['passing_sites_development'] or 'none'}")
        lines.append(f"- selected analysis site: {concept_summary['selected_analysis_site']}")
        if concept_summary["confirmation_at_selected_site"]:
            confirmation = concept_summary["confirmation_at_selected_site"]
            lines.append(
                f"- confirmation templates at selected site: C1 rho={confirmation['c1_rsa_cyclic']['observed_rho']:.3f} "
                f"(p={confirmation['c1_rsa_cyclic']['p_value']:.4g}), C2 diff={confirmation['c2_cyclic_minus_linear']['observed_difference']:.3f} "
                f"CI [{confirmation['c2_cyclic_minus_linear']['ci_low']:.3f}, {confirmation['c2_cyclic_minus_linear']['ci_high']:.3f}], "
                f"C3 err={confirmation['c3_leave_one_value_out_probe']['mean_absolute_angular_error_degrees']:.1f} deg "
                f"(p={confirmation['c3_leave_one_value_out_probe']['permutation_p_value']:.3g}) -> passes_all={confirmation['passes_all']}"
            )
        for direction, result in concept_summary["baseline_behavior"].items():
            lines.append(f"- baseline {direction} accuracy (argmax among {concept} tokens): {result['accuracy']:.2f} "
                         f"(n={result['num_prompts']}; mean prob on {concept} tokens {result['mean_probability_on_concept_tokens']:.2f})")
        lines.append("")
    lines.append(f"**Decision (pre-registered rule A.5):** {decision}")
    lines.append(f"\nRuntime: {summary['runtime_seconds']:.0f} s on {config['device']}. "
                 f"Code: commit {provenance['git_commit']} (dirty tree: {provenance['git_tree_dirty']}).")
    (output_directory / "step0_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
