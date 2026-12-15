"""Step 0 of pre-registration 04 (DRAFT, $0, CPU): does BASE GPT-2 small already hold 0..12 on a mod-13 ring?

If it does, the experiment's premise (training must bend a line into a ring) fails: STOP and report.

Geometry (number tokens ' 0' ... ' 12' at all 13 residual sites, base GPT-2 through the same HF -> HookedTransformer
path as every fine-tuned checkpoint):
  * Neutral contexts (NUMBER_CONTEXT_TEMPLATES, 24), split 12 development / 12 confirmation
    (split_templates_into_development_and_confirmation, seed 0), with the pre-registration-01 A.4 logic for rings:
      C1-ring  max over k = 1..6 of rho(centroid distances, ring_k distances); 10,000 label permutations of the max
               (family-wise over k); development: p < 0.05 / 13 (Bonferroni over sites); confirmation: p < 0.05.
      C2-ring  max_k rho_k - rho(number line); 2,000 prompt-bootstrap resamples; 95% interval excludes 0 (above).
      C3-ring  pre-registration 01's leave-one-value-out circular probe at every k; min over k of the mean angular
               error < 45 deg, family-wise permutation p < 0.01 (1,000 permutations).
    A site is PRESENT if it passes C1-C3 on development AND on confirmation. PREMISE FAILS if any site is PRESENT.
  * Also: the trajectory criterion RING_PRESENT (section 4.2 of the draft: all 24 contexts, p <= 0.01, 1,000
    resamples, 200 probe permutations) at every site for both prompt families (neutral and task-context), i.e. the
    step-0 value of every formation-step flag.
  * Descriptive: rho against the number line, log number line and periods 10 / 5 / 2; Fourier power by frequency;
    Engels et al.'s PCA-5 circle probe per k; Dirichlet energies; wrap closure.
Behaviour: base-model exact match / forced choice on every scoring set of every arm (how much GPT-2 already knows).

Output: results/step0_modular_arithmetic_baseline/ (JSON + summary.md). Usage:
  .venv/bin/python scripts/run_step0_modular_arithmetic_baseline.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.analysis.circular_geometry_metrics import centered_value_centroids, describe_top2_pca_of_centroids  # noqa: E402
from src.analysis.extract_concept_token_activations import check_concept_words_are_single_tokens, short_site_label  # noqa: E402
from src.analysis.modular_arithmetic_geometry_metrics import (  # noqa: E402
    CIRCULAR_PROBE_MAX_ERROR_DEGREES,
    PRIMARY_SITE,
    ring_circular_probe,
    ring_metrics,
    ring_minus_line_bootstrap,
    ring_rsa_with_max_statistic_permutation_test,
)
from src.data.calendar_prompt_templates import split_templates_into_development_and_confirmation  # noqa: E402
from src.data.generate_modular_arithmetic_dataset import (  # noqa: E402
    ARMS,
    NUMBER_CONTEXT_TEMPLATES,
    NUMBER_WORDS,
    build_modular_arithmetic_dataset,
)
from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model  # noqa: E402
from src.training.finetune_gpt2_modular_arithmetic import (  # noqa: E402
    evaluate_modular_behaviour,
    extract_number_geometry_activations,
    subsample_scoring_sets,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "results" / "step0_modular_arithmetic_baseline"
NUM_SITES = 13


def a4_ring_criteria(activations: np.ndarray, rsa_alpha: float, rsa_permutations: int, bootstrap_resamples: int,
                     probe_permutations: int, seed: int) -> dict:
    """C1-C3 for rings on one template half (probe permutations only where C1 and C2 pass: C3 cannot rescue a site)."""
    rsa = ring_rsa_with_max_statistic_permutation_test(centered_value_centroids(activations), rsa_permutations, seed)
    bootstrap = ring_minus_line_bootstrap(activations, bootstrap_resamples, seed)
    c1, c2 = rsa.permutation_p_value < rsa_alpha, bootstrap.ci_low > 0
    probe = ring_circular_probe(activations, probe_permutations if (c1 and c2) else 0, seed)
    c3 = (probe.min_error_degrees < CIRCULAR_PROBE_MAX_ERROR_DEGREES and probe.permutation_p_value is not None
          and probe.permutation_p_value < 0.01)
    return {"C1_ring": bool(c1), "C2_ring": bool(c2), "C3_ring": bool(c3), "pass": bool(c1 and c2 and c3),
            "max_ring_rho": rsa.max_ring_rho, "best_step_size_rsa": rsa.best_step_size,
            "rho_ring_by_step_size": {str(k): v for k, v in rsa.rho_by_step_size.items()},
            "rho_number_line": rsa.rho_number_line, "ring_rsa_permutation_p": rsa.permutation_p_value,
            "ring_minus_line": bootstrap.observed, "ring_minus_line_ci": [bootstrap.ci_low, bootstrap.ci_high],
            "probe_error_degrees_by_step_size": {str(k): v for k, v in probe.error_degrees_by_step_size.items()},
            "min_probe_error_degrees": probe.min_error_degrees, "best_step_size_probe": probe.best_step_size,
            "probe_permutation_p": probe.permutation_p_value}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="few permutations, subsampled behaviour; not the result")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    started = time.time()
    rsa_permutations, bootstrap_resamples, probe_permutations = (200, 200, 50) if args.quick else (10_000, 2_000, 1_000)
    output_dir = OUTPUT_DIR.with_name(OUTPUT_DIR.name + "_QUICK_SMOKE_TEST") if args.quick else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_base_gpt2_hf_model()
    geometry = extract_number_geometry_activations(model, args.device)
    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hooked_transformer

    token_ids = check_concept_words_are_single_tokens(load_base_gpt2_hooked_transformer(args.device), NUMBER_WORDS)
    sites = [str(s) for s in geometry["site_names"]]
    development, confirmation = split_templates_into_development_and_confirmation(NUMBER_CONTEXT_TEMPLATES, seed=0)
    neutral = geometry["number_activations"]
    task_context = geometry["number_activations_task_context"]

    per_site = {}
    for site_index, site in enumerate(sites):
        label = short_site_label(site)
        activations = neutral[site_index]
        dev = a4_ring_criteria(activations[:, development], 0.05 / NUM_SITES, rsa_permutations, bootstrap_resamples,
                               probe_permutations, seed=site_index)
        conf = a4_ring_criteria(activations[:, confirmation], 0.05, rsa_permutations, bootstrap_resamples,
                                probe_permutations, seed=100 + site_index)
        trajectory_neutral = ring_metrics(activations, rsa_permutations=1000, bootstrap_resamples=1000,
                                          probe_permutations=200, seed=site_index)
        trajectory_task = ring_metrics(task_context[site_index], rsa_permutations=1000, bootstrap_resamples=1000,
                                       probe_permutations=200, seed=site_index)
        pca = describe_top2_pca_of_centroids(centered_value_centroids(activations))
        per_site[label] = {
            "site": site, "development": dev, "confirmation": conf, "PRESENT": bool(dev["pass"] and conf["pass"]),
            "trajectory_criterion_all_24_neutral_contexts": trajectory_neutral,
            "trajectory_criterion_task_context": trajectory_task,
            "pca_top2_explained_variance": list(pca.explained_variance_ratio_top2),
            "pca_top2_cyclic_adjacency_preserved_fraction": pca.cyclic_adjacency_preserved_fraction,
        }
        print(f"{label:9s} dev C1/C2/C3={dev['C1_ring']}/{dev['C2_ring']}/{dev['C3_ring']} "
              f"conf={conf['C1_ring']}/{conf['C2_ring']}/{conf['C3_ring']} PRESENT={per_site[label]['PRESENT']} "
              f"| all24: max_ring_rho={trajectory_neutral['max_ring_rho']:.3f} (k{trajectory_neutral['best_ring_step_size_rsa']}) "
              f"line={trajectory_neutral['rho_number_line']:.3f} RING_PRESENT={trajectory_neutral['RING_PRESENT']} "
              f"| task: RING_PRESENT={trajectory_task['RING_PRESENT']}", flush=True)

    behaviour = {}
    for arm in ARMS:
        pool = build_modular_arithmetic_dataset(arm)
        scoring = subsample_scoring_sets(pool, 64 if args.quick else None)
        from src.training.finetune_gpt2_calendar_gate import load_wikitext2_token_chunks
        from transformers import GPT2TokenizerFast

        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
        validation_chunks = load_wikitext2_token_chunks(tokenizer, "validation", 64, max_chunks=20 if args.quick else 200)
        record, _ = evaluate_modular_behaviour(model.to(args.device), tokenizer, scoring, arm, validation_chunks, args.device)
        behaviour[arm] = record

    premise_fails = any(entry["PRESENT"] for entry in per_site.values())
    primary_label = short_site_label(PRIMARY_SITE)
    summary = {
        "preregistration": "docs/preregistration/04_modular_arithmetic_concept_formation.md (DRAFT), Step 0",
        "quick_smoke_test": args.quick,
        "number_token_ids": token_ids,
        "development_templates": development, "confirmation_templates": confirmation,
        "num_permutations": {"rsa": rsa_permutations, "bootstrap": bootstrap_resamples, "probe": probe_permutations},
        "primary_site": primary_label,
        "premise_fails_base_gpt2_already_has_a_mod13_ring": premise_fails,
        "sites_present": [label for label, entry in per_site.items() if entry["PRESENT"]],
        "sites_with_ring_present_at_step0_trajectory_criterion_neutral": [
            label for label, e in per_site.items() if e["trajectory_criterion_all_24_neutral_contexts"]["RING_PRESENT"]],
        "sites_with_ring_present_at_step0_trajectory_criterion_task_context": [
            label for label, e in per_site.items() if e["trajectory_criterion_task_context"]["RING_PRESENT"]],
        "per_site": per_site,
        "base_model_behaviour": behaviour,
        "provenance": collect_run_provenance(),
        "seconds": time.time() - started,
    }
    (output_dir / "step0_modular_arithmetic_baseline.json").write_text(json.dumps(summary, indent=2))
    write_markdown_summary(summary, output_dir / "summary.md")
    print(f"premise fails (base GPT-2 already has a mod-13 ring): {premise_fails}; wrote {output_dir}")


def write_markdown_summary(summary: dict, path: Path) -> None:
    lines = [
        "# Step 0, pre-registration 04 (DRAFT): number-token geometry of base GPT-2 small",
        "",
        f"Generated by `scripts/run_step0_modular_arithmetic_baseline.py` at commit "
        f"{summary['provenance']['git_commit'][:7]} (dirty tracked files: {summary['provenance']['git_tree_dirty']}); "
        f"{summary['seconds'] / 60:.1f} min on CPU. Quick smoke test: {summary['quick_smoke_test']}.",
        "",
        f"**Premise check: base GPT-2 already has a mod-13 ring at some site = "
        f"{summary['premise_fails_base_gpt2_already_has_a_mod13_ring']}** (sites PRESENT: {summary['sites_present'] or 'none'}).",
        "",
        "Neutral contexts. Development (12 templates; C1 at p < 0.05/13) and confirmation (12; p < 0.05). "
        "rho_ring = max over k of the RSA with the frequency-k ring; line = RSA with |a - b|.",
        "",
        "| site | dev C1/C2/C3 | conf C1/C2/C3 | PRESENT | all 24: rho_ring (k) | rho_line | ring - line | C3 error (k) | "
        "RING_PRESENT neutral / task | rho period 10 | rho log line | Fourier power k=1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    flag = {True: "Y", False: "n"}
    for label, entry in summary["per_site"].items():
        dev, conf = entry["development"], entry["confirmation"]
        t = entry["trajectory_criterion_all_24_neutral_contexts"]
        task = entry["trajectory_criterion_task_context"]
        lines.append(
            f"| {label} | {flag[dev['C1_ring']]}/{flag[dev['C2_ring']]}/{flag[dev['C3_ring']]} | "
            f"{flag[conf['C1_ring']]}/{flag[conf['C2_ring']]}/{flag[conf['C3_ring']]} | {flag[entry['PRESENT']]} | "
            f"{t['max_ring_rho']:.3f} ({t['best_ring_step_size_rsa']}) | {t['rho_number_line']:.3f} | "
            f"{t['ring_minus_line']:+.3f} [{t['ring_minus_line_ci_low']:+.3f}, {t['ring_minus_line_ci_high']:+.3f}] | "
            f"{t['min_probe_error_degrees']:.1f} ({t['best_ring_step_size_probe']}) | "
            f"{flag[t['RING_PRESENT']]} / {flag[task['RING_PRESENT']]} | {t['rho_descriptive']['period_10']:.3f} | "
            f"{t['rho_descriptive']['log_number_line']:.3f} | {t['fourier_power_fraction_by_frequency']['1']:.3f} |")
    lines += ["", "Base-model behaviour (exact match = top-1 token over the whole vocabulary):", "",
              "| arm | trained facts, test frames | held-out facts, train frames | held-out, sum wraps | held-out, no wrap | "
              "top-1 is plain sum on wrap items (held-out, train frames) | WikiText ppl |", "|---|---|---|---|---|---|---|"]
    for arm, record in summary["base_model_behaviour"].items():
        lines.append(
            f"| {arm} | {record['exact_match__trained_facts__test_frames']:.3f} | "
            f"{record['exact_match__held_out_facts__train_frames']:.3f} | "
            f"{record['exact_match__held_out_facts__train_frames__sum_wraps']:.3f} | "
            f"{record['exact_match__held_out_facts__train_frames__sum_does_not_wrap']:.3f} | "
            f"{record['top1_is_plain_sum__held_out_facts__train_frames__sum_wraps']:.3f} | "
            f"{record['wikitext2_validation_perplexity']:.2f} |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
