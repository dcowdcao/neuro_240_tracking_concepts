"""Amendment 1d: the swap-metric noise floor and baseline gap on the BASE model, before any fine-tuning.

Measures the base model through the gate's single loading path (Amendment 1e), at the Step 0 analysis site.
1. Fit the fixed circle plane: ridge alpha by the Amendment 1f rule (most frequent C3 alpha across the 12
   outer folds, on all 24 templates; ties go to the larger alpha).
2. Bootstrap the 24 geometry templates 1,000 times (plane fixed). For each swap arm, compute S, the order
   flip and R against the full-template baseline. This is their distribution under NO training.
3. Gap criterion per arm: G >= 30 deg and G >= 4 * sigma_G.
Writes results/gate_noise_floor_base_model/noise_floor_summary.json (with provenance).

Usage:
  .venv/bin/python scripts/estimate_swap_noise_floor_on_base_model.py \
      --step0-summary results/step0_baseline_calendar_circles/step0_summary.json [--smoke-test]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.circular_geometry_metrics import (  # noqa: E402
    LeaveOneValueOutCircularProbe,
    baseline_swapped_pair_angular_gap_degrees,
    fit_circular_probe_on_all_values,
    project_to_circle_plane_angles_degrees,
    swap_score,
    swapped_pair_centroid_distance_ratio,
    swapped_pair_order_flipped,
)
from src.analysis.extract_concept_token_activations import extract_concept_activations_by_value  # noqa: E402
from src.data.calendar_prompt_templates import CONCEPT_CONTEXT_TEMPLATES, CONCEPT_NAMES  # noqa: E402
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS  # noqa: E402
from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hooked_transformer  # noqa: E402
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

MINIMUM_GAP_DEGREES = 30.0
MINIMUM_GAP_IN_BOOTSTRAP_SDS = 4.0


def site_name_from_label(site_label: str) -> str:
    """'L0_embed' -> 'blocks.0.hook_resid_pre'; 'L7' -> 'blocks.6.hook_resid_post' (inverse of short_site_label)."""
    if site_label == "L0_embed":
        return "blocks.0.hook_resid_pre"
    return f"blocks.{int(site_label[1:]) - 1}.hook_resid_post"


def select_plane_ridge_alpha(activations_by_value: np.ndarray, alphas: tuple[float, ...]) -> tuple[float, list[float]]:
    """Amendment 1f: the most frequently chosen alpha across the outer folds (ties -> larger alpha)."""
    probe = LeaveOneValueOutCircularProbe(activations_by_value, alphas=alphas)
    _, chosen_alphas, _ = probe._evaluate(probe_angles := np.linspace(0, 2 * np.pi, activations_by_value.shape[0], endpoint=False))
    del probe_angles
    counts = Counter(chosen_alphas)
    best_count = max(counts.values())
    return max(alpha for alpha, count in counts.items() if count == best_count), chosen_alphas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step0-summary", type=Path, required=True)
    parser.add_argument("--num-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--concept", choices=["months", "days_of_week"], default="months")
    parser.add_argument("--analysis-site", type=str, default=None,
                        help="override the Step 0 selected site label (e.g. under a proposed amendment)")
    args = parser.parse_args()

    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    num_bootstrap = 20 if args.smoke_test else args.num_bootstrap

    step0 = json.loads(args.step0_summary.read_text())
    month_summary = step0["concepts"][args.concept]
    concept_names = CONCEPT_NAMES[args.concept]
    concept_arms = {arm: (pair, order) for arm, (concept, pair, order) in SWAP_ARMS.items() if concept == args.concept}
    site_label = args.analysis_site or month_summary["selected_analysis_site"]
    if site_label is None:
        raise SystemExit(
            f"Step 0 months verdict is {month_summary['verdict']} with no raw-residual analysis site. "
            "Per Amendment 1d / A.4b the noise floor must be computed in the SAE-cluster subspace instead; "
            "not implemented in this script."
        )
    site_name = site_name_from_label(site_label)
    alphas = tuple(step0["config"]["ridge_alphas"])

    model = load_base_gpt2_hooked_transformer(device="cpu")
    activations = extract_concept_activations_by_value(
        model, concept_names, CONCEPT_CONTEXT_TEMPLATES[args.concept], [site_name]
    )[site_name]
    activations = activations.astype(np.float64)  # [P, 24, d]

    plane_alpha, fold_alphas = select_plane_ridge_alpha(activations, alphas)
    weights, target_mean, feature_mean = fit_circular_probe_on_all_values(activations, alpha=plane_alpha)
    baseline_centroids = activations.mean(axis=1)
    baseline_angles = project_to_circle_plane_angles_degrees(baseline_centroids, weights, target_mean, feature_mean)

    rng = np.random.default_rng(args.seed)
    num_templates = activations.shape[1]
    per_arm: dict[str, dict[str, list]] = {arm: {"S": [], "flip": [], "R": [], "gap": []} for arm in concept_arms}
    for _ in range(num_bootstrap):
        template_indices = rng.integers(0, num_templates, num_templates)
        resampled_centroids = activations[:, template_indices, :].mean(axis=1)
        resampled_angles = project_to_circle_plane_angles_degrees(resampled_centroids, weights, target_mean, feature_mean)
        for arm, (pair, _) in concept_arms.items():
            per_arm[arm]["S"].append(swap_score(baseline_angles, resampled_angles, pair))
            per_arm[arm]["flip"].append(swapped_pair_order_flipped(baseline_angles, resampled_angles, pair))
            per_arm[arm]["R"].append(swapped_pair_centroid_distance_ratio(baseline_centroids, resampled_centroids, pair))
            per_arm[arm]["gap"].append(baseline_swapped_pair_angular_gap_degrees(resampled_angles, pair))

    arms_summary = {}
    for arm, (pair, _) in concept_arms.items():
        values = {k: np.array(v, dtype=float) for k, v in per_arm[arm].items()}
        gap = baseline_swapped_pair_angular_gap_degrees(baseline_angles, pair)
        gap_sd = float(values["gap"].std(ddof=1))
        passes_gap = bool(gap >= MINIMUM_GAP_DEGREES and gap >= MINIMUM_GAP_IN_BOOTSTRAP_SDS * gap_sd)
        abs_s_975 = float(np.percentile(np.abs(values["S"]), 97.5))
        r_025 = float(np.percentile(values["R"], 2.5))
        arms_summary[arm] = {
            "swapped_pair": [concept_names[pair[0]], concept_names[pair[1]]],
            "baseline_angles_degrees_of_pair": [float(baseline_angles[pair[0]]), float(baseline_angles[pair[1]])],
            "baseline_gap_G_degrees": gap,
            "bootstrap_gap_sd_degrees": gap_sd,
            "passes_gap_criterion": passes_gap,
            "S_bootstrap": {"mean": float(values["S"].mean()), "sd": float(values["S"].std(ddof=1)),
                            "abs_percentile_97_5": abs_s_975,
                            "percentiles_2_5_97_5": [float(x) for x in np.percentile(values["S"], [2.5, 97.5])]},
            "flip_rate_bootstrap": float(values["flip"].mean()),
            "R_bootstrap": {"mean": float(values["R"].mean()), "percentile_2_5": r_025,
                            "percentile_97_5": float(np.percentile(values["R"], 97.5))},
            "S_min_from_noise_floor": max(0.25, abs_s_975),
            "R_min_noise_floor_term": r_025,
            "note": "R_min = min(0.5, min R over NC runs, R_min_noise_floor_term); the NC term is filled after the gate.",
        }

    summary = {
        "provenance": provenance,
        "smoke_test": args.smoke_test,
        "step0_summary_used": str(args.step0_summary),
        "step0_git_commit": step0.get("provenance", {}).get("git_commit"),
        "analysis_site": site_label,
        "analysis_site_hook": site_name,
        "plane_ridge_alpha": plane_alpha,
        "plane_alpha_chosen_per_outer_fold": fold_alphas,
        "concept": args.concept,
        "baseline_value_angles_degrees": dict(zip(concept_names, [float(a) for a in baseline_angles])),
        "num_bootstrap": num_bootstrap,
        "arms": arms_summary,
    }
    output_directory = REPO_ROOT / "results" / (
        f"gate_noise_floor_base_model_{site_label}" + ("" if args.concept == "months" else f"_{args.concept}")
        + ("_SMOKE_TEST" if args.smoke_test else "")
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "noise_floor_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("provenance",)}, indent=2))


if __name__ == "__main__":
    main()
