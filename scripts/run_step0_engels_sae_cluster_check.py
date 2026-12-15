"""Step 0, A.4b: Engels-method check of month / day circles inside GPT-2's layer-7 SAE-cluster subspace.

Pre-registration 01, A.4b. Activations at `blocks.7.hook_resid_pre` (the concept-word token, Step 0 templates)
are encoded with the `gpt2-small-res-jb` SAE. Each is then reconstructed from ONLY the latents in Engels et al.'s
spectral cluster: months = 251, days = 138, from `gpt-2_layer_7_clusters_spectral_n1000.pkl` at commit ff8c7ee.
As in their `get_cluster_activations`, the reconstruction is sum_i f_i * W_dec[i], without b_dec.
Source: third_party/MultiDimensionalFeatures/sae_multid_feature_discovery/gpt2_days_months_years.py @ ff8c7ee.
C1-C3 then run with the same thresholds and the same development/confirmation template split as Part A.

The pickle was checked with pickletools before loading: it holds only a dict of int lists and no
object-constructing opcodes.

Usage: .venv/bin/python scripts/run_step0_engels_sae_cluster_check.py --config configs/step0_baseline_calendar_circles.yaml [--smoke-test]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_step0_baseline_calendar_circles import evaluate_circle_criteria  # noqa: E402
from src.analysis.extract_concept_token_activations import extract_concept_activations_by_value  # noqa: E402
from src.analysis.plot_calendar_circle_figures import plot_top2_pca_grid  # noqa: E402
from src.data.calendar_prompt_templates import (  # noqa: E402
    CONCEPT_CONTEXT_TEMPLATES,
    CONCEPT_NAMES,
    split_templates_into_development_and_confirmation,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

ENGELS_CLUSTER_FILE = (
    REPO_ROOT / "third_party/MultiDimensionalFeatures/sae_multid_feature_discovery/gpt-2_layer_7_clusters_spectral_n1000.pkl"
)
ENGELS_CLUSTER_ID = {"months": 251, "days_of_week": 138}
SAE_RELEASE, SAE_HOOK = "gpt2-small-res-jb", "blocks.7.hook_resid_pre"


def load_sae(release: str, sae_id: str):
    from sae_lens import SAE

    loaded = SAE.from_pretrained(release, sae_id, device="cpu")
    return loaded[0] if isinstance(loaded, tuple) else loaded


@torch.no_grad()
def reconstruct_from_cluster_latents(sae, activations: np.ndarray, cluster_latents: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """[n, d] activations -> (cluster-only reconstructions [n, d], number of active cluster latents per row)."""
    feature_activations = sae.encode(torch.tensor(activations, dtype=torch.float32))
    cluster_index = torch.tensor(cluster_latents)
    cluster_activations = feature_activations[:, cluster_index]
    reconstruction = cluster_activations @ sae.W_dec[cluster_index]
    return reconstruction.numpy().astype(np.float64), (cluster_activations > 0).sum(dim=1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    if args.smoke_test:
        config.update(c1_num_permutations=50, c2_num_bootstrap=50, c3_num_permutations=20)
    output_directory = REPO_ROOT / "results" / ("step0_engels_sae_cluster_check" + ("_SMOKE_TEST" if args.smoke_test else ""))
    (output_directory / "figures").mkdir(parents=True, exist_ok=True)

    with open(ENGELS_CLUSTER_FILE, "rb") as handle:
        clusters = pickle.load(handle)
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained(config["model_name"], device="cpu").eval()
    sae = load_sae(SAE_RELEASE, SAE_HOOK)

    summary = {"provenance": provenance, "smoke_test": args.smoke_test, "sae": [SAE_RELEASE, SAE_HOOK], "concepts": {}}
    for concept in config["concepts"]:
        words, templates = CONCEPT_NAMES[concept], CONCEPT_CONTEXT_TEMPLATES[concept]
        development, confirmation = split_templates_into_development_and_confirmation(templates, config["template_split_seed"])
        cluster_latents = sorted(int(i) for i in clusters[ENGELS_CLUSTER_ID[concept]])
        raw = extract_concept_activations_by_value(model, words, templates, [SAE_HOOK])[SAE_HOOK]
        num_values, num_templates, d_model = raw.shape
        reconstruction, active_counts = reconstruct_from_cluster_latents(sae, raw.reshape(-1, d_model), cluster_latents)
        reconstruction = reconstruction.reshape(num_values, num_templates, d_model)
        active_counts = active_counts.reshape(num_values, num_templates)
        development_result = evaluate_circle_criteria(reconstruction[:, development, :], config, 0.05, config["random_seed"])
        confirmation_result = evaluate_circle_criteria(reconstruction[:, confirmation, :], config, 0.05, config["random_seed"] + 1)
        passes_both = development_result["passes_all"] and confirmation_result["passes_all"]
        summary["concepts"][concept] = {
            "engels_cluster_id": ENGELS_CLUSTER_ID[concept],
            "cluster_latents": cluster_latents,
            "fraction_prompts_with_any_active_cluster_latent": float((active_counts > 0).mean()),
            "mean_active_cluster_latents_per_prompt": float(active_counts.mean()),
            "development": development_result,
            "confirmation": confirmation_result,
            "passes_on_both_template_halves": bool(passes_both),
        }
        plot_top2_pca_grid(
            {"dev": np.array(development_result["pca_descriptive"]["top2_coordinates"]),
             "confirm": np.array(confirmation_result["pca_descriptive"]["top2_coordinates"])},
            {"dev": tuple(development_result["pca_descriptive"]["explained_variance_ratio_top2"]),
             "confirm": tuple(confirmation_result["pca_descriptive"]["explained_variance_ratio_top2"])},
            list(words), concept, output_directory / "figures" / f"{concept}_cluster_reconstruction_top2_pca.png",
            title=f"GPT-2 L7 resid_pre, {concept}: SAE cluster {ENGELS_CLUSTER_ID[concept]} reconstruction",
        )
        print(f"[{concept}] cluster {ENGELS_CLUSTER_ID[concept]} ({len(cluster_latents)} latents); "
              f"active on {100 * (active_counts > 0).mean():.0f}% of prompts; "
              f"dev pass={development_result['passes_all']} confirm pass={confirmation_result['passes_all']}", flush=True)
    (output_directory / "engels_check_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
