"""MDS and UMAP of month / day-of-week representations in the UNMODIFIED base GPT-2 small (Step 0 geometry).

Same activations as Step 0 (scripts/run_step0_baseline_calendar_circles.py): TransformerLens
HookedTransformer.from_pretrained("gpt2"), concept-word token, all 24 context templates per concept
(src/data/calendar_prompt_templates.py). Default sites: L2 (blocks.1.hook_resid_post) and L7
(blocks.6.hook_resid_post).

For every site x concept x view x method one PNG is written to results/manifold_embeddings_base_gpt2/:
  <site>_<concept>_<view>_<method>.png
    view "centroids": the 12 (7) value centroids, mean over the 24 templates, centered over values
    view "prompts":   all 12 x 24 (7 x 24) per-prompt activations
plus manifold_embedding_fidelity.json (trustworthiness, Stress-1, RSA to the original distances, and cyclic-distance
RSA of the 2-D picture vs the full-dimensional representation, per figure). Visualization only: the Step 0 verdicts
come from the pre-registered C1-C3 criteria, not from these pictures.

Usage:
  .venv/bin/python scripts/plot_mds_umap_base_gpt2_calendar.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.circular_geometry_metrics import centered_value_centroids  # noqa: E402
from src.analysis.extract_concept_token_activations import (  # noqa: E402
    extract_concept_activations_by_value,
    residual_stream_site_names,
    short_site_label,
)
from src.analysis.manifold_embeddings import EMBEDDING_METHODS  # noqa: E402
from src.analysis.plot_manifold_embeddings import plot_cyclic_concept_embeddings, resolve_site_names  # noqa: E402
from src.data.calendar_prompt_templates import CONCEPT_CONTEXT_TEMPLATES, CONCEPT_NAMES  # noqa: E402
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

DEFAULT_SITES = ("blocks.1.hook_resid_post", "blocks.6.hook_resid_post")  # L2, L7
CONCEPT_TITLES = {"months": "months", "days_of_week": "days of the week"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-directory", type=Path, default=REPO_ROOT / "results" / "manifold_embeddings_base_gpt2")
    parser.add_argument("--model-name", type=str, default="gpt2")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--sites", nargs="+", default=list(DEFAULT_SITES), help="hook names or labels (L2, L7, ...)")
    parser.add_argument("--methods", nargs="+", default=["mds", "umap"], choices=list(EMBEDDING_METHODS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    started = time.time()
    provenance = collect_run_provenance()
    torch.manual_seed(args.seed)
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained(args.model_name, device=args.device)
    model.eval()
    sites = resolve_site_names(args.sites, residual_stream_site_names(model.cfg.n_layers))
    output_directory = args.output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    figures = []
    for concept, value_names in CONCEPT_NAMES.items():
        templates = CONCEPT_CONTEXT_TEMPLATES[concept]
        activations_by_site = extract_concept_activations_by_value(model, value_names, templates, sites)
        for site in sites:
            site_label = short_site_label(site)
            activations = activations_by_site[site].astype(np.float64)  # [P, T, d]
            points_by_view = {"centroids": centered_value_centroids(activations), "prompts": activations}
            for view, points in points_by_view.items():
                for method in args.methods:
                    path = output_directory / f"{site_label}_{concept}_{view}_{method}.png"
                    record = plot_cyclic_concept_embeddings(
                        points, list(value_names), method,
                        title=f"Base GPT-2 | {site_label} RAW activations | {CONCEPT_TITLES[concept]} | {method.upper()}",
                        output_path=path, seed=args.seed, concept=concept,
                    )
                    figures.append({"site": site, "site_label": site_label, "concept": concept,
                                    **record, "output_path": path.name})
                    print(f"[base-gpt2-mds-umap] wrote {path}", flush=True)

    summary = {
        "description": "MDS/UMAP of base GPT-2 month/day representations (visualization; Step 0 verdicts are C1-C3).",
        "model_name": args.model_name,
        "sites": sites,
        "num_templates": {concept: len(CONCEPT_CONTEXT_TEMPLATES[concept]) for concept in CONCEPT_NAMES},
        "seed": args.seed,
        "provenance": provenance,
        "runtime_seconds": time.time() - started,
        "figures": figures,
    }
    summary_path = output_directory / "manifold_embedding_fidelity.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[base-gpt2-mds-umap] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
