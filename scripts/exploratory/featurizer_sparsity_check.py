"""EXPLORATORY (post hoc, not pre-registered): does sparsity change how our SAE / BSF capture the month and day circles?

For the pre-registration 03 G1 base-model fits (featurizer seed 0) at l = 8, 16, 32 active blocks (SAE k = 24, 48, 96),
plus the public gpt2-small-res-jb SAE as reference, on base GPT-2 L7 and the 24 Step-0 templates:
- capture curves (statistical and geometric) up to 256 units, so U90 is not censored at 64;
- circle preservation (pre-registered C1 + C2 + C3) of the full and restricted reconstructions;
- detector selectivity of the statistical-support units (share of a unit's mean activation on its top value;
  1 = fires for one value only, 1/P = no preference; for BSF blocks the activation is the block code's norm).
Reduced permutation counts (exploratory). Prints a table; writes results/exploratory/featurizer_sparsity_check.json.

Usage: .venv/bin/python scripts/exploratory/featurizer_sparsity_check.py <dir with base__<kind>__l<l>__seed0.pt>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis.featurizer_manifold_metrics import analyze_featurizer_on_calendar_concept, encode_to_unit_codes  # noqa: E402
from src.featurizers.activation_caching import (  # noqa: E402
    GPT2_FEATURIZER_SITE,
    cache_calendar_concept_activations,
    load_gpt2_for_featurizers,
)
from src.featurizers.pretrained_sae_reference import load_pretrained_sae_reference  # noqa: E402
from src.featurizers.training import load_featurizer_from_state  # noqa: E402

MAX_UNITS = 256
STATE_DIR = Path(sys.argv[1])


def u90(curve):
    return next((i + 1 for i, value in enumerate(curve) if value >= 0.9), None)


def selectivity(featurizer, normalizer, activations, units):
    num_values, num_templates, dimension = activations.shape
    codes = encode_to_unit_codes(featurizer, normalizer, activations.reshape(num_values * num_templates, dimension))
    magnitude = np.linalg.norm(codes, axis=-1).reshape(num_values, num_templates, -1).mean(axis=1)  # [P, units]
    chosen = magnitude[:, units]
    total = chosen.sum(axis=0)
    share = np.where(total > 0, chosen.max(axis=0) / np.where(total > 0, total, 1), np.nan)
    return float(np.nanmedian(share)) if len(units) else None, int(len(set(chosen.argmax(axis=0).tolist()))) if len(units) else 0


def main():
    model = load_gpt2_for_featurizers(None, device="cpu")
    concepts = cache_calendar_concept_activations(model, GPT2_FEATURIZER_SITE)
    featurizers = []
    for kind in ("batchtopk_sae", "vanilla_bsf"):
        for level in (8, 16, 32):
            state = torch.load(STATE_DIR / f"base__{kind}__l{level}__seed0.pt", weights_only=False)
            featurizer, normalizer, _ = load_featurizer_from_state(state, "cpu")
            featurizers.append((f"{kind} l={level} ({3 * level} active dims)", featurizer, normalizer))
    reference, reference_normalizer = load_pretrained_sae_reference("cpu")
    featurizers.append(("public jb SAE (L0 ~57)", reference, reference_normalizer))

    results = {}
    header = f"{'featurizer':34s} {'concept':13s} {'U90 stat':>8s} {'U90 geom':>8s} {'cap@16 stat':>11s} {'circle full/stat/geom':>22s} {'selectivity':>11s} {'distinct':>8s}"
    print(header)
    for name, featurizer, normalizer in featurizers:
        for concept, activations in concepts.items():
            metrics = analyze_featurizer_on_calendar_concept(
                featurizer, normalizer, activations, max_units=MAX_UNITS, num_permutations_c1=1000,
                num_bootstrap_c2=500, num_permutations_c3=200, num_random_baseline_seeds=1, seed=0)
            capture, geometry = metrics["capture"], metrics["geometry"]
            stat_curve = capture["statistical"]["variance_curve"]
            geom_curve = capture["geometric"]["variance_curve"]
            stat_u90 = u90(stat_curve)
            units = list((capture["statistical"].get("selected_units") or [])[: stat_u90 or 16])
            median_share, distinct = selectivity(featurizer, normalizer, activations, units)
            circles = "/".join("yes" if geometry.get(v, {}).get("circle_present") else "no"
                               for v in ("full_reconstruction", "restricted_to_statistical_support",
                                         "restricted_to_geometric_support"))
            results[f"{name}|{concept}"] = {
                "u90_statistical": stat_u90, "u90_geometric": u90(geom_curve), "statistical_curve": stat_curve,
                "geometric_curve": geom_curve, "circle_full_stat_geom": circles,
                "detector_selectivity_median": median_share, "distinct_top_values": distinct,
                "fvu_on_concept_prompts": metrics.get("fvu_on_concept_prompts")}
            print(f"{name:34s} {concept:13s} {str(stat_u90 or '>256'):>8s} {str(u90(geom_curve) or '>256'):>8s} "
                  f"{stat_curve[15]:11.2f} {circles:>22s} {median_share if median_share is not None else float('nan'):11.2f} "
                  f"{distinct:>5d}/{activations.shape[0]}")
    Path("results/exploratory").mkdir(parents=True, exist_ok=True)
    Path("results/exploratory/featurizer_sparsity_check.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
