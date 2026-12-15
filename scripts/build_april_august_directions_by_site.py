"""Pre-registration 16, section 4: the April<->August direction at every site, the centres, and the random directions.

  raw[s]    = normalise(mean(August) - mean(April)) over the 24 Step-0 month templates, from base GPT-2's TL-centred
              month activations at site s (extract_geometry_activations: the gate's single HF -> TransformerLens path,
              the recipe of results/intervention_concept_directions/raw.pt, now at all 13 sites);
  centre[s] = the mean month activation at site s (12 months x 24 templates);
  sae_l7, bsf_l7 = the committed pre-registration 12 directions (results/intervention_concept_directions/{sae,bsf}.pt),
              defined at L7 only;
  random    = seed 20261214, Gaussian, centred over d_model, unit norm, 20 per site.
  V3: raw at L7 (blocks.6.hook_resid_post, site index 7) must have cosine >= 0.999 with the committed raw.pt.

The committed {raw,sae,bsf}.pt are gitignored (*.pt); their sha256 is in the committed
results/intervention_concept_directions/summary.json and is checked here. In a git worktree they live in the main
checkout: pass --committed-directions-directory.

  .venv/bin/python scripts/build_april_august_directions_by_site.py [--committed-directions-directory DIR] [--device cpu]
Writes results/month_token_activation_patching_directions/april_august_directions_by_site.pt and summary.json.
Base GPT-2 only; no trained model is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.month_token_activation_patching import (  # noqa: E402
    APRIL,
    AUGUST,
    FEATURIZER_DIRECTION_SITE,
    HOOK_NAMES,
    NUM_RANDOM_DIRECTIONS,
    SITE_NAMES,
    V3_MIN_COSINE,
)

RANDOM_DIRECTION_SEED = 20261214
COMMITTED_DIRECTIONS_DIRECTORY = REPO_ROOT / "results/intervention_concept_directions"
COMMITTED_DIRECTIONS_SUMMARY = COMMITTED_DIRECTIONS_DIRECTORY / "summary.json"
OUTPUT_DIRECTORY = REPO_ROOT / "results/month_token_activation_patching_directions"
OUTPUT_FILENAME = "april_august_directions_by_site.pt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_committed_direction(directory: Path, source: str, expected_sha256: str):
    """The pre-registration 12 direction file {source}.pt, after checking it is the committed one."""
    import torch

    path = directory / f"{source}.pt"
    if not path.is_file():
        raise SystemExit(f"{path} not found (gitignored; pass --committed-directions-directory, e.g. the main checkout)")
    digest = sha256(path)
    if digest != expected_sha256:
        raise SystemExit(f"{path}: sha256 {digest} differs from the committed summary.json ({expected_sha256})")
    record = torch.load(path, map_location="cpu", weights_only=False)
    return record, path, digest


def random_unit_directions(seed: int, num_sites: int, num_directions: int, d_model: int) -> np.ndarray:
    """[num_sites, num_directions, d_model] float32: Gaussian, centred over d_model, unit norm."""
    gaussian = np.random.default_rng(seed).standard_normal((num_sites, num_directions, d_model))
    centred = gaussian - gaussian.mean(axis=-1, keepdims=True)
    return (centred / np.linalg.norm(centred, axis=-1, keepdims=True)).astype(np.float32)


def main() -> None:
    import torch

    from src.analysis.extract_concept_token_activations import residual_stream_site_names, short_site_label
    from src.interventions.concept_sources import concept_direction_from_month_points
    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model
    from src.training.finetune_gpt2_calendar_gate import extract_geometry_activations
    from src.utils.run_provenance import collect_run_provenance

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--committed-directions-directory", type=Path, default=COMMITTED_DIRECTIONS_DIRECTORY)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--output-directory", type=Path, default=OUTPUT_DIRECTORY)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if list(residual_stream_site_names(12)) != list(HOOK_NAMES) or [short_site_label(h) for h in HOOK_NAMES] != list(SITE_NAMES):
        raise SystemExit("site names of the patching library differ from the gate's residual_stream_site_names")

    committed_summary = json.loads(COMMITTED_DIRECTIONS_SUMMARY.read_text())
    committed = {}
    for source in ("raw", "sae", "bsf"):
        committed[source] = load_committed_direction(args.committed_directions_directory, source,
                                                     committed_summary["sources"][source]["file_sha256"])

    geometry = extract_geometry_activations(load_base_gpt2_hf_model(), device=args.device)
    if [str(s) for s in geometry["site_names"]] != list(HOOK_NAMES):
        raise SystemExit(f"geometry sites {geometry['site_names']} differ from {HOOK_NAMES}")
    months = geometry["month_activations"]  # [13 sites, 12 months, 24 templates, 768], TL-centred
    raw, centre = [], []
    for site in range(len(SITE_NAMES)):
        concept = concept_direction_from_month_points(months[site], "raw")
        raw.append(concept.direction.float())
        centre.append(concept.centre.float())
    raw, centre = torch.stack(raw), torch.stack(centre)
    l7 = SITE_NAMES.index(FEATURIZER_DIRECTION_SITE)
    committed_raw = committed["raw"][0]
    raw_l7_cosine = float(raw[l7] @ committed_raw["direction"].float())
    centre_l7_max_abs_difference = float((centre[l7] - committed_raw["centre"].float()).abs().max())
    random = torch.from_numpy(random_unit_directions(RANDOM_DIRECTION_SEED, len(SITE_NAMES), NUM_RANDOM_DIRECTIONS,
                                                     raw.shape[1]))

    provenance = collect_run_provenance() | {
        "device": args.device,
        "torch_version": torch.__version__,
        "inputs": {f"{source}_pt": {"path": str(Path("results/intervention_concept_directions") / f"{source}.pt"),
                                    "sha256": digest}
                   for source, (_, _, digest) in committed.items()}
                  | {"intervention_concept_directions_summary": {
                      "path": str(COMMITTED_DIRECTIONS_SUMMARY.relative_to(REPO_ROOT)),
                      "sha256": sha256(COMMITTED_DIRECTIONS_SUMMARY)}},
    }
    directions = {
        "site_names": list(SITE_NAMES),
        "hook_names": list(HOOK_NAMES),
        "raw": raw.contiguous(),
        "centre": centre.contiguous(),
        "sae_l7": committed["sae"][0]["direction"].float().clone(),
        "bsf_l7": committed["bsf"][0]["direction"].float().clone(),
        "random": random.contiguous(),
        "random_seed": RANDOM_DIRECTION_SEED,
        "raw_l7_cosine_with_committed": raw_l7_cosine,
        "provenance": provenance,
    }
    args.output_directory.mkdir(parents=True, exist_ok=True)
    output_path = args.output_directory / OUTPUT_FILENAME
    torch.save(directions, output_path)

    adjacent_site_cosines = [float(raw[s] @ raw[s + 1]) for s in range(len(SITE_NAMES) - 1)]
    summary = {
        "preregistration": "docs/preregistration/16_month_token_activation_patching_on_the_counterfactual_calendar.md",
        "definition": {
            "raw": "normalise(mean(August) - mean(April)) over the 24 Step-0 month templates, base GPT-2, TL-centred, per site",
            "centre": "mean month activation (12 months x 24 templates), base GPT-2, TL-centred, per site",
            "sae_l7": "results/intervention_concept_directions/sae.pt direction (pre-registration 12, L7)",
            "bsf_l7": "results/intervention_concept_directions/bsf.pt direction (pre-registration 12, L7)",
            "random": f"numpy default_rng({RANDOM_DIRECTION_SEED}).standard_normal((13, {NUM_RANDOM_DIRECTIONS}, 768)), "
                      "centred over d_model, unit norm, float32",
            "months": {"april": APRIL, "august": AUGUST},
        },
        "output": {"path": str(output_path.relative_to(REPO_ROOT)) if output_path.is_relative_to(REPO_ROOT) else str(output_path),
                   "sha256": sha256(output_path)},
        "site_names": list(SITE_NAMES),
        "hook_names": list(HOOK_NAMES),
        "v3": {"raw_l7_cosine_with_committed": raw_l7_cosine, "threshold": V3_MIN_COSINE,
               "passed": raw_l7_cosine >= V3_MIN_COSINE,
               "centre_l7_max_abs_difference_with_committed": centre_l7_max_abs_difference},
        "checks": {
            "raw_norms": [round(float(x), 7) for x in raw.norm(dim=-1)],
            "raw_max_abs_mean_over_d_model": float(raw.mean(dim=-1).abs().max()),
            "raw_cosine_between_adjacent_sites": [round(x, 4) for x in adjacent_site_cosines],
            "raw_l7_cosine_with_sae_l7": round(float(raw[l7] @ directions["sae_l7"]), 4),
            "raw_l7_cosine_with_bsf_l7": round(float(raw[l7] @ directions["bsf_l7"]), 4),
            "random_max_abs_norm_minus_one": float((random.norm(dim=-1) - 1).abs().max()),
            "random_max_abs_mean_over_d_model": float(random.mean(dim=-1).abs().max()),
            "random_max_abs_cosine_with_raw_same_site": float(torch.einsum("srd,sd->sr", random, raw).abs().max()),
        },
        "provenance": provenance,
    }
    (args.output_directory / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {output_path}")
    print(f"V3: raw L7 cosine with the committed raw.pt = {raw_l7_cosine:.7f} (threshold {V3_MIN_COSINE}); "
          f"centre L7 max |difference| = {centre_l7_max_abs_difference:.2e}")
    if raw_l7_cosine < V3_MIN_COSINE:
        raise SystemExit("V3 FAILED")


if __name__ == "__main__":
    main()
