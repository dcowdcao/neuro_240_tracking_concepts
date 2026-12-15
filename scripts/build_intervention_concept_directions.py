"""Pre-registration 12 (DRAFT): the three concept directions of the shaping / steering interventions (E1-E4).

  v = dom(August, April) = mean(August) - mean(April), normalised (Fel et al. 2026b's difference-of-means direction),
  computed from base GPT-2's month activations at L7 (blocks.6.hook_resid_post, 12 months x 24 templates; step 0 of
  the gate dense-timing runs, identical in every run), in three spaces:
    raw - the activations themselves;
    sae - their reconstruction from only the month units (statistical S90) of the pre-registration 08 SAE winner,
          sae_k48_owt (= base__batchtopk_sae__l16__seed0);
    bsf - the same with the BSF winner, bsf3_l16_owt (= base__vanilla_bsf__l16__seed0).

  .venv/bin/python scripts/build_intervention_concept_directions.py [--upload]
Writes results/intervention_concept_directions/{raw,sae,bsf}.pt (read by the trainer's concept_direction_path; .pt is
not committed) and summary.json (committed: the directions, centres, unit counts, cosines, input hashes). --upload
puts the .pt files on the Modal volume at intervention_concept_directions/ (no compute)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.interventions.concept_sources import concept_direction  # noqa: E402

OUTPUT = REPO_ROOT / "results/intervention_concept_directions"
SITE = "blocks.6.hook_resid_post"
BASE_ACTIVATIONS = sorted((REPO_ROOT / "results/gate_geometry_cache_dense_timing_layer7").glob("*/geometry_step00000.npz"))
WINNERS = {
    "sae": ("sae_k48_owt", "results/featurizers_gpt2/featurizer_states/base__batchtopk_sae__l16__seed0.pt"),
    "bsf": ("bsf3_l16_owt", "results/featurizers_gpt2/featurizer_states/base__vanilla_bsf__l16__seed0.pt"),
}
VOLUME = "neuro240-results"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_month_activations() -> tuple[np.ndarray, list[str]]:
    """[12, 24, 768] at L7 from step 0; every cached run's step 0 must agree (it is the same base model)."""
    arrays = []
    for path in BASE_ACTIVATIONS:
        with np.load(path) as data:
            sites = [str(s) for s in data["site_names"]]
            arrays.append(np.asarray(data["month_activations"][sites.index(SITE)], dtype=np.float32))
    if not arrays:
        raise SystemExit("no step-0 activations under results/gate_geometry_cache_dense_timing_layer7")
    worst = max(float(np.abs(a - arrays[0]).max()) for a in arrays)
    if worst > 1e-3:
        raise SystemExit(f"step-0 activations differ across runs by {worst}")
    return arrays[0], [str(p.relative_to(REPO_ROOT)) for p in BASE_ACTIVATIONS]


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    months, sources = base_month_activations()
    directions = {"raw": concept_direction("raw", months)}
    inputs = {"base_activations": sources, "base_activations_sha256": sha256(REPO_ROOT / sources[0])}
    for source, (config_id, state_path) in WINNERS.items():
        record = json.loads((REPO_ROOT / f"results/featurizers_gpt2_prereg08/manifold_metrics/p08__{config_id}__seed0.json").read_text())
        if Path(record["state"]).name != Path(state_path).name:
            raise SystemExit(f"{config_id}: its metrics record points to {record['state']}, not {state_path}")
        state = torch.load(REPO_ROOT / state_path, map_location="cpu", weights_only=False)
        directions[source] = concept_direction(source, months, state, record)
        inputs[f"{source}_state"] = state_path
        inputs[f"{source}_state_sha256"] = sha256(REPO_ROOT / state_path)
        inputs[f"{source}_config_id"] = config_id
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {"definition": "v = normalise(mean(August) - mean(April)) over the 24 templates, base GPT-2, L7", "site": SITE,
               "inputs": inputs, "sources": {}}
    vectors = {}
    for source, concept in directions.items():
        direction = torch.as_tensor(concept.direction, dtype=torch.float32)
        centre = torch.as_tensor(concept.centre, dtype=torch.float32)
        torch.save({"source": source, "direction": direction, "centre": centre, "detail": concept.detail},
                   OUTPUT / f"{source}.pt")
        vectors[source] = direction.numpy()
        summary["sources"][source] = {"detail": concept.detail, "norm": float(direction.norm()),
                                      "direction": [round(float(x), 7) for x in direction],
                                      "centre": [round(float(x), 6) for x in centre],
                                      "file_sha256": sha256(OUTPUT / f"{source}.pt")}
    summary["cosines"] = {f"{a}_vs_{b}": round(float(vectors[a] @ vectors[b]), 4)
                          for i, a in enumerate(vectors) for b in list(vectors)[i + 1:]}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("cosines:", summary["cosines"], "| units:", {s: d.detail.get("num_units") for s, d in directions.items()})
    if args.upload:
        for source in directions:
            subprocess.run([str(REPO_ROOT / ".venv/bin/modal"), "volume", "put", "--force", VOLUME,
                            str(OUTPUT / f"{source}.pt"), f"intervention_concept_directions/{source}.pt"], check=True)
        print("uploaded to", VOLUME, "intervention_concept_directions/")


if __name__ == "__main__":
    main()
