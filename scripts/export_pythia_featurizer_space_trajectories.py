"""PCA / MDS / UMAP of the Pythia-160m month and day points as seen through the SAE and the BSF at every checkpoint.

Pre-registration 06 fitted one BatchTopK SAE and one Vanilla BSF to L7 at each of the 154 pretraining checkpoints.
This script rebuilds, per checkpoint and featurizer, the concept prompts' L7 activations from only the units the
featurizer selected for the concept (the statistical support of the manifold metrics: the same encode + reconstruct
as the pre-registered "restricted reconstruction"), and embeds them exactly like the raw-activation trajectories
(scripts/export_pythia_manifold_trajectories.py). Descriptive only.

Two stages, both resumable:
  rebuild  featurizer states + manifold points (downloaded from the Modal Volume) + manifold_metrics/<label>.json
           -> <work-dir>/featurizer_space_points/<space>/step<NNNNNN>.npz   (activations__<concept> [1, P, 24, d])
           Each rebuilt point set is checked against the stored metric (cyclic RSA of the restricted reconstruction).
  embed    -> results/manifold_trajectories/pythia_160m_featurizer_space/<space>/<concept>.json

Inputs to download first (no GPU, no Modal compute):
  modal volume get neuro240-results featurizers_pythia_160m/featurizer_states <states-dir>
  modal volume get neuro240-results featurizers_pythia_160m/manifold_points <points-dir>

Usage:
  .venv/bin/python scripts/export_pythia_featurizer_space_trajectories.py --states-dir <dir> --points-dir <dir> \
      --work-dir <dir>
"""

from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.pretraining_manifold_trajectory_export import assemble_concept_trajectory, embed_one_checkpoint  # noqa: E402
from src.analysis.pythia_sae_vs_bsf_across_checkpoints_decision import trajectory_label  # noqa: E402
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7, the site the featurizers were fitted to
CONCEPTS = ("months", "days_of_week")
SUPPORT_METHOD = "statistical"  # the primary capture method of pre-registration 03
SPACE_OF_KIND = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}
METHODS = ("pca", "mds", "umap")
EMBEDDING_SEED = 0
MAXIMUM_RHO_DIFFERENCE = 0.02  # rebuilt points vs the stored restricted-reconstruction cyclic RSA
FEATURIZER_RESULTS = REPO_ROOT / "results/featurizers_pythia_160m"
RAW_TRAJECTORIES = REPO_ROOT / "results/manifold_trajectories/pythia_160m_pretraining_calendar_circles"
OUTPUT = REPO_ROOT / "results/manifold_trajectories/pythia_160m_featurizer_space"


def rebuilt_points_path(work_dir: Path, space: str, step: int) -> Path:
    return work_dir / "featurizer_space_points" / space / f"step{step:06d}.npz"


def rebuild_points(args, steps: list[int], active_blocks: int) -> None:
    """Stage 1: the restricted reconstructions, one small file per checkpoint and featurizer."""
    import torch

    from scripts.train_featurizers_on_gpt2 import featurizer_space_geometry_arrays, load_featurizer_from_state
    from src.analysis.circular_geometry_metrics import (centered_value_centroids, cyclic_distance_matrix,
                                                        euclidean_distance_matrix, spearman_rsa)

    worst = 0.0
    for kind, space in SPACE_OF_KIND.items():
        for done, step in enumerate(steps, start=1):
            target = rebuilt_points_path(args.work_dir, space, step)
            if target.exists():
                continue
            label = trajectory_label(step, kind, active_blocks)
            metrics_record = json.loads((FEATURIZER_RESULTS / "manifold_metrics" / f"{label}.json").read_text())
            with np.load(args.points_dir / f"step{step:06d}.npz") as points:
                concept_activations = {concept: points[concept] for concept in CONCEPTS}
            state = torch.load(args.states_dir / f"{label}.pt", weights_only=False, map_location="cpu")
            featurizer, normalizer, _ = load_featurizer_from_state(state, "cpu")
            arrays = featurizer_space_geometry_arrays(featurizer, normalizer, concept_activations, metrics_record)
            rebuilt = {}
            for concept in CONCEPTS:
                points_by_value = arrays[f"{concept}__{SUPPORT_METHOD}"]
                stored = metrics_record[concept]["geometry"][f"restricted_to_{SUPPORT_METHOD}_support"]["rho_cyclic"]
                centroids = centered_value_centroids(points_by_value.astype(np.float64))
                recomputed = spearman_rsa(euclidean_distance_matrix(centroids), cyclic_distance_matrix(len(centroids)))
                difference = abs(float(recomputed) - float(stored))
                worst = max(worst, difference)
                if difference > MAXIMUM_RHO_DIFFERENCE:
                    raise ValueError(f"{label} {concept}: rebuilt cyclic RSA {recomputed:.4f} != stored {stored:.4f}")
                rebuilt[f"activations__{concept}"] = points_by_value[None].astype(np.float32)  # [1 site, P, T, d]
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, site_names=np.asarray([PRIMARY_SITE]), **rebuilt)
            if done % 20 == 0 or done == len(steps):
                print(f"  rebuilt {space} {done}/{len(steps)} (largest cyclic-RSA difference so far {worst:.4f})", flush=True)


def embed_and_write(args, steps: list[int]) -> None:
    """Stage 2: embed every rebuilt checkpoint and write one trajectory file per featurizer space and concept."""
    provenance = collect_run_provenance()
    for space in SPACE_OF_KIND.values():
        jobs = [(str(rebuilt_points_path(args.work_dir, space, step)), step, list(CONCEPTS), [PRIMARY_SITE], PRIMARY_SITE,
                 METHODS, EMBEDDING_SEED) for step in steps]
        started, embedded_by_step = time.time(), {}
        with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            for done, (step, embedded) in enumerate(pool.imap_unordered(embed_one_checkpoint, jobs), start=1):
                embedded_by_step[step] = embedded
                if done % 20 == 0 or done == len(jobs):
                    print(f"  embedded {space} {done}/{len(jobs)} ({(time.time() - started) / 60:.1f} min)", flush=True)
        for concept in CONCEPTS:
            raw = json.loads((RAW_TRAJECTORIES / f"{concept}.json").read_text())
            if raw["steps"] != steps:
                raise ValueError(f"{concept}: the raw trajectory has different checkpoints")
            payload = {key: raw[key] for key in ("experiment", "model", "concept", "labels", "is_cyclic", "steps",
                                                 "primary_site_label", "methods", "formation_step", "behaviour_step",
                                                 "alignment", "metrics")}
            payload.update(activation_space=space, centroid_site_labels=[raw["primary_site_label"]],
                           support=f"{SUPPORT_METHOD} support of pre-registration 06 (at most 64 units)",
                           provenance_git_commit=provenance["git_commit"],
                           embeddings=assemble_concept_trajectory(steps, embedded_by_step, concept))
            target = OUTPUT / space / f"{concept}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload))
            print(f"wrote {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states-dir", type=Path, required=True, help="downloaded featurizer_states/ (*.pt)")
    parser.add_argument("--points-dir", type=Path, required=True, help="downloaded manifold_points/ (step*.npz)")
    parser.add_argument("--work-dir", type=Path, required=True, help="where the rebuilt points are kept (not in git)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    steps = json.loads((RAW_TRAJECTORIES / "months.json").read_text())["steps"]
    active_blocks = int(json.loads((FEATURIZER_RESULTS / "sparsity_selection.json").read_text())["selected_active_blocks"])
    rebuild_points(args, steps, active_blocks)
    embed_and_write(args, steps)


if __name__ == "__main__":
    main()
