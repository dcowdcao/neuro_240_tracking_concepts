"""Pre-registration 05, step 3a: PCA / MDS / UMAP coordinates of every concept at every extracted Pythia checkpoint.

Reads   results/<experiment>/checkpoint_activations/step*.npz, geometry_metrics_by_checkpoint.jsonl,
        behaviour_by_checkpoint.jsonl, formation_summary.json   (run the analysis script first)
Writes  results/manifold_trajectories/<experiment>/<concept>.json   coordinates + fidelity + metric curves
        results/manifold_embeddings_<experiment>/<concept>/trajectory_grid_<view>_<method>.png   static small multiples

Usage:
  .venv/bin/python scripts/export_pythia_manifold_trajectories.py --config configs/pythia_160m_calendar_circle_formation.yaml
"""

from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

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

from src.analysis.circular_geometry_metrics import centered_value_centroids  # noqa: E402
from src.analysis.extract_concept_token_activations import short_site_label  # noqa: E402
from src.analysis.plot_manifold_embeddings import plot_cyclic_concept_trajectory_grid, select_evenly_spaced_steps  # noqa: E402
from src.analysis.pretraining_manifold_trajectory_export import (  # noqa: E402
    assemble_concept_trajectory,
    embed_one_checkpoint,
    per_checkpoint_metrics,
)
from src.data.pretraining_probe_concepts import PRETRAINING_PROBE_CONCEPTS  # noqa: E402
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

GRID_MAX_PANELS = 20


def read_jsonl_by_step(path: Path) -> dict[int, dict]:
    return {record["step"]: record for record in map(json.loads, filter(str.strip, path.read_text().splitlines()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--skip-static-grids", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    experiment = config["experiment_name"] + ("_SMOKE_TEST" if args.smoke_test else "")
    run_directory = REPO_ROOT / "results" / experiment
    geometry = read_jsonl_by_step(run_directory / "geometry_metrics_by_checkpoint.jsonl")
    behaviour = read_jsonl_by_step(run_directory / "behaviour_by_checkpoint.jsonl")
    summary = json.loads((run_directory / "formation_summary.json").read_text())
    activation_files = {
        int(re.search(r"step(\d+)", path.stem).group(1)): path
        for path in sorted((run_directory / "checkpoint_activations").glob("step*.npz"))
    }
    steps = sorted(step for step in activation_files if step in geometry and step in behaviour)
    primary_site, methods = config["primary_site"], tuple(config["embedding_methods"])
    primary_label = short_site_label(primary_site)
    jobs = [(str(activation_files[step]), step, config["concepts"], config["centroid_picture_sites"], primary_site,
             methods, config["random_seed"]) for step in steps]

    started = time.time()
    embedded_by_step: dict[int, dict] = {}
    with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for done, (step, embedded) in enumerate(pool.imap_unordered(embed_one_checkpoint, jobs), start=1):
            embedded_by_step[step] = embedded
            if done % 10 == 0 or done == len(jobs):
                print(f"  embedded {done}/{len(jobs)} checkpoints ({(time.time() - started) / 60:.1f} min)", flush=True)

    trajectory_directory = REPO_ROOT / "results" / "manifold_trajectories" / experiment
    trajectory_directory.mkdir(parents=True, exist_ok=True)
    provenance = collect_run_provenance()
    for concept_name in config["concepts"]:
        concept = PRETRAINING_PROBE_CONCEPTS[concept_name]
        payload = {
            "experiment": "pythia_pretraining",
            "model": config["repository"],
            "concept": concept_name,
            "labels": list(concept.words),
            "is_cyclic": concept.is_cyclic,
            "steps": steps,
            "interim": len(steps) < 154,
            "primary_site_label": primary_label,
            "centroid_site_labels": [short_site_label(site) for site in config["centroid_picture_sites"]],
            "methods": list(methods),
            "formation_step": summary["concepts"][concept_name]["formation_step_F"],
            "behaviour_step": summary["concepts"][concept_name]["behaviour_step_A"],
            "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
            "provenance_git_commit": provenance["git_commit"],
            "metrics": per_checkpoint_metrics(steps, geometry, behaviour, concept_name, primary_label),
            "embeddings": assemble_concept_trajectory(steps, embedded_by_step, concept_name),
        }
        (trajectory_directory / f"{concept_name}.json").write_text(json.dumps(payload))
        print(f"wrote {trajectory_directory / (concept_name + '.json')}", flush=True)

    if args.skip_static_grids:
        return
    grid_steps = set(select_evenly_spaced_steps(steps, GRID_MAX_PANELS))
    figure_root = REPO_ROOT / "results" / f"manifold_embeddings_{experiment}"
    for concept_name in config["concepts"]:
        concept = PRETRAINING_PROBE_CONCEPTS[concept_name]
        centroid_points, prompt_points = [], []
        for step in steps:
            if step not in grid_steps:
                continue
            with np.load(activation_files[step]) as data:
                site_index = [str(name) for name in data["site_names"]].index(primary_site)
                activations = data[f"activations__{concept_name}"][site_index].astype(np.float64)
            centroid_points.append((step, centered_value_centroids(activations)))
            prompt_points.append((step, activations))
        closing_note = "" if concept.is_cyclic else " (not cyclic: ignore the line from twelve back to one)"
        for view, points in (("centroids", centroid_points), ("prompts", prompt_points)):
            for method in methods:
                plot_cyclic_concept_trajectory_grid(
                    points, list(concept.words), method,
                    title=f"{config['repository']} pretraining, {primary_label}: {concept_name} {view}, "
                          f"{len(points)} of {len(steps)} checkpoints{closing_note}",
                    output_path=figure_root / concept_name / f"trajectory_grid_{view}_{method}.png",
                    seed=config["random_seed"], concept=concept_name, abbreviate_labels=concept_name != "number_words",
                )
        print(f"wrote static grids for {concept_name} -> {figure_root / concept_name}", flush=True)


if __name__ == "__main__":
    main()
