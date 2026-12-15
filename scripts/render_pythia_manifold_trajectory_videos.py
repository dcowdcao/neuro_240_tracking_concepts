"""Pre-registration 05, step 3b: MP4 videos of each concept's PCA / MDS / UMAP embedding across Pythia checkpoints.

Reads   results/manifold_trajectories/<experiment>/<concept>.json   (scripts/export_pythia_manifold_trajectories.py)
Writes  results/manifold_videos/<experiment>/<concept>__centroids__<site>.mp4   one per site in centroid_picture_sites
        results/manifold_videos/<experiment>/<concept>__prompts__<primary site>.mp4

Usage:
  .venv/bin/python scripts/render_pythia_manifold_trajectory_videos.py --config configs/pythia_160m_calendar_circle_formation.yaml
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def render_one_video(job: tuple[str, str, str, str]) -> str:
    """job = (trajectory JSON path, view, site label, output path). Runs in a worker process."""
    from src.analysis.pretraining_manifold_trajectory_videos import render_pretraining_concept_video

    trajectory_path, view, site_label, output_path = job
    payload = json.loads(Path(trajectory_path).read_text())
    render_pretraining_concept_video(payload, Path(output_path), view, site_label)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    experiment = config["experiment_name"] + ("_SMOKE_TEST" if args.smoke_test else "")
    trajectory_directory = REPO_ROOT / "results" / "manifold_trajectories" / experiment
    video_directory = REPO_ROOT / "results" / "manifold_videos" / experiment
    jobs = []
    for concept in config["concepts"]:
        trajectory_path = trajectory_directory / f"{concept}.json"
        payload = json.loads(trajectory_path.read_text())
        for site_label in payload["centroid_site_labels"]:
            jobs.append((str(trajectory_path), "centroids", site_label,
                         str(video_directory / f"{concept}__centroids__{site_label}.mp4")))
        primary = payload["primary_site_label"]
        jobs.append((str(trajectory_path), "prompts", primary, str(video_directory / f"{concept}__prompts__{primary}.mp4")))

    started = time.time()
    with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for done, output_path in enumerate(pool.imap_unordered(render_one_video, jobs), start=1):
            print(f"  [{done}/{len(jobs)}] {Path(output_path).name} ({(time.time() - started) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
