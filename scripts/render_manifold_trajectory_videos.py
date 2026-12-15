"""Render MP4 videos (PCA | MDS | UMAP across checkpoints) from the JSON exports of export_manifold_trajectories.py.

Descriptive only. Prints only paths. Every video is of RAW activations (the titles say so).

Usage:
  .venv/bin/python scripts/render_manifold_trajectory_videos.py [--only <experiment>] [--run <run name>] [--skip-existing] [--workers N]
Output:
  results/manifold_videos/gate/<run>__<concept>.mp4               (centroids view, layer 7)
  results/manifold_videos/gate_dense_timing/<run>__<concept>.mp4  (pre-registration 09 dense-checkpoint reruns; each
                                                                   frame labelled with its step)
  results/manifold_videos/board/<run>.mp4                         (embedding, after layer 1, after layer 2)
  results/manifold_videos/board_map_forcing/<run>.mp4             (pre-registration 07 models; same panes)
  results/manifold_videos/modular_arithmetic/<run>.mp4            (pre-registration 04: numbers 0-12 at L7 and the
                                                                   embedding, task-context prompts, centroids)
  results/manifold_videos/board_lora_gpt2/<run>.mp4               (pre-registration 10: the 64 squares in GPT-2 small
                                                                   fine-tuned on board walks; embedding, L7, L11)
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.manifold_trajectory_videos import (  # noqa: E402
    render_board_video,
    render_gate_video,
    render_modular_arithmetic_video,
)

EXPERIMENTS = ("gate", "gate_dense_timing", "board", "board_map_forcing", "modular_arithmetic", "board_lora_gpt2")


def render_one(experiment: str, input_path: str, output_path: str, concept: str | None) -> str:
    payload = json.loads(Path(input_path).read_text())
    if experiment in ("gate", "gate_dense_timing"):
        render_gate_video(payload, concept, Path(output_path))
    elif experiment == "modular_arithmetic":
        render_modular_arithmetic_video(payload, Path(output_path))
    elif experiment == "board_lora_gpt2":  # 20 checkpoints instead of the board models' 54: each is held longer
        render_board_video(payload, Path(output_path), hold_frames=8, tween_frames=8)
    else:  # board and board_map_forcing: same panes, titles say which
        render_board_video(payload, Path(output_path))
    return f"[manifold-videos] wrote {output_path}"


def planned_videos(input_root: Path, output_root: Path, only: str | None, run: str | None, skip_existing: bool) -> list:
    jobs = []
    for experiment in EXPERIMENTS:
        if only and experiment != only:
            continue
        for path in sorted((input_root / experiment).glob("*.json")):
            if run and path.stem != run:
                continue
            if experiment in ("gate", "gate_dense_timing"):
                concepts = list(json.loads(path.read_text())["concepts"])
                outputs = [(output_root / experiment / f"{path.stem}__{concept}.mp4", concept) for concept in concepts]
            else:
                outputs = [(output_root / experiment / f"{path.stem}.mp4", None)]
            jobs += [(experiment, str(path), str(output), concept) for output, concept in outputs
                     if not (skip_existing and output.exists())]
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-root", type=Path, default=REPO_ROOT / "results/manifold_trajectories")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results/manifold_videos")
    parser.add_argument("--only", choices=list(EXPERIMENTS))
    parser.add_argument("--run", help="render only this run")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    jobs = planned_videos(args.input_root, args.output_root, args.only, args.run, args.skip_existing)
    if args.workers <= 1:
        for job in jobs:
            print(render_one(*job), flush=True)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(render_one, *zip(*jobs)) if jobs else []:
            print(message, flush=True)


if __name__ == "__main__":
    main()
