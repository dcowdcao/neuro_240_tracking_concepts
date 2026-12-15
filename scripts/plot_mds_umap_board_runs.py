"""MDS / UMAP figures of the board-square representations across the checkpoints of ONE board-walk run.

Input: a run directory written by scripts/run_board_walk_experiment.py (results/<experiment>/<topology>_seed<k>/):
  node_representations/step_{NNNNNN}.npz   (NodeTokenRepresentations.to_npz_dict, src/analysis/board_representation_
                                            geometry.py): "site::<hook name>" -> [N*N, d_model] float64, rows indexed
                                            by node_index = row * N + col (NaN rows = square never observed);
                                            "occurrence_counts" -> [N*N]
  dataset_metadata.json                    "topology", "board_size" (fallback: run_summary.json; or --topology/--board-size)
  run_summary.json (optional)              "primary_site" -> the default site

Writes <output-directory> (default <run-directory>/manifold_embeddings/):
  per_checkpoint/<site>/<method>_step{NNNNNN}.png   one figure per checkpoint (colour = row | colour = column)
  trajectory_<site>_<method>.png                    small multiples, Procrustes-aligned to the first checkpoint
  manifold_embedding_fidelity.json                  trustworthiness / Stress-1 / RSA (2-D and full-d vs geodesic)
A checkpoint whose representations contain NaN rows (unobserved squares) is skipped and listed under "skipped".

Timing (DESIGN_CHANGES #4, update 2026-11-29): figures of TRAINED models are produced only when the experiment's
pre-registered analysis runs. Like the experiment runner, this script prints only paths, never metric values.

Usage:
  .venv/bin/python scripts/plot_mds_umap_board_runs.py --run-directory results/<experiment>/torus_seed0
  ... --sites all --methods mds umap --max-trajectory-panels 6
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.extract_concept_token_activations import short_site_label  # noqa: E402
from src.analysis.manifold_embeddings import EMBEDDING_METHODS  # noqa: E402
from src.analysis.plot_manifold_embeddings import (  # noqa: E402
    plot_board_node_embeddings,
    plot_board_node_trajectory_grid,
    resolve_site_names,
    select_evenly_spaced_steps,
)
from src.data.board_topologies import validate_topology_and_board_size  # noqa: E402
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

REPRESENTATION_FILE_PATTERN = re.compile(r"^step_(\d+)\.npz$")
SITE_KEY_PREFIX = "site::"


def find_representation_files(run_directory: Path) -> dict[int, Path]:
    directory = run_directory / "node_representations"
    files = {}
    if directory.is_dir():
        for path in directory.iterdir():
            match = REPRESENTATION_FILE_PATTERN.match(path.name)
            if match:
                files[int(match.group(1))] = path
    if not files:
        raise FileNotFoundError(f"no node_representations/step_*.npz files in {run_directory}")
    return dict(sorted(files.items()))


def read_run_description(run_directory: Path, topology: str | None, board_size: int | None) -> tuple[str, int, str | None]:
    """(topology, board_size, primary_site) from the CLI, dataset_metadata.json, or run_summary.json (in that order)."""
    metadata_path, summary_path = run_directory / "dataset_metadata.json", run_directory / "run_summary.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    resolved_config = summary.get("resolved_config", {})
    topology = topology or metadata.get("topology") or summary.get("topology")
    board_size = board_size or metadata.get("board_size") or resolved_config.get("data", {}).get("board_size")
    if topology is None or board_size is None:
        raise ValueError(f"cannot determine topology/board_size for {run_directory}; pass --topology and --board-size")
    primary_site = summary.get("primary_site") or resolved_config.get("geometry", {}).get("primary_site")
    validate_topology_and_board_size(topology, int(board_size))
    return topology, int(board_size), primary_site


def available_sites(path: Path) -> list[str]:
    with np.load(path) as data:
        return [key[len(SITE_KEY_PREFIX):] for key in data.files if key.startswith(SITE_KEY_PREFIX)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--sites", nargs="+", default=["primary"],
                        help="'primary' (run_summary primary_site, else all), 'all', hook names, or labels (L0_embed, L1, ...)")
    parser.add_argument("--methods", nargs="+", default=["mds", "umap"], choices=list(EMBEDDING_METHODS))
    parser.add_argument("--max-trajectory-panels", type=int, default=6, help="evenly spaced, first and last kept; 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topology", type=str, default=None)
    parser.add_argument("--board-size", type=int, default=None)
    parser.add_argument("--skip-per-checkpoint", action="store_true", help="only write the trajectory grids")
    args = parser.parse_args()

    run_directory = args.run_directory.resolve()
    output_directory = (args.output_directory or run_directory / "manifold_embeddings").resolve()
    topology, board_size, primary_site = read_run_description(run_directory, args.topology, args.board_size)
    representation_files = find_representation_files(run_directory)
    sites_in_files = available_sites(next(iter(representation_files.values())))
    if args.sites == ["all"] or (args.sites == ["primary"] and primary_site is None):
        site_names = sites_in_files
    elif args.sites == ["primary"]:
        site_names = resolve_site_names([primary_site], sites_in_files)
    else:
        site_names = resolve_site_names(args.sites, sites_in_files)
    run_name = run_directory.name

    records: list[dict] = []
    skipped: list[dict] = []
    for site in site_names:
        site_label = short_site_label(site)
        points_by_step: dict[int, np.ndarray] = {}
        for step, path in representation_files.items():
            with np.load(path) as data:
                points = np.array(data[SITE_KEY_PREFIX + site], dtype=np.float64)
            if not np.all(np.isfinite(points)):
                skipped.append({"site": site, "step": step, "reason": "NaN rows (square(s) never observed)"})
                print(f"[board-mds-umap] skipped step {step} at {site_label}: unobserved squares", flush=True)
                continue
            points_by_step[step] = points
        if not points_by_step:
            continue
        trajectory_steps = select_evenly_spaced_steps(list(points_by_step), args.max_trajectory_panels)
        for method in args.methods:
            common = {"site": site, "site_label": site_label, "method": method}
            if not args.skip_per_checkpoint:
                for step, points in points_by_step.items():
                    path = output_directory / "per_checkpoint" / site_label / f"{method}_step{step:06d}.png"
                    record = plot_board_node_embeddings(
                        points, topology, board_size, method, title=f"{run_name} | step {step} | {site_label} RAW activations",
                        output_path=path, seed=args.seed,
                    )
                    records.append({"kind": "per_checkpoint", "step": step, **common, **record})
                    print(f"[board-mds-umap] wrote {path}", flush=True)
            path = output_directory / f"trajectory_{site_label}_{method}.png"
            panels = plot_board_node_trajectory_grid(
                [(step, points_by_step[step]) for step in trajectory_steps], topology, board_size, method,
                title=f"{run_name} | {site_label} RAW activations | {method.upper()} across checkpoints", output_path=path,
                seed=args.seed,
            )
            records.extend({"kind": "trajectory_panel", **common, **panel} for panel in panels)
            print(f"[board-mds-umap] wrote {path}", flush=True)

    summary = {
        "run_directory": str(run_directory),
        "topology": topology,
        "board_size": board_size,
        "representation_files": [str(path.relative_to(run_directory)) for path in representation_files.values()],
        "sites": site_names,
        "seed": args.seed,
        "skipped": skipped,
        "provenance": collect_run_provenance(),
        "figures": [
            {**record, "output_path": str(Path(record["output_path"]).relative_to(output_directory))} for record in records
        ],
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "manifold_embedding_fidelity.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[board-mds-umap] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
