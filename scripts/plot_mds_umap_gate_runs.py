"""MDS / UMAP figures of month and day representations across the checkpoints of ONE gate run.

Input: a LOCAL run directory containing the geometry_step{NNNNN}.npz files written by
src/training/finetune_gpt2_calendar_gate.py (extract_geometry_activations):
  site_names        [num_sites] str ('blocks.0.hook_resid_pre', 'blocks.0.hook_resid_post', ...)
  month_activations [num_sites, 12, 24, d_model] float32   ([site, value, template, d])
  day_activations   [num_sites, 7, 24, d_model] float32
If the directory has config.json ({"config": {"swap_arm": ...}}), the run's swapped pair is ringed (--highlight auto).

Writes <output-directory> (default <run-directory>/manifold_embeddings/):
  per_checkpoint/<site>/<concept>/<view>_<method>_step{NNNNN}.png   one figure per checkpoint
  trajectory_<site>_<concept>_<view>_<method>.png                   small multiples, Procrustes-aligned to step 0
  manifold_embedding_fidelity.json                                  trustworthiness / Stress-1 / RSA per panel
Views: "centroids" = the 12 (7) value centroids (mean over templates, centered); "prompts" = all 12 x 24 (7 x 24)
per-prompt activations.

Timing (DESIGN_CHANGES #4, update 2026-11-29): figures of TRAINED models are produced only when the experiment's
pre-registered analysis runs. Like the experiment runners, this script prints only paths, never metric values.

Usage:
  .venv/bin/python scripts/plot_mds_umap_gate_runs.py --run-directory <dir with geometry_step*.npz>
  ... --sites L2 L7 --methods mds umap --views centroids prompts --max-trajectory-panels 10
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

from src.analysis.circular_geometry_metrics import centered_value_centroids  # noqa: E402
from src.analysis.extract_concept_token_activations import short_site_label  # noqa: E402
from src.analysis.manifold_embeddings import EMBEDDING_METHODS  # noqa: E402
from src.analysis.plot_manifold_embeddings import (  # noqa: E402
    plot_cyclic_concept_embeddings,
    plot_cyclic_concept_trajectory_grid,
    resolve_site_names,
    select_evenly_spaced_steps,
)
from src.data.calendar_prompt_templates import CONCEPT_NAMES  # noqa: E402
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS  # noqa: E402
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

GEOMETRY_FILE_PATTERN = re.compile(r"^geometry_step(\d+)\.npz$")
ACTIVATION_KEY_BY_CONCEPT = {"months": "month_activations", "days_of_week": "day_activations"}
VIEWS = ("centroids", "prompts")


def find_geometry_files(run_directory: Path) -> dict[int, Path]:
    files = {}
    for path in run_directory.iterdir():
        match = GEOMETRY_FILE_PATTERN.match(path.name)
        if match:
            files[int(match.group(1))] = path
    if not files:
        raise FileNotFoundError(f"no geometry_step*.npz files in {run_directory}")
    return dict(sorted(files.items()))


def highlight_pairs_for_run(run_directory: Path, highlight: str) -> dict[str, tuple[int, int]]:
    """{concept: pair} to ring. 'auto' = the run's swap arm from config.json (none if absent), 'none', or an arm."""
    if highlight == "none":
        return {}
    arm = highlight
    if highlight == "auto":
        config_path = run_directory / "config.json"
        if not config_path.exists():
            return {}
        arm = json.loads(config_path.read_text()).get("config", {}).get("swap_arm")
        if arm is None:
            return {}
    if arm not in SWAP_ARMS:
        raise ValueError(f"unknown swap arm {arm!r}; expected one of {sorted(SWAP_ARMS)}")
    concept, pair, _ = SWAP_ARMS[arm]
    return {concept: tuple(pair)}


def load_site_activations(geometry_files: dict[int, Path], requested_sites: list[str], concepts: list[str]):
    """{step: {concept: {site: [P, T, d] float32}}} for the requested sites only (keeps memory small)."""
    by_step: dict[int, dict] = {}
    site_names = None
    for step, path in geometry_files.items():
        with np.load(path) as data:
            names = [str(name) for name in data["site_names"]]
            if site_names is None:
                site_names = resolve_site_names(requested_sites, names)
            indices = {site: names.index(site) for site in site_names}
            by_step[step] = {
                concept: {site: np.array(data[ACTIVATION_KEY_BY_CONCEPT[concept]][index]) for site, index in indices.items()}
                for concept in concepts
            }
    return by_step, site_names


def view_points(activations: np.ndarray, view: str) -> np.ndarray:
    return centered_value_centroids(activations.astype(np.float64)) if view == "centroids" else activations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, default=None)
    parser.add_argument("--sites", nargs="+", default=["L2", "L7"], help="short labels (L0_embed, L2, ...) or hook names")
    parser.add_argument("--concepts", nargs="+", default=list(ACTIVATION_KEY_BY_CONCEPT), choices=list(ACTIVATION_KEY_BY_CONCEPT))
    parser.add_argument("--methods", nargs="+", default=["mds", "umap"], choices=list(EMBEDDING_METHODS))
    parser.add_argument("--views", nargs="+", default=list(VIEWS), choices=list(VIEWS))
    parser.add_argument("--max-trajectory-panels", type=int, default=10, help="evenly spaced, first and last kept; 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--highlight", type=str, default="auto", help="auto (run's swap arm) | none | <swap arm name>")
    parser.add_argument("--skip-per-checkpoint", action="store_true", help="only write the trajectory grids")
    args = parser.parse_args()

    run_directory = args.run_directory.resolve()
    output_directory = (args.output_directory or run_directory / "manifold_embeddings").resolve()
    geometry_files = find_geometry_files(run_directory)
    highlight_by_concept = highlight_pairs_for_run(run_directory, args.highlight)
    activations_by_step, site_names = load_site_activations(geometry_files, args.sites, args.concepts)
    trajectory_steps = select_evenly_spaced_steps(list(activations_by_step), args.max_trajectory_panels)
    run_name = run_directory.name

    records: list[dict] = []
    for site in site_names:
        site_label = short_site_label(site)
        for concept in args.concepts:
            labels = list(CONCEPT_NAMES[concept])
            pair = highlight_by_concept.get(concept)
            for view in args.views:
                for method in args.methods:
                    common = {"site": site, "site_label": site_label, "concept": concept, "view": view, "method": method}
                    if not args.skip_per_checkpoint:
                        for step, by_concept in activations_by_step.items():
                            path = output_directory / "per_checkpoint" / site_label / concept / f"{view}_{method}_step{step:05d}.png"
                            record = plot_cyclic_concept_embeddings(
                                view_points(by_concept[concept][site], view), labels, method, highlight_pair=pair,
                                title=f"{run_name} | step {step} | {site_label} RAW activations | {concept}", output_path=path,
                                seed=args.seed, concept=concept,
                            )
                            records.append({"kind": "per_checkpoint", "step": step, **common, **record})
                            print(f"[gate-mds-umap] wrote {path}", flush=True)
                    path = output_directory / f"trajectory_{site_label}_{concept}_{view}_{method}.png"
                    panels = plot_cyclic_concept_trajectory_grid(
                        [(step, view_points(activations_by_step[step][concept][site], view)) for step in trajectory_steps],
                        labels, method, highlight_pair=pair,
                        title=f"{run_name} | {site_label} RAW activations | {concept} | {view} | {method.upper()} across checkpoints",
                        output_path=path, seed=args.seed, concept=concept,
                    )
                    records.extend({"kind": "trajectory_panel", **common, **panel} for panel in panels)
                    print(f"[gate-mds-umap] wrote {path}", flush=True)

    summary = {
        "run_directory": str(run_directory),
        "geometry_files": [path.name for path in geometry_files.values()],
        "trajectory_steps": trajectory_steps,
        "sites": site_names,
        "highlight_pairs": {concept: list(pair) for concept, pair in highlight_by_concept.items()},
        "seed": args.seed,
        "provenance": collect_run_provenance(),
        "figures": [
            {**record, "output_path": str(Path(record["output_path"]).relative_to(output_directory))} for record in records
        ],
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_path = output_directory / "manifold_embedding_fidelity.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[gate-mds-umap] wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
