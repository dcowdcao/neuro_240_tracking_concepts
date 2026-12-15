"""Export per-checkpoint PCA / MDS / UMAP coordinates and metrics of runs to JSON (for videos and the explorer).

Descriptive only (see src/analysis/manifold_trajectory_export.py). Prints only paths, never metric values.

Usage:
  .venv/bin/python scripts/export_manifold_trajectories.py --gate-run seeds__T-lora64__april_august__seed1 \
      [--geometry-cache results/gate_geometry_cache] [--synced-runs data/gate_runs]
  .venv/bin/python scripts/export_manifold_trajectories.py --gate-run dense_timing__T-lora16__april_august__seed0 ...
      (pre-registration 09 dense-checkpoint runs: experiment gate_dense_timing; geometry cache default
       results/gate_geometry_cache_dense_timing_layer7, from
       scripts/download_gate_dense_timing_layer7_activations_from_modal_volume.py)
  .venv/bin/python scripts/export_manifold_trajectories.py --board-run-directory <.../board_walk_experiment_8x8/cylinder_seed0>
  .venv/bin/python scripts/export_manifold_trajectories.py --board-run-directory <.../board_map_forcing_8x8/torus_seed1> \
      --experiment board_map_forcing     (pre-registration 07; reads its own per-model summaries by default)
  .venv/bin/python scripts/export_manifold_trajectories.py \
      --board-run-directory results/board_distance_supervision_8x8/*__seed* --experiment board_distance_supervision
      (pre-registration 14: board models also trained to output distances; adds metric, arm, distance accuracy per
       pair class, the left-right seam ratios at every checkpoint, the paired walks-only model's numbers from
       --walks-only-runs, and the final labels copied from the pre-registered per-model summaries)
  .venv/bin/python scripts/export_manifold_trajectories.py --modular-arithmetic-run-directory data/modular_arithmetic_runs/main__*
      (pre-registration 04; the 19 anchor geometry files of each run)
  .venv/bin/python scripts/export_manifold_trajectories.py --board-lora-run-directory data/board_lora_runs/lean__* \
      [--board-lora-decision results/board_lora_decision/decision.json]
      (pre-registration 10: GPT-2 small fine-tuned on the board walks; embedding, L7 and L11)
  .venv/bin/python scripts/export_manifold_trajectories.py --gate-featurizer-space-run seeds__T-full__april_august__seed0 \
      [--featurizer-results results/featurizers_gpt2] [--featurizer-decision results/sae_vs_bsf_decision/decision.json]
      (pre-registration 03: the same gate run seen through its SAE and its BSF, i.e. the L7 activations reconstructed
       from each featurizer's selected units; seed-0 runs with a featurizer chain; writes both featurizers)
  .venv/bin/python scripts/export_manifold_trajectories.py --gate-dense-featurizer-space-run dense_timing__T-full__april_august__seed0 \
      [--dense-featurizer-results results/featurizers_gpt2_dense_prereg11] \
      [--dense-circles results/featurizer_space_dense_timing_circles/circles.json]
      (pre-registration 11: a seed-0 dense run through the pre-registration 08 winners, steps 0-200; both featurizers)
  .venv/bin/python scripts/export_manifold_trajectories.py --board-featurizer-space-run results/board_map_forcing_8x8/torus_seed0
      [--board-featurizer-root results/featurizers_board/board_map_forcing_8x8]
      (pre-registration 03 Amendment 2: a map-forcing board through its SAE and BSF, all 54 checkpoints, embedding site)
Several runs may be given to one flag; --workers N exports them in N processes. --skip-existing skips runs whose JSON
already exists.
Output: results/manifold_trajectories/{gate,gate_dense_timing,board,board_map_forcing,board_distance_supervision,
        modular_arithmetic,board_lora_gpt2}/<run>.json, and results/manifold_trajectories/gate_featurizer_space/{sae_batchtopk,bsf_vanilla}/<run>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.manifold_trajectory_export import (  # noqa: E402
    BOARD_DISTANCE_SUPERVISION_EXPERIMENT,
    BOARD_FEATURIZER_KINDS,
    DENSE_FEATURIZER_CONFIGS,
    export_board_distance_supervision_run,
    export_board_featurizer_space_run,
    FEATURIZER_REPRESENTATION_SPACE,
    export_gate_dense_featurizer_space_run,
    export_board_lora_run,
    export_board_run,
    export_gate_featurizer_space_run,
    export_gate_run,
    export_modular_arithmetic_run,
)

BOARD_SUMMARY_DEFAULTS = {
    "board": REPO_ROOT / "results/board_walk_experiment_8x8/preregistered_summary/per_model",
    "board_map_forcing": REPO_ROOT / "results/board_map_forcing_8x8/preregistered_summary/per_model",
    BOARD_DISTANCE_SUPERVISION_EXPERIMENT: REPO_ROOT / "results/board_distance_supervision_8x8/preregistered_summary/per_model",
}
DENSE_TIMING_PREFIX = "dense_timing__"
GEOMETRY_CACHE_DEFAULTS = {"gate": REPO_ROOT / "results/gate_geometry_cache",
                           "gate_dense_timing": REPO_ROOT / "results/gate_geometry_cache_dense_timing_layer7"}


def gate_experiment(run_name: str) -> str:
    return "gate_dense_timing" if run_name.startswith(DENSE_TIMING_PREFIX) else "gate"


def export_one(kind: str, target: str, args: argparse.Namespace) -> str:
    if kind == "gate":
        experiment = gate_experiment(target)
        cache = args.geometry_cache or GEOMETRY_CACHE_DEFAULTS[experiment]
        output = args.output_root / experiment / f"{target}.json"
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        payload = export_gate_run(cache / target, args.synced_runs / target, experiment=experiment)
    elif kind == "gate_featurizer_space":
        run_name, featurizer = target.split("|")
        output = args.output_root / "gate_featurizer_space" / FEATURIZER_REPRESENTATION_SPACE[featurizer] / f"{run_name}.json"
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        payload = export_gate_featurizer_space_run(args.featurizer_results, args.featurizer_decision,
                                                   args.synced_runs / run_name, featurizer)
    elif kind == "gate_dense_featurizer_space":
        run_name, config_id = target.split("|")
        output = (args.output_root / "gate_dense_timing_featurizer_space" / DENSE_FEATURIZER_CONFIGS[config_id]
                  / f"{run_name}.json")
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        payload = export_gate_dense_featurizer_space_run(args.dense_featurizer_results, args.synced_runs / run_name, config_id,
                                                         args.dense_circles)
    elif kind == "board_featurizer_space":
        run_path, featurizer = target.split("|")
        run = Path(run_path)
        output = (args.output_root / "board_map_forcing_featurizer_space" / BOARD_FEATURIZER_KINDS[featurizer]
                  / f"{run.name}.json")
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        payload = export_board_featurizer_space_run(run, args.board_featurizer_root / run.name, featurizer,
                                                    BOARD_SUMMARY_DEFAULTS["board_map_forcing"] / f"{run.name}.json")
    elif kind == "board":
        run = Path(target)
        output = args.output_root / args.experiment / f"{run.name}.json"
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        summary_directory = args.board_summary or BOARD_SUMMARY_DEFAULTS[args.experiment]
        if args.experiment == BOARD_DISTANCE_SUPERVISION_EXPERIMENT:
            topology, seed = run.name.split("__")[0], run.name.rsplit("seed", 1)[-1]
            payload = export_board_distance_supervision_run(run, summary_directory / f"{run.name}.json",
                                                            args.walks_only_runs / f"{topology}_seed{seed}")
        else:
            payload = export_board_run(run, summary_directory / f"{run.name}.json", experiment=args.experiment)
    elif kind == "board_lora":
        run = Path(target)
        output = args.output_root / "board_lora_gpt2" / f"{run.name}.json"
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        payload = export_board_lora_run(run, args.board_lora_decision)
    else:
        run = Path(target)
        output = args.output_root / "modular_arithmetic" / f"{run.name}.json"
        if args.skip_existing and output.exists():
            return f"[export-manifold-trajectories] exists, skipped {output}"
        payload = export_modular_arithmetic_run(run)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, separators=(",", ":")))
    return f"[export-manifold-trajectories] wrote {output}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gate-run", nargs="+")
    group.add_argument("--board-run-directory", nargs="+", type=Path)
    group.add_argument("--modular-arithmetic-run-directory", nargs="+", type=Path)
    group.add_argument("--board-lora-run-directory", nargs="+", type=Path)
    group.add_argument("--gate-featurizer-space-run", nargs="+")
    group.add_argument("--gate-dense-featurizer-space-run", nargs="+")
    group.add_argument("--board-featurizer-space-run", nargs="+", type=Path)
    parser.add_argument("--geometry-cache", type=Path, default=None,
                        help="gate geometry files (default: results/gate_geometry_cache, or the dense-timing layer-7 cache)")
    parser.add_argument("--synced-runs", type=Path, default=REPO_ROOT / "data/gate_runs")
    parser.add_argument("--board-summary", type=Path, default=None,
                        help="per-model summaries (default: the experiment's preregistered_summary/per_model)")
    parser.add_argument("--experiment", choices=sorted(BOARD_SUMMARY_DEFAULTS), default="board",
                        help="board experiment = output folder (board: pre-registration 02; board_map_forcing: 07; "
                             "board_distance_supervision: 14)")
    parser.add_argument("--walks-only-runs", type=Path, default=REPO_ROOT / "results/board_map_forcing_8x8",
                        help="board_distance_supervision only: the pre-registration 07 runs (<topology>_seed<k>/), the "
                             "paired walks-only models")
    parser.add_argument("--board-lora-decision", type=Path, default=REPO_ROOT / "results/board_lora_decision/decision.json",
                        help="pre-registration 10 decision.json (pre-registered selection tests at L7 / the embedding)")
    parser.add_argument("--featurizer-results", type=Path, default=REPO_ROOT / "results/featurizers_gpt2",
                        help="pre-registration 03 results (fits/, manifold_metrics/, featurizer_space_geometry/)")
    parser.add_argument("--featurizer-decision", type=Path, default=REPO_ROOT / "results/sae_vs_bsf_decision/decision.json")
    parser.add_argument("--dense-featurizer-results", type=Path, default=REPO_ROOT / "results/featurizers_gpt2_dense_prereg11")
    parser.add_argument("--dense-circles", type=Path,
                        default=REPO_ROOT / "results/featurizer_space_dense_timing_circles/circles.json")
    parser.add_argument("--board-featurizer-root", type=Path, default=REPO_ROOT / "results/featurizers_board/board_map_forcing_8x8")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "results/manifold_trajectories")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.gate_run:
        jobs = [("gate", name) for name in args.gate_run]
    elif args.gate_featurizer_space_run:
        jobs = [("gate_featurizer_space", f"{name}|{featurizer}") for name in args.gate_featurizer_space_run
                for featurizer in FEATURIZER_REPRESENTATION_SPACE]
    elif args.gate_dense_featurizer_space_run:
        jobs = [("gate_dense_featurizer_space", f"{name}|{config_id}") for name in args.gate_dense_featurizer_space_run
                for config_id in DENSE_FEATURIZER_CONFIGS]
    elif args.board_featurizer_space_run:
        jobs = [("board_featurizer_space", f"{path}|{featurizer}") for path in args.board_featurizer_space_run if path.is_dir()
                for featurizer in BOARD_FEATURIZER_KINDS]
    elif args.board_run_directory:
        jobs = [("board", str(path)) for path in args.board_run_directory if path.is_dir()]
    elif args.board_lora_run_directory:
        jobs = [("board_lora", str(path)) for path in args.board_lora_run_directory if path.is_dir()]
    else:
        jobs = [("modular_arithmetic", str(path)) for path in args.modular_arithmetic_run_directory if path.is_dir()]
    if args.workers <= 1 or len(jobs) == 1:
        for kind, target in jobs:
            print(export_one(kind, target, args), flush=True)
        return
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(export_one, kind, target, args) for kind, target in jobs]
        for future in futures:
            print(future.result(), flush=True)


if __name__ == "__main__":
    main()
