"""Pre-registration 04 Amendment 1: compute the descriptive C3 circular probe (R3) LOCALLY ($0) from the downloaded
per-checkpoint activations, after the Modal runs, and write it into the files the summary code reads.

For each run directory (one containing geometry_step<N>.npz, behaviour_by_checkpoint.jsonl and the in-container
geometry_metrics_by_checkpoint.jsonl):
  1. add_circular_probe_to_run_directory: the probe at the 19 anchor checkpoints (step 0, multiples of 100, the final
     step), both prompt families at L7, no permutations, seed = step, i.e. the frozen settings. It adds the fields to
     geometry_metrics_by_checkpoint.jsonl; records of other steps and every decision field are unchanged;
  2. summarize_run again -> run_summary.json (now with the descriptive final / step-0 probe errors and the anchor
     completeness check).
Nothing pre-registered for decisions depends on the probe (RING_PRESENT = R1 and R2).

  .venv/bin/python scripts/download_modular_arithmetic_results_from_modal_volume.py      # -> data/modular_arithmetic_runs/
  .venv/bin/python scripts/compute_modular_arithmetic_probe_locally.py data/modular_arithmetic_runs/main__*
  .venv/bin/python scripts/decide_modular_arithmetic_outcome.py --runs-root data/modular_arithmetic_runs --output results/modular_arithmetic_decision/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.modular_arithmetic_preregistered_decisions import (  # noqa: E402
    GEOMETRY_METRICS_FILENAME,
    add_circular_probe_to_run_directory,
    read_jsonl,
    summarize_run,
)

RUN_SUMMARY_FILENAME = "run_summary.json"


def process_run_directory(run_directory: Path, overwrite: bool = False) -> dict:
    started = time.time()
    geometry = add_circular_probe_to_run_directory(run_directory, overwrite=overwrite)
    summary = summarize_run(read_jsonl(run_directory / "behaviour_by_checkpoint.jsonl"), geometry)
    (run_directory / RUN_SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2))
    return {"run_directory": str(run_directory), "seconds": round(time.time() - started, 1),
            "anchor_steps_with_probe": len(summary["circular_probe"]["anchor_steps_with_probe"]),
            "complete": summary["circular_probe"]["complete"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directories", nargs="+", type=Path)
    parser.add_argument("--overwrite", action="store_true", help="recompute anchors that already have the probe")
    args = parser.parse_args()
    run_directories = [d for d in args.run_directories if (d / GEOMETRY_METRICS_FILENAME).is_file()]
    skipped = sorted(set(map(str, args.run_directories)) - set(map(str, run_directories)))
    if skipped:
        print(f"skipping {len(skipped)} path(s) without {GEOMETRY_METRICS_FILENAME}: {skipped}")
    if not run_directories:
        raise SystemExit("no run directory with in-container metrics given")
    for run_directory in run_directories:
        print(json.dumps(process_run_directory(run_directory, overwrite=args.overwrite)), flush=True)


if __name__ == "__main__":
    main()
