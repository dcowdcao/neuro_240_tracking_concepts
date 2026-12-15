"""ESTIMATE the in-container time of pre-registration 04's metrics per run (decision 8 at the freeze). No Modal call.

Method (robust to a busy laptop: each timing is the MINIMUM over repeats, interleaved):
  1. Local seconds of ONE checkpoint of compute_modular_geometry_metrics_for_run_directory's work on arrays of the real
     shapes: an anchor checkpoint (with the descriptive C3 probe) and a non-anchor one (without), both prompt families
     at L7 plus point estimates at all 13 sites. Per run = 19 x anchor + 27 x non-anchor (C2's 46 checkpoints).
  2. The container/local CPU ratio: the gate's own in-container metric function (geometry_metrics_seconds in its
     launch records, 9-checkpoint runs) against the same function run locally on synthetic arrays of its shapes.
  3. Estimated container seconds per run = (1) x (2).
  .venv/bin/python scripts/measure_modular_metric_seconds.py   ->  results/modular_arithmetic_cost_estimate/metric_seconds.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.analysis.gate_geometry_metrics import compute_geometry_metrics_for_run_directory  # noqa: E402
from src.analysis.modular_arithmetic_geometry_metrics import cheap_ring_metrics, ring_metrics  # noqa: E402
from src.analysis.modular_arithmetic_preregistered_decisions import is_circular_probe_anchor_step  # noqa: E402
from src.training.finetune_gpt2_modular_arithmetic import dense_checkpoint_steps  # noqa: E402
from src.utils.modular_arithmetic_run_settings import CHECKPOINT_SEGMENTS_C2  # noqa: E402

SITES = np.array(["blocks.0.hook_resid_pre"] + [f"blocks.{i}.hook_resid_post" for i in range(12)])
OUTPUT = REPO_ROOT / "results" / "modular_arithmetic_cost_estimate" / "metric_seconds.json"
REPEATS = 3


def one_checkpoint_seconds(task: np.ndarray, neutral: np.ndarray, anchor: bool) -> float:
    started = time.time()
    for family in (task, neutral):
        ring_metrics(family[7], rsa_permutations=1000, bootstrap_resamples=1000, circular_probe=anchor, seed=0)
        for site in range(family.shape[0]):
            cheap_ring_metrics(family[site])
    return time.time() - started


def gate_metric_function_seconds(rng: np.random.Generator, num_checkpoints: int) -> float:
    with tempfile.TemporaryDirectory() as directory:
        for k in range(num_checkpoints):
            np.savez(Path(directory) / f"geometry_step{k * 100:05d}.npz", site_names=SITES,
                     month_activations=rng.normal(size=(13, 12, 24, 768)).astype(np.float32),
                     day_activations=rng.normal(size=(13, 7, 24, 768)).astype(np.float32))
        started = time.time()
        compute_geometry_metrics_for_run_directory(directory)
        return time.time() - started


def main() -> None:
    rng = np.random.default_rng(0)
    task = rng.normal(size=(13, 13, 16, 768)).astype(np.float32)
    neutral = rng.normal(size=(13, 13, 24, 768)).astype(np.float32)
    steps = dense_checkpoint_steps(3000, tuple(tuple(s) for s in CHECKPOINT_SEGMENTS_C2))
    num_anchor = sum(is_circular_probe_anchor_step(s, 3000) for s in steps)
    records = {}
    for path in sorted((REPO_ROOT / "results" / "gate_runs_launch_records").glob("*.json")):
        for result in json.loads(path.read_text()).get("results", []):
            records[result["run_name"]] = result
    nine = [r["geometry_metrics_seconds"] for name, r in records.items() if name.startswith("seeds__T-lora4__april_august")
            and r.get("geometry_metrics_seconds") and len((REPO_ROOT / "data" / "gate_runs" / name /
                                                            "behaviour_by_checkpoint.jsonl").read_text().splitlines()) == 9]
    anchor_times, plain_times, gate_times = [], [], []
    for _ in range(REPEATS):  # interleaved, so a load spike hits one sample of each rather than all of one
        anchor_times.append(one_checkpoint_seconds(task, neutral, anchor=True))
        plain_times.append(one_checkpoint_seconds(task, neutral, anchor=False))
        gate_times.append(gate_metric_function_seconds(rng, 9))
    anchor, plain, gate_local = min(anchor_times), min(plain_times), min(gate_times)
    gate_container = float(np.mean(nine))
    ratio = gate_container / gate_local
    local_per_run = num_anchor * anchor + (len(steps) - num_anchor) * plain
    result = {"label": "ESTIMATE: min-over-repeats local timing x the gate's container/local ratio",
              "num_checkpoints": len(steps), "num_anchor_checkpoints": num_anchor,
              "local_seconds_anchor_checkpoint": anchor, "local_seconds_other_checkpoint": plain,
              "all_local_samples": {"anchor": anchor_times, "other": plain_times, "gate_9_checkpoints": gate_times},
              "local_seconds_per_run": local_per_run, "gate_local_seconds_9_checkpoints": gate_local,
              "gate_container_seconds_9_checkpoints": gate_container, "container_over_local_ratio": ratio,
              "estimated_container_seconds_per_run": local_per_run * ratio,
              "estimated_container_minutes_per_run": local_per_run * ratio / 60}
    OUTPUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "all_local_samples"}, indent=2))
    print("samples:", json.dumps(result["all_local_samples"]))


if __name__ == "__main__":
    main()
