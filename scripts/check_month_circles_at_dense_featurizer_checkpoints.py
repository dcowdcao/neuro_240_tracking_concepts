"""Pre-registration 11, descriptive (section 3.3): the month-circle test (C1-C3 of pre-registration 01 A.4, the counts of
pre-registration 03's metrics) at every dense checkpoint 0-200 of the six seed-0 runs, in three spaces:
  - raw activations at L7 (the gate's geometry cache: same prompts and extraction as the featurizers' concept prompts);
  - each SAE / BSF link's months reconstruction restricted to its statistical S90 (featurizer_space_geometry/*.npz);
  - the same restricted to its geometric S90 (secondary).
Local CPU only ($0). Writes results/featurizer_space_dense_timing_circles/circles.json (circle_present, rho_cyclic,
rho_linear, C3 error per entry). Prints counts and paths only.

Usage:
  .venv/bin/python scripts/check_month_circles_at_dense_featurizer_checkpoints.py [--workers 8]
      [--results-root results/featurizers_gpt2_dense_prereg11] [--raw-cache results/gate_geometry_cache_dense_timing_layer7]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.featurizer_space_dense_timing_decision import (  # noqa: E402
    BASE_MODEL_RUN, CONTROL_RUNS, FEATURIZERS, TREATMENT_RUNS, WINDOW_STEPS, link_label,
)

GATE_PRIMARY_SITE = "blocks.6.hook_resid_post"
SUPPORTS = ("statistical", "geometric")
OUTPUT = REPO_ROOT / "results/featurizer_space_dense_timing_circles/circles.json"


def raw_months(raw_cache: Path, run: str, step: int) -> np.ndarray:
    with np.load(raw_cache / run / f"geometry_step{step:05d}.npz") as data:
        names = [str(n) for n in data["site_names"]]
        return np.asarray(data["month_activations"][names.index(GATE_PRIMARY_SITE)], dtype=np.float64)


def featurizer_months(results_root: Path, label: str, support: str) -> np.ndarray | None:
    path = results_root / "featurizer_space_geometry" / f"{label}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        key = f"months__{support}"
        return np.asarray(data[key], dtype=np.float64) if key in data.files else None


def _test(task: tuple) -> tuple[str, dict]:
    from src.analysis.featurizer_manifold_metrics import circle_criteria

    key, loader, arguments = task
    values = loader(*arguments)
    if values is None:
        return key, {"status": "missing"}
    result = circle_criteria(values)
    return key, {k: result[k] for k in ("circle_present", "rho_cyclic", "rho_linear", "c3_mean_angular_error_degrees",
                                        "passes_c1", "passes_c2", "passes_c3")}


RUNS = (*TREATMENT_RUNS, *CONTROL_RUNS)


def plan_tasks(results_root: Path, raw_cache: Path) -> list[tuple]:
    """(key, loader, arguments) per test. Step 0 of every featurizer is the one base-model link shared by all runs:
    it is tested once (under the first run) and copied to the others afterwards."""
    tasks = []
    for run in RUNS:
        for step in WINDOW_STEPS:
            tasks.append((f"raw_activations|{run}|{step}", raw_months, (raw_cache, run, step)))
            for config_id, space in FEATURIZERS.items():
                for support in SUPPORTS:
                    if step == 0 and run != RUNS[0]:
                        continue
                    label = link_label(config_id, BASE_MODEL_RUN if step == 0 else run, step)
                    tasks.append((f"{space}|{support}|{run}|{step}", featurizer_months, (results_root, label, support)))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results/featurizers_gpt2_dense_prereg11")
    parser.add_argument("--raw-cache", type=Path, default=REPO_ROOT / "results/gate_geometry_cache_dense_timing_layer7")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    tasks = plan_tasks(args.results_root, args.raw_cache)
    started = time.time()
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for key, result in pool.map(_test, tasks):
            results[key] = result
    # expand the shared step-0 featurizer entries to every run (same base-model link)
    for run in RUNS[1:]:
        for space in FEATURIZERS.values():
            for support in SUPPORTS:
                results[f"{space}|{support}|{run}|0"] = results[f"{space}|{support}|{RUNS[0]}|0"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"description": "C1-C3 month-circle tests at the dense checkpoints 0-200 (descriptive, "
                                                      "pre-registration 11 section 3.3); keys: <space>[|<support>]|<run>|<step>",
                                       "results": results}, indent=1, default=float))
    missing = sum(1 for v in results.values() if v.get("status") == "missing")
    print(f"[dense-circles] {len(tasks)} tests ({missing} missing inputs) in {time.time() - started:.0f} s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
