"""Exploratory (not pre-registered), 2026-12-06: does E1 remove the April<->August swap from the month words'
representations at every layer, or only the measured direction at layer 7?

For the 3 baselines and the 9 E1 runs at target 0.001 (pre-registration 12), at step 800 and at each of the 12 block
outputs, two measures of the swap on the month tokens (each month averaged over its 24 neutral templates):
  S               the gate's swap score (how far April and August moved toward each other's places along the base
                  model's month circle), read from each run's geometry_metrics_by_checkpoint.jsonl;
  trade fraction  window 0's relational measure (scripts/exploratory/plot_gpt2_finetuning_pca_before_after_calendar_
                  mod13_boards.py: swap_trade_fraction): does April now relate to the 10 unswapped months as April's
                  slot did (0) or as August's slot did (1), in the full 768-d space. It is a ratio b / (a + b) and is
                  undefined when a + b is near 0, so medians are reported.

Inputs: the step-0 and step-800 geometry files from the Modal Volume (gate_runs/<run>/geometry_step*.npz), cached in
results/training_time_interventions/<run>/ (git-ignored, *.npz). Output: results/exploratory/
e1_month_swap_geometry_by_layer.json and a printed table.

  .venv/bin/python scripts/exploratory/e1_month_swap_geometry_by_layer.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT / "scripts" / "figures"))

from src.analysis import training_time_interventions_decisions as d  # noqa: E402

RUNS_DIR = REPOSITORY_ROOT / "results" / "training_time_interventions"
OUTPUT = REPOSITORY_ROOT / "results" / "exploratory" / "e1_month_swap_geometry_by_layer.json"
APRIL, AUGUST, STEPS = 3, 7, (0, 800)


def window0_trade_fraction():
    path = REPOSITORY_ROOT / "scripts" / "exploratory" / "plot_gpt2_finetuning_pca_before_after_calendar_mod13_boards.py"
    spec = importlib.util.spec_from_file_location("window0_calendar_figure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.swap_trade_fraction


def geometry_file(run: str, step: int) -> Path:
    path = RUNS_DIR / run / f"geometry_step{step:05d}.npz"
    if not path.exists():
        import modal

        volume = modal.Volume.from_name("neuro240-results")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"".join(volume.read_file(f"gate_runs/{run}/geometry_step{step:05d}.npz")))
    return path


def month_centroids(path: Path) -> tuple[np.ndarray, list[str]]:
    data = np.load(path)
    return data["month_activations"].astype(np.float64).mean(axis=2), [str(s) for s in data["site_names"]]


def swap_scores(run: str, step: int = 800) -> dict[str, float]:
    for line in (RUNS_DIR / run / "geometry_metrics_by_checkpoint.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["step"] == step:
            return {site: values["months"]["april_august"]["S"] for site, values in record["sites"].items()}
    raise ValueError(f"{run}: no step {step}")


def main() -> None:
    trade_fraction = window0_trade_fraction()
    groups = {"baseline": [d.baseline_run(s) for s in d.SEEDS]}
    groups.update({f"E1_{source}": [d.e1_run(source, 0.001, s) for s in d.SEEDS] for source in d.SOURCES})
    per_run, sites = {}, None
    for runs in groups.values():
        for run in runs:
            base, sites = month_centroids(geometry_file(run, 0))
            tuned, _ = month_centroids(geometry_file(run, 800))
            scores = swap_scores(run)
            per_run[run] = {}
            for index, site in enumerate(sites):
                if index == 0:  # the embedding input (blocks.0.hook_resid_pre): no swap possible before block 0
                    continue
                (april, april_r2), (august, august_r2) = trade_fraction(base[index], tuned[index], APRIL, AUGUST)
                per_run[run][site] = {"S": scores[site], "trade_april": april, "trade_august": august,
                                      "r2_april": april_r2, "r2_august": august_r2}
    summary = {}
    for label, runs in {"baseline": groups["baseline"],
                        "E1_all_directions": [r for k, v in groups.items() if k != "baseline" for r in v]}.items():
        summary[label] = {}
        for site in sites[1:]:
            rows = [per_run[r][site] for r in runs]
            summary[label][site] = {
                "median_S": float(np.median([row["S"] for row in rows])),
                "median_trade_fraction": float(np.median([row[k] for row in rows for k in ("trade_april", "trade_august")])),
                "median_r2": float(np.median([row[k] for row in rows for k in ("r2_april", "r2_august")]))}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps({"note": __doc__.split("\n\n")[0], "step": 800, "summary": summary, "per_run": per_run},
                                 indent=1))
    print(f"{'site':28s} {'baseline S':>10s} {'E1 S':>7s} {'baseline trade':>15s} {'E1 trade':>9s}")
    for site in sites[1:]:
        b, e = summary["baseline"][site], summary["E1_all_directions"][site]
        print(f"{site:28s} {b['median_S']:+10.2f} {e['median_S']:+7.2f} {b['median_trade_fraction']:+15.2f} "
              f"{e['median_trade_fraction']:+9.2f}")
    print("saved", OUTPUT)


if __name__ == "__main__":
    main()
