"""Exact cost model for pre-registration 09 (dense-checkpoint gate rerun). No Modal call, no volume read.

Every rate is MEASURED on the main gate's Modal A100 runs:
  * per training step, per checkpoint (behaviour + geometry, an upper bound), per weight save, container overhead:
    scripts/estimate_modular_arithmetic_modal_cost.py:gate_a100_timings (launch records + data/gate_runs behaviour logs);
  * in-container geometry-metric seconds = a + b x checkpoints, least squares over the 54 seeds-phase runs
    (geometry_metrics_seconds in the launch records).
Per run: steps x s/step + n x checkpoint + (n - 1) x weight save + overhead + metrics(n), with n = the dense schedule's
checkpoints up to the run's length.
  * Treatments (early stopping, as the main gate): typical length = the SAME seed's main-run final step
    (data/gate_runs/seeds__<condition>__<arm>__seed<k>/run_complete.json), since the dense rerun trains the same model
    with the same data order; worst case = the step cap.
  * Controls: a fixed length (no early stopping): typical = worst-case length.
Worst case = billing margin x the time at the maximum length. The margin is the LARGEST ratio of the Modal dashboard bill
(COMPUTE_LEDGER.md, actual cost) to the launch's summed wall clock at the A100 list price over the gate's three large
launches (CPU, RAM and container start on top of the GPU): 1.10, 1.15 and 1.21. The model itself reproduces the 54 main
seeds runs' summed wall clock (221.9 modelled vs 221.7 min measured; per run 0.81-1.27x). The launcher's per-block
minutes come from here.

  .venv/bin/python scripts/estimate_gate_dense_timing_cost.py  ->  results/gate_dense_timing_cost_estimate/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from scripts.estimate_modular_arithmetic_modal_cost import A100_40GB_USD_PER_SECOND, gate_a100_timings  # noqa: E402
from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "results" / "gate_dense_timing_cost_estimate"
DENSE_SEGMENTS = [[200, 10], [500, 25], [None, 50]]
# Dashboard bills (USD) copied from COMPUTE_LEDGER.md "Actual cost" for the gate's large launches.
GATE_LAUNCH_DASHBOARD_USD = {"20261129T055354Z.json": 3.75, "20261129T073346Z.json": 6.30, "20261129T080358Z.json": 2.42}
PROPOSED_STEP_CAP = 1200  # = the longest main seeds-phase treatment (early stopping at 1,200)
PROPOSED_CONTROL_STEPS = 700  # = the longest main-gate control
FAMILY = {"T-lora4": "lora", "T-lora16": "lora", "T-lora64": "lora", "T-full": "full",
          "NC-true-full": "full", "NC-true-lora64": "lora"}


def billing_ratios() -> dict[str, float]:
    ratios = {}
    for name, dashboard_usd in GATE_LAUNCH_DASHBOARD_USD.items():
        record = json.loads((REPO_ROOT / "results" / "gate_runs_launch_records" / name).read_text())
        wall = sum(r["wall_clock_seconds"] for r in record["results"])
        ratios[name] = dashboard_usd / (wall * A100_40GB_USD_PER_SECOND)
    return ratios


def billing_margin() -> float:
    """The largest observed bill / list-price ratio, rounded UP to 2 decimals."""
    return math.ceil(max(billing_ratios().values()) * 100) / 100


def metric_seconds_regression() -> tuple[float, float]:
    records = {}
    for path in sorted((REPO_ROOT / "results" / "gate_runs_launch_records").glob("*.json")):
        for result in json.loads(path.read_text()).get("results", []):
            records[result["run_name"]] = result
    xs, ys = [], []
    for name, result in records.items():
        if name.startswith("seeds__") and "SMOKE" not in name and result.get("geometry_metrics_seconds"):
            log = REPO_ROOT / "data" / "gate_runs" / name / "behaviour_by_checkpoint.jsonl"
            xs.append(len(log.read_text().splitlines()))
            ys.append(result["geometry_metrics_seconds"])
    intercept, slope = np.linalg.lstsq(np.stack([np.ones(len(xs)), xs], 1), np.array(ys), rcond=None)[0]
    return float(intercept), float(slope)


def run_seconds(timings: dict, metric_fit: tuple[float, float], family: str, steps: int,
                checkpoints: int | None = None) -> float:
    """Modelled wall clock of one run; checkpoints defaults to the dense schedule's count up to `steps`."""
    t = timings[family]
    if checkpoints is None:
        checkpoints = len(dense_checkpoint_steps(steps, segments_from_config(DENSE_SEGMENTS)))
    return (steps * t["training_step_s"] + checkpoints * t["checkpoint_behaviour_plus_geometry_s"]
            + (checkpoints - 1) * t["weight_save_per_checkpoint_s"] + t["container_overhead_s"]
            + metric_fit[0] + metric_fit[1] * checkpoints)


def model_check_on_main_seeds_runs() -> dict:
    """The model with each main seeds run's OWN (every-100-step) checkpoint count vs its measured wall clock."""
    timings, fit = gate_a100_timings(), metric_seconds_regression()
    measured, modelled = [], []
    for name in ("20261129T073346Z.json", "20261129T080358Z.json"):
        for result in json.loads((REPO_ROOT / "results" / "gate_runs_launch_records" / name).read_text())["results"]:
            run_dir = REPO_ROOT / "data" / "gate_runs" / result["run_name"]
            steps = json.loads((run_dir / "run_complete.json").read_text())["final_step"]
            checkpoints = len((run_dir / "behaviour_by_checkpoint.jsonl").read_text().splitlines())
            family = "full" if "full" in result["run_name"] else "lora"
            measured.append(result["wall_clock_seconds"])
            modelled.append(run_seconds(timings, fit, family, steps, checkpoints))
    ratios = [m / p for m, p in zip(measured, modelled)]
    return {"num_runs": len(ratios), "measured_minutes": sum(measured) / 60, "modelled_minutes": sum(modelled) / 60,
            "per_run_measured_over_modelled_min": min(ratios), "per_run_measured_over_modelled_max": max(ratios)}


def main_run_final_step(condition: str, arm_label: str, seed: int) -> int:
    path = REPO_ROOT / "data" / "gate_runs" / f"seeds__{condition}__{arm_label}__seed{seed}" / "run_complete.json"
    return int(json.loads(path.read_text())["final_step"])


def price_blocks(blocks: list[dict], step_cap: int) -> dict:
    timings, fit, margin = gate_a100_timings(), metric_seconds_regression(), billing_margin()
    out, totals = [], {"typical_usd": 0.0, "worst_case_usd": 0.0, "runs": 0}
    for block in blocks:
        priced = {"block": block["label"], "conditions": {}}
        for condition in block["conditions"]:
            family = FAMILY[condition]
            if "control_num_steps" in block:
                lengths = [int(block["control_num_steps"])] * len(block["seeds"])
                max_length = int(block["control_num_steps"])
            else:
                lengths = [main_run_final_step(condition, block["arm_label"], s) for s in block["seeds"]]
                max_length = step_cap
            typical = [run_seconds(timings, fit, family, length) / 60 for length in lengths]
            worst = margin * run_seconds(timings, fit, family, max_length) / 60
            priced["conditions"][condition] = {
                "expected_lengths": lengths, "max_length": max_length,
                "expected_minutes": round(float(np.mean(typical)), 2), "worst_case_minutes": round(worst, 2),
                "checkpoints_at_max_length": len(dense_checkpoint_steps(max_length, segments_from_config(DENSE_SEGMENTS)))}
            totals["typical_usd"] += sum(typical) * 60 * A100_40GB_USD_PER_SECOND
            totals["worst_case_usd"] += worst * 60 * A100_40GB_USD_PER_SECOND * len(block["seeds"])
            totals["runs"] += len(block["seeds"])
        out.append(priced)
    return {"blocks": out, "totals": {k: round(v, 2) if isinstance(v, float) else v for k, v in totals.items()},
            "metric_seconds_fit": {"intercept_s": fit[0], "per_checkpoint_s": fit[1]}, "gate_a100_timings": timings,
            "dense_segments": DENSE_SEGMENTS, "step_cap": step_cap, "billing_margin": margin,
            "billing_ratios_by_launch": billing_ratios()}


TREATMENT_BLOCKS = [
    {"label": "april_august treatments", "conditions": ["T-lora4", "T-lora16", "T-lora64", "T-full"],
     "arm_label": "april_august", "seeds": [0, 1, 2]},
    {"label": "tuesday_friday treatments", "conditions": ["T-lora16", "T-full"], "arm_label": "tuesday_friday",
     "seeds": [0, 1, 2]},
]


def control_block(concept_label: str, seeds: list[int], steps: int) -> dict:
    return {"label": f"{concept_label} controls", "conditions": ["NC-true-full", "NC-true-lora64"],
            "arm_label": concept_label, "seeds": seeds, "control_num_steps": steps}


def proposed_blocks() -> list[dict]:
    """Option P1, the grid's runs: 18 treatments + month controls x seeds {0, 1} at PROPOSED_CONTROL_STEPS."""
    return TREATMENT_BLOCKS + [control_block("months", [0, 1], PROPOSED_CONTROL_STEPS)]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cap, steps = PROPOSED_STEP_CAP, PROPOSED_CONTROL_STEPS
    options = {
        f"P1 (proposed): cap {cap}; month controls x 2 seeds x {steps} steps": (proposed_blocks(), cap),
        "P2: as P1 + day controls x 1 seed": (proposed_blocks() + [control_block("days_of_week", [0], steps)], cap),
        "P3: as P1 + day controls x 2 seeds (the brief's 8 controls)": (
            proposed_blocks() + [control_block("days_of_week", [0, 1], steps)], cap),
        "P4: as P1 with month controls x 500 steps": (
            TREATMENT_BLOCKS + [control_block("months", [0, 1], 500)], cap),
        "P5: first draft (cap 1500; month controls x 1000 steps)": (
            TREATMENT_BLOCKS + [control_block("months", [0, 1], 1000)], 1500),
    }
    result = {name: price_blocks(blocks, cap) for name, (blocks, cap) in options.items()}
    check = model_check_on_main_seeds_runs()
    (OUTPUT_DIR / "estimate.json").write_text(json.dumps({"options": result, "model_check_on_main_seeds_runs": check},
                                                         indent=2))
    lines = ["# Pre-registration 09 (DRAFT): cost of the dense-checkpoint gate rerun (exact from measured gate timings)", "",
             "`scripts/estimate_gate_dense_timing_cost.py`; no Modal call. Typical = each treatment at its same-seed "
             "main-run length, GPU time at the A100 list price; worst case = every treatment to the step cap, x the "
             f"billing margin {result[next(iter(result))]['billing_margin']:.2f} (largest observed dashboard / list-price "
             "ratio of the gate's launches).", "",
             "| option | runs | typical $ | worst case $ |", "|---|---|---|---|"]
    for name, priced in result.items():
        totals = priced["totals"]
        lines.append(f"| {name} | {totals['runs']} | {totals['typical_usd']:.2f} | {totals['worst_case_usd']:.2f} |")
    lines += ["", "Per-condition minutes of P1 (the grid's values):", ""]
    for block in result[next(iter(result))]["blocks"]:
        for condition, v in block["conditions"].items():
            lines.append(f"- {block['block']}, {condition}: lengths {v['expected_lengths']}, typical {v['expected_minutes']} "
                         f"min, worst case {v['worst_case_minutes']} min ({v['checkpoints_at_max_length']} checkpoints at "
                         f"{v['max_length']} steps)")
    fit = result[next(iter(result))]["metric_seconds_fit"]
    ratios = result[next(iter(result))]["billing_ratios_by_launch"]
    lines += ["", f"In-container metrics: {fit['intercept_s']:.1f} s + {fit['per_checkpoint_s']:.3f} s per checkpoint "
                  "(least squares over the 54 main seeds-phase runs).",
              "Billing ratios (dashboard / list price of the summed wall clock): "
              + ", ".join(f"{name} {ratio:.3f}" for name, ratio in ratios.items()) + ".",
              f"Model check: the {check['num_runs']} main seeds runs, with their own checkpoint counts, sum to "
              f"{check['modelled_minutes']:.1f} modelled vs {check['measured_minutes']:.1f} measured wall-clock minutes "
              f"(per run {check['per_run_measured_over_modelled_min']:.2f}-{check['per_run_measured_over_modelled_max']:.2f}x)."]
    (OUTPUT_DIR / "estimate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
