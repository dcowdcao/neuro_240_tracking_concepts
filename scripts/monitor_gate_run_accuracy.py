"""Check that gate runs' accuracy is increasing, including runs still in progress (read-only on the Modal Volume).

For every run matching --prefix, this downloads behaviour_by_checkpoint.jsonl and prints:
  * the latest step and whether the run is finished;
  * exact-match accuracy on training statements ("train") and on held-out validation counterfactual-critical items
    ("val", the early-stopping metric), at step 0 and at the latest evaluation, plus the best so far;
  * a status.

Statuses (MONITORING HEURISTICS ONLY; they never change the pre-registered stopping or validity rules):
  LEARNING      val improved within the last 5 evaluations
  PLATEAU       no val improvement >= 0.01 for >= 5 evaluations (early stopping will end the run / ended it)
  NOT LEARNING  after >= 5 evaluations, train and val are both still within 0.05 of step 0, so check the run
  TOO EARLY     fewer than 5 evaluations

Usage: .venv/bin/python scripts/monitor_gate_run_accuracy.py --prefix diagnostic_v2__
Live runs work because the Modal wrapper commits the Volume after every evaluation (commit on/after 2026-11-29).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL = str(REPO_ROOT / ".venv/bin/modal")
VOLUME = "neuro240-results"
MIN_EVALUATIONS = 5
MIN_DELTA = 0.01
NOT_LEARNING_MARGIN = 0.05


def list_runs(prefix: str) -> list[str]:
    listing = json.loads(subprocess.run([MODAL, "volume", "ls", VOLUME, "gate_runs/", "--json"],
                                        capture_output=True, text=True, check=True).stdout)
    names = sorted(Path(e.get("Filename") or e.get("filename")).name for e in listing)
    return [n for n in names if n.startswith(prefix) and not n.endswith("_SMOKE_TEST")]


def fetch(run_name: str, filename: str, directory: Path) -> Path | None:
    target = directory / f"{run_name}__{filename}"
    result = subprocess.run([MODAL, "volume", "get", "--force", VOLUME, f"gate_runs/{run_name}/{filename}", str(target)],
                            capture_output=True, text=True)
    return target if result.returncode == 0 and target.exists() else None


def classify(train: list[float], val: list[float]) -> str:
    if len(val) < MIN_EVALUATIONS + 1:
        return "TOO EARLY"
    best, since = val[0], 0
    for v in val[1:]:
        if v >= best + MIN_DELTA:
            best, since = v, 0
        else:
            since += 1
    if max(train) < train[0] + NOT_LEARNING_MARGIN and max(val) < val[0] + NOT_LEARNING_MARGIN:
        return "NOT LEARNING"
    return "PLATEAU" if since >= MIN_EVALUATIONS else "LEARNING"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", default="", help="run-name prefix, e.g. diagnostic_v2__ or lr_sweep_v2__")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        print(f"{'run':62s} {'step':>5s} {'done':>4s}  {'train 0->now':>13s}  {'val 0->now (best)':>22s}  status")
        for run_name in list_runs(args.prefix):
            behaviour = fetch(run_name, "behaviour_by_checkpoint.jsonl", directory)
            if behaviour is None:
                print(f"{run_name:62s} (no behaviour file yet)")
                continue
            config = json.loads((fetch(run_name, "config.json", directory) or Path("/dev/null")).read_text() or "{}")
            arm = config.get("config", {}).get("swap_arm", "april_august")
            metric = config.get("config", {}).get("early_stopping_metric") or f"exact_match__cf_validation__{arm}__answer_differs_from_true_order"
            records = [json.loads(line) for line in behaviour.read_text().splitlines() if line.strip()]
            train = [r.get("exact_match__train_statements_sample", float("nan")) for r in records]
            val = [r.get(metric, float("nan")) for r in records]
            done = fetch(run_name, "run_complete.json", directory) is not None
            print(f"{run_name:62s} {records[-1]['step']:5d} {'yes' if done else 'no':>4s}  "
                  f"{train[0]:5.2f}->{train[-1]:5.2f}  {val[0]:5.2f}->{val[-1]:5.2f} ({max(val):4.2f})  {classify(train, val)}")
            print("    val trajectory:", " ".join(f"{r['step']}:{v:.2f}" for r, v in zip(records, val)))


if __name__ == "__main__":
    main()
