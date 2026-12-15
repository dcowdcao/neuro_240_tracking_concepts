"""Pre-registration 13 (DRAFT), the mod-13 rerun: download the six lr_sweep runs' behaviour logs from the Modal volume
and apply the pre-registered selection rule (src/analysis/modular_rerun_learning_rate_selection.py). Prints the
learning rates to write into configs/modular_arithmetic_rerun_grid.yaml (selected_learning_rates), then commit.

  .venv/bin/python scripts/select_modular_rerun_learning_rates.py [--skip-download]
Writes results/modular_arithmetic_rerun_learning_rate_selection/{decision.json, <run>/behaviour_by_checkpoint.jsonl}."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.modular_rerun_learning_rate_selection import (  # noqa: E402
    SWEEP_LEARNING_RATES,
    select_learning_rate,
    sweep_run_name,
)

VOLUME = "neuro240-results"
OUTPUT_ROOT = REPO_ROOT / "results/modular_arithmetic_rerun_learning_rate_selection"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    decisions = {}
    for method, learning_rates in SWEEP_LEARNING_RATES.items():
        records = {}
        for learning_rate in learning_rates:
            run = sweep_run_name(method, learning_rate)
            path = OUTPUT_ROOT / run / "behaviour_by_checkpoint.jsonl"
            if not args.skip_download:
                path.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([str(REPO_ROOT / ".venv/bin/modal"), "volume", "get", "--force", VOLUME,
                                f"modular_arithmetic_runs/{run}/behaviour_by_checkpoint.jsonl", str(path)],
                               check=False, capture_output=True)
            records[learning_rate] = ([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                                      if path.exists() else None)
        decisions[method] = select_learning_rate(method, records)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "decision.json").write_text(json.dumps(decisions, indent=2) + "\n")
    for method, decision in decisions.items():
        print(f"{method}: {decision['outcome']}, learning rate {decision['learning_rate']}")
        for row in decision["rows"]:
            print(f"  lr {row['learning_rate']:.0e}: trained {row['trained_validation_exact_match']}, "
                  f"held-out {row['held_out_validation_exact_match']}")


if __name__ == "__main__":
    main()
