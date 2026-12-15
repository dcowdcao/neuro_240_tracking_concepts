"""Pre-registration 12 (DRAFT), stage 0b: download the three p-pilot baselines' behaviour logs from the Modal volume
and apply the pre-registered rule (src/analysis/intervention_critical_fraction_pilot.py).

  .venv/bin/python scripts/select_intervention_critical_fraction.py [--skip-download]
Writes results/intervention_critical_fraction_pilot/{decision.json, <run>/behaviour_by_checkpoint.jsonl}."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.intervention_critical_fraction_pilot import (  # noqa: E402
    CANDIDATE_FRACTIONS,
    load_behaviour_records,
    pilot_run_name,
    select_critical_fraction,
)

VOLUME = "neuro240-results"
OUTPUT_ROOT = REPO_ROOT / "results/intervention_critical_fraction_pilot"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    records = {}
    for fraction in CANDIDATE_FRACTIONS:
        run = pilot_run_name(fraction)
        directory = OUTPUT_ROOT / run
        if not args.skip_download:
            directory.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(REPO_ROOT / ".venv/bin/modal"), "volume", "get", "--force", VOLUME,
                            f"gate_runs/{run}/behaviour_by_checkpoint.jsonl", str(directory / "behaviour_by_checkpoint.jsonl")],
                           check=False, capture_output=True)
        records[fraction] = load_behaviour_records(directory)
    decision = select_critical_fraction(records)
    (OUTPUT_ROOT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(f"outcome {decision['outcome']}, p = {decision['critical_fraction']}")
    for row in decision["rows"]:
        print(f"  p = {row['critical_fraction']:.2f}: EM_cf at step 800 = {row['em_cf_step800']}")


if __name__ == "__main__":
    main()
