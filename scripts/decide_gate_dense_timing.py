"""Pre-registration 09 decision: dense-checkpoint gate timing (geometry vs accuracy), from the downloaded runs.

  .venv/bin/python scripts/decide_gate_dense_timing.py [--runs-root data/gate_runs] [--output-dir results/gate_dense_timing_decision]

Reads data/gate_runs/dense_timing__*/ (and the main gate's seeds__NC-* controls for the band); no Modal call.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.gate_dense_timing_decisions import render_report, run_dense_timing_decision  # noqa: E402
from src.analysis.gate_preregistered_decision import json_safe  # noqa: E402


def write_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(json_safe(result), indent=2))
    report_path.write_text(render_report(result))
    return json_path, report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "data" / "gate_runs")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "gate_dense_timing_decision")
    args = parser.parse_args(argv)
    result = run_dense_timing_decision(args.runs_root)
    for path in write_outputs(result, args.output_dir):
        print(f"wrote {path}")
    print(f"PRIMARY (Q1): {result['primary_outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
