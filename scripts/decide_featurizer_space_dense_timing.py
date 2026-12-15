"""Pre-registration 11 decision: SAE / BSF onsets and tracking at the dense calendar checkpoints.

Reads the pre-registration 11 outputs (swap_metrics/, fits/ downloaded from the Modal volume), the pre-registration 09
dense runs (data/gate_runs) and pre-registration 09's committed decision; writes decision.json and decision.md.
Rules and interpretation choices: src/analysis/featurizer_space_dense_timing_decision.py.

Usage:
  .venv/bin/python scripts/decide_featurizer_space_dense_timing.py \
      [--results-root results/featurizers_gpt2_dense_prereg11] [--runs-root data/gate_runs] \
      [--gate-dense-decision results/gate_dense_timing_decision/decision.json] \
      [--output-dir results/featurizer_space_dense_timing_decision]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.featurizer_space_dense_timing_decision import (  # noqa: E402
    render_report,
    run_featurizer_space_dense_timing_decision,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results/featurizers_gpt2_dense_prereg11")
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "data/gate_runs")
    parser.add_argument("--gate-dense-decision", type=Path, default=REPO_ROOT / "results/gate_dense_timing_decision/decision.json")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/featurizer_space_dense_timing_decision")
    args = parser.parse_args()
    result = run_featurizer_space_dense_timing_decision(args.results_root, args.runs_root, args.gate_dense_decision)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "decision.json").write_text(json.dumps(result, indent=2, default=float))
    (args.output_dir / "decision.md").write_text(render_report(result))
    print(f"[prereg11-decision] wrote {args.output_dir}/decision.json and decision.md", flush=True)


if __name__ == "__main__":
    main()
