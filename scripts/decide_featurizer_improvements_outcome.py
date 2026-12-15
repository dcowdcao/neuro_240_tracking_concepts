"""The PRE-REGISTERED decision of pre-registration 08 (featurizer training improvements). All logic:
src/analysis/featurizer_improvements_preregistered_decision.py.

Reads --metrics-root (pre-registration 08 fits/, manifold_metrics/, swap_metrics/), --prereg03-root (the reused G1
fits' records) and --gate-runs-root (raw S at L7 at the six swap checkpoints); writes decision.json (with the stage-2
winner, which the launcher's --p08-winner must match) and decision_report.md. Refuses (exit 2) on missing or incomplete
inputs and on a dirty tracked tree (--allow-dirty-tree is recorded).

Usage:
  .venv/bin/python scripts/decide_featurizer_improvements_outcome.py --metrics-root results/featurizers_gpt2_prereg08 \\
      --output results/featurizer_improvements_decision/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.featurizer_improvements_preregistered_decision import (  # noqa: E402
    FeaturizerImprovementsInputError,
    run_featurizer_improvements_decision,
    write_outputs,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402


def main(argv: list[str] | None = None, provenance: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-root", type=Path, default=REPO_ROOT / "results" / "featurizers_gpt2_prereg08")
    parser.add_argument("--prereg03-root", type=Path, default=REPO_ROOT / "results" / "featurizers_gpt2")
    parser.add_argument("--gate-runs-root", type=Path, default=REPO_ROOT / "data" / "gate_runs")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "featurizer_improvements_decision")
    parser.add_argument("--allow-dirty-tree", action="store_true")
    args = parser.parse_args(argv)
    provenance = dict(provenance if provenance is not None else collect_run_provenance())
    if provenance.get("git_tree_dirty") and not args.allow_dirty_tree:
        print(f"Refusing to decide: the tracked working tree is dirty: {provenance.get('git_dirty_paths')}", file=sys.stderr)
        return 2
    provenance["allow_dirty_tree_flag"] = bool(args.allow_dirty_tree)
    try:
        result = run_featurizer_improvements_decision(args.metrics_root, args.prereg03_root, args.gate_runs_root, provenance)
    except FeaturizerImprovementsInputError as error:
        print(str(error), file=sys.stderr)
        return 2
    json_path, report_path = write_outputs(result, args.output)
    print(f"wrote {json_path}\nwrote {report_path}")
    for family, decision in result["families"].items():
        print(f"  {family}: best {decision['best_config_id']} (preserves {decision['best_preserves']}, tracks {decision['best_tracks']})")
    print(f"  stage 2 (100M tokens): {result['stage2']['winner_config_id']}; flags: {len(result['flags'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
