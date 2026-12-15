"""The PRE-REGISTERED decision for the GPT-2 LoRA gate (pre-registration 01, B.5-B.6 + Amendments 1, 3-7, 9-11).

Reads the 54 `seeds`-phase runs of configs/gate_run_grid.yaml under --runs-root (config.json, run_complete.json,
behaviour_by_checkpoint.jsonl, geometry_metrics_by_checkpoint.jsonl) and the base-model L7 noise-floor summaries,
and writes:
  <output>/decision.json        everything (validity, thresholds, per-run and per-condition classes under the frozen
                                Amendment 1c rule and the adopted (deciding) Amendment 3 rule, outcomes A-F, secondaries, flags,
                                provenance, and the sha256 of every input file);
  <output>/decision_report.md   the same as human-readable tables.
Refuses (exit 2) if any expected run is missing or incomplete, or the tracked tree is dirty (Amendment 1g; override
with --allow-dirty-tree, which is recorded). All logic: src/analysis/gate_preregistered_decision.py.

Usage:
  .venv/bin/python scripts/decide_gate_outcome.py --runs-root data/gate_runs --output results/gate_decision/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.gate_preregistered_decision import (  # noqa: E402
    DEFAULT_NOISE_FLOOR_PATHS,
    FROZEN_RULE,
    PROPOSED_RULE,
    GateDecisionInputError,
    run_gate_decision,
    write_decision_outputs,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "data" / "gate_runs")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "gate_decision")
    parser.add_argument("--grid", type=Path, default=REPO_ROOT / "configs" / "gate_run_grid.yaml")
    parser.add_argument("--months-noise-floor", type=Path, default=DEFAULT_NOISE_FLOOR_PATHS["months"])
    parser.add_argument("--days-noise-floor", type=Path, default=DEFAULT_NOISE_FLOOR_PATHS["days_of_week"])
    parser.add_argument("--allow-dirty-tree", action="store_true",
                        help="run from a tree with modified tracked files (recorded in decision.json)")
    args = parser.parse_args(argv)

    provenance = collect_run_provenance()
    if provenance["git_tree_dirty"] and not args.allow_dirty_tree:
        print("Refusing to decide: the tracked working tree is dirty (commit first so the decision maps to a commit). "
              f"Dirty paths: {provenance['git_dirty_paths']}", file=sys.stderr)
        return 2
    provenance["allow_dirty_tree_flag"] = bool(args.allow_dirty_tree)
    try:
        result = run_gate_decision(
            args.runs_root, noise_floor_paths={"months": args.months_noise_floor, "days_of_week": args.days_noise_floor},
            grid_path=args.grid, provenance=provenance)
    except GateDecisionInputError as error:
        print(str(error), file=sys.stderr)
        return 2
    json_path, report_path = write_decision_outputs(result, args.output)
    decision = result["decision"]
    print(f"wrote {json_path}")
    print(f"wrote {report_path}")
    print(f"deciding arm: {decision['deciding_arm']}")
    for rule, label in ((PROPOSED_RULE, "ADOPTED, deciding"), (FROZEN_RULE, "original, reported alongside")):
        outcome = decision["outcome_by_rule"][rule]
        replication = decision["replication"]["outcome_by_rule"][rule]
        print(f"  {rule} ({label}): outcome {outcome['outcome']}"
              f"{' (' + outcome['sub_case'] + ')' if outcome.get('sub_case') else ''}; "
              f"replication {decision['replication']['arm']}: {replication['outcome']}")
    print(f"flags: {len(result['flags'])} (see the report)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
