"""The PRE-REGISTERED decision for SAE vs BSF on GPT-2 (pre-registration 03, sections 4-5, Decisions at freeze 6-10,
Amendment 1). All logic: src/analysis/sae_vs_bsf_preregistered_decision.py.

Reads, under --metrics-root (as downloaded by scripts/download_featurizer_results_from_modal_volume.py):
  sparsity_selection.json, fits/*.json, manifold_metrics/*.json (G4 base-model metrics incl. sae_pretrained_jb, and
  every chain link's checkpoint metrics), optionally featurizer_space_geometry/*.npz (section 4.5 swap inputs);
plus the gate's raw-activation decision record (--gate-decision) and, if present, the gate runs' per-checkpoint raw
geometry (--gate-runs-root; default data/gate_runs when that directory exists) for S_raw(t). Writes:
  <output>/decision.json       everything: RQ2 tables and outcome, RQ4 trajectories, noise bands, classes, the
                               pretrained reference, flags, interpretation choices, provenance, sha256 of every input;
  <output>/decision_report.md  the same as tables, with every number and the representation_space labels.
Boards (RQ2/RQ4) are reported as not run (deferred, decision 3), unless --board-decision gives the decision.json of
scripts/decide_sae_vs_bsf_board_outcome.py (Amendment 2), whose outcomes are then embedded.

Refuses (exit 2) on any missing or incomplete input, and on a dirty tracked tree (override with --allow-dirty-tree,
which is recorded).

Usage:
  .venv/bin/python scripts/decide_sae_vs_bsf_outcome.py --metrics-root results/featurizers_gpt2 --output results/sae_vs_bsf_decision/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.sae_vs_bsf_preregistered_decision import (  # noqa: E402
    SaeVsBsfDecisionInputError,
    run_sae_vs_bsf_decision,
    write_decision_outputs,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

DEFAULT_GATE_RUNS_ROOT = REPO_ROOT / "data" / "gate_runs"


def main(argv: list[str] | None = None, provenance: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "sae_vs_bsf_decision")
    parser.add_argument("--gate-decision", type=Path, default=REPO_ROOT / "results" / "gate_decision" / "decision.json")
    parser.add_argument("--gate-runs-root", type=Path, default=None,
                        help=f"gate runs with geometry_metrics_by_checkpoint.jsonl (default {DEFAULT_GATE_RUNS_ROOT} if it exists)")
    parser.add_argument("--board-decision", type=Path, default=None,
                        help="decision.json of the board decision (Amendment 2); default: boards reported as deferred")
    parser.add_argument("--allow-dirty-tree", action="store_true",
                        help="run from a tree with modified tracked files (recorded in decision.json)")
    args = parser.parse_args(argv)

    provenance = dict(provenance if provenance is not None else collect_run_provenance())
    if provenance.get("git_tree_dirty") and not args.allow_dirty_tree:
        print("Refusing to decide: the tracked working tree is dirty (commit first so the decision maps to a commit). "
              f"Dirty paths: {provenance.get('git_dirty_paths')}", file=sys.stderr)
        return 2
    provenance["allow_dirty_tree_flag"] = bool(args.allow_dirty_tree)
    gate_runs_root = args.gate_runs_root
    if gate_runs_root is None and DEFAULT_GATE_RUNS_ROOT.is_dir():
        gate_runs_root = DEFAULT_GATE_RUNS_ROOT
    provenance["gate_runs_root"] = str(gate_runs_root) if gate_runs_root else None
    try:
        board_decision = json.loads(args.board_decision.read_text()) if args.board_decision else None
        result = run_sae_vs_bsf_decision(args.metrics_root, args.gate_decision, gate_runs_root, provenance, board_decision)
    except SaeVsBsfDecisionInputError as error:
        print(str(error), file=sys.stderr)
        return 2
    json_path, report_path = write_decision_outputs(result, args.output)
    rq2 = result["rq2"]["gpt2"]
    print(f"wrote {json_path}\nwrote {report_path}")
    print(f"RQ2 GPT-2 outcome: {rq2['outcome']} ({rq2['decided_by']}); days replication {rq2['replication_days_outcome']}; "
          f"geometric capture {rq2['secondary_geometric_outcome']}")
    print(f"RQ4 GPT-2: rule applies: {result['rq4']['gpt2']['rule_applies']}; "
          f"featurizer-space swap metrics computed: {result['rq4']['gpt2']['swap_metrics_computed']}")
    print(f"flags: {len(result['flags'])} (see the report)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
