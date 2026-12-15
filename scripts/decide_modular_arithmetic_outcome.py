"""The PRE-REGISTERED decision for pre-registration 04 (mod-13 ring formation; FROZEN 2026-11-29 + Decisions at freeze
+ Amendment 1). Applies src/analysis/modular_arithmetic_preregistered_decisions.py unchanged, via
src/analysis/modular_arithmetic_decision_report.py, to the 20 main runs under --runs-root, and writes
  <output>/decision.json        every per-run summary (recomputed), condition levels, D1-D4 outcomes, D5 descriptives,
                                flags, interpretation choices, provenance, and the sha256 of every input file;
  <output>/decision_report.md   the same as tables.

Refuses (exit 2, nothing written) if any of the 20 runs is missing a file, is incomplete or off the pre-registered
schedule, differs from the frozen grid's config, or is a smoke run; if the local C3 probe (Amendment 1) has not been
added (override: --allow-missing-circular-probe, recorded; the probe is descriptive and changes no outcome); or if the
tracked tree is dirty (override: --allow-dirty-tree, recorded).

  .venv/bin/python scripts/decide_modular_arithmetic_outcome.py --runs-root data/modular_arithmetic_runs --output results/modular_arithmetic_decision/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.modular_arithmetic_decision_report import (  # noqa: E402
    DEFAULT_GRID_PATH,
    MOD13_METHODS,
    ModularDecisionInputError,
    run_modular_decision,
    write_decision_outputs,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=REPO_ROOT / "data" / "modular_arithmetic_runs")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "modular_arithmetic_decision")
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH)
    parser.add_argument("--allow-missing-circular-probe", action="store_true",
                        help="decide without the descriptive local C3 probe (recorded as a flag)")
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
        result = run_modular_decision(args.runs_root, args.grid, provenance,
                                      require_probe=not args.allow_missing_circular_probe)
    except ModularDecisionInputError as error:
        print(str(error), file=sys.stderr)
        return 2
    json_path, report_path = write_decision_outputs(result, args.output)
    decision = result["decision"]
    print(f"wrote {json_path}")
    print(f"wrote {report_path}")
    print(f"step-0 sanity check: {'passed' if decision['step0_sanity_check']['passed'] else 'FAILED (do not interpret)'}")
    for method in MOD13_METHODS:
        print(f"  {method}: D1 {decision['D1_ring_by_mod13_method'][method]}; "
              f"D2 {decision['D2_generalization_by_mod13_method'][method]['label']}")
    print(f"  D3 (F vs A): {decision['D3_timing']['formation_vs_accuracy (primary)']['outcome']}; "
          f"D4: {decision['D4_lora_vs_full']['outcome']}")
    print(f"flags: {len(result['flags'])} (see the report)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
