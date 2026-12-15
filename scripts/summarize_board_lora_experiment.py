"""The PRE-REGISTERED analysis of pre-registration 10 (board maps with LoRA on GPT-2 small; FROZEN 2026-11-30, tag
prereg-10-frozen): sections 4-5 of docs/preregistration/10_board_maps_with_lora_on_gpt2.md, applied by
src/analysis/board_lora_preregistered_decisions.py (pre-registrations 02 / 07's statistics and rules, reused unchanged)
to the 10 lean runs under --runs-root, each paired with its pre-registration 07 twin under --twin-root. Writes
  <output>/decision.json        every per-model statistic (all checkpoints at L7 and the embedding site; all 13 sites
                                at step 0 and 3,000 for the three representations), D1-D3 per method, Q4' (twin step
                                3,000 primary, 20,000 secondary), Q5, flags, interpretation choices, provenance, and the
                                sha256 of every input file;
  <output>/decision_report.md   the same as tables.

Refuses (exit 2, nothing written) if any of the 10 runs is missing a file (including a geometry file at any checkpoint),
is a smoke run, is off the pre-registered 20-checkpoint / 3,000-step schedule, or has a config that differs from the
frozen grid; if a twin is missing or its dataset metadata (labels, held-out edges, walk seeds) differs from the run's; or
if the tracked tree is dirty (override: --allow-dirty-tree, recorded in decision.json). Like the pre-registration 02 / 07
summaries, it prints only paths, never metric values.

  .venv/bin/python scripts/download_board_lora_results_from_modal_volume.py
  .venv/bin/python scripts/summarize_board_lora_experiment.py --runs-root data/board_lora_runs --output results/board_lora_decision/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.board_lora_preregistered_decisions import (  # noqa: E402
    DEFAULT_GRID_PATH,
    DEFAULT_RUNS_ROOT,
    DEFAULT_TWIN_CONFIG_PATH,
    DEFAULT_TWIN_ROOT,
    BoardLoraInputError,
    run_board_lora_analysis,
    write_analysis_outputs,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--twin-root", type=Path, default=DEFAULT_TWIN_ROOT,
                        help="pre-registration 07's results (per-run directories + preregistered_summary/per_model)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "board_lora_decision")
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID_PATH)
    parser.add_argument("--twin-config", type=Path, default=DEFAULT_TWIN_CONFIG_PATH)
    parser.add_argument("--allow-dirty-tree", action="store_true",
                        help="run from a tree with modified tracked files (recorded in decision.json)")
    args = parser.parse_args(argv)

    provenance = collect_run_provenance()
    if provenance["git_tree_dirty"] and not args.allow_dirty_tree:
        print("Refusing to analyse: the tracked working tree is dirty (commit first so the analysis maps to a commit). "
              f"Dirty paths: {provenance['git_dirty_paths']}", file=sys.stderr)
        return 2
    provenance["allow_dirty_tree_flag"] = bool(args.allow_dirty_tree)
    try:
        result = run_board_lora_analysis(args.runs_root, args.twin_root, args.grid, args.twin_config, provenance)
    except BoardLoraInputError as error:
        print(str(error), file=sys.stderr)
        return 2
    json_path, report_path = write_analysis_outputs(result, args.output)
    print(f"wrote {json_path}")
    print(f"wrote {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
