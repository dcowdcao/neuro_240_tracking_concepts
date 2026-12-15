"""The PRE-REGISTERED SAE vs BSF decision on the map-forcing board models (pre-registration 03, sections 3-5,
Amendment 2). All logic: src/analysis/sae_vs_bsf_board_preregistered_decision.py.

Reads, under --featurizer-root (as written by scripts/run_board_featurizer_schedule_locally.py):
  sparsity_selection.json, <model>/sweep_fits/*.json (B1), <model>/trajectory/*.json (B3 at every checkpoint, B4 at the
  final one); and pre-registration 07's raw-activation summary per model (--raw-summary-root: behavioural validity, own
  topology SELECTED at the final checkpoint, formation step F_raw). Writes:
  <output>/decision.json       everything: B2 check, RQ2 tables and outcome, B4 variability, RQ4 formation and lags,
                               trajectories, flags, interpretation choices, provenance, input digest;
  <output>/decision_report.md  the same as tables, every number labelled by representation space.

Refuses (exit 2) on any missing or inconsistent input, and on a dirty tracked tree (override with --allow-dirty-tree,
which is recorded).

Usage:
  .venv/bin/python scripts/decide_sae_vs_bsf_board_outcome.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.sae_vs_bsf_board_preregistered_decision import (  # noqa: E402
    BoardDecisionInputError,
    run_board_sae_vs_bsf_decision,
    write_board_decision_outputs,
)
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"


def main(argv: list[str] | None = None, provenance: dict | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--featurizer-root", type=Path, default=None, help="default: results/featurizers_board/<experiment>")
    parser.add_argument("--raw-summary-root", type=Path, default=None,
                        help="default: results/<experiment>/preregistered_summary/per_model")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "sae_vs_bsf_board_decision")
    parser.add_argument("--allow-dirty-tree", action="store_true")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    experiment = config["experiment_name"]
    featurizer_root = args.featurizer_root or REPO_ROOT / "results" / "featurizers_board" / experiment
    raw_summary_root = args.raw_summary_root or REPO_ROOT / "results" / experiment / "preregistered_summary" / "per_model"
    models = [f"{topology}_seed{int(seed)}" for seed in config["data"]["seeds"] for topology in config["data"]["topologies"]]
    sweep_models = [f"{topology}_seed0" for topology in config["data"]["topologies"]]

    provenance = dict(provenance if provenance is not None else collect_run_provenance())
    if provenance.get("git_tree_dirty") and not args.allow_dirty_tree:
        print("Refusing to decide: the tracked working tree is dirty (commit first so the decision maps to a commit). "
              f"Dirty paths: {provenance.get('git_dirty_paths')}", file=sys.stderr)
        return 2
    provenance["allow_dirty_tree_flag"] = bool(args.allow_dirty_tree)
    try:
        result = run_board_sae_vs_bsf_decision(featurizer_root, raw_summary_root, models, sweep_models, provenance)
    except BoardDecisionInputError as error:
        print(str(error), file=sys.stderr)
        return 2
    json_path, report_path = write_board_decision_outputs(result, args.output)
    rq2 = result["rq2"]["boards"]
    rq4 = result["rq4"]["boards"]["by_method"]["statistical"]
    print(f"wrote {json_path}\nwrote {report_path}")
    print(f"RQ2 boards: {rq2['outcome']} (statistical capture; geometric {rq2['secondary_geometric_outcome']})")
    print("RQ4 boards: tracks formation " + ", ".join(f"{t['representation_space']} {t['tracks_formation']}" for t in rq4["tracking"].values())
          + f"; SAE vs BSF {rq4['sae_vs_bsf']['outcome']}")
    print(f"flags: {len(result['flags'])} (see the report)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
