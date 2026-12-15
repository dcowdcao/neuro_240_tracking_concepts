"""Copy the distance-supervised board runs from the Modal Volume into the local results tree (read-only on Modal).

board_runs/board_distance_supervision_8x8/<topology>__<metric>__<arm>__seed<k>/ ->
results/board_distance_supervision_8x8/<topology>__<metric>__<arm>__seed<k>/. Per run it fetches the small top-level
files (run summary, dataset metadata, evaluation and geometry records, training log) and the node_representations/,
persistence_diagrams/ and distance_predictions/ folders. The weights (checkpoints/) stay on the Volume unless
--include-checkpoints is given. A run without run_summary.json on the Volume (not finished) is reported and skipped.

Usage:
  .venv/bin/python scripts/download_board_distance_supervision_from_modal_volume.py --stage 1
  .venv/bin/python scripts/download_board_distance_supervision_from_modal_volume.py --stage 2
  .venv/bin/python scripts/download_board_distance_supervision_from_modal_volume.py                 # both stages
  .venv/bin/python scripts/download_board_distance_supervision_from_modal_volume.py --only 'mobius__*' --include-checkpoints
  .venv/bin/python scripts/download_board_distance_supervision_from_modal_volume.py --smoke-test    # the Modal smoke runs

This makes Modal CLI calls (`modal volume get`), so run it only after the runs have finished. The fetching itself is
scripts/download_board_campaign_from_modal_volume.py's (pre-registration 07).
"""

from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.download_board_campaign_from_modal_volume import GEOMETRY_FOLDERS, TOP_LEVEL_FILES, download  # noqa: E402
from src.utils.board_distance_supervision_run_grid import (  # noqa: E402
    distance_supervision_run_name,
    list_distance_supervision_runs,
)

CONFIG_PATH = REPO_ROOT / "configs" / "board_distance_supervision_8x8.yaml"
DISTANCE_FOLDERS = ("distance_predictions",)
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
SMOKE_TEST_CONDITIONS = (("torus", "uniform", "all_pairs", 0), ("mobius", "curved", "leak_free", 0))  # as the launcher


def plan_downloads(config: dict, stage: int | None = None, smoke_test: bool = False, include_checkpoints: bool = False,
                   results_root: Path = REPO_ROOT / "results") -> list[dict]:
    """One entry per (run, file or folder): remote path on the Volume, local path, and kind ('file' / 'folder')."""
    experiment = config["experiment_name"]
    if smoke_test:
        experiment += SMOKE_TEST_SUFFIX
        remote_root = f"board_runs/smoke_tests/{experiment}"
        runs = [distance_supervision_run_name(*condition) for condition in SMOKE_TEST_CONDITIONS]
    else:
        remote_root = f"board_runs/{experiment}"
        runs = [run["run_name"] for run in list_distance_supervision_runs(config, stage)]
    local_root = results_root / experiment
    folders = GEOMETRY_FOLDERS + DISTANCE_FOLDERS + (("checkpoints",) if include_checkpoints else ())
    entries = []
    for run in runs:
        entries += [{"run": run, "kind": "file", "remote": f"{remote_root}/{run}/{name}", "local": local_root / run / name}
                    for name in TOP_LEVEL_FILES]
        entries += [{"run": run, "kind": "folder", "remote": f"{remote_root}/{run}/{name}", "local": local_root / run / name}
                    for name in folders]
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", type=int, choices=(1, 2), default=None, help="default: both stages")
    parser.add_argument("--smoke-test", action="store_true", help="fetch the Modal smoke-test runs instead")
    parser.add_argument("--include-checkpoints", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated fnmatch patterns on <topology>__<metric>__<arm>__seed<k>")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    entries = plan_downloads(yaml.safe_load(CONFIG_PATH.read_text()), args.stage, args.smoke_test, args.include_checkpoints,
                             args.results_root)
    patterns = [pattern.strip() for pattern in args.only.split(",") if pattern.strip()]
    if patterns:
        entries = [entry for entry in entries if any(fnmatch.fnmatchcase(entry["run"], p) for p in patterns)]
        if not entries:
            sys.exit(f"--only {args.only!r} matched no run")
    outcome = download(entries)
    for run, count in sorted(outcome["fetched_files_by_run"].items()):
        print(f"[download] {run}: {count} file(s) -> {Path(entries[0]['local']).parents[1]}/{run}", flush=True)
    if outcome["missing_runs"]:
        print(f"[download] missing (not on the Volume yet): {outcome['missing_runs']}")


if __name__ == "__main__":
    main()
