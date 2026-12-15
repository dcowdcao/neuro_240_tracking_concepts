"""Copy the SMALL result files of the board SAE / BSF run (pre-registration 03, Amendment 2; Modal launcher
`--experiment prereg03_boards`) from the Modal Volume into results/featurizers_board/board_map_forcing_8x8/ (read-only on
Modal), where scripts/decide_sae_vs_bsf_board_outcome.py reads them.

Copied from neuro240-results:featurizers_board/board_map_forcing_8x8/:
  sparsity_selection.json; per model: sparsity_sweep.json, sweep_fits/*.json, trajectory/*.json, run_provenance__*.jsonl,
  timings__*.jsonl. With --include-states also featurizer_states/*.pt and sweep_featurizer_states/*.pt (every fit's
  weights; large). Never copied: _modal_logs/ (unless --include-logs).
It never opens a result file: it prints counts and paths only. --skip-existing keeps local files of the same size.

Usage (Modal calls: Volume.listdir + Volume.read_file; after the jobs have finished):
  .venv/bin/python scripts/download_board_featurizer_results_from_modal_volume.py [--skip-existing] [--include-states]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.featurizers.board_modal_launch_plan import MODELS, OUTPUT_DIR  # noqa: E402

VOLUME_NAME = "neuro240-results"
LOCAL_ROOT = REPO_ROOT / "results" / OUTPUT_DIR
SMALL_DIRECTORIES = ("sweep_fits", "trajectory")
STATE_DIRECTORIES = ("featurizer_states", "sweep_featurizer_states")
TRAJECTORY_FITS_PER_MODEL = 54 * 2 + 4  # B3 at every checkpoint + B4 at the final one


def category_of(relative: str, include_states: bool, include_logs: bool) -> str | None:
    parts = relative.strip("/").split("/")
    if parts[0] == "_modal_logs":
        return "logs" if include_logs else None
    if len(parts) == 1:
        return "top_level" if parts[0].endswith(".json") else None
    if parts[0] not in MODELS:
        return None
    if len(parts) == 2:
        return "model_records" if parts[1].endswith((".json", ".jsonl")) else None
    if parts[1] in SMALL_DIRECTORIES and parts[-1].endswith(".json"):
        return parts[1]
    if parts[1] in STATE_DIRECTORIES and parts[-1].endswith(".pt"):
        return parts[1] if include_states else None
    return None


def download(volume, local_root: Path = LOCAL_ROOT, remote_root: str = OUTPUT_DIR, include_states: bool = False,
             include_logs: bool = False, skip_existing: bool = False) -> dict:
    from modal.volume import FileEntryType

    counts: dict[str, int] = {}
    prefix = remote_root.strip("/") + "/"
    for entry in volume.listdir(remote_root, recursive=True):
        if entry.type != FileEntryType.FILE or not str(entry.path).lstrip("/").startswith(prefix):
            continue
        relative = str(entry.path).lstrip("/")[len(prefix):]
        category = category_of(relative, include_states, include_logs)
        if category is None:
            continue
        target = Path(local_root) / relative
        size = getattr(entry, "size", None)
        if skip_existing and target.exists() and size is not None and target.stat().st_size == size:
            counts["kept_existing"] = counts.get("kept_existing", 0) + 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            with open(partial, "wb") as handle:
                for chunk in volume.read_file(str(entry.path)):
                    handle.write(chunk)
            partial.replace(target)
        counts[category] = counts.get(category, 0) + 1
    return {"copied": counts, "local_root": str(local_root),
            "short_of_expected": max(0, len(MODELS) * TRAJECTORY_FITS_PER_MODEL - counts.get("trajectory", 0))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local-root", type=Path, default=LOCAL_ROOT)
    parser.add_argument("--include-states", action="store_true")
    parser.add_argument("--include-logs", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)
    import modal

    outcome = download(modal.Volume.from_name(VOLUME_NAME), args.local_root, OUTPUT_DIR, args.include_states,
                       args.include_logs, args.skip_existing)
    print(f"[download-board-featurizers] {outcome['copied']} -> {outcome['local_root']}")
    if outcome["short_of_expected"]:
        print(f"[download-board-featurizers] WARNING: {outcome['short_of_expected']} trajectory fit records fewer than the schedule")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
