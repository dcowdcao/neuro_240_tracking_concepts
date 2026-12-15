"""Copy the pre-registration 07 board runs from the Modal Volume into the local results tree (read-only on Modal).

Campaign (default): board_runs/board_map_forcing_8x8/<topology>_seed<k>/ -> results/board_map_forcing_8x8/<topology>_seed<k>/,
which is where scripts/summarize_board_map_forcing_experiment.py (and the pre-registration 02 summary it builds on)
reads them. Per run it fetches the small top-level files (run summary, dataset metadata, evaluation and geometry
records, training log) and the node_representations/ and persistence_diagrams/ folders. The weights (checkpoints/, about
90 MB per run) stay on the Volume unless --include-checkpoints is given; the summary does not need them.
--validity-check: board_runs/validity_check/board_map_forcing_8x8/<topology>_seed100/ ->
results/board_map_forcing_8x8_validity_check/ (behaviour only; there is no geometry to fetch).

Usage:
  .venv/bin/python scripts/download_board_campaign_from_modal_volume.py
  .venv/bin/python scripts/download_board_campaign_from_modal_volume.py --validity-check
  .venv/bin/python scripts/download_board_campaign_from_modal_volume.py --only 'torus_*' --include-checkpoints

This makes Modal CLI calls (`modal volume get`), so run it only after the runs have finished.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL = str(Path(sys.executable).parent / "modal")  # the modal CLI of the venv running this script
VOLUME = "neuro240-results"
CONFIG_PATH = REPO_ROOT / "configs" / "board_map_forcing_8x8.yaml"
TOP_LEVEL_FILES = ("run_summary.json", "dataset_metadata.json", "evaluation_records.jsonl", "geometry_metrics.jsonl",
                   "training_log.jsonl")
GEOMETRY_FOLDERS = ("node_representations", "persistence_diagrams")
VALIDITY_CHECK_TOPOLOGIES, VALIDITY_CHECK_SEED = ("mobius", "klein_bottle"), 100


def plan_downloads(config: dict, validity_check: bool = False, include_checkpoints: bool = False,
                   results_root: Path = REPO_ROOT / "results") -> list[dict]:
    """One entry per (run, file or folder): remote path on the Volume, local path, and kind ('file' / 'folder')."""
    experiment = config["experiment_name"]
    if validity_check:
        remote_root, local_root = f"board_runs/validity_check/{experiment}", results_root / f"{experiment}_validity_check"
        runs = [f"{topology}_seed{VALIDITY_CHECK_SEED}" for topology in VALIDITY_CHECK_TOPOLOGIES]
        folders = ("checkpoints",) if include_checkpoints else ()
    else:
        remote_root, local_root = f"board_runs/{experiment}", results_root / experiment
        runs = [f"{topology}_seed{int(seed)}" for seed in config["data"]["seeds"] for topology in config["data"]["topologies"]]
        folders = GEOMETRY_FOLDERS + (("checkpoints",) if include_checkpoints else ())
    entries = []
    for run in runs:
        files = [name for name in TOP_LEVEL_FILES if not (validity_check and name == "geometry_metrics.jsonl")]
        entries += [{"run": run, "kind": "file", "remote": f"{remote_root}/{run}/{name}", "local": local_root / run / name}
                    for name in files]
        entries += [{"run": run, "kind": "folder", "remote": f"{remote_root}/{run}/{name}", "local": local_root / run / name}
                    for name in folders]
    return entries


def relocate_staged_folder(staging: Path, folder_name: str, destination: Path) -> int:
    """`modal volume get` of a folder writes its contents either into the destination or into a subfolder named
    after it; accept both. Copies into `destination` and returns the number of files copied."""
    source = staging / folder_name if (staging / folder_name).is_dir() else staging
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(source.rglob("*")):
        if path.is_file():
            target = destination / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            count += 1
    return count


def run_modal(arguments: list[str]) -> None:
    subprocess.run([MODAL, *arguments], check=True, capture_output=True, text=True)


def download(entries: list[dict], runner=run_modal) -> dict:
    """Fetch every entry; returns {run: files fetched}. A missing run (e.g. not finished) is reported, not fatal."""
    fetched, missing = {}, set()
    for entry in entries:
        if entry["run"] in missing:
            continue
        local = Path(entry["local"])
        try:
            if entry["kind"] == "file":
                local.parent.mkdir(parents=True, exist_ok=True)
                runner(["volume", "get", "--force", VOLUME, entry["remote"], str(local)])
                count = 1
            else:
                local.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=local.parent) as staging:
                    runner(["volume", "get", "--force", VOLUME, entry["remote"], staging])
                    count = relocate_staged_folder(Path(staging), Path(entry["remote"]).name, local)
        except subprocess.CalledProcessError as error:
            if entry["remote"].endswith("/run_summary.json"):
                missing.add(entry["run"])
                print(f"[download] {entry['run']}: no run_summary.json on the Volume (not finished?): skipped", flush=True)
                continue
            raise RuntimeError(f"modal volume get failed for {entry['remote']}: {error.stderr}") from error
        fetched[entry["run"]] = fetched.get(entry["run"], 0) + count
    return {"fetched_files_by_run": fetched, "missing_runs": sorted(missing)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validity-check", action="store_true")
    parser.add_argument("--include-checkpoints", action="store_true")
    parser.add_argument("--only", default="", help="comma-separated fnmatch patterns on <topology>_seed<k>")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()
    import fnmatch

    entries = plan_downloads(yaml.safe_load(CONFIG_PATH.read_text()), args.validity_check, args.include_checkpoints,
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
