"""Copy the pre-registration 10 lean runs (board maps with LoRA on GPT-2 small; FROZEN 2026-11-30) from the Modal Volume
to a local tree (Modal Volume READS only: no launch, no write). After this step: scripts/summarize_board_lora_experiment.py.

From neuro240-results:board_lora_runs/<run>/ for each of the 10 `lean__*` runs of configs/board_lora_run_grid.yaml
(smoke and any other directories are never copied):
  always             config.json, run_complete.json, behaviour_by_checkpoint.jsonl, board_token_layout.json,
                     square_token_init_rows.pt (the seeded new-token rows, 196 KB)
  always             geometry_step<N>.npz at EVERY checkpoint of the pre-registered schedule (20; about 8 MB each:
                     the 64 square tokens at all 13 residual sites, three representations)
  --include-weights  checkpoint_weights/** (LoRA adapters of about 10 MB; full-FT fp32 state dicts of about 0.5 GB per
                     checkpoint)
  never              resume_state.pt (optimizer state, only for resuming on the volume)

Refusals (exit 2, before anything is copied): a non-empty --local-root without --force; any of the 10 runs not complete
on the volume (config.json, run_complete.json, the behaviour log, a geometry file at every checkpoint). The script never
opens a metric file: it prints paths, counts and sizes only. A download_manifest.json (path, category, bytes, sha256
per copied file) is written into --local-root.

  .venv/bin/python scripts/download_board_lora_results_from_modal_volume.py
  .venv/bin/python scripts/download_board_lora_results_from_modal_volume.py --local-root data/board_lora_runs --force
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

VOLUME_NAME = "neuro240-results"
REMOTE_ROOT = "board_lora_runs"
LOCAL_ROOT = REPO_ROOT / "data" / "board_lora_runs"
MANIFEST_FILENAME = "download_manifest.json"
PREREGISTERED_PHASE = "lean"
SMALL_FILES = ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl", "board_token_layout.json",
               "square_token_init_rows.pt")
REQUIRED_FILES = ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl")


def expected_runs(grid_path: Path | None = None) -> dict[str, list[int]]:
    """run name -> its pre-registered checkpoint steps (20), for the 10 lean runs of the frozen grid."""
    from modal_apps.run_board_lora_on_modal import expand_board_lora_grid, load_board_lora_grid
    from src.utils.board_lora_run_settings import checkpoint_steps

    runs = expand_board_lora_grid(load_board_lora_grid(grid_path) if grid_path else load_board_lora_grid())
    return {r["run_name"]: checkpoint_steps(r["config"]["num_steps"]) for r in runs if r["phase"] == PREREGISTERED_PHASE}


def geometry_file_name(step: int) -> str:
    return f"geometry_step{step:05d}.npz"


def category_of(file_name_parts: list[str], steps: set[int], include_weights: bool) -> str | None:
    """The download category of a path inside a run directory, or None if it stays on the volume."""
    if file_name_parts[0] == "checkpoint_weights":
        return "weights" if include_weights else None
    if len(file_name_parts) != 1:
        return None
    name = file_name_parts[0]
    if name in SMALL_FILES:
        return "small"
    if name.startswith("geometry_step") and name.endswith(".npz"):
        return "geometry" if int(name[len("geometry_step"):-len(".npz")]) in steps else None
    return None


def plan_downloads(entries, expected: dict[str, list[int]], remote_root: str = REMOTE_ROOT,
                   include_weights: bool = False) -> tuple[list[dict], dict, list[str]]:
    """entries: Volume.listdir(remote_root, recursive=True). Returns (files to copy, counts left on the volume,
    completeness problems). Only the expected run directories are considered."""
    from modal.volume import FileEntryType

    prefix = remote_root.strip("/") + "/"
    present: dict[str, set[str]] = {name: set() for name in expected}
    planned, skipped = [], {"weights": 0, "resume_state": 0, "other_runs": 0, "other": 0}
    for entry in entries:
        if entry.type != FileEntryType.FILE:
            continue
        path = str(entry.path).lstrip("/")
        if not path.startswith(prefix):
            continue
        parts = path[len(prefix):].split("/")
        run_name = parts[0]
        if run_name not in expected or len(parts) < 2:
            skipped["other_runs"] += 1
            continue
        relative_in_run = parts[1:]
        present[run_name].add("/".join(relative_in_run))
        category = category_of(relative_in_run, set(expected[run_name]), include_weights)
        if category is None:
            key = ("weights" if relative_in_run[0] == "checkpoint_weights" else
                   "resume_state" if relative_in_run[0].startswith("resume_state") else "other")
            skipped[key] += 1
            continue
        planned.append({"remote": path, "relative": "/".join(parts), "category": category,
                        "bytes": getattr(entry, "size", None)})
    problems = []
    for run_name, steps in expected.items():
        files = present[run_name]
        if not files:
            problems.append(f"{run_name}: not on the volume")
            continue
        missing = [name for name in REQUIRED_FILES if name not in files]
        missing += [geometry_file_name(s) for s in steps if geometry_file_name(s) not in files]
        if missing:
            problems.append(f"{run_name}: missing {missing}")
    return planned, skipped, problems


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(volume, local_root: Path = LOCAL_ROOT, remote_root: str = REMOTE_ROOT, include_weights: bool = False,
             force: bool = False, grid_path: Path | None = None) -> dict:
    local_root = Path(local_root)
    if local_root.exists() and any(local_root.iterdir()) and not force:
        raise SystemExit(f"Refusing: {local_root} is not empty (pass --force to overwrite with the volume's files)")
    expected = expected_runs(grid_path)
    planned, skipped, problems = plan_downloads(volume.listdir(remote_root, recursive=True), expected, remote_root,
                                                include_weights)
    if problems:
        raise SystemExit("Refusing: not every pre-registered run is complete on the volume (nothing copied):\n  "
                         + "\n  ".join(problems))
    counts: dict[str, int] = {}
    manifest = []
    for item in planned:
        target = local_root / item["relative"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        with open(partial, "wb") as handle:
            for chunk in volume.read_file(item["remote"]):
                handle.write(chunk)
        partial.replace(target)
        counts[item["category"]] = counts.get(item["category"], 0) + 1
        manifest.append({"path": item["relative"], "category": item["category"], "bytes": target.stat().st_size,
                         "sha256": _sha256(target)})
    (local_root / MANIFEST_FILENAME).write_text(json.dumps({
        "volume": VOLUME_NAME, "remote_root": remote_root, "runs": sorted(expected),
        "downloaded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "options": {"include_weights": include_weights}, "files": manifest}, indent=2))
    return {"runs": len(expected), "copied": counts, "left_on_volume": skipped,
            "bytes": sum(m["bytes"] for m in manifest), "local_root": str(local_root)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local-root", type=Path, default=LOCAL_ROOT)
    parser.add_argument("--remote-root", default=REMOTE_ROOT)
    parser.add_argument("--include-weights", action="store_true", help="also copy checkpoint_weights/ (large)")
    parser.add_argument("--force", action="store_true", help="overwrite a non-empty --local-root")
    args = parser.parse_args(argv)
    import modal

    volume = modal.Volume.from_name(VOLUME_NAME)
    try:
        outcome = download(volume, args.local_root, args.remote_root, args.include_weights, args.force)
    except SystemExit as refusal:
        print(refusal, file=sys.stderr)
        return 2
    print(f"[download] {outcome['runs']} runs: copied {outcome['copied']} ({outcome['bytes'] / 1e9:.2f} GB) into "
          f"{outcome['local_root']}")
    print(f"[download] left on the volume: {outcome['left_on_volume']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
