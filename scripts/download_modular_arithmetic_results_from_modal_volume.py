"""Copy the pre-registration 04 main runs from the Modal Volume to a local tree (Modal Volume READS only: no launch,
no write). After this step: the local probe (Amendment 1), then the decision.

From neuro240-results:modular_arithmetic_runs/<run>/ for each of the 20 `main__*` runs of
configs/modular_arithmetic_run_grid.yaml (smoke and any other directories are never copied):
  always       config.json, run_complete.json, behaviour_by_checkpoint.jsonl, geometry_metrics_by_checkpoint.jsonl,
               run_summary.json, predictions_step<N>.npz (per-item predictions, a few KB each)
  always       geometry_step<N>.npz at the 19 ANCHOR checkpoints the local probe needs (step 0, every multiple of 100,
               step 3,000; about 20 MB each)
  --all-geometry   geometry_step<N>.npz at all 46 checkpoints (pictures, every-site analyses)
  --include-weights  checkpoint_weights/** (fp32 state dicts of about 500 MB per full-FT checkpoint; LoRA adapters)

Refusals (exit 2, before anything is copied): a non-empty --local-root without --force; any of the 20 runs not
complete on the volume (run_complete.json, config.json, the behaviour log, the in-container metrics and run summary,
the 19 anchor geometry files). The script never opens a metric file: it prints paths, counts and sizes only. A
download_manifest.json (path, bytes, sha256 per copied file) is written into --local-root.

  .venv/bin/python scripts/download_modular_arithmetic_results_from_modal_volume.py
  .venv/bin/python scripts/download_modular_arithmetic_results_from_modal_volume.py --local-root data/modular_arithmetic_runs --force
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
REMOTE_ROOT = "modular_arithmetic_runs"
LOCAL_ROOT = REPO_ROOT / "data" / "modular_arithmetic_runs"
MANIFEST_FILENAME = "download_manifest.json"
SMALL_FILES = ("config.json", "run_complete.json", "behaviour_by_checkpoint.jsonl", "geometry_metrics_by_checkpoint.jsonl",
               "run_summary.json")
REQUIRED_FILES = SMALL_FILES  # run_summary.json + geometry metrics = the in-container metric step completed


def expected_runs(grid_path: Path | None = None) -> dict[str, list[int]]:
    """run name -> its pre-registered checkpoint steps (C2: 46), for the 20 main runs of the frozen grid."""
    from modal_apps.run_modular_arithmetic_on_modal import expand_modular_run_grid, load_modular_run_grid
    from src.training.checkpoint_schedules import dense_checkpoint_steps, segments_from_config

    runs = expand_modular_run_grid(load_modular_run_grid(grid_path) if grid_path else load_modular_run_grid())
    return {r["run_name"]: dense_checkpoint_steps(r["config"]["num_steps"],
                                                  segments_from_config(r["config"]["checkpoint_segments"]))
            for r in runs if r["phase"] == "main"}


def anchor_steps(checkpoint_steps: list[int]) -> list[int]:
    from src.analysis.modular_arithmetic_preregistered_decisions import is_circular_probe_anchor_step

    return [s for s in checkpoint_steps if is_circular_probe_anchor_step(s, max(checkpoint_steps))]


def category_of(file_name_parts: list[str], anchors: set[int], all_geometry: bool, include_weights: bool) -> str | None:
    """The download category of a path inside a run directory, or None if it stays on the volume."""
    if file_name_parts[0] == "checkpoint_weights":
        return "weights" if include_weights else None
    if len(file_name_parts) != 1:
        return None
    name = file_name_parts[0]
    if name in SMALL_FILES:
        return "small"
    if name.startswith("predictions_step") and name.endswith(".npz"):
        return "predictions"
    if name.startswith("geometry_step") and name.endswith(".npz"):
        step = int(name[len("geometry_step"):-len(".npz")])
        if step in anchors:
            return "geometry_anchor"
        return "geometry_other" if all_geometry else None
    return None


def plan_downloads(entries, expected: dict[str, list[int]], remote_root: str = REMOTE_ROOT, all_geometry: bool = False,
                   include_weights: bool = False) -> tuple[list[dict], dict, list[str]]:
    """entries: Volume.listdir(remote_root, recursive=True). Returns (files to copy, counts left on the volume,
    completeness problems). Only the expected run directories are considered."""
    from modal.volume import FileEntryType

    prefix = remote_root.strip("/") + "/"
    present: dict[str, set[str]] = {name: set() for name in expected}
    planned, skipped = [], {"weights": 0, "geometry_other": 0, "other_runs": 0, "other": 0}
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
        anchors = set(anchor_steps(expected[run_name]))
        category = category_of(relative_in_run, anchors, all_geometry, include_weights)
        if category is None:
            key = ("weights" if relative_in_run[0] == "checkpoint_weights" else
                   "geometry_other" if relative_in_run[0].startswith("geometry_step") else "other")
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
        missing += [f"geometry_step{s:05d}.npz" for s in anchor_steps(steps) if f"geometry_step{s:05d}.npz" not in files]
        if missing:
            problems.append(f"{run_name}: missing {missing}")
    return planned, skipped, problems


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(volume, local_root: Path = LOCAL_ROOT, remote_root: str = REMOTE_ROOT, all_geometry: bool = False,
             include_weights: bool = False, force: bool = False, grid_path: Path | None = None,
             skip_existing: bool = False) -> dict:
    """skip_existing: keep every existing local record file (JSON / JSONL: local analyses may have added to it) and every
    activation file whose size equals the volume's (e.g. adding --all-geometry to an anchors-only download fetches only
    the 27 missing checkpoints per run); kept files are still hashed into the manifest."""
    local_root = Path(local_root)
    if local_root.exists() and any(local_root.iterdir()) and not (force or skip_existing):
        raise SystemExit(f"Refusing: {local_root} is not empty (pass --force to overwrite with the volume's files)")
    expected = expected_runs(grid_path)
    planned, skipped, problems = plan_downloads(volume.listdir(remote_root, recursive=True), expected, remote_root,
                                                all_geometry, include_weights)
    if problems:
        raise SystemExit("Refusing: not every pre-registered run is complete on the volume (nothing copied):\n  "
                         + "\n  ".join(problems))
    counts: dict[str, int] = {}
    manifest = []
    for item in planned:
        target = local_root / item["relative"]
        target.parent.mkdir(parents=True, exist_ok=True)
        # an existing record file (JSON / JSONL) is always kept: local analyses add to them after the first download
        # (e.g. pre-registration 04 Amendment 1's local circular probe in run_summary.json and the metrics JSONL);
        # an existing activation file (.npz) is kept when its size equals the volume's
        if skip_existing and target.exists() and (not target.name.endswith(".npz")
                                                  or (item["bytes"] is not None and target.stat().st_size == item["bytes"])):
            counts["kept_existing"] = counts.get("kept_existing", 0) + 1
        else:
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
        "options": {"all_geometry": all_geometry, "include_weights": include_weights},
        "files": manifest}, indent=2))
    return {"runs": len(expected), "copied": counts, "left_on_volume": skipped,
            "bytes": sum(m["bytes"] for m in manifest), "local_root": str(local_root)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--local-root", type=Path, default=LOCAL_ROOT)
    parser.add_argument("--remote-root", default=REMOTE_ROOT)
    parser.add_argument("--all-geometry", action="store_true", help="all 46 geometry files, not only the 19 anchors")
    parser.add_argument("--include-weights", action="store_true", help="also copy checkpoint_weights/ (large)")
    parser.add_argument("--force", action="store_true", help="overwrite a non-empty --local-root")
    parser.add_argument("--skip-existing", action="store_true",
                        help="keep local files whose size matches the volume's (only the missing files are copied)")
    args = parser.parse_args(argv)
    import modal

    volume = modal.Volume.from_name(VOLUME_NAME)
    try:
        outcome = download(volume, args.local_root, args.remote_root, args.all_geometry, args.include_weights, args.force,
                           skip_existing=args.skip_existing)
    except SystemExit as refusal:
        print(refusal, file=sys.stderr)
        return 2
    print(f"[download] {outcome['runs']} runs: copied {outcome['copied']} ({outcome['bytes'] / 1e9:.2f} GB) into "
          f"{outcome['local_root']}")
    print(f"[download] left on the volume: {outcome['left_on_volume']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
