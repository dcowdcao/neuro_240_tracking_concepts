"""Copy the LAYER-7 month / day activations of the pre-registration 09 dense-checkpoint gate runs from the Modal Volume
(Modal Volume READS only: no launch, no write), for the manifold trajectory videos and the explorer.

For every `gate_runs/dense_timing__*/geometry_step<N>.npz` on neuro240-results (about 16 MB each, all 13 sites; 906
files, about 14.6 GB in total), the file is streamed to a temporary file, the layer-7 slice
(`blocks.6.hook_resid_post`, pre-registration 01 Amendment 6) of `month_activations` and `day_activations` is written to
  <cache>/<run>/geometry_step<N>.npz   (keys site_names = [layer 7], month_activations, day_activations; float32)
and the temporary file is deleted, so the local disk holds about 1.4 MB per checkpoint (about 1.3 GB in total). These
sliced files read exactly like the full ones in `export_gate_run` (it looks the site up by name). A
slice_manifest.json in <cache> records, per file, the volume path, the source size and sha256, and the slice's size.
Files already in the cache are skipped, so an interrupted copy can be resumed. Prints paths and counts only, never
metric values.

  .venv/bin/python scripts/download_gate_dense_timing_layer7_activations_from_modal_volume.py [--run <run>] [--workers 4]
Default cache: results/gate_geometry_cache_dense_timing_layer7/ (gitignored).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

VOLUME_NAME = "neuro240-results"
REMOTE_ROOT = "gate_runs"
RUN_PREFIX = "dense_timing__"
LAYER7_SITE = "blocks.6.hook_resid_post"  # = GATE_PRIMARY_SITE in src/analysis/manifold_trajectory_export.py
ACTIVATION_KEYS = ("month_activations", "day_activations")
CACHE_ROOT = REPO_ROOT / "results" / "gate_geometry_cache_dense_timing_layer7"
MANIFEST_FILENAME = "slice_manifest.json"
GEOMETRY_FILE = re.compile(r"^geometry_step\d+\.npz$")


def plan_geometry_files(entries, remote_root: str = REMOTE_ROOT, run_prefix: str = RUN_PREFIX,
                        only_run: str | None = None) -> list[dict]:
    """entries: Volume.listdir(remote_root, recursive=True) items (with .path, .type and .size). Returns
    [{remote, run, name, bytes}] for every geometry_step<N>.npz of a dense-timing run (smoke tests excluded)."""
    from modal.volume import FileEntryType

    prefix = remote_root.strip("/") + "/"
    planned = []
    for entry in entries:
        if entry.type != FileEntryType.FILE:
            continue
        path = str(entry.path).lstrip("/")
        parts = path[len(prefix):].split("/") if path.startswith(prefix) else []
        if len(parts) != 2 or not parts[0].startswith(run_prefix) or "SMOKE" in parts[0].upper():
            continue
        if not GEOMETRY_FILE.match(parts[1]) or (only_run and parts[0] != only_run):
            continue
        planned.append({"remote": path, "run": parts[0], "name": parts[1], "bytes": getattr(entry, "size", None)})
    return sorted(planned, key=lambda item: (item["run"], item["name"]))


def write_layer7_slice(source_path: Path, target_path: Path, site: str = LAYER7_SITE) -> int:
    """Keep only `site` of every activation array (shape [sites, values, prompts, d] -> [1, values, prompts, d])."""
    with np.load(source_path) as data:
        names = [str(name) for name in data["site_names"]]
        index = names.index(site)
        arrays = {key: np.asarray(data[key][index:index + 1], dtype=np.float32) for key in ACTIVATION_KEYS if key in data.files}
    if not arrays:
        raise ValueError(f"{source_path}: none of {ACTIVATION_KEYS}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    partial = target_path.with_name(target_path.name + ".partial.npz")
    np.savez(partial, site_names=np.array([site]), **arrays)
    partial.replace(target_path)
    return target_path.stat().st_size


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_one(volume, item: dict, cache_root: Path, scratch: Path) -> dict:
    target = cache_root / item["run"] / item["name"]
    temporary = scratch / f"{item['run']}__{item['name']}"
    try:
        with open(temporary, "wb") as handle:
            for chunk in volume.read_file(item["remote"]):
                handle.write(chunk)
        record = {"remote": item["remote"], "source_bytes": temporary.stat().st_size, "source_sha256": _sha256(temporary)}
        record["slice_bytes"] = write_layer7_slice(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    record["path"] = str(target.relative_to(cache_root))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    parser.add_argument("--run", help="copy only this run")
    parser.add_argument("--workers", type=int, default=4, help="parallel streams (each holds one ~16 MB temporary file)")
    args = parser.parse_args(argv)
    import modal

    volume = modal.Volume.from_name(VOLUME_NAME)
    planned = plan_geometry_files(volume.listdir(REMOTE_ROOT, recursive=True), only_run=args.run)
    manifest_path = args.cache_root / MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": []}
    done = {record["path"] for record in manifest["files"] if (args.cache_root / record["path"]).exists()}
    todo = [item for item in planned if f"{item['run']}/{item['name']}" not in done]
    runs = sorted({item["run"] for item in planned})
    print(f"[dense-layer7] {len(planned)} geometry files in {len(runs)} runs on the volume; {len(todo)} to copy "
          f"({sum(item['bytes'] or 0 for item in todo) / 1e9:.2f} GB to stream)", flush=True)
    args.cache_root.mkdir(parents=True, exist_ok=True)
    records = [record for record in manifest["files"] if record["path"] in done]
    with tempfile.TemporaryDirectory(prefix="dense_layer7_") as scratch, ThreadPoolExecutor(args.workers) as pool:
        for count, record in enumerate(pool.map(lambda item: copy_one(volume, item, args.cache_root, Path(scratch)), todo), 1):
            records.append(record)
            if count % 25 == 0 or count == len(todo):
                manifest = {"volume": VOLUME_NAME, "remote_root": REMOTE_ROOT, "site": LAYER7_SITE,
                            "arrays": list(ACTIVATION_KEYS), "runs": runs,
                            "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            "files": sorted(records, key=lambda r: r["path"])}
                manifest_path.write_text(json.dumps(manifest, indent=1))
                print(f"[dense-layer7] {count}/{len(todo)} copied", flush=True)
    total = sum(record["slice_bytes"] for record in records)
    print(f"[dense-layer7] cache {args.cache_root}: {len(records)} sliced files, {total / 1e9:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
