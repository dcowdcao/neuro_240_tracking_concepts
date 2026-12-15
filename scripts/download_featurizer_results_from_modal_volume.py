"""Copy the SMALL result files of the pre-registration 03 GPT-2 run from the Modal Volume into results/featurizers_gpt2/
(read-only on Modal), where scripts/decide_sae_vs_bsf_outcome.py --metrics-root results/featurizers_gpt2 reads them.

Copied from neuro240-results:featurizers_gpt2/:
  sparsity_selection.json, run_provenance__*.json, timings__*.json   (top level)
  fits/*.json                                                         (training curves + held-out reconstruction)
  manifold_metrics/**/*.json                                          (G4 base-model + every chain link's metrics)
  featurizer_space_geometry/*.npz                                     (only with --include-featurizer-space-geometry:
                                                                       the section 4.5 swap inputs of the FSG jobs,
                                                                       about 2.8 MB each, 100 files)
  swap_metrics/*.json                                                 (pre-registration 08 / 11 swap readouts)
Pre-registration 11 (--preset prereg11): featurizers_gpt2_dense_prereg11/ -> results/featurizers_gpt2_dense_prereg11/,
  with its expected counts (121 links x 2 featurizers of fits, swap readouts and, with the geometry flag, arrays).
Never copied: featurizer_states/ (*.pt, about 38 MB per fit), token_sets.npz, the smoke checkpoint, anything else.
It never opens a result file: it prints counts and paths only, and compares the file counts with the pre-registered
job list (108 fits, 105 metric files; 100 geometry files when requested).

Usage (Modal calls: `Volume.listdir` + `Volume.read_file`; run it only after the jobs have finished):
  .venv/bin/python scripts/download_featurizer_results_from_modal_volume.py
  .venv/bin/python scripts/download_featurizer_results_from_modal_volume.py --force     # overwrite a non-empty target
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

VOLUME_NAME = "neuro240-results"
REMOTE_ROOT = "featurizers_gpt2"
LOCAL_ROOT = REPO_ROOT / "results" / "featurizers_gpt2"
SWAP_GEOMETRY_DIR = "featurizer_space_geometry"
TOP_LEVEL_PREFIXES = ("run_provenance__", "timings__")
EXPECTED_COUNTS = {"fits": 6 + 4 + 98, "manifold_metrics": 6 + 1 + 98}  # G1 + G3 + chain links; G4 + reference + links
EXPECTED_GEOMETRY_COUNT = 2 + 98  # the two G1 seed-0 fits at the selected l + every chain link fit (FSG jobs)
SWAP_DIR = "swap_metrics"
PREREG11_LINK_FITS = (6 * 20 + 1) * 2  # six dense runs x steps 10-200, + the base-model link; two featurizers
PRESETS = {  # remote root, local root, expected counts, expected geometry count
    "prereg03": (REMOTE_ROOT, LOCAL_ROOT, EXPECTED_COUNTS, EXPECTED_GEOMETRY_COUNT),
    "prereg11": ("featurizers_gpt2_dense_prereg11", REPO_ROOT / "results" / "featurizers_gpt2_dense_prereg11",
                 {"fits": PREREG11_LINK_FITS, SWAP_DIR: PREREG11_LINK_FITS}, PREREG11_LINK_FITS),
}


def category_of(relative: str, include_geometry: bool) -> str | None:
    """The download category of a volume path relative to REMOTE_ROOT, or None if it is not copied."""
    parts = relative.strip("/").split("/")
    if len(parts) == 1:
        name = parts[0]
        if name == "sparsity_selection.json" or (name.endswith(".json") and name.startswith(TOP_LEVEL_PREFIXES)):
            return "top_level"
        return None
    if parts[0] == "fits":
        return "fits" if len(parts) == 2 and parts[1].endswith(".json") else None
    if parts[0] == "manifold_metrics":
        return "manifold_metrics" if parts[-1].endswith(".json") else None
    if parts[0] == SWAP_DIR:
        return SWAP_DIR if len(parts) == 2 and parts[1].endswith(".json") else None
    if parts[0] == SWAP_GEOMETRY_DIR and include_geometry:
        return SWAP_GEOMETRY_DIR if len(parts) == 2 and parts[1].endswith(".npz") else None
    return None


def plan_downloads(entries, remote_root: str = REMOTE_ROOT, include_geometry: bool = False) -> tuple[list[dict], dict]:
    """entries: Volume.listdir(remote_root, recursive=True) items (with .path and .type). Returns the files to copy
    and the counts of what is skipped (states, token file, other)."""
    from modal.volume import FileEntryType

    planned, skipped = [], {"featurizer_states": 0, "token_sets": 0, "other": 0}
    prefix = remote_root.strip("/") + "/"
    for entry in entries:
        if entry.type != FileEntryType.FILE:
            continue
        path = str(entry.path).lstrip("/")
        if not path.startswith(prefix):
            continue
        relative = path[len(prefix):]
        category = category_of(relative, include_geometry)
        if category is None:
            key = ("featurizer_states" if relative.startswith("featurizer_states/") else
                   "token_sets" if relative == "token_sets.npz" else "other")
            skipped[key] += 1
            continue
        planned.append({"remote": path, "relative": relative, "category": category})
    return planned, skipped


def download(volume, local_root: Path = LOCAL_ROOT, remote_root: str = REMOTE_ROOT, include_geometry: bool = False,
             force: bool = False, expected: dict = EXPECTED_COUNTS, expected_geometry: int = EXPECTED_GEOMETRY_COUNT) -> dict:
    local_root = Path(local_root)
    if local_root.exists() and any(local_root.iterdir()) and not force:
        raise SystemExit(f"{local_root} is not empty: pass --force to overwrite it with the volume's files")
    planned, skipped = plan_downloads(volume.listdir(remote_root, recursive=True), remote_root, include_geometry)
    counts: dict[str, int] = {}
    for item in planned:
        target = local_root / item["relative"]
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        with open(partial, "wb") as handle:
            for chunk in volume.read_file(item["remote"]):
                handle.write(chunk)
        partial.replace(target)
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    expected_counts = {**expected, **({SWAP_GEOMETRY_DIR: expected_geometry} if include_geometry else {})}
    missing = {category: expected - counts.get(category, 0) for category, expected in expected_counts.items()
               if counts.get(category, 0) < expected}
    return {"copied": counts, "skipped": skipped, "short_of_expected": missing, "local_root": str(local_root)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="prereg03",
                        help="which run's folders and expected counts (prereg03: the chains; prereg11: the dense links)")
    parser.add_argument("--local-root", type=Path, default=None)
    parser.add_argument("--remote-root", default=None)
    parser.add_argument("--include-featurizer-space-geometry", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    remote_root, local_root, expected, expected_geometry = PRESETS[args.preset]
    import modal

    volume = modal.Volume.from_name(VOLUME_NAME)
    outcome = download(volume, args.local_root or local_root, args.remote_root or remote_root,
                       args.include_featurizer_space_geometry, args.force, expected, expected_geometry)
    print(f"[download] copied {outcome['copied']} into {outcome['local_root']}")
    print(f"[download] left on the volume: {outcome['skipped']}")
    if outcome["short_of_expected"]:
        print(f"[download] WARNING: fewer files than the pre-registered job list: {outcome['short_of_expected']} "
              "(the decision script will refuse until they exist)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
