"""Re-file per-checkpoint PCA / MDS / UMAP figures into one folder per checkpoint.

  gate:  <run>/per_checkpoint/<site>/<concept>/<view>_<method>_step00400.png -> <run>/checkpoints/step_00400/<site>_<concept>_<view>_<method>.png
  board: <run>/per_checkpoint/<site>/<method>_step001000.png                  -> <run>/checkpoints/step_001000/<site>_<method>.png

Files are moved (not copied); `manifold_embedding_fidelity.json` paths are rewritten to match. Idempotent.

Usage: .venv/bin/python scripts/organize_manifold_figures_by_checkpoint.py <figure root> [<figure root> ...]
       (e.g. results/manifold_embeddings_gate_runs results/manifold_embeddings_board_runs)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

STEP = re.compile(r"^(?P<stem>.+)_step(?P<step>\d+)\.png$")


def organize_run(run_directory: Path) -> int:
    source_root = run_directory / "per_checkpoint"
    if not source_root.is_dir():
        return 0
    renamed: dict[str, str] = {}
    for path in sorted(source_root.rglob("*_step*.png")):
        match = STEP.match(path.name)
        if not match:
            continue
        parts = list(path.relative_to(source_root).parent.parts)  # [site] (board) or [site, concept] (gate)
        new = run_directory / "checkpoints" / f"step_{match['step']}" / ("_".join(parts + [match["stem"]]) + ".png")
        new.parent.mkdir(parents=True, exist_ok=True)
        path.replace(new)
        renamed[str(path.relative_to(run_directory))] = str(new.relative_to(run_directory))
    for directory in sorted(source_root.rglob("*"), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    if source_root.is_dir() and not any(source_root.iterdir()):
        source_root.rmdir()
    summary_path = run_directory / "manifold_embedding_fidelity.json"
    if renamed and summary_path.exists():
        summary = json.loads(summary_path.read_text())
        for figure in summary.get("figures", []):
            figure["output_path"] = renamed.get(figure.get("output_path"), figure.get("output_path"))
        summary_path.write_text(json.dumps(summary, indent=2))
    return len(renamed)


def main() -> None:
    for root in map(Path, sys.argv[1:]):
        for run_directory in sorted(p for p in root.iterdir() if p.is_dir()):
            moved = organize_run(run_directory)
            if moved:
                print(f"[organize-by-checkpoint] {run_directory}: {moved} figures -> checkpoints/step_*/", flush=True)


if __name__ == "__main__":
    main()
