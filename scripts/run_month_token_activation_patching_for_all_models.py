"""Pre-registration 16: run month-token activation patching on all 18 models, one after the other, on this machine.

Each model goes through scripts/run_month_token_activation_patching.py (so the clean-tree check and the "print no
metric" rule apply), reading its checkpoint from data/gate_runs/<run_name>/checkpoint_weights/step<NNNNN>/ (downloaded
from the Modal Volume `neuro240-results`, same path under gate_runs/). A model whose two output files already exist is
skipped, so the script can be rerun after an interruption.

  .venv/bin/python scripts/run_month_token_activation_patching_for_all_models.py --device mps

Outputs: results/month_token_activation_patching/<label>/{patching_summary.json, per_prompt_patched_answers.npz};
console lines (validity checks and timing only) also go to results/month_token_activation_patching/run_log.txt.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "month_token_activation_patching_models.yaml"
CHECKPOINT_ROOT = REPO_ROOT / "data"
OUTPUT_ROOT = REPO_ROOT / "results" / "month_token_activation_patching"
OUTPUT_FILES = ("patching_summary.json", "per_prompt_patched_answers.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    parser.add_argument("--only", default="", help="comma-separated model labels (default: all 18)")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG_PATH.read_text())
    if config.get("preregistered") is not True:
        sys.exit("Refusing: configs/month_token_activation_patching_models.yaml is not frozen (preregistered: true).")
    wanted = {label for label in args.only.split(",") if label}
    models = [m for m in config["models"] if not wanted or m["label"] in wanted]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT_ROOT / "run_log.txt"

    with log_path.open("a") as log:
        def say(line: str) -> None:
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        say(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} device={args.device} models={len(models)}")
        for index, model in enumerate(models, start=1):
            output_directory = OUTPUT_ROOT / model["label"]
            if all((output_directory / name).is_file() for name in OUTPUT_FILES):
                say(f"[{index}/{len(models)}] {model['label']}: outputs exist, skipped")
                continue
            checkpoint = (CHECKPOINT_ROOT / config["volume_runs_root"] / model["run_name"] / "checkpoint_weights"
                          / f"step{model['step']:05d}")
            if not checkpoint.is_dir():
                sys.exit(f"missing checkpoint {checkpoint} (download it from the Modal Volume first)")
            started = time.time()
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "run_month_token_activation_patching.py"),
                 "--model-label", model["label"], "--checkpoint-directory", str(checkpoint),
                 "--output-directory", str(output_directory), "--device", args.device],
                cwd=REPO_ROOT, capture_output=True, text=True)
            lines = [line for line in result.stdout.splitlines() if line.startswith(("V1", "V2", "V3", "V4", "wrote"))
                     or "patched forward passes" in line]
            say(f"[{index}/{len(models)}] {model['label']}: exit {result.returncode}, {time.time() - started:.0f} s")
            for line in lines:
                say("    " + line)
            if result.returncode != 0:
                say("    stderr (last lines): " + " | ".join(result.stderr.strip().splitlines()[-5:]))
                sys.exit(f"stopped at {model['label']}")
        say(f"=== done {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
