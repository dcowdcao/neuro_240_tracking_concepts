"""EXPLORATORY pilot (not pre-registered, not a result): sparse-observation ("map-forcing") board walks.

For every variant in the pilot config's ``pilot_variants`` and every topology, writes a resolved config to
<results-root>/configs/<variant>.yaml (experiment_name board_map_forcing_pilot_<variant>) and runs
scripts/run_board_walk_experiment.py on it with --allow-unregistered-run, one run at a time, timing each. Wall-clock
times are appended to <results-root>/pilot_run_timings.jsonl. Like the run script, prints no metric values.

Usage:
  .venv/bin/python scripts/exploratory/run_board_map_forcing_pilot.py
  ... --variants p025_layers2 --topologies torus --num-steps 5000   (subset / shortened run; recorded in the timings)
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "board_map_forcing_pilot_EXPLORATORY.yaml"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "exploratory" / "board_map_forcing_pilot"


def resolve_variant_config(base_config: dict, variant: dict, num_steps: int | None) -> dict:
    """The base config with the variant's observation probability, depth and experiment name (and optional steps)."""
    config = copy.deepcopy(base_config)
    config.pop("pilot_variants", None)
    config["experiment_name"] = f"{base_config['experiment_name']}_{variant['name']}"
    config["data"]["observation_probability"] = float(variant["observation_probability"])
    config["model"]["n_layers"] = int(variant["n_layers"])
    if num_steps is not None:
        config["training"]["num_steps"] = int(num_steps)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--variants", nargs="*", default=None, help="default: all pilot_variants")
    parser.add_argument("--topologies", nargs="*", default=None, help="default: data.topologies")
    parser.add_argument("--num-steps", type=int, default=None, help="shorten every run (recorded)")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    base_config = yaml.safe_load(args.config.read_text())
    variants = [v for v in base_config["pilot_variants"] if args.variants is None or v["name"] in args.variants]
    topologies = args.topologies or list(base_config["data"]["topologies"])
    seed = int(base_config["data"]["seeds"][0])
    config_directory = args.results_root / "configs"
    config_directory.mkdir(parents=True, exist_ok=True)
    timing_path = args.results_root / "pilot_run_timings.jsonl"

    for variant in variants:
        config = resolve_variant_config(base_config, variant, args.num_steps)
        config_path = config_directory / f"{variant['name']}.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        for topology in topologies:
            command = [
                sys.executable, str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"),
                "--config", str(config_path), "--topology", topology, "--seed", str(seed),
                "--results-root", str(args.results_root), "--allow-unregistered-run",
            ]
            if args.device is not None:
                command += ["--device", args.device]
            print(f"[pilot] {variant['name']} {topology}: start", flush=True)
            started = time.time()
            completed = subprocess.run(command, cwd=REPO_ROOT)
            record = {
                "variant": variant["name"],
                "topology": topology,
                "seed": seed,
                "num_steps": int(config["training"]["num_steps"]),
                "shortened": args.num_steps is not None,
                "wall_clock_seconds": time.time() - started,
                "return_code": completed.returncode,
                "started_unix_time": started,
            }
            with timing_path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"[pilot] {variant['name']} {topology}: return code {completed.returncode}, "
                  f"{record['wall_clock_seconds'] / 60:.1f} min", flush=True)
            if completed.returncode != 0:
                sys.exit(f"[pilot] run failed: {command}")


if __name__ == "__main__":
    main()
