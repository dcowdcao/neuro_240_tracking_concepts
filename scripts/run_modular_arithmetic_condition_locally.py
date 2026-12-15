"""Run ONE pre-registration 04 condition on this machine (CPU/MPS), then compute its geometry metrics and run summary.

Used for the $0 local smoke test of the full pipeline (and optionally for local non-Modal runs).
  .venv/bin/python scripts/run_modular_arithmetic_condition_locally.py --arm mod13 --method lora --lora-rank 16 \
      --learning-rate 1e-3 --seed 0 --smoke-test
Smoke-test outputs go to results/modular_arithmetic_runs_SMOKE_TEST/<run>/ (gitignored); they are not data. The
progress lines print only trained-fact metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.modular_arithmetic_preregistered_decisions import (  # noqa: E402
    add_circular_probe_to_run_directory,
    compute_modular_geometry_metrics_for_run_directory,
    read_jsonl,
    summarize_run,
)
from src.data.generate_modular_arithmetic_dataset import ARMS  # noqa: E402
from src.training.finetune_gpt2_modular_arithmetic import ModularRunConfig, run_modular_arithmetic_finetuning  # noqa: E402
from src.utils.modular_arithmetic_run_settings import (  # noqa: E402
    COST_OPTION_OVERRIDES,
    DEFAULT_COST_OPTION,
    SMOKE_OVERRIDES,
    settings_for_cost_option,
)
from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test  # noqa: E402

SMOKE_GEOMETRY_STATISTICS = dict(rsa_permutations=100, bootstrap_resamples=50)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--method", choices=["lora", "full"], required=True)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--cost-option", choices=sorted(COST_OPTION_OVERRIDES), default=DEFAULT_COST_OPTION)
    args = parser.parse_args()
    if (args.method == "lora") != (args.lora_rank is not None):
        parser.error("--lora-rank is required for (and only for) --method lora")

    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, args.smoke_test)
    method_tag = f"lora{args.lora_rank}" if args.method == "lora" else "full"
    run_name = f"local__{args.arm}__{method_tag}__lr{args.learning_rate:g}__seed{args.seed}"
    if args.smoke_test:
        run_name += "_SMOKE_TEST"
    config = ModularRunConfig(
        run_name=run_name, arm=args.arm, method=args.method, lora_rank=args.lora_rank, learning_rate=args.learning_rate,
        seed=args.seed, device=args.device,
        **{**settings_for_cost_option(args.cost_option), **(SMOKE_OVERRIDES if args.smoke_test else {})},
    )
    root = "modular_arithmetic_runs_SMOKE_TEST" if args.smoke_test else "modular_arithmetic_runs_local"
    output_dir = REPO_ROOT / "results" / root / run_name
    summary = run_modular_arithmetic_finetuning(config, output_dir, provenance)
    # The same two stages as on Modal (pre-registration 04 Amendment 1): metrics without the C3 probe (the container
    # step), then the descriptive probe added from the saved activations (the local step).
    compute_modular_geometry_metrics_for_run_directory(output_dir, **(SMOKE_GEOMETRY_STATISTICS if args.smoke_test else {}))
    geometry = add_circular_probe_to_run_directory(output_dir)
    run_summary = summarize_run(read_jsonl(output_dir / "behaviour_by_checkpoint.jsonl"), geometry)
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2))
    print(json.dumps({"run": {k: v for k, v in summary.items() if k != "checkpoint_steps"},
                      "num_geometry_checkpoints": len(geometry), "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
