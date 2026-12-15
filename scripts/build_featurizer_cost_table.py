"""Turn the Modal timing run into the pre-registered section 6 cost table (pre-registration 03 section 7.3: the
timing run replaces the section 6.2 extrapolations before David's "go").

  .venv/bin/python scripts/build_featurizer_cost_table.py                      # from the committed timing profile
  .venv/bin/python scripts/build_featurizer_cost_table.py --output results/featurizers_gpt2_timing/cost_table.md
  .venv/bin/python scripts/build_featurizer_cost_table.py --extrapolated       # the section 6.2 assumptions

The timing profile is results/featurizers_gpt2_timing/timing_run.json, written by
`modal run modal_apps/run_featurizers_on_modal.py --timing-run`. The table uses exactly the launcher's cost model
(src/featurizers/modal_launch_plan.py), so the worst-case totals here are what --confirm-estimate-usd will ask
for. It contains timings and costs only (no metric value).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.featurizers.modal_launch_plan import (  # noqa: E402
    ACTIVE_BLOCKS_GRID,
    BUDGET_ITEM,
    CHECKPOINT_TRAIN_TOKENS,
    BASE_TRAIN_TOKENS,
    CPU_CONTAINER,
    GPU_CONTAINER,
    G4_BLOCKED_REASON,
    KINDS,
    WORST_CASE_FACTOR,
    WORST_CASE_MARGIN_SECONDS,
    estimate_jobs,
    estimate_summary_by_block,
    extrapolated_timing_profile,
    fit_seconds,
    predicted_timing_checkpoint_stage_seconds,
    preregistered_jobs,
    smoke_test_jobs,
    timing_profile_from_timing_run,
    timing_run_jobs,
    total_usd,
)

DEFAULT_TIMING_PROFILE = REPO_ROOT / "results" / "featurizers_gpt2_timing" / "timing_run.json"
BLOCK_DESCRIPTIONS = {
    "G1": "base model, sweep l in {8, 16, 32}, SAE + BSF, seed 0, 30M tokens (7,324 steps)",
    "G3": "base model, featurizer seeds 1 and 2 at the selected l, 30M tokens",
    "G4": "base-model manifold metrics, seeds 0-2 (CPU)",
    "G5": "warm-start chains, 5 treatment runs (decision 6), 5M tokens (1,220 steps) per fit, + CPU metrics",
    "NC": "warm-start chains, 4 real-calendar controls (decision 7), + CPU metrics",
    "G6": "null chain on the base model, 7 links (decision 8), + CPU metrics",
    "FSG": "section 4.5 featurizer-space swap inputs (restricted reconstructions), CPU, base fits + every chain link",
}


def cost_table_markdown(profile, timing_record: dict | None = None, ledger_path: Path | None = None) -> str:
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, compute_budget_check

    estimates = estimate_jobs(preregistered_jobs(), profile)
    blocks = estimate_summary_by_block(estimates)
    lines = ["## 6.2 (replaced) Cost table from the Modal timing run" if profile.measured else
             "## 6.2 Cost table (EXTRAPOLATED: section 6.2 assumptions, not measured)", "",
             f"Timing source: {profile.source}.", "",
             f"Containers: GPU = A100-40GB + {GPU_CONTAINER.cpu_cores:g} cores + {GPU_CONTAINER.memory_gib} GiB at "
             f"${GPU_CONTAINER.usd_per_second:.8f}/s; CPU = {CPU_CONTAINER.cpu_cores:g} cores + "
             f"{CPU_CONTAINER.memory_gib} GiB at ${CPU_CONTAINER.usd_per_second:.8f}/s. Worst case of a job = its Modal "
             f"timeout = 60 * ceil(({WORST_CASE_FACTOR:g} * typical + {WORST_CASE_MARGIN_SECONDS} s) / 60).", "",
             "### Inputs (measured)" if profile.measured else "### Inputs (assumed)", "", "| quantity | value |", "|---|---|",
             f"| GPT-2 forward to L7, streaming (tokens/s) | {profile.stream_tokens_per_second:,.0f} |",
             f"| GPT-2 forward to L7, cached to the CPU (tokens/s) | {profile.cache_tokens_per_second:,.0f} |"]
    for kind in KINDS:
        steps = ", ".join(f"l={level}: {profile.featurizer_step_seconds[kind][level] * 1e3:.1f}" for level in ACTIVE_BLOCKS_GRID)
        lines.append(f"| {kind} step, batch 4,096, forward excluded (ms) | {steps} |")
    for kind in KINDS:
        lines.append(f"| {kind} held-out evaluation per 1M tokens (s) | {profile.heldout_eval_seconds_per_million_tokens[kind]:.2f} |")
        lines.append(f"| {kind} manifold metrics per featurizer, CPU container (s) | {profile.manifold_metrics_seconds_per_featurizer[kind]:.1f} |")
    lines += [
        f"| model load GPU base / LoRA / full (s) | " + " / ".join(f"{profile.gpu_model_load_seconds[t]:.1f}" for t in ("base", "lora", "full")) + " |",
        f"| model load CPU base / LoRA / full (s) | " + " / ".join(f"{profile.cpu_model_load_seconds[t]:.1f}" for t in ("base", "lora", "full")) + " |",
        f"| token file per 1M tokens (s) | {profile.token_set_seconds_per_million_tokens:.2f} |",
        f"| container start GPU / CPU (s) | {profile.gpu_container_startup_seconds:.0f} / {profile.cpu_container_startup_seconds:.0f} |",
        "",
        "Per fit (typical): " + "; ".join(
            f"{kind} {fit_seconds(profile, kind, max(ACTIVE_BLOCKS_GRID), BASE_TRAIN_TOKENS) / 60:.1f} min at 30M tokens, "
            f"{fit_seconds(profile, kind, max(ACTIVE_BLOCKS_GRID), CHECKPOINT_TRAIN_TOKENS) / 60:.1f} min at 5M (l = 32)"
            for kind in KINDS) + ".", "",
        "### Blocks", "",
        "| block | what | jobs | fits | chain links | GPU min | CPU min | typical $ | worst case $ |",
        "|---|---|---|---|---|---|---|---|---|"]
    for block, entry in blocks.items():
        lines.append(f"| {block} | {BLOCK_DESCRIPTIONS[block]} | {entry['jobs']} | {entry['fits']} | {entry['links']} | "
                     f"{entry['gpu_minutes']:.1f} | {entry['cpu_minutes']:.1f} | {entry['typical_usd']:.2f} | {entry['worst_case_usd']:.2f} |")
    worst, typical = total_usd(estimates), total_usd(estimates, worst_case=False)
    without_g4 = [e for e in estimates if e.job.block != "G4"]
    lines.append(f"| **total** | | | {sum(e['fits'] for e in blocks.values())} | {sum(e['links'] for e in blocks.values())} | "
                 f"{sum(e['gpu_minutes'] for e in blocks.values()):.1f} | {sum(e['cpu_minutes'] for e in blocks.values()):.1f} | "
                 f"**{typical:.2f}** | **{worst:.2f}** |")
    lines += ["", f"- G4 is blocked until decision 9 is built ({G4_BLOCKED_REASON}); without G4: typical "
                  f"${total_usd(without_g4, worst_case=False):.2f}, worst case ${total_usd(without_g4):.2f}.",
              f"- Timing run (smoke budget): worst case ${total_usd(estimate_jobs(timing_run_jobs(), profile)):.2f}; "
              f"smoke test: worst case ${total_usd(estimate_jobs(smoke_test_jobs(), profile)):.2f}."]
    budget = compute_budget_check(BUDGET_ITEM, worst, ledger_path=ledger_path or COMPUTE_LEDGER_PATH)
    lines.append(f"- Budget item `{BUDGET_ITEM}`: cap ${budget.item_cap_usd:.2f}, spent ${budget.spent_on_item_usd:.2f}; "
                 f"all jobs at their worst case leave ${budget.item_remaining_after_launch_usd:.2f}.")
    if budget.violations:
        lines.append("- **Over the cap at the worst case**: launch the blocks separately (each launch is checked against "
                     "what is left), and apply the section 6 cost guard to G5 if the chains do not fit (David is told first).")
    if timing_record is not None:
        lines += ["", "### Model check (timing run's checkpoint stages)", "", "| checkpoint | measured s | predicted s |", "|---|---|---|"]
        for model_type, fit in timing_record["gpu"]["checkpoint_fits"].items():
            lines.append(f"| {model_type} ({fit['checkpoint_dir']}) | {fit['stage_seconds']:.1f} | "
                         f"{predicted_timing_checkpoint_stage_seconds(profile, model_type):.1f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timing-profile", type=Path, default=DEFAULT_TIMING_PROFILE)
    parser.add_argument("--extrapolated", action="store_true", help="the section 6.2 assumptions instead of the timing run")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    record = None
    if args.extrapolated:
        profile = extrapolated_timing_profile()
    else:
        if not args.timing_profile.exists():
            sys.exit(f"{args.timing_profile} does not exist: run the Modal timing run first (or pass --extrapolated)")
        record = json.loads(args.timing_profile.read_text())
        profile = timing_profile_from_timing_run(record, source=f"MEASURED: {args.timing_profile}")
    table = cost_table_markdown(profile, record)
    print(table)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table)
        print(f"written: {args.output}")


if __name__ == "__main__":
    main()
