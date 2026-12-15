"""Cost and storage ESTIMATE for the pre-registration 04 grid (DRAFT), with a table of cost options. Makes no Modal
calls and reads no volume.

Method (every input is measured; the combination is an estimate):
 1. The gate's A100 timings (results/gate_runs_launch_records/*.json + data/gate_runs/<run>/behaviour_by_checkpoint.jsonl),
    per method family (LoRA ranks pooled; full fine-tuning):
      I_nw = mean over lr_sweep_v2 runs of the median seconds between checkpoints (100 training steps + 1 checkpoint,
             no weight saving);  I_w = the same in the seeds phase (weights saved at every checkpoint, Amendment 11);
      C    = mean (total_seconds - seconds_elapsed at the last checkpoint) in lr_sweep_v2 = one checkpoint's behaviour +
             geometry (+ the final weight save, so an upper bound: conservative here);
      per training step s = (I_nw - C) / 100;  per-checkpoint weight save W = I_w - I_nw;
      container overhead O = mean(wall_clock - total_seconds - in-container geometry metrics).
 2. r = this experiment's per-checkpoint behaviour + geometry time over the gate's, both measured on this machine on
    base GPT-2 (tokenization done once per run, as in training). r is floored at 1.0: both do one HF -> TransformerLens
    conversion and one geometry pass per checkpoint, so ours is not assumed cheaper than the gate's on an A100.
 3. Per run: steps x s + n_checkpoints x r x C + (n_checkpoints - 1) x W + O. Worst case = 1.5 x typical.
 4. Billing calibration: the dashboard cost of the gate's seeds__T-* launch (COMPUTE_LEDGER.md, $6.30) over the sum of
    its runs' wall-clock seconds x $0.000583/s.
 5. Storage: measured file sizes.

  .venv/bin/python scripts/estimate_modular_arithmetic_modal_cost.py                       # measures locally (~6 min)
  .venv/bin/python scripts/estimate_modular_arithmetic_modal_cost.py --reuse-local-measurements
Writes results/modular_arithmetic_cost_estimate/estimate.json and estimate.md.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

A100_40GB_USD_PER_SECOND = 0.000583
GATE_SEEDS_TREATMENT_LAUNCH_ACTUAL_USD = 6.30  # COMPUTE_LEDGER.md, "seeds__T-*" row, dashboard figure
GATE_LORA64_ADAPTER_MB = 37.8  # data/gate_runs/LARGE_FILES_ON_MODAL_VOLUME.md (final_lora_adapter)
WORST_CASE_FACTOR = 1.5
OUTPUT_DIR = REPO_ROOT / "results" / "modular_arithmetic_cost_estimate"
SUBSET_HELD_OUT_TRAIN_FRAMES = 4  # option (e): held-out facts scored in the first 4 train frames instead of all 16

FULL_GRID = {"lora4": 3, "lora16": 9, "lora64": 3, "full": 9}  # 24 runs
CONTROLS_TWO_SEEDS = {"lora4": 3, "lora16": 3 + 4, "lora64": 3, "full": 3 + 4}  # 20 runs
DROP_LORA4 = {"lora4": 0, "lora16": 9, "lora64": 3, "full": 9}  # 21 runs
DENSE = ((200, 10), (500, 25), (None, 100))
DENSE_THEN_200 = ((200, 10), (500, 25), (None, 200))


def gate_a100_timings() -> dict:
    records = {}
    for path in sorted(glob.glob(str(REPO_ROOT / "results" / "gate_runs_launch_records" / "*.json"))):
        for result in json.loads(Path(path).read_text()).get("results", []):
            records[result["run_name"]] = result
    by_family: dict[tuple[str, str], list[dict]] = defaultdict(list)
    seeds_treatment_wall = 0.0
    for name, result in records.items():
        phase = name.split("__")[0]
        if "SMOKE" in name or phase not in ("lr_sweep_v2", "seeds"):
            continue
        run_directory = REPO_ROOT / "data" / "gate_runs" / name
        behaviour = [json.loads(line) for line in (run_directory / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
        config = json.loads((run_directory / "config.json").read_text())["config"]
        elapsed = np.array([record["seconds_elapsed"] for record in behaviour])
        by_family[(phase, "full" if config["method"] == "full" else "lora")].append({
            "median_interval": float(np.median(np.diff(elapsed)[1:])),
            "last_checkpoint": result["total_seconds"] - float(elapsed[-1]),
            "overhead": result["wall_clock_seconds"] - result["total_seconds"] - (result.get("geometry_metrics_seconds") or 0.0)})
        if phase == "seeds" and name.startswith("seeds__T-"):
            seeds_treatment_wall += result["wall_clock_seconds"]
    out = {}
    for family in ("lora", "full"):
        sweep, seeds = by_family[("lr_sweep_v2", family)], by_family[("seeds", family)]
        no_weights = float(np.mean([r["median_interval"] for r in sweep]))
        with_weights = float(np.mean([r["median_interval"] for r in seeds]))
        checkpoint = float(np.mean([r["last_checkpoint"] for r in sweep]))
        out[family] = {"num_runs": {"lr_sweep_v2": len(sweep), "seeds": len(seeds)},
                       "interval_100_steps_plus_checkpoint_no_weights_s": no_weights,
                       "interval_100_steps_plus_checkpoint_with_weights_s": with_weights,
                       "checkpoint_behaviour_plus_geometry_s": checkpoint,
                       "training_step_s": (no_weights - checkpoint) / 100,
                       "weight_save_per_checkpoint_s": max(0.0, with_weights - no_weights),
                       "container_overhead_s": float(np.mean([r["overhead"] for r in sweep + seeds]))}
    out["billing_multiplier_dashboard_over_wall_clock_list_price"] = (
        GATE_SEEDS_TREATMENT_LAUNCH_ACTUAL_USD / (seeds_treatment_wall * A100_40GB_USD_PER_SECOND))
    return out


def relative_checkpoint_cost() -> dict:
    """Local seconds of one checkpoint's behaviour + geometry: the gate's vs this experiment's (full scoring sets, and
    option (e)'s subset), on base GPT-2. Tokenization is prepared once outside the timed part, as in training."""
    from transformers import GPT2TokenizerFast

    from src.data.generate_gate_calendar_arithmetic_dataset import build_gate_dataset
    from src.data.generate_modular_arithmetic_dataset import build_modular_arithmetic_dataset
    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model
    from src.training import finetune_gpt2_calendar_gate as gate
    from src.training import finetune_gpt2_modular_arithmetic as modular

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = load_base_gpt2_hf_model()
    validation = gate.load_wikitext2_token_chunks(tokenizer, "validation", 64, max_chunks=200)
    gate_pool = build_gate_dataset("counterfactual", "april_august")
    started = time.time()
    gate.evaluate_behaviour(model, tokenizer, gate_pool, validation, "cpu", gate_pool["train"][:96], swap_arm="april_august")
    gate.extract_geometry_activations(model, "cpu")
    gate_seconds = time.time() - started

    def time_modular(sets: dict) -> tuple[float, int]:
        prepared = {name: modular.prepare_scoring_set(tokenizer, s, tuple(range(13))) for name, s in sets.items()}
        started = time.time()
        _, per_item = modular.evaluate_modular_behaviour(model, tokenizer, sets, "mod13", validation, "cpu", prepared)
        with tempfile.TemporaryDirectory() as directory:
            np.savez(Path(directory) / "p.npz", **per_item)
            np.savez(Path(directory) / "g.npz", **modular.extract_number_geometry_activations(model, "cpu"))
        return time.time() - started, sum(len(s) for s in sets.values())

    pool = build_modular_arithmetic_dataset("mod13")
    full_seconds, full_prompts = time_modular(modular.subsample_scoring_sets(pool, None))
    subset_seconds, subset_prompts = time_modular(
        modular.subsample_scoring_sets(pool, None, held_out_train_frames_scored=SUBSET_HELD_OUT_TRAIN_FRAMES))
    return {"gate_checkpoint_local_s": gate_seconds,
            "gate_scoring_prompts": sum(len(v) for k, v in gate_pool.items() if k != "train") + 96,
            "modular_full_sets_local_s": full_seconds, "modular_full_sets_prompts": full_prompts,
            "modular_subset_local_s": subset_seconds, "modular_subset_prompts": subset_prompts,
            "ratio_full_sets": full_seconds / gate_seconds, "ratio_subset": subset_seconds / gate_seconds}


def storage_sizes_mb() -> dict:
    import torch

    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model
    from src.training.finetune_gpt2_modular_arithmetic import full_state_dict_fp32_with_tied_weights_stored_once

    model = load_base_gpt2_hf_model()
    with tempfile.TemporaryDirectory() as directory:
        deduplicated, plain = Path(directory) / "dedup.pt", Path(directory) / "plain.pt"
        torch.save(full_state_dict_fp32_with_tied_weights_stored_once(model), deduplicated)
        torch.save({k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}, plain)
        sizes = {"full_fp32_tied_once_mb": deduplicated.stat().st_size / 1e6, "full_fp32_gate_format_mb": plain.stat().st_size / 1e6}
    sizes["geometry_npz_uncompressed_mb"] = 13 * 13 * (24 + 16) * 768 * 4 / 1e6
    adapters = sorted(glob.glob(str(REPO_ROOT / "results" / "modular_arithmetic_runs_SMOKE_TEST" / "*lora16*" / "checkpoint_weights" / "step00002")))
    sizes["lora16_adapter_mb"] = sum(p.stat().st_size for p in Path(adapters[0]).iterdir()) / 1e6 if adapters else 9.46
    sizes["lora64_adapter_mb"] = GATE_LORA64_ADAPTER_MB
    sizes["lora4_adapter_mb_estimate"] = sizes["lora16_adapter_mb"] / 4
    return sizes


def run_seconds(timings: dict, family: str, num_steps: int, num_checkpoints: int, ratio: float,
                full_weight_size_ratio: float = 1.0) -> dict:
    """full_weight_size_ratio scales the gate's measured fp32 save time by file size (our tied-once file / the gate's)."""
    t = timings[family]
    weight_save = t["weight_save_per_checkpoint_s"] * (full_weight_size_ratio if family == "full" else 1.0)
    parts = {"training_s": num_steps * t["training_step_s"],
             "checkpoints_s": num_checkpoints * max(ratio, 1.0) * t["checkpoint_behaviour_plus_geometry_s"],
             "weights_s": (num_checkpoints - 1) * weight_save, "overhead_s": t["container_overhead_s"]}
    parts["total_s"] = sum(parts.values())
    return parts


def option_cost(timings: dict, sizes: dict, runs: dict[str, int], num_steps: int, segments, ratio: float,
                full_weights_every_100_only: bool = False) -> dict:
    from src.training.finetune_gpt2_modular_arithmetic import dense_checkpoint_steps

    steps = dense_checkpoint_steps(num_steps, segments)
    num_checkpoints = len(steps)
    size_ratio = sizes["full_fp32_tied_once_mb"] / sizes["full_fp32_gate_format_mb"]
    full_weight_fraction = 1.0
    if full_weights_every_100_only:  # breaks the project rule; priced for information only
        full_weight_fraction = sum(1 for s in steps if s > 0 and s % 100 == 0) / (num_checkpoints - 1)
        size_ratio *= full_weight_fraction
    lora = run_seconds(timings, "lora", num_steps, num_checkpoints, ratio)
    full = run_seconds(timings, "full", num_steps, num_checkpoints, ratio, size_ratio)
    lora_runs = runs["lora4"] + runs["lora16"] + runs["lora64"]
    seconds = lora_runs * lora["total_s"] + runs["full"] * full["total_s"]
    adapter_mb = (runs["lora4"] * sizes["lora4_adapter_mb_estimate"] + runs["lora16"] * sizes["lora16_adapter_mb"]
                  + runs["lora64"] * sizes["lora64_adapter_mb"]
                  + runs["full"] * sizes["full_fp32_tied_once_mb"] * full_weight_fraction)
    storage_gb = ((num_checkpoints - 1) * adapter_mb + (lora_runs + runs["full"]) * num_checkpoints
                  * sizes["geometry_npz_uncompressed_mb"]) / 1e3
    return {"runs": lora_runs + runs["full"], "num_steps": num_steps, "num_checkpoints": num_checkpoints,
            "ratio_used": max(ratio, 1.0), "lora_minutes_per_run": lora["total_s"] / 60, "full_minutes_per_run": full["total_s"] / 60,
            "typical_usd": seconds * A100_40GB_USD_PER_SECOND, "worst_case_usd": WORST_CASE_FACTOR * seconds * A100_40GB_USD_PER_SECOND,
            "full_run_weight_seconds": full["weights_s"], "storage_gb": storage_gb}


def options_table(timings: dict, sizes: dict, relative: dict) -> list[dict]:
    full_ratio, subset_ratio = relative["ratio_full_sets"], relative["ratio_subset"]
    rows = [
        ("O0", "as drafted + (a) evaluator speed-up", FULL_GRID, 3000, DENSE, full_ratio,
         "nothing (the speed-up is exact)"),
        ("O1", "(a) + (b) every 200 steps after 500", FULL_GRID, 3000, DENSE_THEN_200, full_ratio,
         "time resolution after step 500 (200 instead of 100 steps)"),
        ("O2", "(a) + (c) 2,000-step cap", FULL_GRID, 2000, DENSE, full_ratio,
         "a third of the budget for delayed generalization"),
        ("O3", "(a) + (d) controls 2 seeds (20 runs)", CONTROLS_TWO_SEEDS, 3000, DENSE, full_ratio,
         "weaker specificity test: with 2 seeds a control counts as ringed only if BOTH seeds ring (1/2 = NONE)"),
        ("O4", "(a) + (d) drop LoRA-4 (21 runs)", DROP_LORA4, 3000, DENSE, full_ratio,
         "the smallest rank (Q4's lower end)"),
        ("O5", "(a) + (e) held-out facts in 4 of 16 train frames", FULL_GRID, 3000, DENSE, subset_ratio,
         "held-out accuracy from 1,200 instead of 4,800 statements per checkpoint (same 50 facts)"),
        ("C1", "(a)+(b)+(e)", FULL_GRID, 3000, DENSE_THEN_200, subset_ratio, "as O1 + O5"),
        ("C2", "(a)+(b)+(e)+(d) controls 2 seeds", CONTROLS_TWO_SEEDS, 3000, DENSE_THEN_200, subset_ratio, "as O1 + O3 + O5"),
        ("C3", "(a)+(b)+(e)+(c) 2,000 steps", FULL_GRID, 2000, DENSE_THEN_200, subset_ratio, "as O1 + O2 + O5"),
        ("C4", "(a)+(b)+(e)+(c) 2,000 steps+(d) controls 2 seeds", CONTROLS_TWO_SEEDS, 2000, DENSE_THEN_200, subset_ratio,
         "as O1 + O2 + O3 + O5"),
        ("C5", "(a)+(b)+(e)+(c) 1,500 steps+(d) controls 2 seeds", CONTROLS_TWO_SEEDS, 1500, DENSE_THEN_200, subset_ratio,
         "as C4, half the step budget"),
    ]
    table = [{"id": i, "option": label, "sacrifices": sacrifice,
              **option_cost(timings, sizes, runs, steps, segments, ratio)}
             for i, label, runs, steps, segments, ratio, sacrifice in rows]
    table.append({"id": "F", "option": "C2 but full-FT fp32 weights only at multiples of 100 steps (BREAKS the project rule)",
                  "sacrifices": "full-FT weights at the dense early checkpoints (activations still at every checkpoint)",
                  **option_cost(timings, sizes, CONTROLS_TWO_SEEDS, 3000, DENSE_THEN_200, subset_ratio,
                                full_weights_every_100_only=True)})
    return table


SMOKE_LAUNCH_RECORD = REPO_ROOT / "results" / "modular_arithmetic_launch_records" / "20261129T193650Z_SMOKE_TEST.json"
SMOKE_RUN_BY_FAMILY = {"lora": "main__mod13__lora16__seed0_SMOKE_TEST", "full": "main__scrambled_table__full__seed0_SMOKE_TEST"}
METRIC_SECONDS_JSON = OUTPUT_DIR / "metric_seconds.json"


def minutes_per_run_from_smoke_test(cost_option: str) -> dict:
    """MEASURED A100 rates from the timing smoke test (per training step, per checkpoint, per weight save, overhead)
    plus the ESTIMATED in-container metric time (scripts/measure_modular_metric_seconds.py), for a full run of the cost
    option. Worst case = WORST_CASE_FACTOR x typical."""
    from src.analysis.modular_arithmetic_preregistered_decisions import is_circular_probe_anchor_step
    from src.training.finetune_gpt2_modular_arithmetic import dense_checkpoint_steps
    from src.utils.modular_arithmetic_run_settings import settings_for_cost_option

    from src.utils.modular_arithmetic_run_settings import IN_CONTAINER_CIRCULAR_PROBE

    settings = settings_for_cost_option(cost_option)
    steps = dense_checkpoint_steps(settings["num_steps"], tuple(tuple(s) for s in settings["checkpoint_segments"]))
    extrapolated = json.loads(SMOKE_LAUNCH_RECORD.read_text())["extrapolated_full_runs"]
    metric = json.loads(METRIC_SECONDS_JSON.read_text())
    anchors = sum(is_circular_probe_anchor_step(s, settings["num_steps"]) for s in steps)
    # Amendment 1: without the in-container probe every checkpoint costs the measured non-anchor time.
    container_anchors = anchors if IN_CONTAINER_CIRCULAR_PROBE else 0
    metric_seconds = metric["container_over_local_ratio"] * (
        container_anchors * metric["local_seconds_anchor_checkpoint"]
        + (len(steps) - container_anchors) * metric["local_seconds_other_checkpoint"])
    local_probe_seconds = anchors * (metric["local_seconds_anchor_checkpoint"] - metric["local_seconds_other_checkpoint"])
    out = {"cost_option": cost_option, "num_steps": settings["num_steps"], "num_checkpoints": len(steps),
           "in_container_circular_probe": IN_CONTAINER_CIRCULAR_PROBE,
           "metric_minutes_per_run_estimate": metric_seconds / 60,
           "local_probe_minutes_per_run_estimate_at_0_usd": local_probe_seconds / 60}
    for family, run_name in SMOKE_RUN_BY_FAMILY.items():
        rates = extrapolated[run_name]
        training_seconds = (settings["num_steps"] * rates["seconds_per_step"] + len(steps) * rates["seconds_per_checkpoint"]
                            + (len(steps) - 1) * rates["seconds_per_weight_save"] + rates["overhead_seconds"])
        typical = (training_seconds + metric_seconds) / 60
        out[family] = {"training_minutes_measured_rates": training_seconds / 60, "typical_minutes": round(typical, 2),
                       "worst_case_minutes": round(WORST_CASE_FACTOR * typical, 2)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-smoke-test", action="store_true",
                        help="per-run minutes for the grid from the measured timing smoke test + metric estimate")
    parser.add_argument("--reuse-local-measurements", action="store_true",
                        help="reuse relative_checkpoint_cost and storage sizes from the existing estimate.json")
    parser.add_argument("--relative-cost-json", type=Path, default=None,
                        help="a JSON with relative_checkpoint_cost()'s keys, measured separately")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.from_smoke_test:
        measured = {option: minutes_per_run_from_smoke_test(option) for option in ("C2", "C4")}
        (OUTPUT_DIR / "measured_minutes_per_run.json").write_text(json.dumps(measured, indent=2))
        print(json.dumps(measured, indent=2))
        return
    timings = gate_a100_timings()
    previous = json.loads((OUTPUT_DIR / "estimate.json").read_text()) if args.reuse_local_measurements else {}
    if args.relative_cost_json is not None:
        previous["relative_checkpoint_cost_local_cpu"] = json.loads(args.relative_cost_json.read_text())
    relative = previous.get("relative_checkpoint_cost_local_cpu") or relative_checkpoint_cost()
    sizes = previous.get("storage_sizes_mb") or storage_sizes_mb()
    options = options_table(timings, sizes, relative)
    multiplier = timings["billing_multiplier_dashboard_over_wall_clock_list_price"]
    estimate = {"label": "ESTIMATE (inputs measured, combination estimated); no Modal call was made",
                "worst_case_factor": WORST_CASE_FACTOR, "gate_a100_timings": timings,
                "relative_checkpoint_cost_local_cpu": relative, "storage_sizes_mb": sizes, "options": options}
    (OUTPUT_DIR / "estimate.json").write_text(json.dumps(estimate, indent=2))
    lines = ["# Pre-registration 04 (DRAFT): Modal cost options (ESTIMATES)", "",
             "Produced by `scripts/estimate_modular_arithmetic_modal_cost.py` (no Modal call). Inputs measured (gate A100 "
             "timings, local relative per-checkpoint cost, file sizes); combination estimated. Worst case = "
             f"{WORST_CASE_FACTOR} x typical. A100 40 GB at ${A100_40GB_USD_PER_SECOND}/s. The gate's dashboard bill was "
             f"{multiplier:.2f}x its wall clock at list price (CPU/RAM on top), inside the worst-case margin.", "",
             f"Relative per-checkpoint cost vs the gate (local CPU, floored at 1.0): full sets {relative['ratio_full_sets']:.2f} "
             f"({relative['modular_full_sets_prompts']} prompts), subset {relative['ratio_subset']:.2f} "
             f"({relative['modular_subset_prompts']}); gate {relative['gate_scoring_prompts']} prompts.", "",
             "| id | option | runs | steps | checkpoints | LoRA min/run | full min/run | typical $ | worst case $ | storage GB | sacrifices |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in options:
        lines.append(f"| {o['id']} | {o['option']} | {o['runs']} | {o['num_steps']} | {o['num_checkpoints']} | "
                     f"{o['lora_minutes_per_run']:.1f} | {o['full_minutes_per_run']:.1f} | {o['typical_usd']:.2f} | "
                     f"{o['worst_case_usd']:.2f} | {o['storage_gb']:.0f} | {o['sacrifices']} |")
    base = options[0]
    lines += ["", f"- fp32 full-FT weights at every checkpoint cost {base['full_run_weight_seconds'] / 60:.1f} min per full run: "
              f"the gate's measured {timings['full']['weight_save_per_checkpoint_s']:.1f} s per save, scaled by file size "
              f"({sizes['full_fp32_tied_once_mb']:.0f} MB here vs the gate's {sizes['full_fp32_gate_format_mb']:.0f} MB).",
              "- Storage is within the volume's 1 TiB/month free allowance in every option (modal.com/pricing, read 2026-11-29)."]
    (OUTPUT_DIR / "estimate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
