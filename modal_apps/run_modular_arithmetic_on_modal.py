"""Launch the pre-registration 04 (DRAFT) grid on Modal A100s: GPT-2 small fine-tuned on addition mod 13 and its two
controls, with dense checkpoints. NOTHING HAS BEEN LAUNCHED; every launch needs an explicit "go" from David.

Refusals (before anything is sent to Modal):
  * a non-smoke launch while configs/modular_arithmetic_run_grid.yaml has `preregistered: false`;
  * a budget item that is not an id in COMPUTE_LEDGER.md (the grid's `modular_formation` is not there yet), or a
    launch the budget guard (src/utils/modal_budget_guard.py) says would exceed a cap;
  * --confirm-estimate-usd different from the printed WORST-CASE total;
  * a non-smoke launch from a dirty tracked tree.

  .venv/bin/python -c "from modal_apps.run_modular_arithmetic_on_modal import dry_estimate; dry_estimate()"
  .venv/bin/python -c "from modal_apps.run_modular_arithmetic_on_modal import dry_estimate; dry_estimate(smoke_test=True)"
  .venv/bin/modal run modal_apps/run_modular_arithmetic_on_modal.py --smoke-test                       # estimate only
  .venv/bin/modal run modal_apps/run_modular_arithmetic_on_modal.py --smoke-test --confirm-estimate-usd <worst case>

Results go to the Modal Volume `neuro240-results` at modular_arithmetic_runs/<run_name>/ (smoke: <run_name>_SMOKE_TEST).
Geometry METRICS are not computed in the GPU container (they need no GPU): after `modal volume get`, run
src.analysis.modular_arithmetic_preregistered_decisions.compute_modular_geometry_metrics_for_run_directory locally.
The container returns timings only (no metric values), so a pipeline check cannot bias anything.

Only `modal` and the standard library are imported at module level, because Modal imports this file in the
image-build container before `src` is mounted (as for modal_apps/run_gate_on_modal.py). Gate helpers (requirement
pins, estimates, run selection) are imported from the gate launcher only on the local side.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import json
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "neuro240-modular-arithmetic"
MODULAR_GPU = "A100"  # A100 40 GB; must equal the grid's gpu and the gate's GATE_GPU (the cost helpers check it)
MAX_CONCURRENT_CONTAINERS = 8
SMOKE_TEST_TIMEOUT_SECONDS = 5 * 60
FULL_RUN_TIMEOUT_SECONDS = 45 * 60  # worst case ~30 min (full FT, 3,000 steps, 58 checkpoints with fp32 weights)
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
RESULTS_SUBDIRECTORY = "modular_arithmetic_runs"
HF_CACHE_DIR = "/hf_cache"
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
DEFAULT_GRID_PATH = "configs/modular_arithmetic_run_grid.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "modular_arithmetic_launch_records"


def pinned_requirements_for_container() -> list[str]:
    """The gate container's pins (same packages and versions); [] inside a Modal container (image already built)."""
    if not modal.is_local():
        return []
    from modal_apps.run_gate_on_modal import pinned_requirements_for_gate_container

    return pinned_requirements_for_gate_container()


def _predownload_gpt2_and_wikitext2() -> None:
    """Image build step (identical to the gate's): cache GPT-2, its TransformerLens files and WikiText-2."""
    from datasets import load_dataset
    from transformer_lens import HookedTransformer
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    GPT2TokenizerFast.from_pretrained("gpt2")
    GPT2LMHeadModel.from_pretrained("gpt2")
    HookedTransformer.from_pretrained("gpt2", device="cpu")
    for split in ("train", "validation"):
        load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)


modular_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*pinned_requirements_for_container())
    .env({"HF_HOME": HF_CACHE_DIR})
    .run_function(_predownload_gpt2_and_wikitext2)
    .env({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_python_source("src")
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=modular_image)


# ----------------------------------------------------------------------------------------------- remote functions

METRICS_FILENAME = "geometry_metrics_by_checkpoint.jsonl"
RUN_SUMMARY_FILENAME = "run_summary.json"


def _compute_metrics_and_summary_in_container(output_dir: Path) -> dict:
    """Decision 8 at the freeze: the pre-registered geometry metrics and the run summary are computed in the container
    right after training, as the gate does. A failure is reported, not raised (training outputs are already on the
    volume, and a relaunch recomputes missing metrics). Returns status and timing only, never metric values."""
    from src.analysis.modular_arithmetic_preregistered_decisions import (
        compute_modular_geometry_metrics_for_run_directory,
        read_jsonl,
        summarize_run,
    )
    from src.utils.modular_arithmetic_run_settings import IN_CONTAINER_CIRCULAR_PROBE

    started = time.time()
    try:
        # Amendment 1: the descriptive C3 probe is computed afterwards, locally (compute_modular_arithmetic_probe_locally.py)
        geometry = compute_modular_geometry_metrics_for_run_directory(
            output_dir, include_circular_probe=IN_CONTAINER_CIRCULAR_PROBE)
        summary = summarize_run(read_jsonl(output_dir / "behaviour_by_checkpoint.jsonl"), geometry)
        (output_dir / RUN_SUMMARY_FILENAME).write_text(json.dumps(summary, indent=2))
        status = {"metrics_status": "completed", "metrics_checkpoints": len(geometry)}
    except Exception as error:  # noqa: BLE001 -- surfaced in the launch record
        for name in (METRICS_FILENAME, RUN_SUMMARY_FILENAME):
            (output_dir / name).unlink(missing_ok=True)  # a partial file would block the recompute
        status = {"metrics_status": "failed", "metrics_error": f"{type(error).__name__}: {error}"}
    finally:
        results_volume.commit()
    return {**status, "metrics_seconds": round(time.time() - started, 2)}


def _run_modular_condition_in_container(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    import os

    import torch

    from src.training.finetune_gpt2_modular_arithmetic import ModularRunConfig, run_modular_arithmetic_finetuning

    started = time.time()
    config = ModularRunConfig(**{**config_dict, "device": "cuda"})
    if smoke_test != config.run_name.endswith(SMOKE_TEST_SUFFIX):
        raise ValueError(f"smoke_test={smoke_test} but run_name={config.run_name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in the container")
    output_dir = Path(RESULTS_MOUNT) / RESULTS_SUBDIRECTORY / config.run_name
    result = {"run_name": config.run_name, "output_dir_on_volume": str(output_dir.relative_to(RESULTS_MOUNT)),
              "gpu_name": torch.cuda.get_device_name(0)}
    if not smoke_test and (output_dir / "run_complete.json").exists():
        metrics = {}
        if not (output_dir / METRICS_FILENAME).exists() or not (output_dir / RUN_SUMMARY_FILENAME).exists():
            metrics = _compute_metrics_and_summary_in_container(output_dir)
        return {**result, **metrics, "status": "skipped_already_complete", "wall_clock_seconds": time.time() - started}
    container_provenance = {**provenance, "modal": {
        "app": APP_NAME, "gpu_name": result["gpu_name"], "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda, "modal_task_id": os.environ.get("MODAL_TASK_ID"), "smoke_test": smoke_test}}
    try:
        summary = run_modular_arithmetic_finetuning(config, output_dir, container_provenance,
                                                    on_checkpoint=lambda _record: results_volume.commit())
    finally:
        results_volume.commit()
    metrics = _compute_metrics_and_summary_in_container(output_dir)  # smoke runs too: it times this step
    timing = []
    for line in (output_dir / "behaviour_by_checkpoint.jsonl").read_text().splitlines():
        record = json.loads(line)  # timing fields only; metric values are deliberately not returned
        timing.append({key: round(record[key], 2) for key in ("step", "seconds_elapsed", "seconds_training_since_last_checkpoint",
                                                               "seconds_behaviour", "seconds_geometry", "seconds_weights")})
    return {**result, **metrics, "total_seconds": summary["total_seconds"], "final_step": summary["final_step"],
            "status": "completed", "checkpoint_timing": timing, "wall_clock_seconds": time.time() - started}


_REMOTE_FUNCTION_OPTIONS = dict(gpu=MODULAR_GPU, volumes={RESULTS_MOUNT: results_volume}, retries=0,
                                max_containers=MAX_CONCURRENT_CONTAINERS)


@app.function(timeout=SMOKE_TEST_TIMEOUT_SECONDS, **_REMOTE_FUNCTION_OPTIONS)
def run_one_modular_condition_smoke(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """Smoke-test runs: capped at 5 minutes (container start-up included)."""
    return _run_modular_condition_in_container(config_dict, smoke_test, provenance)


@app.function(timeout=FULL_RUN_TIMEOUT_SECONDS, **_REMOTE_FUNCTION_OPTIONS)
def run_one_modular_condition(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """Pre-registered runs: capped at 45 minutes."""
    return _run_modular_condition_in_container(config_dict, smoke_test, provenance)


# ----------------------------------------------------------------------------------------------- run grid (pure)

def load_modular_run_grid(path: str | Path = DEFAULT_GRID_PATH) -> dict:
    import yaml

    path = Path(path)
    return yaml.safe_load((path if path.is_absolute() else REPO_ROOT / path).read_text())


def expand_modular_run_grid(grid: dict) -> list[dict]:
    """One dict per run: run_name, phase, arm, method, gpu, expected_minutes, worst_case_minutes, budget_item and
    config (ModularRunConfig kwargs = settings_for_cost_option(grid's cost_option) + arm, method, rank, LR, seed)."""
    from src.data.generate_modular_arithmetic_dataset import ARMS
    from src.utils.modular_arithmetic_run_settings import settings_for_cost_option

    cost_option = grid["cost_option"]
    settings = {**settings_for_cost_option(cost_option), **grid.get("config_overrides", {})}  # pre-registration 13
    phase_settings = grid.get("phase_settings", {})  # pre-registration 13: per-phase overrides and minutes
    selected_learning_rates = grid.get("selected_learning_rates", {})
    runs = []
    for phase, blocks in grid["phases"].items():
        phase_overrides = phase_settings.get(phase, {}).get("overrides", {})
        phase_minutes = phase_settings.get(phase, {})
        for block in blocks:
            if block["arm"] not in ARMS:
                raise ValueError(f"unknown arm {block['arm']!r}; arms: {ARMS}")
            for method_name in block["methods"]:
                spec = grid["methods"][method_name]
                kind = spec["method"]
                if (kind == "lora") != (spec["lora_rank"] is not None):
                    raise ValueError(f"{method_name}: lora_rank must be set for (and only for) LoRA")
                expected = float((phase_minutes.get("expected_minutes") or grid["expected_minutes_per_run"][cost_option])[kind])
                worst = float((phase_minutes.get("worst_case_minutes") or grid["worst_case_minutes_per_run"][cost_option])[kind])
                learning_rate = spec["learning_rate"]
                blocked = None
                if learning_rate == "selected":  # pre-registration 13: the main runs use the sweep's choice
                    learning_rate = selected_learning_rates.get(method_name)
                    if learning_rate is None:
                        blocked = (f"{method_name}: learning rate not selected yet (run the lr_sweep phase, then fill "
                                   f"selected_learning_rates.{method_name} in the grid)")
                if worst < expected:
                    raise ValueError(f"worst case {worst} < typical {expected} minutes for {kind}")
                for seed in block["seeds"]:
                    run_name = f"{phase}__{block['arm']}__{method_name}__seed{seed}"
                    config = {**settings, **phase_overrides, "run_name": run_name, "arm": block["arm"], "method": kind,
                              "lora_rank": spec["lora_rank"],
                              "learning_rate": None if learning_rate is None else float(learning_rate),
                              "seed": int(seed),
                              "extra": {"phase": phase, "method_name": method_name, "cost_option": cost_option,
                                        "preregistration": grid["preregistration"]}}
                    runs.append({"run_name": run_name, "phase": phase, "arm": block["arm"], "method": method_name,
                                 "gpu": grid["gpu"], "expected_minutes": expected, "worst_case_minutes": worst,
                                 "budget_item": grid["budget_item"], "config": config, "blocked": blocked})
    names = [r["run_name"] for r in runs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate run names: {duplicates}")
    return runs


def make_smoke_test_runs(grid: dict, base_runs: list[dict]) -> list[dict]:
    """Smoke copies = TIMING runs: MODAL_TIMING_SMOKE_OVERRIDES (20 steps, 3 checkpoints, otherwise the real config)."""
    from src.utils.modular_arithmetic_run_settings import MODAL_TIMING_SMOKE_OVERRIDES

    smoke_runs = []
    for run in base_runs:
        run = copy.deepcopy(run)
        run["run_name"] += SMOKE_TEST_SUFFIX
        run["config"]["run_name"] = run["run_name"]
        run["config"].update(MODAL_TIMING_SMOKE_OVERRIDES)
        run["expected_minutes"] = run["worst_case_minutes"] = float(grid["smoke_test"]["expected_minutes_per_run"])
        run["budget_item"] = grid["smoke_test"]["budget_item"]
        smoke_runs.append(run)
    return smoke_runs


def plan_modular_launch(grid: dict, smoke_test: bool, only: str) -> list[dict]:
    from modal_apps.run_gate_on_modal import select_runs

    runs = expand_modular_run_grid(grid)
    if smoke_test and not only.strip():
        by_name = {r["run_name"]: r for r in runs}
        wanted = [entry["run_name"] for entry in grid["smoke_test"]["runs"]]
        missing = [name for name in wanted if name not in by_name]
        if missing:
            raise ValueError(f"smoke_test.runs not in the grid: {missing}")
        return make_smoke_test_runs(grid, [by_name[name] for name in wanted])
    selected = select_runs(runs, only)
    blocked = [r["blocked"] for r in selected if r.get("blocked")]
    if blocked and not smoke_test:  # pre-registration 13: no main run before its learning rate is selected
        raise SystemExit("Refusing: " + "; ".join(sorted(set(blocked))))
    return make_smoke_test_runs(grid, selected) if smoke_test else selected


def extrapolate_full_run_minutes(checkpoint_timing: list[dict], total_seconds: float, wall_clock_seconds: float,
                                 num_steps: int, num_checkpoints: int, metrics_seconds: float = 0.0) -> dict:
    """From a timing smoke run's per-checkpoint timings: seconds per training step, per checkpoint (behaviour +
    geometry), per weight save, per checkpoint of in-container metrics, and the container overhead, extrapolated to a
    run of num_steps / num_checkpoints. Metric time per checkpoint is an upper bound from a smoke run, where 2 of its
    3 checkpoints are C3-probe anchors (19 of 46 in a C2 run)."""
    later = [t for t in checkpoint_timing if t["step"] > 0]
    steps = [b["step"] - a["step"] for a, b in zip(checkpoint_timing, checkpoint_timing[1:])]
    seconds_per_step = sum(t["seconds_training_since_last_checkpoint"] for t in later) / sum(steps)
    per_checkpoint = sum(t["seconds_behaviour"] + t["seconds_geometry"] for t in checkpoint_timing) / len(checkpoint_timing)
    per_weight_save = sum(t["seconds_weights"] for t in later) / len(later)
    other_in_run = max(0.0, total_seconds - sum(t["seconds_training_since_last_checkpoint"] + t["seconds_behaviour"]
                                                + t["seconds_geometry"] + t["seconds_weights"] for t in checkpoint_timing))
    overhead = max(0.0, wall_clock_seconds - total_seconds - metrics_seconds) + other_in_run
    metrics_per_checkpoint = metrics_seconds / len(checkpoint_timing)
    total = (num_steps * seconds_per_step + num_checkpoints * (per_checkpoint + metrics_per_checkpoint)
             + (num_checkpoints - 1) * per_weight_save + overhead)
    return {"seconds_per_step": seconds_per_step, "seconds_per_checkpoint": per_checkpoint,
            "seconds_per_weight_save": per_weight_save, "metrics_seconds_per_checkpoint": metrics_per_checkpoint,
            "overhead_seconds": overhead, "minutes": total / 60}


def estimated_wall_clock_minutes(runs: list[dict], max_containers: int = MAX_CONCURRENT_CONTAINERS,
                                 worst_case: bool = False) -> float:
    """Wall clock with at most `max_containers` at once (the account allows 10 GPUs account-wide, COMPUTE_LEDGER.md):
    greedy list scheduling in launch order (src/utils/modal_wall_clock.py). 20 C2 runs = waves of 8, 8 and 4."""
    from src.utils.modal_wall_clock import estimated_wall_clock_minutes as shared_estimate

    return shared_estimate(runs, max_containers, worst_case=worst_case)


def wall_clock_line(runs: list[dict]) -> str:
    return (f"WALL CLOCK (at most {MAX_CONCURRENT_CONTAINERS} containers at once; the account allows 10 GPUs in total): "
            f"typical {estimated_wall_clock_minutes(runs):.1f} min, worst case "
            f"{estimated_wall_clock_minutes(runs, worst_case=True):.1f} min for {len(runs)} run(s)")


def refuse_unless_preregistered(grid: dict, smoke_test: bool, runs: list[dict] | None = None) -> None:
    """Non-smoke launches need `preregistered: true`, except runs that are all in a phase the grid lists under
    `allowed_before_freeze` (pre-registration 13's lr_sweep, whose selection rule is committed before it runs)."""
    allowed_phases = set(grid.get("allowed_before_freeze", []))
    if runs and allowed_phases and all(r["phase"] in allowed_phases for r in runs):
        return
    if not smoke_test and grid.get("preregistered") is not True:
        raise SystemExit("Refusing to launch: pre-registration 04 is a DRAFT (`preregistered: false` in the grid). "
                         "Only --smoke-test is allowed until the lead freezes it.")


def dry_estimate(only: str = "", grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False) -> dict:
    """Print the launcher's estimate for this selection. No Modal calls, no ledger or launch-record writes."""
    from modal_apps.run_gate_on_modal import estimate_lines, estimate_summary

    runs = plan_modular_launch(load_modular_run_grid(grid), smoke_test, only)
    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTERED RUNS'} (dry estimate): {len(runs)} run(s)")
    for line in estimate_lines(runs):
        print(line)
    print(wall_clock_line(runs))
    return {**estimate_summary(runs), "wall_clock_minutes": estimated_wall_clock_minutes(runs),
            "worst_case_wall_clock_minutes": estimated_wall_clock_minutes(runs, worst_case=True)}


# ----------------------------------------------------------------------------------------------- local entrypoint

@app.local_entrypoint()
def main(grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False, only: str = "", confirm_estimate_usd: float = 0.0,
         spawn_only: bool = False) -> None:
    from modal_apps.run_gate_on_modal import confirmation_matches_estimate, estimate_lines, total_estimate_usd
    from src.utils.modal_budget_guard import A100_40GB_USD_PER_SECOND, append_pending_launch_row, compute_budget_check
    from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test

    grid_config = load_modular_run_grid(grid)
    runs = plan_modular_launch(grid_config, smoke_test, only)
    refuse_unless_preregistered(grid_config, smoke_test, runs)
    if not runs:
        raise SystemExit("No runs selected.")
    budget_items = sorted({r["budget_item"] for r in runs})
    if len(budget_items) != 1:
        raise SystemExit(f"one launch must use one budget item, got {budget_items}")
    typical_usd, total_usd = total_estimate_usd(runs), total_estimate_usd(runs, worst_case=True)
    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTERED RUNS'}: {len(runs)} run(s) from {grid}")
    print(f"price: ${A100_40GB_USD_PER_SECOND}/s for {MODULAR_GPU} (GPU only; container CPU/RAM billed on top)")
    for line in estimate_lines(runs):
        print(line)
    print(wall_clock_line(runs))
    try:
        budget = compute_budget_check(budget_items[0], total_usd)
    except ValueError as error:  # e.g. modular_formation not yet allocated in COMPUTE_LEDGER.md
        raise SystemExit(f"Refusing to launch (budget guard): {error}") from None
    for line in budget.summary_lines():
        print("  " + line)
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, smoke_test)
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, total_usd):
        raise SystemExit(f"Not launching: pass --confirm-estimate-usd {total_usd:.2f} (the WORST-CASE total; typical "
                         f"${typical_usd:.2f}). Only do this after David has said 'go' for it.")

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{SMOKE_TEST_SUFFIX if smoke_test else ''}.json"
    record = {"app": APP_NAME, "smoke_test": smoke_test, "grid": str(grid), "only": only, "gpu": MODULAR_GPU,
              "budget_item": budget_items[0], "estimated_worst_case_total_usd": total_usd,
              "estimated_typical_total_usd": typical_usd, "confirm_estimate_usd": confirm_estimate_usd,
              "budget_before_launch": {**dataclasses.asdict(budget), "violations": budget.violations},
              "git_commit": provenance["git_commit"], "provenance": provenance,
              "runs": [{"run_name": r["run_name"], "config": r["config"]} for r in runs], "status": "launching"}
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        budget_items[0], what_ran=f"pre-reg 04 {'SMOKE TEST' if smoke_test else 'runs'}: {len(runs)} run(s), only={only or '(default)'}",
        where_gpu=f"Modal / {MODULAR_GPU}", estimated_cost_usd=total_usd,
        notes=f"est. = worst case (typical ${typical_usd:.2f}); launch record {record_path.relative_to(REPO_ROOT)}; "
              f"commit {provenance['git_commit'][:7]}")
    print(f"launch record: {record_path}\nledger row appended:\n  {ledger_row}")
    remote_function = run_one_modular_condition_smoke if smoke_test else run_one_modular_condition
    if not smoke_test:  # the Modal timeout = this launch's worst case (pre-registration 13's runs exceed 45 min)
        remote_function = remote_function.with_options(
            timeout=max(FULL_RUN_TIMEOUT_SECONDS, int(60 * max(r["worst_case_minutes"] for r in runs)) + 300))
    if spawn_only:  # fire-and-forget: the runs keep going if this laptop sleeps or loses the network (2026-11-30)
        calls = {r["run_name"]: remote_function.spawn(r["config"], smoke_test, provenance).object_id for r in runs}
        record.update(status="spawned", function_call_ids=calls,
                      spawned_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        record_path.write_text(json.dumps(record, indent=2))
        print(f"spawned {len(calls)} run(s) (detached; completion = run_complete.json on the volume); launch record: {record_path}")
        for name, call_id in calls.items():
            print(f"  {name}: {call_id}")
        return
    results = []
    for run, result in zip(runs, remote_function.starmap([(r["config"], smoke_test, provenance) for r in runs],
                                                         return_exceptions=True)):
        if isinstance(result, BaseException):
            result = {"run_name": run["run_name"], "status": "failed", "error": f"{type(result).__name__}: {result}"}
        results.append(result)
        wall = result.get("wall_clock_seconds")
        print(f"  {result['run_name']}: {result['status']}" + (f", {wall / 60:.2f} min" if wall else f" ({result.get('error')})"))
        if wall is not None and wall > 60 * run["worst_case_minutes"]:
            print(f"  WARNING: {run['run_name']} took longer than its worst-case minutes: stop and tell David.")
    record.update(status="finished", results=results,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    if smoke_test:
        from src.training.finetune_gpt2_modular_arithmetic import DENSE_CHECKPOINT_SEGMENTS, dense_checkpoint_steps
        from src.utils.modular_arithmetic_run_settings import settings_for_cost_option

        settings = settings_for_cost_option(grid_config["cost_option"])
        num_steps = settings["num_steps"]
        segments = settings.get("checkpoint_segments") or DENSE_CHECKPOINT_SEGMENTS
        num_checkpoints = len(dense_checkpoint_steps(num_steps, tuple(tuple(s) for s in segments)))
        record["extrapolated_full_runs"] = {}
        for result in results:
            if result.get("status") == "completed":
                extrapolated = extrapolate_full_run_minutes(result["checkpoint_timing"], result["total_seconds"],
                                                            result["wall_clock_seconds"], num_steps, num_checkpoints,
                                                            metrics_seconds=result.get("metrics_seconds", 0.0))
                record["extrapolated_full_runs"][result["run_name"]] = extrapolated
                print(f"  {result['run_name']}: {extrapolated['seconds_per_step']:.3f} s/step, "
                      f"{extrapolated['seconds_per_checkpoint']:.1f} s/checkpoint, {extrapolated['seconds_per_weight_save']:.1f} "
                      f"s/weight save -> a full run ({num_steps} steps, {num_checkpoints} checkpoints) needs about "
                      f"{extrapolated['minutes']:.1f} min. Update the grid's minutes before the main launch.")
    record_path.write_text(json.dumps(record, indent=2))
