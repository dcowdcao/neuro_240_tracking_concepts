"""Launch pre-registration 10 (DRAFT: board maps with LoRA on GPT-2 small) on Modal A100s. NOTHING IS LAUNCHED
WITHOUT DAVID'S "GO"; the lead launches.

One container per run (topology x method x seed), running src/training/finetune_gpt2_board_walks.run_board_lora_finetuning
on CUDA. Outputs on the Volume `neuro240-results` at board_lora_runs/<run_name>/ (smoke: <run_name>_SMOKE_TEST): weights,
behaviour and the 13-site square-token activations at EVERY checkpoint; the Volume is committed after every checkpoint.
A relaunch of an unfinished run RESUMES from its last checkpoint (resume_state.pt); a finished run is skipped.

Refusals (before anything is sent to Modal):
  * a non-smoke launch while configs/board_lora_run_grid.yaml has `preregistered: false`;
  * a budget item the budget guard (src/utils/modal_budget_guard.py) says would exceed its hard cap (`board_lora`: $20);
  * --confirm-estimate-usd different from the printed WORST-CASE total;
  * a non-smoke launch from a dirty tracked tree;
  * --max-containers outside 1..10 (account-wide GPU limit; default 8).
Timeouts are per run (its worst-case minutes, rounded up), so the worst case the guard checks is a true upper bound.
Runs with different timeouts are different function variants (.with_options), and Modal gives each variant its own
container pool, so the cap is SPLIT across the variants (container_allocation: lean = 4 LoRA + 4 full containers), and
every run is spawned at once: Modal queues them, so `modal run --detach` survives a closed laptop.

  .venv/bin/python -c "from modal_apps.run_board_lora_on_modal import dry_estimate; dry_estimate()"                  # lean
  .venv/bin/python -c "from modal_apps.run_board_lora_on_modal import dry_estimate; dry_estimate(smoke_test=True)"
  .venv/bin/python -c "from modal_apps.run_board_lora_on_modal import dry_estimate; dry_estimate('optional_*')"
  .venv/bin/modal run modal_apps/run_board_lora_on_modal.py --smoke-test                                             # estimate only
  .venv/bin/modal run modal_apps/run_board_lora_on_modal.py --smoke-test --confirm-estimate-usd <worst case>
  .venv/bin/modal run modal_apps/run_board_lora_on_modal.py --confirm-estimate-usd <worst case>                       # lean

Only `modal` and the standard library are imported at module level (Modal imports this file in the image-build
container before `src` is mounted).
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import fnmatch
import json
import math
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "neuro240-board-lora"
BOARD_LORA_GPU = "A100"  # A100 40 GB
ACCOUNT_GPU_LIMIT = 10
DEFAULT_MAX_CONTAINERS = 8
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
RESULTS_SUBDIRECTORY = "board_lora_runs"
HF_CACHE_DIR = "/hf_cache"
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
DEFAULT_GRID_PATH = "configs/board_lora_run_grid.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "board_lora_launch_records"


def pinned_requirements_for_container() -> list[str]:
    """The gate container's pins (same packages and versions); [] inside a Modal container (image already built)."""
    if not modal.is_local():
        return []
    from modal_apps.run_gate_on_modal import pinned_requirements_for_gate_container

    return pinned_requirements_for_gate_container()


def _predownload_gpt2_and_wikitext2() -> None:
    """Image build step (as the gate's): cache GPT-2, its TransformerLens files and WikiText-2."""
    from datasets import load_dataset
    from transformer_lens import HookedTransformer
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    GPT2TokenizerFast.from_pretrained("gpt2")
    GPT2LMHeadModel.from_pretrained("gpt2")
    HookedTransformer.from_pretrained("gpt2", device="cpu")
    for split in ("train", "validation"):
        load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)


board_lora_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*pinned_requirements_for_container())
    .env({"HF_HOME": HF_CACHE_DIR})
    .run_function(_predownload_gpt2_and_wikitext2)
    .env({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_python_source("src")
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=board_lora_image)


# ----------------------------------------------------------------------------------------------- remote function

def _run_board_lora_in_container(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    import os

    import torch

    from src.training.finetune_gpt2_board_walks import BoardLoraRunConfig, run_board_lora_finetuning

    started = time.time()
    config = BoardLoraRunConfig(**{**config_dict, "device": "cuda"})
    if smoke_test != config.run_name.endswith(SMOKE_TEST_SUFFIX):
        raise ValueError(f"smoke_test={smoke_test} but run_name={config.run_name!r}")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in the container")
    output_dir = Path(RESULTS_MOUNT) / RESULTS_SUBDIRECTORY / config.run_name
    result = {"run_name": config.run_name, "output_dir_on_volume": str(output_dir.relative_to(RESULTS_MOUNT)),
              "gpu_name": torch.cuda.get_device_name(0)}
    if not smoke_test and (output_dir / "run_complete.json").exists():
        return {**result, "status": "skipped_already_complete", "wall_clock_seconds": time.time() - started}
    resumed = (output_dir / "resume_state.pt").exists()
    container_provenance = {**provenance, "modal": {
        "app": APP_NAME, "gpu_name": result["gpu_name"], "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda, "modal_task_id": os.environ.get("MODAL_TASK_ID"), "smoke_test": smoke_test}}
    commit_seconds: list[float] = []

    def commit_volume(_record: dict) -> None:  # after every checkpoint; timed (full runs write ~1.5 GB per checkpoint)
        commit_started = time.time()
        results_volume.commit()
        commit_seconds.append(round(time.time() - commit_started, 2))

    try:
        summary = run_board_lora_finetuning(config, output_dir, container_provenance, on_checkpoint=commit_volume)
    finally:
        results_volume.commit()
    timing = []
    for line in (output_dir / "behaviour_by_checkpoint.jsonl").read_text().splitlines():
        record = json.loads(line)  # timing fields only; metric values are deliberately not returned
        timing.append({key: round(record[key], 2) for key in ("step", "seconds_elapsed", "seconds_training_since_last_checkpoint",
                                                               "seconds_behaviour", "seconds_geometry", "seconds_weights")})
    return {**result, "status": "completed", "resumed": resumed, "final_step": summary.get("final_step"),
            "total_seconds": summary.get("total_seconds_this_session"), "checkpoint_timing": timing,
            "volume_commit_seconds": commit_seconds, "wall_clock_seconds": time.time() - started}


@app.function(gpu=BOARD_LORA_GPU, volumes={RESULTS_MOUNT: results_volume}, retries=0,
              max_containers=DEFAULT_MAX_CONTAINERS, timeout=10 * 60)
def run_one_board_lora_condition(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """One run. The launcher sets its timeout (the run's worst-case minutes) with .with_options."""
    return _run_board_lora_in_container(config_dict, smoke_test, provenance)


# ----------------------------------------------------------------------------------------------- run grid (pure)

def load_board_lora_grid(path: str | Path = DEFAULT_GRID_PATH) -> dict:
    import yaml

    path = Path(path)
    return yaml.safe_load((path if path.is_absolute() else REPO_ROOT / path).read_text())


def expand_board_lora_grid(grid: dict) -> list[dict]:
    """One dict per run: run_name, phase, topology, method_name, gpu, expected / worst-case minutes, budget item,
    config (BoardLoraRunConfig kwargs = PREREGISTRATION_10_SETTINGS + the method + topology + seed)."""
    from src.utils.board_lora_run_settings import PREREGISTRATION_10_SETTINGS, run_minutes

    runs = []
    for phase, blocks in grid["phases"].items():
        for block in blocks:
            for topology in block["topologies"]:
                for method_name in block["methods"]:
                    spec = grid["methods"][method_name]
                    for seed in block["seeds"]:
                        run_name = f"{phase}__{topology}__{method_name}__seed{seed}"
                        config = {**PREREGISTRATION_10_SETTINGS, "run_name": run_name, "topology": topology, "seed": int(seed),
                                  "method": spec["method"], "lora_rank": spec["lora_rank"],
                                  "learning_rate": float(spec["learning_rate"]),
                                  "label_mode": spec.get("label_mode", PREREGISTRATION_10_SETTINGS["label_mode"]),
                                  "extra": {"phase": phase, "method_name": method_name, "preregistration": grid["preregistration"]}}
                        minutes = run_minutes(spec["method"], spec["lora_rank"], config["num_steps"])
                        runs.append({"run_name": run_name, "phase": phase, "topology": topology, "method": method_name,
                                     "gpu": grid["gpu"], "expected_minutes": minutes["typical_minutes"],
                                     "worst_case_minutes": minutes["worst_case_minutes"], "budget_item": grid["budget_item"],
                                     "config": config})
    names = [r["run_name"] for r in runs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate run names in the grid")
    return runs


def make_smoke_test_runs(grid: dict, base_runs: list[dict]) -> list[dict]:
    """Smoke copies = TIMING runs (MODAL_TIMING_SMOKE_OVERRIDES: full-size batches, 20 steps, 3 checkpoints)."""
    from src.utils.board_lora_run_settings import MODAL_TIMING_SMOKE_OVERRIDES

    smoke_runs = []
    for run in base_runs:
        run = copy.deepcopy(run)
        run["run_name"] += SMOKE_TEST_SUFFIX
        run["config"]["run_name"] = run["run_name"]
        run["config"].update(MODAL_TIMING_SMOKE_OVERRIDES)
        run["expected_minutes"] = float(grid["smoke_test"]["expected_minutes_per_run"])
        run["worst_case_minutes"] = float(grid["smoke_test"]["worst_case_minutes_per_run"])
        run["budget_item"] = grid["smoke_test"]["budget_item"]
        smoke_runs.append(run)
    return smoke_runs


def plan_board_lora_launch(grid: dict, smoke_test: bool, only: str) -> list[dict]:
    """Default (only='') = the grid's default phase (lean); smoke default = smoke_test.runs."""
    runs = expand_board_lora_grid(grid)
    if smoke_test and not only.strip():
        by_name = {r["run_name"]: r for r in runs}
        missing = [name for name in grid["smoke_test"]["runs"] if name not in by_name]
        if missing:
            raise ValueError(f"smoke_test.runs not in the grid: {missing}")
        return make_smoke_test_runs(grid, [by_name[name] for name in grid["smoke_test"]["runs"]])
    patterns = [p.strip() for p in only.split(",") if p.strip()] or [f"{grid['default_phase']}__*"]
    unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(r["run_name"], p) for r in runs)]
    if unmatched:
        raise SystemExit(f"--only pattern(s) matched no run: {unmatched}")
    selected = [r for r in runs if any(fnmatch.fnmatchcase(r["run_name"], p) for p in patterns)]
    return make_smoke_test_runs(grid, selected) if smoke_test else selected


def run_cost_usd(run: dict, worst_case: bool = False) -> float:
    from src.utils.modal_budget_guard import A100_40GB_USD_PER_SECOND, gpu_minutes_to_usd

    if run["gpu"] != BOARD_LORA_GPU:
        raise ValueError(f"grid gpu {run['gpu']!r} differs from the Modal function's gpu {BOARD_LORA_GPU!r}")
    return gpu_minutes_to_usd(run["worst_case_minutes"] if worst_case else run["expected_minutes"], A100_40GB_USD_PER_SECOND)


def container_allocation(runs: list[dict], max_containers: int) -> dict[int, int]:
    """{timeout seconds: containers} for the per-timeout function variants: each variant >= 1, total <= max_containers,
    shared out one at a time to the variant with the most runs per container (that can still use one)."""
    groups: dict[int, int] = {}
    for run in runs:
        groups[timeout_seconds(run)] = groups.get(timeout_seconds(run), 0) + 1
    if len(groups) > max_containers:
        raise SystemExit(f"{len(groups)} different timeouts need at least {len(groups)} containers (cap {max_containers})")
    allocation = {seconds: 1 for seconds in groups}
    while sum(allocation.values()) < max_containers:
        candidates = [seconds for seconds in groups if allocation[seconds] < groups[seconds]]
        if not candidates:
            break
        allocation[max(candidates, key=lambda seconds: (groups[seconds] / allocation[seconds], seconds))] += 1
    return allocation


def estimated_wall_clock(runs: list[dict], max_containers: int, worst_case: bool = False) -> float:
    """Minutes until the last run ends: each timeout group on its own share of the containers."""
    from src.utils.modal_wall_clock import estimated_wall_clock_minutes

    allocation = container_allocation(runs, max_containers)
    return max(estimated_wall_clock_minutes([r for r in runs if timeout_seconds(r) == seconds], containers, worst_case)
               for seconds, containers in allocation.items())


def estimate_summary(runs: list[dict], max_containers: int = DEFAULT_MAX_CONTAINERS) -> dict:
    return {"runs": len(runs), "typical_total_usd": round(sum(run_cost_usd(r) for r in runs), 2),
            "worst_case_total_usd": round(sum(run_cost_usd(r, True) for r in runs), 2),
            "typical_gpu_minutes": round(sum(r["expected_minutes"] for r in runs), 1),
            "worst_case_gpu_minutes": round(sum(r["worst_case_minutes"] for r in runs), 1),
            "typical_wall_clock_minutes": round(estimated_wall_clock(runs, max_containers), 1),
            "worst_case_wall_clock_minutes": round(estimated_wall_clock(runs, max_containers, worst_case=True), 1),
            "max_containers": max_containers, "containers_by_timeout_seconds": container_allocation(runs, max_containers)}


def estimate_lines(runs: list[dict], max_containers: int = DEFAULT_MAX_CONTAINERS) -> list[str]:
    lines = [f"  {r['run_name']:<48} steps={r['config']['num_steps']:<5} typical {r['expected_minutes']:.1f} min "
             f"${run_cost_usd(r):.2f}  worst case (timeout) {r['worst_case_minutes']:.1f} min ${run_cost_usd(r, True):.2f}"
             for r in runs]
    s = estimate_summary(runs, max_containers)
    lines += [f"TYPICAL ESTIMATE:    ${s['typical_total_usd']:.2f}  ({s['typical_gpu_minutes']:.1f} GPU-minutes)",
              f"WORST-CASE ESTIMATE: ${s['worst_case_total_usd']:.2f}  ({s['worst_case_gpu_minutes']:.1f} GPU-minutes; every run to "
              f"its timeout) <- --confirm-estimate-usd and the budget guard use this",
              f"WALL CLOCK (<= {max_containers} containers at once, split by timeout "
              f"{s['containers_by_timeout_seconds']}): about {s['typical_wall_clock_minutes']:.0f} min typical, "
              f"<= {s['worst_case_wall_clock_minutes']:.0f} min worst case"]
    return lines


def dry_estimate(only: str = "", grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False,
                 max_containers: int = DEFAULT_MAX_CONTAINERS) -> dict:
    """Print the launcher's estimate for this selection. No Modal calls, no ledger or launch-record writes."""
    runs = plan_board_lora_launch(load_board_lora_grid(grid), smoke_test, only)
    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTRATION 10 RUNS'} (dry estimate): {len(runs)} run(s), "
          f"only={only or '(default phase)'}")
    for line in estimate_lines(runs, max_containers):
        print(line)
    return estimate_summary(runs, max_containers)


def confirmation_matches_estimate(confirm_estimate_usd: float, total_usd: float) -> bool:
    return total_usd > 0 and round(confirm_estimate_usd * 100) == round(total_usd * 100)


def timeout_seconds(run: dict) -> int:
    return int(math.ceil(run["worst_case_minutes"]) * 60)


@dataclasses.dataclass
class PreparedLaunch:
    runs: list
    budget: object
    budget_item: str
    typical_usd: float
    worst_case_usd: float


def prepare_launch(*, grid: dict, smoke_test: bool, only: str, max_containers: int, provenance: dict,
                   confirm_estimate_usd: float, ledger_path: Path | None = None, out=print) -> PreparedLaunch:
    """Everything before the first Modal call, with injected provenance / ledger (tests). Refuses with SystemExit."""
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, compute_budget_check
    from src.utils.run_provenance import require_clean_tree_unless_smoke_test

    if not 1 <= max_containers <= ACCOUNT_GPU_LIMIT:
        raise SystemExit(f"--max-containers must be 1..{ACCOUNT_GPU_LIMIT} (account-wide GPU limit), got {max_containers}")
    if not smoke_test and grid.get("preregistered") is not True:
        raise SystemExit("Refusing to launch: pre-registration 10 is a DRAFT (`preregistered: false` in the grid). "
                         "Only --smoke-test is allowed until the lead freezes it.")
    runs = plan_board_lora_launch(grid, smoke_test, only)
    if not runs:
        raise SystemExit("No runs selected.")
    budget_items = sorted({r["budget_item"] for r in runs})
    if len(budget_items) != 1:
        raise SystemExit(f"one launch must use one budget item, got {budget_items}")
    summary = estimate_summary(runs, max_containers)
    out(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTRATION 10 RUNS'}: {len(runs)} run(s), only={only or '(default phase)'}")
    for line in estimate_lines(runs, max_containers):
        out(line)
    try:
        budget = compute_budget_check(budget_items[0], summary["worst_case_total_usd"], ledger_path=ledger_path or COMPUTE_LEDGER_PATH)
    except ValueError as error:
        raise SystemExit(f"Refusing to launch (budget guard): {error}") from None
    for line in budget.summary_lines():
        out("  " + line)
    require_clean_tree_unless_smoke_test(provenance, smoke_test)
    if budget.violations:  # hard limits: the item cap and the absolute total (the usable total is a soft warning)
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, summary["worst_case_total_usd"]):
        raise SystemExit(f"Not launching: pass --confirm-estimate-usd {summary['worst_case_total_usd']:.2f} (the WORST-CASE "
                         f"total; typical ${summary['typical_total_usd']:.2f}). Only do this after David has said 'go' for it.")
    return PreparedLaunch(runs, budget, budget_items[0], summary["typical_total_usd"], summary["worst_case_total_usd"])


def spawn_and_collect(runs: list[dict], spawn_for, out=print) -> list[dict]:
    """Spawn every run (`spawn_for(run)` returns a call with .get()), then collect the results in run order;
    an exception becomes a failed result. The container cap is enforced by Modal per variant (container_allocation)."""
    calls = [(run, spawn_for(run)) for run in runs]
    out(f"spawned {len(calls)} run(s)")
    results = []
    for run, call in calls:
        try:
            result = call.get()
        except Exception as error:  # noqa: BLE001 -- reported in the launch record
            result = {"run_name": run["run_name"], "status": "failed", "error": f"{type(error).__name__}: {error}"}
        results.append(result)
        wall = result.get("wall_clock_seconds")
        out(f"  {result['run_name']}: {result['status']}" + (f", {wall / 60:.2f} min" if wall else f" ({result.get('error')})"))
        if wall is not None and wall > 60 * run["worst_case_minutes"]:
            out(f"  WARNING: {run['run_name']} took longer than its worst-case minutes: stop and tell David.")
    return results


# ----------------------------------------------------------------------------------------------- local entrypoint

@app.local_entrypoint()
def main(grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False, only: str = "", confirm_estimate_usd: float = 0.0,
         max_containers: int = DEFAULT_MAX_CONTAINERS) -> None:
    from src.utils.modal_budget_guard import append_pending_launch_row
    from src.utils.run_provenance import collect_run_provenance

    grid_config = load_board_lora_grid(grid)
    provenance = collect_run_provenance()
    prepared = prepare_launch(grid=grid_config, smoke_test=smoke_test, only=only, max_containers=max_containers,
                              provenance=provenance, confirm_estimate_usd=confirm_estimate_usd)
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{SMOKE_TEST_SUFFIX if smoke_test else ''}.json"
    record = {"app": APP_NAME, "smoke_test": smoke_test, "grid": str(grid), "only": only, "gpu": BOARD_LORA_GPU,
              "budget_item": prepared.budget_item, "estimated_worst_case_total_usd": prepared.worst_case_usd,
              "estimated_typical_total_usd": prepared.typical_usd, "confirm_estimate_usd": confirm_estimate_usd,
              "max_containers": max_containers,
              "budget_before_launch": {**dataclasses.asdict(prepared.budget), "violations": prepared.budget.violations},
              "git_commit": provenance["git_commit"], "provenance": provenance,
              "runs": [{"run_name": r["run_name"], "timeout_seconds": timeout_seconds(r), "config": r["config"]} for r in prepared.runs],
              "status": "launching"}
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        prepared.budget_item, what_ran=f"pre-reg 10 {'SMOKE TEST' if smoke_test else 'runs'}: {len(prepared.runs)} run(s), "
                                       f"only={only or '(default phase)'}",
        where_gpu=f"Modal / {BOARD_LORA_GPU}, <= {max_containers} at once", estimated_cost_usd=prepared.worst_case_usd,
        notes=f"est. = worst case (typical ${prepared.typical_usd:.2f}); launch record {record_path.relative_to(REPO_ROOT)}; "
              f"commit {provenance['git_commit'][:7]}")
    print(f"launch record: {record_path}\nledger row appended:\n  {ledger_row}")
    variants = {seconds: run_one_board_lora_condition.with_options(timeout=seconds, max_containers=containers)
                for seconds, containers in container_allocation(prepared.runs, max_containers).items()}
    print(f"containers by timeout (seconds): {container_allocation(prepared.runs, max_containers)}")
    results = spawn_and_collect(prepared.runs, lambda run: variants[timeout_seconds(run)].spawn(run["config"], smoke_test, provenance))
    record.update(status="finished", results=results,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    if smoke_test:
        from modal_apps.run_modular_arithmetic_on_modal import extrapolate_full_run_minutes
        from src.utils.board_lora_run_settings import NUM_STEPS, checkpoint_steps

        record["extrapolated_full_runs"] = {}
        for result in results:
            if result.get("status") == "completed":
                extrapolated = extrapolate_full_run_minutes(result["checkpoint_timing"], result["total_seconds"],
                                                            result["wall_clock_seconds"], NUM_STEPS, len(checkpoint_steps(NUM_STEPS)))
                commits = result.get("volume_commit_seconds") or [0.0]  # counted once in the overhead; add the rest
                extra_checkpoints = len(checkpoint_steps(NUM_STEPS)) - len(result["checkpoint_timing"])
                extrapolated["volume_commit_seconds_per_checkpoint"] = sum(commits) / len(commits)
                extrapolated["minutes"] += extra_checkpoints * extrapolated["volume_commit_seconds_per_checkpoint"] / 60
                record["extrapolated_full_runs"][result["run_name"]] = extrapolated
                print(f"  {result['run_name']}: {extrapolated['seconds_per_step']:.3f} s/step, "
                      f"{extrapolated['seconds_per_checkpoint']:.1f} s/checkpoint + "
                      f"{extrapolated['volume_commit_seconds_per_checkpoint']:.1f} s volume commit -> a full run ({NUM_STEPS} steps, "
                      f"{len(checkpoint_steps(NUM_STEPS))} checkpoints) needs about {extrapolated['minutes']:.1f} min. "
                      f"Update MEASURED_TIMING (src/utils/board_lora_run_settings.py) before the main launch if it differs.")
    record_path.write_text(json.dumps(record, indent=2))
