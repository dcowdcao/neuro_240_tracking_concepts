"""Run the seam exposure board experiment (configs/board_seam_exposure_8x8.yaml; will become pre-registration 15) on
Modal A100s: one container per (topology, seam share, hold-out level, seed), each running
scripts/run_board_walk_experiment.py on CUDA. NOTHING IS LAUNCHED WITHOUT DAVID'S "GO"; the lead launches.

Follows modal_apps/run_board_distance_supervision_on_modal.py (pre-registration 14) and
modal_apps/run_board_campaign_on_modal.py (pre-registration 07): same container (A100, 2 cores, 8 GiB), same 22-minute
per-run timeout, <= 8 containers at once, the same refusals and launch records.

Modes (one launch = one mode):
  (default)      the campaign: the 51 runs of the config's seam_exposure.cells x seeds 0, 1, 2 (--only selects some,
                 e.g. the single timing run that is launched first: mobius__seam_biased_w8__heldout4__seed0).
  --smoke-test   the run script's tiny smoke run of one seam-biased twisted cell and one uniform low-hold-out cell on
                 CUDA (`smoke` item).
No metric values are ever printed (timing, status and paths only).

--spawn-only (use it together with `modal run --detach` for the campaign): every run is spawned and the local
entrypoint returns at once, so the runs keep going if the laptop sleeps or loses the network. Without it the local
entrypoint waits for the results, and a LOCAL exception there (e.g. a DNS failure after sleep) makes Modal stop even a
detached app (COMPUTE_LEDGER.md, 2026-11-30). Completion of a spawned run = run_summary.json in its Volume directory;
a run whose run_summary.json exists is skipped on relaunch.

Refusals before anything is sent to Modal: a non-smoke launch of a config with `preregistered: false`; a non-smoke
launch from a dirty tracked tree; a launch the budget guard (src/utils/modal_budget_guard.py) says would exceed the
`board_seam_exposure` hard cap or the absolute total; --max-containers outside 1..10 (account-wide cap of 10 GPUs, all
apps together); --confirm-estimate-usd different from the printed WORST-CASE total (every run to its timeout).

  .venv/bin/python -c "from modal_apps.run_board_seam_exposure_on_modal import dry_estimate; dry_estimate()"
  .venv/bin/python -c "from modal_apps.run_board_seam_exposure_on_modal import dry_estimate; dry_estimate(smoke_test=True)"
  .venv/bin/python -c "from modal_apps.run_board_seam_exposure_on_modal import dry_estimate; dry_estimate(only='mobius__seam_biased_w8__heldout4__seed0')"
  .venv/bin/modal run modal_apps/run_board_seam_exposure_on_modal.py --smoke-test --confirm-estimate-usd <worst case>
  .venv/bin/modal run --detach modal_apps/run_board_seam_exposure_on_modal.py --only mobius__seam_biased_w8__heldout4__seed0 --spawn-only --confirm-estimate-usd <worst case>
  .venv/bin/modal run --detach modal_apps/run_board_seam_exposure_on_modal.py --spawn-only --confirm-estimate-usd <worst case>
  .venv/bin/python scripts/download_board_seam_exposure_from_modal_volume.py

Volume `neuro240-results`:
  campaign    board_runs/board_seam_exposure_8x8/<topology>__<seam share>__heldout<k>__seed<s>/  (controls: ...__control__seed<s>/)
  smoke test  board_runs/smoke_tests/board_seam_exposure_8x8_SMOKE_TEST/<run name>/
Every run directory gets the run script's full output: weights, evaluation record and square-token / current-location
representations at EVERY checkpoint. The Volume is committed after every checkpoint's weights + evaluation and after
every checkpoint's geometry record. At launch a pending ledger row is appended to COMPUTE_LEDGER.md and a launch record
is written to results/board_seam_exposure_launch_records/<timestamp>.json.

Only `modal` and the standard library are imported at module level (Modal imports this file in the image-build
container, where `src` is not available).
"""

from __future__ import annotations

import dataclasses
import datetime
import fnmatch
import json
import math
import re
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "neuro240-board-seam-exposure"
BOARD_GPU = "A100"  # Modal's "A100" = A100 40 GB (the price in src/utils/modal_budget_guard.py)
CONTAINER_CPU_CORES = 2.0  # as the pre-registration 07 campaign
CONTAINER_MEMORY_GIB = 8
ACCOUNT_GPU_CAP = 10  # Modal account-wide limit on GPUs running at once (COMPUTE_LEDGER.md header)
DEFAULT_MAX_CONTAINERS = 8  # leaves 2 GPUs for other sessions
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
CONTAINER_REPO_ROOT = "/root"  # src/, scripts/ and configs/ are mounted here
CONFIG_PATH = "configs/board_seam_exposure_8x8.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "board_seam_exposure_launch_records"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
# Pinned in requirements.txt but not needed by the board code in the container (ripser IS needed: homology).
EXCLUDED_FROM_CONTAINER = {"modal", "pytest", "matplotlib", "seaborn", "sae-lens", "umap-learn", "imageio-ffmpeg", "peft"}
# (topology, seam share, hold-out level, seed): one seam-biased twisted cell (klein_bottle level 4 also exercises the
# extension of the held-out set) and one uniform low-hold-out cell (level 0: no left-right seam edge is held out).
SMOKE_TEST_CONDITIONS = (("klein_bottle", "seam_biased_w8", 4, 0), ("mobius", "uniform", 0, 0))
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
BUDGET_ITEM = "board_seam_exposure"

# Per-run minutes. Worst case = the container timeout, which is what --confirm-estimate-usd and the budget guard use.
# Typical: the pre-registration 07 runs (same walks, model and checkpoints) took 5.2-9.3 min each (mean 6.3) on these
# containers and the 54 pre-registration 14 runs averaged 457 s (7.6 min, with their extra queries on top). A seam
# exposure run is a 07 run plus one more 2,000-walk validation set and one more pass over the test walks per
# checkpoint; the typical figure used is the pre-registration 14 mean (457 s). The timeout is the pre-registration 07
# campaign's. 51 runs: about $14.61 typical, $42.21 worst case (cap $43).
MODES = ("campaign", "smoke")
MODE_SETTINGS = {
    "campaign": {"budget_item": BUDGET_ITEM, "typical_minutes": 457 / 60, "timeout_minutes": 22.0, "results_root": "board_runs"},
    "smoke": {"budget_item": "smoke", "typical_minutes": 3.0, "timeout_minutes": 5.0, "results_root": "board_runs/smoke_tests"},
}


# ----------------------------------------------------------------------------------------- image + volume

def pinned_requirements_for_board_container(requirements_path: Path = REQUIREMENTS_PATH) -> list[str]:
    """Exact pins from requirements.txt minus EXCLUDED_FROM_CONTAINER; [] inside a container (image already built)."""
    if not requirements_path.exists():
        return []
    pins = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if requirement and re.split(r"[=<>!~\[ ]", requirement, maxsplit=1)[0].lower() not in EXCLUDED_FROM_CONTAINER:
            pins.append(requirement)
    return pins


board_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*pinned_requirements_for_board_container())  # torch from PyPI on Linux = CUDA build; ripser has a wheel
    .add_local_python_source("src", "scripts")  # mounted at container start, under /root
    .add_local_dir(REPO_ROOT / "configs", remote_path=f"{CONTAINER_REPO_ROOT}/configs")
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=board_image)


# ----------------------------------------------------------------------------------------- remote function

def _run_board_seam_exposure_model_in_container(job: dict, provenance: dict) -> dict:
    import os

    import torch

    started = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in the container")
    if CONTAINER_REPO_ROOT not in sys.path:
        sys.path.insert(0, CONTAINER_REPO_ROOT)
    run_directory = Path(RESULTS_MOUNT) / job["run_directory_on_volume"]
    result = {"run_name": job["run_name"], "mode": job["mode"], "output_dir_on_volume": job["run_directory_on_volume"],
              "gpu_name": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
              "torch_cuda_version": torch.version.cuda, "modal_task_id": os.environ.get("MODAL_TASK_ID")}
    if job["mode"] != "smoke" and (run_directory / "run_summary.json").exists():
        return {**result, "status": "skipped_already_complete", "wall_clock_seconds": time.time() - started}

    from scripts.run_board_walk_experiment import main as run_board_walk_experiment

    git_state = {"git_commit": provenance["git_commit"], "git_dirty": provenance["git_tree_dirty"],
                 "git_status_porcelain": [f" M {path}" for path in provenance.get("git_dirty_paths", [])]
                 + [f"?? {path}" for path in provenance.get("git_untracked_paths", [])]}
    argv = list(job["argv"]) + ["--recorded-git-state", json.dumps(git_state)]
    training_started = time.time()
    try:
        summary = run_board_walk_experiment(argv, on_checkpoint=lambda _step: results_volume.commit())
    finally:
        results_volume.commit()  # partial outputs too
    result.update(status="completed", run_seconds=time.time() - training_started,
                  training_runtime_seconds=summary["training_runtime_seconds"],
                  geometry_runtime_seconds=summary["geometry_runtime_seconds"])
    return {**result, "wall_clock_seconds": time.time() - started}


@app.function(gpu=BOARD_GPU, cpu=CONTAINER_CPU_CORES, memory=CONTAINER_MEMORY_GIB * 1024,
              volumes={RESULTS_MOUNT: results_volume}, retries=0, max_containers=DEFAULT_MAX_CONTAINERS,
              timeout=int(MODE_SETTINGS["smoke"]["timeout_minutes"] * 60))
def run_one_board_seam_exposure_model(job: dict, provenance: dict) -> dict:
    """One (topology, seam share, hold-out level, seed). The launcher sets the mode's timeout and the container cap with .with_options."""
    return _run_board_seam_exposure_model_in_container(job, provenance)


# ----------------------------------------------------------------------------------------- plan (pure)

def load_campaign_config(path: str | Path = CONFIG_PATH) -> dict:
    import yaml

    path = Path(path)
    return yaml.safe_load((path if path.is_absolute() else REPO_ROOT / path).read_text())


def container_usd_per_second() -> float:
    from src.utils.modal_budget_guard import (
        A100_40GB_USD_PER_SECOND, CPU_USD_PER_PHYSICAL_CORE_SECOND, MEMORY_USD_PER_GIB_SECOND,
    )

    return (A100_40GB_USD_PER_SECOND + CONTAINER_CPU_CORES * CPU_USD_PER_PHYSICAL_CORE_SECOND
            + CONTAINER_MEMORY_GIB * MEMORY_USD_PER_GIB_SECOND)


def mode_for(smoke_test: bool = False) -> str:
    """--smoke-test or the campaign (default) -> the mode name."""
    return "smoke" if smoke_test else "campaign"


def plan_board_seam_exposure_jobs(mode: str, config: dict, only: str = "") -> list[dict]:
    """One job per (topology, seam share, hold-out level, seed): run_name, argv for scripts/run_board_walk_experiment.py
    (CUDA), the run directory on the Volume, budget item and minutes. `only` = comma-separated fnmatch patterns on
    run_name (campaign only)."""
    from src.utils.board_seam_exposure_run_grid import list_seam_exposure_runs, seam_exposure_run_name

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    settings = MODE_SETTINGS[mode]
    if mode == "smoke":
        runs = [{"topology": topology, "seam_share": seam_share, "hold_out_level": level, "seed": seed,
                 "run_name": seam_exposure_run_name(topology, seam_share, level, seed)}
                for topology, seam_share, level, seed in SMOKE_TEST_CONDITIONS]
    else:
        runs = list_seam_exposure_runs(config)
    experiment_name = config["experiment_name"] + (SMOKE_TEST_SUFFIX if mode == "smoke" else "")
    jobs = []
    for run in runs:
        argv = ["--config", f"{CONTAINER_REPO_ROOT}/{CONFIG_PATH}", "--topology", run["topology"],
                "--seam-share", run["seam_share"], "--hold-out-level", str(run["hold_out_level"]),
                "--seed", str(run["seed"]), "--device", "cuda",
                "--results-root", f"{RESULTS_MOUNT}/{settings['results_root']}"]
        argv += ["--smoke-test"] if mode == "smoke" else []
        jobs.append({"mode": mode, **run, "argv": argv,
                     "run_directory_on_volume": f"{settings['results_root']}/{experiment_name}/{run['run_name']}",
                     "budget_item": settings["budget_item"], "typical_minutes": settings["typical_minutes"],
                     "worst_case_minutes": settings["timeout_minutes"]})
    patterns = [pattern.strip() for pattern in only.split(",") if pattern.strip()]
    if patterns:
        if mode == "smoke":
            raise SystemExit("--only selects campaign runs only")
        unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(job["run_name"], p) for job in jobs)]
        if unmatched:
            raise SystemExit(f"--only pattern(s) matched no run: {unmatched}")
        jobs = [job for job in jobs if any(fnmatch.fnmatchcase(job["run_name"], p) for p in patterns)]
    return jobs


def estimate_summary(jobs: list[dict], max_containers: int = DEFAULT_MAX_CONTAINERS) -> dict:
    """Cost (typical; worst case = every run to its timeout) and wall clock in waves of max_containers runs."""
    usd_per_second = container_usd_per_second()
    waves = math.ceil(len(jobs) / max_containers) if jobs else 0
    return {
        "runs": len(jobs),
        "usd_per_container_second": usd_per_second,
        "typical_container_minutes": sum(job["typical_minutes"] for job in jobs),
        "worst_case_container_minutes": sum(job["worst_case_minutes"] for job in jobs),
        "typical_total_usd": round(sum(job["typical_minutes"] for job in jobs) * 60 * usd_per_second, 2),
        "worst_case_total_usd": round(sum(job["worst_case_minutes"] for job in jobs) * 60 * usd_per_second, 2),
        "max_containers": max_containers,
        "waves": waves,
        "typical_wall_clock_minutes": waves * max((job["typical_minutes"] for job in jobs), default=0.0),
        "worst_case_wall_clock_minutes": waves * max((job["worst_case_minutes"] for job in jobs), default=0.0),
    }


def estimate_lines(jobs: list[dict], max_containers: int = DEFAULT_MAX_CONTAINERS) -> list[str]:
    summary = estimate_summary(jobs, max_containers)
    lines = [f"  {job['run_name']:<46} -> {job['run_directory_on_volume']}  typical {job['typical_minutes']:.1f} min, "
             f"worst case (timeout) {job['worst_case_minutes']:.1f} min" for job in jobs]
    lines += [
        f"price: ${summary['usd_per_container_second']:.8f}/s per container ({BOARD_GPU} + {CONTAINER_CPU_CORES:g} cores + "
        f"{CONTAINER_MEMORY_GIB} GiB)",
        f"TYPICAL ESTIMATE:    ${summary['typical_total_usd']:.2f}  ({summary['typical_container_minutes']:.1f} container-minutes)",
        f"WORST-CASE ESTIMATE: ${summary['worst_case_total_usd']:.2f}  ({summary['worst_case_container_minutes']:.1f} "
        f"container-minutes; every run to its timeout) <- --confirm-estimate-usd and the budget guard use this",
        f"WALL CLOCK: {summary['runs']} run(s) in {summary['waves']} wave(s) of <= {max_containers} containers: about "
        f"{summary['typical_wall_clock_minutes']:.0f} min typical, <= {summary['worst_case_wall_clock_minutes']:.0f} min worst case",
    ]
    return lines


def dry_estimate(smoke_test: bool = False, only: str = "", max_containers: int = DEFAULT_MAX_CONTAINERS) -> dict:
    """Print the launcher's estimate. No Modal calls, no ledger or launch-record writes."""
    mode = mode_for(smoke_test)
    jobs = plan_board_seam_exposure_jobs(mode, load_campaign_config(), only)
    print(f"BOARD SEAM EXPOSURE {mode.upper()} (dry estimate): {len(jobs)} run(s)")
    for line in estimate_lines(jobs, max_containers):
        print(line)
    return estimate_summary(jobs, max_containers)


def confirmation_matches_estimate(confirm_estimate_usd: float, total_usd: float) -> bool:
    return total_usd > 0 and round(confirm_estimate_usd * 100) == round(total_usd * 100)


@dataclasses.dataclass
class PreparedLaunch:
    mode: str
    jobs: list
    estimate: dict
    budget: object  # BudgetCheck


def prepare_launch(*, mode: str, config: dict, only: str, max_containers: int, provenance: dict,
                   confirm_estimate_usd: float, ledger_path: Path | None = None, out=print) -> PreparedLaunch:
    """Everything before the first Modal call, with injected provenance / ledger (tests). Prints the estimate, then
    refuses (SystemExit) on any of the module docstring's refusals."""
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, compute_budget_check
    from src.utils.run_provenance import require_clean_tree_unless_smoke_test

    if not 1 <= max_containers <= ACCOUNT_GPU_CAP:
        raise SystemExit(f"--max-containers must be in 1..{ACCOUNT_GPU_CAP} (account-wide GPU cap), got {max_containers}")
    smoke = mode == "smoke"
    jobs = plan_board_seam_exposure_jobs(mode, config, only)
    estimate = estimate_summary(jobs, max_containers)
    out(f"BOARD SEAM EXPOSURE {mode.upper()}: {len(jobs)} run(s) from {CONFIG_PATH}")
    for line in estimate_lines(jobs, max_containers):
        out(line)
    try:
        budget = compute_budget_check(MODE_SETTINGS[mode]["budget_item"], estimate["worst_case_total_usd"],
                                      ledger_path=ledger_path or COMPUTE_LEDGER_PATH)
    except ValueError as error:  # e.g. the budget item is not in the ledger's allocation table
        raise SystemExit(f"Refusing to launch (budget guard): {error}") from None
    for line in budget.summary_lines():
        out("  " + line)
    if not smoke and config.get("preregistered") is not True:
        raise SystemExit(f"Refusing to launch: {CONFIG_PATH} has preregistered: false (only --smoke-test is allowed)")
    require_clean_tree_unless_smoke_test(provenance, smoke)
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, estimate["worst_case_total_usd"]):
        raise SystemExit(f"Not launching: pass --confirm-estimate-usd {estimate['worst_case_total_usd']:.2f} (the WORST-CASE "
                         f"total; typical ${estimate['typical_total_usd']:.2f}). Only do this after David has said 'go'.")
    return PreparedLaunch(mode, jobs, estimate, budget)


def launch_record_suffix(mode: str) -> str:
    return {"campaign": "", "smoke": SMOKE_TEST_SUFFIX}[mode]


def print_result_line(result: dict, job: dict, out=print) -> None:
    """Timing and status only: no metric values."""
    wall = result.get("wall_clock_seconds")
    out(f"  {result['run_name']}: {result['status']}"
        + (f", {wall / 60:.2f} min wall clock" if wall is not None else f" ({result.get('error')})"))
    if wall is not None and wall > 60 * job["worst_case_minutes"]:
        out(f"  WARNING: {job['run_name']} took longer than its worst-case minutes: stop and tell David.")


# ----------------------------------------------------------------------------------------- local entrypoint

@app.local_entrypoint()
def main(smoke_test: bool = False, only: str = "", max_containers: int = DEFAULT_MAX_CONTAINERS,
         confirm_estimate_usd: float = 0.0, spawn_only: bool = False) -> None:
    from src.utils.modal_budget_guard import append_pending_launch_row
    from src.utils.run_provenance import collect_run_provenance

    mode = mode_for(smoke_test)
    provenance = collect_run_provenance()
    prepared = prepare_launch(mode=mode, config=load_campaign_config(), only=only, max_containers=max_containers,
                              provenance=provenance, confirm_estimate_usd=confirm_estimate_usd)
    estimate = prepared.estimate
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{launch_record_suffix(mode)}.json"
    record = {"app": APP_NAME, "mode": mode, "config": CONFIG_PATH, "only": only, "gpu": BOARD_GPU,
              "container": {"cpu_cores": CONTAINER_CPU_CORES, "memory_gib": CONTAINER_MEMORY_GIB},
              "max_containers": max_containers, "budget_item": MODE_SETTINGS[mode]["budget_item"], "estimate": estimate,
              "confirm_estimate_usd": confirm_estimate_usd, "spawn_only": spawn_only,
              "budget_before_launch": {**dataclasses.asdict(prepared.budget), "violations": prepared.budget.violations},
              "git_commit": provenance["git_commit"], "provenance": provenance, "results_volume": RESULTS_VOLUME_NAME,
              "jobs": prepared.jobs, "status": "launching"}
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        MODE_SETTINGS[mode]["budget_item"],
        what_ran=f"board seam exposure (pre-reg 15) {mode}: {len(prepared.jobs)} run(s), only={only or '(default)'}"
                 + (" (--spawn-only)" if spawn_only else ""),
        where_gpu=f"Modal / {BOARD_GPU} ({CONTAINER_CPU_CORES:g} cores, {CONTAINER_MEMORY_GIB} GiB), <= {max_containers} at once",
        estimated_cost_usd=estimate["worst_case_total_usd"],
        notes=f"est. = worst case (typical ${estimate['typical_total_usd']:.2f}); launch record "
              f"{record_path.relative_to(REPO_ROOT)}; commit {provenance['git_commit'][:7]}")
    print(f"launch record: {record_path}\nledger row appended (fill in the dashboard cost later):\n  {ledger_row}")

    remote = run_one_board_seam_exposure_model.with_options(timeout=int(MODE_SETTINGS[mode]["timeout_minutes"] * 60),
                                                            max_containers=max_containers)
    if spawn_only:  # fire-and-forget: the runs keep going if this laptop sleeps or loses the network (2026-11-30)
        calls = {job["run_name"]: remote.spawn(job, provenance).object_id for job in prepared.jobs}
        record.update(status="spawned", function_call_ids=calls,
                      spawned_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        record_path.write_text(json.dumps(record, indent=2))
        print(f"spawned {len(calls)} run(s) (detached; completion = run_summary.json in each run's Volume directory); "
              f"launch record: {record_path}")
        for name, call_id in calls.items():
            print(f"  {name}: {call_id}")
        return
    launch_started, results = time.time(), []
    for job, result in zip(prepared.jobs, remote.starmap([(job, provenance) for job in prepared.jobs], return_exceptions=True)):
        if isinstance(result, BaseException):
            result = {"run_name": job["run_name"], "status": "failed", "error": f"{type(result).__name__}: {result}"}
        results.append(result)
        print_result_line(result, job)
    record.update(status="finished", results=results, launch_wall_clock_seconds=time.time() - launch_started,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    record_path.write_text(json.dumps(record, indent=2))
    print(f"done; launch record updated: {record_path}")
