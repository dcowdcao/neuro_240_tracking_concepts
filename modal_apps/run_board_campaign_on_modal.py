"""Run the pre-registration 07 board map-forcing campaign (docs/preregistration/07_board_map_forcing.md) on Modal
A100s: one container per (topology, seed), each running scripts/run_board_walk_experiment.py with
configs/board_map_forcing_8x8.yaml on CUDA. NOTHING IS LAUNCHED WITHOUT DAVID'S "GO"; the lead launches.

Modes (one launch = one mode):
  --validity-check  pre-registration 07 decision at freeze 3: full 20,000-step runs of mobius and klein_bottle at
                    seed 100 (not an experiment seed), BEHAVIOUR ONLY (--skip-geometry: no representations, no
                    geometry computed). Prints, per run: seen-move validation accuracy (validity = >= 0.90), held-out
                    final-move and mid-path accuracy (seam / non-seam), the per-run minutes, and a CPU-vs-CUDA
                    equivalence check of the untrained architecture (pre-registration 02's tolerances). These are the
                    ONLY metric values this launcher ever prints. If either board fails validity, the lead stops and
                    asks David before the campaign.
  (default)         the campaign: 5 topologies x seeds 0, 1, 2 = 15 runs. Refused unless the latest validity-check
                    launch record shows both boards valid and CUDA == CPU (or --override-validity-gate, recorded,
                    only after David has decided). No metric values are printed (timing and paths only).
  --smoke-test      the run script's tiny smoke run (torus, seed 0) on CUDA: a pipeline check on the `smoke` item.

Refusals before anything is sent to Modal: a non-smoke launch of a config with `preregistered: false`; a non-smoke
launch from a dirty tracked tree; a launch the budget guard (src/utils/modal_budget_guard.py) says would exceed the
`board` hard cap ($15) or the non-reserve total; --max-containers outside 1..10 (account-wide cap of 10 GPUs, all apps
together); --confirm-estimate-usd different from the printed WORST-CASE total (every run to its timeout).

  .venv/bin/python -c "from modal_apps.run_board_campaign_on_modal import dry_estimate; dry_estimate()"
  .venv/bin/python -c "from modal_apps.run_board_campaign_on_modal import dry_estimate; dry_estimate('validity_check')"
  .venv/bin/modal run modal_apps/run_board_campaign_on_modal.py --validity-check                        # estimate only
  .venv/bin/modal run modal_apps/run_board_campaign_on_modal.py --validity-check --confirm-estimate-usd <worst case>
  .venv/bin/modal run modal_apps/run_board_campaign_on_modal.py --confirm-estimate-usd <worst case>     # the campaign
  .venv/bin/python scripts/download_board_campaign_from_modal_volume.py                                 # then summarize

Volume `neuro240-results`:
  campaign        board_runs/board_map_forcing_8x8/<topology>_seed<k>/
  validity check  board_runs/validity_check/board_map_forcing_8x8/<topology>_seed100/
  smoke test      board_runs/smoke_tests/board_map_forcing_8x8_SMOKE_TEST/<topology>_seed0/
Every run directory gets the run script's full output: weights, evaluation record and (campaign) square-token and
current-location representations at EVERY checkpoint. The Volume is committed after every checkpoint's weights +
evaluation and after every checkpoint's geometry record. At launch a pending ledger row is appended to
COMPUTE_LEDGER.md and a launch record is written to results/board_map_forcing_launch_records/<timestamp>.json.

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

APP_NAME = "neuro240-board-map-forcing"
BOARD_GPU = "A100"  # Modal's "A100" = A100 40 GB (the price in src/utils/modal_budget_guard.py)
CONTAINER_CPU_CORES = 2.0  # reserved, so the Python training loop and the CPU geometry are not starved
CONTAINER_MEMORY_GIB = 8
ACCOUNT_GPU_CAP = 10  # Modal account-wide limit on GPUs running at once (COMPUTE_LEDGER.md header)
DEFAULT_MAX_CONTAINERS = 8  # 15 campaign runs -> two waves, leaving 2 GPUs for other sessions
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
CONTAINER_REPO_ROOT = "/root"  # src/, scripts/ and configs/ are mounted here
CONFIG_PATH = "configs/board_map_forcing_8x8.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "board_map_forcing_launch_records"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
# Pinned in requirements.txt but not needed by the board code in the container (ripser IS needed: homology).
EXCLUDED_FROM_CONTAINER = {"modal", "pytest", "matplotlib", "seaborn", "sae-lens", "umap-learn", "imageio-ffmpeg", "peft"}
VALIDITY_CHECK_TOPOLOGIES = ("mobius", "klein_bottle")
VALIDITY_CHECK_SEED = 100
SMOKE_TEST_TOPOLOGY_AND_SEED = ("torus", 0)
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
BEHAVIOURAL_VALIDITY_THRESHOLD = 0.90  # pre-registration 07 section 4.6 (from pre-registration 02)

# Per-run minutes. Worst case = the container timeout, which is what --confirm-estimate-usd and the budget guard use.
# Typical values are a guess before the validity check (the laptop's MPS run took ~19-23 min; an A100 is expected
# to be faster); the validity check measures them. If its runs take longer than CAMPAIGN timeout_minutes, the
# launcher warns, and the campaign timeout (and so the worst case) must be raised in a commit before the campaign.
MODES = ("campaign", "validity_check", "smoke")
MODE_SETTINGS = {
    "campaign": {"budget_item": "board", "typical_minutes": 12.0, "timeout_minutes": 22.0, "results_root": "board_runs"},
    "validity_check": {"budget_item": "board", "typical_minutes": 12.0, "timeout_minutes": 25.0,
                       "results_root": "board_runs/validity_check"},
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

def validity_check_behaviour(final_evaluation_record: dict, threshold: float = BEHAVIOURAL_VALIDITY_THRESHOLD) -> dict:
    """The behaviour numbers the validity check reports (final checkpoint): nothing geometric."""
    keys = ("validation_destination_accuracy", "held_out_edge_accuracy", "held_out_seam_edge_accuracy",
            "held_out_non_seam_edge_accuracy", "held_out_mid_path_edge_accuracy", "held_out_mid_path_seam_edge_accuracy",
            "held_out_mid_path_non_seam_edge_accuracy")
    behaviour = {key: final_evaluation_record.get(key) for key in keys}
    behaviour["step"] = final_evaluation_record["step"]
    behaviour["valid"] = bool(final_evaluation_record["validation_destination_accuracy"] >= threshold)
    behaviour["validity_threshold"] = threshold
    return behaviour


def _run_board_model_in_container(job: dict, provenance: dict) -> dict:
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

    if job["mode"] == "validity_check":  # untrained architecture only: CPU vs this CUDA device
        import yaml

        from src.training.board_walk_device_equivalence import compare_board_walk_model_across_devices

        config = yaml.safe_load((Path(CONTAINER_REPO_ROOT) / CONFIG_PATH).read_text())
        result["cuda_cpu_equivalence"] = compare_board_walk_model_across_devices(
            "cuda", config["model"], config["data"]["sequence_format"], float(config["data"]["observation_probability"]))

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
    if job["mode"] == "validity_check":
        records = [json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines() if line.strip()]
        result["behaviour"] = validity_check_behaviour(max(records, key=lambda record: record["step"]))
    return {**result, "wall_clock_seconds": time.time() - started}


@app.function(gpu=BOARD_GPU, cpu=CONTAINER_CPU_CORES, memory=CONTAINER_MEMORY_GIB * 1024,
              volumes={RESULTS_MOUNT: results_volume}, retries=0, max_containers=DEFAULT_MAX_CONTAINERS,
              timeout=int(MODE_SETTINGS["smoke"]["timeout_minutes"] * 60))
def run_one_board_model(job: dict, provenance: dict) -> dict:
    """One (topology, seed). The launcher sets the mode's timeout and the container cap with .with_options."""
    return _run_board_model_in_container(job, provenance)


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


def plan_board_jobs(mode: str, config: dict, only: str = "") -> list[dict]:
    """One job per (topology, seed): run_name, argv for scripts/run_board_walk_experiment.py (CUDA), the run directory
    on the Volume, budget item and minutes. `only` = comma-separated fnmatch patterns on run_name (campaign only)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    settings = MODE_SETTINGS[mode]
    if mode == "campaign":
        pairs = [(topology, int(seed)) for seed in config["data"]["seeds"] for topology in config["data"]["topologies"]]
    elif mode == "validity_check":
        pairs = [(topology, VALIDITY_CHECK_SEED) for topology in VALIDITY_CHECK_TOPOLOGIES]
    else:
        pairs = [SMOKE_TEST_TOPOLOGY_AND_SEED]
    experiment_name = config["experiment_name"] + (SMOKE_TEST_SUFFIX if mode == "smoke" else "")
    jobs = []
    for topology, seed in pairs:
        run_name = f"{topology}_seed{seed}"
        argv = ["--config", f"{CONTAINER_REPO_ROOT}/{CONFIG_PATH}", "--topology", topology, "--seed", str(seed),
                "--device", "cuda", "--results-root", f"{RESULTS_MOUNT}/{settings['results_root']}"]
        argv += ["--skip-geometry"] if mode == "validity_check" else []
        argv += ["--smoke-test"] if mode == "smoke" else []
        jobs.append({"mode": mode, "run_name": run_name, "topology": topology, "seed": seed, "argv": argv,
                     "run_directory_on_volume": f"{settings['results_root']}/{experiment_name}/{run_name}",
                     "budget_item": settings["budget_item"], "typical_minutes": settings["typical_minutes"],
                     "worst_case_minutes": settings["timeout_minutes"]})
    patterns = [pattern.strip() for pattern in only.split(",") if pattern.strip()]
    if patterns:
        if mode != "campaign":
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
    lines = [f"  {job['run_name']:<20} -> {job['run_directory_on_volume']}  typical {job['typical_minutes']:.1f} min, "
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


def dry_estimate(mode: str = "campaign", only: str = "", max_containers: int = DEFAULT_MAX_CONTAINERS) -> dict:
    """Print the launcher's estimate. No Modal calls, no ledger or launch-record writes."""
    jobs = plan_board_jobs(mode, load_campaign_config(), only)
    print(f"BOARD MAP-FORCING {mode.upper()} (dry estimate): {len(jobs)} run(s)")
    for line in estimate_lines(jobs, max_containers):
        print(line)
    return estimate_summary(jobs, max_containers)


def confirmation_matches_estimate(confirm_estimate_usd: float, total_usd: float) -> bool:
    return total_usd > 0 and round(confirm_estimate_usd * 100) == round(total_usd * 100)


def latest_validity_check_outcome(launch_records_dir: Path = LAUNCH_RECORDS_DIR) -> dict | None:
    """The latest FINISHED validity-check launch record's outcome: passed iff every validity-check board completed,
    is valid and CUDA matched CPU. None if there is no finished validity-check record."""
    records = []
    for path in sorted(Path(launch_records_dir).glob("*_VALIDITY_CHECK.json")):
        record = json.loads(path.read_text())
        if record.get("status") == "finished":
            records.append((path, record))
    if not records:
        return None
    path, record = records[-1]
    by_run = {result.get("run_name"): result for result in record.get("results", [])}
    problems = []
    for topology in VALIDITY_CHECK_TOPOLOGIES:
        result = by_run.get(f"{topology}_seed{VALIDITY_CHECK_SEED}")
        if result is None or result.get("status") != "completed":
            problems.append(f"{topology}: not completed")
            continue
        if not result.get("behaviour", {}).get("valid"):
            problems.append(f"{topology}: seen-move accuracy below {BEHAVIOURAL_VALIDITY_THRESHOLD}")
        if not result.get("cuda_cpu_equivalence", {}).get("matches"):
            problems.append(f"{topology}: CUDA differs from CPU beyond tolerance")
    return {"record": str(path), "passed": not problems, "problems": problems}


@dataclasses.dataclass
class PreparedLaunch:
    mode: str
    jobs: list
    estimate: dict
    budget: object  # BudgetCheck
    validity_gate: dict | None


def prepare_launch(*, mode: str, config: dict, only: str, max_containers: int, provenance: dict,
                   confirm_estimate_usd: float, override_validity_gate: bool = False, ledger_path: Path | None = None,
                   launch_records_dir: Path = LAUNCH_RECORDS_DIR, out=print) -> PreparedLaunch:
    """Everything before the first Modal call, with injected provenance / ledger / records (tests). Prints the
    estimate, then refuses (SystemExit) on any of the module docstring's refusals."""
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, compute_budget_check
    from src.utils.run_provenance import require_clean_tree_unless_smoke_test

    if not 1 <= max_containers <= ACCOUNT_GPU_CAP:
        raise SystemExit(f"--max-containers must be in 1..{ACCOUNT_GPU_CAP} (account-wide GPU cap), got {max_containers}")
    smoke = mode == "smoke"
    jobs = plan_board_jobs(mode, config, only)
    estimate = estimate_summary(jobs, max_containers)
    out(f"BOARD MAP-FORCING {mode.upper()}: {len(jobs)} run(s) from {CONFIG_PATH}")
    for line in estimate_lines(jobs, max_containers):
        out(line)
    budget = compute_budget_check(MODE_SETTINGS[mode]["budget_item"], estimate["worst_case_total_usd"],
                                  ledger_path=ledger_path or COMPUTE_LEDGER_PATH)
    for line in budget.summary_lines():
        out("  " + line)
    if not smoke and config.get("preregistered") is not True:
        raise SystemExit(f"Refusing to launch: {CONFIG_PATH} has preregistered: false (only --smoke-test is allowed)")
    require_clean_tree_unless_smoke_test(provenance, smoke)
    validity_gate = None
    if mode == "campaign":
        validity_gate = latest_validity_check_outcome(launch_records_dir)
        if validity_gate is None or not validity_gate["passed"]:
            reason = "no finished validity check" if validity_gate is None else "; ".join(validity_gate["problems"])
            if not override_validity_gate:
                raise SystemExit(f"Refusing to launch the campaign: validity check not passed ({reason}). Pre-registration "
                                 "07: the lead stops and asks David; only on his decision pass --override-validity-gate.")
            out(f"WARNING: validity check not passed ({reason}); --override-validity-gate given (recorded)")
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, estimate["worst_case_total_usd"]):
        raise SystemExit(f"Not launching: pass --confirm-estimate-usd {estimate['worst_case_total_usd']:.2f} (the WORST-CASE "
                         f"total; typical ${estimate['typical_total_usd']:.2f}). Only do this after David has said 'go'.")
    return PreparedLaunch(mode, jobs, estimate, budget, validity_gate)


def launch_record_suffix(mode: str) -> str:
    return {"campaign": "", "validity_check": "_VALIDITY_CHECK", "smoke": SMOKE_TEST_SUFFIX}[mode]


def print_result_line(result: dict, job: dict, out=print) -> None:
    """Timing and status for every mode; behaviour numbers ONLY for the validity check."""
    wall = result.get("wall_clock_seconds")
    out(f"  {result['run_name']}: {result['status']}"
        + (f", {wall / 60:.2f} min wall clock" if wall is not None else f" ({result.get('error')})"))
    if wall is not None and wall > 60 * job["worst_case_minutes"]:
        out(f"  WARNING: {job['run_name']} took longer than its worst-case minutes: stop and tell David.")
    if job["mode"] == "validity_check" and "behaviour" in result:
        b, equivalence = result["behaviour"], result.get("cuda_cpu_equivalence", {})
        out(f"    VALIDITY CHECK (behaviour only, step {b['step']}): seen-move accuracy {b['validation_destination_accuracy']:.4f} "
            f"-> {'VALID' if b['valid'] else 'NOT VALID'} (threshold {b['validity_threshold']}); held-out final-move "
            f"{b['held_out_edge_accuracy']:.4f} (seam {b['held_out_seam_edge_accuracy']:.4f}, non-seam "
            f"{b['held_out_non_seam_edge_accuracy']:.4f}); mid-path {b['held_out_mid_path_edge_accuracy']:.4f} (seam "
            f"{b['held_out_mid_path_seam_edge_accuracy']:.4f}, non-seam {b['held_out_mid_path_non_seam_edge_accuracy']:.4f})")
        out(f"    CUDA vs CPU (untrained architecture): matches={equivalence.get('matches')} (max |diff| logits "
            f"{equivalence.get('max_abs_logit_difference')}, sites {equivalence.get('max_abs_site_activation_difference')}, "
            f"loss trajectory {equivalence.get('max_abs_loss_trajectory_difference')})")
        campaign_timeout = MODE_SETTINGS["campaign"]["timeout_minutes"]
        if wall is not None and wall / 60 + 2.0 > campaign_timeout:  # + ~2 min of geometry the validity check skips
            out(f"    WARNING: this run's minutes + ~2 min geometry exceed the campaign timeout ({campaign_timeout} min): "
                "raise MODE_SETTINGS['campaign'] in a commit (and re-check the $15 cap) before the campaign.")


# ----------------------------------------------------------------------------------------- local entrypoint

@app.local_entrypoint()
def main(validity_check: bool = False, smoke_test: bool = False, only: str = "",
         max_containers: int = DEFAULT_MAX_CONTAINERS, confirm_estimate_usd: float = 0.0,
         override_validity_gate: bool = False) -> None:
    from src.utils.modal_budget_guard import append_pending_launch_row
    from src.utils.run_provenance import collect_run_provenance

    if validity_check and smoke_test:
        raise SystemExit("--validity-check and --smoke-test are separate launches")
    mode = "validity_check" if validity_check else "smoke" if smoke_test else "campaign"
    provenance = collect_run_provenance()
    prepared = prepare_launch(mode=mode, config=load_campaign_config(), only=only, max_containers=max_containers,
                              provenance=provenance, confirm_estimate_usd=confirm_estimate_usd,
                              override_validity_gate=override_validity_gate)
    estimate = prepared.estimate
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{launch_record_suffix(mode)}.json"
    record = {"app": APP_NAME, "mode": mode, "config": CONFIG_PATH, "only": only, "gpu": BOARD_GPU,
              "container": {"cpu_cores": CONTAINER_CPU_CORES, "memory_gib": CONTAINER_MEMORY_GIB},
              "max_containers": max_containers, "budget_item": MODE_SETTINGS[mode]["budget_item"], "estimate": estimate,
              "confirm_estimate_usd": confirm_estimate_usd, "override_validity_gate": override_validity_gate,
              "validity_gate": prepared.validity_gate,
              "budget_before_launch": {**dataclasses.asdict(prepared.budget), "violations": prepared.budget.violations},
              "git_commit": provenance["git_commit"], "provenance": provenance, "results_volume": RESULTS_VOLUME_NAME,
              "jobs": prepared.jobs, "status": "launching"}
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        MODE_SETTINGS[mode]["budget_item"],
        what_ran=f"board map-forcing (pre-reg 07) {mode}: {len(prepared.jobs)} run(s), only={only or '(default)'}",
        where_gpu=f"Modal / {BOARD_GPU} ({CONTAINER_CPU_CORES:g} cores, {CONTAINER_MEMORY_GIB} GiB), <= {max_containers} at once",
        estimated_cost_usd=estimate["worst_case_total_usd"],
        notes=f"est. = worst case (typical ${estimate['typical_total_usd']:.2f}); launch record "
              f"{record_path.relative_to(REPO_ROOT)}; commit {provenance['git_commit'][:7]}")
    print(f"launch record: {record_path}\nledger row appended (fill in the dashboard cost later):\n  {ledger_row}")

    remote = run_one_board_model.with_options(timeout=int(MODE_SETTINGS[mode]["timeout_minutes"] * 60),
                                              max_containers=max_containers)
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
    if mode == "validity_check":
        gate = latest_validity_check_outcome()
        print("VALIDITY CHECK " + ("PASSED: the campaign may be launched." if gate and gate["passed"] else
              f"NOT PASSED ({gate['problems'] if gate else 'no record'}): stop and ask David before the campaign."))
