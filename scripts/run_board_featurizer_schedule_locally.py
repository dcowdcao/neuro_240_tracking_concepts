"""Run the whole board featurizer schedule of pre-registration 03 (B1 -> B2 -> B3 + B4, Amendment 2) on this laptop.

Jobs (each one subprocess of scripts/train_featurizers_on_board_checkpoints.py):
  B1      one job per sweep model (seed 0 of each topology): final checkpoint, l in {2, 4, 8}, SAE + BSF, fseed 0.
  B2      the sparsity selection (once every B1 job is complete).
  B3+B4   one job per model (15): every checkpoint at the selected l with featurizer seed 0 (B3), and featurizer
          seeds 1, 2 at the final checkpoint (B4). A model's whole job runs in ONE worker, so all fits of a model
          use one device (Amendment 2: devices are never mixed within a model's trajectory).

Workers: --workers is a comma-separated list of <device>:<torch threads> slots, e.g. mps:1,mps:1,mps:1,cpu:2,cpu:2
(the default: the highest combined SAE + BSF step throughput of the mixes measured on the Apple M4, about 2.3x one MPS
process; see the Amendment 2 compute note). Each free worker takes the next pending job. Resumable: a job whose outputs
all exist is skipped, and inside a job every finished fit is skipped, so the same command picks up where an interrupted
run stopped (Ctrl-C stops the workers; a fit in progress is redone).

Power (macOS): the runner holds `caffeinate -ims` while it runs and warns on battery. Lid-closed sleep on battery cannot
be prevented and stalls every fit, so run it plugged in with the lid open (expected wall clock: about 9-11 h).

Writes, under --output-root (default results/featurizers_board/<experiment>):
  the stage outputs (see the training script), schedule_progress.jsonl (one line per job start / end: worker, device,
  seconds, exit code; committed) and local_run_logs/<job>.log (each job's stdout + stderr; gitignored).

Guards: a real run refuses unless the tracked tree is clean and pre-registration 03 Amendment 2 is committed in final
form. --untrained-step-0-timing runs the same schedule on the UNTRAINED step-0 checkpoints only, writing outside
results/ (for timing; prints timings and paths only).

Usage:
  .venv/bin/python scripts/run_board_featurizer_schedule_locally.py --dry-run
  .venv/bin/python scripts/run_board_featurizer_schedule_locally.py \\
      --runs-root /Users/dcao/Downloads/neuro_240/results/board_map_forcing_8x8
  .venv/bin/python scripts/run_board_featurizer_schedule_locally.py --untrained-step-0-timing \\
      --output-root /tmp/board_featurizer_timing --only 'flat_grid_seed*,torus_seed0'
"""

from __future__ import annotations

import argparse
import fnmatch
import heapq
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.train_featurizers_on_board_checkpoints import (  # noqa: E402
    DEFAULT_CONFIG,
    KINDS,
    available_checkpoint_steps,
    board_amendment_status,
    expected_trajectory_names,
    featurizer_output_name,
)

TRAINING_SCRIPT = REPO_ROOT / "scripts" / "train_featurizers_on_board_checkpoints.py"
DEFAULT_WORKERS = "mps:1,mps:1,mps:1,cpu:2,cpu:2"
ACTIVE_BLOCKS_GRID = (2, 4, 8)  # section 2.1 / decision 1
FEATURIZER_SEED, EXTRA_FEATURIZER_SEEDS = 0, (1, 2)  # section 2.3 (B3 fseed 0; B4 fseeds 1, 2)
POLL_SECONDS = 2.0


@dataclass(frozen=True)
class WorkerSlot:
    index: int
    device: str
    threads: int

    @property
    def name(self) -> str:
        return f"worker{self.index}_{self.device}x{self.threads}"


@dataclass
class ScheduleJob:
    job_id: str
    block: str  # "B1" | "B2" | "B3+B4"
    model_name: str | None
    arguments: list[str]
    expected_outputs: list[Path] = field(default_factory=list)

    def is_complete(self) -> bool:
        return bool(self.expected_outputs) and all(path.exists() for path in self.expected_outputs)


def parse_workers(spec: str) -> list[WorkerSlot]:
    """'mps:1,cpu:2' -> [WorkerSlot(0, 'mps', 1), WorkerSlot(1, 'cpu', 2)]."""
    slots = []
    for index, item in enumerate(part.strip() for part in spec.split(",") if part.strip()):
        device, _, threads = item.partition(":")
        if device not in ("cpu", "mps", "cuda") or not threads.isdigit() or int(threads) < 1:
            raise ValueError(f"bad worker {item!r}: expected <cpu|mps|cuda>:<threads >= 1>")
        slots.append(WorkerSlot(index, device, int(threads)))
    if not slots:
        raise ValueError("no workers")
    return slots


def model_names(config: dict) -> list[str]:
    return [f"{topology}_seed{int(seed)}" for seed in config["data"]["seeds"] for topology in config["data"]["topologies"]]


def sweep_model_names(config: dict) -> list[str]:
    return [f"{topology}_seed0" for topology in config["data"]["topologies"]]


def select_models(names: list[str], only: str) -> list[str]:
    patterns = [pattern.strip() for pattern in only.split(",") if pattern.strip()]
    return [name for name in names if not patterns or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)]


def common_arguments(args) -> list[str]:
    arguments = ["--config", str(args.config), "--runs-root", str(args.runs_root), "--output-root", str(args.output_root)]
    return arguments + (["--untrained-step-0-only"] if args.untrained_step_0_timing else [])


def topology_and_seed(model_name: str) -> tuple[str, int]:
    topology, _, seed = model_name.rpartition("_seed")
    return topology, int(seed)


def plan_b1_jobs(args, config: dict) -> list[ScheduleJob]:
    jobs = []
    for name in sweep_model_names(config):
        topology, seed = topology_and_seed(name)
        steps = available_checkpoint_steps(Path(args.runs_root) / name)
        step = 0 if args.untrained_step_0_timing or not steps else steps[-1]
        outputs = [Path(args.output_root) / name / "sweep_fits" / f"{featurizer_output_name(step, kind, level, FEATURIZER_SEED)}.json"
                   for level in ACTIVE_BLOCKS_GRID for kind in KINDS] + [Path(args.output_root) / name / "sparsity_sweep.json"]
        jobs.append(ScheduleJob(f"B1__{name}", "B1", name, ["--stage", "sweep", "--topology", topology, "--seed", str(seed),
                                                          *common_arguments(args)], outputs))
    return jobs


def plan_b2_job(args, config: dict) -> ScheduleJob:
    topology, seed = topology_and_seed(sweep_model_names(config)[0])
    return ScheduleJob("B2__sparsity_selection", "B2", None,
                       ["--stage", "select", "--topology", topology, "--seed", str(seed), *common_arguments(args)],
                       [Path(args.output_root) / "sparsity_selection.json"])


def plan_trajectory_jobs(args, config: dict, selected_level: int | None) -> list[ScheduleJob]:
    jobs = []
    for name in select_models(model_names(config), args.only):
        topology, seed = topology_and_seed(name)
        steps = [0] if args.untrained_step_0_timing else available_checkpoint_steps(Path(args.runs_root) / name)
        outputs = []
        if selected_level is not None and steps:
            outputs = [Path(args.output_root) / name / "trajectory" / f"{stem}.json" for stem in
                       expected_trajectory_names(steps, steps[-1], selected_level, FEATURIZER_SEED, list(EXTRA_FEATURIZER_SEEDS))]
        jobs.append(ScheduleJob(f"B3B4__{name}", "B3+B4", name, ["--stage", "trajectory", "--topology", topology, "--seed",
                                                                 str(seed), *common_arguments(args)], outputs))
    return jobs


def worker_command(job: ScheduleJob, worker: WorkerSlot, python: str = sys.executable) -> list[str]:
    return [python, str(TRAINING_SCRIPT), *job.arguments, "--device", worker.device, "--num-threads", str(worker.threads)]


def worker_environment(worker: WorkerSlot) -> dict:
    environment = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[name] = str(worker.threads)
    return environment


def append_progress(output_root: Path, record: dict) -> None:
    path = Path(output_root) / "schedule_progress.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")


def run_jobs_on_workers(jobs: list[ScheduleJob], workers: list[WorkerSlot], output_root: Path, launcher=subprocess.Popen) -> dict:
    """Run every incomplete job, at most one per worker at a time; each free worker takes the next pending job.

    Returns {"completed": [...], "failed": [...], "skipped": [...]} (job ids). A failed job is reported and the others
    go on; rerunning the command resumes it."""
    pending = [job for job in jobs if not job.is_complete()]
    outcome = {"completed": [], "failed": [], "skipped": [job.job_id for job in jobs if job.is_complete()]}
    running: dict[int, tuple] = {}
    log_directory = Path(output_root) / "local_run_logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    try:
        while pending or running:
            for worker in workers:
                if worker.index in running or not pending:
                    continue
                job = pending.pop(0)
                log = (log_directory / f"{job.job_id}.log").open("a")
                process = launcher(worker_command(job, worker), stdout=log, stderr=subprocess.STDOUT, cwd=REPO_ROOT,
                                   env=worker_environment(worker))
                running[worker.index] = (job, process, time.time(), log)
                append_progress(output_root, {"event": "start", "job": job.job_id, "block": job.block, "worker": worker.name,
                                              "device": worker.device, "threads": worker.threads, "unix_time": time.time()})
                print(f"[schedule] start {job.job_id} on {worker.name}", flush=True)
            time.sleep(POLL_SECONDS if running else 0)
            for index, (job, process, started, log) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del running[index]
                seconds = time.time() - started
                ok = code == 0 and (job.is_complete() or not job.expected_outputs)
                outcome["completed" if ok else "failed"].append(job.job_id)
                append_progress(output_root, {"event": "end", "job": job.job_id, "block": job.block, "worker": workers[index].name,
                                              "device": workers[index].device, "exit_code": code, "seconds": seconds,
                                              "outputs_complete": job.is_complete(), "unix_time": time.time()})
                print(f"[schedule] {'done' if ok else 'FAILED'} {job.job_id} on {workers[index].name} in {seconds / 60:.1f} min "
                      f"(exit {code})", flush=True)
    except KeyboardInterrupt:
        for job, process, _, log in running.values():
            process.terminate()
            log.close()
        raise
    return outcome


# ----------------------------------------------------------------------------------------- wall-clock projection

def project_wall_clock(job_seconds_by_device: dict[str, float], workers: list[WorkerSlot], num_jobs: int) -> dict:
    """Wall clock of ``num_jobs`` equal jobs pulled from one queue by ``workers`` (each free worker takes the next job).

    ``job_seconds_by_device[worker.name or worker.device]`` is one job's duration on that worker while all workers are
    busy. Returns the finishing time and the number of jobs each worker runs."""
    def duration(worker: WorkerSlot) -> float:
        return float(job_seconds_by_device.get(worker.name, job_seconds_by_device[worker.device]))

    free_at = [(0.0, worker.index) for worker in workers]
    heapq.heapify(free_at)
    counts = {worker.name: 0 for worker in workers}
    finish = 0.0
    for _ in range(num_jobs):
        start, index = heapq.heappop(free_at)
        end = start + duration(workers[index])
        counts[workers[index].name] += 1
        finish = max(finish, end)
        heapq.heappush(free_at, (end, index))
    return {"wall_clock_seconds": finish, "jobs_per_worker": counts}


# ----------------------------------------------------------------------------------------- main

def check_featurizer_device_equivalence(device: str, output_root: Path) -> dict:
    """Before any fit on a non-CPU device: the featurizers must match the CPU there (random inputs, no model), else stop.
    The result is written to <output_root>/device_equivalence__<device>.json (appended runs overwrite it)."""
    from src.featurizers.featurizer_device_equivalence import compare_featurizers_across_devices

    result = compare_featurizers_across_devices(device)
    path = Path(output_root) / f"device_equivalence__{device}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(f"[schedule] featurizer {device} vs cpu equivalence: {'matches' if result['matches'] else 'DOES NOT MATCH'} -> {path}",
          flush=True)
    if not result["matches"]:
        raise SystemExit(f"Refusing: the featurizers on {device} do not match the CPU (see {path}); use cpu workers only.")
    return result


def keep_laptop_awake() -> dict:
    """macOS: hold a `caffeinate -ims` assertion for this process's lifetime and warn when on battery.

    Measured while drafting Amendment 2: with the lid closed on battery the laptop sleeps ("Clamshell Sleep") and the
    fits stall (a 50 s fit took 600 s). caffeinate cannot prevent lid-closed sleep on battery, so the run needs AC
    power and an open lid (or an external display)."""
    status = {"platform": sys.platform, "caffeinate": False, "on_battery": None}
    if sys.platform != "darwin":
        return status
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
        status["caffeinate"] = True
    try:
        status["on_battery"] = "Battery Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except OSError:
        pass
    if status["on_battery"]:
        print("[schedule] WARNING: on battery power. Plug in and keep the lid open: lid-closed sleep stalls every fit.", flush=True)
    return status


def check_real_run_allowed(config: dict) -> None:
    from src.utils.run_provenance import collect_run_provenance

    provenance = collect_run_provenance()
    if provenance["git_tree_dirty"]:
        raise SystemExit(f"Refusing: the tracked tree is dirty ({provenance['git_dirty_paths']}); commit first.")
    status = board_amendment_status()
    if status != "final":
        raise SystemExit(f"Refusing: pre-registration 03 Amendment 2 is {status}. Board featurizers are fit only after it is "
                         "committed in final form.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs-root", type=Path, default=None, help="default: results/<experiment> (needs checkpoints/)")
    parser.add_argument("--output-root", type=Path, default=None, help="default: results/featurizers_board/<experiment>")
    parser.add_argument("--workers", default=DEFAULT_WORKERS)
    parser.add_argument("--blocks", default="B1,B2,B3,B4", help="B3 and B4 run together (one job per model)")
    parser.add_argument("--only", default="", help="B3+B4: comma-separated fnmatch patterns on <topology>_seed<k>")
    parser.add_argument("--untrained-step-0-timing", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    args = parser.parse_args(argv)

    config = yaml.safe_load(args.config.read_text())
    experiment = config["experiment_name"]
    args.runs_root = (args.runs_root or REPO_ROOT / "results" / experiment).resolve()
    args.output_root = (args.output_root or REPO_ROOT / "results" / "featurizers_board" / experiment).resolve()
    workers = parse_workers(args.workers)
    blocks = {block.strip() for block in args.blocks.split(",")}
    if args.untrained_step_0_timing and args.output_root.is_relative_to((REPO_ROOT / "results").resolve()):
        raise SystemExit("--untrained-step-0-timing writes outside results/: pass --output-root elsewhere")
    missing = [name for name in model_names(config) if not (args.runs_root / name / "checkpoints").is_dir()]
    if missing:
        raise SystemExit(f"no checkpoints/ under {args.runs_root} for {missing} (download them with "
                         "scripts/download_board_campaign_from_modal_volume.py --include-checkpoints)")
    if not args.untrained_step_0_timing and not args.dry_run:
        check_real_run_allowed(config)

    selection_path = args.output_root / "sparsity_selection.json"
    level = int(json.loads(selection_path.read_text())["selected_active_blocks"]) if selection_path.exists() else None
    plan = {"B1": plan_b1_jobs(args, config) if "B1" in blocks else [], "B2": [plan_b2_job(args, config)] if "B2" in blocks else [],
            "B3+B4": plan_trajectory_jobs(args, config, level) if blocks & {"B3", "B4"} else []}
    print(f"[schedule] {experiment}: runs {args.runs_root} -> {args.output_root}; workers "
          + ", ".join(worker.name for worker in workers), flush=True)
    for stage, jobs in plan.items():
        done = sum(job.is_complete() for job in jobs)
        print(f"[schedule] {stage}: {len(jobs)} job(s), {done} complete", flush=True)
    if args.dry_run:
        for jobs in plan.values():
            for job in jobs:
                print("  " + " ".join(worker_command(job, workers[0])))
        return 0

    started = time.time()
    from src.utils.run_provenance import collect_run_provenance

    power = keep_laptop_awake()
    append_progress(args.output_root, {"event": "run_start", "workers": [w.name for w in workers], "blocks": sorted(blocks),
                                       "runs_root": str(args.runs_root), "untrained_step_0_timing": args.untrained_step_0_timing,
                                       "power": power, "provenance": collect_run_provenance(), "unix_time": started})
    for device in sorted({worker.device for worker in workers} - {"cpu"}):
        check_featurizer_device_equivalence(device, args.output_root)
    failures = []
    for stage in ("B1", "B2", "B3+B4"):
        jobs = plan[stage]
        if stage == "B3+B4" and jobs and not selection_path.exists():
            print("[schedule] B3+B4 not started: sparsity_selection.json is missing (B1/B2 incomplete)", flush=True)
            failures.append("B3+B4 (no selection)")
            break
        if stage == "B3+B4":  # the selected l is known now
            jobs = plan_trajectory_jobs(args, config, int(json.loads(selection_path.read_text())["selected_active_blocks"]))
        outcome = run_jobs_on_workers(jobs, workers[:1] if stage == "B2" else workers, args.output_root)
        failures += outcome["failed"]
        if outcome["failed"] and stage in ("B1", "B2"):
            break  # the selection needs every sweep
    print(f"[schedule] finished in {(time.time() - started) / 3600:.2f} h; failed: {failures or 'none'}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
