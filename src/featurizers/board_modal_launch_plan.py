"""Pre-registration 03, Amendment 2 on Modal: the board SAE / BSF schedule (B1 -> B2 -> B3 + B4) on the 15 map-forcing
models of pre-registration 07, on A100 containers that each run several board-script processes at once. Pure Python
(no Modal, no torch), like modal_launch_plan.py, whose FeaturizerJob, ChainLink, VolumeState and worst-case rule it
reuses; the container side is modal_apps/run_featurizers_on_modal.py (--experiment prereg03_boards).

Jobs (each one container: A100-40GB, 8 cores, 32 GiB; every fit is a subprocess of
scripts/train_featurizers_on_board_checkpoints.py with --device cuda):
  BOARD_B12_sweep_and_select   B1 (the 5 seed-0 models at step 20,000, l in {2, 4, 8}, SAE + BSF, featurizer seed 0;
                               one process per model, all 5 at once), then B2 (--stage select, once).
  BOARD_B34_chunk01..10        B3 + B4: the 810 (model, checkpoint) pairs in 10 contiguous chunks of 81, each chunk
                               split round-robin over PROCESSES_PER_CONTAINER processes (one command per model and
                               process, --steps = that process's checkpoints). A process whose steps include 20,000
                               also fits featurizer seeds 1 and 2 there (B4). After the B12 job.
  TIMING_BOARD                 untrained step-0 checkpoints only (timing; outputs outside the real results folder):
                               the whole per-model pipeline with 1, then 2, then 4 models at once, to measure the
                               per-fit times and the throughput of several processes per A100. Budget item `smoke`.
Every link of a job is one (model, checkpoint): ChainLink(index, step, run directory on the volume, "board", model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from src.featurizers.modal_launch_plan import (
    BOARD_GPU_CONTAINER,
    SMOKE_BUDGET_ITEM,
    WORST_CASE_FACTOR,
    WORST_CASE_MARGIN_SECONDS,
    ChainLink,
    FeaturizerJob,
)

EXPERIMENT = "prereg03_boards"
BOARD_EXPERIMENT_NAME = "board_map_forcing_8x8"  # configs/board_map_forcing_8x8.yaml (pre-registration 07)
TOPOLOGIES = ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle")  # the config's order
MODEL_SEEDS = (0, 1, 2)
MODELS = tuple(f"{topology}_seed{seed}" for topology in TOPOLOGIES for seed in MODEL_SEEDS)
SWEEP_MODELS = tuple(f"{topology}_seed0" for topology in TOPOLOGIES)  # B1 (section 2.3)
# pre-registration 07 section 2.5 (Amendment 2 item 3): 54 checkpoints per model
CHECKPOINT_STEPS = (0, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1250, 1500, 1750, 2000,
                    *range(2500, 20001, 500))
FINAL_STEP = 20000
ACTIVE_BLOCKS_GRID = (2, 4, 8)  # decision 1, boards
FEATURIZER_SEED = 0
EXTRA_FEATURIZER_SEEDS = (1, 2)  # B4, at the final checkpoint
KINDS = ("batchtopk_sae", "vanilla_bsf")
REPRESENTATION_SPACE = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}  # decision 10

RUNS_ROOT = "board_runs/board_map_forcing_8x8"  # the campaign's own weights on the volume: <model>/checkpoints/step_*.pt
OUTPUT_DIR = "featurizers_board/board_map_forcing_8x8"
TIMING_OUTPUT_DIR = "featurizers_board_TIMING_RUN/board_map_forcing_8x8"
BUDGET_ITEM = "board_sae_bsf"
NUM_TRAJECTORY_JOBS = 10  # <= the account-wide limit of 10 GPUs at once
PROCESSES_PER_CONTAINER = 4  # board-script processes per A100; set from the timing run before the real launch
SWEEP_PROCESSES = len(SWEEP_MODELS)
TIMING_MODELS = ("flat_grid_seed0", "cylinder_seed0", "torus_seed0", "mobius_seed0")
TIMING_CONCURRENCY_LEVELS = (1, 2, 4)
TIMING_TIMEOUT_SECONDS = 40 * 60
# one untrained timing model = the sweep's 6 fits (3 link-equivalents) + step 0's B3 and B4 fits (3 more), 3 commands
TIMING_LINK_EQUIVALENTS_PER_MODEL = 6
TIMING_COMMANDS_PER_MODEL = 3  # sweep, select, trajectory
SWEEP_LINK_EQUIVALENTS_PER_MODEL = 3  # 3 levels x SAE + BSF = 6 fits
CONTAINER_THREADS = 8  # torch CPU threads shared by the processes of one container (caching and metrics run on CPU)


def featurizer_output_name(step: int, kind: str, level: int, featurizer_seed: int) -> str:
    """= scripts/train_featurizers_on_board_checkpoints.py:featurizer_output_name (checked by the tests)."""
    return f"step_{int(step):06d}__{REPRESENTATION_SPACE[kind]}__l{int(level)}__fseed{int(featurizer_seed)}"


def link_output_names(step: int, level: int) -> list[str]:
    """B3 fits of one (model, checkpoint), plus the B4 fits at the final checkpoint."""
    seeds = (FEATURIZER_SEED, *EXTRA_FEATURIZER_SEEDS) if step == FINAL_STEP else (FEATURIZER_SEED,)
    return [featurizer_output_name(step, kind, level, seed) for seed in seeds for kind in KINDS]


def run_directory(model: str) -> str:
    return f"{RUNS_ROOT}/{model}"


# ----------------------------------------------------------------------------------------- jobs

def _links(pairs) -> tuple[ChainLink, ...]:
    return tuple(ChainLink(index, step, run_directory(model), "board", model) for index, (model, step) in enumerate(pairs, start=1))


def board_jobs(num_trajectory_jobs: int = NUM_TRAJECTORY_JOBS, processes: int = PROCESSES_PER_CONTAINER) -> list[FeaturizerJob]:
    sweep = FeaturizerJob("BOARD_B12_sweep_and_select", "B1", "board_sweep_select", "gpu_board", BUDGET_ITEM, OUTPUT_DIR,
                          links=_links((model, FINAL_STEP) for model in SWEEP_MODELS), processes=SWEEP_PROCESSES,
                          active_blocks_grid=ACTIVE_BLOCKS_GRID)
    pairs = [(model, step) for model in MODELS for step in CHECKPOINT_STEPS]
    size = math.ceil(len(pairs) / num_trajectory_jobs)
    chunks = [pairs[start : start + size] for start in range(0, len(pairs), size)]
    trajectory = [FeaturizerJob(f"BOARD_B34_chunk{index:02d}", "B3", "board_trajectory", "gpu_board", BUDGET_ITEM, OUTPUT_DIR,
                                depends_on=(sweep.job_id,), links=_links(chunk), processes=processes)
                  for index, chunk in enumerate(chunks, start=1)]
    return [sweep, *trajectory]


def board_timing_jobs() -> list[FeaturizerJob]:
    return [FeaturizerJob("TIMING_BOARD", "TIMING", "board_timing", "gpu_board", SMOKE_BUDGET_ITEM, TIMING_OUTPUT_DIR,
                          links=_links((model, 0) for model in TIMING_MODELS), processes=max(TIMING_CONCURRENCY_LEVELS))]


# ----------------------------------------------------------------------------------------- container commands

def board_script_command(python: str, stage: str, model: str, *, runs_root: str, output_root: str,
                         steps: list[int] | None = None, sweep_models: tuple[str, ...] | None = None,
                         untrained: bool = False, threads: int = 2, device: str = "cuda") -> list[str]:
    topology, seed = model.rsplit("_seed", 1)
    command = [python, "-m", "scripts.train_featurizers_on_board_checkpoints", "--stage", stage, "--topology", topology,
               "--seed", seed, "--runs-root", runs_root, "--output-root", output_root, "--device", device,
               "--num-threads", str(threads)]
    if steps:
        command += ["--steps", *(str(step) for step in steps)]
    if sweep_models:
        command += ["--sweep-models", *sweep_models]
    if untrained:
        command.append("--untrained-step-0-only")
    return command


def trajectory_lanes(links: list[dict], processes: int) -> list[list[tuple[str, list[int]]]]:
    """Round-robin the job's (model, checkpoint) links over `processes` lanes; each lane = [(model, steps), ...] in
    the order the links come (one board-script command per model and lane)."""
    lanes: list[dict[str, list[int]]] = [dict() for _ in range(max(1, min(processes, len(links))))]
    for position, link in enumerate(links):
        lanes[position % len(lanes)].setdefault(link["label_template"], []).append(int(link["step"]))
    return [list(lane.items()) for lane in lanes]


# ----------------------------------------------------------------------------------------- completion

def job_complete(job: FeaturizerJob, state) -> bool:
    """state.fit_labels holds '<model>/trajectory/<name>' and '<model>/sweep_fits/<name>' (the board volume reader)."""
    if job.operation == "board_timing":
        return False
    if job.operation == "board_sweep_select":
        return state.selected_active_blocks is not None
    level = state.selected_active_blocks
    if level is None:
        return False
    return all(f"{link.label_template}/trajectory/{name}" in state.fit_labels
               for link in job.links for name in link_output_names(link.step, level))


def required_run_directories(job: FeaturizerJob) -> list[str]:
    return sorted({f"{link.checkpoint_dir}/checkpoints" for link in job.links})


# ----------------------------------------------------------------------------------------- cost

@dataclass(frozen=True)
class BoardTimingProfile:
    """Seconds on one A100 container. per_link_seconds[P] = wall seconds one process spends on one (model,
    checkpoint) (activation caching + SAE fit + BSF fit + both metrics) when P processes share the container."""
    source: str
    per_link_seconds: dict = field(default_factory=dict)  # processes -> seconds
    process_start_seconds: float = 20.0  # python + torch + transformer_lens imports, model context (walks)
    container_start_seconds: float = 90.0  # image pull + CUDA init + the device-equivalence check
    select_seconds: float = 30.0

    def link_seconds(self, processes: int) -> float:
        known = sorted(self.per_link_seconds)
        if processes in self.per_link_seconds:
            return float(self.per_link_seconds[processes])
        upper = next((p for p in known if p >= processes), known[-1])
        return float(self.per_link_seconds[upper])  # conservative: the next measured (slower) level

    def to_dict(self) -> dict:
        return {"source": self.source, "per_link_seconds": dict(self.per_link_seconds),
                "process_start_seconds": self.process_start_seconds,
                "container_start_seconds": self.container_start_seconds, "select_seconds": self.select_seconds}


def extrapolated_board_profile() -> BoardTimingProfile:
    """Before the timing run: pre-registration 03 section 6.2's assumption (board steps overhead-bound, 4-6 ms on a
    datacentre GPU, so about 10 s per 2,000-step fit), caching about 9 s and metrics about 4 s per featurizer on the
    CPU (laptop, Amendment 2 item 10): about 40 s per link for one process; several processes slow each other."""
    return BoardTimingProfile("EXTRAPOLATED (no board timing run yet)", {1: 40.0, 2: 48.0, 4: 64.0, 8: 110.0})


def board_profile_from_timing(timing: dict, source: str) -> BoardTimingProfile:
    """From the TIMING_BOARD result (modal_apps/run_featurizers_on_modal.py). Per concurrency level P: the slowest
    lane's compute seconds (the script's own caching + fit + metrics times) / TIMING_LINK_EQUIVALENTS_PER_MODEL, and
    its remaining wall seconds / TIMING_COMMANDS_PER_MODEL as the per-command start-up (the largest over levels)."""
    per_link, starts = {}, []
    for level, entry in timing["levels"].items():
        per_link[int(level)] = float(entry["max_lane_compute_seconds"]) / TIMING_LINK_EQUIVALENTS_PER_MODEL
        starts.append(max(0.0, float(entry["max_lane_wall_seconds"]) - float(entry["max_lane_compute_seconds"]))
                      / TIMING_COMMANDS_PER_MODEL)
    return BoardTimingProfile(source, per_link, process_start_seconds=max(starts),
                              container_start_seconds=float(timing.get("container_start_seconds", 90.0)))


def job_typical_seconds(job: FeaturizerJob, profile: BoardTimingProfile) -> float:
    if job.operation == "board_timing":
        return float(TIMING_TIMEOUT_SECONDS) / WORST_CASE_FACTOR
    if job.operation == "board_sweep_select":
        return (profile.container_start_seconds + 2 * profile.process_start_seconds + profile.select_seconds
                + SWEEP_LINK_EQUIVALENTS_PER_MODEL * profile.link_seconds(len(job.links)))
    lanes = trajectory_lanes([{"label_template": link.label_template, "step": link.step} for link in job.links], job.processes)
    link_equivalents = [sum(len(steps) + 2 * (FINAL_STEP in steps) for _, steps in lane) for lane in lanes]
    commands = max(len(lane) for lane in lanes)
    return (profile.container_start_seconds + commands * profile.process_start_seconds
            + max(link_equivalents) * profile.link_seconds(len(lanes)))


def job_timeout_seconds(job: FeaturizerJob, profile: BoardTimingProfile) -> int:
    if job.operation == "board_timing":
        return TIMING_TIMEOUT_SECONDS
    return 60 * math.ceil((WORST_CASE_FACTOR * job_typical_seconds(job, profile) + WORST_CASE_MARGIN_SECONDS) / 60)


def load_board_timing_profile(path, required: bool) -> BoardTimingProfile:
    """The measured profile (the TIMING_BOARD run, saved by the launcher), else the extrapolation (refused for a real
    launch: pre-registration 03 section 7.3, the estimate is measured before David's go)."""
    import json
    from pathlib import Path

    path = Path(path)
    if path.exists():
        return board_profile_from_timing(json.loads(path.read_text())["timing"], source=f"MEASURED: {path.name}")
    if required:
        raise SystemExit(f"Refusing to launch: no measured board timing profile at {path} (run --timing-run first)")
    return extrapolated_board_profile()


def best_processes(profile: BoardTimingProfile) -> int:
    """Processes per container with the highest throughput (links per second); the default before any timing run."""
    if profile.source.startswith("EXTRAPOLATED"):
        return PROCESSES_PER_CONTAINER
    return max(profile.per_link_seconds, key=lambda processes: (processes / profile.per_link_seconds[processes], -processes))
