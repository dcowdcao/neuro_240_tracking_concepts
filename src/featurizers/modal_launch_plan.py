"""Pre-registration 03 (SAE vs BSF) on Modal: the job list, the cost model and the launch-order refusals.

Pure Python (standard library + src.utils.modal_budget_guard), so the tests, the launcher's dry estimate and the
cost-table helper (scripts/build_featurizer_cost_table.py) need neither Modal nor torch. The Modal app that runs
these jobs is modal_apps/run_featurizers_on_modal.py.

Jobs (docs/preregistration/03_sae_vs_bsf_concept_manifolds.md section 2.3, overridden by "Decisions at freeze"):
  G1_sweep            GPU  base model, l in {8, 16, 32}, SAE + BSF, featurizer seed 0, 30M tokens (6 fits, 7,324
                           steps each), then the pre-registered sparsity rule (G2) -> sparsity_selection.json
  G3_seed1/2          GPU  base model, featurizer seed 1 / 2 at the selected l (2 fits each)
  G4_manifold         CPU  base-model manifold metrics, featurizer seeds 0-2 + the pretrained gpt2-small-res-jb reference (decision 9)
  G5_chain__<run>     GPU  decision 6: seed 0 of five treatment runs, every saved checkpoint 100, ..., best_step;
                           each link warm-starts from the previous one, link 1 from the G1 seed-0 fit at the
                           selected l; 2 fits per link on the first 5M training tokens (1,220 steps)
  NC_chain__<run>     GPU  decision 7: the four real-calendar controls, every checkpoint to their final step
  G6_chain__base_null GPU  decision 8: the same chain on the unmodified base model, 7 links
  <block>_metrics__*  CPU  manifold metrics of every link of a chain (section 6.2: calendar metrics run in CPU
                           containers), after its chain
  FSG__base, FSG__<block>__<chain>
                      CPU  section 4.5 ("also reported", approved by David): the featurizer-space swap inputs, i.e. the
                           restricted reconstructions of the concept prompts for the two G1 seed-0 fits at the selected
                           l and for every chain link (scripts/train_featurizers_on_gpt2.py --stage
                           featurizer-space-geometry), after the metrics job whose supports they use
Chains are sequential inside (warm starts) and independent of each other (parallel containers).

Cost model (seconds; prices from src/utils/modal_budget_guard.py, each container's GPU + its reserved CPU and memory):
  fit(kind, l, T)  = N_norm / r_cache + S * (t_step[kind][l] + B / r_stream) + E(S) * t_eval[kind] + t_commit
                     with S = T // B steps, B = 4,096, N_norm = 262,144 normaliser rows, E(S) = held-out
                     evaluations per fit (10 during training + 1 at the end + 1 after, as the script does)
  GPU base job     = t_start + t_load[base] + H / r_cache (+ token file: 31M tokens * t_tokens, G1 only) + sum fits
  GPU chain job    = t_start + sum over links (t_load[link] + H / r_cache + fit(SAE) + fit(BSF))
  CPU metrics job  = t_start + sum over models (t_load_cpu + t_concepts) + featurizers * t_metrics[kind]
  CPU geometry job = t_start + sum over models (t_load_cpu + t_concepts + 2 * t_geometry_fit), t_geometry_fit =
                     FSG_SECONDS_PER_FIT (state load + encode + reconstruct + npz write + commit; not measured)
  The selected l is never read into an estimate: G3 and chain fits are priced at the slowest l of the grid.
  worst case       = the job's Modal timeout = 60 * ceil((1.5 * typical + 180 s) / 60); the GPU cost of a job
                     cannot exceed it. --confirm-estimate-usd and the budget guard use the worst-case total.
Before the timing run only the section 6.2 extrapolation exists, and non-smoke launches are refused.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import math
from dataclasses import dataclass

from src.utils.modal_budget_guard import (
    A100_40GB_USD_PER_SECOND,
    CPU_USD_PER_PHYSICAL_CORE_SECOND,
    MEMORY_USD_PER_GIB_SECOND,
)

PREREGISTRATION = "docs/preregistration/03_sae_vs_bsf_concept_manifolds.md (FROZEN, tag prereg-03-frozen)"
KINDS = ("batchtopk_sae", "vanilla_bsf")
ACTIVE_BLOCKS_GRID = (8, 16, 32)  # decision 1
SMOKE_ACTIVE_BLOCKS_GRID = (2,)  # scripts/train_featurizers_on_gpt2.py SMOKE_SETTINGS
TRAJECTORY_FEATURIZER_SEED = 0
EXTRA_FEATURIZER_SEEDS = (1, 2)
BATCH_SIZE = 4096
BASE_TRAIN_TOKENS = 30_000_000
CHECKPOINT_TRAIN_TOKENS = 5_000_000
HELDOUT_TOKENS = 1_000_000
NORMALIZER_SAMPLE_ROWS = 262_144
D_MODEL = 768
MAX_IN_MEMORY_GB = 8.0  # the script's default; above it training activations are streamed (GPT-2 run per fit)
NUM_SAE_LATENTS, NUM_BLOCKS, BLOCK_SIZE = 6144, 2048, 3
GATE_CHECKPOINT_EVERY_STEPS = 100

# Decision 6 (G5) and decision 7 (controls): gate run (configs/gate_run_grid.yaml seeds phase, seed 0) -> last
# checkpoint step of its chain (treatments: best_step; controls: their final step = the matched treatment's
# best_step, Amendments 7a + 9). Checked against results/gate_decision/decision.json by the tests.
G5_TREATMENT_CHAINS = {
    "seeds__T-lora4__april_august__seed0": 300,
    "seeds__T-lora16__april_august__seed0": 200,
    "seeds__T-lora64__april_august__seed0": 500,
    "seeds__T-full__april_august__seed0": 700,
    "seeds__T-lora16__tuesday_friday__seed0": 500,
}
CONTROL_CHAINS = {
    "seeds__NC-true-full__months__seed0": 700,
    "seeds__NC-true-lora64__months__seed0": 500,
    "seeds__NC-true-full__days_of_week__seed0": 400,
    "seeds__NC-true-lora64__days_of_week__seed0": 400,
}
NULL_CHAIN_LINKS = 7  # decision 8: as long as the longest G5 chain (T-full, 700)

BUDGET_ITEM = "sae_bsf"
SMOKE_BUDGET_ITEM = "smoke"  # smoke tests and the timing run (section 7.3: smoke budget)
OUTPUT_DIR = "featurizers_gpt2"
SMOKE_OUTPUT_DIR = "featurizers_gpt2_SMOKE_TEST"
TIMING_OUTPUT_DIR = "featurizers_gpt2_TIMING_RUN"
SMOKE_CHECKPOINT_DIR = f"{SMOKE_OUTPUT_DIR}/smoke_run/checkpoint_weights/step00100"  # B = 0 LoRA (base model)

# Decision 9 at freeze: G4 includes the pretrained-SAE reference (sae_pretrained_jb). Built and tested 2026-11-29
# (src/featurizers/pretrained_sae_reference.py; --stage manifold computes it), so G4 is no longer blocked.
G4_BLOCKED_REASON = ""

# The timing run (section 7.3): what it measures, on which real gate checkpoints, and its fixed caps.
# Step times are differences of two runs (short_steps vs long_steps), so set-up costs cancel. The stream buffer
# holds 4,096 sequences x 127 = 520,192 activations = exactly 127 batches, so 381 batches (3 buffers) and the
# 381-step difference of the end-to-end runs (10 vs 391 steps) include the GPT-2 forward at its true rate.
TIMING_RUN_SETTINGS = dict(
    train_tokens=2_000_000, heldout_tokens=HELDOUT_TOKENS, short_steps=10, long_steps=60, stream_batches=381,
    end_to_end_active_blocks=16, e2e_short_steps=10, e2e_long_steps=391, checkpoint_fit_tokens=409_600,
)
TIMING_GATE_CHECKPOINTS = {
    "lora": "gate_runs/seeds__T-lora64__april_august__seed0/checkpoint_weights/step00100",
    "full": "gate_runs/seeds__T-full__april_august__seed0/checkpoint_weights/step00100",
}
TIMING_TYPICAL_SECONDS = {"timing_gpu": 420, "timing_cpu": 600}
TIMING_TIMEOUT_SECONDS = {"timing_gpu": 15 * 60, "timing_cpu": 20 * 60}
FSG_OPERATION = "featurizer_space_geometry"
FSG_SECONDS_PER_FIT = 10.0  # assumed (small next to the measured CPU model load and concept activations)
SMOKE_JOB_TYPICAL_SECONDS = 120
SMOKE_JOB_TIMEOUT_SECONDS = 4 * 60
WORST_CASE_FACTOR = 1.5
WORST_CASE_MARGIN_SECONDS = 180


# ----------------------------------------------------------------------------------------- containers and prices

@dataclass(frozen=True)
class ContainerResources:
    name: str
    gpu: str | None
    cpu_cores: float
    memory_gib: int

    @property
    def memory_mib(self) -> int:
        return self.memory_gib * 1024

    @property
    def usd_per_second(self) -> float:
        gpu = A100_40GB_USD_PER_SECOND if self.gpu == "A100-40GB" else 0.0
        if self.gpu not in (None, "A100-40GB"):
            raise ValueError(f"no price for gpu {self.gpu!r}")
        return gpu + self.cpu_cores * CPU_USD_PER_PHYSICAL_CORE_SECOND + self.memory_gib * MEMORY_USD_PER_GIB_SECOND


GPU_CONTAINER = ContainerResources("gpu", "A100-40GB", cpu_cores=2.0, memory_gib=16)
CPU_CONTAINER = ContainerResources("cpu", None, cpu_cores=4.0, memory_gib=8)
# pre-registration 03 Amendment 2 (boards): several board-script processes share one A100, so more cores and memory
BOARD_GPU_CONTAINER = ContainerResources("gpu_board", "A100-40GB", cpu_cores=8.0, memory_gib=32)
RESOURCES = {"gpu": GPU_CONTAINER, "cpu": CPU_CONTAINER, "gpu_board": BOARD_GPU_CONTAINER}


# ----------------------------------------------------------------------------------------- jobs

@dataclass(frozen=True)
class ChainLink:
    index: int  # 1-based position in the chain
    step: int | None  # gate checkpoint step (None: base-model link)
    checkpoint_dir: str | None  # relative to the volume root (None: the unmodified base model)
    model_type: str  # "lora" | "full" | "base"
    label_template: str  # .format(active_blocks=l) -> label prefix; fits are <prefix>__<kind>

    def label_prefix(self, active_blocks: int) -> str:
        return self.label_template.format(active_blocks=active_blocks)


@dataclass(frozen=True)
class FeaturizerJob:
    job_id: str
    block: str  # G1 | G3 | G4 | G5 | NC | G6 | SMOKE | TIMING
    operation: str  # sweep | seeds | manifold | chain_fits | chain_metrics | featurizer_space_geometry | timing_gpu | timing_cpu
    resource: str  # gpu | cpu
    budget_item: str
    output_dir: str  # relative to the volume root
    depends_on: tuple[str, ...] = ()
    seeds: tuple[int, ...] = ()  # seeds: the seed fitted; manifold: the extra seeds analysed with seed 0
    active_blocks_grid: tuple[int, ...] = ACTIVE_BLOCKS_GRID
    gate_run: str | None = None
    links: tuple[ChainLink, ...] = ()
    smoke_test: bool = False
    config_ids: tuple[str, ...] = ()  # pre-registration 08 jobs: the configurations they fit / analyse
    processes: int = 1  # board jobs (Amendment 2): board-script processes run at once in the container

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @property
    def num_fits(self) -> int:
        if self.operation in ("p08_fit", "p08_links"):
            return len(self.config_ids)
        if self.operation == "sweep":
            return len(self.active_blocks_grid) * len(KINDS)
        if self.operation == "seeds":
            return len(self.seeds) * len(KINDS)
        if self.operation == "chain_fits":
            return len(self.links) * len(KINDS)
        return 0


def gate_checkpoint_dir(run_name: str, step: int) -> str:
    return f"gate_runs/{run_name}/checkpoint_weights/step{step:05d}"


def gate_run_model_type(run_name: str) -> str:
    return "full" if "-full__" in run_name else "lora"


def short_run_name(run_name: str) -> str:
    """seeds__T-lora4__april_august__seed0 -> T-lora4__april_august."""
    return run_name.removeprefix("seeds__").removesuffix("__seed0")


def gate_chain_links(run_name: str, last_step: int, label_block: str) -> tuple[ChainLink, ...]:
    steps = range(GATE_CHECKPOINT_EVERY_STEPS, last_step + 1, GATE_CHECKPOINT_EVERY_STEPS)
    return tuple(
        ChainLink(index, step, gate_checkpoint_dir(run_name, step), gate_run_model_type(run_name),
                  f"{label_block}__{run_name}__step{step:05d}__l{{active_blocks}}__fseed{TRAJECTORY_FEATURIZER_SEED}")
        for index, step in enumerate(steps, start=1)
    )


def null_chain_links(num_links: int, label_block: str = "g6") -> tuple[ChainLink, ...]:
    return tuple(ChainLink(index, None, None, "base",
                           f"{label_block}__base_null_chain__link{index:02d}__l{{active_blocks}}__fseed{TRAJECTORY_FEATURIZER_SEED}")
                 for index in range(1, num_links + 1))


def _chain_jobs(block: str, chain_id: str, links, gate_run, budget_item, output_dir, smoke=False, depends=("G1_sweep",)):
    fits = FeaturizerJob(f"{block}_chain__{chain_id}" if chain_id else f"{block}_chain", block, "chain_fits", "gpu",
                         budget_item, output_dir, depends_on=depends, gate_run=gate_run, links=links, smoke_test=smoke,
                         active_blocks_grid=SMOKE_ACTIVE_BLOCKS_GRID if smoke else ACTIVE_BLOCKS_GRID)
    metrics = dataclasses.replace(fits, job_id=fits.job_id.replace("_chain", "_metrics", 1), operation="chain_metrics",
                                  resource="cpu", depends_on=(fits.job_id,))
    return [fits, metrics]


def _geometry_job(metrics_job: FeaturizerJob) -> FeaturizerJob:
    """Section 4.5 swap inputs of one chain, after (and reading the supports of) its metrics job."""
    chain = metrics_job.job_id.split("_metrics", 1)
    suffix = f"{chain[0]}{chain[1]}" if chain[1] else chain[0]
    return dataclasses.replace(metrics_job, job_id=f"{'SMOKE_' if metrics_job.smoke_test else ''}FSG__{suffix.removeprefix('SMOKE_')}",
                               block="SMOKE" if metrics_job.smoke_test else "FSG", operation=FSG_OPERATION,
                               depends_on=(metrics_job.job_id,))


def featurizer_space_geometry_jobs(jobs: list[FeaturizerJob], base_dependency: str, smoke: bool = False) -> list[FeaturizerJob]:
    """FSG__base (the G1 seed-0 fits on the base model, after G4) and one FSG job per chain-metrics job."""
    first = jobs[0]
    base = FeaturizerJob(f"{'SMOKE_' if smoke else ''}FSG__base", "SMOKE" if smoke else "FSG", FSG_OPERATION, "cpu",
                         first.budget_item, first.output_dir, depends_on=(base_dependency,), smoke_test=smoke,
                         active_blocks_grid=first.active_blocks_grid)
    return [base] + [_geometry_job(job) for job in jobs if job.operation == "chain_metrics"]


def preregistered_jobs() -> list[FeaturizerJob]:
    """Every pre-registered GPT-2 job, in launch order (Decisions at freeze 1, 6, 7, 8; FSG: section 4.5)."""
    jobs = [FeaturizerJob("G1_sweep", "G1", "sweep", "gpu", BUDGET_ITEM, OUTPUT_DIR)]
    jobs += [FeaturizerJob(f"G3_seed{seed}", "G3", "seeds", "gpu", BUDGET_ITEM, OUTPUT_DIR, depends_on=("G1_sweep",),
                           seeds=(seed,)) for seed in EXTRA_FEATURIZER_SEEDS]
    jobs.append(FeaturizerJob("G4_manifold", "G4", "manifold", "cpu", BUDGET_ITEM, OUTPUT_DIR,
                              depends_on=("G1_sweep", *(f"G3_seed{s}" for s in EXTRA_FEATURIZER_SEEDS)),
                              seeds=EXTRA_FEATURIZER_SEEDS))
    for run_name, last_step in G5_TREATMENT_CHAINS.items():
        jobs += _chain_jobs("G5", short_run_name(run_name), gate_chain_links(run_name, last_step, "g5"), run_name,
                            BUDGET_ITEM, OUTPUT_DIR)
    for run_name, last_step in CONTROL_CHAINS.items():
        jobs += _chain_jobs("NC", short_run_name(run_name), gate_chain_links(run_name, last_step, "nc"), run_name,
                            BUDGET_ITEM, OUTPUT_DIR)
    jobs += _chain_jobs("G6", "base_null", null_chain_links(NULL_CHAIN_LINKS), None, BUDGET_ITEM, OUTPUT_DIR)
    return jobs + featurizer_space_geometry_jobs(jobs, "G4_manifold")


def smoke_test_jobs() -> list[FeaturizerJob]:
    """Tiny versions of every job type on the UNMODIFIED base model (SMOKE_SETTINGS of the script); the smoke
    chain's 'checkpoint' is a B = 0 LoRA adapter written by its container. Results are not data."""
    common = dict(budget_item=SMOKE_BUDGET_ITEM, output_dir=SMOKE_OUTPUT_DIR, smoke_test=True,
                  active_blocks_grid=SMOKE_ACTIVE_BLOCKS_GRID)
    jobs = [FeaturizerJob("SMOKE_G1_sweep", "SMOKE", "sweep", "gpu", **common),
            FeaturizerJob("SMOKE_G3_seed1", "SMOKE", "seeds", "gpu", depends_on=("SMOKE_G1_sweep",), seeds=(1,), **common),
            FeaturizerJob("SMOKE_G4_manifold", "SMOKE", "manifold", "cpu", depends_on=("SMOKE_G1_sweep", "SMOKE_G3_seed1"),
                          seeds=(1,), **common)]
    smoke_links = tuple(ChainLink(index, 100, SMOKE_CHECKPOINT_DIR, "lora",
                                  f"smoke_g5__smoke_run__link{index:02d}__l{{active_blocks}}__fseed0") for index in (1, 2))
    jobs += _chain_jobs("SMOKE_G5", "", smoke_links, None, SMOKE_BUDGET_ITEM, SMOKE_OUTPUT_DIR, smoke=True,
                        depends=("SMOKE_G1_sweep",))
    jobs += _chain_jobs("SMOKE_G6", "", null_chain_links(2, "smoke_g6"), None, SMOKE_BUDGET_ITEM, SMOKE_OUTPUT_DIR,
                        smoke=True, depends=("SMOKE_G1_sweep",))
    return jobs + featurizer_space_geometry_jobs(jobs, "SMOKE_G4_manifold", smoke=True)


def timing_run_jobs() -> list[FeaturizerJob]:
    """Section 7.3: the A100 timing job (forward speed, step times, held-out evaluation, two short warm-started
    checkpoint fits on real gate checkpoints, fit only) and the CPU job timing the manifold metrics on the
    BASE model (the metric values are discarded inside the container, never written or returned)."""
    common = dict(budget_item=SMOKE_BUDGET_ITEM, output_dir=TIMING_OUTPUT_DIR)
    return [FeaturizerJob("TIMING_gpu", "TIMING", "timing_gpu", "gpu", **common),
            FeaturizerJob("TIMING_cpu_metrics", "TIMING", "timing_cpu", "cpu", depends_on=("TIMING_gpu",), **common)]


def select_jobs(jobs: list[FeaturizerJob], patterns: str) -> list[FeaturizerJob]:
    """Comma-separated fnmatch patterns on job_id ('' = all). A pattern matching nothing is an error."""
    wanted = [p.strip() for p in patterns.split(",") if p.strip()]
    if not wanted:
        return list(jobs)
    unmatched = [p for p in wanted if not any(fnmatch.fnmatchcase(j.job_id, p) for j in jobs)]
    if unmatched:
        raise SystemExit(f"--jobs pattern(s) matched no job: {unmatched} (jobs: {[j.job_id for j in jobs]})")
    return [j for j in jobs if any(fnmatch.fnmatchcase(j.job_id, p) for p in wanted)]


# ----------------------------------------------------------------------------------------- volume state and order

def base_fit_label(kind: str, active_blocks: int, seed: int) -> str:
    return f"base__{kind}__l{active_blocks}__seed{seed}"  # = scripts/train_featurizers_on_gpt2.py fit_label


def job_fit_labels(job: FeaturizerJob, active_blocks: int | None) -> list[str]:
    """Featurizer fits the job writes (None while the selected l is unknown and the job needs it)."""
    if job.operation == "sweep":
        return [base_fit_label(kind, level, TRAJECTORY_FEATURIZER_SEED) for level in job.active_blocks_grid for kind in KINDS]
    if active_blocks is None:
        return []
    if job.operation == "seeds":
        return [base_fit_label(kind, active_blocks, seed) for seed in job.seeds for kind in KINDS]
    if job.operation == "chain_fits":
        return [f"{link.label_prefix(active_blocks)}__{kind}" for link in job.links for kind in KINDS]
    return []


def job_metric_labels(job: FeaturizerJob, active_blocks: int | None) -> list[str]:
    if active_blocks is None:
        return []
    if job.operation == "manifold":
        return [base_fit_label(kind, active_blocks, seed) for seed in (TRAJECTORY_FEATURIZER_SEED, *job.seeds) for kind in KINDS]
    if job.operation == "chain_metrics":
        return [f"{link.label_prefix(active_blocks)}__{kind}" for link in job.links for kind in KINDS]
    return []


def job_geometry_labels(job: FeaturizerJob, active_blocks: int | None) -> list[str]:
    """featurizer_space_geometry/<label>.npz files an FSG job writes: chain links, or the G1 seed-0 fits."""
    if job.operation != FSG_OPERATION or active_blocks is None:
        return []
    if job.links:
        return [f"{link.label_prefix(active_blocks)}__{kind}" for link in job.links for kind in KINDS]
    return [base_fit_label(kind, active_blocks, TRAJECTORY_FEATURIZER_SEED) for kind in KINDS]


@dataclass(frozen=True)
class VolumeState:
    """What the launcher read (read-only) from the results volume. selected_active_blocks is never printed."""
    selected_active_blocks: int | None = None  # sparsity_selection.json of the job's output dir
    fit_labels: frozenset = frozenset()  # labels with both featurizer_states/<label>.pt and fits/<label>.json
    metric_labels: frozenset = frozenset()  # manifold_metrics/<label>.json
    gate_checkpoint_dirs: frozenset = frozenset()  # volume-relative gate checkpoint dirs that exist
    geometry_labels: frozenset = frozenset()  # featurizer_space_geometry/<label>.npz
    swap_labels: frozenset = frozenset()  # swap_metrics/<label>.json (pre-registration 08)


def job_complete(job: FeaturizerJob, state: VolumeState) -> bool:
    if job.operation.startswith("board_"):
        from src.featurizers.board_modal_launch_plan import job_complete as board_job_complete

        return board_job_complete(job, state)
    if job.operation.startswith("p08_"):
        from src.featurizers.prereg08_plan import job_complete as prereg08_job_complete

        return prereg08_job_complete(job, state)
    level = state.selected_active_blocks
    if job.operation.startswith("timing") or level is None:
        return False
    if job.operation == "sweep":
        return all(base_fit_label(kind, level, TRAJECTORY_FEATURIZER_SEED) in state.fit_labels for kind in KINDS)
    if job.operation in ("seeds", "chain_fits"):
        return set(job_fit_labels(job, level)) <= state.fit_labels
    if job.operation == FSG_OPERATION:
        return set(job_geometry_labels(job, level)) <= state.geometry_labels
    return set(job_metric_labels(job, level)) <= state.metric_labels


def required_gate_checkpoint_dirs(job: FeaturizerJob) -> list[str]:
    if job.operation.startswith("board_"):
        from src.featurizers.board_modal_launch_plan import required_run_directories

        return required_run_directories(job)
    if job.operation.startswith("p08_"):
        from src.featurizers.prereg08_plan import required_gate_checkpoint_dirs as prereg08_dirs

        return prereg08_dirs(job)
    if job.operation == "timing_gpu":
        return list(TIMING_GATE_CHECKPOINTS.values())
    if job.operation in ("chain_fits", "chain_metrics", FSG_OPERATION) and not job.smoke_test:
        return [link.checkpoint_dir for link in job.links if link.checkpoint_dir is not None]
    return []


@dataclass(frozen=True)
class LaunchOrder:
    waves: list  # list[list[FeaturizerJob]]: jobs of a wave run in parallel, after every earlier wave
    already_complete: list  # jobs dropped because their outputs are already on the volume
    problems: list  # refusals (out of order, missing checkpoints, blocked)

    @property
    def jobs(self) -> list[FeaturizerJob]:
        return [job for wave in self.waves for job in wave]


def launch_waves(jobs: list[FeaturizerJob]) -> list[list[FeaturizerJob]]:
    ids, done, remaining, waves = {j.job_id for j in jobs}, set(), list(jobs), []
    while remaining:
        wave = [j for j in remaining if all(dep in done or dep not in ids for dep in j.depends_on)]
        if not wave:
            raise ValueError(f"dependency cycle among {[j.job_id for j in remaining]}")
        waves.append(wave)
        done |= {j.job_id for j in wave}
        remaining = [j for j in remaining if j.job_id not in done]
    return waves


def plan_launch_order(selected: list[FeaturizerJob], state: VolumeState, catalog: list[FeaturizerJob]) -> LaunchOrder:
    """Drop complete jobs (never smoke jobs), check each remaining job's dependencies (in this launch, then it
    runs in a later wave; or complete on the volume; else refuse), gate checkpoints, and the G4 block."""
    by_id = {j.job_id: j for j in catalog}
    complete = [j for j in selected if not j.smoke_test and job_complete(j, state)]
    remaining = [j for j in selected if j not in complete]
    remaining_ids = {j.job_id for j in remaining}
    problems = []
    for job in remaining:
        if job.operation == "manifold" and not job.smoke_test and G4_BLOCKED_REASON:
            problems.append(f"{job.job_id}: blocked by {G4_BLOCKED_REASON}")
        for dep in job.depends_on:
            if dep in remaining_ids or job_complete(by_id[dep], state):
                continue
            problems.append(f"{job.job_id} needs {dep} first (out of order): {dep} is neither complete on the "
                            f"volume nor in this launch")
        missing = [d for d in required_gate_checkpoint_dirs(job) if d not in state.gate_checkpoint_dirs]
        if missing:
            problems.append(f"{job.job_id}: gate checkpoint dir(s) missing on the volume: {missing}")
    return LaunchOrder(launch_waves(remaining), complete, problems)


# ----------------------------------------------------------------------------------------- timing profile

@dataclass(frozen=True)
class TimingProfile:
    source: str
    measured: bool
    gpu_container_startup_seconds: float
    cpu_container_startup_seconds: float
    stream_tokens_per_second: float  # GPT-2 to L7 through Gpt2ActivationStream, serving training batches
    cache_tokens_per_second: float  # cache_gpt2_residual_activations to the CPU (held-out set, normaliser sample)
    featurizer_step_seconds: dict  # kind -> {l: seconds per training step at batch 4,096, forward excluded}
    heldout_eval_seconds_per_million_tokens: dict  # kind -> one evaluate_reconstruction per 1M tokens
    gpu_model_load_seconds: dict  # base | lora | full
    cpu_model_load_seconds: dict
    token_set_seconds_per_million_tokens: float
    concept_activation_seconds_cpu: float
    manifold_metrics_seconds_per_featurizer: dict  # kind -> seconds (CPU container, both concepts, full counts)
    volume_commit_seconds: float

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def extrapolated_timing_profile() -> TimingProfile:
    """Section 6.2's assumptions (A100 featurizer steps 5x the M4 GPU's: SAE 323 ms, BSF 186 ms; L7 forward
    100k tokens/s; calendar metrics 1.5 min per featurizer) plus guesses for the rest. Dry estimates only."""
    return TimingProfile(
        source="EXTRAPOLATED (pre-registration 03 section 6.2 assumptions; replace with the timing run)", measured=False,
        gpu_container_startup_seconds=60.0, cpu_container_startup_seconds=30.0,
        stream_tokens_per_second=100_000.0, cache_tokens_per_second=100_000.0,
        featurizer_step_seconds={"batchtopk_sae": {level: 0.323 / 5 for level in ACTIVE_BLOCKS_GRID},
                                 "vanilla_bsf": {level: 0.186 / 5 for level in ACTIVE_BLOCKS_GRID}},
        heldout_eval_seconds_per_million_tokens={kind: 5.0 for kind in KINDS},
        gpu_model_load_seconds={"base": 15.0, "lora": 20.0, "full": 25.0},
        cpu_model_load_seconds={"base": 15.0, "lora": 20.0, "full": 25.0},
        token_set_seconds_per_million_tokens=10.0, concept_activation_seconds_cpu=30.0,
        manifold_metrics_seconds_per_featurizer={kind: 90.0 for kind in KINDS}, volume_commit_seconds=2.0,
    )


MINIMUM_STARTUP_SECONDS = 20.0


def timing_profile_from_timing_run(record: dict, source: str) -> TimingProfile:
    """The cost-model inputs from a timing-run record (modal_apps/run_featurizers_on_modal.py --timing-run).
    The streaming end-to-end step at l = 16 checks the additive model step + B / r_stream: any excess is added to
    every l's step time of that kind (conservative)."""
    if record.get("kind") != "featurizer_timing_run":
        raise ValueError(f"not a featurizer timing-run record: kind={record.get('kind')!r}")
    gpu, cpu, local = record["gpu"], record["cpu"], record["local"]
    stream_tps = gpu["stream"]["tokens"] / gpu["stream"]["seconds"]
    steps = {kind: {int(level): float(seconds) for level, seconds in by_level.items()}
             for kind, by_level in gpu["featurizer_step_seconds"].items()}
    reference_level = int(TIMING_RUN_SETTINGS["end_to_end_active_blocks"])
    for kind in KINDS:
        excess = float(gpu["end_to_end_stream_step_seconds"][kind]) - (steps[kind][reference_level] + BATCH_SIZE / stream_tps)
        if excess > 0:
            steps[kind] = {level: seconds + excess for level, seconds in steps[kind].items()}
    eval_millions = gpu["heldout_eval_tokens"] / 1e6
    return TimingProfile(
        source=source, measured=True,
        gpu_container_startup_seconds=max(MINIMUM_STARTUP_SECONDS, local["gpu_job_wall_clock_seconds"] - gpu["container_seconds"]),
        cpu_container_startup_seconds=max(MINIMUM_STARTUP_SECONDS, local["cpu_job_wall_clock_seconds"] - cpu["container_seconds"]),
        stream_tokens_per_second=stream_tps,
        cache_tokens_per_second=gpu["heldout_cache"]["tokens"] / gpu["heldout_cache"]["seconds"],
        featurizer_step_seconds=steps,
        heldout_eval_seconds_per_million_tokens={k: float(s) / eval_millions for k, s in gpu["heldout_eval_seconds"].items()},
        gpu_model_load_seconds={k: float(v) for k, v in gpu["model_load_seconds"].items()},
        cpu_model_load_seconds={k: float(v) for k, v in cpu["model_load_seconds"].items()},
        token_set_seconds_per_million_tokens=gpu["token_sets"]["seconds"] / (gpu["token_sets"]["tokens"] / 1e6),
        concept_activation_seconds_cpu=float(cpu["concept_activation_seconds"]),
        manifold_metrics_seconds_per_featurizer={k: float(v) for k, v in cpu["manifold_metrics_seconds"].items()},
        volume_commit_seconds=float(gpu["volume_commit_seconds"]),
    )


# ----------------------------------------------------------------------------------------- cost model

def heldout_evaluations_per_fit(steps: int) -> int:
    """train_featurizer evaluates every max(1, steps // 10) steps except at the last step, then once at the end;
    fit_one evaluates once more (scripts/train_featurizers_on_gpt2.py)."""
    eval_every = max(1, steps // 10)
    return len(range(eval_every, steps, eval_every)) + 2


def fit_seconds(profile: TimingProfile, kind: str, active_blocks: int, tokens: int, require_streaming: bool = True) -> float:
    if require_streaming and tokens * D_MODEL * 4 / 1e9 <= MAX_IN_MEMORY_GB:
        raise ValueError("the cost model assumes streamed training activations (tokens above the in-memory limit)")
    steps = max(1, tokens // BATCH_SIZE)
    per_step = profile.featurizer_step_seconds[kind][active_blocks] + BATCH_SIZE / profile.stream_tokens_per_second
    return (NORMALIZER_SAMPLE_ROWS / profile.cache_tokens_per_second + steps * per_step
            + heldout_evaluations_per_fit(steps) * profile.heldout_eval_seconds_per_million_tokens[kind] * HELDOUT_TOKENS / 1e6
            + profile.volume_commit_seconds)


def slowest_fit_seconds(profile: TimingProfile, kind: str, tokens: int) -> float:
    """A fit at the selected l, priced at the slowest l of the grid (the estimate never reads the selection)."""
    return max(fit_seconds(profile, kind, level, tokens) for level in ACTIVE_BLOCKS_GRID)


def _gpu_model_stage_seconds(profile: TimingProfile, model_type: str) -> float:
    return profile.gpu_model_load_seconds[model_type] + HELDOUT_TOKENS / profile.cache_tokens_per_second


def job_typical_seconds(job: FeaturizerJob, profile: TimingProfile) -> float:
    if job.operation.startswith("board_"):
        from src.featurizers.board_modal_launch_plan import job_typical_seconds as board_seconds

        return board_seconds(job, profile)
    if job.operation.startswith("p08_"):
        from src.featurizers.prereg08_plan import job_typical_seconds as prereg08_seconds

        return prereg08_seconds(job, profile)
    if job.smoke_test:
        return float(SMOKE_JOB_TYPICAL_SECONDS)
    if job.operation in TIMING_TYPICAL_SECONDS:
        return float(TIMING_TYPICAL_SECONDS[job.operation])
    if job.operation == "sweep":
        token_file = (BASE_TRAIN_TOKENS + HELDOUT_TOKENS) / 1e6 * profile.token_set_seconds_per_million_tokens
        fits = sum(fit_seconds(profile, kind, level, BASE_TRAIN_TOKENS) for level in job.active_blocks_grid for kind in KINDS)
        return profile.gpu_container_startup_seconds + token_file + _gpu_model_stage_seconds(profile, "base") + fits
    if job.operation == "seeds":
        fits = len(job.seeds) * sum(slowest_fit_seconds(profile, kind, BASE_TRAIN_TOKENS) for kind in KINDS)
        return profile.gpu_container_startup_seconds + _gpu_model_stage_seconds(profile, "base") + fits
    if job.operation == "chain_fits":
        per_link_fits = sum(slowest_fit_seconds(profile, kind, CHECKPOINT_TRAIN_TOKENS) for kind in KINDS)
        return profile.gpu_container_startup_seconds + sum(
            _gpu_model_stage_seconds(profile, link.model_type) + per_link_fits for link in job.links)
    metrics_per_pair = sum(profile.manifold_metrics_seconds_per_featurizer[kind] for kind in KINDS)
    if job.operation == "manifold":
        return (profile.cpu_container_startup_seconds + profile.cpu_model_load_seconds["base"]
                + profile.concept_activation_seconds_cpu + (1 + len(job.seeds)) * metrics_per_pair)
    if job.operation == "chain_metrics":
        return profile.cpu_container_startup_seconds + sum(
            profile.cpu_model_load_seconds[link.model_type] + profile.concept_activation_seconds_cpu + metrics_per_pair
            for link in job.links)
    if job.operation == FSG_OPERATION:
        model_types = [link.model_type for link in job.links] or ["base"]
        return profile.cpu_container_startup_seconds + sum(
            profile.cpu_model_load_seconds[model_type] + profile.concept_activation_seconds_cpu + len(KINDS) * FSG_SECONDS_PER_FIT
            for model_type in model_types)
    raise ValueError(f"no cost model for operation {job.operation!r}")


def predicted_timing_checkpoint_stage_seconds(profile: TimingProfile, model_type: str) -> float:
    """The cost model's prediction for one of the timing run's checkpoint stages (load, held-out cache, one
    streamed warm-started fit per kind at l = 16): compared with the measured stage time as a model check."""
    level, tokens = int(TIMING_RUN_SETTINGS["end_to_end_active_blocks"]), int(TIMING_RUN_SETTINGS["checkpoint_fit_tokens"])
    return _gpu_model_stage_seconds(profile, model_type) + sum(
        fit_seconds(profile, kind, level, tokens, require_streaming=False) for kind in KINDS)


def job_timeout_seconds(job: FeaturizerJob, profile: TimingProfile) -> int:
    """The Modal timeout of the job = its worst case (smoke and timing jobs: fixed caps)."""
    if job.operation.startswith("board_"):
        from src.featurizers.board_modal_launch_plan import job_timeout_seconds as board_timeout

        return board_timeout(job, profile)
    if job.operation.startswith("p08_"):
        from src.featurizers.prereg08_plan import job_timeout_seconds as prereg08_timeout

        return prereg08_timeout(job, profile)
    if job.smoke_test:
        return SMOKE_JOB_TIMEOUT_SECONDS
    if job.operation in TIMING_TIMEOUT_SECONDS:
        return TIMING_TIMEOUT_SECONDS[job.operation]
    return 60 * math.ceil((WORST_CASE_FACTOR * job_typical_seconds(job, profile) + WORST_CASE_MARGIN_SECONDS) / 60)


@dataclass(frozen=True)
class JobEstimate:
    job: FeaturizerJob
    typical_seconds: float
    worst_case_seconds: int  # = the Modal timeout

    @property
    def usd_per_second(self) -> float:
        return RESOURCES[self.job.resource].usd_per_second

    @property
    def typical_usd(self) -> float:
        return self.typical_seconds * self.usd_per_second

    @property
    def worst_case_usd(self) -> float:
        return self.worst_case_seconds * self.usd_per_second

    def to_dict(self) -> dict:
        return {"job_id": self.job.job_id, "resource": self.job.resource, "typical_seconds": round(self.typical_seconds, 1),
                "worst_case_seconds": self.worst_case_seconds, "usd_per_second": self.usd_per_second,
                "typical_usd": round(self.typical_usd, 4), "worst_case_usd": round(self.worst_case_usd, 4)}


def estimate_jobs(jobs: list[FeaturizerJob], profile: TimingProfile) -> list[JobEstimate]:
    return [JobEstimate(job, job_typical_seconds(job, profile), job_timeout_seconds(job, profile)) for job in jobs]


def total_usd(estimates: list[JobEstimate], worst_case: bool = True) -> float:
    return round(sum(e.worst_case_usd if worst_case else e.typical_usd for e in estimates), 2)


def estimate_summary_by_block(estimates: list[JobEstimate]) -> dict:
    blocks: dict[str, dict] = {}
    for estimate in estimates:
        entry = blocks.setdefault(estimate.job.block, {"jobs": 0, "fits": 0, "links": 0, "gpu_minutes": 0.0, "cpu_minutes": 0.0,
                                                       "typical_usd": 0.0, "worst_case_usd": 0.0})
        entry["jobs"] += 1
        entry["fits"] += estimate.job.num_fits
        entry["links"] += len(estimate.job.links) if estimate.job.operation == "chain_fits" else 0
        entry[f"{estimate.job.resource}_minutes"] += estimate.typical_seconds / 60
        entry["typical_usd"] += estimate.typical_usd
        entry["worst_case_usd"] += estimate.worst_case_usd
    return blocks


def estimate_lines(estimates: list[JobEstimate]) -> list[str]:
    """Per-job lines and the TYPICAL / WORST-CASE totals (timings and costs only; no metric values)."""
    lines = []
    for e in estimates:
        resources = RESOURCES[e.job.resource]
        lines.append(f"  {e.job.job_id:<40} {resources.gpu or 'cpu-only':<9} {resources.cpu_cores:g} cores "
                     f"{resources.memory_gib} GiB  fits={e.job.num_fits:<3} links={len(e.job.links):<2} "
                     f"typical {e.typical_seconds / 60:6.1f} min ${e.typical_usd:6.2f}  "
                     f"worst case (= timeout) {e.worst_case_seconds / 60:6.1f} min ${e.worst_case_usd:6.2f}")
    lines.append(f"TYPICAL ESTIMATE:    ${total_usd(estimates, worst_case=False):.2f}")
    lines.append(f"WORST-CASE ESTIMATE: ${total_usd(estimates):.2f}  (every job runs to its timeout) "
                 f"<- --confirm-estimate-usd and the budget guard use this")
    return lines


def confirmation_matches_estimate(confirm_estimate_usd: float, worst_case_total_usd: float) -> bool:
    return worst_case_total_usd > 0 and round(confirm_estimate_usd * 100) == round(worst_case_total_usd * 100)
