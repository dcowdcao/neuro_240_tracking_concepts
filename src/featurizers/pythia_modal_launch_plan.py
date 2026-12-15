"""Jobs and cost estimates for pre-registration 06 on Modal (SAEs and BSFs at every Pythia-160m checkpoint).

Pure Python (no Modal import), so the job list and the cost model are unit-tested. The launcher is
modal_apps/run_pythia_featurizers_on_modal.py.

Jobs (pre-registration 06, section 3.3)
  P1_sweep   GPU  final checkpoint, l in {8, 16, 32}, SAE + BSF, 30M tokens          -> sparsity_selection.json
  P3_seeds   GPU  final checkpoint, featurizer seeds 1 and 2, selected l, 30M tokens  (needs P1)
  P4_chain   GPU  153 warm-started links, backward in training time, 5M tokens each   (needs P1)
  P5_cold    GPU  cold-start fits at steps 0, 512, 4000, 10000, 30M tokens            (needs P1)
  P6_null    GPU  10 warm-started links on the unchanged final checkpoint             (needs P1)
  METRICS    CPU  manifold metrics of every saved fit that has none yet (one container call per few fits)

Cost model. Step times come from the measured A100-40GB timing run of pre-registration 03
(results/featurizers_gpt2_timing/timing_run.json): GPT-2 small and Pythia-160m have the same width (768) and
depth, and the featurizers are identical, so its per-step times are used for Pythia until a Pythia run's own
timings are recorded. A fit's time = steps x (featurizer step + forward to L7) + held-out evaluations.
  typical     the selected l once the sweep has written it (else l = 16, the middle of the grid), measured overheads
  worst case  the selected l (else l = 32, the slowest level), larger overheads and a 1.25x margin; this is each
              job's Modal timeout, so the GPU cost of a launch cannot exceed the worst-case total.
The selected l is chosen from held-out reconstruction only (pre-registration 03 section 3), so reading it for a time
estimate reveals nothing about a manifold metric.
Prices: src/utils/modal_budget_guard.py (A100-40GB, CPU core and GiB per second).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from src.utils.modal_budget_guard import (
    A100_40GB_USD_PER_SECOND,
    CPU_USD_PER_PHYSICAL_CORE_SECOND,
    MEMORY_USD_PER_GIB_SECOND,
)

KINDS = ("batchtopk_sae", "vanilla_bsf")
ACTIVE_BLOCKS_GRID = (8, 16, 32)
TYPICAL_ACTIVE_BLOCKS, SLOWEST_ACTIVE_BLOCKS = 16, 32
BATCH_SIZE = 4096
FULL_FIT_TOKENS, CHECKPOINT_FIT_TOKENS = 30_000_000, 5_000_000
NUM_CHAIN_LINKS, NUM_NULL_LINKS = 153, 10
NUM_EXTRA_SEEDS, NUM_COLD_START_STEPS = 2, 4
HELDOUT_EVALUATIONS_PER_FIT = 11  # 10 during training + the final one
WORST_CASE_MARGIN = 1.25
MINIMUM_STEP_SECONDS = 0.002  # the timing run's shortest level measured about 0 (noise); never estimate below this
# Per checkpoint, besides the fits: download from Hugging Face, load, cache 1M held-out activations, manifold points.
CHECKPOINT_OVERHEAD_SECONDS_TYPICAL, CHECKPOINT_OVERHEAD_SECONDS_WORST = 60.0, 150.0
TOKEN_FILE_BUILD_SECONDS_TYPICAL, TOKEN_FILE_BUILD_SECONDS_WORST = 180.0, 900.0  # stream + tokenize 31M tokens
CONTAINER_START_SECONDS = 120.0
METRICS_SECONDS_PER_FIT_TYPICAL, METRICS_SECONDS_PER_FIT_WORST = 90.0, 300.0
METRICS_FITS_PER_CALL = 4

GPU_CONTAINER = {"gpu": "A100-40GB", "cpu_cores": 2.0, "memory_gib": 16}
CPU_CONTAINER = {"cpu_cores": 2.0, "memory_gib": 6}
GPU_CONTAINER_USD_PER_SECOND = (A100_40GB_USD_PER_SECOND + GPU_CONTAINER["cpu_cores"] * CPU_USD_PER_PHYSICAL_CORE_SECOND
                                + GPU_CONTAINER["memory_gib"] * MEMORY_USD_PER_GIB_SECOND)
CPU_CONTAINER_USD_PER_SECOND = (CPU_CONTAINER["cpu_cores"] * CPU_USD_PER_PHYSICAL_CORE_SECOND
                                + CPU_CONTAINER["memory_gib"] * MEMORY_USD_PER_GIB_SECOND)

BUDGET_ITEM, SMOKE_BUDGET_ITEM = "pythia_sae_bsf", "smoke"
GPU_JOB_IDS = ("P1_sweep", "P3_seeds", "P4_chain", "P5_cold", "P6_null")
JOBS_NEEDING_THE_SWEEP = ("P3_seeds", "P4_chain", "P5_cold", "P6_null")
METRICS_JOB_ID = "METRICS"
STAGE_OF_JOB = {"P1_sweep": "sweep", "P3_seeds": "seeds", "P4_chain": "chain", "P5_cold": "cold", "P6_null": "null"}


@dataclass(frozen=True)
class TimingProfile:
    """Seconds per featurizer step by kind and level, forward seconds per step, seconds per held-out evaluation."""

    featurizer_step_seconds: dict  # {kind: {level: seconds}}
    forward_seconds_per_step: float
    heldout_evaluation_seconds: dict  # {kind: seconds}
    source: str


def timing_profile_from_gpt2_timing_run(timing_run: dict, source: str) -> TimingProfile:
    gpu = timing_run["gpu"]
    featurizer = {kind: {int(level): max(MINIMUM_STEP_SECONDS, float(seconds)) for level, seconds in levels.items()}
                  for kind, levels in gpu["featurizer_step_seconds"].items()}
    measured_level = int(gpu["settings"]["end_to_end_active_blocks"])
    forward = max(float(gpu["end_to_end_stream_step_seconds"][kind]) - featurizer[kind][measured_level] for kind in KINDS)
    return TimingProfile(featurizer, max(MINIMUM_STEP_SECONDS, forward),
                         {kind: float(gpu["heldout_eval_seconds"][kind]) for kind in KINDS}, source)


def fit_seconds(profile: TimingProfile, kind: str, active_blocks: int, num_tokens: int) -> float:
    steps = max(1, num_tokens // BATCH_SIZE)
    return (steps * (profile.featurizer_step_seconds[kind][active_blocks] + profile.forward_seconds_per_step)
            + HELDOUT_EVALUATIONS_PER_FIT * profile.heldout_evaluation_seconds[kind])


def pair_seconds(profile: TimingProfile, active_blocks: int, num_tokens: int) -> float:
    return sum(fit_seconds(profile, kind, active_blocks, num_tokens) for kind in KINDS)


@dataclass(frozen=True)
class JobEstimate:
    job_id: str
    resource: str  # "gpu" | "cpu"
    typical_seconds: float
    worst_case_seconds: int  # the Modal timeout of the job (per container call for METRICS)
    typical_usd: float
    worst_case_usd: float
    container_calls: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def _gpu_estimate(job_id: str, typical_seconds: float, worst_seconds: float) -> JobEstimate:
    typical = typical_seconds + CONTAINER_START_SECONDS
    worst = int(round(worst_seconds * WORST_CASE_MARGIN + CONTAINER_START_SECONDS))
    return JobEstimate(job_id, "gpu", typical, worst, typical * GPU_CONTAINER_USD_PER_SECOND,
                       worst * GPU_CONTAINER_USD_PER_SECOND)


def estimate_gpu_job(job_id: str, profile: TimingProfile, num_chain_links: int = NUM_CHAIN_LINKS,
                     selected_active_blocks: int | None = None) -> JobEstimate:
    """selected_active_blocks: the sweep's selected l if it is already on the volume (jobs after the sweep use it)."""
    typical_level = selected_active_blocks if selected_active_blocks is not None else TYPICAL_ACTIVE_BLOCKS
    worst_level = selected_active_blocks if selected_active_blocks is not None else SLOWEST_ACTIVE_BLOCKS
    overhead, overhead_worst = CHECKPOINT_OVERHEAD_SECONDS_TYPICAL, CHECKPOINT_OVERHEAD_SECONDS_WORST
    if job_id == "P1_sweep":
        fits = sum(pair_seconds(profile, level, FULL_FIT_TOKENS) for level in ACTIVE_BLOCKS_GRID)
        return _gpu_estimate(job_id, TOKEN_FILE_BUILD_SECONDS_TYPICAL + overhead + fits,
                             TOKEN_FILE_BUILD_SECONDS_WORST + overhead_worst + fits)
    if job_id == "P3_seeds":
        return _gpu_estimate(job_id, overhead + NUM_EXTRA_SEEDS * pair_seconds(profile, typical_level, FULL_FIT_TOKENS),
                             overhead_worst + NUM_EXTRA_SEEDS * pair_seconds(profile, worst_level, FULL_FIT_TOKENS))
    if job_id == "P5_cold":
        return _gpu_estimate(
            job_id, NUM_COLD_START_STEPS * (overhead + pair_seconds(profile, typical_level, FULL_FIT_TOKENS)),
            NUM_COLD_START_STEPS * (overhead_worst + pair_seconds(profile, worst_level, FULL_FIT_TOKENS)))
    if job_id in ("P4_chain", "P6_null"):
        links = num_chain_links if job_id == "P4_chain" else NUM_NULL_LINKS
        return _gpu_estimate(job_id, links * (overhead + pair_seconds(profile, typical_level, CHECKPOINT_FIT_TOKENS)),
                             links * (overhead_worst + pair_seconds(profile, worst_level, CHECKPOINT_FIT_TOKENS)))
    raise ValueError(f"unknown GPU job {job_id!r}; choose from {GPU_JOB_IDS}")


def estimate_metrics_job(num_fits: int) -> JobEstimate:
    calls = max(1, -(-num_fits // METRICS_FITS_PER_CALL))
    per_call_worst = int(METRICS_FITS_PER_CALL * METRICS_SECONDS_PER_FIT_WORST + CONTAINER_START_SECONDS)
    typical = num_fits * METRICS_SECONDS_PER_FIT_TYPICAL + calls * 30.0
    return JobEstimate(METRICS_JOB_ID, "cpu", typical, per_call_worst, typical * CPU_CONTAINER_USD_PER_SECOND,
                       calls * per_call_worst * CPU_CONTAINER_USD_PER_SECOND, container_calls=calls)


def num_fits_with_metrics(job_ids: list[str], num_chain_links: int = NUM_CHAIN_LINKS) -> int:
    """Fits whose manifold metrics are computed: the selected level only at the final checkpoint (seeds 0, 1, 2)."""
    per_job = {"P1_sweep": 2, "P3_seeds": 2 * NUM_EXTRA_SEEDS, "P4_chain": 2 * num_chain_links,
               "P5_cold": 2 * NUM_COLD_START_STEPS, "P6_null": 2 * NUM_NULL_LINKS}
    return sum(per_job[job_id] for job_id in job_ids)


def select_job_ids(pattern: str) -> list[str]:
    """'' -> every GPU job in order; else a comma-separated subset, returned in the canonical order."""
    if not pattern.strip():
        return list(GPU_JOB_IDS)
    requested = [name.strip() for name in pattern.split(",") if name.strip()]
    unknown = [name for name in requested if name not in GPU_JOB_IDS and name != METRICS_JOB_ID]
    if unknown:
        raise ValueError(f"unknown job(s) {unknown}; choose from {GPU_JOB_IDS + (METRICS_JOB_ID,)}")
    return [job_id for job_id in GPU_JOB_IDS if job_id in requested]


def launch_waves(job_ids: list[str]) -> list[list[str]]:
    """The sweep first (it writes the sparsity selection), then every other selected job in parallel."""
    first = [job_id for job_id in job_ids if job_id == "P1_sweep"]
    rest = [job_id for job_id in job_ids if job_id != "P1_sweep"]
    return [wave for wave in (first, rest) if wave]


def order_problems(job_ids: list[str], sweep_complete_on_volume: bool) -> list[str]:
    if sweep_complete_on_volume or "P1_sweep" in job_ids:
        return []
    return [f"{job_id} needs the sparsity selection: launch P1_sweep first or in the same launch"
            for job_id in job_ids if job_id in JOBS_NEEDING_THE_SWEEP]


def total_usd(estimates: list[JobEstimate], worst_case: bool = True) -> float:
    return round(sum(e.worst_case_usd if worst_case else e.typical_usd for e in estimates), 2)


def estimate_lines(estimates: list[JobEstimate]) -> list[str]:
    lines = []
    for e in estimates:
        calls = f" x {e.container_calls} calls" if e.container_calls > 1 else ""
        lines.append(f"  {e.job_id:<9} {e.resource.upper()}  typical {e.typical_seconds / 60:7.1f} min ${e.typical_usd:6.2f}   "
                     f"worst case (timeout) {e.worst_case_seconds / 60:7.1f} min{calls} ${e.worst_case_usd:6.2f}")
    lines.append(f"  TYPICAL total ${total_usd(estimates, worst_case=False):.2f}; WORST-CASE total ${total_usd(estimates):.2f}")
    return lines


def confirmation_matches_estimate(confirmed_usd: float, worst_case_usd: float) -> bool:
    return abs(confirmed_usd - worst_case_usd) < 0.005
