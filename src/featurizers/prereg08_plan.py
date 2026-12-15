"""Pre-registration 08 (featurizer training improvements; docs/preregistration/08_featurizer_training_improvements.md):
the configuration grid, the Modal jobs and their cost. Pure Python (no Modal, no torch), like modal_launch_plan.py,
whose FeaturizerJob, cost conventions and launch-order machinery it reuses.

Grid (featurizer seed 0; base GPT-2 L7; 30M tokens; recipe of pre-registration 03 otherwise):
  family SAE: BatchTopK SAE, 6,144 latents, k in {24, 48} x data {owt, cal5} + k = 96 owt (reference);
              Matryoshka BatchTopK SAE (SAELens), 6,144 latents, k = 48, owt only (one fit: budget)
  family BSF: Vanilla BSF block size 3 (2,048 blocks), l in {8, 16} (24, 48 dims) x data + l = 32 owt (reference);
              Vanilla BSF block size 2 (3,072 blocks), l in {12, 24} (24, 48 dims) x data
  owt = pure OpenWebText (the pre-registration 03 token file); cal5 = the same with 5% calendar sentences
  (src/data/calendar_enrichment_sentences.py). The six pure-OpenWebText BatchTopK / block-3 configurations at 24,
  48 and 96 active dimensions ARE pre-registration 03's G1 fits (featurizer seed 0): reused, not refitted.
  -> 15 configurations, 9 new 30M-token fits (stage 1). The 13 at 24 or 48 active dimensions are the CANDIDATES
  (scored on goals a, b and c, ranked by the decision table); the two at 96 (pre-registration 03's selected
  configurations) are REFERENCES, scored on goals a and b only (their swap tracking is pre-registration 03's).
Swap tracking (goal c): one warm-start link per candidate from its base fit to each of six gate checkpoints
(the best_step of the four April-August seed-0 treatments; the final step of the two real-calendar month
controls), on the first 5M tokens of the configuration's own training set (1,220 steps): 78 link fits.
Stage 2 (training tokens, a separate launch after the stage-1 decision): the stage-1 overall winner (a candidate)
refitted on 100M tokens (featurizer seed 0, same data variant), with its metrics and six swap links.

Jobs, stage 1: P08_fit__sae_family and P08_fit__bsf_family (GPU, 2), P08_metrics__<kind group> (CPU, 4),
P08_links__<three checkpoints> (GPU, 2: three checkpoint models each, all 13 candidates per model, activations
cached once in GPU memory per data variant), P08_swap__<three checkpoints> (CPU, 2). Stage 2: P08S2_tokens (CPU),
P08S2_fit (GPU), P08S2_metrics (CPU), P08S2_links (GPU, six checkpoints), P08S2_swap (CPU). At most 2 GPU
containers at once (account limit 8).

Cost model (seconds; profile = the committed timing run; assumptions flagged in STEP_TIME_ASSUMPTIONS):
  base fit  = N_norm / r_cache + S * (t_step + B / r_stream) + E(S) * t_eval + t_commit, S = 7,324
  link fit  = S * t_step + 2 * t_eval + t_commit (activations in GPU memory; held-out FVU at the end only),
              S = 1,220; per checkpoint also t_load + H / r_cache + (one 5M-token cache per data variant) / r_cache
  metrics   = per configuration METRICS_FACTOR_256 x the measured 64-unit metric time + t_selectivity
  swap      = per configuration SWAP_SECONDS_PER_CONFIGURATION (capture at 256 units + reconstructions; assumed)
  worst case = timeout = 60 * ceil((1.5 * typical + 180 s) / 60), as pre-registration 03.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

from src.featurizers.modal_launch_plan import (
    BASE_TRAIN_TOKENS,
    BATCH_SIZE,
    BUDGET_ITEM,
    CHECKPOINT_TRAIN_TOKENS,
    G5_TREATMENT_CHAINS,
    CONTROL_CHAINS,
    HELDOUT_TOKENS,
    NORMALIZER_SAMPLE_ROWS,
    OUTPUT_DIR as PREREG03_OUTPUT_DIR,
    SMOKE_BUDGET_ITEM,
    SMOKE_JOB_TIMEOUT_SECONDS,
    SMOKE_JOB_TYPICAL_SECONDS,
    TimingProfile,
    WORST_CASE_FACTOR,
    WORST_CASE_MARGIN_SECONDS,
    ChainLink,
    FeaturizerJob,
    gate_checkpoint_dir,
    gate_run_model_type,
    heldout_evaluations_per_fit,
    short_run_name,
)

EXPERIMENT = "prereg08"
OUTPUT_DIR = "featurizers_gpt2_prereg08"
SMOKE_OUTPUT_DIR = "featurizers_gpt2_prereg08_SMOKE_TEST"
MAX_UNITS = 256  # goal a: greedy capture limit (pre-registration 03 used 64; censored for our featurizers)
NOT_REACHED_UNITS = MAX_UNITS + 1
FEATURIZER_SEED = 0
DATA_VARIANTS = ("owt", "cal5")
MATRYOSHKA_WIDTHS = (192, 768, 3072, 6144)  # DECISION AT FREEZE (placeholder): 4 nested levels, x4 apart
P08_OPERATIONS = ("p08_tokens", "p08_fit", "p08_metrics", "p08_links", "p08_swap")
STAGE2_TRAIN_TOKENS = 100_000_000  # the tokens factor (stage 2)
LINK_CHECKPOINTS_PER_JOB = 3  # 2 GPU link jobs (treatments T-lora4/16/64 | T-full + the two controls)
LINK_HELDOUT_EVALUATIONS = 2  # end of training + fit record (no intermediate held-out curve for 5M-token links)
STAGE2_TOKEN_FILE_SECONDS_PER_MILLION = None  # measured: profile.token_set_seconds_per_million_tokens

# Goal c checkpoints (decisions 6 and 7 of pre-registration 03): the April-August seed-0 treatments at best_step
# and the two real-calendar MONTH controls at their final step (= their matched treatment's best_step).
SWAP_TREATMENT_CHECKPOINTS = {run: step for run, step in G5_TREATMENT_CHAINS.items() if "__april_august__" in run}
SWAP_CONTROL_CHECKPOINTS = {run: step for run, step in CONTROL_CHAINS.items() if "__months__" in run}
SWAP_ARM, SWAP_PAIR = "april_august", (3, 7)

# Unmeasured step times, derived from the measured ones (flagged in the pre-registration, section 6).
BSF_BLOCK2_STEP_FACTOR = 1.25  # 3,072 blocks of 2 vs 2,048 of 3 at the same active dimensions
MATRYOSHKA_STEP_FACTOR = 1.5  # four nested decodes and losses per step vs one
SAE_SMALL_K_FLOOR_LEVEL = 16  # the measured k = 24 (l = 8) SAE step is negative timing noise (Amendment 1 of 03)
METRICS_FACTOR_256 = 1.5  # capture to 256 instead of 64 units (the circle tests, unchanged, dominate)
SELECTIVITY_SECONDS = 5.0
SWAP_SECONDS_PER_CONFIGURATION = 40.0  # months capture to 256 units (both methods) + restricted reconstructions
ENRICHED_TOKEN_FILE_SECONDS = 60.0  # tokenizing 11,811 sequences of calendar sentences + writing the file
STEP_TIME_ASSUMPTIONS = (
    f"BSF block size 2: {BSF_BLOCK2_STEP_FACTOR} x the measured block-3 step at the same active dimensions",
    f"Matryoshka SAE: {MATRYOSHKA_STEP_FACTOR} x the measured BatchTopK step at the same k",
    f"BatchTopK k = 24: the measured k = 48 step (the k = 24 measurement is negative noise)",
    f"metrics at 256 units: {METRICS_FACTOR_256} x the measured 64-unit metric time, + {SELECTIVITY_SECONDS} s selectivity",
    f"swap readout: {SWAP_SECONDS_PER_CONFIGURATION} s per configuration and checkpoint (months capture + reconstructions)",
)


@dataclass(frozen=True)
class Prereg08Config:
    config_id: str
    family: str  # sae | bsf (the decision picks one best configuration per family)
    kind: str  # batchtopk_sae | matryoshka_batchtopk_sae | vanilla_bsf
    num_units: int
    active_units: float  # SAE k (mean active latents) or BSF l (active blocks)
    unit_size: int
    data: str  # owt | cal5
    matryoshka_widths: tuple[int, ...] | None = None
    reuse_label: str | None = None  # pre-registration 03 G1 fit used as is (featurizers_gpt2/)
    group: str = ""  # fit group (one GPU job per group of new fits)
    train_tokens: int = BASE_TRAIN_TOKENS

    @property
    def role(self) -> str:
        """candidate (ranked; goals a, b, c) or reference (96 active dimensions; goals a and b only)."""
        return "reference" if self.active_dimensions == 96 else "candidate"

    @property
    def active_dimensions(self) -> int:
        return int(round(self.active_units * self.unit_size))

    @property
    def label(self) -> str:
        return f"p08__{self.config_id}__seed{FEATURIZER_SEED}"

    @property
    def measured_level(self) -> int:
        """The pre-registration 03 sparsity level (l = active dimensions / 3) whose measured step time applies."""
        return self.active_dimensions // 3

    def to_dict(self) -> dict:
        payload = dataclasses.asdict(self)
        payload.update(label=self.label, active_dimensions=self.active_dimensions)
        return payload


def configurations(smoke: bool = False) -> list[Prereg08Config]:
    if smoke:  # tiny versions of every kind / block size / data variant (no reuse; results are not data)
        return [Prereg08Config("sae_k6_owt", "sae", "batchtopk_sae", 96, 6.0, 1, "owt", group="smoke"),
                Prereg08Config("sae_k6_cal5", "sae", "batchtopk_sae", 96, 6.0, 1, "cal5", group="smoke"),
                Prereg08Config("msae_k6_owt", "sae", "matryoshka_batchtopk_sae", 96, 6.0, 1, "owt", (12, 48, 96), group="smoke"),
                Prereg08Config("bsf3_l2_owt", "bsf", "vanilla_bsf", 32, 2, 3, "owt", group="smoke"),
                Prereg08Config("bsf3_l2_cal5", "bsf", "vanilla_bsf", 32, 2, 3, "cal5", group="smoke"),
                Prereg08Config("bsf2_l3_owt", "bsf", "vanilla_bsf", 48, 3, 2, "owt", group="smoke")]
    configs = []
    for k in (24, 48, 96):
        for data in DATA_VARIANTS:
            if k == 96 and data == "cal5":
                continue  # 96 dimensions: pure-OpenWebText reference only
            reuse = f"base__batchtopk_sae__l{k // 3}__seed0" if data == "owt" else None
            configs.append(Prereg08Config(f"sae_k{k}_{data}", "sae", "batchtopk_sae", 6144, float(k), 1, data,
                                          reuse_label=reuse, group="" if reuse else "sae_family"))
    configs.append(Prereg08Config("msae_k48_owt", "sae", "matryoshka_batchtopk_sae", 6144, 48.0, 1, "owt",
                                  MATRYOSHKA_WIDTHS, group="sae_family"))
    for level in (8, 16, 32):
        for data in DATA_VARIANTS:
            if level == 32 and data == "cal5":
                continue
            reuse = f"base__vanilla_bsf__l{level}__seed0" if data == "owt" else None
            configs.append(Prereg08Config(f"bsf3_l{level}_{data}", "bsf", "vanilla_bsf", 2048, level, 3, data,
                                          reuse_label=reuse, group="" if reuse else "bsf_family"))
    for level in (12, 24):
        for data in DATA_VARIANTS:
            configs.append(Prereg08Config(f"bsf2_l{level}_{data}", "bsf", "vanilla_bsf", 3072, level, 2, data, group="bsf_family"))
    return configs


def stage2_configuration(winner: Prereg08Config) -> Prereg08Config:
    """The tokens factor: the stage-1 winner on 100M tokens (same everything else; a new fit, never a reuse)."""
    return dataclasses.replace(winner, config_id=f"{winner.config_id}_t100m", reuse_label=None, group="stage2",
                               train_tokens=STAGE2_TRAIN_TOKENS)


def config_by_id(smoke: bool = False) -> dict[str, Prereg08Config]:
    configs = configurations(smoke)
    configs += [stage2_configuration(config) for config in list(configs)]
    return {config.config_id: config for config in configs}


def swap_checkpoints(smoke: bool = False) -> list[dict]:
    """[{run, step, checkpoint_dir, model_type, role}] for goal c (smoke: the B = 0 LoRA of the smoke dir)."""
    if smoke:
        return [{"run": "smoke_run", "step": 100, "role": "treatment", "model_type": "lora",
                 "checkpoint_dir": f"{SMOKE_OUTPUT_DIR}/smoke_run/checkpoint_weights/step00100"}]
    rows = [{"run": run, "step": step, "role": "treatment"} for run, step in SWAP_TREATMENT_CHECKPOINTS.items()]
    rows += [{"run": run, "step": step, "role": "control"} for run, step in SWAP_CONTROL_CHECKPOINTS.items()]
    return [{**row, "checkpoint_dir": gate_checkpoint_dir(row["run"], row["step"]), "model_type": gate_run_model_type(row["run"])}
            for row in rows]


def link_label(config: Prereg08Config, run: str, step: int) -> str:
    return f"{config.label}__{run}__step{step:05d}"


# ----------------------------------------------------------------------------------------- jobs

def _checkpoint_links(checkpoints: list[dict]) -> tuple[ChainLink, ...]:
    """One ChainLink per checkpoint; for pre-registration 08 its label_template holds the gate run name."""
    return tuple(ChainLink(index, c["step"], c["checkpoint_dir"], c["model_type"], c["run"])
                 for index, c in enumerate(checkpoints, start=1))


def prereg08_jobs(smoke: bool = False) -> list[FeaturizerJob]:
    configs = configurations(smoke)
    output_dir = SMOKE_OUTPUT_DIR if smoke else OUTPUT_DIR
    budget = SMOKE_BUDGET_ITEM if smoke else BUDGET_ITEM
    block, prefix = ("SMOKE", "SMOKE_P08") if smoke else ("P08", "P08")
    common = dict(budget_item=budget, output_dir=output_dir, smoke_test=smoke)
    groups: dict[str, list[str]] = {}
    for config in configs:
        if config.reuse_label is None:
            groups.setdefault(config.group, []).append(config.config_id)
    fit_jobs = [FeaturizerJob(f"{prefix}_fit__{group}", block, "p08_fit", "gpu", config_ids=tuple(ids), **common)
                for group, ids in groups.items()]
    fit_job_of = {cid: job.job_id for job in fit_jobs for cid in job.config_ids}
    kind_groups: dict[str, list[str]] = {}
    for config in configs:
        kind_groups.setdefault(config.config_id.split("_")[0], []).append(config.config_id)
    metric_jobs = [FeaturizerJob(f"{prefix}_metrics__{name}", block, "p08_metrics", "cpu", config_ids=tuple(ids),
                                 depends_on=tuple(sorted({fit_job_of[c] for c in ids if c in fit_job_of})), **common)
                   for name, ids in kind_groups.items()]
    all_ids = tuple(config.config_id for config in configs if config.role == "candidate")
    checkpoints = swap_checkpoints(smoke)
    link_jobs, swap_jobs = [], []
    for start in range(0, len(checkpoints), LINK_CHECKPOINTS_PER_JOB):
        pair = checkpoints[start : start + LINK_CHECKPOINTS_PER_JOB]
        name = "+".join(short_run_name(c["run"]) for c in pair) if not smoke else "smoke_run"
        links = FeaturizerJob(f"{prefix}_links__{name}", block, "p08_links", "gpu", config_ids=all_ids,
                              links=_checkpoint_links(pair), depends_on=tuple(job.job_id for job in fit_jobs), **common)
        swap = dataclasses.replace(links, job_id=f"{prefix}_swap__{name}", operation="p08_swap", resource="cpu",
                                   depends_on=(links.job_id, *(job.job_id for job in metric_jobs)))
        link_jobs.append(links)
        swap_jobs.append(swap)
    return fit_jobs + metric_jobs + link_jobs + swap_jobs


def prereg08_stage2_jobs(winner_config_id: str) -> list[FeaturizerJob]:
    """Stage 2 (tokens factor) for the stage-1 overall winner: a 100M-token OpenWebText file (the 30M file's
    sequences are its first 236,221), the 100M fit, its metrics, six swap links and their readout."""
    winner = config_by_id()[winner_config_id]
    if winner.train_tokens != BASE_TRAIN_TOKENS or winner.role != "candidate":
        raise ValueError(f"{winner_config_id} is not a stage-1 candidate configuration")
    config = stage2_configuration(winner)
    common = dict(budget_item=BUDGET_ITEM, output_dir=OUTPUT_DIR, config_ids=(config.config_id,))
    tokens = FeaturizerJob("P08S2_tokens", "P08S2", "p08_tokens", "cpu", **common)
    fit = FeaturizerJob("P08S2_fit", "P08S2", "p08_fit", "gpu", depends_on=(tokens.job_id,), **common)
    metrics = FeaturizerJob("P08S2_metrics", "P08S2", "p08_metrics", "cpu", depends_on=(fit.job_id,), **common)
    links = FeaturizerJob("P08S2_links", "P08S2", "p08_links", "gpu", links=_checkpoint_links(swap_checkpoints()),
                          depends_on=(fit.job_id,), **common)
    swap = dataclasses.replace(links, job_id="P08S2_swap", operation="p08_swap", resource="cpu",
                               depends_on=(links.job_id, metrics.job_id))
    return [tokens, fit, metrics, links, swap]


def job_output_labels(job: FeaturizerJob) -> list[str]:
    """Labels the job writes: fits (p08_fit, p08_links), metrics (p08_metrics) or swap readouts (p08_swap)."""
    configs = config_by_id(job.smoke_test)
    if job.operation in ("p08_fit", "p08_metrics"):
        return [configs[cid].label for cid in job.config_ids]
    if job.operation == "p08_tokens":
        return []
    return [link_label(configs[cid], link.label_template, link.step) for link in job.links for cid in job.config_ids]


STAGE2_TOKEN_FILE = "token_sets__owt_100m.npz"


def job_complete(job: FeaturizerJob, state) -> bool:
    if job.operation == "p08_tokens":
        return False  # cheap; the container keeps an existing file
    labels = set(job_output_labels(job))
    if job.operation in ("p08_fit", "p08_links"):
        return labels <= state.fit_labels
    if job.operation == "p08_metrics":
        return labels <= state.metric_labels
    return labels <= state.swap_labels


def required_gate_checkpoint_dirs(job: FeaturizerJob) -> list[str]:
    if job.operation in ("p08_links", "p08_swap") and not job.smoke_test:
        return [link.checkpoint_dir for link in job.links if link.checkpoint_dir is not None]  # None: base-model link
    return []


# ----------------------------------------------------------------------------------------- cost

def config_step_seconds(profile: TimingProfile, config: Prereg08Config) -> float:
    if config.kind in ("batchtopk_sae", "matryoshka_batchtopk_sae"):
        level = max(config.measured_level, SAE_SMALL_K_FLOOR_LEVEL)
        step = profile.featurizer_step_seconds["batchtopk_sae"][level]
        return step * (MATRYOSHKA_STEP_FACTOR if config.kind == "matryoshka_batchtopk_sae" else 1.0)
    step = profile.featurizer_step_seconds["vanilla_bsf"][config.measured_level]
    return step * (BSF_BLOCK2_STEP_FACTOR if config.unit_size == 2 else 1.0)


def _eval_seconds(profile: TimingProfile, config: Prereg08Config) -> float:
    kind = "vanilla_bsf" if config.kind == "vanilla_bsf" else "batchtopk_sae"
    return profile.heldout_eval_seconds_per_million_tokens[kind] * HELDOUT_TOKENS / 1e6


def base_fit_seconds(profile: TimingProfile, config: Prereg08Config) -> float:
    steps = config.train_tokens // BATCH_SIZE
    return (NORMALIZER_SAMPLE_ROWS / profile.cache_tokens_per_second
            + steps * (max(config_step_seconds(profile, config), 0.0) + BATCH_SIZE / profile.stream_tokens_per_second)
            + heldout_evaluations_per_fit(steps) * _eval_seconds(profile, config) + profile.volume_commit_seconds)


def link_fit_seconds(profile: TimingProfile, config: Prereg08Config) -> float:
    steps = CHECKPOINT_TRAIN_TOKENS // BATCH_SIZE
    return (steps * max(config_step_seconds(profile, config), 0.0) + LINK_HELDOUT_EVALUATIONS * _eval_seconds(profile, config)
            + profile.volume_commit_seconds)


def job_typical_seconds(job: FeaturizerJob, profile: TimingProfile) -> float:
    if job.smoke_test:
        return float(SMOKE_JOB_TYPICAL_SECONDS)
    configs = [config_by_id()[cid] for cid in job.config_ids]
    if job.operation == "p08_tokens":
        return (profile.cpu_container_startup_seconds + (STAGE2_TRAIN_TOKENS + HELDOUT_TOKENS) / 1e6
                * profile.token_set_seconds_per_million_tokens + ENRICHED_TOKEN_FILE_SECONDS * 4)
    if job.operation == "p08_fit":
        token_file = (ENRICHED_TOKEN_FILE_SECONDS * max(c.train_tokens for c in configs) / BASE_TRAIN_TOKENS
                      if any(c.data == "cal5" for c in configs) else 0.0)
        return (profile.gpu_container_startup_seconds + profile.gpu_model_load_seconds["base"]
                + HELDOUT_TOKENS / profile.cache_tokens_per_second + token_file + sum(base_fit_seconds(profile, c) for c in configs))
    if job.operation == "p08_links":
        variants = {c.data for c in configs}
        per_checkpoint = (HELDOUT_TOKENS + len(variants) * CHECKPOINT_TRAIN_TOKENS) / profile.cache_tokens_per_second + sum(
            link_fit_seconds(profile, c) for c in configs)
        return (profile.gpu_container_startup_seconds + ENRICHED_TOKEN_FILE_SECONDS * ("cal5" in variants)
                + sum(profile.gpu_model_load_seconds[link.model_type] + per_checkpoint for link in job.links))
    if job.operation == "p08_metrics":
        per = {c.config_id: METRICS_FACTOR_256 * profile.manifold_metrics_seconds_per_featurizer[
            "vanilla_bsf" if c.kind == "vanilla_bsf" else "batchtopk_sae"] + SELECTIVITY_SECONDS for c in configs}
        return (profile.cpu_container_startup_seconds + profile.cpu_model_load_seconds["base"]
                + profile.concept_activation_seconds_cpu + sum(per.values()))
    if job.operation == "p08_swap":
        return (profile.cpu_container_startup_seconds + profile.cpu_model_load_seconds["base"] + profile.concept_activation_seconds_cpu
                + sum(profile.cpu_model_load_seconds[link.model_type] + profile.concept_activation_seconds_cpu
                      + len(configs) * SWAP_SECONDS_PER_CONFIGURATION for link in job.links))
    raise ValueError(f"no pre-registration 08 cost model for {job.operation!r}")


def job_timeout_seconds(job: FeaturizerJob, profile: TimingProfile) -> int:
    if job.smoke_test:
        return SMOKE_JOB_TIMEOUT_SECONDS
    return 60 * math.ceil((WORST_CASE_FACTOR * job_typical_seconds(job, profile) + WORST_CASE_MARGIN_SECONDS) / 60)
