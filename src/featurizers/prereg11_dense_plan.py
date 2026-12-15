"""Pre-registration 11 (SAE / BSF at the dense calendar checkpoints; docs/preregistration/11_featurizer_space_dense_timing.md):
the links, the Modal jobs and their cost. Pure Python (no Modal, no torch), like prereg08_plan.py, whose operations
(p08_links, p08_swap), script (scripts/train_featurizer_configurations_on_gpt2.py) and cost model it reuses.

Featurizers: the two pre-registration 08 winners (results/featurizer_improvements_decision: the best configuration of
each family), both pre-registration 03 G1 fits on base GPT-2 L7, reused as they are:
  sae_k48_owt  = BatchTopK SAE, 6,144 latents, k = 48, OpenWebText (base__batchtopk_sae__l16__seed0)
  bsf3_l16_owt = vanilla BSF, 2,048 blocks of 3, l = 16 (48 dimensions), OpenWebText (base__vanilla_bsf__l16__seed0)
Links (pre-registration 08's link recipe): at every dense checkpoint 10, 20, ..., 200 of each dense run (scope B: seed
0 of the four April-August treatments and of the two real-calendar month controls; pre-registration 09 runs), one
link per featurizer, warm-started from the BASE fit (not from the previous link: no drift accumulates along a run),
trained on the first 5M tokens of the pre-registration 03 token file (1,220 steps). Plus one link on the unchanged
base model (step 0): the refit noise at the start, shared by every run (the base model is the same for all).
Readout (p08_swap): pre-registration 03 section 4.5 in featurizer space (S, per-month fractions, flip, R against the
fixed base plane), with each link's months capture to 256 units; the restricted reconstructions are saved
(featurizer_space_geometry/) for the explorer and the local circle tests.

Jobs: P11_links__<run> (GPU, one per run, 20 checkpoint models each; both featurizers per model, activations cached
once in GPU memory) + P11_links__base_model (GPU, 1 link), then P11_swap__<run> / P11_swap__base_model (CPU).
7 GPU containers at once (account limit 10). Budget item `sae_bsf_dense` (cap $50, David 2026-11-30: scope B).
"""

from __future__ import annotations

import dataclasses

from src.featurizers.modal_launch_plan import (
    SMOKE_BUDGET_ITEM,
    ChainLink,
    FeaturizerJob,
    gate_checkpoint_dir,
    gate_run_model_type,
)

EXPERIMENT = "prereg11"
PREREGISTRATION = "docs/preregistration/11_featurizer_space_dense_timing.md"
BUDGET_ITEM = "sae_bsf_dense"
OUTPUT_DIR = "featurizers_gpt2_dense_prereg11"
SMOKE_OUTPUT_DIR = "featurizers_gpt2_dense_prereg11_SMOKE_TEST"
PREREG08_OUTPUT_DIR = "featurizers_gpt2_prereg08"  # base metrics (S90 supports) of the two winners live here
WINNER_CONFIG_IDS = ("sae_k48_owt", "bsf3_l16_owt")  # pre-registration 08 family winners (checked by the tests)
SMOKE_CONFIG_IDS = ("sae_k6_owt", "bsf3_l2_owt")  # pre-registration 08's tiny smoke versions of the same kinds
DENSE_STEPS = tuple(range(10, 201, 10))  # every dense checkpoint up to 200 (pre-registration 09 onsets: 30-90)
DENSE_RUNS = (  # scope B (David, 2026-11-30): seed 0 only
    "dense_timing__T-lora4__april_august__seed0",
    "dense_timing__T-lora16__april_august__seed0",
    "dense_timing__T-lora64__april_august__seed0",
    "dense_timing__T-full__april_august__seed0",
    "dense_timing__NC-true-full__months__seed0",
    "dense_timing__NC-true-lora64__months__seed0",
)
TREATMENT_RUNS = tuple(run for run in DENSE_RUNS if "__T-" in run)
CONTROL_RUNS = tuple(run for run in DENSE_RUNS if "__NC-" in run)
BASE_MODEL_RUN = "base_model"  # the step-0 link: the unchanged base GPT-2 (checkpoint_dir None)
# smoke test: the two real dense checkpoints whose loading paths differ (a LoRA adapter; full weights saved with the
# tied embedding stored once), tiny token counts, the smoke configurations (fitted first in the smoke dir)
SMOKE_CHECKPOINTS = (("dense_timing__T-lora16__april_august__seed0", 10), ("dense_timing__T-full__april_august__seed0", 10))


def short_dense_name(run: str) -> str:
    """dense_timing__T-lora4__april_august__seed0 -> T-lora4__april_august."""
    return run.removeprefix("dense_timing__").removesuffix("__seed0")


def dense_links(run: str, steps=DENSE_STEPS) -> tuple[ChainLink, ...]:
    """One ChainLink per checkpoint; as in pre-registration 08 its label_template holds the gate run name."""
    return tuple(ChainLink(index, step, gate_checkpoint_dir(run, step), gate_run_model_type(run), run)
                 for index, step in enumerate(steps, start=1))


def base_model_link() -> tuple[ChainLink, ...]:
    return (ChainLink(1, 0, None, "base", BASE_MODEL_RUN),)


def prereg11_jobs() -> list[FeaturizerJob]:
    common = dict(budget_item=BUDGET_ITEM, output_dir=OUTPUT_DIR, config_ids=WINNER_CONFIG_IDS)
    jobs = []
    for name, links in [*((short_dense_name(run), dense_links(run)) for run in DENSE_RUNS), (BASE_MODEL_RUN, base_model_link())]:
        fit = FeaturizerJob(f"P11_links__{name}", "P11", "p08_links", "gpu", links=links, **common)
        swap = dataclasses.replace(fit, job_id=f"P11_swap__{name}", operation="p08_swap", resource="cpu", depends_on=(fit.job_id,))
        jobs += [fit, swap]
    return jobs


def prereg11_smoke_jobs() -> list[FeaturizerJob]:
    """Tiny base fits of the smoke configurations, their metrics (the swap readout needs the base S90), then links
    and the swap readout (with saved reconstructions) at one dense LoRA checkpoint and one dense full checkpoint."""
    common = dict(budget_item=SMOKE_BUDGET_ITEM, output_dir=SMOKE_OUTPUT_DIR, config_ids=SMOKE_CONFIG_IDS, smoke_test=True)
    links = tuple(ChainLink(index, step, gate_checkpoint_dir(run, step), gate_run_model_type(run), run)
                  for index, (run, step) in enumerate(SMOKE_CHECKPOINTS, start=1))
    links += (dataclasses.replace(base_model_link()[0], index=len(links) + 1),)  # the step-0 path (--base-model-link)
    fit = FeaturizerJob("SMOKE_P11_fit", "SMOKE", "p08_fit", "gpu", **common)
    metrics = FeaturizerJob("SMOKE_P11_metrics", "SMOKE", "p08_metrics", "cpu", depends_on=(fit.job_id,), **common)
    link_job = FeaturizerJob("SMOKE_P11_links", "SMOKE", "p08_links", "gpu", links=links, depends_on=(fit.job_id,), **common)
    swap = dataclasses.replace(link_job, job_id="SMOKE_P11_swap", operation="p08_swap", resource="cpu",
                               depends_on=(link_job.job_id, metrics.job_id))
    return [fit, metrics, link_job, swap]
