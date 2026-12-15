"""Run pre-registration 03 (SAE vs BSF on GPT-2 L7; FROZEN at tag prereg-03-frozen) on Modal.

Every launch needs an explicit "go" from David (COMPUTE_LEDGER.md). This entrypoint enforces that mechanically: it
prints each job's container (GPU, CPU cores, memory), typical and worst-case minutes and cost, the TYPICAL and
WORST-CASE totals and the remaining budget, and REFUSES to launch unless `--confirm-estimate-usd` equals the
printed WORST-CASE total (to the cent). A job's worst case is its Modal timeout, so the GPU cost of a launch cannot
exceed the confirmed total. Other refusals: a non-smoke launch from a dirty tracked tree (the timing run included);
the budget guard (src/utils/modal_budget_guard.py: the item's hard cap, `sae_bsf` $25 / `smoke` $5, and the
non-reserve total); jobs out of order (a job whose dependency is neither complete on the results volume nor in the
same launch; e.g. G3 before the G1 sweep has written sparsity_selection.json); chains whose gate checkpoints are
missing on the volume; G4 until the decision-9 pretrained-SAE reference exists; any pre-registered job before the
timing run's measured profile exists (results/featurizers_gpt2_timing/timing_run.json, committed).

  # 1. timing run (section 7.3; smoke budget; worst case $0.66 = the two jobs' timeouts):
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --timing-run                          # estimate only
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --timing-run --confirm-estimate-usd 0.66
  .venv/bin/python scripts/build_featurizer_cost_table.py                    # section 6 table from the timings
  # 2. pipeline smoke test on the unmodified base model (optional; worst case $0.67):
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --smoke-test [--jobs 'SMOKE_G1*'] [--confirm-estimate-usd ...]
  # 3. pre-registered jobs, in order (each prints its estimate first; confirm with the printed worst case):
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --jobs G1_sweep
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --jobs 'G3_*'
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --jobs 'G5_*,NC_*,G6_*'   # chains, then their metrics
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --jobs 'FSG__*'   # section 4.5 swap inputs (CPU only)
  # pre-registration 08 (featurizer training improvements; src/featurizers/prereg08_plan.py):
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --experiment prereg08 --smoke-test
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --experiment prereg08 --jobs 'P08_*'      # stage 1
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --experiment prereg08 --p08-winner <id> --jobs 'P08S2_*'
  # pre-registration 11 (the pre-registration 08 winners at the dense calendar checkpoints; src/featurizers/prereg11_dense_plan.py):
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --experiment prereg11 --smoke-test --confirm-estimate-usd <worst case>
  .venv/bin/modal run modal_apps/run_featurizers_on_modal.py --experiment prereg11 --confirm-estimate-usd <worst case>
  .venv/bin/python -c "from modal_apps.run_featurizers_on_modal import dry_estimate; dry_estimate('G1_sweep')"

Jobs, cost model and refusal rules: src/featurizers/modal_launch_plan.py. Training and metrics: the stages of
scripts/train_featurizers_on_gpt2.py (run in the container through run_featurizer_stages, with the script's
pre-registered defaults). Results go to the Modal Volume `neuro240-results` at featurizers_gpt2/ (smoke:
featurizers_gpt2_SMOKE_TEST/, timing: featurizers_gpt2_TIMING_RUN/), committed after every saved fit. Gate
checkpoints are read from gate_runs/<run>/checkpoint_weights/step<NNNNN>/ through load_gate_checkpoint_hooked_transformer.
Fetch with `modal volume get neuro240-results featurizers_gpt2 results/`.

Text: the G1 container builds the one token file (token_sets.npz, 30M training + 1M held-out tokens) by streaming
OpenWebText (Skylion007/openwebtext; the HF network stays on in this image); src/featurizers/activation_caching.py
falls back to WikiText-103, then WikiText-2 (pre-downloaded in the image), recording `source_used` and the errors.
Every later job reuses the file from the volume. A fallback is printed as a WARNING after the job (note: WikiText-2
has about 2M tokens, too few for the 31M-token file, so that last fallback fails loudly rather than silently).

At launch a pending row is appended to COMPUTE_LEDGER.md and a launch record is written to
results/featurizers_gpt2_launch_records/<timestamp>.json. Nothing here prints or records a metric value (only
timings, statuses, paths and the text source); the selected sparsity is never read into an estimate or printed.

Only `modal` and the standard library are imported at module level: this file is also imported inside the
image-build container (pre-download step) before `src` is added to the image.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

import modal

CONTAINER_STARTED_AT = time.time()  # module import time = container start (board timing run)
REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # so `src` and `scripts` resolve locally

APP_NAME = "neuro240-featurizers"
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
HF_CACHE_DIR = "/hf_cache"
CONTAINER_REPO_ROOT = "/root"  # add_local_python_source puts src/ and scripts/ here; third_party/ goes next to them
# Pinned third-party code (third_party/README.md; equal to src/featurizers/third_party_imports.py, checked by tests).
BSF_REPOSITORY = "https://github.com/goodfire-ai/block-sparse-featurizer"
BSF_COMMIT = "219f121ea82d2b19200d1dac918396e6058d7eb9"
BSF_REQUIREMENT = f"bsf @ git+{BSF_REPOSITORY}@{BSF_COMMIT}"  # not on PyPI; --no-deps (its deps are pinned below)
SAE_MANIFOLD_REPOSITORY = "https://github.com/goodfire-ai/sae-manifold"
SAE_MANIFOLD_COMMIT = "f2632ddbb25f4c670254ceea999058b9ba4b0450"
SAE_MANIFOLD_CONTAINER_DIR = f"{CONTAINER_REPO_ROOT}/third_party/sae-manifold"  # = third_party_imports.SAE_MANIFOLD_DIRECTORY
SAE_MANIFOLD_CLONE_COMMANDS = [
    f"git clone {SAE_MANIFOLD_REPOSITORY} {SAE_MANIFOLD_CONTAINER_DIR}",
    f"git -C {SAE_MANIFOLD_CONTAINER_DIR} checkout --detach {SAE_MANIFOLD_COMMIT}",
    f'test "$(git -C {SAE_MANIFOLD_CONTAINER_DIR} rev-parse HEAD)" = "{SAE_MANIFOLD_COMMIT}"',
]
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
# Pinned in requirements.txt but not needed in the container. Unlike the gate image, the featurizer image keeps
# sae-lens and einops (the featurizers), matplotlib (`import bsf` imports bsf.viz) and ripser
# (src/analysis/board_representation_geometry.py, imported by the manifold metrics; build-essential covers a build).
EXCLUDED_FROM_FEATURIZER_CONTAINER = {"modal", "pytest", "umap-learn", "imageio-ffmpeg", "seaborn"}
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "featurizers_gpt2_launch_records"
TIMING_RESULTS_DIR = REPO_ROOT / "results" / "featurizers_gpt2_timing"
DEFAULT_TIMING_PROFILE_PATH = "results/featurizers_gpt2_timing/timing_run.json"
BOARD_LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "featurizers_board_launch_records"
BOARD_TIMING_PROFILE_PATH = REPO_ROOT / "results" / "featurizers_board_timing" / "modal_a100_timing_run.json"
BOARD_DEVICE = "cuda"  # board featurizers on the A100 (a module constant, so the tests can run the plumbing on a CPU)
BOARD_COMMIT_EVERY_SECONDS = 60  # board jobs commit the volume while their processes write (a stopped job resumes)
MAX_CONCURRENT_CONTAINERS = 10  # the 10 chains run in parallel
STATIC_FUNCTION_TIMEOUT_SECONDS = 4 * 60  # every launch overrides it with the job's worst case (with_options)
SCALEDOWN_WINDOW_SECONDS = 10  # idle containers are billed; stop them quickly
TIMING_DEVICE = "cuda"  # the timing job runs on the A100 (a module constant so its code path can be checked on a CPU)


# ----------------------------------------------------------------------------------------- image + volume

def pinned_requirements_for_featurizer_container(requirements_path: Path = REQUIREMENTS_PATH) -> list[str]:
    """Exact pins from requirements.txt minus EXCLUDED_FROM_FEATURIZER_CONTAINER. Empty inside a Modal container,
    where requirements.txt is absent and the image is already built (it is never rebuilt there)."""
    import re

    if not requirements_path.exists():
        return []
    pins = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement:
            continue
        name = re.split(r"[=<>!~\[ ]", requirement, maxsplit=1)[0].lower()
        if name not in EXCLUDED_FROM_FEATURIZER_CONTAINER:
            pins.append(requirement)
    return pins


def verify_pinned_third_party_code() -> dict:
    """Standard library only (also an image-build step): the installed `bsf` is the pinned GitHub commit and the
    sae-manifold clone is at its pinned commit. Returns both commits for the provenance; raises otherwise."""
    import importlib.metadata
    import subprocess

    direct_url = json.loads(importlib.metadata.distribution("bsf").read_text("direct_url.json") or "{}")
    bsf_commit = direct_url.get("vcs_info", {}).get("commit_id")
    if bsf_commit != BSF_COMMIT:
        raise RuntimeError(f"installed bsf is at {bsf_commit!r} ({direct_url}), expected {BSF_COMMIT}")
    clone_commit = subprocess.run(["git", "-C", SAE_MANIFOLD_CONTAINER_DIR, "rev-parse", "HEAD"], capture_output=True,
                                  text=True, check=True).stdout.strip()
    if clone_commit != SAE_MANIFOLD_COMMIT:
        raise RuntimeError(f"{SAE_MANIFOLD_CONTAINER_DIR} is at {clone_commit}, expected {SAE_MANIFOLD_COMMIT}")
    return {"bsf_commit": bsf_commit, "sae_manifold_commit": clone_commit}


def _predownload_gpt2_and_fallback_text() -> None:
    """Image build step: GPT-2 (tokenizer, HF weights, the TransformerLens config) and WikiText-2 (the last text
    fallback). OpenWebText is streamed at run time by the G1 job only (too large to bake into the image)."""
    from datasets import load_dataset
    from transformer_lens import HookedTransformer
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    GPT2TokenizerFast.from_pretrained("gpt2")
    GPT2LMHeadModel.from_pretrained("gpt2")
    HookedTransformer.from_pretrained("gpt2", device="cpu")
    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")


featurizer_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install(*pinned_requirements_for_featurizer_container())  # torch from PyPI on Linux = CUDA build
    .pip_install(BSF_REQUIREMENT, extra_options="--no-deps")
    .run_commands(*SAE_MANIFOLD_CLONE_COMMANDS)
    .run_function(verify_pinned_third_party_code)
    .env({"HF_HOME": HF_CACHE_DIR, "HF_HUB_DISABLE_TELEMETRY": "1"})  # NOT offline: OpenWebText is streamed
    .run_function(_predownload_gpt2_and_fallback_text)
    .add_local_python_source("src", "scripts")  # mounted at container start (must stay the last image steps)
    # the board script (pre-registration 03 Amendment 2) reads its config and refuses while Amendment 2 is a DRAFT
    .add_local_dir(REPO_ROOT / "configs", remote_path=f"{CONTAINER_REPO_ROOT}/configs")
    .add_local_dir(REPO_ROOT / "docs" / "preregistration", remote_path=f"{CONTAINER_REPO_ROOT}/docs/preregistration")
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=featurizer_image)


# ----------------------------------------------------------------------------------------- container side

def _timed(function):
    import torch

    started = time.time()
    value = function()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return value, time.time() - started


def _output_dir(job: dict) -> Path:
    return Path(RESULTS_MOUNT) / job["output_dir"]


def _remove_scratch_output_dir(job: dict) -> None:
    """Smoke and timing jobs start from an empty directory (never the pre-registered one)."""
    directory = _output_dir(job)
    if not directory.name.endswith(("_SMOKE_TEST", "_TIMING_RUN")):
        raise RuntimeError(f"refusing to remove {directory}: not a smoke or timing directory")
    if directory.exists():
        shutil.rmtree(directory)
    results_volume.commit()


def _script_arguments(job: dict, *cli: str):
    """The script's own parser and defaults (the pre-registered settings), the smoke settings for smoke jobs, the
    volume output dir, and a volume commit after every saved output."""
    import scripts.train_featurizers_on_gpt2 as script

    args = script.build_argument_parser().parse_args([*cli, "--output-dir", str(_output_dir(job))])
    if job["smoke_test"]:
        script.apply_smoke_settings(args)
        args.smoke_test = True
    script.finalize_arguments(args)
    args.on_output_written = results_volume.commit
    return script, args


def _op_sweep(job: dict, provenance: dict) -> dict:
    if job["smoke_test"]:
        _remove_scratch_output_dir(job)
    elif (_output_dir(job) / "sparsity_selection.json").exists():
        return {"status": "skipped_already_complete"}
    script, args = _script_arguments(job, "--stage", "sweep", "--run-record-tag", job["job_id"])
    outcome = script.run_featurizer_stages(args, provenance, ("sweep",))
    return {"status": "completed", "stage_seconds": outcome["timings_seconds"], "text_source": outcome["text_source"]}


def _op_seeds(job: dict, provenance: dict) -> dict:
    script, args = _script_arguments(job, "--stage", "seeds", "--seeds", *map(str, job["seeds"]),
                                     "--run-record-tag", job["job_id"])
    outcome = script.run_featurizer_stages(args, provenance, ("seeds",))  # refuses without the selection
    return {"status": "completed", "stage_seconds": outcome["timings_seconds"], "text_source": outcome["text_source"]}


def _op_manifold(job: dict, provenance: dict) -> dict:
    from src.featurizers.modal_launch_plan import G4_BLOCKED_REASON

    if not job["smoke_test"] and G4_BLOCKED_REASON:
        raise RuntimeError(f"G4 is blocked: {G4_BLOCKED_REASON}")
    script, args = _script_arguments(job, "--stage", "manifold", "--seeds", *map(str, job["seeds"]),
                                     "--run-record-tag", job["job_id"])
    outcome = script.run_featurizer_stages(args, provenance, ("manifold",))  # refuses missing seed fits
    return {"status": "completed", "stage_seconds": outcome["timings_seconds"]}


def _link_model_arguments(job: dict, link: dict, output_dir: Path, script) -> list[str]:
    if link["checkpoint_dir"] is None:
        return ["--base-model-link"]
    directory = Path(RESULTS_MOUNT) / link["checkpoint_dir"]
    if job["smoke_test"] and not directory.exists():
        script.write_smoke_checkpoint(output_dir)  # B = 0 LoRA = the unmodified base model
        results_volume.commit()
    if not directory.is_dir():
        raise FileNotFoundError(f"gate checkpoint {directory} is missing")
    return ["--checkpoint-dir", str(directory)]


def _op_chain_fits(job: dict, provenance: dict) -> dict:
    """Link after link: warm-start each featurizer kind from the previous link (link 1: the G1 seed-0 fit at the
    selected l), fit on the first checkpoint-train tokens, no metrics. Completed fits are reused (resume)."""
    script, base_args = _script_arguments(job, "--stage", "checkpoint")
    level = script.read_selection(base_args)  # refuses before the sweep; never returned or printed
    previous = {kind: script.state_path(base_args.output_dir, script.fit_label(kind, level, 0)) for kind in script.KINDS}
    script.refuse_missing_states(base_args, [path.stem for path in previous.values()], "the G1 sweep")
    links = []
    for link in job["links"]:
        prefix = link["label_template"].format(active_blocks=level)
        labels = {kind: f"{prefix}__{kind}" for kind in script.KINDS}
        todo = [kind for kind in script.KINDS if script.completed_fit_reconstruction(base_args, labels[kind]) is None]
        started = time.time()
        if todo:
            model_arguments = _link_model_arguments(job, link, base_args.output_dir, script)
            _, args = _script_arguments(job, "--stage", "checkpoint", "--checkpoint-label", prefix, "--skip-manifold-metrics",
                                        "--run-record-tag", f"{job['job_id']}__link{link['index']:02d}", *model_arguments,
                                        "--warm-start-from", *[str(previous[kind]) for kind in todo])
            script.run_featurizer_stages(args, provenance, ("checkpoint",))
        links.append({"link": link["index"], "step": link["step"], "fitted": todo, "seconds": round(time.time() - started, 1)})
        previous = {kind: script.state_path(base_args.output_dir, labels[kind]) for kind in script.KINDS}
    return {"status": "completed", "links": links}


def _op_chain_metrics(job: dict, provenance: dict) -> dict:
    script, base_args = _script_arguments(job, "--stage", "checkpoint-metrics")
    level = script.read_selection(base_args)
    links = []
    for link in job["links"]:
        prefix = link["label_template"].format(active_blocks=level)
        done = all((base_args.output_dir / "manifold_metrics" / f"{prefix}__{kind}.json").exists() for kind in script.KINDS)
        started = time.time()
        if not done:
            model_arguments = _link_model_arguments(job, link, base_args.output_dir, script)
            _, args = _script_arguments(job, "--stage", "checkpoint-metrics", "--checkpoint-label", prefix,
                                        "--run-record-tag", f"{job['job_id']}__link{link['index']:02d}", *model_arguments)
            script.run_featurizer_stages(args, provenance, ("checkpoint-metrics",))  # refuses missing fits
        links.append({"link": link["index"], "step": link["step"], "reused": done, "seconds": round(time.time() - started, 1)})
    return {"status": "completed", "links": links}


def _op_timing_gpu(job: dict, provenance: dict) -> dict:
    """Section 7.3 on the real image: L7 forward speed (held-out caching to the CPU, streaming), SAE and BSF step
    times at 6,144 latents / 2,048 x 3 blocks, batch 4,096, for every l of the grid, one held-out evaluation, the
    streaming end-to-end step, and two short warm-started checkpoint fits (LoRA and full gate checkpoints; fit only,
    no metric). Returns and writes timings only."""
    import torch
    from transformers import GPT2TokenizerFast

    from src.featurizers.activation_caching import (
        Gpt2ActivationStream,
        cache_gpt2_residual_activations,
        load_gpt2_for_featurizers,
    )
    from src.featurizers.modal_launch_plan import (
        ACTIVE_BLOCKS_GRID, BATCH_SIZE, BLOCK_SIZE, KINDS, NUM_BLOCKS, NUM_SAE_LATENTS, TIMING_GATE_CHECKPOINTS,
        TIMING_RUN_SETTINGS,
    )
    from src.featurizers.training import evaluate_reconstruction, matched_featurizer_pair, train_featurizer

    settings = TIMING_RUN_SETTINGS
    started = time.time()
    _remove_scratch_output_dir(job)
    token_arguments = ["--num-train-tokens", str(settings["train_tokens"]), "--num-heldout-tokens", str(settings["heldout_tokens"])]
    script, args = _script_arguments(job, "--stage", "checkpoint", *token_arguments)
    model, base_load_seconds = _timed(lambda: load_gpt2_for_featurizers(None, device=TIMING_DEVICE))
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    token_sets, token_seconds = _timed(lambda: script.load_or_build_token_sets(args, tokenizer))
    heldout, heldout_seconds = _timed(lambda: cache_gpt2_residual_activations(model, token_sets["heldout"], args.site))
    in_memory_sequences = token_sets["train"][: -(-settings["heldout_tokens"] // (token_sets["train"].shape[1] - 1))]
    train_on_gpu, gpu_cache_seconds = _timed(
        lambda: cache_gpt2_residual_activations(model, in_memory_sequences, args.site, output_device=TIMING_DEVICE))
    stream = Gpt2ActivationStream(model, token_sets["train"], seed=0, site=args.site)
    _, stream_seconds = _timed(lambda: [stream.next_batch(BATCH_SIZE) for _ in range(settings["stream_batches"])])

    def fit_runtime(activations, spec, steps):
        return train_featurizer(activations, spec.kind, spec.num_units, spec.active_units, steps, args.lr, 0,
                                block_size=BLOCK_SIZE, batch_size=BATCH_SIZE, device=TIMING_DEVICE, log_every=max(1, steps // 50))

    step_seconds, kept = {kind: {} for kind in KINDS}, {}
    for level in ACTIVE_BLOCKS_GRID:
        specs = matched_featurizer_pair(model.cfg.d_model, NUM_BLOCKS, level, BLOCK_SIZE, NUM_SAE_LATENTS)
        for kind in KINDS:
            short, long = (fit_runtime(train_on_gpu, specs[kind], steps) for steps in (settings["short_steps"], settings["long_steps"]))
            step_seconds[kind][str(level)] = (long.runtime_seconds - short.runtime_seconds) / (settings["long_steps"] - settings["short_steps"])
            if level == settings["end_to_end_active_blocks"]:
                kept[kind] = (specs[kind], long)
    del train_on_gpu
    eval_seconds = {kind: _timed(lambda fit=fit: evaluate_reconstruction(fit.featurizer, fit.normalizer, heldout))[1]
                    for kind, (_, fit) in kept.items()}  # the reconstruction values are discarded
    end_to_end = {}
    for kind, (spec, _) in kept.items():
        short, long = (fit_runtime(Gpt2ActivationStream(model, token_sets["train"], seed=0, site=args.site), spec, steps)
                       for steps in (settings["e2e_short_steps"], settings["e2e_long_steps"]))
        end_to_end[kind] = (long.runtime_seconds - short.runtime_seconds) / (settings["e2e_long_steps"] - settings["e2e_short_steps"])
    warm_starts = []
    for kind, (_, fit) in kept.items():
        path = script.state_path(args.output_dir, f"timing__{kind}__l{settings['end_to_end_active_blocks']}__fseed0")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fit.state(), path)
        warm_starts.append(str(path))
    _, commit_seconds = _timed(results_volume.commit)
    del model, stream, kept
    torch.cuda.empty_cache()

    model_load_seconds, checkpoint_fits = {"base": base_load_seconds}, {}
    for model_type, relative in TIMING_GATE_CHECKPOINTS.items():
        directory = Path(RESULTS_MOUNT) / relative
        loaded, model_load_seconds[model_type] = _timed(lambda directory=directory: load_gpt2_for_featurizers(directory, device=TIMING_DEVICE))
        del loaded
        _, fit_args = _script_arguments(job, "--stage", "checkpoint", *token_arguments, "--checkpoint-dir", str(directory),
                                        "--checkpoint-label", f"timing__{model_type}", "--skip-manifold-metrics",
                                        "--checkpoint-train-tokens", str(settings["checkpoint_fit_tokens"]),
                                        "--max-in-memory-gb", "0",  # streamed, as the 5M-token chain fits are
                                        "--run-record-tag", f"timing_{model_type}", "--warm-start-from", *warm_starts)
        outcome = script.run_featurizer_stages(fit_args, provenance, ("checkpoint",))
        checkpoint_fits[model_type] = {"checkpoint_dir": relative, "stage_seconds": outcome["timings_seconds"]["checkpoint"],
                                       "train_tokens": settings["checkpoint_fit_tokens"],
                                       "steps_per_fit": settings["checkpoint_fit_tokens"] // BATCH_SIZE, "fits": len(KINDS)}
    record = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else TIMING_DEVICE,
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "settings": settings, "model_load_seconds": model_load_seconds,
        "token_sets": {"tokens": int(token_sets["train"].size + token_sets["heldout"].size), "seconds": token_seconds,
                       "source_used": token_sets["source_used"], "source_errors": token_sets["source_errors"]},
        "heldout_cache": {"tokens": int(heldout.shape[0]), "seconds": heldout_seconds},
        "gpu_cache": {"tokens": int(in_memory_sequences.shape[0] * (in_memory_sequences.shape[1] - 1)), "seconds": gpu_cache_seconds},
        "stream": {"tokens": settings["stream_batches"] * BATCH_SIZE, "seconds": stream_seconds},
        "featurizer_step_seconds": step_seconds, "end_to_end_stream_step_seconds": end_to_end,
        "heldout_eval_seconds": eval_seconds, "heldout_eval_tokens": int(heldout.shape[0]),
        "volume_commit_seconds": commit_seconds, "checkpoint_fits": checkpoint_fits,
        "container_seconds": time.time() - started,
    }
    script.write_json(args.output_dir / "timing_gpu.json", record)
    results_volume.commit()
    return {"status": "completed", "timing": record}


def _op_timing_cpu(job: dict, provenance: dict) -> dict:
    """Manifold-metric time per featurizer at the pre-registered counts, in the CPU container the chain metrics use,
    on the UNMODIFIED base model with the timing job's briefly trained featurizers. The metric values are discarded
    here (never written or returned). Also CPU load times of the base model and of both gate checkpoint types."""
    import torch

    from src.featurizers.activation_caching import cache_calendar_concept_activations, load_gpt2_for_featurizers
    from src.featurizers.modal_launch_plan import KINDS, TIMING_GATE_CHECKPOINTS, TIMING_RUN_SETTINGS
    from src.featurizers.training import load_featurizer_from_state

    started = time.time()
    script, args = _script_arguments(job, "--stage", "checkpoint-metrics", "--device", "cpu")  # full pre-registered counts
    model, base_load_seconds = _timed(lambda: load_gpt2_for_featurizers(None, device="cpu"))
    concepts, concept_seconds = _timed(lambda: cache_calendar_concept_activations(model, args.site))
    metric_seconds = {}
    for kind in KINDS:
        state_file = script.state_path(args.output_dir, f"timing__{kind}__l{TIMING_RUN_SETTINGS['end_to_end_active_blocks']}__fseed0")
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(state_file, weights_only=False), "cpu")
        metrics, metric_seconds[kind] = _timed(lambda: script.manifold_metrics_for(args, featurizer, normalizer, concepts))
        del metrics  # discarded: timing only
    model_load_seconds = {"base": base_load_seconds}
    for model_type, relative in TIMING_GATE_CHECKPOINTS.items():
        loaded, model_load_seconds[model_type] = _timed(
            lambda relative=relative: load_gpt2_for_featurizers(Path(RESULTS_MOUNT) / relative, device="cpu"))
        del loaded
    record = {"cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__,
              "model_load_seconds": model_load_seconds, "concept_activation_seconds": concept_seconds,
              "manifold_metrics_seconds": metric_seconds, "container_seconds": time.time() - started,
              "metric_counts": {"num_permutations_c1": args.num_permutations_c1, "num_bootstrap_c2": args.num_bootstrap_c2,
                                "num_permutations_c3": args.num_permutations_c3, "random_baseline_seeds": args.random_baseline_seeds,
                                "max_units": args.max_units}}
    script.write_json(args.output_dir / "timing_cpu.json", record)
    results_volume.commit()
    return {"status": "completed", "timing": record}


def _op_featurizer_space_geometry(job: dict, provenance: dict) -> dict:
    """Section 4.5 swap inputs: per chain link (or the two G1 seed-0 fits on the base model), the restricted
    reconstructions of the concept prompts from the supports in the link's metrics files
    (--stage featurizer-space-geometry). CPU only; files already on the volume are kept (resume)."""
    script, base_args = _script_arguments(job, "--stage", "featurizer-space-geometry")
    level = script.read_selection(base_args)  # never returned or printed
    groups = ([(link, [f"{link['label_template'].format(active_blocks=level)}__{kind}" for kind in script.KINDS])
               for link in job["links"]] or [(None, [script.fit_label(kind, level, 0) for kind in script.KINDS])])
    written = []
    for link, labels in groups:
        todo = [label for label in labels if not (base_args.output_dir / script.GEOMETRY_DIR / f"{label}.npz").exists()]
        started = time.time()
        if todo:
            model_arguments = ["--base-model-link"] if link is None else _link_model_arguments(job, link, base_args.output_dir, script)
            tag = f"{job['job_id']}__link{link['index']:02d}" if link else job["job_id"]
            _, args = _script_arguments(job, "--stage", "featurizer-space-geometry", "--run-record-tag", tag, *model_arguments,
                                        "--fit-labels", *todo)
            script.run_featurizer_stages(args, provenance, ("featurizer-space-geometry",))  # refuses missing states/metrics
        written.append({"link": link["index"] if link else None, "step": link["step"] if link else None,
                        "files_written": len(todo), "seconds": round(time.time() - started, 1)})
    return {"status": "completed", "links": written}


def _is_prereg11(job: dict) -> bool:
    from src.featurizers import prereg11_dense_plan

    return job["output_dir"] in (prereg11_dense_plan.OUTPUT_DIR, prereg11_dense_plan.SMOKE_OUTPUT_DIR)


def _p08_arguments(job: dict, stage: str, *cli: str):
    """The pre-registration 08 script's parser (pre-registration 03's recipe defaults) for one stage. Pre-registration
    11 jobs (same operations) read the winners' base metrics from pre-registration 08's dir (smoke: their own dir),
    save each link's restricted reconstructions, and name their records prereg11."""
    import scripts.train_featurizer_configurations_on_gpt2 as p08
    from src.featurizers.prereg08_plan import PREREG03_OUTPUT_DIR

    arguments = ["--stage", stage, "--output-dir", str(_output_dir(job)), "--prereg03-dir", f"{RESULTS_MOUNT}/{PREREG03_OUTPUT_DIR}", *cli]
    if _is_prereg11(job):
        from src.featurizers.prereg11_dense_plan import PREREG08_OUTPUT_DIR

        arguments += ["--record-prefix", "prereg11"]
        if stage == "swap":
            arguments += ["--save-featurizer-space-geometry"]
            if not job["smoke_test"]:
                arguments += ["--base-metrics-dir", f"{RESULTS_MOUNT}/{PREREG08_OUTPUT_DIR}"]
    args = p08.build_argument_parser().parse_args(arguments + (["--smoke-test"] if job["smoke_test"] else []))
    p08.finalize_arguments(args)
    args.on_output_written = results_volume.commit
    return p08, args


def _p08_link_outputs_exist(job: dict, stage: str, link: dict) -> bool:
    """Resume (2026-11-30, after the pre-registration 11 launch was stopped mid-run by a client disconnect): a link
    whose outputs are all on the volume is skipped BEFORE its checkpoint model is loaded (the stage script would also
    skip each saved fit, but only after loading the model)."""
    from src.featurizers.prereg08_plan import config_by_id, link_label

    out = _output_dir(job)
    configs = config_by_id(job["smoke_test"])
    labels = [link_label(configs[cid], link["label_template"], link["step"]) for cid in job["config_ids"]]
    if stage == "link-fits":
        paths = [path for label in labels for path in (out / "fits" / f"{label}.json", out / "featurizer_states" / f"{label}.pt")]
    else:
        paths = [out / "swap_metrics" / f"{label}.json" for label in labels]
        if _is_prereg11(job):
            paths += [out / "featurizer_space_geometry" / f"{label}.npz" for label in labels]
    return all(path.exists() for path in paths)


def _op_p08(job: dict, provenance: dict) -> dict:
    """Pre-registration 08 jobs: tokens (stage 2), fit, metrics (CPU), link-fits (GPU) and swap (CPU) per checkpoint."""
    import scripts.train_featurizers_on_gpt2 as prereg03_script

    stage = {"p08_tokens": "tokens", "p08_fit": "fit", "p08_metrics": "metrics", "p08_links": "link-fits", "p08_swap": "swap"}[job["operation"]]
    ids = ["--config-ids", *job["config_ids"]] if job["config_ids"] and stage != "tokens" else []
    if job["smoke_test"] and stage == "fit":
        _remove_scratch_output_dir(job)
    seconds = {}
    if stage in ("link-fits", "swap"):
        for link in job["links"]:
            if _p08_link_outputs_exist(job, stage, link):
                print(f"[featurizers-modal] {job['job_id']} link {link['index']} ({link['label_template']} step "
                      f"{link['step']}): outputs already on the volume, skipped (resume)", flush=True)
                continue
            if link["checkpoint_dir"] is None:  # pre-registration 11's step-0 link: the unchanged base model
                model_arguments = ("--base-model-link",)
            else:
                directory = Path(RESULTS_MOUNT) / link["checkpoint_dir"]
                if job["smoke_test"] and not directory.exists():
                    prereg03_script.write_smoke_checkpoint(_output_dir(job))
                    results_volume.commit()
                if not directory.is_dir():
                    raise FileNotFoundError(f"gate checkpoint {directory} is missing")
                model_arguments = ("--checkpoint-dir", str(directory))
            p08, args = _p08_arguments(job, stage, *ids, *model_arguments, "--gate-run", link["label_template"],
                                       "--step", str(link["step"]), "--run-record-tag", f"{job['job_id']}__link{link['index']}")
            seconds[link["label_template"]] = p08.run_prereg08_stage(args, provenance, stage)["seconds"]
    else:
        p08, args = _p08_arguments(job, stage, *ids, "--run-record-tag", job["job_id"])
        seconds[stage] = p08.run_prereg08_stage(args, provenance, stage)["seconds"]
    return {"status": "completed", "stage_seconds": seconds}


def _board_run_lanes(lanes: list[list[list[str]]], env: dict, log_dir: Path) -> list[dict]:
    """Run each lane's commands one after another, all lanes at once; per lane: wall seconds and exit codes."""
    import subprocess
    import threading

    log_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict | None] = [None] * len(lanes)

    def run(index: int, commands: list[list[str]]) -> None:
        started, codes = time.time(), []
        log_path = log_dir / f"lane{index:02d}.log"
        with open(log_path, "a") as log:
            for command in commands:
                log.write(f"$ {' '.join(command)}\n")
                log.flush()
                code = subprocess.run(command, env=env, cwd=CONTAINER_REPO_ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
                codes.append(code)
                if code != 0:
                    break
        results[index] = {"lane": index, "wall_seconds": time.time() - started, "exit_codes": codes, "log": str(log_path)}

    threads = [threading.Thread(target=run, args=(index, commands)) for index, commands in enumerate(lanes)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


def _board_raise_on_failure(job: dict, lane_results: list[dict]) -> None:
    failed = [lane for lane in lane_results if any(code != 0 for code in lane["exit_codes"])]
    if failed:
        tail = Path(failed[0]["log"]).read_text().splitlines()[-25:]
        raise RuntimeError(f"{job['job_id']}: {len(failed)} lane(s) failed; {failed[0]['log']} ends with:\n" + "\n".join(tail))


def _board_untrained_compute_seconds(model_output: Path) -> float:
    """The script's own seconds (after imports) over the sweep, select and trajectory commands of one timing model."""
    total = 0.0
    for path in model_output.glob("timings__*__untrained_step_0_timing.jsonl"):
        total += sum(json.loads(line)["total_seconds"] for line in path.read_text().splitlines() if line.strip())
    return total


def _op_board(job: dict, provenance: dict) -> dict:
    """Pre-registration 03 Amendment 2 (boards): the CUDA-vs-CPU featurizer check, then the board script as several
    processes at once (lanes), with the volume committed every BOARD_COMMIT_EVERY_SECONDS."""
    import threading

    from src.featurizers import board_modal_launch_plan as board
    from src.featurizers.featurizer_device_equivalence import compare_featurizers_across_devices
    from src.utils.run_provenance import INJECTED_PROVENANCE_VARIABLE

    equivalence = compare_featurizers_across_devices(BOARD_DEVICE)
    if not equivalence["matches"]:
        raise RuntimeError(f"CUDA vs CPU featurizer check failed (Amendment 2 item 7): {equivalence}")
    env = {**os.environ, INJECTED_PROVENANCE_VARIABLE: json.dumps(provenance, default=str), "PYTHONPATH": CONTAINER_REPO_ROOT}
    runs_root, output_root = f"{RESULTS_MOUNT}/{board.RUNS_ROOT}", Path(RESULTS_MOUNT) / job["output_dir"]
    log_dir = output_root / "_modal_logs" / job["job_id"]
    python, processes = sys.executable, max(1, int(job.get("processes") or 1))
    threads = max(1, board.CONTAINER_THREADS // processes)
    stop = threading.Event()

    def commit_periodically() -> None:
        while not stop.wait(BOARD_COMMIT_EVERY_SECONDS):
            try:
                results_volume.commit()
            except Exception as error:  # noqa: BLE001 -- the final commit in the job wrapper still runs
                print(f"[featurizers-modal] periodic commit failed: {error}", flush=True)

    committer = threading.Thread(target=commit_periodically, daemon=True)
    committer.start()
    detail: dict = {"device_equivalence": equivalence, "processes": processes, "threads_per_process": threads}
    try:
        if job["operation"] == "board_sweep_select":
            lanes = [[board.board_script_command(python, "sweep", link["label_template"], device=BOARD_DEVICE, runs_root=runs_root,
                                                 output_root=str(output_root), threads=threads)] for link in job["links"]]
            detail["sweep_lanes"] = _board_run_lanes(lanes, env, log_dir)
            _board_raise_on_failure(job, detail["sweep_lanes"])
            select = [[board.board_script_command(python, "select", job["links"][0]["label_template"], device=BOARD_DEVICE, runs_root=runs_root,
                                                  output_root=str(output_root), sweep_models=board.SWEEP_MODELS,
                                                  threads=board.CONTAINER_THREADS)]]
            detail["select_lanes"] = _board_run_lanes(select, env, log_dir / "select")
            _board_raise_on_failure(job, detail["select_lanes"])
        elif job["operation"] == "board_trajectory":
            lanes = [[board.board_script_command(python, "trajectory", model, device=BOARD_DEVICE, runs_root=runs_root, output_root=str(output_root),
                                                 steps=steps, threads=threads) for model, steps in lane]
                     for lane in board.trajectory_lanes(job["links"], processes)]
            detail["lanes"] = _board_run_lanes(lanes, env, log_dir)
            _board_raise_on_failure(job, detail["lanes"])
        elif job["operation"] == "board_timing":
            models = [link["label_template"] for link in job["links"]]
            detail["timing"] = {"container_start_seconds": time.time() - CONTAINER_STARTED_AT, "levels": {}}
            for level in board.TIMING_CONCURRENCY_LEVELS:
                level_root = output_root / f"P{level}"
                level_threads = max(1, board.CONTAINER_THREADS // level)
                lanes = [[board.board_script_command(python, stage, model, device=BOARD_DEVICE, runs_root=runs_root, output_root=str(level_root / model),
                                                     sweep_models=(model,), untrained=True, threads=level_threads)
                          for stage in ("sweep", "select", "trajectory")] for model in models[:level]]
                lane_results = _board_run_lanes(lanes, env, log_dir / f"P{level}")
                _board_raise_on_failure(job, lane_results)
                compute = [_board_untrained_compute_seconds(level_root / model / model) for model in models[:level]]
                detail["timing"]["levels"][str(level)] = {
                    "lanes": level, "threads_per_process": level_threads, "lane_wall_seconds": [r["wall_seconds"] for r in lane_results],
                    "lane_compute_seconds": compute, "max_lane_wall_seconds": max(r["wall_seconds"] for r in lane_results),
                    "max_lane_compute_seconds": max(compute), "link_equivalents_per_lane": board.TIMING_LINK_EQUIVALENTS_PER_MODEL}
                print(f"[featurizers-modal] board timing P={level}: lanes {[round(r['wall_seconds'], 1) for r in lane_results]} s "
                      f"wall, {[round(c, 1) for c in compute]} s compute", flush=True)
        else:
            raise ValueError(f"unknown board operation {job['operation']!r}")
    finally:
        stop.set()
    return {"status": "completed", **detail}


OPERATIONS = {"sweep": _op_sweep, "seeds": _op_seeds, "manifold": _op_manifold, "chain_fits": _op_chain_fits,
              "chain_metrics": _op_chain_metrics, "featurizer_space_geometry": _op_featurizer_space_geometry,
              "timing_gpu": _op_timing_gpu, "timing_cpu": _op_timing_cpu,
              **{operation: _op_p08 for operation in ("p08_tokens", "p08_fit", "p08_metrics", "p08_links", "p08_swap")},
              **{operation: _op_board for operation in ("board_sweep_select", "board_trajectory", "board_timing")}}


def _run_featurizer_job_in_container(job: dict, provenance: dict) -> dict:
    import torch

    started = time.time()
    if job["resource"].startswith("gpu") and not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in the GPU container")
    if job["smoke_test"] != job["output_dir"].endswith("_SMOKE_TEST"):
        raise ValueError(f"smoke_test={job['smoke_test']} but output_dir={job['output_dir']!r}")
    results_volume.reload()  # see the outputs of earlier waves
    third_party = verify_pinned_third_party_code()
    container_provenance = {**provenance, "third_party": third_party, "modal": {
        "app": APP_NAME, "job_id": job["job_id"], "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu_count": os.cpu_count(), "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"), "smoke_test": job["smoke_test"]}}
    try:
        detail = OPERATIONS[job["operation"]](job, container_provenance)
    except SystemExit as refusal:  # the script's own out-of-order refusals: report them as a failed job
        raise RuntimeError(f"{job['job_id']} refused by the script: {refusal}") from None
    finally:
        results_volume.commit()  # partial outputs too (a relaunch resumes from completed fits)
    return {"job_id": job["job_id"], "output_dir_on_volume": job["output_dir"], **container_provenance["modal"], **detail,
            "wall_clock_seconds": time.time() - started}


_COMMON_FUNCTION_OPTIONS = dict(volumes={RESULTS_MOUNT: results_volume}, retries=0, max_containers=MAX_CONCURRENT_CONTAINERS,
                                scaledown_window=SCALEDOWN_WINDOW_SECONDS, timeout=STATIC_FUNCTION_TIMEOUT_SECONDS)


# Container sizes are mirrored from modal_launch_plan.GPU_CONTAINER / CPU_CONTAINER (the prices come from there;
# a test checks they agree). They are literals here because src is not importable in the image-build container.
GPU_FUNCTION_RESOURCES = dict(gpu="A100-40GB", cpu=2.0, memory=16 * 1024)
CPU_FUNCTION_RESOURCES = dict(cpu=4.0, memory=8 * 1024)


@app.function(**GPU_FUNCTION_RESOURCES, **_COMMON_FUNCTION_OPTIONS)
def run_featurizer_job_on_gpu(job: dict, provenance: dict) -> dict:
    return _run_featurizer_job_in_container(job, provenance)


@app.function(**CPU_FUNCTION_RESOURCES, **_COMMON_FUNCTION_OPTIONS)
def run_featurizer_job_on_cpu(job: dict, provenance: dict) -> dict:
    return _run_featurizer_job_in_container(job, provenance)


BOARD_GPU_FUNCTION_RESOURCES = dict(gpu="A100-40GB", cpu=8.0, memory=32 * 1024)  # = modal_launch_plan.BOARD_GPU_CONTAINER


@app.function(**BOARD_GPU_FUNCTION_RESOURCES, **_COMMON_FUNCTION_OPTIONS)
def run_board_featurizer_job_on_gpu(job: dict, provenance: dict) -> dict:
    return _run_featurizer_job_in_container(job, provenance)


# ----------------------------------------------------------------------------------------- local: plan and refusals

def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_timing_profile(path: str | Path | None, required: bool):
    """The measured profile from the timing run's record, else (only if not required) the section 6.2
    extrapolation. Pre-registered launches require the measured one (section 7.3)."""
    from src.featurizers.modal_launch_plan import extrapolated_timing_profile, timing_profile_from_timing_run

    resolved = resolve_repo_path(path) if path else None
    if resolved is not None and resolved.exists():
        return timing_profile_from_timing_run(json.loads(resolved.read_text()), source=f"MEASURED: {resolved.relative_to(REPO_ROOT) if resolved.is_relative_to(REPO_ROOT) else resolved}")
    if required:
        raise SystemExit(f"Refusing to launch: no measured timing profile at {path} (pre-registration 03 section 7.3: "
                         f"the Modal timing run replaces the section 6.2 extrapolation before any 'go'; run "
                         f"--timing-run first and commit its timing_run.json)")
    return extrapolated_timing_profile()


EXPERIMENTS = ("prereg03", "prereg08", "prereg11", "prereg03_boards")
PREREG08_DECISION_PATH = REPO_ROOT / "results" / "featurizer_improvements_decision" / "decision.json"


def prereg08_stage1_winner(decision_path: Path = PREREG08_DECISION_PATH) -> str | None:
    """The stage-2 configuration chosen by the committed stage-1 decision (scripts/decide_featurizer_improvements_outcome.py)."""
    if not Path(decision_path).exists():
        return None
    return json.loads(Path(decision_path).read_text()).get("stage2", {}).get("winner_config_id")


def launch_catalog(smoke_test: bool, timing_run: bool, experiment: str = "prereg03", p08_winner: str = "",
                   decision_path: Path = PREREG08_DECISION_PATH):
    from src.featurizers.modal_launch_plan import preregistered_jobs, smoke_test_jobs, timing_run_jobs

    if smoke_test and timing_run:
        raise SystemExit("--smoke-test and --timing-run are separate launches")
    if experiment not in EXPERIMENTS:
        raise SystemExit(f"--experiment must be one of {EXPERIMENTS}")
    if experiment == "prereg08":
        from src.featurizers.prereg08_plan import prereg08_jobs, prereg08_stage2_jobs

        if timing_run:
            raise SystemExit("pre-registration 08 uses the committed timing run; --timing-run does not apply")
        if smoke_test or not p08_winner:
            return prereg08_jobs(smoke=smoke_test)
        decided = prereg08_stage1_winner(decision_path)
        if decided != p08_winner:  # stage 2 refits the winner of the PRE-REGISTERED stage-1 table, nothing else
            raise SystemExit(f"Refusing stage 2: --p08-winner {p08_winner!r} is not the committed stage-1 decision's winner "
                             f"({decided!r} in {decision_path})")
        return prereg08_jobs() + prereg08_stage2_jobs(p08_winner)
    if experiment == "prereg11":
        from src.featurizers.prereg11_dense_plan import prereg11_jobs, prereg11_smoke_jobs

        if timing_run or p08_winner:
            raise SystemExit("pre-registration 11 uses the committed timing run and the committed pre-registration 08 winners")
        return prereg11_smoke_jobs() if smoke_test else prereg11_jobs()
    if experiment == "prereg03_boards":
        from src.featurizers.board_modal_launch_plan import board_jobs, board_timing_jobs

        if smoke_test or p08_winner:
            raise SystemExit("boards: the timing run (--timing-run: untrained step-0 checkpoints at the real sizes, on CUDA) "
                             "is the smoke test; --p08-winner does not apply")
        return board_timing_jobs() if timing_run else board_jobs()
    if p08_winner:
        raise SystemExit("--p08-winner applies to --experiment prereg08 only")
    return timing_run_jobs() if timing_run else smoke_test_jobs() if smoke_test else preregistered_jobs()


@dataclasses.dataclass
class PreparedLaunch:
    mode: str  # preregistered | smoke | timing
    order: object  # LaunchOrder
    estimates: list
    budget: object  # BudgetCheck
    budget_item: str
    profile: object  # TimingProfile
    typical_usd: float
    worst_case_usd: float


def prepare_launch(*, jobs: str, smoke_test: bool, timing_run: bool, timing_profile_path: str | None,
                   read_volume_state, provenance: dict, confirm_estimate_usd: float,
                   ledger_path: Path | None = None, out=print, experiment: str = "prereg03", p08_winner: str = "",
                   decision_path: Path = PREREG08_DECISION_PATH) -> PreparedLaunch:
    """Everything before the first Modal job, with injected I/O (tests fake the volume, provenance and ledger).
    Prints the estimate, then refuses (SystemExit) on: unordered jobs or missing checkpoints, a dirty tree
    (non-smoke), the budget guard, or a confirmation that differs from the worst-case total."""
    from src.featurizers.modal_launch_plan import (
        GPU_CONTAINER, CPU_CONTAINER, confirmation_matches_estimate, estimate_jobs, estimate_lines, plan_launch_order,
        required_gate_checkpoint_dirs, select_jobs, total_usd,
    )
    from src.utils.modal_budget_guard import COMPUTE_LEDGER_PATH, compute_budget_check
    from src.utils.run_provenance import require_clean_tree_unless_smoke_test

    mode = "timing" if timing_run else "smoke" if smoke_test else "preregistered"
    catalog = launch_catalog(smoke_test, timing_run, experiment, p08_winner, decision_path)
    if timing_run and jobs.strip():
        raise SystemExit("--timing-run launches both timing jobs; --jobs does not apply")
    if experiment == "prereg03_boards":  # the board cost model, and the processes per container it measured
        from src.featurizers.board_modal_launch_plan import best_processes, board_jobs, load_board_timing_profile

        profile = load_board_timing_profile(BOARD_TIMING_PROFILE_PATH, required=(mode == "preregistered"))
        if mode == "preregistered":
            catalog = board_jobs(processes=best_processes(profile))
    else:
        profile = load_timing_profile(timing_profile_path, required=(mode == "preregistered"))
    selected = select_jobs(catalog, jobs)
    output_dirs = sorted({job.output_dir for job in selected})
    if len(output_dirs) != 1:
        raise SystemExit(f"one launch writes one output dir, got {output_dirs}")
    gate_dirs = sorted({d for job in catalog for d in required_gate_checkpoint_dirs(job)})
    state = read_volume_state(output_dirs[0], gate_dirs)
    order = plan_launch_order(selected, state, catalog)
    for job in order.already_complete:
        out(f"  {job.job_id}: already complete on the volume, not relaunched")
    if not order.jobs:
        raise SystemExit("Nothing to launch: every selected job is complete on the volume.")
    estimates = estimate_jobs(order.jobs, profile)
    budget_items = sorted({job.budget_item for job in order.jobs})
    if len(budget_items) != 1:
        raise SystemExit(f"one launch must use one budget item, got {budget_items}")
    worst_case_usd, typical_usd = total_usd(estimates), total_usd(estimates, worst_case=False)
    out(f"{mode.upper()} LAUNCH: {len(order.jobs)} job(s) in {len(order.waves)} wave(s) -> volume "
        f"{RESULTS_VOLUME_NAME}:{output_dirs[0]}/  (profile: {profile.source})")
    out(f"prices per container-second: GPU container ${GPU_CONTAINER.usd_per_second:.8f} "
        f"(A100-40GB $0.000583 + {GPU_CONTAINER.cpu_cores:g} cores + {GPU_CONTAINER.memory_gib} GiB), "
        f"CPU container ${CPU_CONTAINER.usd_per_second:.8f} ({CPU_CONTAINER.cpu_cores:g} cores + {CPU_CONTAINER.memory_gib} GiB)")
    for index, wave in enumerate(order.waves, start=1):
        out(f"  wave {index}: {', '.join(job.job_id for job in wave)}")
    for line in estimate_lines(estimates):
        out(line)
    budget = compute_budget_check(budget_items[0], worst_case_usd, ledger_path=ledger_path or COMPUTE_LEDGER_PATH)
    for line in budget.summary_lines():
        out("  " + line)
    if order.problems:
        raise SystemExit("Refusing to launch (order / preconditions):\n  " + "\n  ".join(order.problems))
    require_clean_tree_unless_smoke_test(provenance, smoke_test)
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, worst_case_usd):
        raise SystemExit(f"Not launching: pass --confirm-estimate-usd {worst_case_usd:.2f} (the WORST-CASE total; typical "
                         f"${typical_usd:.2f}) to confirm this estimate (got {confirm_estimate_usd:.2f}). "
                         f"Only do this after David has said 'go' for it.")
    return PreparedLaunch(mode, order, estimates, budget, budget_items[0], profile, typical_usd, worst_case_usd)


def dry_estimate(jobs: str = "", smoke_test: bool = False, timing_run: bool = False,
                 timing_profile_path: str | None = DEFAULT_TIMING_PROFILE_PATH, volume_state=None,
                 experiment: str = "prereg03", p08_winner: str = "") -> dict:
    """Print the estimate the launcher would print (no Modal call, no ledger or record write). The volume is
    assumed empty except for the gate checkpoints (pass a VolumeState to change that); order problems are
    printed, not raised. Uses the measured profile if it exists, else the section 6.2 extrapolation."""
    from src.featurizers.modal_launch_plan import (
        VolumeState, estimate_jobs, estimate_lines, plan_launch_order, required_gate_checkpoint_dirs, select_jobs,
        total_usd,
    )

    if experiment == "prereg08" and p08_winner:  # a dry estimate may price any candidate's stage 2
        from src.featurizers.prereg08_plan import prereg08_jobs, prereg08_stage2_jobs

        catalog = prereg08_jobs() + prereg08_stage2_jobs(p08_winner)
    else:
        catalog = launch_catalog(smoke_test, timing_run, experiment)
    if experiment == "prereg03_boards":
        from src.featurizers.board_modal_launch_plan import best_processes, board_jobs, load_board_timing_profile

        profile = load_board_timing_profile(BOARD_TIMING_PROFILE_PATH, required=False)
        if not timing_run:
            catalog = board_jobs(processes=best_processes(profile))
    else:
        profile = load_timing_profile(timing_profile_path, required=False)
    selected = select_jobs(catalog, "" if timing_run else jobs)
    if volume_state is None:
        volume_state = VolumeState(gate_checkpoint_dirs=frozenset(d for job in catalog for d in required_gate_checkpoint_dirs(job)))
    order = plan_launch_order(selected, volume_state, catalog)
    estimates = estimate_jobs(order.jobs, profile)
    print(f"DRY ESTIMATE ({'timing run' if timing_run else 'smoke test' if smoke_test else 'pre-registered'}): "
          f"{len(order.jobs)} job(s), jobs={jobs or '(all)'}; profile: {profile.source}")
    for line in estimate_lines(estimates):
        print(line)
    for problem in order.problems:
        print(f"  would refuse: {problem}")
    return {"jobs": [e.to_dict() for e in estimates], "typical_usd": total_usd(estimates, worst_case=False),
            "worst_case_total_usd": total_usd(estimates), "problems": list(order.problems)}


def _read_volume_state_from_volume(output_dir: str, gate_checkpoint_dirs: list[str]):
    """READ-ONLY listing of the results volume (launch entrypoint only): the sparsity selection, saved fits and
    metric files under output_dir, and which gate checkpoint dirs exist."""
    from src.featurizers.modal_launch_plan import VolumeState

    def with_rate_limit_retries(call, attempts: int = 8, first_wait_seconds: float = 5.0):
        """Modal rate-limits Volume listings (ResourceExhaustedError) when the volume is busy; back off and retry."""
        for attempt in range(attempts):
            try:
                return call()
            except modal.exception.ResourceExhaustedError:
                if attempt == attempts - 1:
                    raise
                wait = first_wait_seconds * 2 ** attempt
                print(f"[featurizers-modal] volume listing rate-limited; retrying in {wait:.0f} s", flush=True)
                time.sleep(wait)

    def names(path: str) -> list[str]:
        try:
            return with_rate_limit_retries(lambda: [Path(entry.path).name for entry in results_volume.listdir(path)])
        except (FileNotFoundError, modal.exception.NotFoundError):
            return []

    try:
        selection = json.loads(with_rate_limit_retries(
            lambda: b"".join(results_volume.read_file(f"{output_dir}/sparsity_selection.json"))))
        selected = int(selection["selected_active_blocks"])
    except (FileNotFoundError, modal.exception.NotFoundError):
        selected = None
    states = {Path(n).stem for n in names(f"{output_dir}/featurizer_states") if n.endswith(".pt")}
    fits = {Path(n).stem for n in names(f"{output_dir}/fits") if n.endswith(".json")}
    metrics = {Path(n).stem for n in names(f"{output_dir}/manifold_metrics") if n.endswith(".json")}
    geometry = {Path(n).stem for n in names(f"{output_dir}/featurizer_space_geometry") if n.endswith(".npz")}
    swaps = {Path(n).stem for n in names(f"{output_dir}/swap_metrics") if n.endswith(".json")}
    present = set()
    for parent in sorted({str(Path(d).parent) for d in gate_checkpoint_dirs}):
        present |= {f"{parent}/{name}" for name in names(parent)}
    return VolumeState(selected, frozenset(states & fits), frozenset(metrics),
                       frozenset(d for d in gate_checkpoint_dirs if d in present), frozenset(geometry), frozenset(swaps))


def _read_board_volume_state_from_volume(output_dir: str, run_checkpoint_dirs: list[str]):
    """READ-ONLY listing for the board jobs (Amendment 2): the sparsity selection, every model's trajectory JSONs
    (as '<model>/trajectory/<name>' in fit_labels) and which run checkpoint folders exist."""
    from src.featurizers.board_modal_launch_plan import MODELS
    from src.featurizers.modal_launch_plan import VolumeState

    def retried(call, attempts: int = 8):
        for attempt in range(attempts):
            try:
                return call()
            except modal.exception.ResourceExhaustedError:
                if attempt == attempts - 1:
                    raise
                time.sleep(5.0 * 2 ** attempt)

    def names(path: str) -> list[str]:
        try:
            return retried(lambda: [Path(entry.path).name for entry in results_volume.listdir(path)])
        except (FileNotFoundError, modal.exception.NotFoundError):
            return []

    try:
        selected = int(json.loads(retried(lambda: b"".join(results_volume.read_file(f"{output_dir}/sparsity_selection.json"))))
                       ["selected_active_blocks"])
    except (FileNotFoundError, modal.exception.NotFoundError):
        selected = None
    labels = {f"{model}/trajectory/{Path(name).stem}" for model in MODELS
              for name in names(f"{output_dir}/{model}/trajectory") if name.endswith(".json")}
    present = {directory for directory in run_checkpoint_dirs if names(directory)}
    return VolumeState(selected, frozenset(labels), frozenset(), frozenset(present))


# ----------------------------------------------------------------------------------------- local entrypoint

def _result_line(result: dict) -> str:
    wall = result.get("wall_clock_seconds")
    parts = [f"  {result['job_id']}: {result['status']}"]
    if wall is not None:
        parts.append(f"{wall / 60:.2f} min in the container")
    if result.get("text_source"):
        parts.append(f"text source {result['text_source']}")
    if result.get("error"):
        parts.append(result["error"])
    return ", ".join(parts)


def _run_waves(prepared: PreparedLaunch, provenance: dict) -> list[dict]:
    estimates = {e.job.job_id: e for e in prepared.estimates}
    results, failed = [], set()
    for index, wave in enumerate(prepared.order.waves, start=1):
        calls = {}
        for job in wave:
            blocked = [dep for dep in job.depends_on if dep in failed]
            if blocked:
                failed.add(job.job_id)
                results.append({"job_id": job.job_id, "status": "not_run", "error": f"dependency failed: {blocked}"})
                print(_result_line(results[-1]))
                continue
            function = {"gpu": run_featurizer_job_on_gpu, "gpu_board": run_board_featurizer_job_on_gpu}.get(
                job.resource, run_featurizer_job_on_cpu)
            timed_function = function.with_options(timeout=estimates[job.job_id].worst_case_seconds)
            calls[job.job_id] = (timed_function.spawn(job.to_dict(), provenance), time.time())
        print(f"wave {index}: launched {list(calls)}")
        for job_id, (call, launched) in calls.items():
            try:
                result = call.get()
            except Exception as error:  # noqa: BLE001 -- recorded and reported
                result = {"job_id": job_id, "status": "failed", "error": f"{type(error).__name__}: {error}"}
            result["local_wall_clock_seconds"] = time.time() - launched  # exact for one-job waves (the timing run)
            if result.get("status") not in ("completed", "skipped_already_complete"):
                failed.add(job_id)
            results.append(result)
            print(_result_line(result))
            if result.get("text_source") not in (None, "openwebtext"):
                print(f"  WARNING: {job_id} used the text fallback {result['text_source']!r} (pre-registered, must be reported)")
            if result["local_wall_clock_seconds"] > estimates[job_id].worst_case_seconds + 600:
                print(f"  WARNING: {job_id} took longer than its worst case: stop and tell David.")
    return results


def _write_timing_profile(results: list[dict], provenance: dict, record_path: Path) -> Path | None:
    by_id = {r["job_id"]: r for r in results}
    gpu, cpu = by_id.get("TIMING_gpu", {}), by_id.get("TIMING_cpu_metrics", {})
    if gpu.get("status") != "completed" or cpu.get("status") != "completed":
        print("timing run incomplete: no timing profile written")
        return None
    timing = {"kind": "featurizer_timing_run", "schema_version": 1, "gpu": gpu["timing"], "cpu": cpu["timing"],
              "local": {"gpu_job_wall_clock_seconds": gpu["local_wall_clock_seconds"],
                        "cpu_job_wall_clock_seconds": cpu["local_wall_clock_seconds"]},
              "provenance": provenance, "launch_record": str(record_path.relative_to(REPO_ROOT))}
    TIMING_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamped = TIMING_RESULTS_DIR / f"timing_run_{record_path.stem}.json"
    stamped.write_text(json.dumps(timing, indent=2))
    profile_path = resolve_repo_path(DEFAULT_TIMING_PROFILE_PATH)
    profile_path.write_text(json.dumps(timing, indent=2))
    return profile_path


@app.local_entrypoint()
def main(jobs: str = "", smoke_test: bool = False, timing_run: bool = False,
         timing_profile: str = DEFAULT_TIMING_PROFILE_PATH, confirm_estimate_usd: float = 0.0,
         experiment: str = "prereg03", p08_winner: str = "") -> None:
    from src.featurizers.modal_launch_plan import GPU_CONTAINER, CPU_CONTAINER
    from src.utils.modal_budget_guard import append_pending_launch_row
    from src.utils.run_provenance import collect_run_provenance

    provenance = collect_run_provenance()
    boards = experiment == "prereg03_boards"
    prepared = prepare_launch(jobs=jobs, smoke_test=smoke_test, timing_run=timing_run, timing_profile_path=timing_profile,
                              read_volume_state=_read_board_volume_state_from_volume if boards else _read_volume_state_from_volume,
                              provenance=provenance,
                              confirm_estimate_usd=confirm_estimate_usd, experiment=experiment, p08_winner=p08_winner)
    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix = {"smoke": "_SMOKE_TEST", "timing": "_TIMING_RUN"}.get(prepared.mode, "")
    records_dir = BOARD_LAUNCH_RECORDS_DIR if boards else LAUNCH_RECORDS_DIR
    records_dir.mkdir(parents=True, exist_ok=True)
    record_path = records_dir / f"{timestamp}{suffix}.json"
    record = {
        "app": APP_NAME, "mode": prepared.mode, "experiment": experiment, "p08_winner": p08_winner or None,
        "jobs_pattern": jobs, "results_volume": RESULTS_VOLUME_NAME,
        "containers": {"gpu": dataclasses.asdict(GPU_CONTAINER), "cpu": dataclasses.asdict(CPU_CONTAINER)},
        "usd_per_second": {"gpu": GPU_CONTAINER.usd_per_second, "cpu": CPU_CONTAINER.usd_per_second},
        "budget_item": prepared.budget_item, "estimated_worst_case_total_usd": prepared.worst_case_usd,
        "estimated_typical_total_usd": prepared.typical_usd, "confirm_estimate_usd": confirm_estimate_usd,
        "timing_profile": prepared.profile.to_dict(),
        "budget_before_launch": {**dataclasses.asdict(prepared.budget), "violations": prepared.budget.violations},
        "git_commit": provenance["git_commit"], "provenance": provenance,
        "waves": [[job.job_id for job in wave] for wave in prepared.order.waves],
        "already_complete": [job.job_id for job in prepared.order.already_complete],
        "jobs": [{**e.to_dict(), "job": e.job.to_dict()} for e in prepared.estimates],
        "status": "launching",
    }
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        prepared.budget_item,
        what_ran=f"SAE/BSF {experiment} {prepared.mode}: {len(prepared.estimates)} job(s), jobs={jobs or '(all)'}",
        where_gpu=("Modal / A100-40GB (8 cores, 32 GiB; several board processes per GPU)" if boards else
                   f"Modal / A100-40GB ({GPU_CONTAINER.cpu_cores:g} cores, {GPU_CONTAINER.memory_gib} GiB) + CPU containers"),
        estimated_cost_usd=prepared.worst_case_usd,  # worst case, so the pending row reserves the maximum
        notes=f"est. = worst case = sum of job timeouts (typical ${prepared.typical_usd:.2f}); launch record "
              f"{record_path.relative_to(REPO_ROOT)}; commit {provenance['git_commit'][:7]}",
    )
    print(f"launch record: {record_path}\nledger row appended (fill in the dashboard cost later):\n  {ledger_row}")
    launch_started = time.time()
    results = _run_waves(prepared, provenance)
    record.update(status="finished", results=results, launch_wall_clock_seconds=time.time() - launch_started,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    record_path.write_text(json.dumps(record, indent=2))
    print(f"done; launch record updated: {record_path}")
    if prepared.mode == "timing" and boards:
        board_timing = next((r for r in results if r["job_id"] == "TIMING_BOARD" and r.get("status") == "completed"), None)
        if board_timing is None:
            print("board timing run incomplete: no board timing profile written")
        else:
            BOARD_TIMING_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
            BOARD_TIMING_PROFILE_PATH.write_text(json.dumps({
                "kind": "board_featurizer_modal_timing_run", "timing": board_timing["timing"],
                "device_equivalence": board_timing.get("device_equivalence"), "gpu_name": board_timing.get("gpu_name"),
                "provenance": provenance, "launch_record": str(record_path.relative_to(REPO_ROOT))}, indent=2, default=str))
            print(f"board timing profile written: {BOARD_TIMING_PROFILE_PATH} (commit it before the real launch)")
    elif prepared.mode == "timing":
        profile_path = _write_timing_profile(results, provenance, record_path)
        if profile_path is not None:
            from scripts.build_featurizer_cost_table import cost_table_markdown

            print(f"timing profile written: {profile_path} (commit it before any pre-registered launch)")
            print(cost_table_markdown(load_timing_profile(profile_path, required=True), json.loads(profile_path.read_text())))
