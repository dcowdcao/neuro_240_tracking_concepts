"""Run pre-registration 06 (SAEs and BSFs at every Pythia-160m pretraining checkpoint, L7) on Modal A100s.

Every launch needs an explicit "go" from David (COMPUTE_LEDGER.md). Like modal_apps/run_featurizers_on_modal.py,
this entrypoint prints each job's typical and worst-case minutes and cost and the remaining budget, and REFUSES to
launch unless `--confirm-estimate-usd` equals the printed WORST-CASE total (to the cent). A job's worst case is its
Modal timeout, so the GPU cost of a launch cannot exceed the confirmed total. Other refusals: a non-smoke launch
from a dirty tracked tree; the budget guard (item `pythia_sae_bsf`, or `smoke` for --smoke-test); a job that needs
the sparsity selection before the sweep has written it.

  .venv/bin/modal run modal_apps/run_pythia_featurizers_on_modal.py --smoke-test                 # estimate only
  .venv/bin/modal run modal_apps/run_pythia_featurizers_on_modal.py --smoke-test --confirm-estimate-usd <printed>
  .venv/bin/modal run modal_apps/run_pythia_featurizers_on_modal.py --jobs P1_sweep              # estimate only
  .venv/bin/modal run --detach modal_apps/run_pythia_featurizers_on_modal.py --jobs P1_sweep --confirm-estimate-usd <printed>
  .venv/bin/modal run --detach modal_apps/run_pythia_featurizers_on_modal.py --jobs P3_seeds,P4_chain,P5_cold,P6_null --confirm-estimate-usd <printed>
  .venv/bin/modal run modal_apps/run_pythia_featurizers_on_modal.py --jobs METRICS               # only the missing metrics

Jobs and the cost model: src/featurizers/pythia_modal_launch_plan.py. Fitting and metrics: the stages of
scripts/train_featurizers_on_pythia_checkpoints.py with their pre-registered defaults. Each GPU job downloads its
checkpoints straight from Hugging Face inside the container. Results go to the Modal Volume `neuro240-results` at
featurizers_pythia_160m/ (smoke: featurizers_pythia_160m_SMOKE_TEST/), committed after every saved fit; a job that
is interrupted and launched again skips the fits already saved. The chain job starts each link's manifold metrics
in a CPU container as soon as the link is saved; after the GPU jobs, the entrypoint computes whatever metrics are
still missing. Fetch with `modal volume get neuro240-results featurizers_pythia_160m results/`.

At launch a pending row is appended to COMPUTE_LEDGER.md and a launch record is written to
results/featurizers_pythia_160m_launch_records/<timestamp>.json. Nothing here prints or records a metric value.

Only `modal` and the standard library are imported at module level: this file is also imported inside the
image-build container before `src` is added to the image.
"""

from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # so `src` and `scripts` resolve locally

APP_NAME = "neuro240-pythia-featurizers"
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
HF_CACHE_DIR = "/hf_cache"
OUTPUT_DIR_NAME = "featurizers_pythia_160m"
CONTAINER_REPO_ROOT = "/root"
CHECKPOINT_DOWNLOAD_ROOT = "/tmp/pythia_checkpoint_weights"  # container-local scratch, never the volume
PYTHIA_REPOSITORY = "EleutherAI/pythia-160m"
# Pinned third-party code: the same pins as modal_apps/run_featurizers_on_modal.py (a test checks they are equal).
BSF_REPOSITORY = "https://github.com/goodfire-ai/block-sparse-featurizer"
BSF_COMMIT = "219f121ea82d2b19200d1dac918396e6058d7eb9"
BSF_REQUIREMENT = f"bsf @ git+{BSF_REPOSITORY}@{BSF_COMMIT}"
SAE_MANIFOLD_REPOSITORY = "https://github.com/goodfire-ai/sae-manifold"
SAE_MANIFOLD_COMMIT = "f2632ddbb25f4c670254ceea999058b9ba4b0450"
SAE_MANIFOLD_CONTAINER_DIR = f"{CONTAINER_REPO_ROOT}/third_party/sae-manifold"
SAE_MANIFOLD_CLONE_COMMANDS = [
    f"git clone {SAE_MANIFOLD_REPOSITORY} {SAE_MANIFOLD_CONTAINER_DIR}",
    f"git -C {SAE_MANIFOLD_CONTAINER_DIR} checkout --detach {SAE_MANIFOLD_COMMIT}",
    f'test "$(git -C {SAE_MANIFOLD_CONTAINER_DIR} rev-parse HEAD)" = "{SAE_MANIFOLD_COMMIT}"',
]
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
EXCLUDED_FROM_CONTAINER = {"modal", "pytest", "umap-learn", "imageio-ffmpeg", "seaborn"}
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "featurizers_pythia_160m_launch_records"
GPT2_TIMING_PROFILE_PATH = REPO_ROOT / "results" / "featurizers_gpt2_timing" / "timing_run.json"
STATIC_FUNCTION_TIMEOUT_SECONDS = 10 * 60  # every launch overrides it with the job's worst case (with_options)
SCALEDOWN_WINDOW_SECONDS = 10
MAX_GPU_CONTAINERS, MAX_CPU_CONTAINERS = 4, 24
SMOKE_GPU_TIMEOUT_SECONDS, SMOKE_CPU_TIMEOUT_SECONDS = 20 * 60, 10 * 60


# ----------------------------------------------------------------------------------------- image + volume

def pinned_requirements_for_container(requirements_path: Path = REQUIREMENTS_PATH) -> list[str]:
    """Exact pins from requirements.txt minus EXCLUDED_FROM_CONTAINER (empty inside a container: already built)."""
    import re

    if not requirements_path.exists():
        return []
    pins = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if requirement and re.split(r"[=<>!~\[ ]", requirement, maxsplit=1)[0].lower() not in EXCLUDED_FROM_CONTAINER:
            pins.append(requirement)
    return pins


def _predownload_pythia_tokenizer_and_fallback_text() -> None:
    """Image build step: the Pythia tokenizer and final-checkpoint weights (TransformerLens reads the config from
    them) and WikiText-2 (the last text fallback). OpenWebText is streamed at run time by the sweep job."""
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    AutoTokenizer.from_pretrained(PYTHIA_REPOSITORY)
    AutoModelForCausalLM.from_pretrained(PYTHIA_REPOSITORY)
    load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")


pythia_featurizer_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install(*pinned_requirements_for_container())  # torch from PyPI on Linux = CUDA build
    .pip_install(BSF_REQUIREMENT, extra_options="--no-deps")
    .run_commands(*SAE_MANIFOLD_CLONE_COMMANDS)
    .env({"HF_HOME": HF_CACHE_DIR, "HF_HUB_DISABLE_TELEMETRY": "1"})
    .run_function(_predownload_pythia_tokenizer_and_fallback_text)
    .add_local_python_source("src", "scripts")  # mounted at container start (must stay the last image step)
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=pythia_featurizer_image)


# ----------------------------------------------------------------------------------------- container side

def _output_dir(smoke_test: bool) -> Path:
    return Path(RESULTS_MOUNT) / (OUTPUT_DIR_NAME + ("_SMOKE_TEST" if smoke_test else ""))


def _script_arguments(job: dict, stage: str):
    """The script's parser defaults (the pre-registered settings), smoke settings for smoke jobs, the volume output
    dir, a container-local download folder, and a volume commit after every saved output."""
    import scripts.train_featurizers_on_pythia_checkpoints as script

    args = script.build_argument_parser().parse_args(
        ["--stage", stage, "--output-dir", str(_output_dir(job["smoke_test"])), "--download-root", CHECKPOINT_DOWNLOAD_ROOT,
         "--run-record-tag", job["job_id"]])
    if job["smoke_test"]:
        script.apply_smoke_settings(args)
    if job.get("checkpoint_steps") is not None:
        args.checkpoint_steps = list(job["checkpoint_steps"])
    script.finalize_arguments(args)
    args.on_output_written = results_volume.commit
    return script, args


def _labels_with_metrics(script, args, labels: list[str]) -> list[str]:
    """At the final checkpoint only the selected-l fits get manifold metrics (the sweep's other levels do not)."""
    level = script.gpt2_featurizer_script.read_selection(args)
    final_prefix = f"step{script.FINAL_CHECKPOINT_STEP}__"
    return [label for label in labels if not label.startswith(final_prefix) or f"__l{level}__" in label]


def _run_fitting_job(job: dict, provenance: dict) -> dict:
    started = time.time()
    stage = job["stage"]
    script, args = _script_arguments(job, stage)
    spawned = []

    def start_metrics(labels: list[str]) -> None:
        spawned.append(compute_pythia_featurizer_manifold_metrics_on_cpu.spawn(
            {"job_id": f"{job['job_id']}__metrics", "smoke_test": job["smoke_test"]}, labels, provenance).object_id)

    outcome = script.run_pythia_featurizer_stage(
        args, provenance, stage, on_link_done=start_metrics if stage in ("chain", "null") else None)
    if stage not in ("chain", "null"):
        labels = _labels_with_metrics(script, args, outcome["labels"])
        for start in range(0, len(labels), 4):
            start_metrics(labels[start : start + 4])
    return {"job_id": job["job_id"], "status": "completed", "num_fits": len(outcome["labels"]),
            "text_source": outcome["text_source"], "wall_clock_seconds": time.time() - started,
            "metric_call_ids": spawned}


def _run_metrics_job(job: dict, labels: list[str], provenance: dict) -> dict:
    started = time.time()
    results_volume.reload()  # see the fits saved by the GPU containers
    script, args = _script_arguments(job, "metrics")
    args.labels = list(labels)
    script.run_pythia_featurizer_stage(args, provenance, "metrics")
    return {"job_id": job["job_id"], "status": "completed", "num_fits": len(labels),
            "wall_clock_seconds": time.time() - started}


def _fits_missing_metrics(smoke_test: bool) -> dict:
    """Read-only: {'sweep_complete', 'selected_active_blocks', 'missing'} from the volume."""
    import scripts.train_featurizers_on_pythia_checkpoints as script

    results_volume.reload()
    output_dir = _output_dir(smoke_test)
    selection_path = output_dir / "sparsity_selection.json"
    if not selection_path.exists():
        return {"sweep_complete": False, "selected_active_blocks": None, "missing": []}
    args = script.build_argument_parser().parse_args(["--output-dir", str(output_dir)])
    args.output_dir = output_dir
    fits = sorted(path.stem for path in (output_dir / "fits").glob("*.json")
                  if (output_dir / "featurizer_states" / f"{path.stem}.pt").exists())
    wanted = _labels_with_metrics(script, args, fits)
    missing = [label for label in wanted if not (output_dir / "manifold_metrics" / f"{label}.json").exists()]
    return {"sweep_complete": True, "missing": missing,
            "selected_active_blocks": script.gpt2_featurizer_script.read_selection(args)}


_COMMON_FUNCTION_OPTIONS = dict(volumes={RESULTS_MOUNT: results_volume}, retries=0,
                                scaledown_window=SCALEDOWN_WINDOW_SECONDS, timeout=STATIC_FUNCTION_TIMEOUT_SECONDS)
# Container sizes mirror src/featurizers/pythia_modal_launch_plan.GPU_CONTAINER / CPU_CONTAINER (a test checks it).
GPU_FUNCTION_RESOURCES = dict(gpu="A100-40GB", cpu=2.0, memory=16 * 1024)
CPU_FUNCTION_RESOURCES = dict(cpu=2.0, memory=6 * 1024)


@app.function(**GPU_FUNCTION_RESOURCES, max_containers=MAX_GPU_CONTAINERS, **_COMMON_FUNCTION_OPTIONS)
def fit_pythia_featurizers_on_gpu(job: dict, provenance: dict) -> dict:
    return _run_fitting_job(job, provenance)


@app.function(**CPU_FUNCTION_RESOURCES, max_containers=MAX_CPU_CONTAINERS,
              **{**_COMMON_FUNCTION_OPTIONS, "timeout": 22 * 60})
def compute_pythia_featurizer_manifold_metrics_on_cpu(job: dict, labels: list[str], provenance: dict) -> dict:
    return _run_metrics_job(job, labels, provenance)


@app.function(cpu=0.25, memory=1024, **_COMMON_FUNCTION_OPTIONS)
def list_pythia_fits_missing_metrics(smoke_test: bool) -> dict:
    return _fits_missing_metrics(smoke_test)


# ----------------------------------------------------------------------------------------- local entrypoint

def _smoke_estimates():
    from src.featurizers.pythia_modal_launch_plan import (
        CPU_CONTAINER_USD_PER_SECOND, GPU_CONTAINER_USD_PER_SECOND, JobEstimate,
    )

    gpu = [JobEstimate(job_id, "gpu", 180.0, SMOKE_GPU_TIMEOUT_SECONDS, 180.0 * GPU_CONTAINER_USD_PER_SECOND,
                       SMOKE_GPU_TIMEOUT_SECONDS * GPU_CONTAINER_USD_PER_SECOND)
           for job_id in ("P1_sweep", "P3_seeds", "P4_chain", "P5_cold", "P6_null")]
    cpu = JobEstimate("METRICS", "cpu", 120.0, SMOKE_CPU_TIMEOUT_SECONDS, 120.0 * CPU_CONTAINER_USD_PER_SECOND,
                      4 * SMOKE_CPU_TIMEOUT_SECONDS * CPU_CONTAINER_USD_PER_SECOND, container_calls=4)
    return gpu + [cpu]


def _job_payload(job_id: str, smoke_test: bool) -> dict:
    from scripts.train_featurizers_on_pythia_checkpoints import SMOKE_CHAIN_STEPS
    from src.featurizers.pythia_modal_launch_plan import STAGE_OF_JOB

    checkpoint_steps = None
    if smoke_test:
        checkpoint_steps = {"P4_chain": list(SMOKE_CHAIN_STEPS), "P5_cold": [0]}.get(job_id)
    return {"job_id": job_id, "stage": STAGE_OF_JOB[job_id], "smoke_test": smoke_test, "checkpoint_steps": checkpoint_steps}


@app.local_entrypoint()
def main(jobs: str = "", smoke_test: bool = False, confirm_estimate_usd: float = 0.0) -> None:
    from src.featurizers import pythia_modal_launch_plan as plan
    from src.utils.modal_budget_guard import append_pending_launch_row, compute_budget_check
    from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test

    provenance = collect_run_provenance()
    metrics_only = jobs.strip() == plan.METRICS_JOB_ID
    job_ids = [] if metrics_only else plan.select_job_ids(jobs)
    volume_state = list_pythia_fits_missing_metrics.remote(smoke_test)
    if smoke_test:
        estimates = [e for e in _smoke_estimates() if e.job_id in job_ids or e.job_id == plan.METRICS_JOB_ID]
        profile_source = "fixed smoke-test timeouts"
    else:
        profile = plan.timing_profile_from_gpt2_timing_run(
            json.loads(GPT2_TIMING_PROFILE_PATH.read_text()), f"MEASURED on GPT-2 small: {GPT2_TIMING_PROFILE_PATH.relative_to(REPO_ROOT)}")
        profile_source = profile.source
        selected = volume_state["selected_active_blocks"]
        estimates = [plan.estimate_gpu_job(job_id, profile, selected_active_blocks=None if job_id == "P1_sweep" else selected)
                     for job_id in job_ids]
        num_metric_fits = len(volume_state["missing"]) if metrics_only else plan.num_fits_with_metrics(job_ids)
        estimates.append(plan.estimate_metrics_job(num_metric_fits))
    budget_item = plan.SMOKE_BUDGET_ITEM if smoke_test else plan.BUDGET_ITEM
    worst_case_usd, typical_usd = plan.total_usd(estimates), plan.total_usd(estimates, worst_case=False)
    waves = plan.launch_waves(job_ids)
    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTERED'} LAUNCH: jobs {job_ids or [plan.METRICS_JOB_ID]} -> volume "
          f"{RESULTS_VOLUME_NAME}:{_output_dir(smoke_test).name}/  (timings: {profile_source})")
    print(f"sparsity selection on the volume: {'yes' if volume_state['sweep_complete'] else 'no'}; "
          f"fits on the volume without manifold metrics: {len(volume_state['missing'])}")
    for line in plan.estimate_lines(estimates):
        print(line)
    budget = compute_budget_check(budget_item, worst_case_usd)
    for line in budget.summary_lines():
        print("  " + line)
    problems = plan.order_problems(job_ids, volume_state["sweep_complete"])
    if problems:
        raise SystemExit("Refusing to launch:\n  " + "\n  ".join(problems))
    require_clean_tree_unless_smoke_test(provenance, smoke_test)
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not plan.confirmation_matches_estimate(confirm_estimate_usd, worst_case_usd):
        raise SystemExit(f"Not launching: pass --confirm-estimate-usd {worst_case_usd:.2f} (the WORST-CASE total; typical "
                         f"${typical_usd:.2f}) to confirm this estimate (got {confirm_estimate_usd:.2f}). "
                         f"Only do this after David has said 'go' for it.")

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{'_SMOKE_TEST' if smoke_test else ''}.json"
    record = {"app": APP_NAME, "smoke_test": smoke_test, "jobs": job_ids or [plan.METRICS_JOB_ID], "waves": waves,
              "results_volume": RESULTS_VOLUME_NAME, "output_dir": _output_dir(smoke_test).name, "budget_item": budget_item,
              "estimated_worst_case_total_usd": worst_case_usd, "estimated_typical_total_usd": typical_usd,
              "confirm_estimate_usd": confirm_estimate_usd, "timing_source": profile_source,
              "estimates": [e.to_dict() for e in estimates], "containers": {"gpu": plan.GPU_CONTAINER, "cpu": plan.CPU_CONTAINER},
              "git_commit": provenance["git_commit"], "provenance": provenance, "status": "launching"}
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        budget_item,
        what_ran=f"Pythia-160m SAE/BSF {'SMOKE TEST' if smoke_test else 'pre-reg 06'}: jobs={','.join(job_ids) or plan.METRICS_JOB_ID}",
        where_gpu=f"Modal / A100-40GB ({plan.GPU_CONTAINER['cpu_cores']:g} cores, {plan.GPU_CONTAINER['memory_gib']} GiB) + CPU containers",
        estimated_cost_usd=worst_case_usd,
        notes=f"est. = worst case = sum of job timeouts (typical ${typical_usd:.2f}); launch record "
              f"{record_path.relative_to(REPO_ROOT)}; commit {provenance['git_commit'][:7]}",
    )
    print(f"launch record: {record_path}\nledger row appended (fill in the dashboard cost later):\n  {ledger_row}")

    timeouts = {e.job_id: e.worst_case_seconds for e in estimates}
    results, failed = [], False
    for index, wave in enumerate(waves, start=1):
        if failed:
            results += [{"job_id": job_id, "status": "not_run", "error": "an earlier wave failed"} for job_id in wave]
            continue
        calls = {job_id: fit_pythia_featurizers_on_gpu.with_options(timeout=timeouts[job_id]).spawn(
            _job_payload(job_id, smoke_test), provenance) for job_id in wave}
        print(f"wave {index}: launched {list(calls)}", flush=True)
        for job_id, call in calls.items():
            try:
                result = call.get()
            except Exception as error:  # noqa: BLE001 -- recorded and reported
                result = {"job_id": job_id, "status": "failed", "error": f"{type(error).__name__}: {error}"}
                failed = True
            results.append(result)
            print(f"  {job_id}: {result['status']}" + (f", {result['wall_clock_seconds'] / 60:.1f} min in the container"
                                                    if "wall_clock_seconds" in result else f", {result.get('error')}"), flush=True)
            if result.get("text_source") not in (None, "openwebtext"):
                print(f"  WARNING: {job_id} used the text fallback {result['text_source']!r} (must be reported)")
    for result in results:  # wait for the metric calls the GPU jobs started
        for call_id in result.get("metric_call_ids", []):
            try:
                modal.FunctionCall.from_id(call_id).get()
            except Exception as error:  # noqa: BLE001 -- the final pass below recomputes what is missing
                print(f"  a metrics call failed ({type(error).__name__}); the final pass will retry its fits")
    missing = list_pythia_fits_missing_metrics.remote(smoke_test)["missing"]
    chunks = [missing[start : start + plan.METRICS_FITS_PER_CALL] for start in range(0, len(missing), plan.METRICS_FITS_PER_CALL)]
    if chunks:
        print(f"final metrics pass: {len(missing)} fit(s) in {len(chunks)} CPU call(s)", flush=True)
        metrics_job = {"job_id": "METRICS_final_pass", "smoke_test": smoke_test}
        metric_results = list(compute_pythia_featurizer_manifold_metrics_on_cpu.starmap(
            [(metrics_job, chunk, provenance) for chunk in chunks], return_exceptions=True))
        results.append({"job_id": plan.METRICS_JOB_ID, "status": "completed" if all(isinstance(r, dict) for r in metric_results) else "failed",
                        "calls": len(chunks), "errors": [repr(r) for r in metric_results if not isinstance(r, dict)]})
    record.update(status="finished", results=results,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    record_path.write_text(json.dumps(record, indent=2))
    print(f"done; launch record updated: {record_path}")
