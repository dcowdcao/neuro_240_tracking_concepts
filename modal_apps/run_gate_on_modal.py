"""Run the GPT-2 LoRA-gate fine-tuning grid (pre-registration 01, Part B; v2 data = Amendment 4; training protocol =
Amendment 7 when the grid says `protocol: amendment7`) on Modal A100s.

Every launch needs an explicit "go" from David (COMPUTE_LEDGER.md). This entrypoint enforces that mechanically:
it prints each run's GPU, typical and worst-case minutes and cost, the TYPICAL and WORST-CASE totals, and the
remaining budget, and then REFUSES to launch unless `--confirm-estimate-usd` equals the printed WORST-CASE total
(rounded to cents; under Amendment 7 a run may go to the 10,000-step cap, so a 'go' must cover the maximum). The
budget guard also checks the worst case. Other refusals: any run whose learning rate is still SELECTED_FROM_SWEEP
(tracked per concept: months, days_of_week); a control whose seed-matched treatment has no run_complete.json on the
results volume (Amendment 7a: controls train for exactly the treatment's stopping step, read at launch time); a
non-smoke launch from a dirty tracked tree; a launch the budget guard (src/utils/modal_budget_guard.py) says would
exceed the item's hard cap or the non-reserve total.

  .venv/bin/modal run modal_apps/run_gate_on_modal.py --smoke-test                       # print estimate only
  .venv/bin/modal run modal_apps/run_gate_on_modal.py --only 'diagnostic_v3__*'             # print estimate only
  .venv/bin/modal run modal_apps/run_gate_on_modal.py --only 'diagnostic_v3__*' --confirm-estimate-usd <worst case>
  .venv/bin/python -c "from modal_apps.run_gate_on_modal import dry_estimate; dry_estimate('lr_sweep_v2__*')"

Results go to the Modal Volume `neuro240-results` at gate_runs/<run_name>/ (smoke runs: <run_name>_SMOKE_TEST).
After each pre-registered (non-smoke) run, the container also writes geometry_metrics_by_checkpoint.jsonl via
src.analysis.gate_geometry_metrics.compute_geometry_metrics_for_run_directory, when that function exists.
Fetch with `modal volume get neuro240-results gate_runs/<run_name> results/gate_runs/`.
At launch a pending row is appended to COMPUTE_LEDGER.md and a launch record is written to
results/gate_runs_launch_records/<timestamp>.json. No metric values are printed or recorded here (only timing
and paths), so a pipeline check cannot bias anything.

Only `modal` and the standard library are imported at module level: this file is also imported inside the
image-build container (for the pre-download step) before `src` is added to the image.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime
import fnmatch
import json
import re
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if modal.is_local() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # so `src` resolves locally for add_local_python_source and the entrypoint

APP_NAME = "neuro240-gate"
GATE_GPU = "A100"  # Modal's "A100" = A100 40 GB
MAX_CONCURRENT_CONTAINERS = 10  # the account-wide limit (COMPUTE_LEDGER.md); 8 before 2026-12-06, raised for pre-registration 12 stage 1 with no other app running
SMOKE_TEST_TIMEOUT_SECONDS = 5 * 60
FULL_RUN_TIMEOUT_SECONDS = 45 * 60  # covers the Amendment 7 10,000-step cap (worst case ~35 min) + geometry metrics
RESULTS_VOLUME_NAME = "neuro240-results"
RESULTS_MOUNT = "/results"
HF_CACHE_DIR = "/hf_cache"
SELECTED_FROM_SWEEP = "SELECTED_FROM_SWEEP"
# Placeholder num_steps of an Amendment 7 control until the launcher reads its matched treatment's best_step (Amendment 9).
NUM_STEPS_FROM_MATCHED_TREATMENT = "FROM_MATCHED_TREATMENT"
PROTOCOLS = ("v1", "amendment7")
# Amendment 7a: each control trains for the stopping step of its seed-matched treatment (same concept and seed, on
# the concept's primary arm = the control's swap_arm; NC-unrel's swap_arm april_august = the months treatment).
CONTROL_MATCHED_TREATMENT = {"NC-true-full": "T-full", "NC-unrel-full": "T-full",
                             "NC-true-lora64": "T-lora64", "NC-unrel-lora64": "T-lora64"}
# Phases whose runs can be a control's matched treatment (the diagnostic is calibration, not a grid run).
# Amendment 11: seed 0 is rerun in the seeds phase (with per-checkpoint weights), so only seeds-phase runs match;
# the lr_sweep_v2 runs are used for learning-rate selection only.
MATCHABLE_TREATMENT_PHASES = ("seeds",)
SMOKE_TEST_SUFFIX = "_SMOKE_TEST"
GEOMETRY_METRICS_FUNCTION_NAME = "compute_geometry_metrics_for_run_directory"
GEOMETRY_METRICS_FILENAME = "geometry_metrics_by_checkpoint.jsonl"
# GateRunConfig.data_condition values (pre-registration Amendment 4).
DATA_CONDITIONS = ("counterfactual", "true_order", "unrelated_capitals")
DEFAULT_GRID_PATH = "configs/gate_run_grid.yaml"
LAUNCH_RECORDS_DIR = REPO_ROOT / "results" / "gate_runs_launch_records"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"
# Pinned in requirements.txt but not needed to run the gate in the container (and ripser may need a compiler).
# umap-learn (local MDS/UMAP figures only) and einops (SAE/BSF pipeline; the gate gets it via transformer-lens) are
# excluded so adding their pins did not change the gate image.
EXCLUDED_FROM_GATE_CONTAINER = {"modal", "pytest", "ripser", "matplotlib", "seaborn", "sae-lens", "umap-learn", "einops", "imageio-ffmpeg"}


# ----------------------------------------------------------------------------------------- image + volume

def pinned_requirements_for_gate_container(requirements_path: Path = REQUIREMENTS_PATH) -> list[str]:
    """Exact pins from requirements.txt minus EXCLUDED_FROM_GATE_CONTAINER. Empty inside a Modal container,
    where requirements.txt is absent and the image is already built (it is never rebuilt there)."""
    if not requirements_path.exists():
        return []
    pins = []
    for line in requirements_path.read_text().splitlines():
        requirement = line.split("#", 1)[0].strip()
        if not requirement:
            continue
        name = re.split(r"[=<>!~\[ ]", requirement, maxsplit=1)[0].lower()
        if name not in EXCLUDED_FROM_GATE_CONTAINER:
            pins.append(requirement)
    return pins


def _predownload_gpt2_and_wikitext2() -> None:
    """Image build step: cache everything a gate run loads from the HF Hub, so runs need no network."""
    from datasets import load_dataset
    from transformer_lens import HookedTransformer
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    GPT2TokenizerFast.from_pretrained("gpt2")
    GPT2LMHeadModel.from_pretrained("gpt2")
    HookedTransformer.from_pretrained("gpt2", device="cpu")  # also caches the config/tokenizer files TL requests
    for split in ("train", "validation"):
        load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)


gate_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*pinned_requirements_for_gate_container())  # torch from PyPI on Linux = CUDA build
    .env({"HF_HOME": HF_CACHE_DIR})
    .run_function(_predownload_gpt2_and_wikitext2)
    .env({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    .add_local_python_source("src")  # mounted at container start (must stay the last image step)
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=gate_image)


# ----------------------------------------------------------------------------------------- remote functions

def _geometry_metrics_function():
    """compute_geometry_metrics_for_run_directory if src.analysis.gate_geometry_metrics defines it, else None."""
    import src.analysis.gate_geometry_metrics as gate_geometry_metrics

    return getattr(gate_geometry_metrics, GEOMETRY_METRICS_FUNCTION_NAME, None)


def _compute_geometry_metrics_and_commit(output_dir: Path) -> dict:
    """Post-run geometry metrics (non-smoke runs). A failure here is reported, not raised: the training outputs are
    already committed, and a later relaunch of the same run recomputes the missing metrics (see the skip path)."""
    function = _geometry_metrics_function()
    if function is None:
        return {"geometry_metrics_status": f"skipped: {GEOMETRY_METRICS_FUNCTION_NAME} not defined"}
    started = time.time()
    try:
        records = function(output_dir)
        status = {"geometry_metrics_status": "completed", "geometry_metrics_checkpoints": len(records)}
    except Exception as error:  # noqa: BLE001 -- surfaced in the launch record
        (output_dir / GEOMETRY_METRICS_FILENAME).unlink(missing_ok=True)  # partial file would block the recompute
        status = {"geometry_metrics_status": "failed", "geometry_metrics_error": f"{type(error).__name__}: {error}"}
    finally:
        results_volume.commit()
    return {**status, "geometry_metrics_seconds": round(time.time() - started, 2)}


def _run_gate_condition_in_container(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    import os

    import torch

    from src.training.finetune_gpt2_calendar_gate import GateRunConfig, run_gate_finetuning

    started = time.time()
    config = GateRunConfig(**{**config_dict, "device": "cuda"})
    if smoke_test != config.run_name.endswith(SMOKE_TEST_SUFFIX):
        raise ValueError(f"smoke_test={smoke_test} but run_name={config.run_name!r} (smoke runs end in {SMOKE_TEST_SUFFIX})")
    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device in the container")
    output_dir = Path(RESULTS_MOUNT) / "gate_runs" / config.run_name
    result = {"run_name": config.run_name, "output_dir_on_volume": str(output_dir.relative_to(RESULTS_MOUNT)),
              "gpu_name": torch.cuda.get_device_name(0)}
    if not smoke_test and (output_dir / "run_complete.json").exists():
        geometry = {}
        if not (output_dir / GEOMETRY_METRICS_FILENAME).exists():  # e.g. metrics failed or were added later
            geometry = _compute_geometry_metrics_and_commit(output_dir)
        return {**result, **geometry, "status": "skipped_already_complete", "wall_clock_seconds": time.time() - started}

    container_provenance = {
        **provenance,
        "modal": {"app": APP_NAME, "gpu_name": result["gpu_name"], "torch_version": torch.__version__,
                  "torch_cuda_version": torch.version.cuda, "modal_task_id": os.environ.get("MODAL_TASK_ID"),
                  "smoke_test": smoke_test},
    }
    try:
        # Commit the Volume after every evaluation so accuracy can be monitored mid-run
        # (scripts/monitor_gate_run_accuracy.py).
        summary = run_gate_finetuning(config, output_dir, container_provenance, on_checkpoint=lambda _record: results_volume.commit())
    finally:
        results_volume.commit()  # persist partial outputs too, for debugging a failed run
    geometry = {} if smoke_test else _compute_geometry_metrics_and_commit(output_dir)
    checkpoint_timing = []
    behaviour_log = output_dir / "behaviour_by_checkpoint.jsonl"
    if behaviour_log.exists():  # timing only; metric values are deliberately not returned
        for line in behaviour_log.read_text().splitlines():
            record = json.loads(line)
            checkpoint_timing.append([record["step"], round(record["seconds_elapsed"], 2)])
    return {**result, **summary, **geometry, "status": "completed",
            "checkpoint_step_and_seconds_elapsed": checkpoint_timing,
            "wall_clock_seconds": time.time() - started}


_REMOTE_FUNCTION_OPTIONS = dict(
    gpu=GATE_GPU, volumes={RESULTS_MOUNT: results_volume}, retries=0, max_containers=MAX_CONCURRENT_CONTAINERS
)


@app.function(timeout=SMOKE_TEST_TIMEOUT_SECONDS, **_REMOTE_FUNCTION_OPTIONS)
def run_one_gate_condition_smoke(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """Smoke-test runs: capped at 5 minutes (timeout covers container startup + execution)."""
    return _run_gate_condition_in_container(config_dict, smoke_test, provenance)


@app.function(timeout=FULL_RUN_TIMEOUT_SECONDS, **_REMOTE_FUNCTION_OPTIONS)
def run_one_gate_condition(config_dict: dict, smoke_test: bool, provenance: dict) -> dict:
    """Pre-registered runs (training + geometry metrics): capped at 45 minutes."""
    return _run_gate_condition_in_container(config_dict, smoke_test, provenance)


# ----------------------------------------------------------------------------------------- run grid (pure)

def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


# Keys a grid with `inherit_from: <main grid>` (pre-registration 09) takes from its parent when it does not set them,
# so its conditions and learning rates cannot drift from the main gate's.
INHERITED_GRID_KEYS = ("conditions", "selected_learning_rates", "shared_run_config", "protocol", "gpu")
INHERITED_SWEEP_PHASES_KEY = "inherited_learning_rate_sweep_phases"


def load_gate_run_grid(path: str | Path = DEFAULT_GRID_PATH) -> dict:
    import yaml

    grid = yaml.safe_load(resolve_repo_path(path).read_text())
    if "inherit_from" in grid:  # absent from the main grid: no change for it
        parent = load_gate_run_grid(grid["inherit_from"])
        for key in INHERITED_GRID_KEYS:
            grid.setdefault(key, copy.deepcopy(parent[key]))
        grid[INHERITED_SWEEP_PHASES_KEY] = {phase: copy.deepcopy(blocks) for phase, blocks in parent["phases"].items()
                                            if phase.startswith("lr_sweep")}
    return grid


def _format_learning_rate(learning_rate: float) -> str:
    return f"{learning_rate:.0e}"  # 3e-04


def _as_learning_rate(value) -> float | str:
    if value == SELECTED_FROM_SWEEP:
        return SELECTED_FROM_SWEEP
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"learning rate must be a number or {SELECTED_FROM_SWEEP}, got {value!r}")
    return float(value)


def _swap_arm_concepts() -> dict[str, str]:
    from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS

    return {arm: concept for arm, (concept, _pair, _order) in SWAP_ARMS.items()}


def _sweep_learning_rates(grid: dict) -> dict[tuple[str, str], set[float]]:
    """(concept, condition) -> the LRs swept for it; a selected LR must be one of these."""
    swept: dict[tuple[str, str], set[float]] = {}
    phases = {**grid.get(INHERITED_SWEEP_PHASES_KEY, {}), **grid["phases"]}  # inherited: pre-registration 09 grids
    for phase, block in phases.items():
        if not phase.startswith("lr_sweep"):  # e.g. the Amendment 7d diagnostic's LRs are not selectable
            continue
        for b in block:
            if "learning_rates" in b:
                for condition in b["conditions"]:
                    swept.setdefault((b["concept"], condition), set()).update(float(lr) for lr in b["learning_rates"])
    return swept


def grid_protocol(grid: dict) -> str:
    protocol = grid.get("protocol", "v1")
    if protocol not in PROTOCOLS:
        raise ValueError(f"grid protocol must be one of {PROTOCOLS}, got {protocol!r}")
    return protocol


def full_run_base_config(grid: dict) -> dict:
    """shared_run_config, plus AMENDMENT7_SETTINGS (the single source of truth, src/utils/gate_run_settings.py)
    under `protocol: amendment7`."""
    from src.utils.gate_run_settings import AMENDMENT7_SETTINGS

    base = dict(grid["shared_run_config"])
    if grid_protocol(grid) == "amendment7":
        base.update(AMENDMENT7_SETTINGS)
    return base


def is_control_condition(condition: str) -> bool:
    return condition in CONTROL_MATCHED_TREATMENT


def find_matched_treatment_run(control: dict, runs: list[dict]) -> dict | None:
    """The seed-matched treatment of a control (Amendment 7a): condition CONTROL_MATCHED_TREATMENT[control],
    same swap_arm (the concept's primary arm), seed and learning rate, in a MATCHABLE_TREATMENT_PHASES phase.
    Amendment 11: for every seed, including 0, that is the seeds-phase run. None while the LR is still SELECTED_FROM_SWEEP."""
    config = control["config"]
    if config["learning_rate"] == SELECTED_FROM_SWEEP:
        return None
    wanted = CONTROL_MATCHED_TREATMENT[control["condition"]]
    matches = [r for r in runs
               if r["phase"] in MATCHABLE_TREATMENT_PHASES and r["condition"] == wanted
               and r["config"]["data_condition"] == "counterfactual"
               and r["config"]["swap_arm"] == config["swap_arm"] and r["config"]["seed"] == config["seed"]
               and r["config"]["learning_rate"] == config["learning_rate"]]
    if len(matches) != 1:
        raise ValueError(f"{control['run_name']}: expected exactly one matched {wanted} run, got "
                         f"{[r['run_name'] for r in matches]}")
    return matches[0]


def expand_gate_run_grid(grid: dict) -> list[dict]:
    """One dict per run: run_name, phase, condition, concept, gpu, expected_minutes (typical), worst_case_minutes,
    budget_item, config (GateRunConfig kwargs). Learning rates of `learning_rate: SELECTED_FROM_SWEEP` blocks
    resolve from selected_learning_rates[<learning_rate_concept>][<condition's learning_rate_from>] and stay
    SELECTED_FROM_SWEEP until filled in (the launcher refuses such runs).

    Under `protocol: amendment7`, controls get early_stopping=False and num_steps NUM_STEPS_FROM_MATCHED_TREATMENT,
    with config.extra.matched_treatment_run naming the treatment whose best_step resolve_control_num_steps
    reads at launch time."""
    conditions, selected = grid["conditions"], grid["selected_learning_rates"]
    arm_concepts, swept = _swap_arm_concepts(), _sweep_learning_rates(grid)
    amendment7 = grid_protocol(grid) == "amendment7"
    base_config = full_run_base_config(grid)
    expected_minutes = float(grid["expected_minutes_per_run"])
    worst_case_minutes = float(grid.get("worst_case_minutes_per_run", expected_minutes))
    if worst_case_minutes < expected_minutes:
        raise ValueError(f"worst_case_minutes_per_run {worst_case_minutes} < expected_minutes_per_run {expected_minutes}")
    runs = []
    for phase, blocks in grid["phases"].items():
        for block in blocks:
            if ("learning_rates" in block) == ("learning_rate" in block):
                raise ValueError(f"{phase} block needs exactly one of learning_rates / learning_rate: {block}")
            concept, swap_arm = block["concept"], block["swap_arm"]
            if arm_concepts.get(swap_arm) != concept:
                raise ValueError(f"swap_arm {swap_arm!r} is not an arm of concept {concept!r}: {block}")
            learning_rate_concept = block.get("learning_rate_concept", concept)
            if learning_rate_concept not in selected:
                raise ValueError(f"no selected_learning_rates for concept {learning_rate_concept!r}: {block}")
            arm_label = block.get("arm_label", swap_arm)
            for condition in block["conditions"]:
                spec = conditions[condition]
                if spec["data_condition"] not in DATA_CONDITIONS:
                    raise ValueError(f"{condition}: data_condition must be one of {DATA_CONDITIONS}, got {spec}")
                if "learning_rates" in block:
                    learning_rates = [(_as_learning_rate(lr), True) for lr in block["learning_rates"]]
                else:
                    if block["learning_rate"] != SELECTED_FROM_SWEEP:
                        raise ValueError(f"seeds blocks take learning_rate: {SELECTED_FROM_SWEEP}, got {block}")
                    source = spec["learning_rate_from"]
                    learning_rate = _as_learning_rate(selected[learning_rate_concept][source])
                    if learning_rate != SELECTED_FROM_SWEEP and learning_rate not in swept.get(
                            (learning_rate_concept, source), set()):
                        raise ValueError(f"selected_learning_rates.{learning_rate_concept}.{source} = {learning_rate} "
                                         f"is not one of its sweep LRs {sorted(swept.get((learning_rate_concept, source), []))}")
                    learning_rates = [(learning_rate, False)]
                for learning_rate, lr_in_name in learning_rates:
                    for seed in block["seeds"]:
                        lr_part = f"__lr{_format_learning_rate(learning_rate)}" if lr_in_name else ""
                        run_name = f"{phase}__{condition}__{arm_label}{lr_part}__seed{seed}"
                        config = {
                            **base_config,
                            "run_name": run_name,
                            "method": spec["method"],
                            "data_condition": spec["data_condition"],
                            "swap_arm": swap_arm,
                            "lora_rank": spec["lora_rank"],
                            "learning_rate": learning_rate,
                            "seed": int(seed),
                            "extra": {"phase": phase, "condition": condition, "concept": concept,
                                      "arm_label": arm_label, "learning_rate_from": spec["learning_rate_from"],
                                      "learning_rate_concept": learning_rate_concept,
                                      "protocol": grid_protocol(grid)},
                        }
                        config.update(block_config_overrides(block, grid))  # pre-registrations 09 and 12 only
                        if amendment7 and is_control_condition(condition):
                            if "control_num_steps" in block:  # fixed length (pre-registration 09), no matched lookup
                                config.update(early_stopping=False, num_steps=int(block["control_num_steps"]))
                                config["extra"]["num_steps_from"] = "control_num_steps of the grid block"
                            else:
                                config.update(early_stopping=False, num_steps=NUM_STEPS_FROM_MATCHED_TREATMENT)
                        runs.append({
                            "run_name": run_name, "phase": phase, "condition": condition, "concept": concept,
                            "gpu": grid["gpu"],
                            "expected_minutes": _block_minutes(block, "expected_minutes", condition, expected_minutes),
                            "worst_case_minutes": _block_minutes(block, "worst_case_minutes", condition,
                                                                 worst_case_minutes),
                            "budget_item": grid["budget_item"], "config": config,
                        })
    names = [r["run_name"] for r in runs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate run names in the grid: {duplicates}")
    if amendment7:
        for run in runs:
            if is_control_condition(run["condition"]) and run["config"]["num_steps"] == NUM_STEPS_FROM_MATCHED_TREATMENT:
                matched = find_matched_treatment_run(run, runs)
                run["config"]["extra"]["matched_treatment_run"] = matched["run_name"] if matched else None
    return runs


# The only GateRunConfig fields a grid block may override (pre-registration 09: the checkpoint schedule, its step cap
# and the weight-file layout). Anything else (LR, loss, batch, early-stopping rule, data) stays the inherited protocol.
ALLOWED_BLOCK_CONFIG_OVERRIDES = frozenset({
    "num_steps", "checkpoint_segments", "early_stopping_eval_every_steps", "geometry_every_steps",
    "save_full_weights_with_tied_storage_once",
})


# Pre-registration 12 (training-time interventions): a grid with `intervention_settings: true` may also set these
# (800 fixed steps without early stopping, the support-majority mix, an intervention, dropout off, training state).
INTERVENTION_BLOCK_CONFIG_OVERRIDES = frozenset({
    "early_stopping", "critical_fraction", "intervention", "concept_direction_path", "save_training_state",
    "resume_from_checkpoint", "disable_dropout", "save_weights_every_evaluation",
})


def block_config_overrides(block: dict, grid: dict | None = None) -> dict:
    overrides = copy.deepcopy(block.get("config_overrides", {}))
    allowed = ALLOWED_BLOCK_CONFIG_OVERRIDES | (
        INTERVENTION_BLOCK_CONFIG_OVERRIDES if (grid or {}).get("intervention_settings") else frozenset())
    disallowed = sorted(set(overrides) - allowed)
    if disallowed:
        raise ValueError(f"config_overrides may only set {sorted(allowed)}; got {disallowed}")
    return overrides


def _block_minutes(block: dict, key: str, condition: str, default: float) -> float:
    """A block's own minutes (pre-registration 09: a number, or {condition: minutes}); else the grid-level value."""
    value = block.get(key)
    if value is None:
        return default
    return float(value[condition]) if isinstance(value, dict) else float(value)


def refuse_draft_grid(grid: dict, smoke_test: bool, runs: list[dict] | None = None) -> None:
    """A grid that declares `preregistered: false` (pre-registration 09 while a draft) allows smoke tests only, and
    the phases it lists under `allowed_before_freeze` (pre-registration 12's stage 0b p pilot, whose rule the draft
    states). The main grid has no such key and is unaffected."""
    allowed_phases = set(grid.get("allowed_before_freeze", []))
    if runs and allowed_phases and all(r["phase"] in allowed_phases for r in runs):
        return
    if grid.get("preregistered") is False and not smoke_test:
        raise SystemExit(f"Refusing to launch: {grid.get('preregistration', 'this grid')} is a DRAFT "
                         "(`preregistered: false`); only --smoke-test is allowed until it is frozen.")


def wall_clock_line(runs: list[dict]) -> str:
    from src.utils.modal_wall_clock import estimated_wall_clock_minutes

    return (f"WALL CLOCK (at most {MAX_CONCURRENT_CONTAINERS} containers at once; the account allows 10 GPUs in total): "
            f"typical {estimated_wall_clock_minutes(runs, MAX_CONCURRENT_CONTAINERS):.1f} min, worst case "
            f"{estimated_wall_clock_minutes(runs, MAX_CONCURRENT_CONTAINERS, worst_case=True):.1f} min "
            f"for {len(runs)} run(s)")


def _read_run_complete_from_volume(run_name: str) -> dict | None:
    """READ-ONLY: gate_runs/<run_name>/run_complete.json from the results volume, or None if absent. Called only
    by the launch entrypoint (never at import), and only for controls' matched treatments."""
    try:
        data = b"".join(results_volume.read_file(f"gate_runs/{run_name}/run_complete.json"))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None
    return json.loads(data)


def resolve_control_num_steps(runs: list[dict], read_run_complete) -> list[dict]:
    """Amendments 7a + 9: copies of `runs` in which every control with num_steps NUM_STEPS_FROM_MATCHED_TREATMENT gets
    num_steps = its matched treatment's run_complete.json best_step, i.e. the treatment's primary analysis checkpoint
    under Amendment 9 (early_stopping False). read_run_complete:
    run_name -> the parsed run_complete.json, or None if the run is not complete. Refuses (SystemExit) if any
    matched treatment is unknown or not complete. Runs without the placeholder are returned unchanged."""
    resolved, problems = [], []
    for run in runs:
        run = copy.deepcopy(run)
        config = run["config"]
        if config.get("num_steps") == NUM_STEPS_FROM_MATCHED_TREATMENT:
            matched = config["extra"].get("matched_treatment_run")
            summary = read_run_complete(matched) if matched else None
            if not matched:
                problems.append(f"{run['run_name']}: matched treatment unknown (learning rate not selected)")
            elif summary is None:
                problems.append(f"{run['run_name']}: matched treatment {matched} is not complete")
            elif summary.get("run_name") != matched or not isinstance(summary.get("best_step"), int) \
                    or isinstance(summary.get("best_step"), bool) or summary["best_step"] < 1:
                problems.append(f"{run['run_name']}: bad run_complete.json for {matched}: "
                                f"run_name={summary.get('run_name')!r} best_step={summary.get('best_step')!r}")
            else:
                config.update(num_steps=summary["best_step"], early_stopping=False)
                config["extra"]["num_steps_from"] = f"{matched}/run_complete.json best_step (Amendment 9)"
        resolved.append(run)
    if problems:
        raise SystemExit("Refusing to launch: control(s) need a complete seed-matched treatment (Amendment 7a): "
                         + "; ".join(problems))
    return resolved


def refuse_unresolved_num_steps(runs: list[dict]) -> None:
    unresolved = [r["run_name"] for r in runs if not isinstance(r["config"]["num_steps"], int)]
    if unresolved:
        raise SystemExit(f"Refusing to launch: num_steps not resolved for {unresolved}")


def select_runs(runs: list[dict], only: str) -> list[dict]:
    """`only` = comma-separated fnmatch patterns on run_name ('' = all). A pattern matching nothing is an error."""
    patterns = [p.strip() for p in only.split(",") if p.strip()]
    if not patterns:
        return list(runs)
    unmatched = [p for p in patterns if not any(fnmatch.fnmatchcase(r["run_name"], p) for r in runs)]
    if unmatched:
        raise SystemExit(f"--only pattern(s) matched no run: {unmatched}")
    return [r for r in runs if any(fnmatch.fnmatchcase(r["run_name"], p) for p in patterns)]


def smoke_config_overrides(grid: dict) -> dict:
    """SMOKE_OVERRIDES, then AMENDMENT7_SMOKE_OVERRIDES under `protocol: amendment7` (as the local runner does)."""
    from src.utils.gate_run_settings import AMENDMENT7_SMOKE_OVERRIDES, SMOKE_OVERRIDES

    overrides = dict(SMOKE_OVERRIDES)
    if grid_protocol(grid) == "amendment7":
        overrides.update(AMENDMENT7_SMOKE_OVERRIDES)
    return overrides


def make_smoke_test_runs(grid: dict, base_runs: list[dict], learning_rate_overrides: dict | None = None) -> list[dict]:
    """Smoke copies of base_runs: _SMOKE_TEST names, tiny config, smoke budget item. learning_rate_overrides
    (run_name -> LR) lets a smoke run of a seeds-phase control use a fixed LR; smoke results are not data.
    Smoke controls keep early_stopping=False and train for the smoke num_steps (no matched-treatment lookup)."""
    smoke = grid["smoke_test"]
    learning_rate_overrides = learning_rate_overrides or {}
    overrides = smoke_config_overrides(grid)
    smoke_runs = []
    for run in base_runs:
        learning_rate = learning_rate_overrides.get(run["run_name"])
        run = copy.deepcopy(run)
        run["run_name"] += SMOKE_TEST_SUFFIX
        run["config"]["run_name"] = run["run_name"]
        run["config"].update(overrides)
        run["config"].update(smoke.get("config_overrides", {}))  # pre-registration 09's dense smoke schedule only
        run["config"]["extra"].pop("matched_treatment_run", None)
        if is_control_condition(run["condition"]):
            run["config"]["extra"]["num_steps_from"] = "smoke test overrides"
        if learning_rate is not None:
            run["config"]["learning_rate"] = _as_learning_rate(learning_rate)
        run["expected_minutes"] = run["worst_case_minutes"] = float(smoke["expected_minutes_per_run"])
        run["budget_item"] = smoke["budget_item"]
        smoke_runs.append(run)
    return smoke_runs


def plan_gate_launch(grid: dict, smoke_test: bool, only: str) -> list[dict]:
    runs = expand_gate_run_grid(grid)
    if smoke_test and not only.strip():
        by_name = {r["run_name"]: r for r in runs}
        entries = grid["smoke_test"]["runs"]
        missing = [e["run_name"] for e in entries if e["run_name"] not in by_name]
        if missing:
            raise ValueError(f"smoke_test.runs not in the grid: {missing}")
        overrides = {e["run_name"]: e["learning_rate"] for e in entries if "learning_rate" in e}
        return make_smoke_test_runs(grid, [by_name[e["run_name"]] for e in entries], overrides)
    selected = select_runs(runs, only)
    return make_smoke_test_runs(grid, selected) if smoke_test else selected


def runs_with_unselected_learning_rate(runs: list[dict]) -> list[str]:
    return [r["run_name"] for r in runs if r["config"]["learning_rate"] == SELECTED_FROM_SWEEP]


def refuse_unselected_learning_rates(runs: list[dict]) -> None:
    unselected = runs_with_unselected_learning_rate(runs)
    if unselected:
        by_name = {r["run_name"]: r for r in runs}
        missing = sorted({f"selected_learning_rates.{by_name[n]['config']['extra'].get('learning_rate_concept', '?')}."
                          f"{by_name[n]['config']['extra'].get('learning_rate_from', '?')}" for n in unselected})
        raise SystemExit(
            f"Refusing to launch: {len(unselected)} run(s) still have learning_rate {SELECTED_FROM_SWEEP} "
            f"(fill in {missing} in the grid after that concept's LR sweep, and commit): {unselected}"
        )


def estimate_summary(runs: list[dict]) -> dict:
    """The launcher's printed totals, without touching Modal: run count, typical and worst-case GPU-minutes and USD
    (overall and by phase). `total_usd` is the TYPICAL total; `worst_case_total_usd` is what --confirm-estimate-usd
    must equal and what the budget guard checks."""
    by_phase: dict[str, dict] = {}
    for run in runs:
        entry = by_phase.setdefault(run["phase"], {"runs": 0, "gpu_minutes": 0.0, "usd": 0.0,
                                                   "worst_case_gpu_minutes": 0.0, "worst_case_usd": 0.0})
        entry["runs"] += 1
        entry["gpu_minutes"] += run["expected_minutes"]
        entry["usd"] += estimated_run_cost_usd(run)
        entry["worst_case_gpu_minutes"] += _worst_case_minutes(run)
        entry["worst_case_usd"] += estimated_run_cost_usd(run, worst_case=True)
    for entry in by_phase.values():
        entry["usd"], entry["worst_case_usd"] = round(entry["usd"], 2), round(entry["worst_case_usd"], 2)
    return {"runs": len(runs), "gpu_minutes": sum(r["expected_minutes"] for r in runs),
            "total_usd": total_estimate_usd(runs),
            "worst_case_gpu_minutes": sum(_worst_case_minutes(r) for r in runs),
            "worst_case_total_usd": total_estimate_usd(runs, worst_case=True), "by_phase": by_phase}


def _worst_case_minutes(run: dict) -> float:
    return float(run.get("worst_case_minutes", run["expected_minutes"]))


def estimated_run_cost_usd(run: dict, worst_case: bool = False) -> float:
    from src.utils.modal_budget_guard import A100_40GB_USD_PER_SECOND, gpu_minutes_to_usd

    if run["gpu"] != GATE_GPU:
        raise ValueError(f"grid gpu {run['gpu']!r} differs from the Modal function's gpu {GATE_GPU!r}")
    minutes = _worst_case_minutes(run) if worst_case else run["expected_minutes"]
    return gpu_minutes_to_usd(minutes, A100_40GB_USD_PER_SECOND)


def total_estimate_usd(runs: list[dict], worst_case: bool = False) -> float:
    return round(sum(estimated_run_cost_usd(r, worst_case) for r in runs), 2)


def estimate_lines(runs: list[dict]) -> list[str]:
    """The per-run lines and the TYPICAL / WORST-CASE totals the launcher prints (pure; no Modal)."""
    lines = []
    for run in runs:
        config = run["config"]
        lines.append(f"  {run['run_name']:<62} gpu={run['gpu']:<5} lr={config['learning_rate']!s:<20} "
                     f"steps={config['num_steps']!s:<22} early_stop={str(config.get('early_stopping', False)):<5} "
                     f"typical {run['expected_minutes']:.1f} min ${estimated_run_cost_usd(run):.2f}  "
                     f"worst case {_worst_case_minutes(run):.1f} min ${estimated_run_cost_usd(run, True):.2f}")
    summary = estimate_summary(runs)
    lines.append(f"TYPICAL ESTIMATE:    ${summary['total_usd']:.2f}  ({summary['gpu_minutes']:.1f} GPU-minutes)")
    lines.append(f"WORST-CASE ESTIMATE: ${summary['worst_case_total_usd']:.2f}  "
                 f"({summary['worst_case_gpu_minutes']:.1f} GPU-minutes; every run to the step cap) "
                 f"<- --confirm-estimate-usd and the budget guard use this")
    return lines


def dry_estimate(only: str = "", grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False) -> dict:
    """Print what the launcher would print for this selection (estimate only) and return estimate_summary.
    No Modal calls, no volume reads (controls' num_steps stay unresolved), no ledger or launch-record writes."""
    runs = plan_gate_launch(load_gate_run_grid(grid), smoke_test, only)
    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTERED RUNS'} (dry estimate): {len(runs)} run(s), "
          f"only={only or '(default)'}")
    for line in estimate_lines(runs):
        print(line)
    print(wall_clock_line(runs))
    return estimate_summary(runs)


def confirmation_matches_estimate(confirm_estimate_usd: float, total_usd: float) -> bool:
    return total_usd > 0 and round(confirm_estimate_usd * 100) == round(total_usd * 100)


# ----------------------------------------------------------------------------------------- local entrypoint

@app.local_entrypoint()
def main(
    grid: str = DEFAULT_GRID_PATH, smoke_test: bool = False, only: str = "", confirm_estimate_usd: float = 0.0,
    spawn_only: bool = False,
) -> None:
    from src.utils.modal_budget_guard import (
        A100_40GB_USD_PER_SECOND,
        append_pending_launch_row,
        compute_budget_check,
    )
    from src.utils.run_provenance import collect_run_provenance, require_clean_tree_unless_smoke_test

    grid_config = load_gate_run_grid(grid)
    runs = plan_gate_launch(grid_config, smoke_test, only)
    refuse_draft_grid(grid_config, smoke_test, runs)
    if not runs:
        raise SystemExit("No runs selected.")
    budget_items = sorted({r["budget_item"] for r in runs})
    if len(budget_items) != 1:
        raise SystemExit(f"one launch must use one budget item, got {budget_items}")
    budget_item = budget_items[0]
    typical_usd, total_usd = total_estimate_usd(runs), total_estimate_usd(runs, worst_case=True)  # total = WORST CASE

    print(f"{'SMOKE TEST' if smoke_test else 'PRE-REGISTERED RUNS'}: {len(runs)} run(s) from {grid} "
          f"(protocol {grid_protocol(grid_config)})")
    print(f"price: ${A100_40GB_USD_PER_SECOND}/s for {GATE_GPU} (GPU only; container CPU/RAM billed on top)")
    for line in estimate_lines(runs):
        print(line)
    print(wall_clock_line(runs))

    budget = compute_budget_check(budget_item, total_usd)  # worst case
    for line in budget.summary_lines():
        print("  " + line)

    refuse_unselected_learning_rates(runs)
    if not smoke_test and any(r["config"]["num_steps"] == NUM_STEPS_FROM_MATCHED_TREATMENT for r in runs):
        runs = resolve_control_num_steps(runs, _read_run_complete_from_volume)  # read-only volume access
        for run in runs:
            if "num_steps_from" in run["config"]["extra"]:
                print(f"  {run['run_name']}: num_steps={run['config']['num_steps']} "
                      f"(from {run['config']['extra']['num_steps_from']})")
    refuse_unresolved_num_steps(runs)
    provenance = collect_run_provenance()
    require_clean_tree_unless_smoke_test(provenance, smoke_test)
    if budget.violations:
        raise SystemExit("Refusing to launch (budget guard): " + "; ".join(budget.violations))
    if not confirmation_matches_estimate(confirm_estimate_usd, total_usd):
        raise SystemExit(
            f"Not launching: pass --confirm-estimate-usd {total_usd:.2f} (the WORST-CASE total; typical "
            f"${typical_usd:.2f}) to confirm this estimate (got {confirm_estimate_usd:.2f}). "
            f"Only do this after David has said 'go' for it."
        )

    timestamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    LAUNCH_RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    record_path = LAUNCH_RECORDS_DIR / f"{timestamp}{SMOKE_TEST_SUFFIX if smoke_test else ''}.json"
    record = {
        "app": APP_NAME, "smoke_test": smoke_test, "grid": str(grid), "only": only, "gpu": GATE_GPU,
        "usd_per_gpu_second": A100_40GB_USD_PER_SECOND, "budget_item": budget_item,
        "estimated_total_usd": total_usd, "estimated_worst_case_total_usd": total_usd,
        "estimated_typical_total_usd": typical_usd, "confirm_estimate_usd": confirm_estimate_usd,
        "budget_before_launch": {**dataclasses.asdict(budget), "violations": budget.violations},
        "git_commit": provenance["git_commit"], "provenance": provenance,
        "results_volume": RESULTS_VOLUME_NAME,
        "runs": [{"run_name": r["run_name"], "expected_minutes": r["expected_minutes"],
                  "worst_case_minutes": _worst_case_minutes(r),
                  "estimated_usd": round(estimated_run_cost_usd(r), 4),
                  "estimated_worst_case_usd": round(estimated_run_cost_usd(r, True), 4), "config": r["config"]}
                 for r in runs],
        "status": "launching",
    }
    record_path.write_text(json.dumps(record, indent=2))
    ledger_row = append_pending_launch_row(
        budget_item,
        what_ran=f"gate {'SMOKE TEST' if smoke_test else 'runs'}: {len(runs)} run(s), only={only or '(default)'}",
        where_gpu=f"Modal / {GATE_GPU}",
        estimated_cost_usd=total_usd,  # worst case, so a pending row reserves the maximum
        notes=f"est. = worst case (typical ${typical_usd:.2f}); launch record {record_path.relative_to(REPO_ROOT)}; "
              f"commit {provenance['git_commit'][:7]}",
    )
    print(f"launch record: {record_path}\nledger row appended (fill in the dashboard cost later):\n  {ledger_row}")

    remote_function = run_one_gate_condition_smoke if smoke_test else run_one_gate_condition
    if spawn_only:  # fire-and-forget: the runs keep going if this laptop sleeps or loses the network (2026-11-30)
        calls = {r["run_name"]: remote_function.spawn(r["config"], smoke_test, provenance).object_id for r in runs}
        record.update(status="spawned", function_call_ids=calls,
                      spawned_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
        record_path.write_text(json.dumps(record, indent=2))
        print(f"spawned {len(calls)} run(s) (detached; completion = run_complete.json on the volume); launch record: {record_path}")
        for name, call_id in calls.items():
            print(f"  {name}: {call_id}")
        return
    launch_started = time.time()
    results = []
    for run, result in zip(runs, remote_function.starmap(
        [(r["config"], smoke_test, provenance) for r in runs], return_exceptions=True
    )):
        if isinstance(result, BaseException):
            result = {"run_name": run["run_name"], "status": "failed", "error": f"{type(result).__name__}: {result}"}
        results.append(result)
        wall = result.get("wall_clock_seconds")
        print(f"  {result['run_name']}: {result['status']}"
              + (f", {wall / 60:.2f} min wall clock" if wall is not None else f" ({result.get('error')})"))
        if wall is not None and wall > 60 * _worst_case_minutes(run):
            print(f"  WARNING: {run['run_name']} took longer than its worst-case minutes: stop and tell David.")

    record.update(status="finished", results=results, launch_wall_clock_seconds=time.time() - launch_started,
                  finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
    record_path.write_text(json.dumps(record, indent=2))
    print(f"done; launch record updated: {record_path}")
    if smoke_test:
        full_config = full_run_base_config(grid_config)
        num_full_checkpoints = full_config["num_steps"] // full_config["eval_every_steps"] + 1  # at the step cap
        for result in results:
            timing = result.get("checkpoint_step_and_seconds_elapsed") or []
            if result.get("status") == "completed" and len(timing) > 1:
                per_checkpoint = result["total_seconds"] / len(timing)
                print(f"  {result['run_name']}: {per_checkpoint:.1f} s per checkpoint (upper bound) -> a full run "
                      f"needs roughly {num_full_checkpoints * per_checkpoint / 60:.1f} min for its "
                      f"{num_full_checkpoints} checkpoints (step cap), plus {full_config['num_steps']} full-batch "
                      f"training steps (not measured here)")
