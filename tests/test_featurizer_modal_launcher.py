"""The pre-registration 03 Modal launcher (modal_apps/run_featurizers_on_modal.py) and its plan
(src/featurizers/modal_launch_plan.py): the job list against the freeze decisions, the cost arithmetic, the launch
refusals and the image pins. Nothing here contacts Modal (the volume, the provenance and the ledger are faked)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from modal_apps import run_featurizers_on_modal as launcher
from src.featurizers import modal_launch_plan as plan
from src.featurizers import third_party_imports

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_USD_PER_SECOND = 0.000583 + 2 * 0.0000131 + 16 * 0.00000222
CPU_USD_PER_SECOND = 4 * 0.0000131 + 8 * 0.00000222
CLEAN = {"git_commit": "0" * 40, "git_tree_dirty": False, "git_dirty_paths": []}
DIRTY = {"git_commit": "0" * 40, "git_tree_dirty": True, "git_dirty_paths": ["x.py"]}

# Decisions at freeze 6-8, written out independently of the plan module.
EXPECTED_G5 = {"seeds__T-lora4__april_august__seed0": 300, "seeds__T-lora16__april_august__seed0": 200,
               "seeds__T-lora64__april_august__seed0": 500, "seeds__T-full__april_august__seed0": 700,
               "seeds__T-lora16__tuesday_friday__seed0": 500}
EXPECTED_CONTROLS = {"seeds__NC-true-full__months__seed0": 700, "seeds__NC-true-lora64__months__seed0": 500,
                     "seeds__NC-true-full__days_of_week__seed0": 400, "seeds__NC-true-lora64__days_of_week__seed0": 400}


@pytest.fixture(scope="module")
def jobs():
    return {job.job_id: job for job in plan.preregistered_jobs()}


def synthetic_profile(measured: bool = True) -> plan.TimingProfile:
    return plan.TimingProfile(
        source="synthetic", measured=measured, gpu_container_startup_seconds=40.0, cpu_container_startup_seconds=20.0,
        stream_tokens_per_second=102_400.0, cache_tokens_per_second=131_072.0,
        featurizer_step_seconds={"batchtopk_sae": {8: 0.03, 16: 0.035, 32: 0.04}, "vanilla_bsf": {8: 0.02, 16: 0.022, 32: 0.025}},
        heldout_eval_seconds_per_million_tokens={"batchtopk_sae": 4.0, "vanilla_bsf": 3.0},
        gpu_model_load_seconds={"base": 10.0, "lora": 12.0, "full": 14.0},
        cpu_model_load_seconds={"base": 20.0, "lora": 25.0, "full": 30.0},
        token_set_seconds_per_million_tokens=2.0, concept_activation_seconds_cpu=15.0,
        manifold_metrics_seconds_per_featurizer={"batchtopk_sae": 100.0, "vanilla_bsf": 120.0}, volume_commit_seconds=1.0,
    )


def write_profile(tmp_path) -> Path:
    """A timing-run record whose derived profile is synthetic_profile() (startup 40 / 20 s, no e2e excess)."""
    p = synthetic_profile()
    record = {"kind": "featurizer_timing_run", "local": {"gpu_job_wall_clock_seconds": 340.0, "cpu_job_wall_clock_seconds": 520.0},
              "gpu": {"container_seconds": 300.0, "stream": {"tokens": 1_024_000, "seconds": 10.0},
                      "heldout_cache": {"tokens": 1_310_720, "seconds": 10.0},
                      "featurizer_step_seconds": {k: {str(l): s for l, s in v.items()} for k, v in p.featurizer_step_seconds.items()},
                      "end_to_end_stream_step_seconds": {k: v[16] + 4096 / 102_400.0 for k, v in p.featurizer_step_seconds.items()},
                      "heldout_eval_seconds": {"batchtopk_sae": 2.0, "vanilla_bsf": 1.5}, "heldout_eval_tokens": 500_000,
                      "model_load_seconds": p.gpu_model_load_seconds, "token_sets": {"tokens": 3_000_000, "seconds": 6.0},
                      "volume_commit_seconds": 1.0, "checkpoint_fits": {}},
              "cpu": {"container_seconds": 500.0, "model_load_seconds": p.cpu_model_load_seconds,
                      "concept_activation_seconds": 15.0, "manifold_metrics_seconds": p.manifold_metrics_seconds_per_featurizer}}
    path = tmp_path / "timing_run.json"
    path.write_text(json.dumps(record))
    return path


def empty_ledger(tmp_path, sae_bsf_spent: float = 0.0) -> Path:
    rows = "| — | — | (nothing run yet) | — | — | — | — | $0.00 | |\n"
    if sae_bsf_spent:
        rows += f"| 2026-11-30 | sae_bsf | earlier | Modal | 1 h | ${sae_bsf_spent:.2f} | ${sae_bsf_spent:.2f} | | |\n"
    path = tmp_path / "COMPUTE_LEDGER.md"
    path.write_text(
        "| id | Item | Allocated | Hard cap | Status |\n|---|---|---|---|---|\n"
        "| `sae_bsf` | SAE/BSF | ~$15 | $25 | x |\n| `smoke` | smoke | ~$2 | $5 | x |\n| | **Reserve** | **≥ $150** | | |\n\n"
        "| date | budget item | what ran | where / GPU | runtime | est. cost | actual cost (dashboard) | running total (actual) | notes |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + rows)
    return path


def all_gate_dirs() -> frozenset:
    catalog = plan.preregistered_jobs() + plan.timing_run_jobs()
    return frozenset(d for job in catalog for d in plan.required_gate_checkpoint_dirs(job))


def g1_complete_state(level: int = 16, **extra) -> plan.VolumeState:
    fits = {plan.base_fit_label(kind, l, 0) for l in plan.ACTIVE_BLOCKS_GRID for kind in plan.KINDS}
    return plan.VolumeState(selected_active_blocks=level, fit_labels=frozenset(fits | set(extra.pop("fits", ()))),
                            gate_checkpoint_dirs=all_gate_dirs(), **extra)


def prepare(tmp_path, jobs="", *, smoke=False, timing=False, state=None, provenance=CLEAN, confirm=None, ledger=None,
            profile_path="write"):
    profile = write_profile(tmp_path) if profile_path == "write" else profile_path
    state = state if state is not None else plan.VolumeState(gate_checkpoint_dirs=all_gate_dirs())
    common = dict(jobs=jobs, smoke_test=smoke, timing_run=timing, timing_profile_path=str(profile) if profile else None,
                  read_volume_state=lambda output_dir, gate_dirs: state, provenance=provenance,
                  ledger_path=ledger or empty_ledger(tmp_path), out=lambda line: None)
    if confirm is None:  # read the printed worst case first, as a person would
        with pytest.raises(SystemExit, match="--confirm-estimate-usd") as refusal:
            launcher.prepare_launch(confirm_estimate_usd=0.0, **common)
        confirm = float(str(refusal.value).split("--confirm-estimate-usd ")[1].split(" ")[0])
    return launcher.prepare_launch(confirm_estimate_usd=confirm, **common)


# ----------------------------------------------------------------------------------------- job list = freeze decisions

def test_g1_is_the_preregistered_sweep(jobs):
    g1 = jobs["G1_sweep"]
    assert (g1.operation, g1.resource, g1.budget_item, g1.output_dir) == ("sweep", "gpu", "sae_bsf", "featurizers_gpt2")
    assert g1.active_blocks_grid == (8, 16, 32) and g1.num_fits == 6 and g1.depends_on == ()
    assert plan.BASE_TRAIN_TOKENS // plan.BATCH_SIZE == 7324 and plan.CHECKPOINT_TRAIN_TOKENS // plan.BATCH_SIZE == 1220
    assert (plan.NUM_SAE_LATENTS, plan.NUM_BLOCKS, plan.BLOCK_SIZE) == (6144, 2048, 3)
    assert sorted(plan.job_fit_labels(g1, None)) == sorted(
        f"base__{kind}__l{l}__seed0" for l in (8, 16, 32) for kind in ("batchtopk_sae", "vanilla_bsf"))


def test_g3_and_g4(jobs):
    assert [j for j in jobs if j.startswith("G3")] == ["G3_seed1", "G3_seed2"]
    for seed in (1, 2):
        job = jobs[f"G3_seed{seed}"]
        assert (job.operation, job.seeds, job.depends_on, job.num_fits) == ("seeds", (seed,), ("G1_sweep",), 2)
    g4 = jobs["G4_manifold"]
    assert (g4.operation, g4.resource, g4.seeds) == ("manifold", "cpu", (1, 2))
    assert set(g4.depends_on) == {"G1_sweep", "G3_seed1", "G3_seed2"}
    assert len(plan.job_metric_labels(g4, 16)) == 6


def chain(jobs, block, run_name):
    return jobs[f"{block}_chain__{plan.short_run_name(run_name)}"]


@pytest.mark.parametrize("block, expected", [("G5", EXPECTED_G5), ("NC", EXPECTED_CONTROLS)])
def test_chains_cover_every_checkpoint_to_the_frozen_step(jobs, block, expected):
    chains = [j for j in jobs.values() if j.block == block and j.operation == "chain_fits"]
    assert sorted(j.gate_run for j in chains) == sorted(expected)
    for run_name, last_step in expected.items():
        job = chain(jobs, block, run_name)
        assert [link.step for link in job.links] == list(range(100, last_step + 1, 100))
        assert [link.index for link in job.links] == list(range(1, last_step // 100 + 1))
        assert [link.checkpoint_dir for link in job.links] == [
            f"gate_runs/{run_name}/checkpoint_weights/step{step:05d}" for step in range(100, last_step + 1, 100)]
        assert {link.model_type for link in job.links} == {"full" if "-full__" in run_name else "lora"}
        assert (job.resource, job.depends_on, job.budget_item) == ("gpu", ("G1_sweep",), "sae_bsf")
        metrics = jobs[job.job_id.replace("_chain", "_metrics")]
        assert (metrics.operation, metrics.resource, metrics.links, metrics.depends_on) == (
            "chain_metrics", "cpu", job.links, (job.job_id,))


def test_chain_counts_match_the_freeze_fit_count(jobs):
    links = {block: sum(len(j.links) for j in jobs.values() if j.block == block and j.operation == "chain_fits")
             for block in ("G5", "NC", "G6")}
    assert links == {"G5": 22, "NC": 20, "G6": 7}
    fits = {block: sum(j.num_fits for j in jobs.values() if j.block == block) for block in ("G1", "G3", "G5", "NC", "G6")}
    assert fits == {"G1": 6, "G3": 4, "G5": 44, "NC": 40, "G6": 14}  # "Fit count" under Decisions at freeze


def test_null_chain_is_seven_base_model_links(jobs):
    g6 = jobs["G6_chain__base_null"]
    assert [(link.index, link.step, link.checkpoint_dir, link.model_type) for link in g6.links] == [
        (i, None, None, "base") for i in range(1, 8)]
    assert len(g6.links) == max(EXPECTED_G5.values()) // 100  # as long as the longest G5 chain


def test_chain_steps_agree_with_the_gate_decision_record():
    decision = json.loads((REPO_ROOT / "results" / "gate_decision" / "decision.json").read_text())
    analysis_steps = {}

    def walk(node):
        if isinstance(node, dict):
            if "run_name" in node and "analysis_step" in node:
                analysis_steps[node["run_name"]] = node["analysis_step"]
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(decision)
    for run_name, last_step in {**plan.G5_TREATMENT_CHAINS, **plan.CONTROL_CHAINS}.items():
        assert analysis_steps[run_name] == last_step, run_name


def test_gate_run_names_exist_in_the_gate_grid():
    from modal_apps import run_gate_on_modal as gate_app

    names = {run["run_name"] for run in gate_app.expand_gate_run_grid(gate_app.load_gate_run_grid())}
    assert set(plan.G5_TREATMENT_CHAINS) | set(plan.CONTROL_CHAINS) | {
        Path(d).parent.parent.name for d in plan.TIMING_GATE_CHECKPOINTS.values()} <= names


def test_every_fit_and_metric_label_is_unique_and_chains_are_seed0_at_the_selected_l(jobs):
    labels = [label for job in jobs.values() for label in plan.job_fit_labels(job, 16)]
    assert len(labels) == len(set(labels)) == 6 + 4 + 44 + 40 + 14
    chain_labels = [label for job in jobs.values() if job.operation == "chain_fits" for label in plan.job_fit_labels(job, 16)]
    assert all("__l16__fseed0__" in label for label in chain_labels)


def test_waves_put_every_job_after_its_dependencies(jobs):
    waves = plan.launch_waves(list(jobs.values()))
    position = {job.job_id: index for index, wave in enumerate(waves) for job in wave}
    assert [len(w) for w in waves] == [1, 12, 11, 11]  # G1 | G3 x 2 + 10 chains | G4 + 10 metrics | 11 FSG jobs
    for job in jobs.values():
        assert all(position[dep] < position[job.job_id] for dep in job.depends_on)


def test_smoke_and_timing_jobs():
    smoke = plan.smoke_test_jobs()
    assert {j.operation for j in smoke} == {"sweep", "seeds", "manifold", "chain_fits", "chain_metrics", "featurizer_space_geometry"}
    assert all(j.smoke_test and j.budget_item == "smoke" and j.output_dir == "featurizers_gpt2_SMOKE_TEST" for j in smoke)
    timing = plan.timing_run_jobs()
    assert [(j.job_id, j.resource, j.budget_item) for j in timing] == [
        ("TIMING_gpu", "gpu", "smoke"), ("TIMING_cpu_metrics", "cpu", "smoke")]
    from src.featurizers.prereg08_plan import prereg08_jobs, prereg08_stage2_jobs

    prereg08 = prereg08_jobs() + prereg08_jobs(smoke=True) + prereg08_stage2_jobs("bsf3_l16_cal5")
    from src.featurizers.board_modal_launch_plan import board_jobs, board_timing_jobs

    boards = board_jobs() + board_timing_jobs()  # pre-registration 03 Amendment 2 (Modal A100s)
    assert set(launcher.OPERATIONS) == {j.operation for j in plan.preregistered_jobs() + smoke + timing + prereg08 + boards}


# ----------------------------------------------------------------------------------------- estimate arithmetic

def test_container_prices():
    assert plan.GPU_CONTAINER.usd_per_second == pytest.approx(GPU_USD_PER_SECOND)
    assert plan.CPU_CONTAINER.usd_per_second == pytest.approx(CPU_USD_PER_SECOND)
    assert launcher.GPU_FUNCTION_RESOURCES == {"gpu": plan.GPU_CONTAINER.gpu, "cpu": plan.GPU_CONTAINER.cpu_cores,
                                               "memory": plan.GPU_CONTAINER.memory_mib}
    assert launcher.CPU_FUNCTION_RESOURCES == {"cpu": plan.CPU_CONTAINER.cpu_cores, "memory": plan.CPU_CONTAINER.memory_mib}


def test_heldout_evaluations_follow_the_script_cadence():
    assert plan.heldout_evaluations_per_fit(7324) == 12  # every 732 steps below 7,324 (10) + end + fit_one
    assert plan.heldout_evaluations_per_fit(1220) == 11  # 1,220 is a multiple of 122: the last one is the end
    assert plan.heldout_evaluations_per_fit(5) == 6


def test_fit_and_job_seconds(jobs):
    p = synthetic_profile()
    expected_fit = 262_144 / 131_072 + 7324 * (0.04 + 4096 / 102_400) + 12 * 4.0 + 1.0
    assert plan.fit_seconds(p, "batchtopk_sae", 32, 30_000_000) == pytest.approx(expected_fit)
    with pytest.raises(ValueError, match="streamed"):
        plan.fit_seconds(p, "batchtopk_sae", 32, 1_000_000)
    g1 = 40 + 31 * 2.0 + 10 + 1_000_000 / 131_072 + sum(
        plan.fit_seconds(p, kind, level, 30_000_000) for level in (8, 16, 32) for kind in plan.KINDS)
    assert plan.job_typical_seconds(jobs["G1_sweep"], p) == pytest.approx(g1)
    g3 = 40 + 10 + 1_000_000 / 131_072 + sum(plan.fit_seconds(p, kind, 32, 30_000_000) for kind in plan.KINDS)  # slowest l
    assert plan.job_typical_seconds(jobs["G3_seed1"], p) == pytest.approx(g3)
    link = 14 + 1_000_000 / 131_072 + sum(plan.fit_seconds(p, kind, 32, 5_000_000) for kind in plan.KINDS)
    assert plan.job_typical_seconds(chain(jobs, "G5", "seeds__T-full__april_august__seed0"), p) == pytest.approx(40 + 7 * link)
    metrics = 20 + 7 * (30 + 15 + 220)
    assert plan.job_typical_seconds(jobs["G5_metrics__T-full__april_august"], p) == pytest.approx(metrics)
    assert plan.job_typical_seconds(jobs["G4_manifold"], p) == pytest.approx(20 + 20 + 15 + 3 * 220)


def test_worst_case_is_the_timeout_and_prices_it(jobs):
    p = synthetic_profile()
    estimate = plan.estimate_jobs([jobs["G1_sweep"]], p)[0]
    assert estimate.worst_case_seconds == 60 * math.ceil((1.5 * estimate.typical_seconds + 180) / 60)
    assert plan.job_timeout_seconds(jobs["G1_sweep"], p) == estimate.worst_case_seconds
    assert estimate.worst_case_usd == pytest.approx(estimate.worst_case_seconds * GPU_USD_PER_SECOND)
    assert estimate.typical_usd == pytest.approx(estimate.typical_seconds * GPU_USD_PER_SECOND)
    estimates = plan.estimate_jobs(list(jobs.values()), p)
    assert plan.total_usd(estimates) == round(sum(e.worst_case_usd for e in estimates), 2)
    assert plan.total_usd(estimates, worst_case=False) < plan.total_usd(estimates)


def test_timing_run_worst_case_is_66_cents_and_under_one_dollar():
    estimates = plan.estimate_jobs(plan.timing_run_jobs(), plan.extrapolated_timing_profile())
    assert [e.worst_case_seconds for e in estimates] == [900, 1200]
    assert plan.total_usd(estimates) == round(900 * GPU_USD_PER_SECOND + 1200 * CPU_USD_PER_SECOND, 2) == 0.66
    assert plan.total_usd(estimates) <= 1.0
    smoke = plan.estimate_jobs(plan.smoke_test_jobs(), plan.extrapolated_timing_profile())
    assert plan.total_usd(smoke) == round(4 * 240 * GPU_USD_PER_SECOND + 6 * 240 * CPU_USD_PER_SECOND, 2) == 0.72


def test_profile_from_a_timing_record(tmp_path):
    record = json.loads(write_profile(tmp_path).read_text())
    profile = plan.timing_profile_from_timing_run(record, "test")
    expected = synthetic_profile()
    assert profile.measured and profile.stream_tokens_per_second == pytest.approx(102_400)
    assert profile.cache_tokens_per_second == pytest.approx(131_072)
    assert profile.heldout_eval_seconds_per_million_tokens == pytest.approx({"batchtopk_sae": 4.0, "vanilla_bsf": 3.0})
    assert profile.token_set_seconds_per_million_tokens == pytest.approx(2.0)
    assert (profile.gpu_container_startup_seconds, profile.cpu_container_startup_seconds) == (40.0, 20.0)
    for kind in plan.KINDS:
        assert profile.featurizer_step_seconds[kind] == pytest.approx(expected.featurizer_step_seconds[kind])
    record["gpu"]["end_to_end_stream_step_seconds"]["vanilla_bsf"] += 0.01  # slower than step + forward: added to every l
    slower = plan.timing_profile_from_timing_run(record, "test")
    assert slower.featurizer_step_seconds["vanilla_bsf"] == pytest.approx({l: s + 0.01 for l, s in expected.featurizer_step_seconds["vanilla_bsf"].items()})
    assert slower.featurizer_step_seconds["batchtopk_sae"] == pytest.approx(expected.featurizer_step_seconds["batchtopk_sae"])
    with pytest.raises(ValueError, match="timing-run record"):
        plan.timing_profile_from_timing_run({"kind": "other"}, "test")


# ----------------------------------------------------------------------------------------- refusals

def test_timing_run_launches_with_the_exact_worst_case(tmp_path):
    prepared = prepare(tmp_path, timing=True, profile_path=None, provenance=CLEAN)
    assert prepared.mode == "timing" and prepared.worst_case_usd == 0.66 and prepared.budget_item == "smoke"
    assert [[j.job_id for j in w] for w in prepared.order.waves] == [["TIMING_gpu"], ["TIMING_cpu_metrics"]]


def test_confirmation_must_equal_the_worst_case_to_the_cent(tmp_path):
    with pytest.raises(SystemExit, match="pass --confirm-estimate-usd 0.66"):
        prepare(tmp_path, timing=True, profile_path=None, confirm=0.31)  # the typical total is not enough
    with pytest.raises(SystemExit, match="pass --confirm-estimate-usd 0.66"):
        prepare(tmp_path, timing=True, profile_path=None, confirm=0.67)
    assert plan.confirmation_matches_estimate(0.66, 0.66444) and not plan.confirmation_matches_estimate(0.0, 0.0)


def test_g1_launch_is_ready_with_a_measured_profile(tmp_path):
    prepared = prepare(tmp_path, "G1_sweep")
    estimate = prepared.estimates[0]
    assert prepared.mode == "preregistered" and prepared.budget_item == "sae_bsf"
    assert [[j.job_id for j in w] for w in prepared.order.waves] == [["G1_sweep"]]
    assert prepared.worst_case_usd == round(estimate.worst_case_seconds * GPU_USD_PER_SECOND, 2)
    assert prepared.budget.item_cap_usd == 25.0


def test_dirty_tree_refused_except_for_smoke(tmp_path):
    with pytest.raises(SystemExit, match="dirty"):
        prepare(tmp_path, "G1_sweep", provenance=DIRTY, confirm=99.0)
    with pytest.raises(SystemExit, match="dirty"):
        prepare(tmp_path, timing=True, profile_path=None, provenance=DIRTY, confirm=0.66)
    assert prepare(tmp_path, smoke=True, provenance=DIRTY, profile_path=None).mode == "smoke"


def test_budget_cap_refused(tmp_path):
    with pytest.raises(SystemExit, match="budget guard"):
        prepare(tmp_path, "G1_sweep", ledger=empty_ledger(tmp_path, sae_bsf_spent=24.5), confirm=99.0)


def test_preregistered_jobs_need_the_measured_timing_profile(tmp_path):
    with pytest.raises(SystemExit, match="no measured timing profile"):
        prepare(tmp_path, "G1_sweep", profile_path=tmp_path / "missing.json", confirm=1.0)
    with pytest.raises(SystemExit, match="no measured timing profile"):
        prepare(tmp_path, "G1_sweep", profile_path=None, confirm=1.0)


def test_out_of_order_jobs_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="G3_seed1 needs G1_sweep first"):
        prepare(tmp_path, "G3_*", confirm=99.0)
    with pytest.raises(SystemExit, match="G5_chain__T-lora4__april_august needs G1_sweep first"):
        prepare(tmp_path, "G5_chain__T-lora4__april_august", confirm=99.0)
    with pytest.raises(SystemExit, match="G5_metrics__T-lora4__april_august needs G5_chain__T-lora4__april_august first"):
        prepare(tmp_path, "G5_metrics__T-lora4__april_august", state=g1_complete_state(), confirm=99.0)


def test_dependencies_in_the_same_launch_or_complete_on_the_volume(tmp_path):
    together = prepare(tmp_path, "G1_sweep,G3_*")
    assert [[j.job_id for j in w] for w in together.order.waves] == [["G1_sweep"], ["G3_seed1", "G3_seed2"]]
    after = prepare(tmp_path, "G3_*,G5_*", state=g1_complete_state())
    assert len(after.order.waves) == 2 and len(after.order.waves[0]) == 2 + 5
    assert all(j.operation in ("seeds", "chain_fits") for j in after.order.waves[0])
    assert all(j.operation == "chain_metrics" for j in after.order.waves[1])


def test_complete_jobs_are_dropped_not_relaunched(tmp_path):
    with pytest.raises(SystemExit, match="Nothing to launch"):
        prepare(tmp_path, "G1_sweep", state=g1_complete_state(), confirm=99.0)
    seed1 = {plan.base_fit_label(kind, 16, 1) for kind in plan.KINDS}
    prepared = prepare(tmp_path, "G3_*", state=g1_complete_state(fits=seed1))
    assert [j.job_id for j in prepared.order.jobs] == ["G3_seed2"]
    assert [j.job_id for j in prepared.order.already_complete] == ["G3_seed1"]


def test_g4_is_no_longer_blocked_now_that_the_pretrained_reference_exists(tmp_path):
    assert plan.G4_BLOCKED_REASON == ""
    seeds = {plan.base_fit_label(kind, 16, s) for kind in plan.KINDS for s in (1, 2)}
    try:
        prepare(tmp_path, "G4_manifold", state=g1_complete_state(fits=seeds), confirm=99.0)
    except SystemExit as refusal:  # a confirm-amount mismatch is fine; a decision-9 block is not
        assert "decision 9" not in str(refusal)


def test_missing_gate_checkpoints_are_refused(tmp_path):
    state = plan.VolumeState(selected_active_blocks=16, fit_labels=g1_complete_state().fit_labels)
    with pytest.raises(SystemExit, match="gate checkpoint dir"):
        prepare(tmp_path, "NC_chain__NC-true-full__months", state=state, confirm=99.0)
    with pytest.raises(SystemExit, match="gate checkpoint dir"):
        prepare(tmp_path, timing=True, profile_path=None, state=plan.VolumeState(), confirm=0.66)


def test_mode_and_pattern_errors(tmp_path):
    with pytest.raises(SystemExit, match="separate launches"):
        prepare(tmp_path, smoke=True, timing=True, confirm=1.0)
    with pytest.raises(SystemExit, match="--jobs does not apply"):
        prepare(tmp_path, "G1_sweep", timing=True, profile_path=None, confirm=1.0)
    with pytest.raises(SystemExit, match="matched no job"):
        prepare(tmp_path, "G1_swep", confirm=1.0)


def test_dry_estimate_needs_no_modal(monkeypatch, capsys):
    def no_modal(*_args, **_kwargs):
        raise AssertionError("dry_estimate touched the volume")

    monkeypatch.setattr(launcher.results_volume, "listdir", no_modal, raising=False)
    monkeypatch.setattr(launcher.results_volume, "read_file", no_modal, raising=False)
    summary = launcher.dry_estimate(timing_run=True)
    assert summary["worst_case_total_usd"] == 0.66
    assert "WORST-CASE ESTIMATE: $0.66" in capsys.readouterr().out
    summary = launcher.dry_estimate("G3_*")
    assert len(summary["problems"]) == 2  # printed as "would refuse", not raised


def test_volume_state_reader_with_a_fake_volume(monkeypatch):
    class Entry:
        def __init__(self, path):
            self.path = path

    files = {
        "featurizers_gpt2/featurizer_states": ["a.pt", "b.pt"], "featurizers_gpt2/fits": ["a.json"],
        "featurizers_gpt2/manifold_metrics": ["c.json"],
        "gate_runs/seeds__T-full__april_august__seed0/checkpoint_weights": ["step00100", "step00200"],
    }

    class FakeVolume:
        def listdir(self, path):
            if path not in files:
                raise FileNotFoundError(path)
            return [Entry(f"{path}/{name}") for name in files[path]]

        def read_file(self, path):
            if path != "featurizers_gpt2/sparsity_selection.json":
                raise FileNotFoundError(path)
            return iter([b'{"selected_active_blocks": 8}'])

    monkeypatch.setattr(launcher, "results_volume", FakeVolume())
    wanted = ["gate_runs/seeds__T-full__april_august__seed0/checkpoint_weights/step00100",
              "gate_runs/seeds__T-full__april_august__seed0/checkpoint_weights/step00300",
              "gate_runs/seeds__T-lora4__april_august__seed0/checkpoint_weights/step00100"]
    state = launcher._read_volume_state_from_volume("featurizers_gpt2", wanted)
    assert state.selected_active_blocks == 8 and state.fit_labels == {"a"} and state.metric_labels == {"c"}
    assert state.gate_checkpoint_dirs == {wanted[0]}


# ----------------------------------------------------------------------------------------- image

def test_image_pins_include_the_featurizer_stack_and_bsf_at_the_pinned_sha():
    pins = launcher.pinned_requirements_for_featurizer_container()
    requirements = [line.split("#", 1)[0].strip() for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()]
    assert pins and all(pin in requirements and "==" in pin for pin in pins)
    names = {pin.split("==")[0] for pin in pins}
    assert {"torch", "transformer-lens", "sae-lens", "einops", "peft", "transformers", "datasets", "matplotlib",
            "ripser", "scipy", "scikit-learn"} <= names
    assert not names & {"modal", "pytest", "umap-learn", "imageio-ffmpeg"}
    assert launcher.BSF_REQUIREMENT == ("bsf @ git+https://github.com/goodfire-ai/block-sparse-featurizer"
                                        "@219f121ea82d2b19200d1dac918396e6058d7eb9")
    assert launcher.BSF_COMMIT == third_party_imports.BLOCK_SPARSE_FEATURIZER_COMMIT


def test_image_clones_sae_manifold_at_the_pinned_sha_where_the_imports_look():
    assert launcher.SAE_MANIFOLD_COMMIT == third_party_imports.SAE_MANIFOLD_COMMIT
    assert any(f"checkout --detach {third_party_imports.SAE_MANIFOLD_COMMIT}" in c for c in launcher.SAE_MANIFOLD_CLONE_COMMANDS)
    # src/ is mounted at /root/src, so third_party_imports looks for the clone at /root/third_party/sae-manifold
    relative = third_party_imports.SAE_MANIFOLD_DIRECTORY.relative_to(third_party_imports.REPO_ROOT)
    assert launcher.SAE_MANIFOLD_CONTAINER_DIR == f"{launcher.CONTAINER_REPO_ROOT}/{relative.as_posix()}"


def test_static_timeout_is_below_every_job_timeout():
    estimates = plan.estimate_jobs(plan.preregistered_jobs() + plan.smoke_test_jobs() + plan.timing_run_jobs(),
                                   plan.extrapolated_timing_profile())
    assert launcher.STATIC_FUNCTION_TIMEOUT_SECONDS <= min(e.worst_case_seconds for e in estimates)


# ----------------------------------------------------------------------------------------- section 4.5 (FSG) jobs

def test_featurizer_space_geometry_jobs_are_cpu_only_one_per_chain_plus_the_base_fits(jobs):
    fsg = {job_id: job for job_id, job in jobs.items() if job.operation == "featurizer_space_geometry"}
    chains = [job for job in jobs.values() if job.operation == "chain_fits"]
    assert len(fsg) == len(chains) + 1 == 11 and {job.resource for job in fsg.values()} == {"cpu"}
    assert {job.budget_item for job in fsg.values()} == {"sae_bsf"} and all(job.num_fits == 0 for job in fsg.values())
    assert fsg["FSG__base"].depends_on == ("G4_manifold",) and fsg["FSG__base"].links == ()
    assert sorted(plan.job_geometry_labels(fsg["FSG__base"], 16)) == sorted(plan.base_fit_label(k, 16, 0) for k in plan.KINDS)
    for chain in chains:
        geometry = fsg[chain.job_id.replace(f"{chain.block}_chain", f"FSG__{chain.block}", 1)]
        assert geometry.links == chain.links and geometry.depends_on == (chain.job_id.replace("_chain", "_metrics", 1),)
        assert plan.job_geometry_labels(geometry, 16) == plan.job_fit_labels(chain, 16)
        assert plan.required_gate_checkpoint_dirs(geometry) == plan.required_gate_checkpoint_dirs(chain)
    labels = [label for job in fsg.values() for label in plan.job_geometry_labels(job, 16)]
    assert len(labels) == len(set(labels)) == 2 + 98  # exactly the npz files the decision code reads


def test_featurizer_space_geometry_cost_and_worst_case(jobs):
    p = synthetic_profile()
    link_types = [link.model_type for link in jobs["FSG__G5__T-full__april_august"].links]
    expected = 20 + sum(p.cpu_model_load_seconds[t] + 15 + 2 * plan.FSG_SECONDS_PER_FIT for t in link_types)
    assert plan.job_typical_seconds(jobs["FSG__G5__T-full__april_august"], p) == pytest.approx(expected)
    assert plan.job_typical_seconds(jobs["FSG__base"], p) == pytest.approx(20 + 20 + 15 + 2 * plan.FSG_SECONDS_PER_FIT)
    estimates = plan.estimate_jobs([j for j in jobs.values() if j.operation == "featurizer_space_geometry"], p)
    assert all(e.usd_per_second == pytest.approx(CPU_USD_PER_SECOND) for e in estimates)
    assert plan.total_usd(estimates) == round(sum(e.worst_case_seconds for e in estimates) * CPU_USD_PER_SECOND, 2) < 1.0


def all_metrics_complete_state(level: int = 16, **extra) -> plan.VolumeState:
    metric_labels = {label for job in plan.preregistered_jobs() for label in plan.job_metric_labels(job, level)}
    fits = {label for job in plan.preregistered_jobs() for label in plan.job_fit_labels(job, level)}
    return plan.VolumeState(selected_active_blocks=level, fit_labels=frozenset(fits), metric_labels=frozenset(metric_labels),
                            gate_checkpoint_dirs=all_gate_dirs(), **extra)


def test_featurizer_space_geometry_launch_after_the_metrics(tmp_path):
    prepared = prepare(tmp_path, "FSG__*", state=all_metrics_complete_state())
    assert [[j.job_id for j in w] for w in prepared.order.waves] == [
        [j.job_id for j in plan.preregistered_jobs() if j.operation == "featurizer_space_geometry"]]
    assert prepared.budget_item == "sae_bsf" and prepared.worst_case_usd < 1.0
    with pytest.raises(SystemExit, match="FSG__G6__base_null needs G6_metrics__base_null first"):
        prepare(tmp_path, "FSG__G6__base_null", state=g1_complete_state(), confirm=1.0)
    done = all_metrics_complete_state(geometry_labels=frozenset(
        label for job in plan.preregistered_jobs() for label in plan.job_geometry_labels(job, 16)))
    with pytest.raises(SystemExit, match="Nothing to launch"):
        prepare(tmp_path, "FSG__*", state=done, confirm=1.0)
    smoke = prepare(tmp_path, "SMOKE_FSG*", smoke=True, profile_path=None,
                    state=plan.VolumeState(selected_active_blocks=2, metric_labels=frozenset(
                        label for job in plan.smoke_test_jobs() for label in plan.job_metric_labels(job, 2))))
    assert smoke.worst_case_usd == round(3 * 240 * CPU_USD_PER_SECOND, 2) == 0.05


def test_volume_state_reader_lists_the_geometry_files(monkeypatch):
    class Entry:
        def __init__(self, path):
            self.path = path

    class FakeVolume:
        def listdir(self, path):
            listing = {"featurizers_gpt2/featurizer_space_geometry": ["x.npz", "y.npz.partial", "z.npz"]}
            if path not in listing:
                raise FileNotFoundError(path)
            return [Entry(f"{path}/{name}") for name in listing[path]]

        def read_file(self, path):
            raise FileNotFoundError(path)

    monkeypatch.setattr(launcher, "results_volume", FakeVolume())
    assert launcher._read_volume_state_from_volume("featurizers_gpt2", []).geometry_labels == {"x", "z"}


# ----------------------------------------------------------------------------------------- pre-registration 08

def test_prereg08_stage1_and_stage2_launch_guards(tmp_path):
    import dataclasses

    from src.featurizers import prereg08_plan

    gate_dirs = frozenset(d for job in prereg08_plan.prereg08_jobs() for d in plan.required_gate_checkpoint_dirs(job))
    profile_path = str(write_profile(tmp_path))

    def run(patterns, confirm, winner="", decision=None, experiment="prereg08"):
        return launcher.prepare_launch(
            jobs=patterns, smoke_test=False, timing_run=False, timing_profile_path=profile_path,
            read_volume_state=lambda output_dir, gate: plan.VolumeState(gate_checkpoint_dirs=gate_dirs),
            provenance=CLEAN, confirm_estimate_usd=confirm, ledger_path=empty_ledger(tmp_path), out=lambda line: None,
            experiment=experiment, p08_winner=winner, decision_path=decision or tmp_path / "no_decision.json")

    def worst_case(patterns, **kwargs):
        with pytest.raises(SystemExit, match="--confirm-estimate-usd") as refusal:
            run(patterns, 0.0, **kwargs)
        return float(str(refusal.value).split("--confirm-estimate-usd ")[1].split(" ")[0])

    with pytest.raises(SystemExit, match="matched no job"):  # the pre-registration 03 catalog by default
        run("P08_*", 1.0, experiment="prereg03")
    prepared = run("P08_*", worst_case("P08_*"))
    assert prepared.budget_item == "sae_bsf" and {j.output_dir for j in prepared.order.jobs} == {"featurizers_gpt2_prereg08"}
    assert max(sum(j.resource == "gpu" for j in wave) for wave in prepared.order.waves) <= 8
    with pytest.raises(SystemExit, match="Refusing stage 2"):
        run("P08S2_*", 1.0, winner="bsf2_l24_cal5")  # no committed stage-1 decision
    decision = tmp_path / "decision.json"
    decision.write_text(json.dumps({"stage2": {"winner_config_id": "bsf3_l16_cal5"}}))
    with pytest.raises(SystemExit, match="Refusing stage 2"):
        run("P08S2_*", 1.0, winner="bsf2_l24_cal5", decision=decision)  # not the decided winner
    stage2 = run("P08S2_*", worst_case("P08S2_*", winner="bsf3_l16_cal5", decision=decision), winner="bsf3_l16_cal5",
                 decision=decision)
    assert sorted(j.job_id for j in stage2.order.jobs) == sorted(["P08S2_tokens", "P08S2_fit", "P08S2_metrics", "P08S2_links", "P08S2_swap"])
    assert stage2.order.jobs[0].job_id == "P08S2_tokens"
    with pytest.raises(SystemExit, match="applies to --experiment prereg08"):
        launcher.launch_catalog(False, False, "prereg03", "bsf3_l16_cal5")
    jobs = prereg08_plan.prereg08_jobs()
    fits = frozenset(l for job in jobs if job.operation in ("p08_fit", "p08_links") for l in prereg08_plan.job_output_labels(job))
    metrics = frozenset(l for job in jobs if job.operation == "p08_metrics" for l in prereg08_plan.job_output_labels(job))
    state = plan.VolumeState(fit_labels=fits, metric_labels=metrics)
    assert all(plan.job_complete(job, state) == (job.operation != "p08_swap") for job in jobs)
    swaps = frozenset(l for job in jobs if job.operation == "p08_swap" for l in prereg08_plan.job_output_labels(job))
    assert all(plan.job_complete(job, dataclasses.replace(state, swap_labels=swaps)) for job in jobs)
