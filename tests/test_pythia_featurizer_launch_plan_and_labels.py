"""Pre-registration 06 (SAEs / BSFs at every Pythia-160m checkpoint): job list, cost model, fit labels, pins."""

import json
from pathlib import Path

import pytest

from src.featurizers import pythia_modal_launch_plan as plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def measured_profile() -> plan.TimingProfile:
    timing_run = json.loads((REPO_ROOT / "results/featurizers_gpt2_timing/timing_run.json").read_text())
    return plan.timing_profile_from_gpt2_timing_run(timing_run, "test")


def synthetic_profile() -> plan.TimingProfile:
    return plan.TimingProfile({kind: {8: 0.01, 16: 0.02, 32: 0.04} for kind in plan.KINDS}, 0.03,
                              {kind: 2.0 for kind in plan.KINDS}, "synthetic")


def test_fit_seconds_is_steps_times_step_time_plus_evaluations():
    profile = synthetic_profile()
    steps = plan.CHECKPOINT_FIT_TOKENS // plan.BATCH_SIZE
    expected = steps * (0.02 + 0.03) + plan.HELDOUT_EVALUATIONS_PER_FIT * 2.0
    assert plan.fit_seconds(profile, "vanilla_bsf", 16, plan.CHECKPOINT_FIT_TOKENS) == pytest.approx(expected)
    assert plan.pair_seconds(profile, 16, plan.CHECKPOINT_FIT_TOKENS) == pytest.approx(2 * expected)


def test_worst_case_is_never_below_typical_and_is_the_timeout_cost():
    profile = synthetic_profile()
    for job_id in plan.GPU_JOB_IDS:
        for selected in (None, 8, 16, 32):
            estimate = plan.estimate_gpu_job(job_id, profile, selected_active_blocks=selected)
            assert estimate.worst_case_seconds >= estimate.typical_seconds
            assert estimate.worst_case_usd == pytest.approx(estimate.worst_case_seconds * plan.GPU_CONTAINER_USD_PER_SECOND)


def test_chain_cost_scales_with_links_and_uses_the_selected_level():
    profile = synthetic_profile()
    full = plan.estimate_gpu_job("P4_chain", profile, selected_active_blocks=16)
    half = plan.estimate_gpu_job("P4_chain", profile, num_chain_links=76, selected_active_blocks=16)
    assert half.typical_seconds < full.typical_seconds
    slow = plan.estimate_gpu_job("P4_chain", profile, selected_active_blocks=32)
    assert slow.typical_seconds > full.typical_seconds
    unknown = plan.estimate_gpu_job("P4_chain", profile)  # before the sweep: typical l = 16, worst l = 32
    assert unknown.typical_seconds == pytest.approx(full.typical_seconds)
    assert unknown.worst_case_seconds == slow.worst_case_seconds


def test_measured_profile_is_positive_everywhere():
    profile = measured_profile()
    assert profile.forward_seconds_per_step > 0
    for kind in plan.KINDS:
        assert all(seconds >= plan.MINIMUM_STEP_SECONDS for seconds in profile.featurizer_step_seconds[kind].values())
        assert set(profile.featurizer_step_seconds[kind]) == set(plan.ACTIVE_BLOCKS_GRID)


def test_job_selection_waves_and_order_problems():
    assert plan.select_job_ids("") == list(plan.GPU_JOB_IDS)
    assert plan.select_job_ids("P4_chain, P1_sweep") == ["P1_sweep", "P4_chain"]
    assert plan.select_job_ids("METRICS") == []
    with pytest.raises(ValueError):
        plan.select_job_ids("P9_nothing")
    assert plan.launch_waves(list(plan.GPU_JOB_IDS)) == [["P1_sweep"], ["P3_seeds", "P4_chain", "P5_cold", "P6_null"]]
    assert plan.launch_waves(["P4_chain"]) == [["P4_chain"]]
    assert plan.order_problems(["P4_chain"], sweep_complete_on_volume=False)
    assert not plan.order_problems(["P4_chain"], sweep_complete_on_volume=True)
    assert not plan.order_problems(["P1_sweep", "P4_chain"], sweep_complete_on_volume=False)


def test_number_of_fits_with_metrics():
    assert plan.num_fits_with_metrics(list(plan.GPU_JOB_IDS)) == 2 + 4 + 2 * 153 + 8 + 20
    assert plan.estimate_metrics_job(9).container_calls == 3


def test_confirmation_must_match_to_the_cent():
    assert plan.confirmation_matches_estimate(12.34, 12.34)
    assert not plan.confirmation_matches_estimate(12.33, 12.34)
    assert not plan.confirmation_matches_estimate(0.0, 12.34)


def test_chain_order_and_fit_labels():
    import scripts.train_featurizers_on_pythia_checkpoints as script

    chain = script.backward_chain_steps()
    assert len(chain) == plan.NUM_CHAIN_LINKS == 153
    assert chain[0] == 142000 and chain[-3:] == [2, 1, 0] and chain == sorted(chain, reverse=True)
    assert script.FINAL_CHECKPOINT_STEP not in chain
    assert len(script.COLD_START_REFERENCE_STEPS) == plan.NUM_COLD_START_STEPS
    assert script.NUM_NULL_CHAIN_LINKS == plan.NUM_NULL_LINKS
    assert script.final_checkpoint_fit_label("vanilla_bsf", 16, 0) == "step143000__vanilla_bsf__l16__seed0"
    for label, step in (("step143000__batchtopk_sae__l16__seed0", 143000), ("chain__step000512__vanilla_bsf", 512),
                        ("cold__step004000__batchtopk_sae", 4000), ("null__link03__vanilla_bsf", 143000)):
        assert script.checkpoint_step_of_label(label) == step
    assert script.chain_fit_label(512, "vanilla_bsf") == "chain__step000512__vanilla_bsf"
    assert script.gpt2_featurizer_script.representation_space_of_label("chain__step000512__vanilla_bsf") == "bsf_vanilla"
    with pytest.raises(ValueError):
        script.checkpoint_step_of_label("something_else")


def test_launcher_pins_and_container_sizes_match_the_gpt2_launcher_and_the_plan():
    pytest.importorskip("modal")
    import modal_apps.run_featurizers_on_modal as gpt2_launcher
    import modal_apps.run_pythia_featurizers_on_modal as pythia_launcher

    assert pythia_launcher.BSF_COMMIT == gpt2_launcher.BSF_COMMIT
    assert pythia_launcher.SAE_MANIFOLD_COMMIT == gpt2_launcher.SAE_MANIFOLD_COMMIT
    assert pythia_launcher.RESULTS_VOLUME_NAME == gpt2_launcher.RESULTS_VOLUME_NAME
    assert pythia_launcher.GPU_FUNCTION_RESOURCES["gpu"] == plan.GPU_CONTAINER["gpu"] == "A100-40GB"
    assert pythia_launcher.GPU_FUNCTION_RESOURCES["cpu"] == plan.GPU_CONTAINER["cpu_cores"]
    assert pythia_launcher.GPU_FUNCTION_RESOURCES["memory"] == plan.GPU_CONTAINER["memory_gib"] * 1024
    assert pythia_launcher.CPU_FUNCTION_RESOURCES["cpu"] == plan.CPU_CONTAINER["cpu_cores"]
    assert pythia_launcher.CPU_FUNCTION_RESOURCES["memory"] == plan.CPU_CONTAINER["memory_gib"] * 1024
