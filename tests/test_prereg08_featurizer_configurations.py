"""Pre-registration 08 (featurizer training improvements): the configuration grid and jobs (src/featurizers/
prereg08_plan.py), their cost, the Matryoshka kind, the selectivity readout, and the stage script
(scripts/train_featurizer_configurations_on_gpt2.py) end to end on the UNMODIFIED base GPT-2 with tiny featurizers
(no network: the token file is written from fixed sentences). Metric values are written to files and never printed."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.featurizers import modal_launch_plan as base_plan
from src.featurizers import prereg08_plan as plan

GPU = 0.000583 + 2 * 0.0000131 + 16 * 0.00000222
CPU = 4 * 0.0000131 + 8 * 0.00000222


@pytest.fixture(scope="module")
def profile():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "results" / "featurizers_gpt2_timing" / "timing_run.json"
    return base_plan.timing_profile_from_timing_run(json.loads(path.read_text()), "committed timing run")


# ----------------------------------------------------------------------------------------- grid

def test_grid_factors_and_reuse_of_the_prereg03_g1_fits():
    configs = {c.config_id: c for c in plan.configurations()}
    assert len(configs) == 15
    new = [c for c in configs.values() if c.reuse_label is None]
    reused = {c.config_id: c.reuse_label for c in configs.values() if c.reuse_label}
    assert len(new) == 9
    assert reused == {"sae_k24_owt": "base__batchtopk_sae__l8__seed0", "sae_k48_owt": "base__batchtopk_sae__l16__seed0",
                      "sae_k96_owt": "base__batchtopk_sae__l32__seed0", "bsf3_l8_owt": "base__vanilla_bsf__l8__seed0",
                      "bsf3_l16_owt": "base__vanilla_bsf__l16__seed0", "bsf3_l32_owt": "base__vanilla_bsf__l32__seed0"}
    for config in reused:  # identical to the G1 recipe: pure OpenWebText, 6,144 latents / 2,048 x 3, 30M tokens
        c = configs[config]
        assert c.data == "owt" and c.train_tokens == 30_000_000 and c.num_units * c.unit_size == 6144
    for c in configs.values():
        assert c.num_units * c.unit_size == 6144  # same dictionary dimensions everywhere
        assert c.active_dimensions in (24, 48, 96)
        assert (c.role == "reference") == (c.active_dimensions == 96)
    assert {c.unit_size for c in configs.values() if c.kind == "vanilla_bsf"} == {2, 3}
    assert {(c.active_dimensions, c.data) for c in configs.values() if c.unit_size == 2} == {(24, "owt"), (48, "owt"), (24, "cal5"), (48, "cal5")}
    assert [c.config_id for c in configs.values() if c.kind == "matryoshka_batchtopk_sae"] == ["msae_k48_owt"]
    assert configs["msae_k48_owt"].matryoshka_widths == plan.MATRYOSHKA_WIDTHS and plan.MATRYOSHKA_WIDTHS[-1] == 6144
    assert len({c.label for c in configs.values()}) == 15


def test_swap_checkpoints_are_the_four_april_august_treatments_and_two_month_controls():
    rows = plan.swap_checkpoints()
    assert [(r["run"], r["step"], r["role"]) for r in rows] == [
        ("seeds__T-lora4__april_august__seed0", 300, "treatment"), ("seeds__T-lora16__april_august__seed0", 200, "treatment"),
        ("seeds__T-lora64__april_august__seed0", 500, "treatment"), ("seeds__T-full__april_august__seed0", 700, "treatment"),
        ("seeds__NC-true-full__months__seed0", 700, "control"), ("seeds__NC-true-lora64__months__seed0", 500, "control")]
    assert all(r["checkpoint_dir"] == f"gate_runs/{r['run']}/checkpoint_weights/step{r['step']:05d}" for r in rows)
    assert [r["model_type"] for r in rows] == ["lora", "lora", "lora", "full", "full", "lora"]


def test_jobs_cover_every_candidate_at_every_checkpoint():
    jobs = {job.job_id: job for job in plan.prereg08_jobs()}
    fits = [j for j in jobs.values() if j.operation == "p08_fit"]
    assert sorted(c for j in fits for c in j.config_ids) == sorted(c.config_id for c in plan.configurations() if c.reuse_label is None)
    assert {j.resource for j in fits} == {"gpu"} and len(fits) == 2
    metrics = [j for j in jobs.values() if j.operation == "p08_metrics"]
    assert sorted(c for j in metrics for c in j.config_ids) == sorted(c.config_id for c in plan.configurations())
    assert {j.resource for j in metrics} == {"cpu"}
    links = [j for j in jobs.values() if j.operation == "p08_links"]
    candidates = sorted(c.config_id for c in plan.configurations() if c.role == "candidate")
    assert all(sorted(j.config_ids) == candidates for j in links) and len(candidates) == 13
    assert sorted(link.step for j in links for link in j.links) == sorted(r["step"] for r in plan.swap_checkpoints())
    labels = [label for j in links for label in plan.job_output_labels(j)]
    assert len(labels) == len(set(labels)) == 13 * 6
    swaps = [j for j in jobs.values() if j.operation == "p08_swap"]
    assert {j.resource for j in swaps} == {"cpu"} and sorted(l for j in swaps for l in plan.job_output_labels(j)) == sorted(labels)
    waves = base_plan.launch_waves(list(jobs.values()))
    assert [sorted(j.operation for j in wave) for wave in waves] == [  # every metrics group contains a new fit
        ["p08_fit", "p08_fit"], ["p08_links", "p08_links", "p08_metrics", "p08_metrics", "p08_metrics", "p08_metrics"],
        ["p08_swap", "p08_swap"]]
    assert max(sum(j.resource == "gpu" for j in wave) for wave in waves) <= 8  # account GPU limit
    for job in links + swaps:
        assert base_plan.required_gate_checkpoint_dirs(job) == [link.checkpoint_dir for link in job.links]


def test_stage2_is_the_winner_on_100m_tokens():
    jobs = plan.prereg08_stage2_jobs("bsf2_l24_cal5")
    assert [j.operation for j in jobs] == ["p08_tokens", "p08_fit", "p08_metrics", "p08_links", "p08_swap"]
    config = plan.config_by_id()[jobs[1].config_ids[0]]
    assert (config.config_id, config.train_tokens, config.data, config.unit_size) == ("bsf2_l24_cal5_t100m", 100_000_000, "cal5", 2)
    assert len(jobs[3].links) == 6 and plan.job_output_labels(jobs[3])[0].startswith("p08__bsf2_l24_cal5_t100m__seed0__")
    with pytest.raises(ValueError, match="not a stage-1 candidate"):
        plan.prereg08_stage2_jobs("sae_k96_owt")  # a reference
    with pytest.raises(ValueError, match="not a stage-1 candidate"):
        plan.prereg08_stage2_jobs("bsf2_l24_cal5_t100m")


# ----------------------------------------------------------------------------------------- cost

def test_cost_formulas(profile):
    c = plan.config_by_id()["bsf2_l24_cal5"]
    step = profile.featurizer_step_seconds["vanilla_bsf"][16] * plan.BSF_BLOCK2_STEP_FACTOR
    assert plan.config_step_seconds(profile, c) == pytest.approx(step)
    expected = 262_144 / profile.cache_tokens_per_second + 7324 * (step + 4096 / profile.stream_tokens_per_second) + \
        12 * profile.heldout_eval_seconds_per_million_tokens["vanilla_bsf"] + profile.volume_commit_seconds
    assert plan.base_fit_seconds(profile, c) == pytest.approx(expected)
    assert plan.link_fit_seconds(profile, c) == pytest.approx(1220 * step + 2 * profile.heldout_eval_seconds_per_million_tokens["vanilla_bsf"]
                                                              + profile.volume_commit_seconds)
    small_k = plan.config_by_id()["sae_k24_cal5"]  # the k = 24 measurement is noise: priced at the k = 48 step
    assert plan.config_step_seconds(profile, small_k) == profile.featurizer_step_seconds["batchtopk_sae"][16] > 0
    msae = plan.config_by_id()["msae_k48_owt"]
    assert plan.config_step_seconds(profile, msae) == pytest.approx(plan.MATRYOSHKA_STEP_FACTOR * profile.featurizer_step_seconds["batchtopk_sae"][16])
    t100 = plan.config_by_id()["bsf2_l24_cal5_t100m"]
    assert plan.base_fit_seconds(profile, t100) > 3 * plan.base_fit_seconds(profile, c)


def test_worst_case_totals_fit_the_budget(profile):
    stage1 = base_plan.estimate_jobs(plan.prereg08_jobs(), profile)
    assert all(e.worst_case_seconds == 60 * -(-(1.5 * e.typical_seconds + 180) // 60) for e in stage1)
    assert base_plan.total_usd(stage1) == 7.93
    stage2 = {c.config_id: base_plan.total_usd(base_plan.estimate_jobs(plan.prereg08_stage2_jobs(c.config_id), profile))
              for c in plan.configurations() if c.role == "candidate"}
    assert max(stage2.values()) == 3.00 and min(stage2.values()) == 1.85
    assert base_plan.total_usd(stage1) + max(stage2.values()) <= 25.0 - 12.10  # sae_bsf remaining at drafting
    smoke = base_plan.estimate_jobs(plan.prereg08_jobs(smoke=True), profile)
    assert base_plan.total_usd(smoke) == round(2 * 240 * GPU + 5 * 240 * CPU, 2)


# ----------------------------------------------------------------------------------------- featurizer pieces

def test_matryoshka_spec_round_trip_and_old_specs_unchanged():
    from src.featurizers.training import FeaturizerSpec, load_featurizer_from_state, train_featurizer

    x = np.random.default_rng(0).standard_normal((2000, 12)).astype(np.float32)
    fit = train_featurizer(x, "matryoshka_batchtopk_sae", 24, 3, 8, 1e-3, 0, batch_size=128, matryoshka_widths=(6, 12, 24))
    featurizer, _, spec = load_featurizer_from_state(fit.state())
    assert spec == fit.spec and spec.matryoshka_widths == (6, 12, 24) and featurizer.kind == "matryoshka_batchtopk_sae"
    assert "matryoshka_widths" not in FeaturizerSpec("batchtopk_sae", 12, 24, 3.0).to_dict()
    with pytest.raises(ValueError, match="matryoshka_widths"):
        FeaturizerSpec("matryoshka_batchtopk_sae", 12, 24, 3.0)
    with pytest.raises(ValueError, match="end at num_units"):
        FeaturizerSpec("matryoshka_batchtopk_sae", 12, 24, 3.0, matryoshka_widths=(6, 12))


def test_selectivity_readout_on_planted_detectors_and_on_a_shared_unit():
    from src.analysis.featurizer_manifold_metrics import unit_value_selectivity

    num_values, templates = 12, 4
    codes = np.zeros((num_values * templates, 13, 1))
    for value in range(num_values):  # unit v fires only for value v; unit 12 fires equally for all
        codes[value * templates : (value + 1) * templates, value, 0] = 1.0
        codes[value * templates : (value + 1) * templates, 12, 0] = 0.5
    detectors = unit_value_selectivity(codes, num_values, list(range(12)))
    assert detectors["median_selectivity"] == 1.0 and detectors["distinct_top_values"] == 12
    shared = unit_value_selectivity(codes, num_values, [12])
    assert shared["median_selectivity"] == pytest.approx(1 / 12)


# ----------------------------------------------------------------------------------------- the stage script, end to end

@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    """All stages (except tokens, which streams OpenWebText) on the smoke grid, offline."""
    from transformers import GPT2TokenizerFast

    import scripts.train_featurizer_configurations_on_gpt2 as p08
    import scripts.train_featurizers_on_gpt2 as prereg03_script
    from src.featurizers.activation_caching import take_token_sequences

    directory = tmp_path_factory.mktemp("featurizers_gpt2_prereg08_SMOKE_TEST")
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    sentences = ["The committee met in January to review the budget for the coming year.",
                 "Rain fell for most of the week, and the river rose above its banks by Friday.",
                 "She opened the old book and found a pressed flower between two pages."] * 400
    documents = iter(sentences)
    heldout = take_token_sequences(documents, tokenizer, 25, 128)
    train = take_token_sequences(documents, tokenizer, 100, 128)
    np.savez(directory / "token_sets.npz", train=train, heldout=heldout,
             metadata=json.dumps({"source_used": "test_sentences", "source_errors": {}, "context_length": 128, "bos_position_excluded": True}))
    checkpoint = prereg03_script.write_smoke_checkpoint(directory)
    ids = [c.config_id for c in plan.configurations(smoke=True)]

    def run(stage, *extra):
        args = p08.build_argument_parser().parse_args(["--smoke-test", "--stage", stage, "--output-dir", str(directory),
                                                       "--device", "cpu", *extra])
        p08.finalize_arguments(args)
        return p08.run_prereg08_stage(args, {"git_commit": "test"}, stage)

    run("fit", "--config-ids", *ids)
    run("metrics", "--config-ids", *ids)
    link_args = ("--config-ids", *ids, "--checkpoint-dir", str(checkpoint), "--gate-run", "smoke_run", "--step", "100")
    run("link-fits", *link_args)
    run("swap", *link_args)
    return directory, ids, run


def test_stage_script_writes_every_fit_metric_link_and_swap_readout(smoke_run):
    directory, ids, _ = smoke_run
    configs = plan.config_by_id(smoke=True)
    for cid in ids:
        config = configs[cid]
        fit = json.loads((directory / "fits" / f"{config.label}.json").read_text())
        assert fit["configuration"]["config_id"] == cid and fit["spec"]["kind"] == config.kind
        assert fit["spec"]["unit_size"] == config.unit_size and fit["spec"]["num_units"] == config.num_units
        assert (fit["data"].get("calendar_enrichment") is not None) == (config.data == "cal5")
        metrics = json.loads((directory / "manifold_metrics" / f"{config.label}.json").read_text())
        assert metrics["max_units"] == 16 and set(metrics["detector_selectivity"]) == {
            f"{c}|{m}" for c in ("months", "days_of_week") for m in ("statistical", "geometric")}
        link = plan.link_label(config, "smoke_run", 100)
        link_fit = json.loads((directory / "fits" / f"{link}.json").read_text())
        assert link_fit["settings"]["warm_started"] and link_fit["gate_run"] == "smoke_run"
        assert sum("heldout_fvu" in row for row in link_fit["training_curve"]) == 1  # end of training only
        swap = json.loads((directory / "swap_metrics" / f"{link}.json").read_text())
        assert set(swap["months"]) == {"statistical", "geometric", "full_reconstruction"}
        for readout in swap["months"].values():
            assert "status" in readout or {"S", "S_per_value", "order_flipped", "R"} <= set(readout)
    enriched = json.loads((directory / "fits" / f"{configs['sae_k6_cal5'].label}.json").read_text())["data"]
    plain = json.loads((directory / "fits" / f"{configs['sae_k6_owt'].label}.json").read_text())["data"]
    assert enriched["train_sha256"] != plain["train_sha256"] and enriched["calendar_enrichment"]["num_replaced_sequences"] == 5


def test_stage_script_refusals(smoke_run):
    directory, ids, run = smoke_run
    with pytest.raises(SystemExit, match="needs --config-ids"):
        run("metrics")
    with pytest.raises(SystemExit, match="unknown configuration"):
        run("metrics", "--config-ids", "sae_k999_owt")
    with pytest.raises(SystemExit, match="needs --gate-run"):
        run("swap", "--config-ids", ids[0])
    with pytest.raises(SystemExit, match="missing link fits"):
        run("swap", "--config-ids", ids[0], "--base-model-link", "--gate-run", "never", "--step", "1")
    assert run("fit", "--config-ids", ids[0])["seconds"] >= 0  # a completed fit is reused, not refitted


def test_preallocated_cache_equals_the_concatenated_cache():
    import scripts.train_featurizer_configurations_on_gpt2 as p08
    from src.featurizers.activation_caching import cache_gpt2_residual_activations, load_gpt2_for_featurizers

    model = load_gpt2_for_featurizers(None, device="cpu")
    sequences = np.random.default_rng(0).integers(0, 50_000, size=(5, 16)).astype(np.int32)
    torch.testing.assert_close(p08._preallocated_cache(model, sequences, "blocks.6.hook_resid_post", "cpu", batch_size=2),
                               cache_gpt2_residual_activations(model, sequences))


def test_stage2_token_file_refuses_a_stream_that_does_not_extend_the_30m_file(smoke_run, monkeypatch):
    import scripts.train_featurizer_configurations_on_gpt2 as p08

    directory, _, run = smoke_run
    reference = np.load(directory / "token_sets.npz")
    good = {"train": np.concatenate([reference["train"], reference["train"][:3]]), "heldout": reference["heldout"],
            "source_used": "test_sentences", "source_errors": {}, "context_length": 128, "bos_position_excluded": True}
    bad = {**good, "train": good["train"][::-1].copy()}
    monkeypatch.setattr(p08, "build_gpt2_token_sets", lambda *a, **k: bad)
    with pytest.raises(SystemExit, match="first training sequences differ"):
        run("tokens")
    monkeypatch.setattr(p08, "build_gpt2_token_sets", lambda *a, **k: good)
    run("tokens")
    assert (directory / plan.STAGE2_TOKEN_FILE).exists()



def test_launcher_runs_every_smoke_job_through_its_container_op(tmp_path, monkeypatch):
    """The pre-registration 08 smoke jobs, wave by wave, through modal_apps/run_featurizers_on_modal.py's container op
    (fake volume, offline tokens): the argument plumbing between the launcher and the stage script."""
    from types import SimpleNamespace

    from transformers import GPT2TokenizerFast

    import modal_apps.run_featurizers_on_modal as launcher
    import scripts.train_featurizers_on_gpt2 as prereg03_script
    from src.featurizers.activation_caching import take_token_sequences

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    def offline_token_sets(tokenizer_, num_train_tokens, num_heldout_tokens, context_length=128, source_order=()):
        documents = iter(["The committee met in January to review the budget for the coming year.",
                          "Rain fell for most of the week, and the river rose above its banks by Friday."] * 800)
        heldout = take_token_sequences(documents, tokenizer, -(-num_heldout_tokens // 127), context_length)
        train = take_token_sequences(documents, tokenizer, -(-num_train_tokens // 127), context_length)
        return {"heldout": heldout, "train": train, "source_used": "offline", "source_errors": {}, "context_length": context_length,
                "bos_position_excluded": True}

    commits = []
    monkeypatch.setattr(prereg03_script, "build_gpt2_token_sets", offline_token_sets)
    monkeypatch.setattr(launcher, "RESULTS_MOUNT", str(tmp_path))
    monkeypatch.setattr(launcher, "results_volume", SimpleNamespace(commit=lambda: commits.append(1), reload=lambda: None))
    from src.featurizers.modal_launch_plan import launch_waves

    for wave in launch_waves(plan.prereg08_jobs(smoke=True)):
        for job in wave:
            assert launcher.OPERATIONS[job.operation](job.to_dict(), {"git_commit": "test"})["status"] == "completed"
    root = tmp_path / plan.SMOKE_OUTPUT_DIR
    configs = plan.configurations(smoke=True)
    assert sorted(p.stem for p in (root / "swap_metrics").glob("*.json")) == sorted(plan.link_label(c, "smoke_run", 100) for c in configs)
    assert len(list((root / "manifold_metrics").glob("*.json"))) == len(configs) and commits


def test_metrics_stage_resumes_by_keeping_configurations_already_written(smoke_run, capsys):
    directory, ids, run = smoke_run
    paths = sorted((directory / "manifold_metrics").glob("p08__*.json"))
    assert paths
    before = {p.name: p.read_bytes() for p in paths}
    removed = paths[0]
    removed.unlink()
    run("metrics", "--config-ids", *ids)
    output = capsys.readouterr().out
    assert output.count("already on the volume, kept (resume)") == len(paths) - 1
    after = {p.name: p.read_bytes() for p in sorted((directory / "manifold_metrics").glob("p08__*.json"))}
    assert set(after) == set(before)
    assert all(after[name] == before[name] for name in before if name != removed.name)
