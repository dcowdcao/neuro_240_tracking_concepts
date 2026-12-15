"""Pre-registration 11: the pre-registration 08 winners at the dense calendar checkpoints (plan, cost, launcher plumbing)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.featurizers import prereg08_plan
from src.featurizers import prereg11_dense_plan as plan
from src.featurizers.modal_launch_plan import launch_waves, required_gate_checkpoint_dirs

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_featurizers_are_the_committed_prereg08_family_winners():
    decision = json.loads((REPO_ROOT / "results/featurizer_improvements_decision/decision.json").read_text())
    assert plan.WINNER_CONFIG_IDS == tuple(decision["families"][family]["best_config_id"] for family in ("sae", "bsf"))
    configs = prereg08_plan.config_by_id()
    # both winners are pre-registration 03 G1 fits, reused in place (never refitted here)
    assert [configs[cid].reuse_label for cid in plan.WINNER_CONFIG_IDS] == ["base__batchtopk_sae__l16__seed0",
                                                                           "base__vanilla_bsf__l16__seed0"]
    smoke = prereg08_plan.config_by_id(smoke=True)
    assert [smoke[cid].kind for cid in plan.SMOKE_CONFIG_IDS] == [configs[cid].kind for cid in plan.WINNER_CONFIG_IDS]


def test_jobs_cover_every_dense_checkpoint_to_200_of_the_seed0_runs_plus_a_base_link():
    jobs = plan.prereg11_jobs()
    links = {job.job_id: job for job in jobs if job.operation == "p08_links"}
    swaps = {job.job_id: job for job in jobs if job.operation == "p08_swap"}
    assert len(links) == len(swaps) == len(plan.DENSE_RUNS) + 1
    for run in plan.DENSE_RUNS:
        job = links[f"P11_links__{plan.short_dense_name(run)}"]
        assert [link.step for link in job.links] == list(range(10, 201, 10))
        assert all(link.label_template == run and link.checkpoint_dir == f"gate_runs/{run}/checkpoint_weights/step{link.step:05d}"
                   for link in job.links)
        assert {link.model_type for link in job.links} == {"full" if "-full__" in run else "lora"}
        assert swaps[job.job_id.replace("_links", "_swap")].depends_on == (job.job_id,)
    base = links["P11_links__base_model"]
    assert [(link.step, link.checkpoint_dir, link.model_type) for link in base.links] == [(0, None, "base")]
    assert required_gate_checkpoint_dirs(base) == [] and None not in required_gate_checkpoint_dirs(swaps["P11_swap__base_model"])
    assert {job.budget_item for job in jobs} == {"sae_bsf_dense"} and {job.output_dir for job in jobs} == {plan.OUTPUT_DIR}
    assert all(job.config_ids == plan.WINNER_CONFIG_IDS and not job.smoke_test for job in jobs)
    assert sum(job.resource == "gpu" for job in jobs) <= 10  # account-wide GPU limit
    assert {run.split("__")[-1] for run in plan.DENSE_RUNS} == {"seed0"}  # scope B


def test_estimate_fits_the_cap_and_the_smoke_fits_the_smoke_budget():
    from modal_apps.run_featurizers_on_modal import dry_estimate
    from src.utils.modal_budget_guard import compute_budget_check

    full = dry_estimate(experiment="prereg11")
    smoke = dry_estimate(experiment="prereg11", smoke_test=True)
    assert not full["problems"] and not smoke["problems"]
    assert full["worst_case_total_usd"] < 50 and smoke["worst_case_total_usd"] < 0.40
    check = compute_budget_check("sae_bsf_dense", full["worst_case_total_usd"])
    assert check.item_cap_usd == pytest.approx(50.0)


def test_launch_catalog_and_refusals():
    from modal_apps.run_featurizers_on_modal import launch_catalog

    assert [job.job_id for job in launch_catalog(False, False, "prereg11")] == [job.job_id for job in plan.prereg11_jobs()]
    smoke = launch_catalog(True, False, "prereg11")
    assert [job.job_id for job in smoke] == ["SMOKE_P11_fit", "SMOKE_P11_metrics", "SMOKE_P11_links", "SMOKE_P11_swap"]
    assert [link.model_type for link in smoke[2].links] == ["lora", "full", "base"]
    with pytest.raises(SystemExit):
        launch_catalog(False, True, "prereg11")
    with pytest.raises(SystemExit):
        launch_catalog(False, False, "prereg11", p08_winner="sae_k48_owt")


def test_launcher_runs_the_prereg11_smoke_jobs_on_lora_full_and_base_models(tmp_path, monkeypatch):
    """Every smoke job through the launcher's container op (fake volume, offline tokens), with a dense LoRA checkpoint,
    a dense FULL checkpoint saved with the tied embedding stored once (pre-registration 09's format) and the base-model
    link: the argument plumbing, the three loading paths and the saved reconstructions."""
    from types import SimpleNamespace

    import torch
    from peft import get_peft_model
    from transformers import GPT2TokenizerFast

    import modal_apps.run_featurizers_on_modal as launcher
    import scripts.train_featurizers_on_gpt2 as prereg03_script
    from src.featurizers.activation_caching import take_token_sequences
    from src.models.load_gpt2_into_transformer_lens import (
        GATE_FULL_WEIGHTS_FILENAME, build_gpt2_lora_config, load_base_gpt2_hf_model,
    )
    from src.training.finetune_gpt2_modular_arithmetic import full_state_dict_fp32_with_tied_weights_stored_once

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    def offline_token_sets(tokenizer_, num_train_tokens, num_heldout_tokens, context_length=128, source_order=()):
        documents = iter(["The committee met in January to review the budget for the coming year.",
                          "Rain fell for most of the week, and the river rose above its banks by Friday."] * 800)
        heldout = take_token_sequences(documents, tokenizer, -(-num_heldout_tokens // 127), context_length)
        train = take_token_sequences(documents, tokenizer, -(-num_train_tokens // 127), context_length)
        return {"heldout": heldout, "train": train, "source_used": "offline", "source_errors": {}, "context_length": context_length,
                "bos_position_excluded": True}

    (lora_run, lora_step), (full_run, full_step) = plan.SMOKE_CHECKPOINTS
    lora_dir = tmp_path / f"gate_runs/{lora_run}/checkpoint_weights/step{lora_step:05d}"
    get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=4)).save_pretrained(lora_dir)  # B = 0
    full_dir = tmp_path / f"gate_runs/{full_run}/checkpoint_weights/step{full_step:05d}"
    full_dir.mkdir(parents=True)
    torch.save(full_state_dict_fp32_with_tied_weights_stored_once(load_base_gpt2_hf_model()), full_dir / GATE_FULL_WEIGHTS_FILENAME)

    commits = []
    monkeypatch.setattr(prereg03_script, "build_gpt2_token_sets", offline_token_sets)
    monkeypatch.setattr(launcher, "RESULTS_MOUNT", str(tmp_path))
    monkeypatch.setattr(launcher, "results_volume", SimpleNamespace(commit=lambda: commits.append(1), reload=lambda: None))
    for wave in launch_waves(plan.prereg11_smoke_jobs()):
        for job in wave:
            assert launcher.OPERATIONS[job.operation](job.to_dict(), {"git_commit": "test"})["status"] == "completed"
    root = tmp_path / plan.SMOKE_OUTPUT_DIR
    configs = prereg08_plan.config_by_id(smoke=True)
    expected = sorted(prereg08_plan.link_label(configs[cid], run, step) for cid in plan.SMOKE_CONFIG_IDS
                      for run, step in (*plan.SMOKE_CHECKPOINTS, (plan.BASE_MODEL_RUN, 0)))
    assert sorted(p.stem for p in (root / "swap_metrics").glob("*.json")) == expected
    assert sorted(p.stem for p in (root / "featurizer_space_geometry").glob("*.npz")) == expected
    with np.load(root / "featurizer_space_geometry" / f"{expected[0]}.npz") as data:
        assert data["months__statistical"].shape == (12, 24, 768) and data["support_units__months__statistical"].ndim == 1
        assert str(data["representation_space"]) in ("sae_batchtopk", "bsf_vanilla")
    assert list(root.glob("run_provenance__prereg11__*")) and not list(root.glob("run_provenance__prereg08__*"))
    assert commits
    # resume: a second pass over the link and swap jobs loads no model (every link's outputs are already there)
    import scripts.train_featurizer_configurations_on_gpt2 as p08

    def refuse(*args, **kwargs):
        raise AssertionError("a completed link was re-run")

    monkeypatch.setattr(p08, "run_prereg08_stage", refuse)
    for job in plan.prereg11_smoke_jobs()[2:]:
        assert launcher.OPERATIONS[job.operation](job.to_dict(), {"git_commit": "test"})["status"] == "completed"
