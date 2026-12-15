"""scripts/train_featurizers_on_gpt2.py stage logic on the UNMODIFIED base GPT-2 with tiny featurizers (no network:
the token file is written from fixed sentences). Metric values are written to files and never read or printed."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import scripts.train_featurizers_on_gpt2 as script

TINY_CLI = ["--context-length", "16", "--num-train-tokens", "1500", "--num-heldout-tokens", "300",
            "--checkpoint-train-tokens", "750", "--batch-size", "128", "--num-blocks", "8", "--num-sae-latents", "24",
            "--active-blocks", "2", "--max-units", "6", "--num-permutations-c1", "5", "--num-bootstrap-c2", "5",
            "--num-permutations-c3", "3", "--random-baseline-seeds", "1", "--device", "cpu"]
SENTENCES = [
    "The committee met in January to review the budget for the coming year.",
    "Rain fell for most of the week, and the river rose above its banks by Friday.",
    "She opened the old book and found a pressed flower between two pages.",
    "Engineers tested the bridge with heavy trucks before it opened to traffic.",
]


def tiny_args(output_dir, *extra: str):
    args = script.build_argument_parser().parse_args([*TINY_CLI, "--output-dir", str(output_dir), *extra])
    script.finalize_arguments(args)
    return args


def write_tiny_token_sets(output_dir) -> None:
    from transformers import GPT2TokenizerFast

    from src.featurizers.activation_caching import take_token_sequences

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    documents = iter(SENTENCES * 200)
    heldout = take_token_sequences(documents, tokenizer, 20, context_length=16)
    train = take_token_sequences(documents, tokenizer, 100, context_length=16)
    meta = {"source_used": "test_sentences", "source_errors": {}, "context_length": 16, "bos_position_excluded": True}
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / "token_sets.npz", train=train, heldout=heldout, metadata=json.dumps(meta))


@pytest.fixture(scope="module")
def swept_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("featurizers_gpt2_stage_test")
    write_tiny_token_sets(directory)
    commits = []
    args = tiny_args(directory)
    args.on_output_written = lambda: commits.append(1)
    script.run_featurizer_stages(args, {"git_commit": "test"}, ("sweep",))
    assert len(commits) >= 4  # 2 fits + selection + timings (the callback is how Modal commits the volume)
    return directory


def test_sweep_writes_both_fits_and_the_selection(swept_dir):
    for kind in script.KINDS:
        assert script.state_path(swept_dir, script.fit_label(kind, 2, 0)).exists()
        assert script.fit_record_path(swept_dir, script.fit_label(kind, 2, 0)).exists()
    assert (swept_dir / "sparsity_selection.json").exists()
    assert (swept_dir / "run_provenance__sweep.json").exists() and (swept_dir / "timings__sweep.json").exists()


def test_sweep_reuses_completed_fits_instead_of_refitting(swept_dir, capsys):
    states = {kind: script.state_path(swept_dir, script.fit_label(kind, 2, 0)) for kind in script.KINDS}
    before = {kind: path.stat().st_mtime_ns for kind, path in states.items()}
    script.run_featurizer_stages(tiny_args(swept_dir, "--run-record-tag", "rerun"), {}, ("sweep",))
    assert capsys.readouterr().out.count("reused the saved fit") == 2
    assert {kind: path.stat().st_mtime_ns for kind, path in states.items()} == before
    assert (swept_dir / "run_provenance__sweep__rerun.json").exists()


def test_every_fit_gets_a_fresh_stream_with_the_same_seeded_order(swept_dir):
    from src.featurizers.activation_caching import Gpt2ActivationStream, load_gpt2_for_featurizers

    args = tiny_args(swept_dir, "--max-in-memory-gb", "0")
    model = load_gpt2_for_featurizers(None, device="cpu")
    sequences = np.load(swept_dir / "token_sets.npz")["train"]
    sources = script.training_activation_sources(args, model, sequences, seed=0)
    first, second = sources(), sources()
    assert isinstance(first, Gpt2ActivationStream) and first is not second
    first.next_batch(64)  # a used stream must not shift the next fit's batches
    torch.testing.assert_close(sources().next_batch(64), second.next_batch(64))


def test_null_chain_link_fits_on_the_base_model_then_metrics_run_separately(swept_dir):
    warm = [str(script.state_path(swept_dir, script.fit_label(kind, 2, 0))) for kind in script.KINDS]
    fit_args = tiny_args(swept_dir, "--stage", "checkpoint", "--base-model-link", "--checkpoint-label", "g6_link01",
                         "--skip-manifold-metrics", "--warm-start-from", *warm)
    script.run_featurizer_stages(fit_args, {}, ("checkpoint",))
    for kind in script.KINDS:
        record = json.loads(script.fit_record_path(swept_dir, f"g6_link01__{kind}").read_text())
        assert record["model"] == "base" and record["settings"]["warm_started"]
        assert record["steps_trained"] == 750 // 128
        assert not (swept_dir / "manifold_metrics" / f"g6_link01__{kind}.json").exists()
    metric_args = tiny_args(swept_dir, "--stage", "checkpoint-metrics", "--base-model-link", "--checkpoint-label", "g6_link01")
    script.run_featurizer_stages(metric_args, {}, ("checkpoint-metrics",))
    for kind in script.KINDS:
        assert (swept_dir / "manifold_metrics" / f"g6_link01__{kind}.json").exists()


def test_stages_refuse_to_run_out_of_order(swept_dir, tmp_path):
    with pytest.raises(SystemExit, match="sparsity_selection.json is missing"):
        write_tiny_token_sets(tmp_path)
        script.run_featurizer_stages(tiny_args(tmp_path, "--stage", "seeds"), {}, ("seeds",))
    with pytest.raises(SystemExit, match="missing"):  # seed-1 fits do not exist: no silent skip
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "manifold", "--seeds", "1"), {}, ("manifold",))
    with pytest.raises(SystemExit, match="run --stage checkpoint first"):
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "checkpoint-metrics", "--base-model-link",
                                               "--checkpoint-label", "never_fitted"), {}, ("checkpoint-metrics",))
    with pytest.raises(SystemExit, match="exclude each other"):
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "checkpoint", "--base-model-link",
                                               "--checkpoint-dir", str(tmp_path), "--checkpoint-label", "x"), {}, ("checkpoint",))
    with pytest.raises(SystemExit, match="needs --warm-start-from"):
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "checkpoint", "--base-model-link",
                                               "--checkpoint-label", "x"), {}, ("checkpoint",))
    with pytest.raises(ValueError, match="unknown stage"):
        script.run_featurizer_stages(tiny_args(swept_dir), {}, ("select",))


def test_featurizer_space_geometry_writes_the_reconstructions_the_metrics_tested(swept_dir):
    """Section 4.5 inputs: the npz arrays are the restricted reconstructions whose circle statistics the metrics file
    holds (same supports, same encode + reconstruct), for the base fits and for a base-model (null-chain) link."""
    from src.analysis.featurizer_manifold_metrics import circle_criteria, reconstruct_from_unit_codes, encode_to_unit_codes
    from src.analysis.sae_vs_bsf_preregistered_decision import build_featurizer_space_base_plane, featurizer_space_swap_metrics
    from src.featurizers.activation_caching import cache_calendar_concept_activations, load_gpt2_for_featurizers
    from src.featurizers.training import load_featurizer_from_state

    script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "manifold", "--seeds", "--skip-pretrained-reference"), {}, ("manifold",))
    warm = [str(script.state_path(swept_dir, script.fit_label(kind, 2, 0))) for kind in script.KINDS]
    script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "checkpoint", "--base-model-link", "--checkpoint-label",
                                           "g6_geom01", "--warm-start-from", *warm), {}, ("checkpoint",))
    labels = [script.fit_label(kind, 2, 0) for kind in script.KINDS] + [f"g6_geom01__{kind}" for kind in script.KINDS]
    commits = []
    args = tiny_args(swept_dir, "--stage", "featurizer-space-geometry", "--base-model-link", "--fit-labels", *labels)
    args.on_output_written = lambda: commits.append(1)
    script.run_featurizer_stages(args, {}, ("featurizer-space-geometry",))
    assert len(commits) >= len(labels)
    concepts = cache_calendar_concept_activations(load_gpt2_for_featurizers(None, device="cpu"))
    for label in labels:
        metrics = json.loads((swept_dir / "manifold_metrics" / f"{label}.json").read_text())
        featurizer, normalizer, _ = load_featurizer_from_state(torch.load(script.state_path(swept_dir, label), weights_only=False))
        with np.load(swept_dir / "featurizer_space_geometry" / f"{label}.npz") as data:
            assert str(data["label"]) == label and str(data["model"]) == "base"
            for concept, num_values in (("months", 12), ("days_of_week", 7)):
                codes = encode_to_unit_codes(featurizer, normalizer, concepts[concept].reshape(num_values * 24, -1))
                for method in ("statistical", "geometric"):
                    array = data[f"{concept}__{method}"]
                    units = script.capture_support_units(metrics[concept]["capture"][method])
                    assert array.shape == (num_values, 24, 768) and array.dtype == np.float32
                    assert data[f"support_units__{concept}__{method}"].tolist() == units
                    expected = reconstruct_from_unit_codes(featurizer, normalizer, codes, units).reshape(num_values, 24, 768)
                    np.testing.assert_allclose(array, expected, rtol=1e-5, atol=1e-4)
                    restricted = metrics[concept]["geometry"][f"restricted_to_{method}_support"]
                    if units and "skipped" not in restricted:  # the same reconstruction the metrics job tested
                        recomputed = circle_criteria(array.astype(np.float64), 0, 0, 0)
                        assert recomputed["rho_cyclic"] == pytest.approx(restricted["rho_cyclic"], abs=1e-6)
                    else:
                        assert bool(data[f"empty_support__{concept}__{method}"])
            if data["support_units__months__statistical"].size:
                plane = build_featurizer_space_base_plane(data["months__statistical"])
                assert abs(featurizer_space_swap_metrics(plane, data["months__statistical"], (3, 7))["S"]) < 1e-6


def test_featurizer_space_geometry_refusals(swept_dir, tmp_path):
    label = script.fit_label("vanilla_bsf", 2, 0)
    with pytest.raises(SystemExit, match="needs --fit-labels"):
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "featurizer-space-geometry", "--base-model-link"),
                                     {}, ("featurizer-space-geometry",))
    with pytest.raises(SystemExit, match="exactly one of --checkpoint-dir and --base-model-link"):
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "featurizer-space-geometry", "--base-model-link",
                                               "--checkpoint-dir", str(tmp_path), "--fit-labels", label), {}, ("featurizer-space-geometry",))
    with pytest.raises(SystemExit, match="missing"):
        script.run_featurizer_stages(tiny_args(swept_dir, "--stage", "featurizer-space-geometry", "--base-model-link",
                                               "--fit-labels", "never_fitted__vanilla_bsf"), {}, ("featurizer-space-geometry",))


def test_launcher_geometry_jobs_write_resume_and_use_the_right_model(swept_dir, tmp_path, monkeypatch):
    """The FSG container op (modal_apps/run_featurizers_on_modal.py) with a fake volume: base-fits job and a
    base-model chain link; supports are given in the shape the metrics jobs store them (only those keys are read)."""
    import shutil
    from types import SimpleNamespace

    import modal_apps.run_featurizers_on_modal as launcher
    from src.featurizers.modal_launch_plan import FSG_OPERATION, FeaturizerJob, null_chain_links

    root = tmp_path / "featurizers_gpt2"
    (root / "featurizer_states").mkdir(parents=True)
    shutil.copy(swept_dir / "sparsity_selection.json", root)
    links = null_chain_links(1, "tmp_g6")
    supports = {concept: {"capture": {method: {"selected_units": [0, 1], "units_to_threshold": 2} for method in
                                      ("statistical", "geometric")}} for concept in ("months", "days_of_week")}
    for kind in script.KINDS:
        for label in (script.fit_label(kind, 2, 0), f"{links[0].label_prefix(2)}__{kind}"):
            shutil.copy(script.state_path(swept_dir, script.fit_label(kind, 2, 0)), script.state_path(root, label))
            script.write_json(root / "manifold_metrics" / f"{label}.json", {"label": label, **supports})
    commits = []
    monkeypatch.setattr(launcher, "RESULTS_MOUNT", str(tmp_path))
    monkeypatch.setattr(launcher, "results_volume", SimpleNamespace(commit=lambda: commits.append(1), reload=lambda: None))
    operation = launcher.OPERATIONS[FSG_OPERATION]
    base_job = FeaturizerJob("FSG__base", "FSG", FSG_OPERATION, "cpu", "sae_bsf", "featurizers_gpt2").to_dict()
    link_job = FeaturizerJob("FSG__G6__tmp", "FSG", FSG_OPERATION, "cpu", "sae_bsf", "featurizers_gpt2", links=links).to_dict()
    assert [entry["files_written"] for entry in operation(base_job, {})["links"]] == [2]
    assert [entry["files_written"] for entry in operation(link_job, {})["links"]] == [2]
    assert [entry["files_written"] for entry in operation(base_job, {})["links"]] == [0]  # resume: kept, not rewritten
    written = sorted(path.stem for path in (root / "featurizer_space_geometry").glob("*.npz"))
    expected = [script.fit_label(kind, 2, 0) for kind in script.KINDS] + [f"{links[0].label_prefix(2)}__{kind}" for kind in script.KINDS]
    assert written == sorted(expected) and not list((root / "featurizer_space_geometry").glob("*.partial"))
    with np.load(root / "featurizer_space_geometry" / f"{links[0].label_prefix(2)}__vanilla_bsf.npz") as data:
        assert str(data["model"]) == "base" and data["months__statistical"].shape == (12, 24, 768)
        assert data["support_units__days_of_week__geometric"].tolist() == [0, 1]
    assert commits
