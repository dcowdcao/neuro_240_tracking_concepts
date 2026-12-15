"""SAE vs BSF pipeline (pre-registration 03): featurizer training, capture metrics, activation caching.

Everything here runs on synthetic data, the UNMODIFIED base GPT-2, or UNTRAINED tiny board models.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis.featurizer_manifold_metrics import (
    _block_support_greedy,
    _block_support_greedy_codes,
    coordinates_in_centered_span,
    encode_to_unit_codes,
    greedy_unit_support,
    greedy_unit_support_from_codes,
    normalized_points,
    select_matched_sparsity,
)
from src.featurizers.third_party_imports import import_bsf, load_bhalla_subspace_capture
from src.featurizers.training import (
    ActivationNormalizer,
    evaluate_reconstruction,
    load_featurizer_from_state,
    matched_featurizer_pair,
    train_featurizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- synthetic planted circle

def planted_circle_data(seed: int = 1, dimension: int = 24, num_samples: int = 24_000, num_distractors: int = 16, noise: float = 0.05):
    """Half the samples lie on a circle (radius 2) in a random 2-D plane; the other half are one of 16 random
    unit directions times U(1, 2); plus isotropic noise. Manifold points: 12 equally spaced circle points."""
    rng = np.random.default_rng(seed)
    plane = np.linalg.qr(rng.standard_normal((dimension, dimension)))[0][:, :2].T
    distractors = rng.standard_normal((num_distractors, dimension))
    distractors /= np.linalg.norm(distractors, axis=1, keepdims=True)
    on_circle = rng.random(num_samples) < 0.5
    theta = rng.uniform(0, 2 * np.pi, num_samples)
    circle = 2.0 * (np.cos(theta)[:, None] * plane[0] + np.sin(theta)[:, None] * plane[1])
    other = rng.uniform(1, 2, num_samples)[:, None] * distractors[rng.integers(0, num_distractors, num_samples)]
    samples = np.where(on_circle[:, None], circle, other) + noise * rng.standard_normal((num_samples, dimension))
    angles = 2 * np.pi * np.arange(12) / 12
    points = 2.0 * (np.cos(angles)[:, None] * plane[0] + np.sin(angles)[:, None] * plane[1])
    return samples.astype(np.float32), points.astype(np.float32)


@pytest.fixture(scope="module")
def planted_circle_fits():
    samples, points = planted_circle_data()
    train, heldout = samples[:20_000], samples[20_000:]
    fits = {}
    # matched: BSF 21 blocks x 3 with 1 active block (3 dims) vs SAE 64 latents with k = 3
    for kind, units, active in (("batchtopk_sae", 64, 3), ("vanilla_bsf", 21, 1)):
        result = train_featurizer(train, kind, units, active, steps=1500, lr=3e-3, seed=1, batch_size=512,
                                  heldout_activations=heldout, eval_every=500, log_every=100)
        codes = encode_to_unit_codes(result.featurizer, result.normalizer, points)
        atoms = result.featurizer.unit_decoder_atoms().detach().numpy()
        points_normalized = normalized_points(result.normalizer, points)
        fits[kind] = {
            "result": result,
            "heldout": evaluate_reconstruction(result.featurizer, result.normalizer, heldout),
            "geometric": greedy_unit_support(points_normalized, atoms, max_units=32),
            "statistical": greedy_unit_support_from_codes(points_normalized, codes, atoms, max_units=32),
        }
    return fits


def test_sae_and_bsf_reduce_fvu_on_planted_low_dimensional_manifold(planted_circle_fits):
    for kind, fit in planted_circle_fits.items():
        heldout_rows = [row for row in fit["result"].training_curve if "heldout_fvu" in row]
        print(f"{kind}: held-out FVU {[round(r['heldout_fvu'], 4) for r in heldout_rows]}, "
              f"dead fraction {fit['heldout']['dead_fraction']:.2f}")
        assert fit["heldout"]["fvu"] < 0.1, (kind, fit["heldout"])
        assert heldout_rows[-1]["heldout_fvu"] < heldout_rows[0]["heldout_fvu"] or heldout_rows[0]["heldout_fvu"] < 0.1


def test_bsf_captures_the_circle_with_one_block_while_the_sae_needs_several_atoms(planted_circle_fits):
    sae, bsf = planted_circle_fits["batchtopk_sae"], planted_circle_fits["vanilla_bsf"]
    print(
        f"geometric (decoder directions) units to 90%: SAE {sae['geometric'].units_to_threshold} atoms, "
        f"BSF {bsf['geometric'].units_to_threshold} block(s); statistical (codes): SAE "
        f"{sae['statistical'].units_to_threshold} atoms, BSF {bsf['statistical'].units_to_threshold} block(s)"
    )
    assert bsf["geometric"].units_to_threshold == 1  # one block's span contains the plane
    assert sae["geometric"].units_to_threshold >= 2  # a 1-d atom cannot span a plane
    assert sae["statistical"].units_to_threshold >= 3  # nonnegative TopK codes tile the circle
    assert bsf["statistical"].units_to_threshold < sae["statistical"].units_to_threshold


# --------------------------------------------------------------------------- our block greedy == Bhalla's for 1-d units

def test_block_greedy_with_one_dimensional_units_reproduces_bhalla_find_support_greedy():
    rng = np.random.default_rng(0)
    points = rng.standard_normal((20, 16)).astype(np.float32) @ rng.standard_normal((16, 16)).astype(np.float32)
    atoms = rng.standard_normal((40, 1, 16)).astype(np.float32)
    bhalla = load_bhalla_subspace_capture()
    selected, curve, _ = bhalla.find_support_greedy(points, atoms[:, 0, :], max_k=10, var_threshold=1.0 + 1e-6)
    ours_selected, ours_curve = _block_support_greedy(points, atoms, max_units=10)
    assert list(selected) == ours_selected
    np.testing.assert_allclose(curve, ours_curve, atol=1e-5)
    via_dispatch = greedy_unit_support(points, atoms, max_units=10, force_block_implementation=True)
    assert via_dispatch.selected_units == ours_selected


def test_block_codes_greedy_with_one_dimensional_units_reproduces_bhalla_find_support_greedy_codes():
    rng = np.random.default_rng(1)
    atoms = rng.standard_normal((30, 1, 12)).astype(np.float32)
    codes = np.maximum(rng.standard_normal((25, 30, 1)), 0).astype(np.float32) * (rng.random((25, 30, 1)) < 0.3)
    points = np.einsum("nus,usd->nd", codes, atoms) + 0.01 * rng.standard_normal((25, 12)).astype(np.float32)
    ours_selected, ours_curve = _block_support_greedy_codes(points, codes, atoms, max_units=8)
    support = greedy_unit_support_from_codes(points, codes, atoms, max_units=8)  # dispatches to Bhalla's function
    assert support.implementation.startswith("sae_manifold")
    assert support.selected_units == ours_selected
    np.testing.assert_allclose(support.variance_curve, ours_curve, atol=1e-4)


# --------------------------------------------------------------------------- training mechanics

def _small_data(seed: int = 0, n: int = 4000, d: int = 16) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


@pytest.mark.parametrize("kind,units,active", [("batchtopk_sae", 48, 6.0), ("vanilla_bsf", 16, 2)])
def test_warm_start_resumes_from_the_given_state(kind, units, active):
    data = _small_data()
    first = train_featurizer(data, kind, units, active, steps=40, lr=1e-3, seed=0, batch_size=256, log_every=5)
    state = first.state()
    resumed_without_steps = train_featurizer(data, kind, units, active, steps=0, lr=1e-3, seed=123, warm_start_state=state,
                                             batch_size=256, refit_normalizer=False)
    for name, tensor in resumed_without_steps.featurizer.state_dict().items():
        assert torch.equal(tensor.cpu(), state["featurizer_state_dict"][name]), name
    assert torch.equal(resumed_without_steps.steps_since_fired, state["steps_since_fired"])
    assert resumed_without_steps.total_steps_including_warm_start == 40
    warm = train_featurizer(data, kind, units, active, steps=20, lr=1e-3, seed=0, warm_start_state=state, batch_size=256, log_every=5)
    cold = train_featurizer(data, kind, units, active, steps=20, lr=1e-3, seed=0, batch_size=256, log_every=5)
    assert warm.training_curve[0]["reconstruction_loss"] < cold.training_curve[0]["reconstruction_loss"]
    assert warm.settings["warm_started"] and warm.total_steps_including_warm_start == 60
    with pytest.raises(ValueError):
        train_featurizer(data, kind, units * 2, active, steps=1, lr=1e-3, seed=0, warm_start_state=state, batch_size=256)
    reloaded, normalizer, _ = load_featurizer_from_state(warm.state())
    assert evaluate_reconstruction(reloaded, normalizer, data)["fvu"] == pytest.approx(
        evaluate_reconstruction(warm.featurizer, warm.normalizer, data)["fvu"], rel=1e-6)


def test_matched_pair_has_equal_active_dimensions_and_the_trained_models_respect_them():
    specs = matched_featurizer_pair(768, num_blocks=2048, active_blocks=16)
    assert (specs["batchtopk_sae"].num_units, specs["batchtopk_sae"].active_units) == (6144, 48.0)
    assert (specs["vanilla_bsf"].num_units, specs["vanilla_bsf"].active_units, specs["vanilla_bsf"].unit_size) == (2048, 16, 3)
    assert specs["batchtopk_sae"].active_dimensions == specs["vanilla_bsf"].active_dimensions == 48
    assert specs["batchtopk_sae"].dictionary_dimensions == specs["vanilla_bsf"].dictionary_dimensions == 6144
    board = matched_featurizer_pair(128, num_blocks=341, active_blocks=4, num_sae_latents=1024)
    assert board["batchtopk_sae"].active_units == 12.0 and board["batchtopk_sae"].num_units == 1024

    data = torch.as_tensor(_small_data(d=24))
    small = matched_featurizer_pair(24, num_blocks=20, active_blocks=2)
    sae = train_featurizer(data, "batchtopk_sae", small["batchtopk_sae"].num_units, small["batchtopk_sae"].active_units,
                           steps=30, lr=1e-3, seed=0, batch_size=256)
    bsf = train_featurizer(data, "vanilla_bsf", small["vanilla_bsf"].num_units, small["vanilla_bsf"].active_units,
                           steps=30, lr=1e-3, seed=0, batch_size=256)
    x = sae.normalizer.normalize(data[:512])
    batchtopk_acts, _ = sae.featurizer.sae.encode_with_hidden_pre(x)  # BatchTopK: exactly k per sample on average
    assert float((batchtopk_acts > 0).sum()) / 512 == pytest.approx(6.0)
    bsf_codes = bsf.featurizer.encode(bsf.normalizer.normalize(data[:512]))
    active_blocks = (bsf_codes.norm(dim=-1) > 0).sum(dim=1)
    assert torch.all(active_blocks == 2)  # per-sample block TopK: exactly 2 blocks = 6 dimensions


@pytest.mark.parametrize("kind,units,active", [("batchtopk_sae", 32, 4.0), ("vanilla_bsf", 12, 2)])
def test_training_is_deterministic_given_the_seed(kind, units, active):
    data = _small_data(seed=3)
    runs = [train_featurizer(data, kind, units, active, steps=25, lr=1e-3, seed=seed, batch_size=128, log_every=5)
            for seed in (7, 7, 8)]
    for name, tensor in runs[0].featurizer.state_dict().items():
        assert torch.equal(tensor, runs[1].featurizer.state_dict()[name]), name
    assert runs[0].training_curve == runs[1].training_curve
    assert any(not torch.equal(t, runs[2].featurizer.state_dict()[n]) for n, t in runs[0].featurizer.state_dict().items())
    global_state = torch.random.get_rng_state()
    train_featurizer(data, kind, units, active, steps=2, lr=1e-3, seed=0, batch_size=64)
    assert torch.equal(global_state, torch.random.get_rng_state())  # the global RNG is untouched


def test_wrappers_use_the_official_encoders():
    bsf_package = import_bsf()
    data = torch.as_tensor(_small_data(d=12, n=300))
    bsf_fit = train_featurizer(data, "vanilla_bsf", 10, 3, steps=5, lr=1e-3, seed=0, batch_size=64)
    x = bsf_fit.normalizer.normalize(data)
    official = bsf_fit.featurizer.bsf.encode(x)
    _, _, _, reconstruction = bsf_fit.featurizer.training_losses(x, torch.zeros(10, dtype=torch.bool))
    torch.testing.assert_close(bsf_fit.featurizer.decode(official), reconstruction)
    assert isinstance(bsf_fit.featurizer.bsf, bsf_package.VanillaBSF)

    from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAE

    sae_fit = train_featurizer(data, "batchtopk_sae", 24, 3.0, steps=5, lr=1e-3, seed=0, batch_size=64)
    assert isinstance(sae_fit.featurizer.sae, BatchTopKTrainingSAE)
    codes = sae_fit.featurizer.encode(sae_fit.normalizer.normalize(data))
    torch.testing.assert_close(sae_fit.featurizer.decode(codes), sae_fit.featurizer.sae.decode(codes[..., 0]))


def test_normalizer_gives_mean_squared_norm_equal_to_dimension():
    data = torch.as_tensor(_small_data(d=10)) * 7 + 3
    normalizer = ActivationNormalizer.fit(data)
    normalized = normalizer.normalize(data)
    assert float(normalized.pow(2).sum(dim=1).mean()) == pytest.approx(10.0, rel=1e-4)
    torch.testing.assert_close(normalizer.denormalize(normalized), data, rtol=1e-5, atol=1e-4)


# --------------------------------------------------------------------------- analysis helpers

def test_span_coordinates_leave_the_circle_statistics_unchanged():
    from src.analysis.circular_geometry_metrics import (
        LeaveOneValueOutCircularProbe,
        centered_value_centroids,
        euclidean_distance_matrix,
        upper_triangle_values,
        value_angles_radians,
    )

    rng = np.random.default_rng(0)
    data = rng.standard_normal((12, 6, 40)) + 3 * np.cos(2 * np.pi * np.arange(12) / 12)[:, None, None] * rng.standard_normal(40)
    coordinates, basis = coordinates_in_centered_span(data)
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-10)
    original = LeaveOneValueOutCircularProbe(data)._evaluate(value_angles_radians(12))[0]
    reduced = LeaveOneValueOutCircularProbe(coordinates)._evaluate(value_angles_radians(12))[0]
    assert reduced == pytest.approx(original, abs=1e-8)
    np.testing.assert_allclose(upper_triangle_values(euclidean_distance_matrix(centered_value_centroids(data))),
                               upper_triangle_values(euclidean_distance_matrix(centered_value_centroids(coordinates))), atol=1e-8)


def test_sparsity_selection_rule_uses_only_reconstruction_and_follows_its_order():
    def rec(sae_fvu, bsf_fvu, sae_dead=0.0, bsf_dead=0.0):
        return {"batchtopk_sae": {"fvu": sae_fvu, "dead_fraction": sae_dead}, "vanilla_bsf": {"fvu": bsf_fvu, "dead_fraction": bsf_dead}}

    records = {8: rec(0.30, 0.35), 16: rec(0.18, 0.19), 32: rec(0.10, 0.12)}
    assert select_matched_sparsity(records, 0.20, 0.10)["selected_active_blocks"] == 16  # rule 1: smallest passing l
    records = {8: rec(0.30, 0.35), 16: rec(0.25, 0.26), 32: rec(0.22, 0.24, bsf_dead=0.4)}
    chosen = select_matched_sparsity(records, 0.20, 0.10)
    assert chosen["selected_active_blocks"] == 16 and chosen["rule_applied"].startswith("2")
    records = {8: rec(0.30, 0.35, sae_dead=0.5), 16: rec(0.25, 0.26, sae_dead=0.5)}
    assert select_matched_sparsity(records, 0.20, 0.10)["rule_applied"].startswith("3")


# --------------------------------------------------------------------------- GPT-2 caching (UNMODIFIED base model)

@pytest.fixture(scope="module")
def base_gpt2():
    from src.featurizers.activation_caching import load_gpt2_for_featurizers

    return load_gpt2_for_featurizers(None)


@pytest.fixture(scope="module")
def short_token_sequences():
    from transformers import GPT2TokenizerFast

    from src.featurizers.activation_caching import take_token_sequences

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    documents = iter([
        "The committee met in January to review the budget for the coming year.",
        "Rain fell for most of the week, and the river rose above its banks by Friday.",
        "She opened the old book and found a pressed flower between two pages.",
        "Engineers tested the bridge with heavy trucks before it opened to traffic.",
    ] * 3)
    return take_token_sequences(documents, tokenizer, num_sequences=3, context_length=16)


def test_gpt2_l7_activation_cache_has_the_right_shape_and_site(base_gpt2, short_token_sequences):
    from src.featurizers.activation_caching import GPT2_FEATURIZER_SITE, cache_gpt2_residual_activations

    assert short_token_sequences.shape == (3, 16)
    assert np.all(short_token_sequences[:, 0] == 50256)  # BOS
    activations = cache_gpt2_residual_activations(base_gpt2, short_token_sequences)
    assert activations.shape == (3 * 15, 768) and activations.dtype == torch.float32  # BOS position excluded
    _, cache = base_gpt2.run_with_cache(torch.as_tensor(short_token_sequences, dtype=torch.long),
                                        names_filter=lambda name: name in (GPT2_FEATURIZER_SITE, "blocks.7.hook_resid_pre"))
    full = cache[GPT2_FEATURIZER_SITE][:, 1:].reshape(-1, 768)
    torch.testing.assert_close(activations, full, rtol=1e-5, atol=1e-5)  # stop_at_layer changes nothing
    torch.testing.assert_close(cache["blocks.7.hook_resid_pre"], cache[GPT2_FEATURIZER_SITE])  # L7 = both names


def test_streaming_source_serves_exactly_the_cached_activations(base_gpt2, short_token_sequences):
    from src.featurizers.activation_caching import Gpt2ActivationStream, cache_gpt2_residual_activations

    reference = cache_gpt2_residual_activations(base_gpt2, short_token_sequences)
    # buffers of 1 sequence tile the 3-sequence epoch exactly, so 45 served rows = every activation once
    stream = Gpt2ActivationStream(base_gpt2, short_token_sequences, seed=0, buffer_sequences=1, forward_batch_size=2)
    served = torch.cat([stream.next_batch(9) for _ in range(5)])
    key = lambda t: t[torch.argsort(t[:, 0])]  # noqa: E731
    torch.testing.assert_close(key(served), key(reference), rtol=1e-5, atol=1e-5)
    assert stream.normalizer_sample(20).shape == (20, 768)


def test_gate_checkpoint_directories_load_through_the_single_path(tmp_path, base_gpt2, short_token_sequences):
    """Identity checkpoints (LoRA with B = 0; fp32 full weights of the base) reproduce base L7 activations, and a
    random nonzero LoRA saved to disk equals the in-memory merge (a numerical check, no geometry)."""
    from peft import get_peft_model

    from src.featurizers.activation_caching import cache_gpt2_residual_activations
    from src.models.load_gpt2_into_transformer_lens import (
        GATE_FULL_WEIGHTS_FILENAME,
        build_gpt2_lora_config,
        convert_hf_gpt2_to_hooked_transformer,
        load_base_gpt2_hf_model,
        load_gate_checkpoint_hooked_transformer,
    )

    base_activations = cache_gpt2_residual_activations(base_gpt2, short_token_sequences)
    lora_dir = tmp_path / "lora_run" / "checkpoint_weights" / "step00100"
    get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=4)).save_pretrained(lora_dir)
    full_dir = tmp_path / "full_run" / "checkpoint_weights" / "step00100"
    full_dir.mkdir(parents=True)
    torch.save({k: v.float() for k, v in load_base_gpt2_hf_model().state_dict().items()}, full_dir / GATE_FULL_WEIGHTS_FILENAME)
    for directory in (lora_dir, full_dir):
        loaded = load_gate_checkpoint_hooked_transformer(directory)
        difference = (cache_gpt2_residual_activations(loaded, short_token_sequences) - base_activations).abs().max()
        assert float(difference) <= 1e-5, (directory, float(difference))

    torch.manual_seed(0)
    peft_model = get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=4))
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0, 0.02)
    random_dir = tmp_path / "random_lora" / "checkpoint_weights" / "step00200"
    peft_model.save_pretrained(random_dir)
    from_disk = cache_gpt2_residual_activations(load_gate_checkpoint_hooked_transformer(random_dir), short_token_sequences)
    in_memory = cache_gpt2_residual_activations(convert_hf_gpt2_to_hooked_transformer(peft_model), short_token_sequences)
    torch.testing.assert_close(from_disk, in_memory, rtol=1e-5, atol=1e-5)
    assert float((from_disk - base_activations).abs().max()) > 1e-3  # the adapter was applied
    with pytest.raises(FileNotFoundError):
        load_gate_checkpoint_hooked_transformer(tmp_path)


# --------------------------------------------------------------------------- board caching (UNTRAINED tiny model)

@pytest.fixture(scope="module")
def untrained_board_model_and_data():
    from src.models.build_board_walk_transformer import build_board_walk_transformer
    from src.training.train_board_walk_transformer import build_board_walk_datasets

    datasets = build_board_walk_datasets("torus", board_size=4, num_train_walks=200, walk_length_in_moves=6, num_held_out_edges=2,
                                         num_test_walks_per_held_out_directed_edge=2, num_validation_walks=300, seed=5)
    model = build_board_walk_transformer(datasets.vocabulary.vocab_size, datasets.train_sequences.shape[1], n_layers=2,
                                         d_model=16, n_heads=2, d_mlp=32, seed=11)
    return model, datasets


def test_board_activation_caching_on_an_untrained_model(untrained_board_model_and_data):
    from src.analysis.board_representation_geometry import board_residual_stream_site_names, extract_node_token_representations
    from src.data.generate_board_random_walks import decode_walk_transitions, held_out_edges_to_directed_edges
    from src.featurizers.activation_caching import (
        build_board_featurizer_walks,
        cache_board_residual_activations,
        collect_board_node_occurrence_activations,
    )

    model, datasets = untrained_board_model_and_data
    sites = board_residual_stream_site_names(2)
    cached = cache_board_residual_activations(model, datasets.validation_sequences[:40], sites)
    for site in sites:
        assert cached[site].shape == (40 * (datasets.validation_sequences.shape[1] - 1), 16)

    occurrences, node_index = collect_board_node_occurrence_activations(
        model, datasets.validation_sequences, datasets.square_labels, 4, sites[0])
    reference = extract_node_token_representations(model, datasets.validation_sequences, datasets.square_labels, 4, sites=[sites[0]])
    means = np.stack([occurrences[node_index == node].mean(axis=0) for node in range(16)])
    np.testing.assert_allclose(means, reference.representations_by_site[sites[0]], rtol=1e-5, atol=1e-5)

    held_out = datasets.metadata["held_out_undirected_edges"]
    train_walks, heldout_walks = build_board_featurizer_walks("torus", 4, 6, datasets.square_labels, held_out, 50, 20, seed=5)
    again, _ = build_board_featurizer_walks("torus", 4, 6, datasets.square_labels, held_out, 50, 20, seed=5)
    assert np.array_equal(train_walks, again) and train_walks.shape == (50, 14) and heldout_walks.shape == (20, 14)
    assert not np.array_equal(train_walks[:20], heldout_walks)
    excluded = held_out_edges_to_directed_edges([tuple(edge) for edge in held_out])
    for walk in train_walks:
        for source, _, destination in decode_walk_transitions(walk, datasets.square_labels):
            assert (source, destination) not in excluded


def test_board_manifold_metrics_run_on_an_untrained_model(untrained_board_model_and_data):
    from src.analysis.featurizer_manifold_metrics import analyze_featurizer_on_board_nodes
    from src.featurizers.activation_caching import cache_board_residual_activations, collect_board_node_occurrence_activations

    model, datasets = untrained_board_model_and_data
    site = "blocks.0.hook_resid_pre"
    train = cache_board_residual_activations(model, datasets.train_sequences, [site])[site]
    occurrences, node_index = collect_board_node_occurrence_activations(model, datasets.validation_sequences, datasets.square_labels, 4, site)
    for kind, units, active in (("batchtopk_sae", 24, 3.0), ("vanilla_bsf", 8, 1)):
        fit = train_featurizer(train, kind, units, active, steps=10, lr=1e-3, seed=0, batch_size=128)
        metrics = analyze_featurizer_on_board_nodes(fit.featurizer, fit.normalizer, occurrences, node_index, 4, "torus",
                                                    max_units=6, num_permutations=5, num_bootstrap=5, num_random_baseline_seeds=1)
        assert set(metrics["geometry"]) == {"raw", "full_reconstruction", "restricted_to_geometric_support", "restricted_to_statistical_support"}
        assert "seam_pair" in metrics["geometry"]["raw"]  # torus has a seam partner (klein_bottle)
        assert metrics["capture"]["geometric"]["unit_size"] == (1 if kind == "batchtopk_sae" else 3)


def test_board_script_smoke_test_runs_on_an_untrained_model():
    completed = subprocess.run([sys.executable, "scripts/train_featurizers_on_board_checkpoints.py", "--smoke-test"],
                               capture_output=True, text=True, timeout=240, cwd=REPO_ROOT)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "featurizers_board_SMOKE_TEST" in completed.stdout


def test_calendar_analysis_runs_and_the_top_bsf_block_contains_the_planted_circle_plane(planted_circle_fits):
    from src.analysis.featurizer_manifold_metrics import analyze_featurizer_on_calendar_concept

    _, points = planted_circle_data()
    rng = np.random.default_rng(5)
    by_value = points[:, None, :] + 0.05 * rng.standard_normal((12, 8, points.shape[1])).astype(np.float32)  # 12 values x 8 "templates"
    angles = {}
    for kind, fit in planted_circle_fits.items():
        result = fit["result"]
        metrics = analyze_featurizer_on_calendar_concept(result.featurizer, result.normalizer, by_value, max_units=16,
                                                         num_permutations_c1=50, num_bootstrap_c2=50, num_permutations_c3=20,
                                                         num_random_baseline_seeds=1)
        raw = metrics["geometry"]["raw"]  # 20 permutations: p >= 1/21, so check the C3 error itself
        assert raw["c3_mean_angular_error_degrees"] < 45 and raw["rho_cyclic"] > 0.9
        assert set(metrics["geometry"]) == {"raw", "full_reconstruction", "restricted_to_geometric_support", "restricted_to_statistical_support"}
        angles[kind] = metrics["plane_alignment"]["encoding_plane__geometric_support"]["matched_dimensions"]["max_angle_degrees"]
    print(f"max principal angle, circle plane vs top block (BSF) / top 3 atoms (SAE): {angles}")
    assert angles["vanilla_bsf"] < 10.0


def test_plateau_check_flags_fits_still_improving_late():
    from src.analysis.featurizer_manifold_metrics import plateau_check

    flat = [{"step": s, "heldout_fvu": v} for s, v in ((100, 0.5), (800, 0.201), (1000, 0.200))]
    falling = [{"step": s, "heldout_fvu": v} for s, v in ((100, 0.5), (800, 0.30), (1000, 0.20))]
    assert plateau_check(flat)["under_trained"] is False
    assert plateau_check(falling)["under_trained"] is True
    assert plateau_check([{"step": 1, "batch_fvu": 0.3}])["under_trained"] is None
