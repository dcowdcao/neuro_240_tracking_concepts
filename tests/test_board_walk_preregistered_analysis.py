"""Tests for the pre-registration 02 analysis: RSA inference, decision rules, the 8x8 config, and the summary script.

Validation findings recorded here (no trained model is involved):
  - rsa_selection_statistics reproduces rsa_model_selection_matrix exactly and selects the true topology (and
    seam_pair_statistics the true gluing) on noise-free classical-MDS embeddings of all five boards.
  - On structureless Gaussian embeddings neither criterion fires (0/40 global, 0/32 seam in a design-time check
    with 200 resamples; a smaller version is asserted below).
  - Untrained full-size models (seed 100, never part of the experiment) already show own-topology RSA of
    ~0.13-0.42 at the contextual sites blocks.{0,1}.hook_resid_post, from attention averaging over the walk
    history, but ~0 at the embedding site. This is why the primary site is blocks.0.hook_resid_pre.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from src.analysis.board_representation_geometry import (
    board_residual_stream_site_names,
    classical_mds_embedding,
    rsa_model_selection_matrix,
    rsa_selection_statistics,
    seam_pair_rsa,
    seam_pair_statistics,
)
from src.analysis.board_walk_preregistered_decisions import (
    ALL,
    BEHAVIOUR_FIRST,
    GEOMETRY_FIRST,
    MAJORITY,
    NONE,
    SEAM_PARTNER,
    SIMULTANEOUS,
    aggregate_over_seeds,
    classify_argmax_candidate,
    classify_order,
    classify_q1_outcome,
    classify_q2_outcome,
    classify_q3_outcome,
    first_crossing_step,
    first_persistent_step,
    held_out_edge_inference,
    seam_vs_non_seam_fisher_test,
)
from src.data.board_topologies import SUPPORTED_TOPOLOGIES, compute_geodesic_distance_matrix, list_seam_crossing_edges
from src.data.generate_board_random_walks import _derive_child_seeds, select_held_out_edges
from src.training.train_board_walk_transformer import build_checkpoint_schedule, derive_run_seeds

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "board_walk_experiment_8x8.yaml"
BOARD_SIZE = 8


def mds_embedding_of(topology: str) -> np.ndarray:
    return classical_mds_embedding(compute_geodesic_distance_matrix(topology, BOARD_SIZE))


# --------------------------------------------------------------------------- RSA inference

def test_selection_statistics_reproduce_rsa_and_seam_pair_point_estimates():
    embedding = mds_embedding_of("torus") + np.random.default_rng(0).normal(scale=0.5, size=mds_embedding_of("torus").shape)
    statistics = rsa_selection_statistics(embedding, BOARD_SIZE, "torus", num_permutations=10, num_bootstrap_resamples=10)
    reference = rsa_model_selection_matrix(embedding, BOARD_SIZE)
    assert all(abs(statistics.rho_by_candidate[topology] - reference[topology]) < 1e-12 for topology in reference)
    others = [reference[topology] for topology in reference if topology != "torus"]
    assert statistics.margin == pytest.approx(reference["torus"] - max(others))
    seam = seam_pair_statistics(embedding, BOARD_SIZE, "torus", "klein_bottle", num_permutations=10, num_bootstrap_resamples=10)
    assert seam.difference == pytest.approx(seam_pair_rsa(embedding, BOARD_SIZE, "torus", "klein_bottle").rho_difference_a_minus_b)


@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_true_topology_and_gluing_are_selected_on_ground_truth_embeddings(topology):
    statistics = rsa_selection_statistics(mds_embedding_of(topology), BOARD_SIZE, topology, num_permutations=200, num_bootstrap_resamples=200)
    assert statistics.own_topology_selected(0.01) and statistics.own_rho_related(0.01)
    assert statistics.argmax_candidate == topology
    assert statistics.margin_permutation_p_value == pytest.approx(1 / 201)  # observed exceeds every permutation
    if topology in SEAM_PARTNER:
        seam = seam_pair_statistics(mds_embedding_of(topology), BOARD_SIZE, topology, SEAM_PARTNER[topology], num_permutations=200, num_bootstrap_resamples=200)
        assert seam.own_gluing_selected(0.01)
        # ... and the partner's own embedding is NOT read as this topology's gluing
        reversed_seam = seam_pair_statistics(mds_embedding_of(SEAM_PARTNER[topology]), BOARD_SIZE, topology, SEAM_PARTNER[topology], num_permutations=50, num_bootstrap_resamples=50)
        assert not reversed_seam.own_gluing_selected(0.01)


def test_structureless_embeddings_are_not_selected():
    rng = np.random.default_rng(3)
    for repeat in range(10):
        topology = SUPPORTED_TOPOLOGIES[repeat % len(SUPPORTED_TOPOLOGIES)]
        points = rng.standard_normal((BOARD_SIZE * BOARD_SIZE, 64))
        statistics = rsa_selection_statistics(points, BOARD_SIZE, topology, num_permutations=100, num_bootstrap_resamples=100, rng=np.random.default_rng(repeat))
        assert not statistics.own_topology_selected(0.01)
        assert 1 / 101 <= statistics.margin_permutation_p_value <= 1.0
        if topology in SEAM_PARTNER:
            seam = seam_pair_statistics(points, BOARD_SIZE, topology, SEAM_PARTNER[topology], num_permutations=100, num_bootstrap_resamples=100, rng=np.random.default_rng(repeat))
            assert not seam.own_gluing_selected(0.01)


def test_statistics_are_reproducible_given_the_generator():
    points = np.random.default_rng(1).standard_normal((64, 16))
    first, second = (
        rsa_selection_statistics(points, BOARD_SIZE, "mobius", num_permutations=30, num_bootstrap_resamples=30, rng=np.random.default_rng(5)).to_dict()
        for _ in range(2)
    )
    assert first == second


# --------------------------------------------------------------------------- decision rules

def test_first_persistent_step_requires_every_later_checkpoint():
    steps = [0, 10, 20, 50, 100]
    assert first_persistent_step(steps, [False, True, False, True, True]) == 50
    assert first_persistent_step(steps, [True] * 5) == 0
    assert first_persistent_step(steps, [True, True, True, True, False]) is None
    assert first_crossing_step(steps, [False, True, False, True, True]) == 10
    assert first_persistent_step([100, 0, 50], [True, False, True]) == 50  # order-independent


def test_classify_order():
    assert classify_order(100, 500) == GEOMETRY_FIRST
    assert classify_order(500, 500) == SIMULTANEOUS
    assert classify_order(1000, 500) == BEHAVIOUR_FIRST
    assert classify_order(None, 500) is None and classify_order(100, None) is None


@pytest.mark.parametrize("own, argmax, expected", [
    ("torus", "torus", "correct"),
    ("torus", "cylinder", "gluing_omitted"),
    ("torus", "flat_grid", "gluing_omitted"),
    ("klein_bottle", "mobius", "gluing_omitted"),
    ("cylinder", "flat_grid", "gluing_omitted"),
    ("klein_bottle", "torus", "gluing_confused"),
    ("mobius", "cylinder", "gluing_confused"),
    ("cylinder", "torus", "other"),
    ("torus", "mobius", "other"),
    ("flat_grid", "cylinder", "other"),
])
def test_argmax_classes(own, argmax, expected):
    assert classify_argmax_candidate(own, argmax, BOARD_SIZE) == expected


def test_aggregate_over_seeds():
    assert aggregate_over_seeds([True, True, True]) == ALL
    assert aggregate_over_seeds([True, False, True]) == MAJORITY
    assert aggregate_over_seeds([True, False, False]) == NONE
    assert aggregate_over_seeds([]) == NONE


def test_held_out_edge_inference_uses_undirected_edges_and_chance_one_over_num_nodes():
    records = [
        {"source_node_index": 0, "destination_node_index": 7, "is_seam_crossing": True},
        {"source_node_index": 7, "destination_node_index": 0, "is_seam_crossing": True},
        {"source_node_index": 8, "destination_node_index": 15, "is_seam_crossing": True},
        {"source_node_index": 15, "destination_node_index": 8, "is_seam_crossing": True},
        {"source_node_index": 1, "destination_node_index": 2, "is_seam_crossing": False},
        {"source_node_index": 2, "destination_node_index": 1, "is_seam_crossing": False},
    ]
    accuracies = {"0->7": 0.75, "7->0": 0.25, "8->15": 0.0, "15->8": 0.25, "1->2": 0.0, "2->1": 0.0}
    result = held_out_edge_inference({"held_out_edge_accuracy_by_directed_edge": accuracies}, records, 4, 64)
    assert result["chance_accuracy"] == 1 / 64
    seam = result["seam"]
    assert seam["num_edges"] == 2 and seam["num_inferred"] == 1 and seam["inferred"]  # 1 of 2 edges >= 0.5
    assert seam["walk_accuracy"] == pytest.approx(5 / 16) and seam["num_walks"] == 16
    assert seam["walk_binomial_p_value_vs_chance"] < 0.01
    assert not result["non_seam"]["inferred"] and result["non_seam"]["walk_binomial_p_value_vs_chance"] == 1.0


def topology_row(valid=ALL, global_level=ALL, seam_level=ALL, omitted=False, related=ALL, topology="torus"):
    return {"valid_level": valid, "global_level": global_level, "seam_level": None if topology == "flat_grid" else seam_level,
            "argmax_gluing_omitted_majority": omitted, "related_level": related}


def rows(**overrides_by_topology):
    return {topology: topology_row(topology=topology, **overrides_by_topology.get(topology, {})) for topology in SUPPORTED_TOPOLOGIES}


def test_q1_outcomes_follow_the_preregistered_order():
    assert classify_q1_outcome(rows()) == "A"
    assert classify_q1_outcome(rows(torus={"seam_level": MAJORITY})) == "B"
    assert classify_q1_outcome(rows(torus={"seam_level": NONE})) == "C"
    gluing_blind = {topology: {"global_level": NONE, "seam_level": NONE, "omitted": True} for topology in ("cylinder", "torus")}
    assert classify_q1_outcome(rows(**gluing_blind)) == "D"
    no_geometry = {topology: {"global_level": NONE, "seam_level": NONE, "related": NONE} for topology in ("flat_grid", "cylinder", "mobius")}
    assert classify_q1_outcome(rows(**no_geometry)) == "F"
    assert classify_q1_outcome(rows(mobius={"global_level": NONE})) == "M"
    assert classify_q1_outcome(rows(klein_bottle={"valid": NONE})) == "E"  # E is checked first


def test_q2_outcome_sign_test():
    assert classify_q2_outcome([GEOMETRY_FIRST] * 5)["outcome"] == "INSUFFICIENT"
    assert classify_q2_outcome([GEOMETRY_FIRST] * 12 + [BEHAVIOUR_FIRST] * 3)["outcome"] == "GEOMETRY_PRECEDES"
    assert classify_q2_outcome([GEOMETRY_FIRST] * 11 + [BEHAVIOUR_FIRST] * 4)["outcome"] == "NO_CONSISTENT_ORDER"
    assert classify_q2_outcome([BEHAVIOUR_FIRST] * 12 + [GEOMETRY_FIRST] * 3)["outcome"] == "BEHAVIOUR_PRECEDES"
    assert classify_q2_outcome([SIMULTANEOUS] * 8 + [GEOMETRY_FIRST] * 7)["outcome"] == "CONCURRENT"
    assert classify_q2_outcome([None] * 15)["outcome"] == "INSUFFICIENT"


def test_q3_outcome_and_fisher_test():
    levels = {topology: {"non_seam_level": ALL, "seam_level": None if topology == "flat_grid" else NONE} for topology in SUPPORTED_TOPOLOGIES}
    outcome = classify_q3_outcome(levels)
    assert outcome["infers_non_seam_edges"] and not outcome["infers_seam_edges"]
    levels["torus"]["seam_level"] = levels["mobius"]["seam_level"] = levels["cylinder"]["seam_level"] = MAJORITY
    assert classify_q3_outcome(levels)["infers_seam_edges"]
    fisher = seam_vs_non_seam_fisher_test([True] * 2 + [False] * 46, [True] * 40 + [False] * 8)
    assert fisher["p_value"] < 0.001 and fisher["seam_rate"] < fisher["non_seam_rate"]


# --------------------------------------------------------------------------- the pre-registered 8x8 config

def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def test_8x8_config_fixes_the_preregistered_values():
    config = load_config()
    assert config["preregistered"] is True  # flipped in the freeze commit (tag prereg-02-frozen)
    assert config["data"]["board_size"] == 8 and config["data"]["seeds"] == [0, 1, 2]
    assert config["data"]["topologies"] == list(SUPPORTED_TOPOLOGIES)
    assert config["data"]["num_held_out_edges"] == 8 and config["data"]["seam_edge_fraction"] == 0.5
    assert config["geometry"]["persistent_homology"]["persistence_threshold_fraction"] == 0.43
    assert config["geometry"]["persistent_homology"]["coefficient_fields"] == [2, 3]
    assert config["geometry"]["primary_site"] in board_residual_stream_site_names(config["model"]["n_layers"])
    assert config["geometry"]["primary_site"] == "blocks.0.hook_resid_pre"
    training = config["training"]
    schedule = build_checkpoint_schedule(training["num_steps"], tuple(training["log_spaced_checkpoint_steps"]), training["linear_checkpoint_interval"])
    assert len(schedule) == 54 and schedule[0] == 0 and schedule[-1] == 20000
    assert config["analysis"]["accuracy_step_threshold"] == 0.90 and config["analysis"]["significance_level"] == 0.01


@pytest.mark.parametrize("topology", SUPPORTED_TOPOLOGIES)
def test_8x8_held_out_edge_request_is_feasible_for_every_seed(topology):
    data = load_config()["data"]
    expected_seam = 0 if not list_seam_crossing_edges(topology, BOARD_SIZE) else 4
    seam_edges = set(list_seam_crossing_edges(topology, BOARD_SIZE))
    for seed in data["seeds"]:
        _, held_out_seed, _, _ = _derive_child_seeds(derive_run_seeds(seed)["data"], 4)
        edges = select_held_out_edges(topology, BOARD_SIZE, data["num_held_out_edges"], held_out_seed, data["seam_edge_fraction"])
        assert len(edges) == 8 and sum(edge in seam_edges for edge in edges) == expected_seam


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_matches_cpu_for_the_full_size_architecture():
    """Pre-registration 02 requires MPS == CPU (forward pass and a short training run) before the full runs."""
    from src.models.build_board_walk_transformer import BoardWalkTransformerArchitecture, build_board_walk_transformer_from_architecture
    from src.training.train_board_walk_transformer import (
        BoardWalkTrainingConfig, EpochShuffledBatchSampler, build_adamw_optimizer, build_board_walk_datasets,
        compute_next_token_losses, learning_rate_at_step,
    )

    model_config = load_config()["model"]
    datasets = build_board_walk_datasets("klein_bottle", BOARD_SIZE, 512, 32, 8, 1, 64, seed=123)
    architecture = BoardWalkTransformerArchitecture(vocab_size=datasets.vocabulary.vocab_size, n_ctx=datasets.train_sequences.shape[1], **model_config)
    sites = board_residual_stream_site_names(architecture.n_layers)
    tokens = torch.from_numpy(datasets.validation_sequences)
    config = BoardWalkTrainingConfig(num_steps=20, batch_size=64, warmup_steps=5)
    outputs = {}
    for device in ("cpu", "mps"):
        model = build_board_walk_transformer_from_architecture(architecture, seed=7, device=device)
        model.eval()
        logits, cache = model.run_with_cache(tokens.to(device), names_filter=lambda name: name in sites)
        activations = {site: cache[site].cpu() for site in sites}
        model.train()
        optimizer = build_adamw_optimizer(model, config)
        sampler = EpochShuffledBatchSampler(datasets.train_sequences.shape[0], config.batch_size, 0)
        losses = []
        for step in range(config.num_steps):
            for group in optimizer.param_groups:
                group["lr"] = learning_rate_at_step(step, config)
            batch = torch.from_numpy(datasets.train_sequences[sampler.next_batch_indices()]).to(device)
            loss = compute_next_token_losses(model(batch[:, :-1]), batch, datasets.vocabulary.num_node_tokens)["destination_node_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        outputs[device] = (logits.cpu(), activations, np.array(losses))
    assert torch.allclose(outputs["cpu"][0], outputs["mps"][0], atol=1e-4)
    assert all(torch.allclose(outputs["cpu"][1][site], outputs["mps"][1][site], atol=1e-4) for site in sites)
    assert np.abs(outputs["cpu"][2] - outputs["mps"][2]).max() < 1e-3


# --------------------------------------------------------------------------- scripts end to end

def run_script(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *arguments], capture_output=True, text=True, timeout=300, cwd=REPO_ROOT)


def test_8x8_config_smoke_run_and_preregistered_summary(tmp_path):
    for topology in ("flat_grid", "mobius"):
        completed = run_script(str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"), "--config", str(CONFIG_PATH),
                               "--smoke-test", "--topology", topology, "--results-root", str(tmp_path))
        assert completed.returncode == 0, completed.stderr
    completed = run_script(str(REPO_ROOT / "scripts" / "summarize_board_walk_experiment.py"), "--config", str(CONFIG_PATH),
                           "--smoke-test", "--results-root", str(tmp_path))
    assert completed.returncode == 0, completed.stderr
    output_directory = tmp_path / "board_walk_experiment_8x8_SMOKE_TEST" / "preregistered_summary"
    summary = json.loads((output_directory / "experiment_summary.json").read_text())
    assert summary["primary_site"] == "blocks.0.hook_resid_pre"
    assert not summary["provenance"]["ok"] and "smoke-test runs" in summary["provenance"]["problems"]
    assert summary["q1_outcome"] in {"A", "B", "C", "D", "E", "F", "M"}
    assert set(summary["per_topology"]) == set(SUPPORTED_TOPOLOGIES)
    assert summary["per_topology"]["mobius"]["num_present"] == 1
    model = json.loads((output_directory / "per_model" / "mobius_seed0.json").read_text())
    assert [record["step"] for record in model["primary_site_by_checkpoint"]] == model["checkpoint_steps"]
    assert "seam" in model["primary_site_by_checkpoint"][-1] and model["primary_site_by_checkpoint"][-1]["seam"]["partner_topology"] == "cylinder"
    assert set(model["q2"]) >= {"formation_step", "accuracy_step", "order", "seam_formation_step"}
    assert model["q3"]["seam"]["num_edges"] == 2 and model["q3"]["non_seam"]["num_edges"] == 2  # smoke: 4 held-out edges
    assert model["homology_final_primary_site"]["persistence_threshold_fraction"] == 0.43
    assert set(model["all_sites_step0_and_final"]) == set(board_residual_stream_site_names(2))
    assert summary["step0_sanity_check"]["num_models_selected_at_step_0"] in (0, 1, 2)
    assert (output_directory / "outcome_table.md").exists()


def test_8x8_config_refuses_a_full_run_until_preregistered(tmp_path):
    """The guard, tested on a COPY of the 8x8 config with the flag off (the real config is frozen with it on,
    so running the real config here would start a full 20k-step training run)."""
    unregistered_config = tmp_path / "board_walk_experiment_8x8_unregistered.yaml"
    unregistered_config.write_text(CONFIG_PATH.read_text().replace("\npreregistered: true", "\npreregistered: false", 1))
    assert "\npreregistered: false" in unregistered_config.read_text()
    results_root = tmp_path / "results"
    results_root.mkdir()
    completed = run_script(str(REPO_ROOT / "scripts" / "run_board_walk_experiment.py"), "--config", str(unregistered_config),
                           "--results-root", str(results_root))
    assert completed.returncode != 0 and "not pre-registered" in completed.stderr
    assert not any(results_root.iterdir())


def test_untracked_files_do_not_make_the_tree_dirty(tmp_path, monkeypatch):
    """Amendment 1: a campaign writes untracked result files; the next model must still start."""
    import importlib.util
    import subprocess as subprocess_module

    spec = importlib.util.spec_from_file_location("run_board_walk_experiment", REPO_ROOT / "scripts" / "run_board_walk_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = module.read_git_state

    def fake_run(arguments, **kwargs):
        output = "abc123\n" if arguments[1] == "rev-parse" else "?? results/new_file.json\n"
        return subprocess_module.CompletedProcess(arguments, 0, stdout=output, stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    state = function(REPO_ROOT)
    assert state["git_dirty"] is False and state["git_status_porcelain"] == ["?? results/new_file.json"]

    def fake_run_modified(arguments, **kwargs):
        output = "abc123\n" if arguments[1] == "rev-parse" else " M src/analysis/x.py\n?? results/new_file.json\n"
        return subprocess_module.CompletedProcess(arguments, 0, stdout=output, stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run_modified)
    assert function(REPO_ROOT)["git_dirty"] is True
