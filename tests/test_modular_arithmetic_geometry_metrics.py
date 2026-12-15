"""Ring-vs-line metrics of pre-registration 04 (src/analysis/modular_arithmetic_geometry_metrics.py), on planted
geometries with known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import spearmanr

import src.analysis.modular_arithmetic_geometry_metrics as metrics
from src.analysis.circular_geometry_metrics import (
    centered_value_centroids,
    cyclic_distance_matrix,
    spearman_rsa,
    euclidean_distance_matrix,
)

VALUES = np.arange(13)


def planted(coordinates: np.ndarray, noise: float = 0.3, num_prompts: int = 24, dimension: int = 48, seed: int = 0):
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.normal(size=(dimension, coordinates.shape[1])))[0]
    return (coordinates @ basis.T)[:, None, :] + noise * rng.normal(size=(13, num_prompts, dimension))


def ring(step_size: int, radius: float = 3.0) -> np.ndarray:
    angle = 2 * math.pi * step_size * VALUES / 13
    return radius * np.stack([np.cos(angle), np.sin(angle)], axis=1)


LINE = ((VALUES - 6) / 2.0)[:, None]
HELIX_PERIOD_10 = np.stack([2 * np.cos(2 * math.pi * VALUES / 10), 2 * np.sin(2 * math.pi * VALUES / 10), (VALUES - 6) / 2.0], 1)


def test_fourier_step_distance_is_the_cycle_distance_of_k_times_n():
    assert np.array_equal(metrics.fourier_step_cyclic_distance_matrix(1), cyclic_distance_matrix(13))
    d5 = metrics.fourier_step_cyclic_distance_matrix(5)
    for i in range(13):
        for j in range(13):
            difference = (5 * (i - j)) % 13
            assert d5[i, j] == min(difference, 13 - difference)
    # k and 13 - k define the same ring
    assert np.array_equal(metrics.fourier_step_cyclic_distance_matrix(2), metrics.fourier_step_cyclic_distance_matrix(11))


def test_vectorised_rsa_matches_scipy_spearman():
    centroids = centered_value_centroids(planted(HELIX_PERIOD_10, noise=1.0))
    candidates = {**metrics.ring_candidate_distance_matrices(), "line": metrics.number_line_distance_matrix()}
    fast = metrics.rsa_against_candidates(centroids, candidates)
    for name, matrix in candidates.items():
        assert fast[name] == pytest.approx(spearman_rsa(euclidean_distance_matrix(centroids), matrix), abs=1e-10)


@pytest.mark.parametrize("step_size", [1, 3, 5])
def test_a_planted_ring_at_any_step_size_is_ring_present(step_size):
    record = metrics.ring_metrics(planted(ring(step_size)), rsa_permutations=300, bootstrap_resamples=200,
                                  probe_permutations=120)
    assert record["RING_PRESENT"]
    assert record["best_ring_step_size_rsa"] == step_size == record["best_ring_step_size_probe"]
    assert record["fourier_power_fraction_by_frequency"][str(step_size)] > 0.9
    assert record["engels_probe_mean_r_squared_by_step_size"][str(step_size)] > 0.9


@pytest.mark.parametrize("name,coordinates", [("line", LINE), ("helix10", HELIX_PERIOD_10)])
def test_a_line_or_period_10_helix_is_not_a_ring_although_it_passes_the_rsa_test(name, coordinates):
    record = metrics.ring_metrics(planted(coordinates), rsa_permutations=300, bootstrap_resamples=200, probe_permutations=120)
    assert record["R1_ring_rsa"]  # ring_k1 correlates with the line (Spearman 0.69 between the two RDMs)
    assert not record["R2_ring_beats_line"] and not record["RING_PRESENT"]
    assert record["rho_number_line"] > record["max_ring_rho"]
    assert record["wrap_closure_ratio"] > 3


def test_structureless_activations_fail_every_criterion():
    record = metrics.ring_metrics(planted(np.zeros((13, 1)), noise=1.0), rsa_permutations=300, bootstrap_resamples=200,
                                  probe_permutations=120)
    assert not (record["R1_ring_rsa"] or record["R2_ring_beats_line"] or record["RING_PRESENT"])
    assert not record["R3_circular_probe_below_45_degrees_descriptive"] and record["probe_permutation_p"] > 0.01


def test_ring_present_is_r1_and_r2_and_the_probe_is_descriptive_only():
    # Frozen rule (David, 2026-11-29): the C3 probe does not enter RING_PRESENT.
    ring_activations = planted(ring(1))
    with_probe = metrics.ring_metrics(ring_activations, rsa_permutations=300, bootstrap_resamples=200)
    without_probe = metrics.ring_metrics(ring_activations, rsa_permutations=300, bootstrap_resamples=200, circular_probe=False)
    assert with_probe["RING_PRESENT"] == without_probe["RING_PRESENT"] == (with_probe["R1_ring_rsa"] and with_probe["R2_ring_beats_line"])
    assert with_probe["probe_permutation_p"] is None  # no probe permutations by default
    assert "min_probe_error_degrees" not in without_probe
    helix = metrics.ring_metrics(planted(HELIX_PERIOD_10), rsa_permutations=300, bootstrap_resamples=200)
    assert helix["R3_circular_probe_below_45_degrees_descriptive"] and not helix["RING_PRESENT"]  # why R3 cannot decide


def test_all_step_size_engels_probe_equals_the_per_step_size_probe():
    activations = planted(ring(3), noise=0.5)
    together = metrics.engels_circle_probes_all_step_sizes(activations)
    for result in together:
        single = metrics.engels_circle_probe(activations, result.step_size)
        assert result.mean_r_squared == pytest.approx(single.mean_r_squared, abs=1e-9)
        assert result.leave_one_value_out_error_degrees == pytest.approx(single.leave_one_value_out_error_degrees, abs=1e-6)


def test_max_statistic_permutation_p_is_family_wise():
    rng = np.random.default_rng(1)
    p_values = [metrics.ring_rsa_with_max_statistic_permutation_test(rng.normal(size=(13, 20)), 200, seed=s).permutation_p_value
                for s in range(40)]
    assert np.mean(np.array(p_values) <= 0.05) <= 0.15  # ~5% false positives under the null (40 draws)


def test_real_fourier_basis_is_orthonormal_and_spectrum_sums_to_one():
    basis = metrics.real_fourier_basis(13)
    assert np.allclose(basis @ basis.T, np.eye(13), atol=1e-12)
    power = metrics.fourier_power_fraction_by_frequency(centered_value_centroids(planted(LINE)))
    assert sum(power.values()) == pytest.approx(1.0)
    assert 0.5 < power[1] < 0.75  # a ramp puts about 63% of its power at k = 1 for p = 13
    with pytest.raises(ValueError):
        metrics.real_fourier_basis(12)


def test_gini_coefficient_extremes():
    assert metrics.gini_coefficient([1, 1, 1, 1]) == pytest.approx(0.0)
    assert metrics.gini_coefficient([0, 0, 0, 1]) == pytest.approx(0.75)


def test_dirichlet_energy_and_wrap_closure_separate_ring_from_line():
    ring_centroids, line_centroids = ring(1), np.concatenate([LINE, np.zeros((13, 1))], axis=1)
    assert metrics.wrap_closure_ratio(ring_centroids) == pytest.approx(1.0)
    assert metrics.wrap_closure_ratio(line_centroids) == pytest.approx(12.0)
    ring_edges, line_edges = metrics.ring_graph_edges(1), metrics.number_line_graph_edges()
    assert len(ring_edges) == 13 and len(line_edges) == 12
    # on the ring the wrap edge is as short as the others; on the line it is 12 steps long
    assert metrics.dirichlet_energy(ring_centroids, ring_edges) == pytest.approx(metrics.dirichlet_energy(ring_centroids, line_edges))
    assert metrics.normalized_dirichlet_energy(line_centroids, ring_edges) > 3 * metrics.normalized_dirichlet_energy(line_centroids, line_edges)


def test_engels_patch_hook_moves_the_probe_reading_to_the_target_value():
    import torch

    activations = planted(ring(1), noise=0.05)
    subspace = metrics.engels_circle_probe_subspace(activations, step_size=1)
    residual = torch.tensor(activations[:, :2, :].reshape(26, 1, -1), dtype=torch.float32)  # [batch, position 0, d]
    patched = metrics.make_engels_circle_patch_hook(subspace, position=0, target_value=4)(residual.clone())
    pca, solution = subspace["pca_components"], subspace["probe_q"] @ subspace["probe_r"]
    reading = (patched[:, 0, :].numpy() - subspace["pca_mean"]) @ pca.T @ solution
    angle = np.degrees(np.arctan2(reading[:, 1], reading[:, 0])) % 360
    assert np.allclose(angle, 360 * 4 / 13, atol=5.0)


def test_cheap_metrics_agree_with_full_metrics_point_estimates():
    activations = planted(ring(2))
    cheap = metrics.cheap_ring_metrics(activations)
    full = metrics.ring_metrics(activations, rsa_permutations=0, bootstrap_resamples=0, probe_permutations=0)
    assert cheap["max_ring_rho"] == pytest.approx(full["max_ring_rho"])
    assert cheap["rho_ring_by_step_size"] == full["rho_ring_by_step_size"]
    assert spearmanr(list(cheap["rho_ring_by_step_size"].values()), list(full["rho_ring_by_step_size"].values())).statistic == pytest.approx(1.0)


def test_too_few_permutations_to_reach_alpha_is_refused():
    with pytest.raises(ValueError, match="cannot reach"):
        metrics.ring_metrics(planted(LINE), rsa_permutations=300, bootstrap_resamples=10, probe_permutations=60)
