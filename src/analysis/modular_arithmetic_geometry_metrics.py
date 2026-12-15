"""Ring-vs-line geometry of the number tokens 0..12 (pre-registration 04, DRAFT).

Array convention as in src/analysis/circular_geometry_metrics.py: `activations_by_value` is [13 values, n_prompts,
d_model]; centroids are [13, d_model] (mean over prompts, centred over values).

What is reused (and from where):
  * src/analysis/circular_geometry_metrics.py (ours): cyclic/linear distance matrices, centroids, Spearman RSA,
    Euclidean distances, and the pre-registration-01 C3 probe (LeaveOneValueOutCircularProbe), here evaluated at
    the angles 2*pi*k*n/13 of every Fourier step size k.
  * Engels et al. (MIT; third_party/MultiDimensionalFeatures at ff8c7eee8f13d78805f590ced6f3fc2227dd1daa):
    the circle probe of intervention/circle_probe_interventions.py (top-k PCA as in intervention/task.py:get_acts_pca,
    then least squares onto (cos, sin)(2*pi*k*a/p), per-dimension R^2, QR of the solution), adapted to any step size
    k and to a leave-one-value-out variant; and the subspace-patching formula of
    intervention/circle_finding_utils.py:patch_in_subspace_activations, as a hook factory. Those files run a model
    at import (and import a module that sets a hard-coded cache path), so the few lines are vendored here with the
    MIT notice below rather than imported.
  * Nanda et al. 2023 (official code: github.com/mechanistic-interpretability-grokking/progress-measures-paper at
    23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1, NO LICENSE, read only): the real Fourier basis (constant, then
    cos/sin of each frequency, each normalised) and the per-frequency norm / Gini-coefficient progress measures are
    REIMPLEMENTED here from the paper's description; no code was copied.
  * Park et al. 2025 (third_party/ICLR_ICLR at 612b500c50f07dd1c36890a6f651947394cf816a, NO LICENSE, read only):
    Dirichlet energy of class-mean representations over a graph (their utils.py get_adjacency_ring / compute_energy)
    is REIMPLEMENTED from the method description; no code was copied.

MIT notice for the vendored Engels et al. lines:
  Copyright (c) 2024 Joshua Engels, Isaac Liao, Eric Michaud, Wes Gurnee. Permission is hereby granted, free of
  charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to
  deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge,
  publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
  shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
  WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from src.analysis.circular_geometry_metrics import (
    LeaveOneValueOutCircularProbe,
    centered_value_centroids,
    cyclic_distance_matrix,
    euclidean_distance_matrix,
    linear_distance_matrix,
    upper_triangle_values,
)

MODULUS = 13
FOURIER_STEP_SIZES: tuple[int, ...] = tuple(range(1, MODULUS // 2 + 1))  # k and 13 - k give the same circle
PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7 = blocks.7.hook_resid_pre, as in pre-registration 01 Amendment 6
# Pre-registered thresholds (pre-registration 04 draft, section 4).
RING_RSA_ALPHA = 0.01
CIRCULAR_PROBE_MAX_ERROR_DEGREES = 45.0
CIRCULAR_PROBE_ALPHA = 0.01
ENGELS_PCA_COMPONENTS = 5  # the repo's default --intervention_pca_k for the learned probe


# --------------------------------------------------------------------------------------------- candidate geometries

def fourier_step_cyclic_distance_matrix(step_size: int, modulus: int = MODULUS) -> np.ndarray:
    """Distance on the 13-cycle between k*i mod 13 and k*j mod 13: the ring a Clock at frequency k would use."""
    positions = (step_size * np.arange(modulus)) % modulus
    return cyclic_distance_matrix(modulus)[np.ix_(positions, positions)]


def fourier_step_angles_radians(step_size: int, modulus: int = MODULUS) -> np.ndarray:
    return 2 * math.pi * ((step_size * np.arange(modulus)) % modulus) / modulus


def number_line_distance_matrix(num_values: int = MODULUS) -> np.ndarray:
    return linear_distance_matrix(num_values)


def period_cyclic_distance_matrix(period: int, num_values: int = MODULUS) -> np.ndarray:
    """Circular distance with period T on the integers (Kantamneni & Tegmark's helix periods T = 2, 5, 10, 100)."""
    difference = np.abs(np.arange(num_values)[:, None] - np.arange(num_values)[None, :]) % period
    return np.minimum(difference, period - difference).astype(float)


def log_number_line_distance_matrix(num_values: int = MODULUS) -> np.ndarray:
    logs = np.log1p(np.arange(num_values, dtype=float))
    return np.abs(logs[:, None] - logs[None, :])


def ring_candidate_distance_matrices(modulus: int = MODULUS) -> dict[str, np.ndarray]:
    return {f"ring_k{k}": fourier_step_cyclic_distance_matrix(k, modulus) for k in FOURIER_STEP_SIZES}


def descriptive_candidate_distance_matrices(num_values: int = MODULUS) -> dict[str, np.ndarray]:
    """Not part of any decision: the alternatives base GPT-2 is expected to resemble."""
    return {
        "log_number_line": log_number_line_distance_matrix(num_values),
        "period_10": period_cyclic_distance_matrix(10, num_values),
        "period_5": period_cyclic_distance_matrix(5, num_values),
        "period_2": period_cyclic_distance_matrix(2, num_values),
    }


# --------------------------------------------------------------------------------------------- RSA

def _rank_rows(values: np.ndarray) -> np.ndarray:
    return rankdata(values, axis=-1)  # average ranks for ties, as scipy.stats.spearmanr


def _pearson_rows_against(row_ranks: np.ndarray, reference_ranks: np.ndarray) -> np.ndarray:
    centered = row_ranks - row_ranks.mean(axis=-1, keepdims=True)
    reference = reference_ranks - reference_ranks.mean()
    return (centered @ reference) / (np.linalg.norm(centered, axis=-1) * np.linalg.norm(reference))


def rsa_against_candidates(centroids: np.ndarray, candidates: dict[str, np.ndarray]) -> dict[str, float]:
    """Spearman rho between the upper triangle of the centroid distance matrix and each candidate's."""
    distance_ranks = _rank_rows(upper_triangle_values(euclidean_distance_matrix(centroids)))
    names = list(candidates)
    target_ranks = _rank_rows(np.stack([upper_triangle_values(candidates[n]) for n in names]))
    return dict(zip(names, (float(r) for r in _pearson_rows_against(target_ranks, distance_ranks))))


@dataclass
class RingRsaResult:
    rho_by_step_size: dict[int, float]
    rho_number_line: float
    best_step_size: int
    max_ring_rho: float
    ring_minus_line: float
    permutation_p_value: float | None  # family-wise over k: null of max_k rho_k under label permutation
    num_permutations: int


def ring_rsa_with_max_statistic_permutation_test(centroids: np.ndarray, num_permutations: int = 1000,
                                                 seed: int = 0) -> RingRsaResult:
    """R1 / C1-for-rings. Statistic: max over k = 1..6 of rho(centroid distances, ring_k distances). Null: permute
    which value each centroid belongs to and recompute the max, so the p-value is family-wise over the six k.
    p = (1 + #{null >= observed}) / (1 + n). num_permutations = 0 skips the test."""
    rings = ring_candidate_distance_matrices()
    rho = rsa_against_candidates(centroids, {**rings, "number_line": number_line_distance_matrix()})
    rho_by_step_size = {k: rho[f"ring_k{k}"] for k in FOURIER_STEP_SIZES}
    best = max(FOURIER_STEP_SIZES, key=lambda k: (rho_by_step_size[k], -k))
    observed = rho_by_step_size[best]
    p_value = None
    if num_permutations > 0:
        distance_ranks = _rank_rows(upper_triangle_values(euclidean_distance_matrix(centroids)))
        stack = np.stack([rings[f"ring_k{k}"] for k in FOURIER_STEP_SIZES])
        rows, cols = np.triu_indices(centroids.shape[0], k=1)
        rng = np.random.default_rng(seed)
        null = np.empty(num_permutations)
        for index in range(num_permutations):
            permutation = rng.permutation(centroids.shape[0])
            permuted = stack[:, permutation[rows], permutation[cols]]
            null[index] = _pearson_rows_against(_rank_rows(permuted), distance_ranks).max()
        p_value = float((1 + np.sum(null >= observed - 1e-12)) / (1 + num_permutations))
    return RingRsaResult(rho_by_step_size, rho["number_line"], best, observed, observed - rho["number_line"],
                         p_value, num_permutations)


@dataclass
class RingMinusLineBootstrapResult:
    observed: float
    ci_low: float
    ci_high: float
    num_bootstrap: int


def ring_minus_line_bootstrap(activations_by_value: np.ndarray, num_bootstrap: int = 1000,
                              seed: int = 0) -> RingMinusLineBootstrapResult:
    """R2 / C2-for-rings: max_k rho_k - rho_line, prompts resampled with replacement (paired across values), with the
    max over k taken inside every resample (so choosing k is part of the statistic). 95% percentile interval."""
    candidates = {**ring_candidate_distance_matrices(), "number_line": number_line_distance_matrix()}

    def statistic(prompt_indices: np.ndarray) -> float:
        rho = rsa_against_candidates(centered_value_centroids(activations_by_value[:, prompt_indices, :]), candidates)
        return max(rho[f"ring_k{k}"] for k in FOURIER_STEP_SIZES) - rho["number_line"]

    num_prompts = activations_by_value.shape[1]
    observed = statistic(np.arange(num_prompts))
    rng = np.random.default_rng(seed)
    resampled = np.array([statistic(rng.integers(0, num_prompts, num_prompts)) for _ in range(num_bootstrap)])
    low, high = np.percentile(resampled, [2.5, 97.5])
    return RingMinusLineBootstrapResult(float(observed), float(low), float(high), num_bootstrap)


# --------------------------------------------------------------------------------------------- C3 circular probe per k

@dataclass
class RingCircularProbeResult:
    error_degrees_by_step_size: dict[int, float]
    best_step_size: int
    min_error_degrees: float
    permutation_p_value: float | None  # family-wise over k: null of min_k error under label permutation
    num_permutations: int


def ring_circular_probe(activations_by_value: np.ndarray, num_permutations: int = 200, seed: int = 0,
                        probe: LeaveOneValueOutCircularProbe | None = None) -> RingCircularProbeResult:
    """R3 / C3-for-rings: pre-registration 01's leave-one-value-out ridge probe (alpha by inner CV), predicting
    (cos, sin)(2*pi*k*n/13) for every k. Statistic: min over k of the mean absolute angular error on held-out values.
    Null: the same min after permuting which value each prompt group belongs to (family-wise over k)."""
    probe = probe or LeaveOneValueOutCircularProbe(activations_by_value)
    angles = {k: fourier_step_angles_radians(k) for k in FOURIER_STEP_SIZES}
    errors = {k: probe._evaluate(angles[k])[0] for k in FOURIER_STEP_SIZES}
    best = min(FOURIER_STEP_SIZES, key=lambda k: (errors[k], k))
    p_value = None
    if num_permutations > 0:
        rng = np.random.default_rng(seed)
        null = np.empty(num_permutations)
        for index in range(num_permutations):
            permutation = rng.permutation(MODULUS)
            null[index] = min(probe._evaluate(angles[k][permutation])[0] for k in FOURIER_STEP_SIZES)
        p_value = float((1 + np.sum(null <= errors[best] + 1e-12)) / (1 + num_permutations))
    return RingCircularProbeResult(errors, best, errors[best], p_value, num_permutations)


# --------------------------------------------------------------------------------------------- Engels et al. probe

@dataclass
class EngelsCircleProbeResult:
    step_size: int
    r_squared_cos: float
    r_squared_sin: float
    mean_r_squared: float
    leave_one_value_out_error_degrees: float
    pca_explained_variance: float


def _pca_fit(features: np.ndarray, num_components: int) -> tuple[np.ndarray, np.ndarray, float]:
    """sklearn-equivalent PCA (as Engels' get_acts_pca): mean, components [k, d], explained variance fraction."""
    mean = features.mean(axis=0)
    _, singular_values, vt = np.linalg.svd(features - mean, full_matrices=False)
    variance = singular_values ** 2
    return mean, vt[:num_components], float(variance[:num_components].sum() / variance.sum())


def engels_circle_probe(activations_by_value: np.ndarray, step_size: int, pca_components: int = ENGELS_PCA_COMPONENTS,
                        modulus: int = MODULUS) -> EngelsCircleProbeResult:
    """Engels et al.'s circle probe, adapted: top-`pca_components` PCA of every prompt's activation, then least
    squares (no intercept, as in circle_probe_interventions.py) onto (cos, sin)(w*a) with w = 2*pi*k/p; in-sample
    R^2 per dimension. Added here: a leave-one-value-out version (PCA and least squares fit on the other 12 values;
    mean absolute angular error on the held-out value's prompts)."""
    num_values, num_prompts, _ = activations_by_value.shape
    features = activations_by_value.reshape(num_values * num_prompts, -1).astype(np.float64)
    values = np.repeat(np.arange(num_values), num_prompts)
    w = 2 * math.pi * step_size / modulus
    targets = np.stack([np.cos(w * values), np.sin(w * values)], axis=1)

    mean, components, explained = _pca_fit(features, pca_components)
    projected = (features - mean) @ components.T
    solution = np.linalg.lstsq(projected, targets, rcond=None)[0]
    predictions = projected @ solution
    r_squared = [1 - np.mean((targets[:, d] - predictions[:, d]) ** 2) / np.mean((targets[:, d] - targets[:, d].mean()) ** 2)
                 for d in range(2)]

    errors = []
    for held_out in range(num_values):
        train = values != held_out
        fold_mean, fold_components, _ = _pca_fit(features[train], pca_components)
        fold_solution = np.linalg.lstsq((features[train] - fold_mean) @ fold_components.T, targets[train], rcond=None)[0]
        predicted = (features[~train] - fold_mean) @ fold_components.T @ fold_solution
        angle_error = np.degrees(np.arctan2(predicted[:, 1], predicted[:, 0]) - w * held_out)
        errors.append(np.abs((angle_error + 180.0) % 360.0 - 180.0))
    return EngelsCircleProbeResult(step_size, float(r_squared[0]), float(r_squared[1]), float(np.mean(r_squared)),
                                   float(np.mean(np.concatenate(errors))), explained)


def engels_circle_probes_all_step_sizes(activations_by_value: np.ndarray, pca_components: int = ENGELS_PCA_COMPONENTS,
                                        modulus: int = MODULUS) -> list[EngelsCircleProbeResult]:
    """engels_circle_probe for every k = 1..6 at once: the PCA (whole set, and per leave-one-value-out fold) does not
    depend on k, so it is fitted once and the least squares is solved for all 12 target columns together (14 SVDs
    instead of 84). Identical results to calling engels_circle_probe per k (unit-tested)."""
    num_values, num_prompts, _ = activations_by_value.shape
    features = activations_by_value.reshape(num_values * num_prompts, -1).astype(np.float64)
    values = np.repeat(np.arange(num_values), num_prompts)
    frequencies = np.array([2 * math.pi * k / modulus for k in FOURIER_STEP_SIZES])
    phase = values[:, None] * frequencies[None, :]
    targets = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)  # [n, 6 cos | 6 sin]
    mean, components, explained = _pca_fit(features, pca_components)
    projected = (features - mean) @ components.T
    predictions = projected @ np.linalg.lstsq(projected, targets, rcond=None)[0]
    r_squared = 1 - ((targets - predictions) ** 2).mean(axis=0) / ((targets - targets.mean(axis=0)) ** 2).mean(axis=0)
    errors = [[] for _ in FOURIER_STEP_SIZES]
    count = len(FOURIER_STEP_SIZES)
    for held_out in range(num_values):
        train = values != held_out
        fold_mean, fold_components, _ = _pca_fit(features[train], pca_components)
        solution = np.linalg.lstsq((features[train] - fold_mean) @ fold_components.T, targets[train], rcond=None)[0]
        predicted = (features[~train] - fold_mean) @ fold_components.T @ solution
        for index, w in enumerate(frequencies):
            angle_error = np.degrees(np.arctan2(predicted[:, count + index], predicted[:, index]) - w * held_out)
            errors[index].append(np.abs((angle_error + 180.0) % 360.0 - 180.0))
    return [EngelsCircleProbeResult(k, float(r_squared[i]), float(r_squared[count + i]),
                                    float((r_squared[i] + r_squared[count + i]) / 2), float(np.mean(np.concatenate(errors[i]))),
                                    explained) for i, k in enumerate(FOURIER_STEP_SIZES)]


def engels_circle_probe_subspace(activations_by_value: np.ndarray, step_size: int,
                                 pca_components: int = ENGELS_PCA_COMPONENTS) -> dict[str, np.ndarray]:
    """The quantities Engels' intervention code keeps per layer: the PCA mean and components, the probe's QR factors
    (probe_q, probe_r = qr(least-squares solution)) and the target embedding of each value in probe space."""
    num_values, num_prompts, _ = activations_by_value.shape
    features = activations_by_value.reshape(num_values * num_prompts, -1).astype(np.float64)
    values = np.repeat(np.arange(num_values), num_prompts)
    w = 2 * math.pi * step_size / num_values
    targets = np.stack([np.cos(w * values), np.sin(w * values)], axis=1)
    mean, components, _ = _pca_fit(features, pca_components)
    solution = np.linalg.lstsq((features - mean) @ components.T, targets, rcond=None)[0]
    probe_q, probe_r = np.linalg.qr(solution)
    target_to_embedding = np.stack([np.cos(w * np.arange(num_values)), np.sin(w * np.arange(num_values))], axis=1)
    return {"pca_mean": mean, "pca_components": components, "probe_q": probe_q, "probe_r": probe_r,
            "target_to_embedding": target_to_embedding, "average_activation": features.mean(axis=0)}


def make_engels_circle_patch_hook(subspace: dict[str, np.ndarray], position: int, target_value: int):
    """TransformerLens hook that writes `target_value`'s point on the probe circle into the residual stream at
    `position`, following circle_finding_utils.patch_in_subspace_activations (Engels et al.): the position's
    activation becomes average + (target embedding in probe space) Q^T P^T - average P Q Q^T P^T, where P are the PCA
    components and Q the probe's orthonormal basis. Stub for a later causal test (not run in pre-registration 04)."""
    import torch

    pca = torch.tensor(subspace["pca_components"].T, dtype=torch.float32)  # [d, k]
    probe_q = torch.tensor(subspace["probe_q"], dtype=torch.float32)  # [k, 2]
    probe_r = torch.tensor(subspace["probe_r"], dtype=torch.float32)
    average = torch.tensor(subspace["average_activation"], dtype=torch.float32)
    target_in_q_space = torch.tensor(subspace["target_to_embedding"], dtype=torch.float32) @ torch.linalg.inv(probe_r)

    def hook(residual, hook=None):  # noqa: ARG001 - TransformerLens passes the HookPoint as `hook`
        local_pca, local_q = pca.to(residual.device), probe_q.to(residual.device)
        local_average = average.to(residual.device)
        to_add = target_in_q_space[target_value].to(residual.device) @ local_q.T @ local_pca.T
        to_subtract = local_average @ local_pca @ local_q @ local_q.T @ local_pca.T
        residual[:, position, :] = local_average + to_add - to_subtract
        return residual

    return hook


# --------------------------------------------------------------------------------------------- Fourier spectrum (Nanda)

def real_fourier_basis(modulus: int = MODULUS) -> np.ndarray:
    """[p, p] orthonormal rows: constant, then cos(2*pi*k*n/p), sin(2*pi*k*n/p) for k = 1..p//2 (p odd)."""
    if modulus % 2 == 0:
        raise ValueError("odd modulus expected (an even one needs the extra cos(pi n) row)")
    n = np.arange(modulus)
    rows = [np.ones(modulus) / math.sqrt(modulus)]
    for k in range(1, modulus // 2 + 1):
        for function in (np.cos, np.sin):
            row = function(2 * math.pi * k * n / modulus)
            rows.append(row / np.linalg.norm(row))
    return np.stack(rows)


def fourier_power_fraction_by_frequency(centroids: np.ndarray) -> dict[int, float]:
    """Share of the (centred) centroids' variance at each frequency k: ||F_cos,k||^2 + ||F_sin,k||^2 over the total,
    F = basis @ centroids. A line puts ~63% at k = 1 for p = 13; a perfect frequency-k ring puts 100% at k."""
    basis = real_fourier_basis(centroids.shape[0])
    coefficients = basis @ (centroids - centroids.mean(axis=0, keepdims=True))
    power = (coefficients ** 2).sum(axis=1)
    by_frequency = {k: float(power[2 * k - 1] + power[2 * k]) for k in FOURIER_STEP_SIZES}
    total = sum(by_frequency.values())
    return {k: value / total for k, value in by_frequency.items()}


def gini_coefficient(values) -> float:
    """Gini coefficient of non-negative values (0 = equal, -> 1 = concentrated), Nanda et al.'s sparsity measure."""
    sorted_values = np.sort(np.asarray(values, dtype=float))
    n = len(sorted_values)
    if sorted_values.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ sorted_values / (n * sorted_values.sum()))


# --------------------------------------------------------------------------------------------- Dirichlet energy (Park)

def ring_graph_edges(step_size: int = 1, modulus: int = MODULUS) -> np.ndarray:
    """Undirected edges n -- (n + k) mod p of the frequency-k ring (13 edges)."""
    n = np.arange(modulus)
    return np.stack([n, (n + step_size) % modulus], axis=1)


def number_line_graph_edges(num_values: int = MODULUS) -> np.ndarray:
    """Path 0 -- 1 -- ... -- 12 (12 edges): the ring without its wrap-around edge."""
    n = np.arange(num_values - 1)
    return np.stack([n, n + 1], axis=1)


def dirichlet_energy(centroids: np.ndarray, edges: np.ndarray) -> float:
    """Mean squared distance between the representations joined by an edge (Park et al.'s energy)."""
    return float(np.mean(np.sum((centroids[edges[:, 0]] - centroids[edges[:, 1]]) ** 2, axis=1)))


def normalized_dirichlet_energy(centroids: np.ndarray, edges: np.ndarray) -> float:
    """Energy over the graph's edges divided by the mean squared distance over ALL pairs (scale-free; < 1 means graph
    neighbours are closer than average pairs)."""
    distances_squared = euclidean_distance_matrix(centroids) ** 2
    return dirichlet_energy(centroids, edges) / float(upper_triangle_values(distances_squared).mean())


def wrap_closure_ratio(centroids: np.ndarray) -> float:
    """||c_12 - c_0|| / mean ||c_{n+1} - c_n||: about 1 on a ring, about 12 on an evenly spaced line."""
    steps = np.linalg.norm(np.diff(centroids, axis=0), axis=1)
    return float(np.linalg.norm(centroids[-1] - centroids[0]) / steps.mean())


# --------------------------------------------------------------------------------------------- one checkpoint, one site

CIRCULAR_PROBE_FIELDS = ("probe_error_degrees_by_step_size", "best_ring_step_size_probe", "min_probe_error_degrees",
                         "probe_permutation_p", "R3_circular_probe_below_45_degrees_descriptive")


def circular_probe_fields(activations_by_value: np.ndarray, probe_permutations: int = 0, seed: int = 0) -> dict:
    """The descriptive R3 / C3 probe record fields (CIRCULAR_PROBE_FIELDS), shared by ring_metrics and the local probe
    step of pre-registration 04 Amendment 1, so both produce identical keys and values."""
    circular = ring_circular_probe(activations_by_value, probe_permutations, seed)
    return {"probe_error_degrees_by_step_size": {str(k): v for k, v in circular.error_degrees_by_step_size.items()},
            "best_ring_step_size_probe": circular.best_step_size, "min_probe_error_degrees": circular.min_error_degrees,
            "probe_permutation_p": circular.permutation_p_value,
            "R3_circular_probe_below_45_degrees_descriptive": bool(circular.min_error_degrees < CIRCULAR_PROBE_MAX_ERROR_DEGREES)}


def ring_metrics(activations_by_value: np.ndarray, *, rsa_permutations: int = 1000, bootstrap_resamples: int = 1000,
                 circular_probe: bool = True, probe_permutations: int = 0, seed: int = 0,
                 include_descriptive: bool = True) -> dict:
    """The pre-registered ring statistics for one [13, n_prompts, d] array, plus descriptive ones.

    RING_PRESENT = R1 (max-k RSA, family-wise label-permutation p <= 0.01) and R2 (ring-minus-line 95% prompt-bootstrap
    lower bound > 0). Pre-registration 04 as frozen (David, 2026-11-29): the C3 circular probe ("R3") is DESCRIPTIVE
    only, because it already passes its 45-degree bar on base GPT-2. It is computed when `circular_probe` is true (the
    error per k, and the < 45 deg flag); `probe_permutations` > 0 adds a descriptive family-wise p-value.
    """
    for name, count, alpha in (("rsa_permutations", rsa_permutations, RING_RSA_ALPHA),
                               ("probe_permutations", probe_permutations, CIRCULAR_PROBE_ALPHA)):
        if 0 < count and 1.0 / (1 + count) > alpha:
            raise ValueError(f"{name}={count} cannot reach p <= {alpha} (smallest p is 1/{1 + count})")
    centroids = centered_value_centroids(activations_by_value)
    rsa = ring_rsa_with_max_statistic_permutation_test(centroids, rsa_permutations, seed)
    record = {
        "rho_ring_by_step_size": {str(k): v for k, v in rsa.rho_by_step_size.items()},
        "rho_number_line": rsa.rho_number_line, "best_ring_step_size_rsa": rsa.best_step_size,
        "max_ring_rho": rsa.max_ring_rho, "ring_minus_line": rsa.ring_minus_line,
        "ring_rsa_permutation_p": rsa.permutation_p_value,
    }
    r1 = rsa.permutation_p_value is not None and rsa.permutation_p_value <= RING_RSA_ALPHA
    r2 = False
    if bootstrap_resamples > 0:
        bootstrap = ring_minus_line_bootstrap(activations_by_value, bootstrap_resamples, seed)
        record.update(ring_minus_line_ci_low=bootstrap.ci_low, ring_minus_line_ci_high=bootstrap.ci_high)
        r2 = bootstrap.ci_low > 0
    record.update(R1_ring_rsa=bool(r1), R2_ring_beats_line=bool(r2), RING_PRESENT=bool(r1 and r2))
    if circular_probe:
        record.update(circular_probe_fields(activations_by_value, probe_permutations, seed))
    if include_descriptive:
        record["rho_descriptive"] = rsa_against_candidates(centroids, descriptive_candidate_distance_matrices())
        power = fourier_power_fraction_by_frequency(centroids)
        record["fourier_power_fraction_by_frequency"] = {str(k): v for k, v in power.items()}
        record["fourier_power_gini"] = gini_coefficient(list(power.values()))
        record["normalized_dirichlet_energy_ring_by_step_size"] = {
            str(k): normalized_dirichlet_energy(centroids, ring_graph_edges(k)) for k in FOURIER_STEP_SIZES}
        record["normalized_dirichlet_energy_number_line"] = normalized_dirichlet_energy(centroids, number_line_graph_edges())
        record["wrap_closure_ratio"] = wrap_closure_ratio(centroids)
        engels = engels_circle_probes_all_step_sizes(activations_by_value)
        record["engels_probe_mean_r_squared_by_step_size"] = {str(e.step_size): e.mean_r_squared for e in engels}
        record["engels_probe_lovo_error_degrees_by_step_size"] = {
            str(e.step_size): e.leave_one_value_out_error_degrees for e in engels}
    return record


def cheap_ring_metrics(activations_by_value: np.ndarray) -> dict:
    """Point estimates only (no permutations, no bootstrap): for every site at every checkpoint."""
    centroids = centered_value_centroids(activations_by_value)
    rsa = ring_rsa_with_max_statistic_permutation_test(centroids, 0)
    power = fourier_power_fraction_by_frequency(centroids)
    return {"rho_ring_by_step_size": {str(k): v for k, v in rsa.rho_by_step_size.items()},
            "rho_number_line": rsa.rho_number_line, "max_ring_rho": rsa.max_ring_rho,
            "ring_minus_line": rsa.ring_minus_line, "best_ring_step_size_rsa": rsa.best_step_size,
            "fourier_power_fraction_by_frequency": {str(k): v for k, v in power.items()},
            "wrap_closure_ratio": wrap_closure_ratio(centroids),
            "normalized_dirichlet_energy_ring_k1": normalized_dirichlet_energy(centroids, ring_graph_edges(1)),
            "normalized_dirichlet_energy_number_line": normalized_dirichlet_energy(centroids, number_line_graph_edges())}
