"""Does a featurizer (BatchTopK SAE or Vanilla BSF) capture a concept manifold, and does it preserve its geometry?

Pre-registration 03 (docs/preregistration/03_sae_vs_bsf_concept_manifolds.md), section 4. Everything here takes
a trained featurizer from src/featurizers/ (common interface: ``encode``, ``decode``, ``unit_decoder_atoms``,
``num_units``, ``unit_size``) plus its ``ActivationNormalizer``.

Terminology: a *unit* is an SAE latent (1 dimension) or a BSF block (``unit_size`` dimensions). Codes have
shape [n, num_units, unit_size].

1. Reconstruction (``src.featurizers.training.evaluate_reconstruction``): held-out FVU and dead fraction.
2. Manifold capture (Bhalla et al. 2026, goodfire-ai/sae-manifold @ f2632dd, ``subspace_capture.py``):
   - *geometric*: greedy subspace pursuit over decoder directions on the centred manifold points. For the SAE
     this IS Bhalla's ``find_support_greedy`` (imported). For the BSF the candidates are whole blocks: at each
     step add the block whose span captures the most remaining variance (``_block_support_greedy``, the same
     algorithm with a block's span in place of one atom; with unit_size 1 it reproduces Bhalla's selections and
     curve, which a test checks).
   - *statistical*: greedy over the units' actual mean-code contributions (Bhalla's
     ``find_support_greedy_codes``, imported, for the SAE; its block version for the BSF).
   - readouts: units and dimensions needed to reach ``variance_threshold`` (0.9) of the points' variance; the
     PCA optimum (dimensions) and a random overcomplete dictionary of the same shape as baselines.
   Manifold points are concept-value centroids (months/days: mean over the 24 Step-0 templates at the concept
   token) or board node representations (mean over occurrences). Mean codes are averaged over the same
   occurrences, so contributions are exact (decoding is linear in the codes).
3. Geometry preservation: the pre-registered geometry tests rerun on featurizer RECONSTRUCTIONS restricted to
   the capturing support (units outside it zeroed; Engels et al.'s cluster reconstruction), next to raw:
   circle criteria C1-C3 (pre-registration 01 A.4) for months/days; RSA model selection (pre-registration 02
   section 4.1) for board nodes. Reconstructions are mapped back to raw units before testing.
4. Block-circle-plane alignment: principal angles between the span of the top capturing block (or the top
   3 SAE atoms, the dimension-matched comparison; the top 2 atoms too), for the statistical and the geometric
   support, and (a) the circle-probe plane (column span of
   the ridge map to (cos, sin), ridge alpha by the Amendment 1f rule), (b) the circle encoding plane (least-
   squares fit of the centred centroids on (cos, sin)).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import subspace_angles

from src.analysis.board_representation_geometry import rsa_selection_statistics, seam_pair_statistics
from src.analysis.circular_geometry_metrics import (
    DEFAULT_RIDGE_ALPHAS,
    LeaveOneValueOutCircularProbe,
    bootstrap_cyclic_minus_linear_rsa,
    centered_value_centroids,
    cyclic_distance_matrix,
    euclidean_distance_matrix,
    fit_circular_probe_on_all_values,
    linear_distance_matrix,
    rsa_with_label_permutation_test,
    spearman_rsa,
    value_angles_radians,
)
from src.featurizers.third_party_imports import load_bhalla_subspace_capture

DEFAULT_VARIANCE_THRESHOLD = 0.9
DEFAULT_MAX_UNITS = 64
SEAM_PARTNER = {"cylinder": "mobius", "mobius": "cylinder", "torus": "klein_bottle", "klein_bottle": "torus"}


# --------------------------------------------------------------------------- codes and reconstructions

def _device_of(module) -> torch.device:
    return next(module.parameters()).device


@torch.no_grad()
def encode_to_unit_codes(featurizer, normalizer, activations_raw, batch_size: int = 4096) -> np.ndarray:
    """Dense inference codes [n, num_units, unit_size] (use for small n, e.g. 288 template prompts)."""
    device = _device_of(featurizer)
    values = torch.as_tensor(np.asarray(activations_raw), dtype=torch.float32)
    chunks = []
    for start in range(0, values.shape[0], batch_size):
        chunks.append(featurizer.encode(normalizer.normalize(values[start : start + batch_size].to(device))).cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def grouped_mean_raw_and_codes(
    featurizer, normalizer, activations_raw, group_index: np.ndarray, num_groups: int, batch_size: int = 8192
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean raw activation [G, d], mean code [G, units, unit_size], counts [G]) per group, without storing codes."""
    device = _device_of(featurizer)
    values = torch.as_tensor(np.asarray(activations_raw), dtype=torch.float32)
    groups = torch.as_tensor(np.asarray(group_index), dtype=torch.long)
    raw_sums = torch.zeros((num_groups, values.shape[1]), dtype=torch.float64)
    code_sums = torch.zeros((num_groups, featurizer.num_units, featurizer.unit_size), dtype=torch.float64)
    for start in range(0, values.shape[0], batch_size):
        batch = values[start : start + batch_size]
        batch_groups = groups[start : start + batch_size]
        codes = featurizer.encode(normalizer.normalize(batch.to(device))).cpu().double()
        raw_sums.index_add_(0, batch_groups, batch.double())
        code_sums.index_add_(0, batch_groups, codes)
    counts = torch.bincount(groups, minlength=num_groups).double()
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_raw = (raw_sums / counts[:, None]).numpy()
        mean_codes = (code_sums / counts[:, None, None]).numpy()
    return mean_raw, mean_codes, counts.numpy().astype(np.int64)


@torch.no_grad()
def reconstruct_from_unit_codes(featurizer, normalizer, codes: np.ndarray, unit_subset=None) -> np.ndarray:
    """Raw-space reconstruction mu + scale * (bias + sum over units in ``unit_subset`` of code_u . atoms_u).

    ``unit_subset=None`` = every unit (the full reconstruction). Linear in the codes, so mean codes give the
    mean of the per-sample reconstructions exactly.
    """
    atoms = featurizer.unit_decoder_atoms().detach().cpu().double().numpy()  # [U, s, d]
    bias = featurizer.decoder_bias().detach().cpu().double().numpy()
    codes = np.asarray(codes, dtype=np.float64)
    if unit_subset is not None:
        subset = np.asarray(sorted(set(int(u) for u in unit_subset)), dtype=np.int64)
        codes, atoms = codes[:, subset], atoms[subset]
    normalised = np.einsum("nus,usd->nd", codes, atoms) + bias
    return normalised * normalizer.scale + normalizer.mean.astype(np.float64)


def normalized_points(normalizer, points_raw: np.ndarray) -> np.ndarray:
    return (np.asarray(points_raw, dtype=np.float64) - normalizer.mean.astype(np.float64)) / normalizer.scale


# --------------------------------------------------------------------------- manifold capture (Bhalla et al.)

@dataclass
class UnitSupport:
    """Greedy support of a manifold: ``selected_units`` in order, cumulative variance explained after each."""

    method: str  # geometric | statistical
    unit_size: int
    selected_units: list[int]
    variance_curve: list[float]
    variance_threshold: float
    units_to_threshold: int | None  # None: not reached within max_units
    elbow_units: int
    implementation: str  # which function produced it

    @property
    def dimensions_to_threshold(self) -> int | None:
        return None if self.units_to_threshold is None else self.units_to_threshold * self.unit_size

    @property
    def support_at_threshold(self) -> list[int]:
        """The units up to the threshold crossing (all selected units if it was never crossed)."""
        count = self.units_to_threshold if self.units_to_threshold is not None else len(self.selected_units)
        return self.selected_units[:count]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["dimensions_to_threshold"] = self.dimensions_to_threshold
        return payload


def _units_to_threshold(curve, threshold: float) -> int | None:
    crossings = np.flatnonzero(np.asarray(curve) >= threshold - 1e-12)
    return int(crossings[0]) + 1 if crossings.size else None


def _elbow(curve) -> int:
    module = load_bhalla_subspace_capture()
    return int(module._detect_elbow(np.asarray(curve), min_k=1) + 1) if len(curve) > 2 else len(curve)


def _block_support_greedy(points: np.ndarray, atoms: np.ndarray, max_units: int) -> tuple[list[int], list[float]]:
    """Block version of Bhalla's ``find_support_greedy`` (subspace_capture.py @ f2632dd).

    Same steps: centre the points; at each step score every candidate by the squared norm of the residual's
    projection onto the candidate (here: onto the block's span, via an orthonormal basis; for a 1-d block this
    equals Bhalla's (r . d)^2 / ||d||^2); add the best; recompute the residual against the span of ALL selected
    atoms (SVD basis, singular values > 1e-8, as Bhalla). Runs until max_units (no early stop), so the full
    curve is available; the threshold crossing is read off afterwards.
    """
    X = np.asarray(points, dtype=np.float64)
    X = X - X.mean(axis=0)
    total = float((X ** 2).sum())
    num_units, unit_size, dimension = atoms.shape
    if total < 1e-20:
        return [], []
    _, singular_values, right = np.linalg.svd(atoms.astype(np.float64), full_matrices=False)  # [U, s], [U, s, d]
    valid = singular_values > 1e-8
    bases = right * valid[..., None]
    alive = valid.any(axis=1)
    flat_bases = bases.reshape(num_units * unit_size, dimension)
    selected: list[int] = []
    curve: list[float] = []
    residual = X.copy()
    for _ in range(min(max_units, num_units)):
        projections = residual @ flat_bases.T  # [n, U * s]
        scores = (projections ** 2).sum(axis=0).reshape(num_units, unit_size).sum(axis=1)
        scores[~alive] = -np.inf
        scores[selected] = -np.inf
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]) or scores[best] <= 0:
            break
        selected.append(best)
        stacked = atoms[selected].reshape(-1, dimension).astype(np.float64)
        _, s, vt = np.linalg.svd(stacked, full_matrices=False)
        basis = vt[s > 1e-8]
        residual = X - (X @ basis.T) @ basis
        curve.append(float(1.0 - (residual ** 2).sum() / total))
    return selected, curve


def greedy_unit_support(
    points_normalized: np.ndarray,
    unit_atoms: np.ndarray,
    max_units: int = DEFAULT_MAX_UNITS,
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD,
    force_block_implementation: bool = False,
) -> UnitSupport:
    """Geometric capture: Bhalla's find_support_greedy for 1-d units (SAE), its block version for BSF blocks."""
    atoms = np.asarray(unit_atoms, dtype=np.float32)
    unit_size = atoms.shape[1]
    if unit_size == 1 and not force_block_implementation:
        module = load_bhalla_subspace_capture()
        selected, curve, _ = module.find_support_greedy(
            np.asarray(points_normalized, dtype=np.float32), atoms[:, 0, :], max_k=max_units, var_threshold=1.0 + 1e-6
        )
        selected, curve = [int(u) for u in selected], [float(v) for v in curve]
        implementation = "sae_manifold.subspace_capture.find_support_greedy"
    else:
        selected, curve = _block_support_greedy(points_normalized, atoms, max_units)
        implementation = "block version of find_support_greedy (featurizer_manifold_metrics._block_support_greedy)"
    return UnitSupport("geometric", unit_size, selected, curve, variance_threshold,
                       _units_to_threshold(curve, variance_threshold), _elbow(curve), implementation)


def _block_support_greedy_codes(points: np.ndarray, mean_codes: np.ndarray, atoms: np.ndarray, max_units: int):
    """Block version of Bhalla's ``find_support_greedy_codes`` (subspace_capture.py @ f2632dd).

    A unit's centred contribution is (z_u - <z_u>) D_u (n x d). Score = 2 <residual, C_u> - ||C_u||^2 (the drop
    in residual sum of squares when C_u is subtracted), as Bhalla. Candidates: units with any nonzero mean code.
    """
    X = np.asarray(points, dtype=np.float64)
    X = X - X.mean(axis=0)
    total = float((X ** 2).sum())
    if total < 1e-20:
        return [], []
    Z = np.asarray(mean_codes, dtype=np.float64)
    candidates = np.flatnonzero(np.abs(Z).sum(axis=(0, 2)) > 0)
    if candidates.size == 0:
        return [], []
    Z_c = Z[:, candidates] - Z[:, candidates].mean(axis=0, keepdims=True)
    contributions = np.einsum("ncs,csd->cnd", Z_c, atoms[candidates].astype(np.float64))  # [C, n, d]
    contribution_ss = (contributions ** 2).sum(axis=(1, 2))
    alive = np.ones(candidates.size, dtype=bool)
    selected_local: list[int] = []
    curve: list[float] = []
    residual = X.copy()
    for _ in range(min(max_units, candidates.size)):
        cross = np.einsum("nd,cnd->c", residual, contributions)
        scores = 2 * cross - contribution_ss
        scores[~alive] = -np.inf
        best = int(np.argmax(scores))
        if scores[best] <= 0:
            break
        selected_local.append(best)
        alive[best] = False
        residual = X - contributions[selected_local].sum(axis=0)
        curve.append(float(1.0 - (residual ** 2).sum() / total))
    return [int(candidates[i]) for i in selected_local], curve


def greedy_unit_support_from_codes(
    points_normalized: np.ndarray,
    mean_codes: np.ndarray,
    unit_atoms: np.ndarray,
    max_units: int = DEFAULT_MAX_UNITS,
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD,
) -> UnitSupport:
    """Statistical capture: Bhalla's find_support_greedy_codes for the SAE, its block version for the BSF."""
    atoms = np.asarray(unit_atoms, dtype=np.float32)
    unit_size = atoms.shape[1]
    if unit_size == 1:
        module = load_bhalla_subspace_capture()
        # Bhalla's function reads the decoder through saes.get_decoder(sae) = sae.decoder.weight ([d_sae, d_in] here)
        adapter = SimpleNamespace(decoder=SimpleNamespace(weight=torch.from_numpy(atoms[:, 0, :].copy())), d_sae=atoms.shape[0])
        selected, curve, _ = module.find_support_greedy_codes(
            np.asarray(points_normalized, dtype=np.float32), adapter, np.asarray(mean_codes, dtype=np.float32)[:, :, 0],
            max_k=max_units, var_threshold=1.0 + 1e-6,
        )
        selected, curve = [int(u) for u in selected], [float(v) for v in curve]
        implementation = "sae_manifold.subspace_capture.find_support_greedy_codes"
    else:
        selected, curve = _block_support_greedy_codes(points_normalized, mean_codes, atoms, max_units)
        implementation = "block version of find_support_greedy_codes (featurizer_manifold_metrics._block_support_greedy_codes)"
    return UnitSupport("statistical", unit_size, selected, curve, variance_threshold,
                       _units_to_threshold(curve, variance_threshold), _elbow(curve), implementation)


def pca_dimensions_to_threshold(points: np.ndarray, variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD) -> int:
    """Fewest principal components of the centred points reaching the threshold (the linear optimum)."""
    X = np.asarray(points, dtype=np.float64)
    X = X - X.mean(axis=0)
    variance = np.linalg.svd(X, compute_uv=False) ** 2
    cumulative = np.cumsum(variance) / max(variance.sum(), 1e-30)
    return int(np.flatnonzero(cumulative >= variance_threshold - 1e-12)[0]) + 1


def random_dictionary_baseline(
    points_normalized: np.ndarray,
    num_units: int,
    unit_size: int,
    max_units: int = DEFAULT_MAX_UNITS,
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD,
    num_seeds: int = 5,
) -> dict:
    """Units-to-threshold for random Gaussian dictionaries of the same shape (Bhalla's 'random overcomplete')."""
    dimension = np.asarray(points_normalized).shape[1]
    counts = []
    for seed in range(num_seeds):
        rng = np.random.default_rng(seed + 100)
        atoms = rng.standard_normal((num_units, unit_size, dimension)).astype(np.float32)
        atoms /= np.linalg.norm(atoms, axis=2, keepdims=True)
        counts.append(greedy_unit_support(points_normalized, atoms, max_units, variance_threshold).units_to_threshold)
    reached = [c for c in counts if c is not None]
    return {"units_to_threshold_per_seed": counts, "mean_units_to_threshold": float(np.mean(reached)) if reached else None,
            "num_seeds_not_reached": int(sum(c is None for c in counts))}


# --------------------------------------------------------------------------- circle geometry (months / days)

def coordinates_in_centered_span(activations_by_value: np.ndarray, relative_eigenvalue_tolerance: float = 1e-12):
    """Exact low-dimensional coordinates of [P, T, d] points: (Z [P, T, r], basis V [d, r]) with x - mean = V z.

    C1-C3 depend only on inner products of differences of points, and the ridge solution lies in the span of
    the centred training points, so every C1-C3 statistic is unchanged by this map (directions with eigenvalue
    below ``relative_eigenvalue_tolerance`` x the largest are dropped). Why: a featurizer reconstruction lies in
    the span of a few atoms, and LAPACK's SVD inside the C3 probe can fail to converge on such rank-deficient
    768-d matrices ("SVD did not converge"); the Gram-matrix eigendecomposition used here is robust.
    """
    num_values, num_templates, dimension = activations_by_value.shape
    flat = activations_by_value.reshape(num_values * num_templates, dimension).astype(np.float64)
    centered = flat - flat.mean(axis=0, keepdims=True)
    eigenvalues, eigenvectors = np.linalg.eigh(centered @ centered.T)
    keep = eigenvalues > relative_eigenvalue_tolerance * max(float(eigenvalues.max()), 1e-300)
    roots = np.sqrt(eigenvalues[keep])
    basis, _ = np.linalg.qr(centered.T @ eigenvectors[:, keep] / roots)  # [d, r], orthonormal columns
    coordinates = centered @ basis  # [n, r] (projection: more accurate than U sqrt(lambda))
    return coordinates.reshape(num_values, num_templates, -1), basis


def circle_criteria(
    activations_by_value: np.ndarray,
    num_permutations_c1: int = 10_000,
    num_bootstrap_c2: int = 2_000,
    num_permutations_c3: int = 1_000,
    seed: int = 0,
) -> dict:
    """C1-C3 of pre-registration 01 A.4 on [P, T, d] (single test, so C1 uses p < 0.05 uncorrected).

    With all counts 0 only point estimates are computed (rho_cyc, rho_lin, C3 error); p-values are None.
    """
    num_values = activations_by_value.shape[0]
    activations_by_value, _ = coordinates_in_centered_span(activations_by_value)
    centroids = centered_value_centroids(activations_by_value)
    distances = euclidean_distance_matrix(centroids)
    rho_cyc = spearman_rsa(distances, cyclic_distance_matrix(num_values))
    rho_lin = spearman_rsa(distances, linear_distance_matrix(num_values))
    result = {"rho_cyclic": rho_cyc, "rho_linear": rho_lin, "rho_cyclic_minus_linear": rho_cyc - rho_lin}
    probe = LeaveOneValueOutCircularProbe(activations_by_value)
    if num_permutations_c1 or num_bootstrap_c2 or num_permutations_c3:
        c1 = rsa_with_label_permutation_test(centroids, cyclic_distance_matrix(num_values), num_permutations_c1, seed)
        c2 = bootstrap_cyclic_minus_linear_rsa(activations_by_value, max(1, num_bootstrap_c2), seed)
        c3 = probe.run(num_permutations=max(1, num_permutations_c3), seed=seed)
        result.update(
            c1_p_value=c1.p_value, c2_ci_low=c2.ci_low, c2_ci_high=c2.ci_high,
            c3_mean_angular_error_degrees=c3.mean_absolute_angular_error_degrees, c3_p_value=c3.permutation_p_value,
            c3_chosen_alphas=c3.chosen_alpha_per_held_out_value,
        )
        result["passes_c1"] = bool(c1.p_value < 0.05)
        result["passes_c2"] = bool(c2.ci_low > 0)
        result["passes_c3"] = bool(c3.mean_absolute_angular_error_degrees < 45 and c3.permutation_p_value < 0.01)
        result["circle_present"] = bool(result["passes_c1"] and result["passes_c2"] and result["passes_c3"])
    else:
        error, alphas, _ = probe._evaluate(value_angles_radians(num_values))
        result.update(c1_p_value=None, c2_ci_low=None, c2_ci_high=None, c3_mean_angular_error_degrees=error,
                      c3_p_value=None, c3_chosen_alphas=alphas, circle_present=None)
    return result


def amendment_1f_ridge_alpha(activations_by_value: np.ndarray, alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS) -> float:
    """The alpha chosen most often across the C3 outer folds; ties go to the larger alpha (Amendment 1f)."""
    coordinates, _ = coordinates_in_centered_span(activations_by_value)
    probe = LeaveOneValueOutCircularProbe(coordinates, alphas)
    _, chosen, _ = probe._evaluate(value_angles_radians(activations_by_value.shape[0]))
    counts = Counter(chosen)
    return float(max(counts, key=lambda alpha: (counts[alpha], alpha)))


def circle_probe_plane(activations_by_value: np.ndarray, alpha: float) -> np.ndarray:
    """[2, d] orthonormal basis of the column span of the ridge map to (cos, sin) (the fixed-plane probe)."""
    coordinates, basis = coordinates_in_centered_span(activations_by_value)
    weights, _, _ = fit_circular_probe_on_all_values(coordinates, alpha)  # [r, 2] in span coordinates
    q, _ = np.linalg.qr(basis @ weights)
    return q.T


def circle_encoding_plane(activations_by_value: np.ndarray) -> np.ndarray:
    """[2, d] orthonormal basis of B in centred centroids ~ [cos, sin] B (where the circle lies)."""
    num_values = activations_by_value.shape[0]
    centroids = centered_value_centroids(activations_by_value)
    angles = value_angles_radians(num_values)
    design = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    coefficients, *_ = np.linalg.lstsq(design, centroids, rcond=None)  # [2, d]
    q, _ = np.linalg.qr(coefficients.T)
    return q.T


def principal_angles_degrees(basis_a: np.ndarray, basis_b: np.ndarray) -> list[float]:
    """Principal angles (ascending, degrees) between the row spans of two [k, d] matrices."""
    return sorted(float(a) for a in np.degrees(subspace_angles(np.asarray(basis_a, float).T, np.asarray(basis_b, float).T)))


def support_plane_alignment(unit_atoms: np.ndarray, support: UnitSupport, plane: np.ndarray, dimensions: int = 3) -> dict:
    """Principal angles between a plane and the span of the first support units covering ``dimensions`` dims.

    BSF: the top block (3 dims). SAE: the top 3 atoms (dimension-matched); also the top 2 atoms.
    """
    atoms = np.asarray(unit_atoms, dtype=np.float64)
    unit_size = atoms.shape[1]
    result = {}
    for label, dims in (("matched_dimensions", dimensions), ("two_dimensions", 2)):
        num_units = max(1, int(np.ceil(dims / unit_size)))
        units = support.selected_units[:num_units]
        if len(units) < num_units:
            result[label] = None
            continue
        span = atoms[units].reshape(-1, atoms.shape[2])
        angles = principal_angles_degrees(span, plane)
        result[label] = {"units": [int(u) for u in units], "principal_angles_degrees": angles, "max_angle_degrees": max(angles)}
    return result


# --------------------------------------------------------------------------- top-level analyses

def calendar_capture_supports(featurizer, normalizer, activations_by_value: np.ndarray, max_units: int = DEFAULT_MAX_UNITS,
                               variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD):
    """(codes [P*T, U, s], geometric UnitSupport, statistical UnitSupport) of [P, T, d] concept activations: the
    capture step of analyze_featurizer_on_calendar_concept, shared with pre-registration 08's swap readout."""
    num_values, num_templates, dimension = activations_by_value.shape
    flat = activations_by_value.reshape(num_values * num_templates, dimension)
    codes = encode_to_unit_codes(featurizer, normalizer, flat)  # [P*T, U, s]
    mean_codes = codes.reshape(num_values, num_templates, *codes.shape[1:]).mean(axis=1)
    centroids_normalized = normalized_points(normalizer, activations_by_value.mean(axis=1))
    atoms = featurizer.unit_decoder_atoms().detach().cpu().numpy()
    geometric = greedy_unit_support(centroids_normalized, atoms, max_units, variance_threshold)
    statistical = greedy_unit_support_from_codes(centroids_normalized, mean_codes, atoms, max_units, variance_threshold)
    return codes, geometric, statistical


def unit_value_selectivity(codes: np.ndarray, num_values: int, units: list[int]) -> dict:
    """Detector readout (pre-registration 08; the logic of scripts/exploratory/public_sae_month_feature_selectivity.py):
    per unit, the mean activation magnitude (code norm over the unit's dimensions) per concept value over the
    templates, its top value and selectivity = share of its total mean activation on that value (1 = fires for one
    value only; 1 / P = no preference). Summary: median selectivity and the number of distinct top values."""
    if not units:
        return {"units": [], "median_selectivity": None, "distinct_top_values": 0, "num_values": num_values}
    magnitudes = np.linalg.norm(np.asarray(codes, dtype=np.float64)[:, units, :], axis=-1)  # [P*T, n]
    per_value = magnitudes.reshape(num_values, -1, len(units)).mean(axis=1)  # [P, n]
    totals = per_value.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        selectivity = np.where(totals > 0, per_value.max(axis=0) / np.where(totals > 0, totals, 1.0), np.nan)
    top = per_value.argmax(axis=0)
    rows = [{"unit": int(u), "top_value_index": int(t), "selectivity": None if np.isnan(v) else float(v)}
            for u, t, v in zip(units, top, selectivity)]
    finite = selectivity[np.isfinite(selectivity)]
    return {"units": rows, "median_selectivity": float(np.median(finite)) if finite.size else None,
            "distinct_top_values": int(len({r["top_value_index"] for r in rows if r["selectivity"] is not None})),
            "num_values": int(num_values)}


def analyze_featurizer_on_calendar_concept(
    featurizer,
    normalizer,
    activations_by_value: np.ndarray,
    *,
    max_units: int = DEFAULT_MAX_UNITS,
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD,
    num_permutations_c1: int = 10_000,
    num_bootstrap_c2: int = 2_000,
    num_permutations_c3: int = 1_000,
    num_random_baseline_seeds: int = 5,
    ridge_alpha: float | None = None,
    seed: int = 0,
) -> dict:
    """All section-4 metrics for one featurizer on [P values, T templates, d] concept-token activations (raw)."""
    num_values, num_templates, dimension = activations_by_value.shape
    flat = activations_by_value.reshape(num_values * num_templates, dimension)
    codes, geometric, statistical = calendar_capture_supports(featurizer, normalizer, activations_by_value, max_units,
                                                              variance_threshold)
    centroids_normalized = normalized_points(normalizer, activations_by_value.mean(axis=1))
    atoms = featurizer.unit_decoder_atoms().detach().cpu().numpy()
    criteria = dict(num_permutations_c1=num_permutations_c1, num_bootstrap_c2=num_bootstrap_c2,
                    num_permutations_c3=num_permutations_c3, seed=seed)

    def reconstruction_by_value(unit_subset):
        return reconstruct_from_unit_codes(featurizer, normalizer, codes, unit_subset).reshape(num_values, num_templates, dimension)

    def restricted(support: UnitSupport):
        if not support.support_at_threshold:
            return {"skipped": "empty support"}
        return circle_criteria(reconstruction_by_value(support.support_at_threshold), **criteria)

    geometry = {
        "raw": circle_criteria(activations_by_value, **criteria),
        "full_reconstruction": circle_criteria(reconstruction_by_value(None), **criteria),
        "restricted_to_geometric_support": restricted(geometric),
        "restricted_to_statistical_support": restricted(statistical),
    }
    alpha = amendment_1f_ridge_alpha(activations_by_value) if ridge_alpha is None else float(ridge_alpha)
    planes = {"probe_plane": circle_probe_plane(activations_by_value, alpha), "encoding_plane": circle_encoding_plane(activations_by_value)}
    alignment = {
        f"{plane_name}__{support.method}_support": support_plane_alignment(atoms, support, plane)
        for plane_name, plane in planes.items()
        for support in (statistical, geometric)
    }
    return {
        "num_values": num_values,
        "num_templates": num_templates,
        "fvu_on_concept_prompts": float(((flat - reconstruct_from_unit_codes(featurizer, normalizer, codes)) ** 2).sum()
                                        / ((flat - flat.mean(axis=0)) ** 2).sum()),
        "capture": {
            "geometric": geometric.to_dict(),
            "statistical": statistical.to_dict(),
            "pca_dimensions_to_threshold": pca_dimensions_to_threshold(centroids_normalized, variance_threshold),
            "random_dictionary": random_dictionary_baseline(
                centroids_normalized, featurizer.num_units, featurizer.unit_size, max_units, variance_threshold,
                num_random_baseline_seeds) if num_random_baseline_seeds else None,
        },
        "geometry": geometry,
        "plane_alignment": {"ridge_alpha": alpha, **alignment},
    }


def board_rsa_summary(node_representations: np.ndarray, board_size: int, own_topology: str,
                      num_permutations: int = 1000, num_bootstrap: int = 1000, seed: int = 0,
                      significance_level: float = 0.01) -> dict:
    """Pre-registration 02 section 4.1 (and 4.2 for glued boards) on one set of node representations."""
    rng = np.random.default_rng(seed)
    statistics = rsa_selection_statistics(node_representations, board_size, own_topology,
                                          num_permutations=num_permutations, num_bootstrap_resamples=num_bootstrap, rng=rng)
    summary = statistics.to_dict()
    summary["own_topology_selected"] = statistics.own_topology_selected(significance_level) if num_permutations and num_bootstrap else None
    partner = SEAM_PARTNER.get(own_topology)
    if partner is not None:
        seam = seam_pair_statistics(node_representations, board_size, own_topology, partner,
                                    num_permutations=num_permutations, num_bootstrap_resamples=num_bootstrap, rng=rng)
        summary["seam_pair"] = seam.to_dict()
        summary["own_gluing_selected"] = seam.own_gluing_selected(significance_level) if num_permutations and num_bootstrap else None
    return summary


def analyze_featurizer_on_board_nodes(
    featurizer,
    normalizer,
    occurrence_activations: np.ndarray,
    occurrence_node_index: np.ndarray,
    board_size: int,
    own_topology: str,
    *,
    max_units: int = DEFAULT_MAX_UNITS,
    variance_threshold: float = DEFAULT_VARIANCE_THRESHOLD,
    num_permutations: int = 1000,
    num_bootstrap: int = 1000,
    num_random_baseline_seeds: int = 5,
    seed: int = 0,
) -> dict:
    """Section-4 metrics on board node representations (mean over occurrences, rows = board position)."""
    num_nodes = board_size * board_size
    node_raw, node_codes, counts = grouped_mean_raw_and_codes(
        featurizer, normalizer, occurrence_activations, occurrence_node_index, num_nodes
    )
    if np.any(counts == 0):
        raise ValueError("some square never occurs in the representation walks")
    nodes_normalized = normalized_points(normalizer, node_raw)
    atoms = featurizer.unit_decoder_atoms().detach().cpu().numpy()
    geometric = greedy_unit_support(nodes_normalized, atoms, max_units, variance_threshold)
    statistical = greedy_unit_support_from_codes(nodes_normalized, node_codes, atoms, max_units, variance_threshold)
    rsa = dict(board_size=board_size, own_topology=own_topology, num_permutations=num_permutations,
               num_bootstrap=num_bootstrap, seed=seed)
    full = reconstruct_from_unit_codes(featurizer, normalizer, node_codes)

    def restricted(support: UnitSupport):
        if not support.support_at_threshold:
            return {"skipped": "empty support"}
        return board_rsa_summary(reconstruct_from_unit_codes(featurizer, normalizer, node_codes, support.support_at_threshold), **rsa)

    return {
        "occurrence_counts": counts.tolist(),
        "node_fvu": float(((node_raw - full) ** 2).sum() / ((node_raw - node_raw.mean(axis=0)) ** 2).sum()),
        "capture": {
            "geometric": geometric.to_dict(),
            "statistical": statistical.to_dict(),
            "pca_dimensions_to_threshold": pca_dimensions_to_threshold(nodes_normalized, variance_threshold),
            "random_dictionary": random_dictionary_baseline(
                nodes_normalized, featurizer.num_units, featurizer.unit_size, max_units, variance_threshold,
                num_random_baseline_seeds) if num_random_baseline_seeds else None,
        },
        "geometry": {
            "raw": board_rsa_summary(node_raw, **rsa),
            "full_reconstruction": board_rsa_summary(full, **rsa),
            "restricted_to_geometric_support": restricted(geometric),
            "restricted_to_statistical_support": restricted(statistical),
        },
    }

# --------------------------------------------------------------------------- sparsity selection (pre-registration 03, 3.3)

def select_matched_sparsity(
    reconstruction_by_active_blocks: dict,
    maximum_fvu: float,
    maximum_dead_fraction: float,
    kinds: tuple[str, ...] = ("batchtopk_sae", "vanilla_bsf"),
) -> dict:
    """One active-block count l (SAE k = block_size x l) from held-out reconstruction ONLY.

    ``reconstruction_by_active_blocks[l][kind]`` = {"fvu": ..., "dead_fraction": ...} (for board models: the
    median over the sweep models). Rule, in order:
      1. the smallest l at which BOTH featurizers have FVU <= maximum_fvu and dead fraction <= maximum_dead_fraction;
      2. else, among l where both dead fractions pass, the l with the smallest max(FVU_SAE, FVU_BSF);
      3. else, the l with the smallest max(FVU_SAE, FVU_BSF).
    Ties in 2-3 go to the smaller l. No manifold metric is read.
    """
    levels = sorted(int(level) for level in reconstruction_by_active_blocks)

    def record(level):
        return reconstruction_by_active_blocks[level] if level in reconstruction_by_active_blocks else reconstruction_by_active_blocks[str(level)]

    def worst_fvu(level):
        return max(float(record(level)[kind]["fvu"]) for kind in kinds)

    def dead_ok(level):
        return all(float(record(level)[kind]["dead_fraction"]) <= maximum_dead_fraction for kind in kinds)

    passing = [level for level in levels if dead_ok(level) and worst_fvu(level) <= maximum_fvu]
    if passing:
        chosen, rule = passing[0], "1: smallest l meeting both bars for both featurizers"
    elif any(dead_ok(level) for level in levels):
        chosen = min((level for level in levels if dead_ok(level)), key=lambda level: (worst_fvu(level), level))
        rule = "2: no l met the FVU bar; smallest worst-FVU among l passing the dead-fraction bar"
    else:
        chosen, rule = min(levels, key=lambda level: (worst_fvu(level), level)), "3: no l met the dead-fraction bar; smallest worst-FVU"
    return {"selected_active_blocks": int(chosen), "rule_applied": rule, "maximum_fvu": maximum_fvu,
            "maximum_dead_fraction": maximum_dead_fraction, "levels": levels,
            "worst_fvu_by_level": {str(level): worst_fvu(level) for level in levels},
            "dead_fraction_ok_by_level": {str(level): dead_ok(level) for level in levels}}


def plateau_check(training_curve: list[dict], last_fraction: float = 0.2, maximum_relative_drop: float = 0.02) -> dict:
    """Pre-registration 03, 4.1: a fit is UNDER-TRAINED if its held-out FVU fell by more than
    ``maximum_relative_drop`` (relative) over the last ``last_fraction`` of its steps."""
    rows = [row for row in training_curve if "heldout_fvu" in row]
    if len(rows) < 2:
        return {"under_trained": None, "reason": "fewer than 2 held-out evaluations"}
    final = rows[-1]
    cutoff = final["step"] * (1.0 - last_fraction)
    earlier = [row for row in rows if row["step"] <= cutoff]
    reference = earlier[-1] if earlier else rows[0]
    drop = (reference["heldout_fvu"] - final["heldout_fvu"]) / max(reference["heldout_fvu"], 1e-12)
    return {"under_trained": bool(drop > maximum_relative_drop), "relative_drop": float(drop),
            "reference_step": reference["step"], "final_step": final["step"]}
