"""Metrics for testing whether a set of cyclic concept values (months, days) forms a circle.

Implements the criteria in pre-registration 01, section A.4:
  C1  Spearman RSA between centroid distances and cyclic distances, label-permutation test.
  C2  bootstrap CI over templates for rho_cyclic - rho_linear.
  C3  leave-one-value-out circular ridge probe (predict cos/sin of the value's angle).
plus descriptive PCA summaries and the gate's swap score (section B.5).

Array convention: `activations_by_value` has shape [num_values, num_templates, d_model]; entry
[v, t] is the activation for concept value v (e.g. month index) in template t.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)


# --------------------------------------------------------------------------- ground-truth geometry

def cyclic_distance_matrix(num_values: int) -> np.ndarray:
    """d(i, j) = min(|i-j|, P-|i-j|)."""
    index = np.arange(num_values)
    absolute_difference = np.abs(index[:, None] - index[None, :])
    return np.minimum(absolute_difference, num_values - absolute_difference).astype(float)


def linear_distance_matrix(num_values: int) -> np.ndarray:
    """d(i, j) = |i-j| (a line, the alternative to a circle)."""
    index = np.arange(num_values)
    return np.abs(index[:, None] - index[None, :]).astype(float)


def cyclic_distance_matrix_for_order(cyclic_order: list[int] | tuple[int, ...]) -> np.ndarray:
    """Cyclic distances when value `cyclic_order[k]` sits at position k of the cycle.

    Example: the July/August swap is order (0,1,2,3,4,5,7,6,8,9,10,11). Entry [i, j] is the cyclic distance
    between the positions of values i and j.
    """
    num_values = len(cyclic_order)
    position_of_value = np.empty(num_values, dtype=int)
    for position, value in enumerate(cyclic_order):
        position_of_value[value] = position
    positional = cyclic_distance_matrix(num_values)
    return positional[np.ix_(position_of_value, position_of_value)]


def value_angles_radians(num_values: int, cyclic_order: list[int] | tuple[int, ...] | None = None) -> np.ndarray:
    """Angle 2*pi*position/P for each value (position from `cyclic_order`, default identity)."""
    order = list(range(num_values)) if cyclic_order is None else list(cyclic_order)
    angles = np.empty(num_values)
    for position, value in enumerate(order):
        angles[value] = 2 * math.pi * position / num_values
    return angles


# --------------------------------------------------------------------------- basic helpers

def upper_triangle_values(square_matrix: np.ndarray) -> np.ndarray:
    rows, cols = np.triu_indices(square_matrix.shape[0], k=1)
    return square_matrix[rows, cols]


def euclidean_distance_matrix(points: np.ndarray) -> np.ndarray:
    squared_norms = (points ** 2).sum(axis=1)
    squared = squared_norms[:, None] + squared_norms[None, :] - 2 * points @ points.T
    return np.sqrt(np.clip(squared, 0.0, None))


def centered_value_centroids(activations_by_value: np.ndarray) -> np.ndarray:
    """Mean over templates, then subtract the mean across values. Shape [num_values, d_model]."""
    centroids = activations_by_value.mean(axis=1)
    return centroids - centroids.mean(axis=0, keepdims=True)


def spearman_rsa(distance_matrix_a: np.ndarray, distance_matrix_b: np.ndarray) -> float:
    rho = spearmanr(upper_triangle_values(distance_matrix_a), upper_triangle_values(distance_matrix_b)).statistic
    return float(rho)


def wrap_angle_degrees(angle_degrees: np.ndarray | float) -> np.ndarray | float:
    """Map to (-180, 180]."""
    wrapped = (np.asarray(angle_degrees) + 180.0) % 360.0 - 180.0
    wrapped = np.where(wrapped == -180.0, 180.0, wrapped)
    return wrapped if np.ndim(wrapped) else float(wrapped)


# --------------------------------------------------------------------------- C1: RSA + permutation test

@dataclass
class RsaPermutationResult:
    observed_rho: float
    p_value: float
    num_permutations: int
    exact_enumeration: bool


def rsa_with_label_permutation_test(
    centroids: np.ndarray,
    target_distance_matrix: np.ndarray,
    num_permutations: int = 10_000,
    seed: int = 0,
    exact_enumeration_threshold: int = 10_000,
) -> RsaPermutationResult:
    """C1. Permute value labels of the target matrix; p = P(rho_perm >= rho_obs).

    If P! <= exact_enumeration_threshold (e.g. 7 days -> 5040) every permutation is enumerated (identity
    included, so p >= symmetries/P!). Otherwise random permutations with p = (1 + #>=) / (1 + n).
    """
    activation_distance_values = upper_triangle_values(euclidean_distance_matrix(centroids))
    observed_rho = float(spearmanr(activation_distance_values, upper_triangle_values(target_distance_matrix)).statistic)
    num_values = centroids.shape[0]

    def rho_for_permutation(permutation: np.ndarray) -> float:
        permuted_target = target_distance_matrix[np.ix_(permutation, permutation)]
        return float(spearmanr(activation_distance_values, upper_triangle_values(permuted_target)).statistic)

    if math.factorial(num_values) <= exact_enumeration_threshold:
        permuted_rhos = np.array([rho_for_permutation(np.array(p)) for p in itertools.permutations(range(num_values))])
        p_value = float(np.mean(permuted_rhos >= observed_rho - 1e-12))
        return RsaPermutationResult(observed_rho, p_value, len(permuted_rhos), True)

    rng = np.random.default_rng(seed)
    permuted_rhos = np.array([rho_for_permutation(rng.permutation(num_values)) for _ in range(num_permutations)])
    p_value = float((1 + np.sum(permuted_rhos >= observed_rho - 1e-12)) / (1 + num_permutations))
    return RsaPermutationResult(observed_rho, p_value, num_permutations, False)


# --------------------------------------------------------------------------- C2: cyclic vs linear bootstrap

@dataclass
class CyclicMinusLinearBootstrapResult:
    observed_difference: float
    observed_rho_cyclic: float
    observed_rho_linear: float
    ci_low: float
    ci_high: float
    num_bootstrap: int


def bootstrap_cyclic_minus_linear_rsa(
    activations_by_value: np.ndarray, num_bootstrap: int = 2_000, seed: int = 0
) -> CyclicMinusLinearBootstrapResult:
    """C2. Resample templates (paired across values) with replacement; 95% percentile CI of rho_cyc - rho_lin."""
    num_values, num_templates, _ = activations_by_value.shape
    cyclic = cyclic_distance_matrix(num_values)
    linear = linear_distance_matrix(num_values)

    def difference_for(template_indices: np.ndarray) -> tuple[float, float, float]:
        centroids = centered_value_centroids(activations_by_value[:, template_indices, :])
        distances = euclidean_distance_matrix(centroids)
        rho_cyc = spearman_rsa(distances, cyclic)
        rho_lin = spearman_rsa(distances, linear)
        return rho_cyc - rho_lin, rho_cyc, rho_lin

    observed_difference, rho_cyc, rho_lin = difference_for(np.arange(num_templates))
    rng = np.random.default_rng(seed)
    bootstrap_differences = np.array(
        [difference_for(rng.integers(0, num_templates, num_templates))[0] for _ in range(num_bootstrap)]
    )
    ci_low, ci_high = np.percentile(bootstrap_differences, [2.5, 97.5])
    return CyclicMinusLinearBootstrapResult(
        observed_difference, rho_cyc, rho_lin, float(ci_low), float(ci_high), num_bootstrap
    )


# --------------------------------------------------------------------------- C3: leave-one-value-out circular probe

def _ridge_prediction_operators(
    train_features: np.ndarray, test_features: np.ndarray, alphas: tuple[float, ...]
) -> dict[float, np.ndarray]:
    """For each alpha, the matrix M with test_predictions = M @ (y_train - mean) + mean.

    Ridge with intercept: center features by the training mean; coefficients = V diag(s/(s^2+a)) U^T y_c.
    Precomputing M lets a label permutation reuse the same decomposition (labels only change y).
    """
    feature_mean = train_features.mean(axis=0, keepdims=True)
    centered_train = train_features - feature_mean
    centered_test = test_features - feature_mean
    u, singular_values, vt = np.linalg.svd(centered_train, full_matrices=False)
    projected_test = centered_test @ vt.T  # [n_test, rank]
    operators = {}
    for alpha in alphas:
        shrinkage = singular_values / (singular_values ** 2 + alpha)
        operators[alpha] = (projected_test * shrinkage[None, :]) @ u.T  # [n_test, n_train]
    return operators


def _apply_operator(operator: np.ndarray, train_targets: np.ndarray) -> np.ndarray:
    target_mean = train_targets.mean(axis=0, keepdims=True)
    return operator @ (train_targets - target_mean) + target_mean


def _angular_errors_degrees(predicted_cos_sin: np.ndarray, true_angles: np.ndarray) -> np.ndarray:
    predicted_angles = np.arctan2(predicted_cos_sin[:, 1], predicted_cos_sin[:, 0])
    return np.abs(wrap_angle_degrees(np.degrees(predicted_angles - true_angles)))


@dataclass
class CircularProbeResult:
    mean_absolute_angular_error_degrees: float
    permutation_p_value: float
    num_permutations: int
    chosen_alpha_per_held_out_value: list[float]
    per_value_mean_error_degrees: list[float]


class LeaveOneValueOutCircularProbe:
    """C3. Precomputes all fold decompositions once so permutation tests only redo cheap matmuls."""

    def __init__(self, activations_by_value: np.ndarray, alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS):
        self.num_values, self.num_templates, _ = activations_by_value.shape
        self.alphas = alphas
        features = activations_by_value.reshape(self.num_values * self.num_templates, -1).astype(np.float64)
        self.sample_value = np.repeat(np.arange(self.num_values), self.num_templates)
        self.outer_folds = []
        for held_out_value in range(self.num_values):
            train_mask = self.sample_value != held_out_value
            outer_operators = _ridge_prediction_operators(features[train_mask], features[~train_mask], alphas)
            train_values = self.sample_value[train_mask]
            inner_folds = []
            train_features = features[train_mask]
            for inner_held_out_value in np.unique(train_values):
                inner_train_mask = train_values != inner_held_out_value
                inner_operators = _ridge_prediction_operators(
                    train_features[inner_train_mask], train_features[~inner_train_mask], alphas
                )
                inner_folds.append((inner_train_mask, inner_operators, train_values[~inner_train_mask]))
            self.outer_folds.append((held_out_value, train_mask, outer_operators, train_values, inner_folds))

    def _evaluate(self, value_angles: np.ndarray) -> tuple[float, list[float], list[float]]:
        """Mean absolute angular error over all held-out samples for a given value->angle assignment."""
        all_errors, chosen_alphas, per_value_errors = [], [], []
        for held_out_value, train_mask, outer_operators, train_values, inner_folds in self.outer_folds:
            train_angles = value_angles[train_values]
            train_targets = np.stack([np.cos(train_angles), np.sin(train_angles)], axis=1)
            inner_error_by_alpha = {}
            for alpha in self.alphas:
                inner_errors = []
                for inner_train_mask, inner_operators, inner_test_values in inner_folds:
                    predictions = _apply_operator(inner_operators[alpha], train_targets[inner_train_mask])
                    inner_errors.append(_angular_errors_degrees(predictions, value_angles[inner_test_values]))
                inner_error_by_alpha[alpha] = float(np.mean(np.concatenate(inner_errors)))
            best_alpha = min(self.alphas, key=lambda a: (inner_error_by_alpha[a], a))
            predictions = _apply_operator(outer_operators[best_alpha], train_targets)
            errors = _angular_errors_degrees(predictions, np.full(len(predictions), value_angles[held_out_value]))
            all_errors.append(errors)
            chosen_alphas.append(best_alpha)
            per_value_errors.append(float(errors.mean()))
        return float(np.mean(np.concatenate(all_errors))), chosen_alphas, per_value_errors

    def run(self, num_permutations: int = 1_000, seed: int = 0) -> CircularProbeResult:
        true_angles = value_angles_radians(self.num_values)
        observed_error, chosen_alphas, per_value_errors = self._evaluate(true_angles)
        rng = np.random.default_rng(seed)
        permuted_errors = np.array(
            [self._evaluate(true_angles[rng.permutation(self.num_values)])[0] for _ in range(num_permutations)]
        )
        p_value = float((1 + np.sum(permuted_errors <= observed_error + 1e-12)) / (1 + num_permutations))
        return CircularProbeResult(observed_error, p_value, num_permutations, chosen_alphas, per_value_errors)


def fit_circular_probe_on_all_values(
    activations_by_value: np.ndarray, alpha: float, cyclic_order: list[int] | tuple[int, ...] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit one ridge map activations -> (cos, sin) on all values. Returns (weights [d,2], bias [2], feature_mean [d]).

    Used to define the fixed baseline circle plane for the gate's swap score (pre-registration B.5).
    """
    num_values, num_templates, _ = activations_by_value.shape
    features = activations_by_value.reshape(num_values * num_templates, -1).astype(np.float64)
    angles = np.repeat(value_angles_radians(num_values, cyclic_order), num_templates)
    targets = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    feature_mean = features.mean(axis=0)
    target_mean = targets.mean(axis=0)
    centered = features - feature_mean
    u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    weights = vt.T @ np.diag(singular_values / (singular_values ** 2 + alpha)) @ u.T @ (targets - target_mean)
    return weights, target_mean, feature_mean


def project_to_circle_plane_angles_degrees(
    points: np.ndarray, weights: np.ndarray, target_mean: np.ndarray, feature_mean: np.ndarray
) -> np.ndarray:
    cos_sin = (points - feature_mean) @ weights + target_mean
    return np.degrees(np.arctan2(cos_sin[:, 1], cos_sin[:, 0]))


# --------------------------------------------------------------------------- descriptive PCA summaries

@dataclass
class PcaCircleDescription:
    top2_coordinates: np.ndarray  # [num_values, 2]
    explained_variance_ratio_top2: tuple[float, float]
    cyclic_adjacency_preserved_fraction: float


def describe_top2_pca_of_centroids(centroids: np.ndarray) -> PcaCircleDescription:
    """PCA of centered centroids; fraction of true cyclic neighbours that are angular neighbours in PC1-PC2."""
    centered = centroids - centroids.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ vt[:2].T
    variance = singular_values ** 2
    explained = variance / variance.sum()
    num_values = centroids.shape[0]
    angular_order = np.argsort(np.arctan2(coordinates[:, 1], coordinates[:, 0]))
    angular_neighbour_pairs = {
        frozenset((int(angular_order[k]), int(angular_order[(k + 1) % num_values]))) for k in range(num_values)
    }
    true_neighbour_pairs = {frozenset((v, (v + 1) % num_values)) for v in range(num_values)}
    preserved = len(angular_neighbour_pairs & true_neighbour_pairs) / num_values
    return PcaCircleDescription(coordinates, (float(explained[0]), float(explained[1])), float(preserved))


# --------------------------------------------------------------------------- gate: swap score

def swap_score(
    baseline_angles_degrees: np.ndarray,
    finetuned_angles_degrees: np.ndarray,
    swapped_value_pair: tuple[int, int],
) -> float:
    """Pre-registration B.5: mean over the two swapped values of the fraction of the way to the partner's
    baseline angle. 0 = unmoved, 1 = fully swapped, negative = moved away."""
    value_a, value_b = swapped_value_pair
    fractions = []
    for moved, partner in ((value_a, value_b), (value_b, value_a)):
        required = wrap_angle_degrees(baseline_angles_degrees[partner] - baseline_angles_degrees[moved])
        achieved = wrap_angle_degrees(finetuned_angles_degrees[moved] - baseline_angles_degrees[moved])
        fractions.append(achieved / required if abs(required) > 1e-9 else float("nan"))
    return float(np.mean(fractions))


# --------------------------------------------------------------------------- gate: order flip, distance ratio, classes
# Pre-registration 01, Amendment 1c: S alone cannot tell a swap from a merge (both months moving to their
# midpoint gives S = 0.5), so every run is classified using the order flip and the centroid distance ratio too.

def swapped_pair_order_flipped(
    baseline_angles_degrees: np.ndarray, finetuned_angles_degrees: np.ndarray, swapped_value_pair: tuple[int, int]
) -> bool:
    """True if sign(wrap(phi_b - phi_a)) strictly reverses between baseline and fine-tuned (the pair crossed).

    An exact merge (fine-tuned sign 0) is not a flip.
    """
    value_a, value_b = swapped_value_pair
    baseline_sign = np.sign(wrap_angle_degrees(baseline_angles_degrees[value_b] - baseline_angles_degrees[value_a]))
    finetuned_sign = np.sign(wrap_angle_degrees(finetuned_angles_degrees[value_b] - finetuned_angles_degrees[value_a]))
    return bool(baseline_sign != 0 and finetuned_sign == -baseline_sign)


def swapped_pair_centroid_distance_ratio(
    baseline_centroids: np.ndarray, finetuned_centroids: np.ndarray, swapped_value_pair: tuple[int, int]
) -> float:
    """R = ||c_a - c_b|| (fine-tuned) / ||c_a - c_b|| (base), full-dimensional centroids."""
    value_a, value_b = swapped_value_pair
    baseline_distance = np.linalg.norm(baseline_centroids[value_a] - baseline_centroids[value_b])
    finetuned_distance = np.linalg.norm(finetuned_centroids[value_a] - finetuned_centroids[value_b])
    return float(finetuned_distance / baseline_distance)


def baseline_swapped_pair_angular_gap_degrees(
    baseline_angles_degrees: np.ndarray, swapped_value_pair: tuple[int, int]
) -> float:
    """G = |wrap(phi_b - phi_a)| on the base model (Amendment 1d gap criterion)."""
    value_a, value_b = swapped_value_pair
    return float(abs(wrap_angle_degrees(baseline_angles_degrees[value_b] - baseline_angles_degrees[value_a])))


@dataclass
class SwapClassificationThresholds:
    """B_S = max S over negative-control runs; S_min and R_min as defined in Amendment 1c."""

    negative_control_max_swap_score: float
    minimum_swap_score: float
    collapse_distance_ratio: float


def classify_swap_run(
    swap_score_value: float, order_flipped: bool, distance_ratio: float, thresholds: SwapClassificationThresholds
) -> str:
    """Per-run class, checked in order: SWAP, COLLAPSE, PARTIAL, NONE (Amendment 1c)."""
    exceeds_noise = (
        swap_score_value > thresholds.negative_control_max_swap_score
        and swap_score_value >= thresholds.minimum_swap_score
    )
    if order_flipped and exceeds_noise:
        return "SWAP"
    if not order_flipped and distance_ratio < thresholds.collapse_distance_ratio:
        return "COLLAPSE"
    if not order_flipped and exceeds_noise:
        return "PARTIAL"
    return "NONE"


def classify_swap_condition(
    per_seed_classes: list[str], per_seed_swap_scores: list[float], minimum_swap_score: float
) -> str:
    """Per-condition class from its seeds (Amendment 1c)."""
    if all(c == "SWAP" for c in per_seed_classes):
        return "SWAP"
    if sum(c == "COLLAPSE" for c in per_seed_classes) >= 2:
        return "COLLAPSE"
    if all(c in ("SWAP", "PARTIAL") for c in per_seed_classes) and np.mean(per_seed_swap_scores) >= minimum_swap_score:
        return "PARTIAL"
    return "NONE"


SWAP_CLASS_RANK = {"SWAP": 3, "PARTIAL": 2, "COLLAPSE": 1, "NONE": 0}


# --------------------------------------------------------------------------- Amendment 3 (PROPOSED): both months must move
# Found by tests/test_gate_finetuning_components.py: S is the MEAN of the two per-month fractions, so one month
# moving far (or overshooting) can give S >= 1 with an order flip although the other month never moved. Example:
# planting an April<->August swap makes the July<->August arm score S = 2.0 with a flip (August passed July).

def swap_fraction_per_month(
    baseline_angles_degrees: np.ndarray, finetuned_angles_degrees: np.ndarray, swapped_value_pair: tuple[int, int]
) -> tuple[float, float]:
    """(S_a, S_b): each month's signed fraction of the way to its partner's baseline angle. swap_score = mean."""
    value_a, value_b = swapped_value_pair
    fractions = []
    for moved, partner in ((value_a, value_b), (value_b, value_a)):
        required = wrap_angle_degrees(baseline_angles_degrees[partner] - baseline_angles_degrees[moved])
        achieved = wrap_angle_degrees(finetuned_angles_degrees[moved] - baseline_angles_degrees[moved])
        fractions.append(float(achieved / required) if abs(required) > 1e-9 else float("nan"))
    return fractions[0], fractions[1]


MAXIMUM_PER_MONTH_FRACTION_FOR_SWAP = 1.5  # land within half a gap beyond the partner's position


def classify_swap_run_requiring_both_months(
    per_month_fractions: tuple[float, float],
    order_flipped: bool,
    distance_ratio: float,
    negative_control_max_per_month_fraction: float,
    minimum_swap_score: float,
    collapse_distance_ratio: float,
) -> str:
    """Proposed Amendment 3 per-run class: SWAP, COLLAPSE, PARTIAL, ONE_SIDED, NONE (checked in that order)."""
    smaller, larger = min(per_month_fractions), max(per_month_fractions)

    def moved(fraction: float) -> bool:
        return fraction > negative_control_max_per_month_fraction and fraction >= minimum_swap_score

    both_moved = moved(smaller)
    if order_flipped and both_moved and larger <= MAXIMUM_PER_MONTH_FRACTION_FOR_SWAP:
        return "SWAP"
    if order_flipped and both_moved:
        return "SWAP_WITH_OVERSHOOT"  # re-ordered, but one month landed > half a gap past its target; counts as PARTIAL
    if not order_flipped and distance_ratio < collapse_distance_ratio:
        return "COLLAPSE"
    if not order_flipped and both_moved:
        return "PARTIAL"
    if moved(larger) and not both_moved:
        return "ONE_SIDED"
    return "NONE"
