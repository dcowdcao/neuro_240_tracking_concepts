"""When does a circle form across training checkpoints? Per-checkpoint statistics and the decision rules of
pre-registration 05 (sections 4 and 6).

Per-checkpoint statistics reuse the frozen Step 0 code (pre-registration 01, A.4):
  circle_point_estimates      rho_cyclic, rho_linear, C3 angular error, PC1+PC2 variance (no tests; cheap)
  circle_criteria_with_tests  C1 + C2 + C3 with permutation tests and bootstrap
                              (scripts/run_step0_baseline_calendar_circles.evaluate_circle_criteria, unchanged)
Decision rules over the ordered checkpoints:
  first_step_starting_a_run_of_passes   formation step F and behaviour step A (run of 5 consecutive checkpoints)
  first_step_passing, first_step_passing_ever_after, share_of_last_checkpoints_passing, half_rise_step (secondary)
  geometry_versus_behaviour_order       GEOMETRY_FIRST / BEHAVIOUR_FIRST / SIMULTANEOUS / NEITHER
"""

from __future__ import annotations

import numpy as np

from src.analysis.circular_geometry_metrics import (
    LeaveOneValueOutCircularProbe,
    centered_value_centroids,
    cyclic_distance_matrix,
    describe_top2_pca_of_centroids,
    euclidean_distance_matrix,
    linear_distance_matrix,
    spearman_rsa,
)


# --------------------------------------------------------------------------- per-checkpoint statistics

def circle_point_estimates(activations_by_value: np.ndarray, ridge_alphas: tuple[float, ...]) -> dict:
    """Point estimates only, for one site at one checkpoint. activations_by_value: [values, templates, d_model]."""
    num_values = activations_by_value.shape[0]
    centroids = centered_value_centroids(activations_by_value)
    distances = euclidean_distance_matrix(centroids)
    probe = LeaveOneValueOutCircularProbe(activations_by_value, alphas=tuple(ridge_alphas)).run(num_permutations=0)
    pca = describe_top2_pca_of_centroids(centroids)
    rho_cyclic = spearman_rsa(distances, cyclic_distance_matrix(num_values))
    rho_linear = spearman_rsa(distances, linear_distance_matrix(num_values))
    return {
        "rho_cyclic": rho_cyclic,
        "rho_linear": rho_linear,
        "rho_cyclic_minus_linear": rho_cyclic - rho_linear,
        "c3_mean_angular_error_degrees": probe.mean_absolute_angular_error_degrees,
        "pc12_variance": float(sum(pca.explained_variance_ratio_top2)),
        "pca_cyclic_adjacency_preserved_fraction": pca.cyclic_adjacency_preserved_fraction,
    }


def circle_criteria_with_tests(activations_by_value: np.ndarray, config: dict, c1_threshold: float, seed: int) -> dict:
    """C1, C2, C3 with their tests, exactly as frozen for Step 0; the bulky PCA coordinates are dropped."""
    from scripts.run_step0_baseline_calendar_circles import evaluate_circle_criteria

    result = evaluate_circle_criteria(activations_by_value, config, c1_threshold, seed)
    return {
        "c1_rho_cyclic": result["c1_rsa_cyclic"]["observed_rho"],
        "c1_p_value": result["c1_rsa_cyclic"]["p_value"],
        "c2_difference": result["c2_cyclic_minus_linear"]["observed_difference"],
        "c2_ci_low": result["c2_cyclic_minus_linear"]["ci_low"],
        "c2_ci_high": result["c2_cyclic_minus_linear"]["ci_high"],
        "c3_mean_angular_error_degrees": result["c3_leave_one_value_out_probe"]["mean_absolute_angular_error_degrees"],
        "c3_p_value": result["c3_leave_one_value_out_probe"]["permutation_p_value"],
        "passes_c1": result["passes_c1"],
        "passes_c2": result["passes_c2"],
        "passes_c3": result["passes_c3"],
        "is_circle": result["passes_all"],
    }


# --------------------------------------------------------------------------- decision rules over checkpoints

def _checked(steps: list[int], values: list) -> None:
    if len(steps) != len(values):
        raise ValueError(f"{len(steps)} steps but {len(values)} values")
    if list(steps) != sorted(steps):
        raise ValueError("steps must be in increasing order")


def first_step_starting_a_run_of_passes(steps: list[int], passes: list[bool], run_length: int) -> int | None:
    """First step that begins `run_length` consecutive passing checkpoints; None if there is no such run."""
    _checked(steps, passes)
    for index in range(len(steps) - run_length + 1):
        if all(passes[index : index + run_length]):
            return steps[index]
    return None


def first_step_passing(steps: list[int], passes: list[bool]) -> int | None:
    _checked(steps, passes)
    return next((step for step, passed in zip(steps, passes) if passed), None)


def first_step_passing_ever_after(steps: list[int], passes: list[bool]) -> int | None:
    """Strict persistence: first step from which every later checkpoint passes; None if the last one fails."""
    _checked(steps, passes)
    result = None
    for step, passed in zip(reversed(steps), reversed(passes)):
        if not passed:
            break
        result = step
    return result


def share_of_last_checkpoints_passing(passes: list[bool], last: int) -> float:
    tail = passes[-last:]
    return float(np.mean(tail)) if tail else float("nan")


def half_rise_step(steps: list[int], values: list[float], reference_last: int) -> int | None:
    """First step at which `values` reaches half of its mean over the last `reference_last` checkpoints.

    None if that final mean is not positive (nothing rose).
    """
    _checked(steps, values)
    final_level = float(np.mean(values[-reference_last:]))
    if not final_level > 0:
        return None
    return next((step for step, value in zip(steps, values) if value >= 0.5 * final_level), None)


def geometry_versus_behaviour_order(formation_step: int | None, behaviour_step: int | None) -> str:
    """Pre-registration 05, section 6."""
    if formation_step is None and behaviour_step is None:
        return "NEITHER"
    if behaviour_step is None:
        return "GEOMETRY_FIRST"
    if formation_step is None:
        return "BEHAVIOUR_FIRST"
    if formation_step < behaviour_step:
        return "GEOMETRY_FIRST"
    if formation_step > behaviour_step:
        return "BEHAVIOUR_FIRST"
    return "SIMULTANEOUS"
