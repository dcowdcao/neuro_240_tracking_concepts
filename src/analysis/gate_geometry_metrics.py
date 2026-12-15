"""Gate geometry metrics from saved checkpoint activations (pre-registration 01, B.5 + Amendment 1).

Inputs are the `geometry_step*.npz` files written by src/training/finetune_gpt2_calendar_gate.py:
  month_activations [site, 12, 24, d], day_activations [site, 7, 24, d], site_names [site].
The base model's activations (step 0, measured through the same loading path) define, per site, the fixed
circle plane (ridge alpha chosen by the Amendment 1f rule) and the baseline angles and centroids.

Per checkpoint and site this module computes:
  for each swap arm: S, the order flip, R (centroid distance ratio), delta_rho_local, and the unmoved-month
    cyclic RSA;
  month PC1+2 variance; linear CKA (base vs checkpoint, per-prompt month activations);
  day cyclic RSA and the day leave-one-value-out circular-probe error (bystander concept).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.analysis.circular_geometry_metrics import (
    DEFAULT_RIDGE_ALPHAS,
    LeaveOneValueOutCircularProbe,
    centered_value_centroids,
    cyclic_distance_matrix,
    cyclic_distance_matrix_for_order,
    describe_top2_pca_of_centroids,
    euclidean_distance_matrix,
    fit_circular_probe_on_all_values,
    project_to_circle_plane_angles_degrees,
    spearman_rsa,
    swap_fraction_per_month,
    swap_score,
    swapped_pair_centroid_distance_ratio,
    swapped_pair_order_flipped,
    value_angles_radians,
)
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS

from scipy.stats import spearmanr


def select_plane_ridge_alpha(activations_by_value: np.ndarray, alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS) -> float:
    """Amendment 1f: the most frequently chosen C3 alpha across outer folds (ties -> larger alpha)."""
    probe = LeaveOneValueOutCircularProbe(activations_by_value, alphas=alphas)
    _, chosen_alphas, _ = probe._evaluate(value_angles_radians(activations_by_value.shape[0]))
    counts = Counter(chosen_alphas)
    best = max(counts.values())
    return max(alpha for alpha, count in counts.items() if count == best)


def linear_cka(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Linear CKA between two [n, d] activation sets for the same n inputs (Kornblith et al. 2019)."""
    a = features_a - features_a.mean(axis=0, keepdims=True)
    b = features_b - features_b.mean(axis=0, keepdims=True)
    cross = np.linalg.norm(a.T @ b, "fro") ** 2
    return float(cross / (np.linalg.norm(a.T @ a, "fro") * np.linalg.norm(b.T @ b, "fro")))


def local_rsa_difference(centroids: np.ndarray, moved_values: tuple[int, int], counterfactual_order: tuple[int, ...]) -> float:
    """delta_rho_local: Spearman(D_act, D_cf) - Spearman(D_act, D_orig), restricted to the moved values' rows
    (off-diagonal entries). Plane-free, so it also catches change that the fixed plane misses."""
    num_values = centroids.shape[0]
    activation_distances = euclidean_distance_matrix(centroids)
    original = cyclic_distance_matrix(num_values)
    counterfactual = cyclic_distance_matrix_for_order(counterfactual_order)
    entries = [(row, col) for row in moved_values for col in range(num_values) if col != row]
    rows, cols = zip(*entries)
    act = activation_distances[rows, cols]
    return float(spearmanr(act, counterfactual[rows, cols]).statistic - spearmanr(act, original[rows, cols]).statistic)


@dataclass
class SiteBaseline:
    """Base-model reference for one concept at one site."""

    plane_alpha: float
    plane_weights: np.ndarray
    plane_target_mean: np.ndarray
    plane_feature_mean: np.ndarray
    value_angles_degrees: np.ndarray
    value_centroids: np.ndarray  # uncentered [P, d]
    prompt_activations: np.ndarray  # [P*T, d]


def build_site_baselines(base_activations: np.ndarray) -> list[SiteBaseline]:
    """base_activations: [site, P, T, d] for one concept from the base model (step 0)."""
    baselines = []
    for site_activations in base_activations.astype(np.float64):
        alpha = select_plane_ridge_alpha(site_activations)
        weights, target_mean, feature_mean = fit_circular_probe_on_all_values(site_activations, alpha=alpha)
        centroids = site_activations.mean(axis=1)
        baselines.append(SiteBaseline(
            plane_alpha=alpha, plane_weights=weights, plane_target_mean=target_mean, plane_feature_mean=feature_mean,
            value_angles_degrees=project_to_circle_plane_angles_degrees(centroids, weights, target_mean, feature_mean),
            value_centroids=centroids, prompt_activations=site_activations.reshape(-1, site_activations.shape[-1]),
        ))
    return baselines


def compute_checkpoint_geometry_metrics(
    activations_by_concept: dict[str, np.ndarray],
    site_names: list[str],
    baselines_by_concept: dict[str, list[SiteBaseline]],
) -> dict[str, dict]:
    """Metrics per site and concept for one checkpoint.

    activations_by_concept: {"months": [site, 12, T, d], "days_of_week": [site, 7, T, d]}.
    Every swap arm in SWAP_ARMS is scored on its own concept's activations, for EVERY run, so that
    controls and the other arms provide the noise bands.
    """
    metrics: dict[str, dict] = {}
    for site_index, site_name in enumerate(site_names):
        site_metrics: dict = {}
        for concept, activations in activations_by_concept.items():
            baseline = baselines_by_concept[concept][site_index]
            values = activations[site_index].astype(np.float64)
            num_values = values.shape[0]
            centroids = values.mean(axis=1)
            centered = centered_value_centroids(values)
            angles = project_to_circle_plane_angles_degrees(
                centroids, baseline.plane_weights, baseline.plane_target_mean, baseline.plane_feature_mean
            )
            concept_metrics: dict = {
                "angles_degrees": angles.tolist(),
                "plane_alpha": baseline.plane_alpha,
                "rho_cyclic_all": spearman_rsa(euclidean_distance_matrix(centered), cyclic_distance_matrix(num_values)),
                "pc12_variance": float(sum(describe_top2_pca_of_centroids(centered).explained_variance_ratio_top2)),
                "linear_cka_vs_base": linear_cka(baseline.prompt_activations, values.reshape(-1, values.shape[-1])),
            }
            for arm, (arm_concept, pair, order) in SWAP_ARMS.items():
                if arm_concept != concept:
                    continue
                unmoved = [v for v in range(num_values) if v not in pair]
                concept_metrics[arm] = {
                    "S": swap_score(baseline.value_angles_degrees, angles, pair),
                    "S_per_value": list(swap_fraction_per_month(baseline.value_angles_degrees, angles, pair)),
                    "order_flipped": swapped_pair_order_flipped(baseline.value_angles_degrees, angles, pair),
                    "R": swapped_pair_centroid_distance_ratio(baseline.value_centroids, centroids, pair),
                    "delta_rho_local": local_rsa_difference(centered, pair, order),
                    "rho_cyclic_unmoved_values": spearman_rsa(
                        euclidean_distance_matrix(centered[unmoved]),
                        cyclic_distance_matrix(num_values)[np.ix_(unmoved, unmoved)],
                    ),
                }
            site_metrics[concept] = concept_metrics
        metrics[site_name] = site_metrics
    return metrics


def compute_geometry_metrics_for_run_directory(run_directory) -> list[dict]:
    """Read geometry_step*.npz of one gate run, use step 0 (the base model) as the reference, and write
    geometry_metrics_by_checkpoint.jsonl. Returns the records."""
    import json
    from pathlib import Path

    run_directory = Path(run_directory)
    checkpoint_files = sorted(run_directory.glob("geometry_step*.npz"))
    if not checkpoint_files or not checkpoint_files[0].name.endswith("step00000.npz"):
        raise FileNotFoundError(f"no step-0 geometry file in {run_directory}")
    base = np.load(checkpoint_files[0])
    site_names = [str(s) for s in base["site_names"]]
    baselines = {
        "months": build_site_baselines(base["month_activations"]),
        "days_of_week": build_site_baselines(base["day_activations"]),
    }
    records = []
    with open(run_directory / "geometry_metrics_by_checkpoint.jsonl", "w") as handle:
        for checkpoint_file in checkpoint_files:
            data = np.load(checkpoint_file)
            record = {
                "step": int(checkpoint_file.stem.replace("geometry_step", "")),
                "sites": compute_checkpoint_geometry_metrics(
                    {"months": data["month_activations"], "days_of_week": data["day_activations"]}, site_names, baselines
                ),
            }
            handle.write(json.dumps(record) + "\n")
            records.append(record)
    return records
