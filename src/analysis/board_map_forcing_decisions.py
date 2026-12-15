"""Decision rules added by pre-registration 07 (board map-forcing) on top of pre-registration 02's
(src/analysis/board_walk_preregistered_decisions.py, which stay unchanged and are reused).

  section 4.7  LOCATION-SELECTED: a location site is SELECTED at the final checkpoint by pre-registration 02's rule AND
               its margin beats the same model's step-0 margin: dM = M_final - M_step0 > 0 with a PAIRED node-bootstrap
               lower bound > 0 (the same resampled squares at both checkpoints). Seam analogue: the seam-pair
               difference, same pairing. Secondary.
  section 4.8  mid-path test: pre-registration 02's edge / class rules on the mid-path test's per-edge accuracies.
  section 4.10 Q4 paired contrast with the dense (pre-registration 02) twin: two-sided exact sign test over pairs (ties
               excluded); secondary exact McNemar test over paired undirected edges; the k = 1 restriction uses the
               per-edge single-move counts of the sparse evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binomtest

from src.analysis.board_representation_geometry import (
    _cached_geodesic_distance_matrix,
    _percentile_interval,
    _standardized_ranks,
    representation_distance_matrix,
)
from src.analysis.board_walk_preregistered_decisions import held_out_edge_inference

INCREASES, DECREASES, NO_CONSISTENT_CHANGE = (
    "MAP_FORCING_INCREASES", "MAP_FORCING_DECREASES", "NO_CONSISTENT_PAIRED_CHANGE",
)


# --------------------------------------------------------------------------- section 4.7: step-0-corrected location criterion

@dataclass
class PairedStep0Difference:
    statistic: str  # "global_margin" or "seam_difference"
    final_value: float
    step0_value: float
    difference: float  # final - step 0
    bootstrap_lower: float
    bootstrap_upper: float
    confidence_level: float
    num_bootstrap_resamples: int

    def to_dict(self) -> dict:
        return asdict(self)


def _margin(distance_values: np.ndarray, geodesic_values: np.ndarray, own_index: int) -> float:
    rhos = _standardized_ranks(distance_values) @ _standardized_ranks(geodesic_values, axis=1).T
    return float(rhos[own_index] - np.delete(rhos, own_index).max())


def paired_step0_margin_difference(
    final_representations: np.ndarray,
    step0_representations: np.ndarray,
    board_size: int,
    own_topology: str,
    candidate_topologies: tuple[str, ...],
    num_bootstrap_resamples: int = 1000,
    confidence_level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> PairedStep0Difference:
    """dM = margin(final) - margin(step 0), with the paired node bootstrap of pre-registration 07 section 4.7.

    The margin is pre-registration 02's (rho_own - max other rho, Spearman, upper-triangle pairs). Each resample draws
    the 64 squares with replacement once and computes both margins on those squares (pairs of a square with its own
    copy dropped), so the interval is for the paired difference.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    candidates = tuple(candidate_topologies)
    own_index = candidates.index(own_topology)
    final_distances = representation_distance_matrix(final_representations)
    step0_distances = representation_distance_matrix(step0_representations)
    num_nodes = final_distances.shape[0]
    rows, cols = np.triu_indices(num_nodes, k=1)
    geodesics = np.stack([_cached_geodesic_distance_matrix(topology, board_size) for topology in candidates])
    final_margin = _margin(final_distances[rows, cols], geodesics[:, rows, cols], own_index)
    step0_margin = _margin(step0_distances[rows, cols], geodesics[:, rows, cols], own_index)
    differences = np.empty(num_bootstrap_resamples)
    for resample in range(num_bootstrap_resamples):
        sampled = rng.integers(0, num_nodes, size=num_nodes)
        nodes_a, nodes_b = sampled[rows], sampled[cols]
        keep = nodes_a != nodes_b
        nodes_a, nodes_b = nodes_a[keep], nodes_b[keep]
        geodesic_values = geodesics[:, nodes_a, nodes_b]
        differences[resample] = (_margin(final_distances[nodes_a, nodes_b], geodesic_values, own_index)
                                 - _margin(step0_distances[nodes_a, nodes_b], geodesic_values, own_index))
    lower, upper = _percentile_interval(differences, confidence_level)
    return PairedStep0Difference("global_margin", final_margin, step0_margin, final_margin - step0_margin,
                                 lower, upper, confidence_level, num_bootstrap_resamples)


def paired_step0_seam_difference(
    final_representations: np.ndarray,
    step0_representations: np.ndarray,
    board_size: int,
    own_topology: str,
    partner_topology: str,
    num_bootstrap_resamples: int = 1000,
    confidence_level: float = 0.95,
    rng: np.random.Generator | None = None,
) -> PairedStep0Difference:
    """The seam-pair difference (rho_own - rho_partner on the differing pairs) at final minus at step 0, paired
    bootstrap; a resampled pair is kept if its squares differ and its geodesic distance differs between the gluings."""
    rng = np.random.default_rng(0) if rng is None else rng
    final_distances = representation_distance_matrix(final_representations)
    step0_distances = representation_distance_matrix(step0_representations)
    num_nodes = final_distances.shape[0]
    rows, cols = np.triu_indices(num_nodes, k=1)
    geodesics = np.stack([_cached_geodesic_distance_matrix(own_topology, board_size),
                          _cached_geodesic_distance_matrix(partner_topology, board_size)])
    differs = geodesics[0] != geodesics[1]

    def seam_difference(distances: np.ndarray, nodes_a: np.ndarray, nodes_b: np.ndarray) -> float:
        rhos = _standardized_ranks(distances[nodes_a, nodes_b]) @ _standardized_ranks(geodesics[:, nodes_a, nodes_b], axis=1).T
        return float(rhos[0] - rhos[1])

    mask = differs[rows, cols]
    final_value = seam_difference(final_distances, rows[mask], cols[mask])
    step0_value = seam_difference(step0_distances, rows[mask], cols[mask])
    differences = np.empty(num_bootstrap_resamples)
    for resample in range(num_bootstrap_resamples):
        sampled = rng.integers(0, num_nodes, size=num_nodes)
        nodes_a, nodes_b = sampled[rows], sampled[cols]
        keep = (nodes_a != nodes_b) & differs[nodes_a, nodes_b]
        nodes_a, nodes_b = nodes_a[keep], nodes_b[keep]
        differences[resample] = (np.nan if nodes_a.size < 3 else
                                 seam_difference(final_distances, nodes_a, nodes_b) - seam_difference(step0_distances, nodes_a, nodes_b))
    lower, upper = _percentile_interval(differences, confidence_level)
    return PairedStep0Difference("seam_difference", final_value, step0_value, final_value - step0_value,
                                 lower, upper, confidence_level, num_bootstrap_resamples)


def step0_corrected_selected(selected_at_final: bool, paired: PairedStep0Difference) -> bool:
    """Section 4.7: SELECTED at the final checkpoint AND the paired step-0 difference > 0 with lower bound > 0."""
    return bool(selected_at_final and paired.difference > 0 and paired.bootstrap_lower > 0)


# --------------------------------------------------------------------------- sections 4.8 and 4.10: held-out tests

def mid_path_inference(evaluation_record: dict, held_out_directed_edge_records: list[dict], num_walks_per_directed_edge: int,
                       num_nodes: int, **rule) -> dict:
    """Pre-registration 02's held_out_edge_inference applied to the mid-path test (section 4.8)."""
    remapped = {"held_out_edge_accuracy_by_directed_edge": evaluation_record["held_out_mid_path_edge_accuracy_by_directed_edge"]}
    return held_out_edge_inference(remapped, held_out_directed_edge_records, num_walks_per_directed_edge, num_nodes, **rule)


def single_move_inference(evaluation_record: dict, held_out_directed_edge_records: list[dict],
                          edge_accuracy_threshold: float = 0.5, class_inferred_fraction: float = 0.5) -> dict:
    """INFERRED per undirected edge using only its final-move test walks with k = 1 (the scored step is exactly
    pre-registration 02's test step); an edge with no k = 1 walk is not inferred (accuracy None)."""
    counts = evaluation_record["held_out_edge_run_length_1_correct_and_total_by_directed_edge"]
    undirected: dict[tuple[int, int], dict] = {}
    for record in held_out_directed_edge_records:
        source, destination = int(record["source_node_index"]), int(record["destination_node_index"])
        entry = undirected.setdefault((min(source, destination), max(source, destination)),
                                      {"is_seam_crossing": bool(record["is_seam_crossing"]), "correct": 0, "total": 0})
        correct, total = counts[f"{source}->{destination}"]
        entry["correct"] += int(correct)
        entry["total"] += int(total)
    result = {}
    for class_name, is_seam in (("seam", True), ("non_seam", False)):
        edges = [{"edge": list(edge), "num_walks": entry["total"],
                  "accuracy": entry["correct"] / entry["total"] if entry["total"] else None,
                  "inferred": bool(entry["total"]) and entry["correct"] / entry["total"] >= edge_accuracy_threshold}
                 for edge, entry in sorted(undirected.items()) if entry["is_seam_crossing"] == is_seam]
        if not edges:
            result[class_name] = None
            continue
        num_inferred = sum(edge["inferred"] for edge in edges)
        result[class_name] = {"num_edges": len(edges), "num_inferred": num_inferred,
                              "inferred": num_inferred >= class_inferred_fraction * len(edges), "edges": edges}
    return result


def count_inferred_edges(inference: dict) -> int:
    return sum(inference[class_name]["num_inferred"] for class_name in ("seam", "non_seam") if inference.get(class_name))


def inferred_flags_by_edge(inference: dict) -> dict[tuple[int, int], bool]:
    return {tuple(edge["edge"]): bool(edge["inferred"]) for class_name in ("seam", "non_seam") if inference.get(class_name)
            for edge in inference[class_name]["edges"]}


def paired_sign_test(differences: list[float | None], significance_level: float = 0.05) -> dict:
    """Q4 (D4): two-sided exact sign test over pairs, ties (0) and missing (None) excluded."""
    defined = [d for d in differences if d is not None]
    increases, decreases = sum(d > 0 for d in defined), sum(d < 0 for d in defined)
    non_tied = increases + decreases
    p_value = float(binomtest(increases, non_tied, 0.5).pvalue) if non_tied else None
    if p_value is not None and p_value < significance_level:
        outcome = INCREASES if increases > decreases else DECREASES
    else:
        outcome = NO_CONSISTENT_CHANGE
    return {"outcome": outcome, "num_pairs": len(defined), "increases": increases, "decreases": decreases,
            "ties": len(defined) - non_tied, "sign_test_p_value": p_value, "significance_level": significance_level}


def exact_mcnemar_test(sparse_flags: list[bool], dense_flags: list[bool]) -> dict:
    """Secondary Q4 test over paired edges: two-sided exact binomial test on the discordant pairs."""
    if len(sparse_flags) != len(dense_flags):
        raise ValueError("paired flag lists must have the same length")
    only_sparse = sum(s and not d for s, d in zip(sparse_flags, dense_flags))
    only_dense = sum(d and not s for s, d in zip(sparse_flags, dense_flags))
    discordant = only_sparse + only_dense
    return {"num_pairs": len(sparse_flags), "inferred_only_sparse": only_sparse, "inferred_only_dense": only_dense,
            "p_value": float(binomtest(only_sparse, discordant, 0.5).pvalue) if discordant else None,
            "caveat": "anti-conservative: edges of one model are not independent"}
