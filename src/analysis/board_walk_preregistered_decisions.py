"""Decision rules of pre-registration 02 (docs/preregistration/02_board_manifold_formation.md).

Pure functions over per-checkpoint records; scripts/summarize_board_walk_experiment.py does the I/O.
Section references (Q1-Q3, D1-D4) point to the pre-registration.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.stats import binomtest, fisher_exact

from src.data.board_topologies import list_undirected_edges

SEAM_PARTNER: dict[str, str] = {"cylinder": "mobius", "mobius": "cylinder", "torus": "klein_bottle", "klein_bottle": "torus"}
GLUED_TOPOLOGIES: tuple[str, ...] = ("cylinder", "mobius", "torus", "klein_bottle")

ALL, MAJORITY, NONE = "ALL", "MAJORITY", "NONE"
GEOMETRY_FIRST, SIMULTANEOUS, BEHAVIOUR_FIRST = "GEOMETRY_FIRST", "SIMULTANEOUS", "BEHAVIOUR_FIRST"


# --------------------------------------------------------------------------- steps along training (Q2)

def first_persistent_step(steps: list[int], flags: list[bool]) -> int | None:
    """Smallest checkpoint s with flags true at s and at EVERY later checkpoint; None if false at the last one."""
    if len(steps) != len(flags):
        raise ValueError("steps and flags must have the same length.")
    order = np.argsort(steps)
    result = None
    for index in order[::-1]:
        if not flags[index]:
            break
        result = int(steps[index])
    return result


def first_crossing_step(steps: list[int], flags: list[bool]) -> int | None:
    """Smallest checkpoint with the flag true (no persistence requirement); secondary."""
    true_steps = [int(step) for step, flag in zip(steps, flags) if flag]
    return min(true_steps) if true_steps else None


def accuracy_flags(evaluation_records: list[dict], threshold: float) -> tuple[list[int], list[bool]]:
    """(steps, validation_destination_accuracy >= threshold) per checkpoint."""
    steps = [int(record["step"]) for record in evaluation_records]
    return steps, [record["validation_destination_accuracy"] >= threshold for record in evaluation_records]


def classify_order(formation_step: int | None, accuracy_step: int | None) -> str | None:
    """GEOMETRY_FIRST / SIMULTANEOUS (same checkpoint) / BEHAVIOUR_FIRST; None if either step is undefined."""
    if formation_step is None or accuracy_step is None:
        return None
    if formation_step < accuracy_step:
        return GEOMETRY_FIRST
    if formation_step == accuracy_step:
        return SIMULTANEOUS
    return BEHAVIOUR_FIRST


def log10_lag(formation_step: int | None, accuracy_step: int | None) -> float | None:
    """log10(formation + 1) - log10(accuracy + 1): the lag on the log-spaced checkpoint axis."""
    if formation_step is None or accuracy_step is None:
        return None
    return math.log10(formation_step + 1) - math.log10(accuracy_step + 1)


# --------------------------------------------------------------------------- argmax error types (Q1)

@lru_cache(maxsize=None)
def _edge_set(topology: str, board_size: int) -> frozenset:
    return frozenset(list_undirected_edges(topology, board_size))


def classify_argmax_candidate(own_topology: str, argmax_candidate: str, board_size: int) -> str:
    """correct / gluing_omitted (argmax's edges are a strict subset of own's) / gluing_confused (seam partner) / other."""
    if argmax_candidate == own_topology:
        return "correct"
    if _edge_set(argmax_candidate, board_size) < _edge_set(own_topology, board_size):
        return "gluing_omitted"
    if SEAM_PARTNER.get(own_topology) == argmax_candidate:
        return "gluing_confused"
    return "other"


# --------------------------------------------------------------------------- seeds -> topology

def aggregate_over_seeds(flags: list[bool]) -> str:
    """ALL if every seed passes, MAJORITY if more than half do, else NONE. Invalid or missing seeds count as False."""
    if not flags:
        return NONE
    passed = sum(bool(flag) for flag in flags)
    if passed == len(flags):
        return ALL
    if 2 * passed > len(flags):
        return MAJORITY
    return NONE


def at_least_majority(level: str) -> bool:
    return level in (ALL, MAJORITY)


# --------------------------------------------------------------------------- held-out edges (Q3)

def held_out_edge_inference(
    evaluation_record: dict,
    held_out_directed_edge_records: list[dict],
    num_walks_per_directed_edge: int,
    num_nodes: int,
    edge_accuracy_threshold: float = 0.5,
    class_inferred_fraction: float = 0.5,
    significance_level: float = 0.01,
) -> dict:
    """Per class (seam / non_seam): undirected-edge accuracies, inferred counts and the walk-level binomial test.

    An undirected held-out edge's accuracy is the fraction of its 2 x num_walks_per_directed_edge test walks
    (both directions) whose final argmax is the correct square. The edge is INFERRED if that is >=
    edge_accuracy_threshold. A class is INFERRED if >= class_inferred_fraction of its undirected edges are.
    The walk-level one-sided exact binomial test against chance 1 / num_nodes is reported with the caveat
    that walks sharing an edge are not independent.
    """
    by_directed = evaluation_record["held_out_edge_accuracy_by_directed_edge"]
    undirected: dict[tuple[int, int], dict] = {}
    for record in held_out_directed_edge_records:
        source, destination = int(record["source_node_index"]), int(record["destination_node_index"])
        key = (min(source, destination), max(source, destination))
        entry = undirected.setdefault(key, {"is_seam_crossing": bool(record["is_seam_crossing"]), "directed_accuracies": {}})
        entry["directed_accuracies"][f"{source}->{destination}"] = float(by_directed[f"{source}->{destination}"])

    chance = 1.0 / num_nodes
    result: dict = {"chance_accuracy": chance}
    for class_name, is_seam in (("seam", True), ("non_seam", False)):
        edges = {edge: entry for edge, entry in undirected.items() if entry["is_seam_crossing"] == is_seam}
        if not edges:
            result[class_name] = None
            continue
        edge_records = []
        correct_walks = total_walks = 0
        for edge, entry in sorted(edges.items()):
            directed = list(entry["directed_accuracies"].values())
            accuracy = float(np.mean(directed))
            correct_walks += int(round(sum(directed) * num_walks_per_directed_edge))
            total_walks += len(directed) * num_walks_per_directed_edge
            edge_records.append({
                "edge": list(edge),
                "accuracy": accuracy,
                "directed_accuracies": entry["directed_accuracies"],
                "inferred": accuracy >= edge_accuracy_threshold,
            })
        num_inferred = sum(record["inferred"] for record in edge_records)
        walk_p_value = float(binomtest(correct_walks, total_walks, chance, alternative="greater").pvalue)
        result[class_name] = {
            "num_edges": len(edge_records),
            "num_inferred": num_inferred,
            "inferred": num_inferred >= class_inferred_fraction * len(edge_records),
            "walk_accuracy": correct_walks / total_walks,
            "num_walks": total_walks,
            "walk_binomial_p_value_vs_chance": walk_p_value,
            "walk_level_above_chance": walk_p_value <= significance_level,
            "edges": edge_records,
        }
    return result


# --------------------------------------------------------------------------- experiment-level outcomes

def classify_q1_outcome(per_topology: dict[str, dict]) -> str:
    """Pre-registered Q1 outcome (D1). ``per_topology[t]`` has keys:

    valid_level, global_level, seam_level (None for flat_grid), argmax_gluing_omitted_majority (bool),
    related_level. Levels are ALL / MAJORITY / NONE over seeds.
    Checked in order: E, A, B, C, D, F, else M.
    """
    topologies = list(per_topology)
    glued = [topology for topology in topologies if topology in GLUED_TOPOLOGIES]
    if any(not at_least_majority(per_topology[topology]["valid_level"]) for topology in topologies):
        return "E"
    if all(per_topology[t]["global_level"] == ALL for t in topologies) and all(per_topology[t]["seam_level"] == ALL for t in glued):
        return "A"
    global_majority = all(at_least_majority(per_topology[t]["global_level"]) for t in topologies)
    if global_majority and all(at_least_majority(per_topology[t]["seam_level"]) for t in glued):
        return "B"
    if global_majority and any(per_topology[t]["seam_level"] == NONE for t in glued):
        return "C"
    flat_ok = "flat_grid" not in per_topology or at_least_majority(per_topology["flat_grid"]["global_level"])
    if flat_ok and sum(bool(per_topology[t]["argmax_gluing_omitted_majority"]) for t in glued) >= 2:
        return "D"
    if sum(not at_least_majority(per_topology[t]["related_level"]) for t in topologies) >= 3:
        return "F"
    return "M"


def classify_q2_outcome(orders: list[str | None], minimum_models: int = 6, significance_level: float = 0.05) -> dict:
    """Pooled two-sided exact sign test of GEOMETRY_FIRST vs BEHAVIOUR_FIRST over models with both steps defined (D2)."""
    defined = [order for order in orders if order is not None]
    counts = {name: defined.count(name) for name in (GEOMETRY_FIRST, SIMULTANEOUS, BEHAVIOUR_FIRST)}
    non_tied = counts[GEOMETRY_FIRST] + counts[BEHAVIOUR_FIRST]
    p_value = float(binomtest(counts[GEOMETRY_FIRST], non_tied, 0.5).pvalue) if non_tied else None
    if len(defined) < minimum_models:
        outcome = "INSUFFICIENT"
    elif 2 * counts[SIMULTANEOUS] >= len(defined):
        outcome = "CONCURRENT"
    elif p_value is not None and p_value < significance_level:
        outcome = "GEOMETRY_PRECEDES" if counts[GEOMETRY_FIRST] > counts[BEHAVIOUR_FIRST] else "BEHAVIOUR_PRECEDES"
    else:
        outcome = "NO_CONSISTENT_ORDER"
    return {"outcome": outcome, "num_models_with_both_steps": len(defined), "counts": counts, "sign_test_p_value": p_value}


def classify_q3_outcome(per_topology: dict[str, dict]) -> dict:
    """D3. ``per_topology[t]`` has non_seam_level and seam_level (None for flat_grid)."""
    topologies = list(per_topology)
    glued = [topology for topology in topologies if topology in GLUED_TOPOLOGIES]
    non_seam_count = sum(at_least_majority(per_topology[t]["non_seam_level"]) for t in topologies)
    seam_count = sum(at_least_majority(per_topology[t]["seam_level"]) for t in glued)
    return {
        "infers_non_seam_edges": non_seam_count >= max(1, len(topologies) - 1),
        "infers_seam_edges": bool(glued) and seam_count >= max(1, len(glued) - 1),
        "num_topologies_non_seam_at_least_majority": non_seam_count,
        "num_glued_topologies_seam_at_least_majority": seam_count,
    }


def seam_vs_non_seam_fisher_test(seam_inferred: list[bool], non_seam_inferred: list[bool]) -> dict | None:
    """Pooled two-sided Fisher exact test on undirected-edge INFERRED rates (glued topologies only; secondary)."""
    if not seam_inferred or not non_seam_inferred:
        return None
    table = [
        [sum(seam_inferred), len(seam_inferred) - sum(seam_inferred)],
        [sum(non_seam_inferred), len(non_seam_inferred) - sum(non_seam_inferred)],
    ]
    odds_ratio, p_value = fisher_exact(table)
    return {
        "table_[inferred,not]_by_[seam,non_seam]": table,
        "seam_rate": table[0][0] / len(seam_inferred),
        "non_seam_rate": table[1][0] / len(non_seam_inferred),
        "odds_ratio": float(odds_ratio) if np.isfinite(odds_ratio) else None,
        "p_value": float(p_value),
    }
