"""Per-checkpoint 2-D PCA / MDS / UMAP coordinates (+ per-checkpoint metrics) for videos and the explorer page.

The coordinates come from exactly the embedding code of the static figures
(`src/analysis/plot_manifold_embeddings.py`: `_embed_cyclic`, `_embed_board`; seed 0, each checkpoint embedded on
its own). One difference, for animation: every frame is Procrustes-aligned (rotation/reflection, no scaling) to the
PREVIOUS checkpoint's aligned frame, so consecutive frames are directly comparable. The static trajectory grids align
every panel to step 0 instead. This module is descriptive; nothing in it enters a pre-registered decision.

Output (one JSON per run) - see `export_gate_run` (GPT-2 calendar runs, pre-registrations 01 and 09),
`export_board_run` (board models, 02 and 07), `export_board_distance_supervision_run` (board models also trained to
output distances, 14), `export_modular_arithmetic_run` (mod-13 number tokens, 04) and
`export_board_lora_run` (board walks fine-tuned into GPT-2 small, 10) for the exact fields. Every export is of RAW activations (`"activation_space": "raw_activations"`).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from src.analysis.circular_geometry_metrics import centered_value_centroids
from src.analysis.manifold_embeddings import procrustes_align_to_reference
from src.analysis.plot_manifold_embeddings import _embed_board, _embed_cyclic
from src.data.board_topologies import list_seam_crossing_edges, list_undirected_edges
from src.data.calendar_prompt_templates import CONCEPT_NAMES
from src.data.generate_gate_calendar_arithmetic_dataset import SWAP_ARMS

GATE_PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7, pre-registration 01 Amendment 6
GATE_ACTIVATION_KEY_BY_CONCEPT = {"months": "month_activations", "days_of_week": "day_activations"}
PRIMARY_ARM_BY_CONCEPT = {"months": "april_august", "days_of_week": "tuesday_friday"}
BOARD_SITES = ("blocks.0.hook_resid_pre", "blocks.0.hook_resid_post", "blocks.1.hook_resid_post")
BOARD_SITE_LABELS = {"blocks.0.hook_resid_pre": "embedding", "blocks.0.hook_resid_post": "after layer 1",
                     "blocks.1.hook_resid_post": "after layer 2"}
METHODS = ("pca", "mds", "umap")
# board experiments trained on the sparse-observation (map-forcing) walks: their evaluation has the mid-path test
BOARD_EXPERIMENTS_WITH_MID_PATH_TEST = ("board_map_forcing", "board_distance_supervision")
GATE_RUN_NAME = re.compile(r"^(?P<phase>[a-z_0-9]+)__(?P<condition>[A-Za-z0-9-]+)__(?P<target>[a-z_]+)__seed(?P<seed>\d+)$")


def _rounded(array: np.ndarray, decimals: int = 4) -> list:
    return np.round(np.asarray(array, dtype=np.float64), decimals).tolist()


def sequentially_aligned(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Center the first frame; Procrustes-align each later frame to the previous ALIGNED frame (no scaling)."""
    if not frames:
        return []
    aligned = [np.asarray(frames[0], dtype=np.float64) - np.asarray(frames[0], dtype=np.float64).mean(axis=0)]
    for frame in frames[1:]:
        aligned.append(procrustes_align_to_reference(aligned[-1], frame, allow_reflection=True))
    return aligned


def _fidelity_dict(fidelity) -> dict:
    """Fidelity of one frame; the picture RSAs are named after the embedding's dimension (rsa_2d_* or rsa_3d_*)."""
    dimension = f"{getattr(fidelity, 'embedding_dimensions', 2)}d"
    return {
        "trustworthiness": fidelity.trustworthiness,
        "stress_1": fidelity.stress_1,
        f"rsa_{dimension}_vs_full": fidelity.rsa_to_original,
        f"rsa_{dimension}_vs_reference": fidelity.rsa_embedding_to_reference,
        "rsa_full_vs_reference": fidelity.rsa_original_to_reference,
    }


EMBEDDING_DIMENSIONS = (2, 3)  # 2-D entries keep the "<site or view>|<method>" key; 3-D entries add "|3d"
DECIMALS_BY_DIMENSION = {2: 4, 3: 3}  # 3-D coordinates are rounded further to keep the files small


def embedding_key(prefix: str, method: str, dimensions: int) -> str:
    return f"{prefix}|{method}" if dimensions == 2 else f"{prefix}|{method}|{dimensions}d"


# --------------------------------------------------------------------------- gate (GPT-2 calendar runs)

def gate_run_concepts(run_name: str) -> list[str]:
    target = GATE_RUN_NAME.match(run_name).group("target")
    if target in SWAP_ARMS:
        return [SWAP_ARMS[target][0]]
    if target in GATE_ACTIVATION_KEY_BY_CONCEPT:
        return [target]
    return ["months", "days_of_week"]  # all_concepts (unrelated-data controls)


def _gate_step_metrics(behaviour: dict, geometry: dict, concept: str, arm: str) -> dict:
    site = geometry.get("sites", {}).get(GATE_PRIMARY_SITE, {}).get(concept, {})
    pair = site.get(arm, {})
    s_per_value = pair.get("S_per_value") or [None, None]
    return {
        "counterfactual_test_exact_match": behaviour.get(f"exact_match__cf_test__{arm}__answer_differs_from_true_order"),
        "counterfactual_validation_exact_match": behaviour.get(
            f"exact_match__cf_validation__{arm}__answer_differs_from_true_order"),
        "real_calendar_test_exact_match": behaviour.get("exact_match__true_test"),
        "wikitext_perplexity": behaviour.get("wikitext2_validation_perplexity"),
        "train_loss": behaviour.get("mean_train_loss_since_last_checkpoint"),
        "swap_score_S": pair.get("S"),
        "swap_fraction_first": s_per_value[0],
        "swap_fraction_second": s_per_value[1],
        "order_flipped": pair.get("order_flipped"),
        "distance_ratio_R": pair.get("R"),
        "delta_rho_local": pair.get("delta_rho_local"),
        "cyclic_fit_unmoved": pair.get("rho_cyclic_unmoved_values"),
        "cyclic_fit_all": site.get("rho_cyclic_all"),
        "cka_vs_base": site.get("linear_cka_vs_base"),
        "pc12_variance": site.get("pc12_variance"),
    }


def _read_jsonl_by_step(path: Path) -> dict[int, dict]:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {record["step"]: record for record in records}


def export_gate_run(geometry_directory: Path, synced_run_directory: Path, views=("centroids", "prompts"),
                    methods=METHODS, seed: int = 0, dimensions=EMBEDDING_DIMENSIONS, experiment: str = "gate") -> dict:
    """geometry_directory: geometry_step*.npz of one gate run (full files, or the layer-7 slices of
    scripts/download_gate_dense_timing_layer7_activations_from_modal_volume.py); synced_run_directory:
    data/gate_runs/<run>/. ``experiment``: "gate" (pre-registration 01) or "gate_dense_timing" (pre-registration 09:
    the same runs re-trained with dense, uneven checkpoints; same fields). Embeddings are keyed "<view>|<method>"
    (2-D) and "<view>|<method>|3d" (3-D)."""
    run_name = synced_run_directory.name
    parsed = GATE_RUN_NAME.match(run_name).groupdict()
    files = sorted(geometry_directory.glob("geometry_step*.npz"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    steps = [int(re.search(r"(\d+)", path.stem).group(1)) for path in files]
    concepts = gate_run_concepts(run_name)
    activations = {concept: [] for concept in concepts}
    for path in files:
        with np.load(path) as data:
            names = [str(n) for n in data["site_names"]]
            index = names.index(GATE_PRIMARY_SITE)
            for concept in concepts:
                activations[concept].append(np.array(data[GATE_ACTIVATION_KEY_BY_CONCEPT[concept]][index], dtype=np.float64))
    behaviour = _read_jsonl_by_step(synced_run_directory / "behaviour_by_checkpoint.jsonl")
    geometry = _read_jsonl_by_step(synced_run_directory / "geometry_metrics_by_checkpoint.jsonl")
    complete = json.loads((synced_run_directory / "run_complete.json").read_text())
    target = parsed["target"]

    concept_payloads = {}
    for concept in concepts:
        arm = target if target in SWAP_ARMS else PRIMARY_ARM_BY_CONCEPT[concept]
        highlight = list(SWAP_ARMS[target][1]) if target in SWAP_ARMS else []
        embeddings = {}
        for view in views:
            for method in methods:
                for n_components in dimensions:
                    frames, fidelities, value_index = [], [], None
                    for points in activations[concept]:
                        view_points = centered_value_centroids(points) if view == "centroids" else points
                        coordinates, value_index, _, fidelity = _embed_cyclic(view_points, method, seed, None, n_components)
                        frames.append(coordinates)
                        fidelities.append(_fidelity_dict(fidelity))
                    embeddings[embedding_key(view, method, n_components)] = {
                        "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                        "fidelity": fidelities,
                        "value_index": None if view == "centroids" else value_index.tolist(),
                    }
        concept_payloads[concept] = {
            "labels": list(CONCEPT_NAMES[concept]),
            "highlight_pair": highlight,
            "metrics_arm": arm,
            "metrics": [_gate_step_metrics(behaviour.get(step, {}), geometry.get(step, {}), concept, arm) for step in steps],
            "embeddings": embeddings,
        }
    return {
        "experiment": experiment,
        "activation_space": "raw_activations",
        "run": run_name,
        "condition": parsed["condition"],
        "target": target,
        "seed": int(parsed["seed"]),
        "site": GATE_PRIMARY_SITE,
        "site_label": "L7",
        "steps": steps,
        "best_step": complete.get("best_step"),
        "final_step": complete.get("final_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "concepts": concept_payloads,
    }


# --------------------------------------------------------------------------- gate runs in SAE / BSF space (03)

# pre-registration 03: featurizer kind -> representation space (decision 10); the PRIMARY capture support (section 4.2)
FEATURIZER_REPRESENTATION_SPACE = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}
FEATURIZER_SUPPORT = "statistical"
FEATURIZER_GEOMETRY_DIRECTORY = "featurizer_space_geometry"


def featurizer_chain_of_gate_run(decision: dict, run_name: str) -> tuple[str, dict]:
    """The pre-registration 03 checkpoint chain (RQ4, GPT-2) whose featurizers were fitted on this gate run."""
    for chain_id, chain in decision["rq4"]["gpt2"]["chains"].items():
        if chain.get("gate_run") == run_name:
            return chain_id, chain
    raise KeyError(f"pre-registration 03 fitted no featurizer chain on {run_name}")


def _featurizer_step_metrics(link_point: dict, metrics_record: dict, concept: str) -> dict:
    swap = link_point.get(f"swap_{FEATURIZER_SUPPORT}") or {}
    s_per_value = swap.get("S_per_value") or [None, None]
    restricted = metrics_record[concept]["geometry"].get(f"restricted_to_{FEATURIZER_SUPPORT}_support", {})
    return {
        "featurizer_swap_score_S": swap.get("S"),
        "featurizer_swap_fraction_first": s_per_value[0],
        "featurizer_swap_fraction_second": s_per_value[1],
        "featurizer_order_flipped": swap.get("order_flipped"),
        "featurizer_cyclic_fit_all": restricted.get("rho_cyclic"),
        "circle_present_raw": link_point.get("circle_present_raw"),
        "circle_present_featurizer_selected_units": link_point.get(f"circle_present_restricted_{FEATURIZER_SUPPORT}"),
        "circle_present_full_reconstruction": link_point.get("circle_present_full_reconstruction"),
        "units_to_90pct_capture": link_point.get(f"U90_{FEATURIZER_SUPPORT}"),  # 65 = not reached within 64 units
        "support_overlap_with_step0": link_point.get(f"support_stability_{FEATURIZER_SUPPORT}"),
        "heldout_reconstruction_fvu": link_point.get("heldout_fvu"),
        "concept_prompt_fvu": metrics_record[concept].get("fvu_on_concept_prompts"),
    }


def export_gate_featurizer_space_run(featurizer_results_directory: Path, decision_path: Path, synced_run_directory: Path,
                                     kind: str, views=("centroids", "prompts"), methods=METHODS, seed: int = 0,
                                     dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """One gate run (pre-registration 01) seen through the SAE or BSF of pre-registration 03 (``kind``: batchtopk_sae
    or vanilla_bsf). Each point is the L7 activation of a calendar prompt reconstructed from ONLY the featurizer's
    selected units for that concept (the statistical 90% support, at most 64 units), exactly the arrays the
    pre-registered featurizer-space swap metrics were computed on (``featurizer_space_geometry/<label>.npz``).

    Checkpoints: step 0 (the base model under the base featurizer) and every link of the run's chain (one featurizer
    per checkpoint, warm-started from the previous one). Link metrics are read from the pre-registration 03 decision;
    step 0 is computed with the same functions (its featurizer-space swap score is 0 by construction). Same embedding
    and alignment as ``export_gate_run``; same payload fields, plus the featurizer ones."""
    from src.analysis.sae_vs_bsf_preregistered_decision import (
        build_featurizer_space_base_plane,
        featurizer_space_swap_metrics,
        geometry_support_is_empty,
        trajectory_point,
    )

    if kind not in FEATURIZER_REPRESENTATION_SPACE:
        raise ValueError(f"unknown featurizer kind {kind!r}; expected one of {sorted(FEATURIZER_REPRESENTATION_SPACE)}")
    run_name = synced_run_directory.name
    parsed = GATE_RUN_NAME.match(run_name).groupdict()
    decision = json.loads(Path(decision_path).read_text())
    chain_id, chain = featurizer_chain_of_gate_run(decision, run_name)
    level = int(decision["sparsity"]["selected_active_blocks"])
    base_label = f"base__{kind}__l{level}__seed0"
    links = chain["links_by_kind"][kind]
    labels = [base_label] + [link["label"] for link in links]
    steps = [0] + [int(link["step"]) for link in links]
    root = Path(featurizer_results_directory)
    metrics_records = {label: json.loads((root / "manifold_metrics" / f"{label}.json").read_text()) for label in labels}
    arrays = {}
    for label in labels:
        with np.load(root / FEATURIZER_GEOMETRY_DIRECTORY / f"{label}.npz") as data:
            arrays[label] = {key: np.array(data[key]) for key in data.files}

    behaviour = _read_jsonl_by_step(synced_run_directory / "behaviour_by_checkpoint.jsonl")
    geometry = _read_jsonl_by_step(synced_run_directory / "geometry_metrics_by_checkpoint.jsonl")
    complete = json.loads((synced_run_directory / "run_complete.json").read_text())
    target = parsed["target"]
    base_fit = json.loads((root / "fits" / f"{base_label}.json").read_text())

    concept_payloads = {}
    for concept in gate_run_concepts(run_name):
        key = f"{concept}__{FEATURIZER_SUPPORT}"
        empty = [label for label in labels if geometry_support_is_empty(arrays[label], concept, FEATURIZER_SUPPORT)]
        if empty:
            raise ValueError(f"{run_name} {kind} {concept}: empty {FEATURIZER_SUPPORT} support at {empty} (no picture)")
        arm = target if target in SWAP_ARMS else PRIMARY_ARM_BY_CONCEPT[concept]
        highlight = list(SWAP_ARMS[target][1]) if target in SWAP_ARMS else []
        # step 0: the base featurizer on the base model, with the pre-registered functions (S = 0 by construction)
        base_point = trajectory_point(base_fit, metrics_records[base_label], metrics_records[base_label], concept)
        plane = build_featurizer_space_base_plane(arrays[base_label][key])
        base_point[f"swap_{FEATURIZER_SUPPORT}"] = featurizer_space_swap_metrics(plane, arrays[base_label][key],
                                                                                 SWAP_ARMS[arm][1])
        points_by_step = [base_point] + [link["concepts"][concept] for link in links]
        metrics = []
        for step, label, point in zip(steps, labels, points_by_step):
            row = _gate_step_metrics(behaviour.get(step, {}), geometry.get(step, {}), concept, arm)
            row.update(_featurizer_step_metrics(point, metrics_records[label], concept))
            metrics.append(row)
        embeddings = {}
        for view in views:
            for method in methods:
                for n_components in dimensions:
                    frames, fidelities, value_index = [], [], None
                    for label in labels:
                        points = np.asarray(arrays[label][key], dtype=np.float64)
                        view_points = centered_value_centroids(points) if view == "centroids" else points
                        coordinates, value_index, _, fidelity = _embed_cyclic(view_points, method, seed, None, n_components)
                        frames.append(coordinates)
                        fidelities.append(_fidelity_dict(fidelity))
                    embeddings[embedding_key(view, method, n_components)] = {
                        "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                        "fidelity": fidelities,
                        "value_index": None if view == "centroids" else value_index.tolist(),
                    }
        concept_payloads[concept] = {
            "labels": list(CONCEPT_NAMES[concept]),
            "highlight_pair": highlight,
            "metrics_arm": arm,
            "metrics": metrics,
            "embeddings": embeddings,
        }
    return {
        "experiment": "gate",
        "activation_space": FEATURIZER_REPRESENTATION_SPACE[kind],
        "featurizer": kind,
        "featurizer_support": FEATURIZER_SUPPORT,
        "featurizer_active_units": level,
        "featurizer_labels": labels,
        "featurizer_chain": chain_id,
        "source": "pre-registration 03 (results/sae_vs_bsf_decision); points = L7 raw activations reconstructed from "
                  "the featurizer's selected units only",
        "run": run_name,
        "condition": parsed["condition"],
        "target": target,
        "seed": int(parsed["seed"]),
        "site": GATE_PRIMARY_SITE,
        "site_label": "L7",
        "steps": steps,
        "best_step": complete.get("best_step"),
        "final_step": complete.get("final_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "concepts": concept_payloads,
    }


# --------------------------------------------------------------------------- dense gate runs in SAE / BSF space (11)

DENSE_FEATURIZER_CONFIGS = {"sae_k48_owt": "sae_batchtopk", "bsf3_l16_owt": "bsf_vanilla"}  # pre-registration 08 winners
DENSE_FEATURIZER_STEPS = tuple(range(0, 201, 10))


def export_gate_dense_featurizer_space_run(results_root: Path, synced_run_directory: Path, config_id: str,
                                           circles_path: Path | None = None, views=("centroids", "prompts"),
                                           methods=METHODS, seed: int = 0, dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """One pre-registration 09 dense run seen through a pre-registration 08 winner (pre-registration 11): the L7
    month activations reconstructed from the link's statistical S90 at every checkpoint 0-200 (step 0 = the shared
    base-model link). Metrics: the featurizer-space swap readout, raw S and behaviour of the run, and (if
    ``circles_path`` exists) the local circle tests in both spaces. Same payload fields as ``export_gate_run``."""
    from src.analysis.featurizer_space_dense_timing_decision import BASE_MODEL_RUN, link_label

    if config_id not in DENSE_FEATURIZER_CONFIGS:
        raise ValueError(f"unknown configuration {config_id!r}; expected one of {sorted(DENSE_FEATURIZER_CONFIGS)}")
    space = DENSE_FEATURIZER_CONFIGS[config_id]
    run_name = synced_run_directory.name
    parsed = GATE_RUN_NAME.match(run_name).groupdict()
    concept = "months"
    arm = parsed["target"] if parsed["target"] in SWAP_ARMS else PRIMARY_ARM_BY_CONCEPT[concept]
    root = Path(results_root)
    circles = json.loads(Path(circles_path).read_text())["results"] if circles_path and Path(circles_path).exists() else {}
    behaviour = _read_jsonl_by_step(synced_run_directory / "behaviour_by_checkpoint.jsonl")
    geometry = _read_jsonl_by_step(synced_run_directory / "geometry_metrics_by_checkpoint.jsonl")
    complete = json.loads((synced_run_directory / "run_complete.json").read_text())
    points, metrics, labels = [], [], []
    for step in DENSE_FEATURIZER_STEPS:
        label = link_label(config_id, BASE_MODEL_RUN if step == 0 else run_name, step)
        with np.load(root / "featurizer_space_geometry" / f"{label}.npz") as data:
            points.append(np.asarray(data["months__statistical"], dtype=np.float64))
            support = [int(u) for u in data["support_units__months__statistical"]]
        readout = json.loads((root / "swap_metrics" / f"{label}.json").read_text())["months"]["statistical"]
        s_per_value = readout.get("S_per_value") or [None, None]
        row = _gate_step_metrics(behaviour.get(step, {}), geometry.get(step, {}), concept, arm)
        circle_feat = circles.get(f"{space}|statistical|{run_name}|{step}", {})
        circle_raw = circles.get(f"raw_activations|{run_name}|{step}", {})
        row.update({
            "featurizer_swap_score_S": readout.get("S"), "featurizer_swap_fraction_first": s_per_value[0],
            "featurizer_swap_fraction_second": s_per_value[1], "featurizer_order_flipped": readout.get("order_flipped"),
            "featurizer_cyclic_fit_all": circle_feat.get("rho_cyclic"),
            "circle_present_raw": circle_raw.get("circle_present"),
            "circle_present_featurizer_selected_units": circle_feat.get("circle_present"),
            "circle_present_full_reconstruction": None,
            "units_to_90pct_capture": readout.get("link_units_to_threshold"),  # None: 90% not reached within 256
            "selected_units": len(support), "capture_plateau": readout.get("link_capture_plateau"),
            "support_overlap_with_step0": None, "heldout_reconstruction_fvu": None, "concept_prompt_fvu": None,
        })
        metrics.append(row)
        labels.append(label)
    embeddings = {}
    for view in views:
        for method in methods:
            for n_components in dimensions:
                frames, fidelities, value_index = [], [], None
                for values in points:
                    view_points = centered_value_centroids(values) if view == "centroids" else values
                    coordinates, value_index, _, fidelity = _embed_cyclic(view_points, method, seed, None, n_components)
                    frames.append(coordinates)
                    fidelities.append(_fidelity_dict(fidelity))
                embeddings[embedding_key(view, method, n_components)] = {
                    "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                    "fidelity": fidelities,
                    "value_index": None if view == "centroids" else value_index.tolist(),
                }
    return {
        "experiment": "gate_dense_timing",
        "activation_space": space,
        "featurizer": config_id,
        "featurizer_support": "statistical",
        "featurizer_labels": labels,
        "source": "pre-registration 11 (pre-registration 08 winners, one link per dense checkpoint, warm-started from the "
                  "base fit); points = L7 raw activations reconstructed from the link's selected units only",
        "run": run_name,
        "condition": parsed["condition"],
        "target": parsed["target"],
        "seed": int(parsed["seed"]),
        "site": GATE_PRIMARY_SITE,
        "site_label": "L7",
        "steps": list(DENSE_FEATURIZER_STEPS),
        "best_step": complete.get("best_step"),
        "final_step": complete.get("final_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "concepts": {concept: {"labels": list(CONCEPT_NAMES[concept]),
                               "highlight_pair": list(SWAP_ARMS[parsed["target"]][1]) if parsed["target"] in SWAP_ARMS else [],
                               "metrics_arm": arm, "metrics": metrics, "embeddings": embeddings}},
    }


# --------------------------------------------------------------------------- board models

def export_board_run(run_directory: Path, per_model_summary_path: Path | None, sites=BOARD_SITES, methods=METHODS,
                     seed: int = 0, experiment: str = "board", dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """``experiment``: "board" (pre-registration 02) or "board_map_forcing" (pre-registration 07; same fields, plus the
    mid-path held-out accuracy in the metrics). Embeddings are keyed "<site>|<method>" (2-D) and "<site>|<method>|3d".
    "board_distance_supervision" (pre-registration 14) goes through ``export_board_distance_supervision_run``, which
    calls this function for the pictures and the walk accuracies."""
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    topology, board_size = metadata["topology"], int(metadata["board_size"])
    files = sorted((run_directory / "node_representations").glob("step_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    steps = [int(path.stem.split("_")[1]) for path in files]
    points_by_site = {site: [] for site in sites}
    for path in files:
        with np.load(path) as data:
            for site in sites:
                points_by_site[site].append(np.array(data[f"site::{site}"], dtype=np.float64))
    evaluations = _read_jsonl_by_step(run_directory / "evaluation_records.jsonl")
    rsa_by_step = {}
    summary = {}
    if per_model_summary_path is not None and per_model_summary_path.exists():
        summary = json.loads(per_model_summary_path.read_text())
        rsa_by_step = {entry["step"]: entry for entry in summary.get("primary_site_by_checkpoint", [])}

    embeddings = {}
    for site in sites:
        for method in methods:
            for n_components in dimensions:
                frames, fidelities, skipped = [], [], []
                for step, points in zip(steps, points_by_site[site]):
                    if not np.all(np.isfinite(points)):
                        skipped.append(step)
                        frames.append(None)
                        fidelities.append(None)
                        continue
                    coordinates, fidelity = _embed_board(points, topology, board_size, method, seed, None, n_components)
                    frames.append(coordinates)
                    fidelities.append(_fidelity_dict(fidelity))
                present = [frame for frame in frames if frame is not None]
                aligned = iter(sequentially_aligned(present))
                embeddings[embedding_key(site, method, n_components)] = {
                    "frames": [None if frame is None else _rounded(next(aligned), DECIMALS_BY_DIMENSION[n_components])
                               for frame in frames],
                    "fidelity": fidelities,
                    "skipped_steps": skipped,
                }

    def step_metrics(step: int) -> dict:
        evaluation = evaluations.get(step, {})
        rsa = rsa_by_step.get(step, {})
        global_rsa = rsa.get("global", {})
        seam = rsa.get("seam") or {}
        return {
            "validation_accuracy": evaluation.get("validation_destination_accuracy"),
            "held_out_accuracy": evaluation.get("held_out_edge_accuracy"),
            "held_out_seam_accuracy": evaluation.get("held_out_seam_edge_accuracy"),
            "held_out_non_seam_accuracy": evaluation.get("held_out_non_seam_edge_accuracy"),
            "rho_own_board": (global_rsa.get("rho_by_candidate") or {}).get(topology),
            "rho_by_candidate": global_rsa.get("rho_by_candidate"),
            "margin": global_rsa.get("margin"),
            "margin_lower": global_rsa.get("margin_bootstrap_lower"),
            "own_board_selected": rsa.get("selected"),
            "seam_difference": seam.get("difference"),
            "seam_selected": rsa.get("seam_selected"),
            **({"held_out_mid_path_accuracy": evaluation.get("held_out_mid_path_edge_accuracy")}
               if experiment in BOARD_EXPERIMENTS_WITH_MID_PATH_TEST else {}),
        }

    q2 = summary.get("q2", {})
    return {
        "experiment": experiment,
        "activation_space": "raw_activations",
        "run": run_directory.name,
        "topology": topology,
        "seed": int(metadata["seed"]),
        "board_size": board_size,
        "steps": steps,
        "sites": list(sites),
        "site_labels": {site: BOARD_SITE_LABELS.get(site, site) for site in sites},
        "edges": [list(edge) for edge in list_undirected_edges(topology, board_size)],
        "seam_edges": [list(edge) for edge in list_seam_crossing_edges(topology, board_size)],
        "held_out_edges": metadata.get("held_out_undirected_edges", []),
        "formation_step": q2.get("formation_step"),
        "accuracy_step": q2.get("accuracy_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "metrics": [step_metrics(step) for step in steps],
        "embeddings": embeddings,
    }


# --------------------------------------------------------------------------- board models trained on distances (14)

BOARD_DISTANCE_SUPERVISION_EXPERIMENT = "board_distance_supervision"
BOARD_DISTANCE_SUPERVISION_RUN_NAME = re.compile(
    r"^(?P<topology>flat_grid|cylinder|mobius|torus|klein_bottle)__(?P<metric>uniform|curved)__"
    r"(?P<arm>leak_free|all_pairs)__seed(?P<seed>\d+)$")
BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE = "blocks.0.hook_resid_pre"  # pre-registration 14: the embedding site
BOARD_DISTANCE_SUPERVISION_FINAL_STEP = 20000  # the only checkpoint the pre-registered rules are applied at
DISTANCE_PAIR_CLASSES = ("trained_ordinary", "ordinary_held_out", "held_out_dependent")
FLIPPED_SEAM_TOPOLOGIES = ("mobius", "klein_bottle")
SUMMARY_AGREEMENT_TOLERANCE = 1e-9
EXPLORATORY_BEFORE_FINAL_STEP = ("pre-registered at the final checkpoint only (pre-registration 14, section 4); "
                                 "at every earlier checkpoint these numbers are exploratory")


def walks_only_run_name(topology: str, seed: int) -> str:
    """The pre-registration 07 run every distance-trained model is paired with (same walks, held-out edges, seed)."""
    return f"{topology}_seed{int(seed)}"


def _ordered_pair_class_labels(distance_metadata: dict, num_nodes: int) -> np.ndarray:
    """[V, V] object array: the pair class of every ordered pair of different squares (None on the diagonal)."""
    labels = np.full((num_nodes, num_nodes), None, dtype=object)
    for class_name in DISTANCE_PAIR_CLASSES:
        for first, second in distance_metadata["pair_classes"][class_name]:
            labels[first, second] = labels[second, first] = class_name
    return labels


def _left_right_seam_move_accuracy(evaluation: dict, left_right_seam_held_out_edges: list[list[int]],
                                   inferred_threshold: float = 0.5) -> dict:
    """Held-out moves across the LEFT-RIGHT seam only (pre-registration 14, Q2 item 4): the mean accuracy over the
    held-out LR seam edges (an edge's accuracy = the mean of its two directions, pre-registration 07's per-edge rule)
    and how many of them are INFERRED (accuracy >= 0.5). None when no LR seam edge is held out."""
    by_directed = evaluation.get("held_out_edge_accuracy_by_directed_edge") or {}
    accuracies = []
    for first, second in left_right_seam_held_out_edges:
        directed = [by_directed.get(f"{first}->{second}"), by_directed.get(f"{second}->{first}")]
        if any(value is None for value in directed):
            return {"accuracy": None, "num_inferred": None}
        accuracies.append(float(np.mean(directed)))
    if not accuracies:
        return {"accuracy": None, "num_inferred": None}
    return {"accuracy": float(np.mean(accuracies)), "num_inferred": int(sum(a >= inferred_threshold for a in accuracies))}


def _seam_closure_point(points: np.ndarray, topology: str, board_size: int, held_out_edges: list) -> dict:
    from src.analysis.board_distance_supervision_metrics import left_right_seam_closure

    if not np.all(np.isfinite(points)):
        return {"mean_ratio_true": None, "mean_ratio_other": None, "seam_closed": None}
    closure = left_right_seam_closure(points, topology, board_size, held_out_edges)
    return {"mean_ratio_true": closure["mean_ratio_true"], "mean_ratio_other": closure["mean_ratio_other"],
            "seam_closed": closure["seam_closed"]}


def _walks_only_reference(walks_only_run_directory: Path | None, steps: list[int], topology: str, board_size: int,
                          held_out_edges: list, left_right_seam_held_out_edges: list, own_distances: np.ndarray) -> dict | None:
    """Per-checkpoint numbers of the paired walks-only (A0) model, measured exactly like the distance-trained model's
    (same functions, same held-out edges, the same board distances). None if the A0 run is not on disk or its
    checkpoints or held-out edges differ."""
    from src.analysis.board_distance_supervision_metrics import rsa_against_distance_matrix

    if walks_only_run_directory is None or not (walks_only_run_directory / "node_representations").is_dir():
        return None
    metadata = json.loads((walks_only_run_directory / "dataset_metadata.json").read_text())
    if sorted(map(sorted, metadata.get("held_out_undirected_edges", []))) != sorted(map(sorted, held_out_edges)):
        return None
    files = {int(path.stem.split("_")[1]): path for path in (walks_only_run_directory / "node_representations").glob("step_*.npz")}
    if sorted(files) != list(steps):
        return None
    evaluations = _read_jsonl_by_step(walks_only_run_directory / "evaluation_records.jsonl")
    metrics = []
    for step in steps:
        with np.load(files[step]) as data:
            points = np.array(data[f"site::{BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE}"], dtype=np.float64)
        evaluation = evaluations.get(step, {})
        seam = _seam_closure_point(points, topology, board_size, held_out_edges)
        metrics.append({
            "validation_accuracy": evaluation.get("validation_destination_accuracy"),
            "held_out_lr_seam_accuracy": _left_right_seam_move_accuracy(evaluation, left_right_seam_held_out_edges)["accuracy"],
            "held_out_non_seam_accuracy": evaluation.get("held_out_non_seam_edge_accuracy"),
            "rho_own_board": rsa_against_distance_matrix(points, own_distances) if np.all(np.isfinite(points)) else None,
            "seam_mean_ratio_true": seam["mean_ratio_true"],
        })
    return {"run": walks_only_run_directory.name, "experiment": "board_map_forcing", "arm_code": "A0", "metrics": metrics}


def _preregistered_labels(summary: dict, topology: str, arm: str) -> dict:
    """The final-checkpoint labels of one model, copied from its pre-registered per-model summary (never recomputed)."""
    validity = summary["validity"]
    accuracy = summary["distance_accuracy_by_pair_class"]
    q2_q5, q3, q4 = summary["q2_q5"], summary.get("q3"), summary.get("q4")
    closure, moves = q2_q5["seam_closure"], q2_q5["lr_seam_moves_inferred"]
    is_q2_model = arm == "all_pairs" and topology in FLIPPED_SEAM_TOPOLOGIES  # rule Q2: arm A2, mobius and klein_bottle
    margin = q2_q5.get("secondary_margin_criterion") or {}
    labels = {
        "final_step": summary["final_step"],
        "validity": {
            "status": validity["status"], "label": validity["label"],
            "walk_validation_accuracy": validity["walk_validation_destination_accuracy"],
            "ordinary_held_out_within_one_bin_accuracy": validity["ordinary_held_out_within_one_bin_accuracy"],
            "trained_pairs_within_one_bin_accuracy": validity["trained_pairs_within_one_bin_accuracy"],
            "ordinary_held_out_exact_bin_accuracy": accuracy["ordinary_held_out"]["exact_bin_accuracy"],
        },
        "own_board_rho": summary["own_board_rho"],
        "seam": {
            "status": "pre-registered, primary (Q2)" if is_q2_model else "pre-registered, descriptive (Q5)",
            "q2_outcome": q2_q5["outcome"] if is_q2_model else None,
            "seam_closed": q2_q5["seam_closed"], "lr_seam_moves_inferred": q2_q5["moves_inferred"],
            "num_held_out_lr_seam_edges": moves["num_edges"], "num_held_out_lr_seam_edges_inferred": moves["num_inferred"],
            "mean_ratio_true": closure["mean_ratio_true"], "mean_ratio_other": closure["mean_ratio_other"],
            "criterion_i": closure["criterion_i_mean_ratio_true_within_limit"], "criterion_ii": closure["criterion_ii"],
            "max_mean_ratio_true": closure["max_mean_ratio_true"],
        },
        "margin": {"status": margin.get("status"), "margin": margin.get("margin"), "selected": margin.get("selected"),
                   "argmax_candidate": margin.get("argmax_candidate")},
        "q3": None, "q4": None,
    }
    if q3:
        labels["q3"] = {
            "status": q3["status"], "labels": q3["labels"],
            "by_sub_label": {name: {"denominator": entry["denominator"], "num_ambiguous": entry["num_ambiguous"],
                                    "fractions": entry["fractions"]}
                             for name, entry in q3["by_sub_label"].items() if name in q3["labels"]},
        }
    if q4:
        paired = q4["paired_log_ratio"]
        labels["q4"] = {
            "status": paired["status"], "label": paired["label"], "paired_uniform_run": paired["paired_uniform_run"],
            "spearman_rho": (paired.get("statistic") or {}).get("spearman_rho"),
            "rsa_curved_minus_uniform": q4["secondary_rsa_curved_minus_uniform"]["difference"],
            "old_single_model_rho": q4["descriptive_old_single_model_statistic"]["spearman_rho"],
        }
    return labels


def export_board_distance_supervision_run(run_directory: Path, per_model_summary_path: Path | None,
                                          walks_only_run_directory: Path | None = None, sites=BOARD_SITES, methods=METHODS,
                                          seed: int = 0, dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """One board model also trained to output distances (pre-registration 14):
    ``<topology>__<metric>__<arm>__seed<k>/``. The pictures, ``edges``, ``seam_edges`` and the walk accuracies are
    those of ``export_board_run`` (same fields, so the explorer draws the run the same way). Added:

    - ``metric``, ``arm``, ``arm_code``, ``edge_length_profile``, ``edge_lengths``, ``left_right_seam_edges`` and
      ``held_out_left_right_seam_edges`` (the edges rule Q2 is about);
    - per checkpoint, in ``metrics``: own-board rho at the embedding site against this board's own distances (curved
      distances on a curved board; the pre-registered Q1 statistic at the final checkpoint), rho against the five
      uniform boards (the run's geometry_metrics.jsonl), held-out moves across the left-right seam (mean accuracy and
      the number of edges inferred), distance accuracy per pair class (exact bin from the evaluation record;
      within one bin, rule RV's statistic, from the saved predictions) and the left-right seam ratios at the held-out
      seam edges (``left_right_seam_closure`` on the saved square embeddings);
    - ``walks_only_reference``: the paired walks-only (A0) model of pre-registration 07 measured the same way
      (``walks_only_run_directory``; None if absent);
    - ``summary``: the final-checkpoint labels copied from the pre-registered per-model summary
      (``per_model_summary_path``; None if absent). The exporter stops if its own final-checkpoint numbers disagree
      with that summary.

    Only the final checkpoint is pre-registered; every earlier checkpoint is exploratory (``metrics_status``)."""
    from src.analysis.board_distance_supervision_metrics import (
        distance_accuracy_by_pair_class,
        left_right_seam_edges_with_other_gluing_partners,
        rsa_against_distance_matrix,
    )
    from src.data.board_edge_lengths_and_distance_queries import distance_to_bin

    parsed = BOARD_DISTANCE_SUPERVISION_RUN_NAME.match(run_directory.name)
    if parsed is None:
        raise ValueError(f"not a distance-supervised board run directory name: {run_directory.name}")
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    distance_metadata = metadata["distance_supervision"]
    topology, board_size, run_seed = metadata["topology"], int(metadata["board_size"]), int(metadata["seed"])
    metric, arm = distance_metadata["metric"], distance_metadata["arm"]
    for key, found in (("topology", topology), ("metric", metric), ("arm", arm), ("seed", str(run_seed))):
        if parsed[key] != found:
            raise ValueError(f"{run_directory}: directory name says {key} = {parsed[key]!r}, its metadata {found!r}")

    payload = export_board_run(run_directory, None, sites=sites, methods=methods, seed=seed,
                               experiment=BOARD_DISTANCE_SUPERVISION_EXPERIMENT, dimensions=dimensions)
    steps = payload["steps"]
    held_out_edges = metadata["held_out_undirected_edges"]
    left_right_seam = [sorted(int(node) for node in record["true_edge"])
                       for record in left_right_seam_edges_with_other_gluing_partners(topology, board_size)]
    held_out_keys = {tuple(sorted(edge)) for edge in held_out_edges}
    held_out_left_right_seam = [edge for edge in left_right_seam if tuple(edge) in held_out_keys]

    num_nodes = board_size * board_size
    own_distances = np.asarray(distance_metadata["d_true"], dtype=np.float64)
    bin_width = float(distance_metadata["bin_width"])
    true_bins = distance_to_bin(own_distances, bin_width, int(distance_metadata["num_bins"]))
    pair_classes = _ordered_pair_class_labels(distance_metadata, num_nodes)
    off_diagonal = ~np.eye(num_nodes, dtype=bool)
    evaluations = _read_jsonl_by_step(run_directory / "evaluation_records.jsonl")
    geometry = _read_jsonl_by_step(run_directory / "geometry_metrics.jsonl")

    for step, row in zip(steps, payload["metrics"]):
        evaluation = evaluations.get(step, {})
        with np.load(run_directory / "node_representations" / f"step_{step:06d}.npz") as data:
            points = np.array(data[f"site::{BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE}"], dtype=np.float64)
        seam = _seam_closure_point(points, topology, board_size, held_out_edges)
        moves = _left_right_seam_move_accuracy(evaluation, held_out_left_right_seam)
        recorded = evaluation.get("distance_by_pair_class") or {}
        within_one = {}
        predictions_path = run_directory / "distance_predictions" / f"step_{step:06d}.npz"
        if predictions_path.exists():
            with np.load(predictions_path) as data:
                predicted = np.asarray(data["predicted_bin"], dtype=np.int64)
            by_class = distance_accuracy_by_pair_class(predicted[off_diagonal], true_bins[off_diagonal],
                                                       pair_classes[off_diagonal], bin_width=bin_width)
            within_one = {name: by_class.get(name, {}).get("within_one_bin_accuracy") for name in DISTANCE_PAIR_CLASSES}
        uniform_rho = ((geometry.get(step, {}).get("by_site") or {}).get(BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE) or {}
                       ).get("rsa_model_selection")
        row.update({
            "rho_own_board": rsa_against_distance_matrix(points, own_distances) if np.all(np.isfinite(points)) else None,
            "rho_by_candidate": uniform_rho,  # against the five UNIFORM boards (point estimates of the run)
            "held_out_lr_seam_accuracy": moves["accuracy"],
            "held_out_lr_seam_edges_inferred": moves["num_inferred"],
            **{f"distance_exact_bin__{name}": (recorded.get(name) or {}).get("exact_bin_accuracy")
               for name in (*DISTANCE_PAIR_CLASSES, "held_out_dependent__lr_seam")},
            **{f"distance_within_one_bin__{name}": within_one.get(name) for name in DISTANCE_PAIR_CLASSES},
            "seam_mean_ratio_true": seam["mean_ratio_true"],
            "seam_mean_ratio_other": seam["mean_ratio_other"],
            "seam_closed": seam["seam_closed"],
            "preregistered_checkpoint": step == BOARD_DISTANCE_SUPERVISION_FINAL_STEP,
        })

    summary = None
    if per_model_summary_path is not None and per_model_summary_path.exists():
        record = json.loads(per_model_summary_path.read_text())
        summary = _preregistered_labels(record, topology, arm)
        if summary["final_step"] in steps:  # the exporter's own numbers must be the pre-registered ones there
            final = payload["metrics"][steps.index(summary["final_step"])]
            for name, ours, theirs in (("own-board rho", final["rho_own_board"], summary["own_board_rho"]),
                                       ("mean ratio_true", final["seam_mean_ratio_true"], summary["seam"]["mean_ratio_true"]),
                                       ("LR seam edges inferred", final["held_out_lr_seam_edges_inferred"],
                                        summary["seam"]["num_held_out_lr_seam_edges_inferred"] if held_out_left_right_seam else None)):
                if (ours is None) != (theirs is None) or (ours is not None and abs(ours - theirs) > SUMMARY_AGREEMENT_TOLERANCE):
                    raise ValueError(f"{run_directory}: {name} at step {summary['final_step']} is {ours} here but {theirs} "
                                     f"in the pre-registered summary {per_model_summary_path}")

    payload.update({
        "metric": metric,
        "arm": arm,
        "arm_code": {"leak_free": "A1", "all_pairs": "A2"}[arm],
        "edge_length_profile": distance_metadata["profile"],
        "edge_lengths": {"vertical": distance_metadata["edge_lengths"]["v"],
                         "horizontal_by_row": distance_metadata["edge_lengths"]["h_r"]},
        "num_unordered_pairs_by_class": distance_metadata["num_unordered_pairs_by_class"],
        "primary_site": BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE,
        "left_right_seam_edges": left_right_seam,
        "held_out_left_right_seam_edges": held_out_left_right_seam,
        "metrics_status": EXPLORATORY_BEFORE_FINAL_STEP,
        "walks_only_run": walks_only_run_name(topology, run_seed),
        "walks_only_reference": _walks_only_reference(walks_only_run_directory, steps, topology, board_size, held_out_edges,
                                                      held_out_left_right_seam, own_distances),
        "summary": summary,
    })
    return payload


# --------------------------------------------------------------------------- map-forcing boards in SAE / BSF space

BOARD_FEATURIZER_SITE = "blocks.0.hook_resid_pre"  # pre-registration 03 Amendment 2 item 2: the embedding site
BOARD_FEATURIZER_KINDS = {"batchtopk_sae": "sae_batchtopk", "vanilla_bsf": "bsf_vanilla"}


def export_board_featurizer_space_run(run_directory: Path, featurizer_model_directory: Path, kind: str,
                                      per_model_summary_path: Path | None = None, active_blocks: int = 8,
                                      methods=METHODS, seed: int = 0, dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """One map-forcing board model (pre-registration 07) seen through its SAE or BSF of pre-registration 03 Amendment 2:
    at every checkpoint, the 64 square representations at the embedding site (node_representations/) rebuilt from ONLY
    the units of that checkpoint's fit selected for the board (its statistical S90; featurizer seed 0, the selected l).
    Metrics: the behaviour of the run, and the board geometry of the rebuilt squares from the fit's own record
    (pre-registration 03's board metrics: rho per candidate board, margin, own board / gluing selected). Same payload
    fields as ``export_board_run`` (one site), so the explorer draws it the same way."""
    import torch

    from src.analysis.featurizer_manifold_metrics import encode_to_unit_codes, reconstruct_from_unit_codes
    from src.featurizers.training import load_featurizer_from_state

    if kind not in BOARD_FEATURIZER_KINDS:
        raise ValueError(f"unknown featurizer kind {kind!r}")
    space = BOARD_FEATURIZER_KINDS[kind]
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    topology, board_size = metadata["topology"], int(metadata["board_size"])
    files = sorted((run_directory / "node_representations").glob("step_*.npz"), key=lambda p: int(p.stem.split("_")[1]))
    steps = [int(path.stem.split("_")[1]) for path in files]
    evaluations = _read_jsonl_by_step(run_directory / "evaluation_records.jsonl")
    summary = json.loads(per_model_summary_path.read_text()) if per_model_summary_path and per_model_summary_path.exists() else {}
    points, metrics = [], []
    for step, path in zip(steps, files):
        name = f"step_{int(step):06d}__{space}__l{int(active_blocks)}__fseed0"
        record = json.loads((featurizer_model_directory / "trajectory" / f"{name}.json").read_text())
        state = torch.load(featurizer_model_directory / "featurizer_states" / f"{name}.pt", weights_only=False, map_location="cpu")
        featurizer, normalizer, _ = load_featurizer_from_state(state, "cpu")
        capture = record["manifold_metrics"]["capture"]["statistical"]
        selected = [int(u) for u in capture["selected_units"]]
        count = capture.get("units_to_threshold")
        units = selected[: int(count)] if count is not None else selected
        with np.load(path) as data:
            nodes = np.asarray(data[f"site::{BOARD_FEATURIZER_SITE}"], dtype=np.float32)
        codes = encode_to_unit_codes(featurizer, normalizer, nodes)
        points.append(reconstruct_from_unit_codes(featurizer, normalizer, codes, units))
        geometry = record["manifold_metrics"]["geometry"]
        restricted = geometry.get("restricted_to_statistical_support", {})
        raw = geometry.get("raw", {})
        seam = restricted.get("seam_pair") or {}
        evaluation = evaluations.get(step, {})
        metrics.append({
            "validation_accuracy": evaluation.get("validation_destination_accuracy"),
            "held_out_accuracy": evaluation.get("held_out_edge_accuracy"),
            "held_out_seam_accuracy": evaluation.get("held_out_seam_edge_accuracy"),
            "held_out_non_seam_accuracy": evaluation.get("held_out_non_seam_edge_accuracy"),
            "held_out_mid_path_accuracy": evaluation.get("held_out_mid_path_edge_accuracy"),
            "rho_own_board": (restricted.get("rho_by_candidate") or {}).get(topology),
            "rho_by_candidate": restricted.get("rho_by_candidate"),
            "margin": restricted.get("margin"),
            "margin_lower": restricted.get("margin_bootstrap_lower"),
            "own_board_selected": restricted.get("own_topology_selected"),
            "own_gluing_selected": restricted.get("own_gluing_selected"),
            "seam_difference": seam.get("difference") if isinstance(seam, dict) else None,
            "raw_rho_own_board": (raw.get("rho_by_candidate") or {}).get(topology),
            "raw_own_board_selected": raw.get("own_topology_selected"),
            "selected_units": len(units), "units_to_90pct_capture": count,
            "heldout_reconstruction_fvu": (record.get("heldout_reconstruction") or {}).get("fvu"),
        })
    embeddings = {}
    for method in methods:
        for n_components in dimensions:
            frames, fidelities = [], []
            for values in points:
                coordinates, fidelity = _embed_board(np.asarray(values, dtype=np.float64), topology, board_size, method, seed,
                                                     None, n_components)
                frames.append(coordinates)
                fidelities.append(_fidelity_dict(fidelity))
            embeddings[embedding_key(BOARD_FEATURIZER_SITE, method, n_components)] = {
                "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                "fidelity": fidelities, "skipped_steps": [],
            }
    q2 = summary.get("q2", {})
    return {
        "experiment": "board_map_forcing",
        "activation_space": space,
        "featurizer": kind,
        "featurizer_support": "statistical",
        "featurizer_active_blocks": int(active_blocks),
        "source": "pre-registration 03 Amendment 2 (one fit per checkpoint, cold start, featurizer seed 0); points = the 64 "
                  "square representations at the embedding site rebuilt from the fit's selected units only",
        "run": run_directory.name,
        "topology": topology,
        "seed": int(metadata["seed"]),
        "board_size": board_size,
        "steps": steps,
        "sites": [BOARD_FEATURIZER_SITE],
        "site_labels": {BOARD_FEATURIZER_SITE: BOARD_SITE_LABELS.get(BOARD_FEATURIZER_SITE, BOARD_FEATURIZER_SITE)},
        "edges": [list(edge) for edge in list_undirected_edges(topology, board_size)],
        "seam_edges": [list(edge) for edge in list_seam_crossing_edges(topology, board_size)],
        "held_out_edges": metadata.get("held_out_undirected_edges", []),
        "formation_step": q2.get("formation_step"),
        "accuracy_step": q2.get("accuracy_step"),
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "metrics": metrics,
        "embeddings": embeddings,
    }


# --------------------------------------------------------------------------- modular arithmetic (pre-registration 04)

MODULAR_RUN_NAME = re.compile(r"^(?P<phase>[a-z_0-9]+?)__(?P<arm>mod13|plain_addition|scrambled_table)__"
                              r"(?P<method>lora\d+|full)__seed(?P<seed>\d+)$")
MODULAR_PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7, pre-registration 04 section 3.3
MODULAR_SITES = (MODULAR_PRIMARY_SITE, "blocks.0.hook_resid_pre")
MODULAR_SITE_LABELS = {"blocks.6.hook_resid_post": "L7", "blocks.0.hook_resid_pre": "embedding"}
# PRIMARY family (task-context operand prompts, 16 per value) and the secondary neutral family (24 contexts per value)
MODULAR_ACTIVATION_KEY_BY_FAMILY = {"task_context": "number_activations_task_context", "neutral": "number_activations"}
MODULAR_NUMBER_VALUES = 13
MODULAR_TRAINED_EXACT = "exact_match__trained_facts__test_frames"  # the validity metric
MODULAR_HELD_OUT_EXACT_BY_STRATUM = {"wrap": "exact_match__held_out_facts__train_frames__sum_wraps",
                                     "no_wrap": "exact_match__held_out_facts__train_frames__sum_does_not_wrap"}


def ring_order_edges(num_values: int = MODULAR_NUMBER_VALUES) -> list[list[int]]:
    """0-1, 1-2, ..., 11-12 and the wrap 12-0: the ring of step size 1 (addition mod 13)."""
    return [[value, (value + 1) % num_values] for value in range(num_values)]


def line_order_edges(num_values: int = MODULAR_NUMBER_VALUES) -> list[list[int]]:
    """0-1, ..., 11-12: the plain-addition order (the number line; no wrap)."""
    return [[value, value + 1] for value in range(num_values - 1)]


def _modular_geometry_record(record: dict, site: str, family: str) -> dict:
    """Pre-registered statistics at L7 (`primary_site__<family>`, with R1 / R2 / RING_PRESENT and the bootstrap
    interval) or point estimates at any other site (`all_sites__<family>`)."""
    if site == record.get("primary_site", MODULAR_PRIMARY_SITE) and f"primary_site__{family}" in record:
        source = record[f"primary_site__{family}"]
    else:
        source = record.get(f"all_sites__{family}", {}).get(site, {})
    by_step_size = source.get("rho_ring_by_step_size") or {}
    return {
        "max_ring_rho": source.get("max_ring_rho"),
        "best_ring_step_size": source.get("best_ring_step_size_rsa"),
        "rho_ring_step_size_1": by_step_size.get("1"),
        "rho_number_line": source.get("rho_number_line"),
        "ring_minus_line": source.get("ring_minus_line"),
        "ring_minus_line_ci_low": source.get("ring_minus_line_ci_low"),
        "ring_minus_line_ci_high": source.get("ring_minus_line_ci_high"),
        "ring_rsa_permutation_p": source.get("ring_rsa_permutation_p"),
        "ring_present": source.get("RING_PRESENT"),
        "wrap_closure_ratio": source.get("wrap_closure_ratio"),
        "min_probe_error_degrees": source.get("min_probe_error_degrees"),
    }


def _modular_behaviour_record(record: dict) -> dict:
    return {
        "trained_exact": record.get(MODULAR_TRAINED_EXACT),
        "held_out_exact": record.get("exact_match__held_out_facts__train_frames"),
        "held_out_exact_wrap": record.get(MODULAR_HELD_OUT_EXACT_BY_STRATUM["wrap"]),
        "held_out_exact_no_wrap": record.get(MODULAR_HELD_OUT_EXACT_BY_STRATUM["no_wrap"]),
        "held_out_wrap_answered_plain_sum": record.get("top1_is_plain_sum__held_out_facts__train_frames__sum_wraps"),
        "wikitext_perplexity": record.get("wikitext2_validation_perplexity"),
        "train_loss": record.get("mean_train_loss_since_last_checkpoint"),
    }


def export_modular_arithmetic_run(run_directory: Path, sites=MODULAR_SITES, views=("centroids", "prompts"),
                                  methods=METHODS, families=("task_context",), seed: int = 0,
                                  dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """run_directory: data/modular_arithmetic_runs/<phase>__<arm>__<method>__seed<k>/ (geometry_step*.npz at the 19
    anchor checkpoints, behaviour_by_checkpoint.jsonl, geometry_metrics_by_checkpoint.jsonl, run_summary.json).

    Points: the 13 number tokens 0..12 at the operand position of the task-context prompts (the PRIMARY family;
    `families` can add "neutral"). Embeddings are keyed "<family>|<site>|<view>|<method>" (2-D) and "...|3d" (3-D).
    Metrics are per checkpoint of the logs (all 46, `metric_steps`), so the chart is denser than the pictures
    (`steps`, the checkpoints with activations)."""
    parsed = MODULAR_RUN_NAME.match(run_directory.name)
    if parsed is None:
        raise ValueError(f"not a modular-arithmetic run directory name: {run_directory.name}")
    files = sorted(run_directory.glob("geometry_step*.npz"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not files:
        raise FileNotFoundError(f"{run_directory}: no geometry_step*.npz")
    steps = [int(re.search(r"(\d+)", path.stem).group(1)) for path in files]
    points = {(family, site): [] for family in families for site in sites}
    for path in files:
        with np.load(path) as data:
            names = [str(n) for n in data["site_names"]]
            if "number_values" in data.files and [int(v) for v in data["number_values"]] != list(range(MODULAR_NUMBER_VALUES)):
                raise ValueError(f"{path}: number values are not 0..12")
            for family in families:
                array = data[MODULAR_ACTIVATION_KEY_BY_FAMILY[family]]
                for site in sites:
                    points[(family, site)].append(np.array(array[names.index(site)], dtype=np.float64))

    embeddings = {}
    for (family, site), per_checkpoint in points.items():
        for view in views:
            for method in methods:
                for n_components in dimensions:
                    frames, fidelities, value_index = [], [], None
                    for activations in per_checkpoint:
                        view_points = centered_value_centroids(activations) if view == "centroids" else activations
                        coordinates, value_index, _, fidelity = _embed_cyclic(view_points, method, seed, None, n_components)
                        frames.append(coordinates)
                        fidelities.append(_fidelity_dict(fidelity))
                    embeddings[embedding_key(f"{family}|{site}|{view}", method, n_components)] = {
                        "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                        "fidelity": fidelities,
                        "value_index": None if view == "centroids" else value_index.tolist(),
                    }

    behaviour = _read_jsonl_by_step(run_directory / "behaviour_by_checkpoint.jsonl")
    geometry = _read_jsonl_by_step(run_directory / "geometry_metrics_by_checkpoint.jsonl")
    metric_steps = sorted(set(behaviour) | set(geometry))
    summary_path = run_directory / "run_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary_fields = ("final_step", "valid", "ring_at_final", "generalized_at_final", "formation_step", "accuracy_step",
                      "generalization_step", "held_out_still_rising_at_end")
    return {
        "experiment": "modular_arithmetic",
        "activation_space": "raw_activations",
        "run": run_directory.name,
        "arm": parsed["arm"],
        "method": parsed["method"],
        "seed": int(parsed["seed"]),
        "families": list(families),
        "sites": list(sites),
        "site_labels": {site: MODULAR_SITE_LABELS.get(site, site) for site in sites},
        "labels": [str(value) for value in range(MODULAR_NUMBER_VALUES)],
        "ring_order_edges": ring_order_edges(),
        "line_order_edges": line_order_edges(),
        "steps": steps,
        "metric_steps": metric_steps,
        "summary": {field: summary.get(field) for field in summary_fields},
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "behaviour": [_modular_behaviour_record(behaviour.get(step, {})) for step in metric_steps],
        "geometry": {family: {site: [_modular_geometry_record(geometry.get(step, {}), site, family) for step in metric_steps]
                              for site in sites} for family in families},
        "embeddings": embeddings,
    }


# --------------------------------------------------------------------------- board maps on GPT-2 (pre-registration 10)

BOARD_LORA_RUN_NAME = re.compile(r"^(?P<phase>[a-z_0-9]+?)__(?P<topology>flat_grid|cylinder|mobius|torus|klein_bottle)__"
                                 r"(?P<method>lora\d+|full)__seed(?P<seed>\d+)$")
BOARD_LORA_PRIMARY_SITE = "blocks.6.hook_resid_post"  # L7, pre-registration 10 section 3.2
BOARD_LORA_EMBEDDING_SITE = "blocks.0.hook_resid_pre"  # pre-registration 07's primary site
BOARD_LORA_SITES = (BOARD_LORA_EMBEDDING_SITE, BOARD_LORA_PRIMARY_SITE, "blocks.10.hook_resid_post")
BOARD_LORA_SITE_LABELS = {"blocks.0.hook_resid_pre": "embedding", "blocks.6.hook_resid_post": "L7",
                          "blocks.10.hook_resid_post": "L11"}
BOARD_LORA_REPRESENTATION = "square_walk_context"  # the pre-registered square representation (02 / 07's definition)
BOARD_CANDIDATE_TOPOLOGIES = ("flat_grid", "cylinder", "mobius", "torus", "klein_bottle")
BOARD_SEAM_PARTNER = {"cylinder": "mobius", "mobius": "cylinder", "torus": "klein_bottle", "klein_bottle": "torus"}


def board_rsa_point_estimates(points: np.ndarray, topology: str, board_size: int,
                              candidates=BOARD_CANDIDATE_TOPOLOGIES) -> dict:
    """Point estimates of the pre-registered RSA statistics (no permutations or bootstrap): Spearman rho of the
    square-representation distances with every candidate board's distances, the margin of the own board over the best
    other candidate, and (glued boards) the seam difference own - partner on the square pairs whose distance differs."""
    from src.analysis.board_representation_geometry import rsa_model_selection_matrix, seam_pair_rsa

    rho = rsa_model_selection_matrix(points, board_size, tuple(candidates))
    others = {name: value for name, value in rho.items() if name != topology}
    best_other = max(others, key=others.get)
    seam = (seam_pair_rsa(points, board_size, topology, BOARD_SEAM_PARTNER[topology]).rho_difference_a_minus_b
            if topology in BOARD_SEAM_PARTNER else None)
    return {"rho_by_candidate": rho, "rho_own_board": rho[topology], "best_other_board": best_other,
            "margin": rho[topology] - others[best_other], "seam_difference": seam}


def _preregistered_site_statistics(decision_model: dict, site: str, step: int) -> dict | None:
    """The pre-registered (permutation + bootstrap) statistics of one site at one checkpoint, where the decision
    computed them: L7 and the embedding at every checkpoint, every site at step 0 and the final step."""
    for key, statistics_site in (("primary_site_by_checkpoint", BOARD_LORA_PRIMARY_SITE),
                                 ("embedding_site_by_checkpoint", BOARD_LORA_EMBEDDING_SITE)):
        if site == statistics_site:
            for entry in decision_model.get(key, []):
                if entry.get("step") == step:
                    return entry
    by_step = (decision_model.get("all_sites_step0_and_final", {}).get(BOARD_LORA_REPRESENTATION, {}).get(site) or {})
    return by_step.get(str(step))


def _board_lora_site_metrics(points: np.ndarray, topology: str, board_size: int, statistics: dict | None) -> dict:
    estimates = board_rsa_point_estimates(points, topology, board_size)
    entry = {**estimates, "margin_lower": None, "own_board_selected": None, "seam_selected": None,
             "argmax_class": None, "preregistered_test": statistics is not None}
    if statistics is not None:
        entry.update(margin_lower=(statistics.get("global") or {}).get("margin_bootstrap_lower"),
                     own_board_selected=statistics.get("selected"), seam_selected=statistics.get("seam_selected"),
                     argmax_class=statistics.get("argmax_class"))
    return entry


def export_board_lora_run(run_directory: Path, decision_path: Path | None, sites=BOARD_LORA_SITES, methods=METHODS,
                          seed: int = 0, dimensions=EMBEDDING_DIMENSIONS) -> dict:
    """run_directory: data/board_lora_runs/<phase>__<topology>__<method>__seed<k>/ (config.json with the dataset
    metadata, behaviour_by_checkpoint.jsonl, geometry_step<N>.npz at every checkpoint, 13 residual sites);
    decision_path: results/board_lora_decision/decision.json (or None).

    Points: the 64 squares' walk-context representation (the mean residual vector over every occurrence of the
    square's token in the validation walks). Embeddings are keyed "<site>|<method>" (2-D) and "<site>|<method>|3d"
    (3-D), as for the board models. `metrics` holds behaviour plus the RSA statistics at L7 (the pre-registered
    site) under the board export's field names; `metrics_by_site` has the RSA statistics at every exported site:
    point estimates at every checkpoint, plus the pre-registered selection test where the decision computed it."""
    parsed = BOARD_LORA_RUN_NAME.match(run_directory.name)
    if parsed is None:
        raise ValueError(f"not a board-on-GPT-2 run directory name: {run_directory.name}")
    metadata = json.loads((run_directory / "config.json").read_text())["dataset_metadata"]
    topology, board_size = metadata["topology"], int(metadata["board_size"])
    files = sorted(run_directory.glob("geometry_step*.npz"), key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)))
    if not files:
        raise FileNotFoundError(f"{run_directory}: no geometry_step*.npz")
    steps = [int(re.search(r"(\d+)", path.stem).group(1)) for path in files]
    points_by_site = {site: [] for site in sites}
    for path in files:
        with np.load(path) as data:
            names = [str(n) for n in data["site_names"]]
            array = data[BOARD_LORA_REPRESENTATION]
            for site in sites:
                points_by_site[site].append(np.array(array[names.index(site)], dtype=np.float64))

    decision = json.loads(decision_path.read_text()) if decision_path is not None and decision_path.exists() else {}
    decision_model = (decision.get("models") or {}).get(run_directory.name, {})

    embeddings = {}
    for site in sites:
        for method in methods:
            for n_components in dimensions:
                frames, fidelities = [], []
                for points in points_by_site[site]:
                    coordinates, fidelity = _embed_board(points, topology, board_size, method, seed, None, n_components)
                    frames.append(coordinates)
                    fidelities.append(_fidelity_dict(fidelity))
                embeddings[embedding_key(site, method, n_components)] = {
                    "frames": [_rounded(frame, DECIMALS_BY_DIMENSION[n_components]) for frame in sequentially_aligned(frames)],
                    "fidelity": fidelities,
                    "skipped_steps": [],
                }
    metrics_by_site = {
        site: [_board_lora_site_metrics(points, topology, board_size, _preregistered_site_statistics(decision_model, site, step))
               for step, points in zip(steps, points_by_site[site])]
        for site in sites}

    behaviour = _read_jsonl_by_step(run_directory / "behaviour_by_checkpoint.jsonl")
    primary = metrics_by_site.get(BOARD_LORA_PRIMARY_SITE) or [{}] * len(steps)

    def step_metrics(index: int, step: int) -> dict:
        record = behaviour.get(step, {})
        at_l7 = primary[index]
        return {
            "validation_accuracy": record.get("validation_destination_accuracy"),
            "held_out_accuracy": record.get("held_out_edge_accuracy"),  # the final-move test (primary)
            "held_out_seam_accuracy": record.get("held_out_seam_edge_accuracy"),
            "held_out_non_seam_accuracy": record.get("held_out_non_seam_edge_accuracy"),
            "held_out_mid_path_accuracy": record.get("held_out_mid_path_edge_accuracy"),
            "wikitext_perplexity": record.get("wikitext2_validation_perplexity"),
            "rho_own_board": at_l7.get("rho_own_board"),
            "rho_by_candidate": at_l7.get("rho_by_candidate"),
            "margin": at_l7.get("margin"),
            "margin_lower": at_l7.get("margin_lower"),
            "own_board_selected": at_l7.get("own_board_selected"),
            "seam_difference": at_l7.get("seam_difference"),
            "seam_selected": at_l7.get("seam_selected"),
        }

    q1, q2 = decision_model.get("q1") or {}, decision_model.get("q2") or {}
    return {
        "experiment": "board_lora_gpt2",
        "activation_space": "raw_activations",
        "representation": BOARD_LORA_REPRESENTATION,
        "run": run_directory.name,
        "topology": topology,
        "method": parsed["method"],
        "seed": int(parsed["seed"]),
        "board_size": board_size,
        "steps": steps,
        "sites": list(sites),
        "site_labels": {site: BOARD_LORA_SITE_LABELS.get(site, site) for site in sites},
        "primary_site": BOARD_LORA_PRIMARY_SITE,
        "edges": [list(edge) for edge in list_undirected_edges(topology, board_size)],
        "seam_edges": [list(edge) for edge in list_seam_crossing_edges(topology, board_size)],
        "held_out_edges": metadata.get("held_out_undirected_edges", []),
        "formation_step": q2.get("formation_step"),  # at L7 (pre-registration 10 Q2)
        "accuracy_step": q2.get("accuracy_step"),
        "summary": {"valid": decision_model.get("valid"), "selected_at_l7_final": q1.get("selected"),
                    "seam_selected_at_l7_final": q1.get("seam_selected"), "argmax_class_at_l7_final": q1.get("argmax_class")},
        "alignment": "each checkpoint embedded on its own (seed 0), Procrustes-aligned to the previous checkpoint",
        "metrics": [step_metrics(index, step) for index, step in enumerate(steps)],
        "metrics_by_site": metrics_by_site,
        "embeddings": embeddings,
    }
