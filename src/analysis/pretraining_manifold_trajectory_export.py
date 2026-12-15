"""PCA / MDS / UMAP coordinates of each concept at every pretraining checkpoint (pre-registration 05, section 7).

Same embedding code as the gate and board trajectories (`src/analysis/plot_manifold_embeddings._embed_cyclic`, seed 0,
every checkpoint embedded on its own), and the same alignment for animation: each frame is Procrustes-aligned
(rotation / reflection, no scaling) to the previous checkpoint's aligned frame
(`src/analysis/manifold_trajectory_export.sequentially_aligned`). Descriptive only.

Views per concept:
  centroids|<site>|<method>   one point per value (mean over the 24 templates), at each site in `centroid_sites`
  prompts|<site>|<method>     one point per prompt (values x 24 templates), at the primary site only
"""

from __future__ import annotations

import numpy as np

from src.analysis.circular_geometry_metrics import centered_value_centroids
from src.analysis.extract_concept_token_activations import short_site_label
from src.analysis.manifold_trajectory_export import _fidelity_dict, _rounded, sequentially_aligned
from src.analysis.plot_manifold_embeddings import _embed_cyclic


def view_key(view: str, site_name: str, method: str) -> str:
    return f"{view}|{short_site_label(site_name)}|{method}"


def embed_one_checkpoint(job: tuple) -> tuple[int, dict]:
    """(step, {concept: {view key: {"coordinates", "fidelity", "value_index"}}}) for one checkpoint file.

    job = (activation_path, step, concepts, centroid_sites, primary_site, methods, seed). Runs in a worker process.
    """
    activation_path, step, concepts, centroid_sites, primary_site, methods, seed = job
    result: dict = {}
    with np.load(activation_path) as data:
        site_names = [str(name) for name in data["site_names"]]
        for concept in concepts:
            activations = data[f"activations__{concept}"]  # [sites, values, templates, d_model]
            views = [("centroids", site, centered_value_centroids(activations[site_names.index(site)].astype(np.float64)))
                     for site in centroid_sites]
            views.append(("prompts", primary_site, activations[site_names.index(primary_site)].astype(np.float64)))
            embedded = {}
            for view, site, points in views:
                for method in methods:
                    coordinates, value_index, _, fidelity = _embed_cyclic(points, method, seed, None)
                    embedded[view_key(view, site, method)] = {
                        "coordinates": coordinates,
                        "fidelity": _fidelity_dict(fidelity),
                        "value_index": None if view == "centroids" else value_index.tolist(),
                    }
            result[concept] = embedded
    return step, result


def assemble_concept_trajectory(steps: list[int], embedded_by_step: dict[int, dict], concept: str) -> dict:
    """{view key: {"frames": aligned coordinates per step, "fidelity": per step, "value_index"}} for one concept."""
    keys = list(embedded_by_step[steps[0]][concept])
    trajectory = {}
    for key in keys:
        entries = [embedded_by_step[step][concept][key] for step in steps]
        trajectory[key] = {
            "frames": [_rounded(frame) for frame in sequentially_aligned([entry["coordinates"] for entry in entries])],
            "fidelity": [entry["fidelity"] for entry in entries],
            "value_index": entries[0]["value_index"],
        }
    return trajectory


def per_checkpoint_metrics(steps: list[int], geometry: dict, behaviour: dict, concept: str, primary_label: str) -> list[dict]:
    """The curves drawn under the embeddings: geometry at the primary site and behaviour, one dict per step."""
    metrics = []
    for step in steps:
        site = geometry[step]["concepts"][concept]["sites"][primary_label]
        concept_behaviour = behaviour[step]["concepts"][concept]
        metrics.append({
            "rho_cyclic": site["rho_cyclic"],
            "rho_linear": site["rho_linear"],
            "c3_mean_angular_error_degrees": site["c3_mean_angular_error_degrees"],
            "is_circle": site.get("tests", {}).get("is_circle"),
            "continuation_exact_match": concept_behaviour["sequence_continuation"]["exact_match"],
            "probability_of_correct_next_value": concept_behaviour["sequence_continuation"]["mean_probability_of_correct_token"],
            "category_probability": concept_behaviour["category_probability"],
            "wikitext2_validation_loss": behaviour[step]["wikitext2_validation_loss"],
        })
    return metrics
