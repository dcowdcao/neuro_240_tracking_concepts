"""Representation metrics for the map-forcing (sparse-observation) board experiment (pre-registration 07 DRAFT).

Two kinds of square representations
-----------------------------------
- Square-token representations (pre-registration 02, src/analysis/board_representation_geometry.py): mean activation at
  positions where square v's TOKEN is the current input.
- Current-location representations (new here): mean activation at DIRECTION-token positions, grouped by the square the
  walk is on after that move (shown or not). In the sparse format the model has to know where it is at every direction
  token, because the next token may be a shown square it must predict. If the model path-integrates on a map, this is
  where the map should appear. At a direction position the residual stream is what the unembedding reads to predict
  the next square, so (unlike square-token positions, pre-registration 02 section 3.2 item 2) it receives training signal.

Local-structure metrics (all on centred representations, rows indexed by board node, Euclidean distances)
---------------------------------------------------------------------------------------------------------
neighbour_recall_at_degree   for each square, the fraction of its k nearest squares in representation space
                             (k = its board degree) that are board neighbours; chance ~ k / 63. Same computation as
                             scripts/exploratory/board_local_structure_and_dimensionality.py.
mean_absolute_cosine         mean |cos| between centred square vectors (~0 = near-orthogonal "ID" codes).
participation_ratio          (sum lambda)^2 / sum lambda^2 of the covariance spectrum (effective dimensions; max 63).
normalized_dirichlet_energy  mean squared distance over board edges / mean squared distance over all pairs; 1 = no
                             neighbour smoothness, < 1 = neighbours closer than average. Our reimplementation of the
                             Dirichlet-energy measure of Park et al. 2025 (ICLR: In-Context Learning of
                             Representations; their utils.compute_energy, a repository without a licence: read only,
                             not copied), normalized here so that it is scale-free.
board_coordinate_probe_r2    adapted from Engels et al.'s circle probe (MultiDimensionalFeatures,
                             intervention/circle_probe_interventions.py, MIT licence): project onto the top-k principal
                             components, least-squares fit to board-coordinate targets, mean R^2 over target dims.
                             Targets: flat_grid -> centred (row, col); cylinder -> centred row, (cos, sin)(2 pi col / N);
                             torus -> (cos, sin)(2 pi row / N), (cos, sin)(2 pi col / N). Not defined for the flipped
                             gluings (mobius, klein_bottle), which have no global coordinates of this form. In-sample fit
                             of 64 points with k regressors: chance R^2 is about k / 63.
"""

from __future__ import annotations

import numpy as np
import torch

from src.analysis.board_representation_geometry import NodeTokenRepresentations, board_residual_stream_site_names
from src.data.board_topologies import DIRECTIONS, build_undirected_adjacency_matrix
from src.data.generate_board_random_walks import invert_square_labels

COORDINATE_PROBE_TOPOLOGIES: tuple[str, ...] = ("flat_grid", "cylinder", "torus")
DEFAULT_COORDINATE_PROBE_PRINCIPAL_COMPONENTS = 6


# --------------------------------------------------------------------------- extraction

@torch.no_grad()
def extract_current_location_representations(
    model,
    sequences: np.ndarray,
    current_square_tokens: np.ndarray,
    square_labels: np.ndarray,
    board_size: int,
    sites: list[str] | None = None,
    batch_size: int = 256,
) -> NodeTokenRepresentations:
    """Mean residual activation at direction-token positions, per square the walk is on after that move.

    ``current_square_tokens`` [N, T] comes from convert_dense_walks_to_sparse_observation (token of the square after
    each token; -1 at BOS / padding). Rows of the result are indexed by node_index (board position).
    """
    num_nodes = board_size * board_size
    square_labels = np.asarray(square_labels, dtype=np.int64)
    sequences = np.asarray(sequences, dtype=np.int64)
    if current_square_tokens.shape != sequences.shape:
        raise ValueError("current_square_tokens must have the same shape as sequences.")
    sites = list(sites) if sites is not None else board_residual_stream_site_names(model.cfg.n_layers)
    site_set = set(sites)
    device = model.cfg.device
    node_index_of_token = invert_square_labels(square_labels)

    sums = {site: np.zeros((num_nodes, model.cfg.d_model), dtype=np.float64) for site in sites}
    counts = np.zeros(num_nodes, dtype=np.int64)
    was_training = model.training
    model.eval()
    for start in range(0, sequences.shape[0], batch_size):
        tokens = sequences[start : start + batch_size]
        locations = current_square_tokens[start : start + batch_size]
        is_direction = (tokens >= num_nodes) & (tokens < num_nodes + len(DIRECTIONS))
        if np.any(locations[is_direction] < 0):
            raise ValueError("Every direction token needs a current square.")
        node_indices = torch.from_numpy(node_index_of_token[locations[is_direction]])
        counts += np.bincount(node_indices.numpy(), minlength=num_nodes)
        _, cache = model.run_with_cache(torch.from_numpy(tokens).to(device), names_filter=lambda name: name in site_set)
        is_direction_on_device = torch.from_numpy(is_direction).to(device)
        node_indices_on_device = node_indices.to(device)
        for site in sites:
            activations = cache[site][is_direction_on_device].float()
            batch_sums = torch.zeros((num_nodes, activations.shape[1]), dtype=torch.float32, device=device)
            batch_sums.index_add_(0, node_indices_on_device, activations)
            sums[site] += batch_sums.cpu().numpy().astype(np.float64)
        del cache
    if was_training:
        model.train()
    with np.errstate(invalid="ignore", divide="ignore"):
        representations = {site: sums[site] / counts[:, None] for site in sites}
    return NodeTokenRepresentations(site_names=sites, representations_by_site=representations, occurrence_counts=counts)


# --------------------------------------------------------------------------- local structure

def _centred(representations: np.ndarray) -> np.ndarray:
    points = np.asarray(representations, dtype=np.float64)
    if not np.all(np.isfinite(points)):
        raise ValueError("representations contain NaN/inf (a square was never observed?).")
    return points - points.mean(axis=0, keepdims=True)


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)


def neighbour_recall_at_degree(representations: np.ndarray, adjacency: np.ndarray) -> tuple[float, float]:
    """(mean recall, mean chance): recall of board neighbours among each square's k nearest (k = its degree)."""
    points = _centred(representations)
    distances = _pairwise_distances(points)
    np.fill_diagonal(distances, np.inf)
    num_nodes = points.shape[0]
    recalls, chances = [], []
    for node in range(num_nodes):
        degree = int(adjacency[node].sum())
        nearest = np.argsort(distances[node])[:degree]
        recalls.append(adjacency[node, nearest].mean())
        chances.append(degree / (num_nodes - 1))
    return float(np.mean(recalls)), float(np.mean(chances))


def mean_absolute_cosine(representations: np.ndarray) -> float:
    points = _centred(representations)
    normalized = points / np.linalg.norm(points, axis=1, keepdims=True)
    return float(np.abs(normalized @ normalized.T)[np.triu_indices(points.shape[0], 1)].mean())


def participation_ratio(representations: np.ndarray) -> float:
    eigenvalues = np.clip(np.linalg.eigvalsh(np.cov(_centred(representations).T)), 0, None)
    return float(eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum())


def normalized_dirichlet_energy(representations: np.ndarray, adjacency: np.ndarray) -> float:
    """Mean squared distance over board edges divided by the mean squared distance over all pairs of squares."""
    squared = _pairwise_distances(_centred(representations)) ** 2
    upper = np.triu_indices(squared.shape[0], 1)
    edges = np.asarray(adjacency, dtype=bool)[upper]
    return float(squared[upper][edges].mean() / squared[upper].mean())


def board_coordinate_targets(topology: str, board_size: int) -> np.ndarray:
    """[N*N, num_targets] coordinate targets for the probe (see module docstring)."""
    rows, cols = np.divmod(np.arange(board_size * board_size), board_size)
    angle = 2 * np.pi / board_size
    centred_row, centred_col = rows - (board_size - 1) / 2, cols - (board_size - 1) / 2
    if topology == "flat_grid":
        columns = [centred_row, centred_col]
    elif topology == "cylinder":
        columns = [centred_row, np.cos(angle * cols), np.sin(angle * cols)]
    elif topology == "torus":
        columns = [np.cos(angle * rows), np.sin(angle * rows), np.cos(angle * cols), np.sin(angle * cols)]
    else:
        raise ValueError(f"No global coordinate targets for {topology!r}; defined for {COORDINATE_PROBE_TOPOLOGIES}.")
    return np.stack(columns, axis=1).astype(np.float64)


def board_coordinate_probe_r2(
    representations: np.ndarray,
    topology: str,
    board_size: int,
    num_principal_components: int = DEFAULT_COORDINATE_PROBE_PRINCIPAL_COMPONENTS,
) -> float | None:
    """Mean in-sample R^2 of a least-squares probe from the top-k PCs to the board coordinates (None if undefined)."""
    if topology not in COORDINATE_PROBE_TOPOLOGIES:
        return None
    points = _centred(representations)
    _, _, right_vectors = np.linalg.svd(points, full_matrices=False)
    projected = points @ right_vectors[:num_principal_components].T
    design = np.concatenate([projected, np.ones((points.shape[0], 1))], axis=1)
    targets = board_coordinate_targets(topology, board_size)
    solution, *_ = np.linalg.lstsq(design, targets, rcond=None)
    residual = ((targets - design @ solution) ** 2).mean(axis=0)
    total = ((targets - targets.mean(axis=0)) ** 2).mean(axis=0)
    return float(np.mean(1.0 - residual / total))


def local_structure_summary(representations: np.ndarray, topology: str, board_size: int) -> dict:
    """All local-structure metrics for one site (adjacency of the FULL board, held-out edges included)."""
    adjacency = build_undirected_adjacency_matrix(topology, board_size)
    recall, chance = neighbour_recall_at_degree(representations, adjacency)
    return {
        "neighbour_recall": recall,
        "neighbour_recall_chance": chance,
        "mean_absolute_cosine": mean_absolute_cosine(representations),
        "participation_ratio": participation_ratio(representations),
        "normalized_dirichlet_energy": normalized_dirichlet_energy(representations, adjacency),
        "coordinate_probe_r2": board_coordinate_probe_r2(representations, topology, board_size),
        "coordinate_probe_num_principal_components": DEFAULT_COORDINATE_PROBE_PRINCIPAL_COMPONENTS,
    }
