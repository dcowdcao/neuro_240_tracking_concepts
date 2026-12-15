"""2-D or 3-D embeddings (metric MDS, classical MDS, UMAP, PCA) of representation geometry, each with fidelity numbers.

Every method takes `n_components` (2 by default; 3 for the 3-D views). The fidelity numbers below are computed the
same way for a 3-D embedding ("2-D" in their descriptions then reads "3-D"); `EmbeddingFidelity.embedding_dimensions`
records which. Procrustes alignment works in any dimension.

These are VISUALIZATIONS (DESIGN_CHANGES #4, update 2026-11-29). The pre-registered quantitative metrics
(circle probe, swap metrics, RSA model selection) decide; a 2-D picture cannot separate e.g. a cylinder from a
Mobius strip. Every figure therefore carries numbers that say how faithful the picture is:

  trustworthiness   sklearn.manifold.trustworthiness: are the 2-D k-nearest neighbours also near in the original
                    space? 1 = no intruding neighbours. k = min(5, (n - 1) // 2), because sklearn requires
                    k < n / 2 (n = 7 days -> k = 3, n = 12 months -> k = 5).
  stress_1          Kruskal Stress-1, sqrt(sum (D - d)^2 / sum D^2) over pairs i < j, for the scale-preserving
                    methods (metric MDS, classical MDS, PCA). 0 = perfect, ~0.05 good, ~0.1 fair, >= 0.2 poor.
                    Not defined for UMAP (its scale is arbitrary), reported as None.
  rsa_to_original   Spearman rho between 2-D distances and original distances (src/analysis/circular_geometry_metrics
                    .spearman_rsa); how much of the distance ORDER the picture keeps.
  rsa_to_reference  optional: Spearman rho of the 2-D distances AND of the original distances to a ground-truth matrix
                    (cyclic distance for months/days, graph geodesic for boards). If the 2-D value exceeds the
                    original-space value, the picture looks more circular / more board-like than the representation is.

Methods
-------
mds_embedding            metric MDS (SMACOF) on a precomputed distance matrix, n_init=4 random starts, fixed seed.
classical_mds_embedding  Torgerson MDS; reuses board_representation_geometry.classical_mds_embedding.
umap_embedding           UMAP with a fixed random_state (deterministic; UMAP then runs single-threaded).
pca_embedding            top-2 (or top-n_components) principal components of the centered points.

Recommended UMAP n_neighbors (recommended_umap_n_neighbors): n_neighbors must be <= n - 1.
  * value centroids (12 months, 7 days): min(5, n - 1) = 5. UMAP on 7-12 points is unreliable: its fuzzy
    k-NN graph over so few points is nearly complete, so the layout mostly reflects the optimizer. Read the
    MDS/PCA panels for centroids, and treat UMAP centroid panels as a sanity check only.
  * board nodes (64 squares): 10.
  * per-prompt clouds (e.g. 12 x 24 = 288 points): 15 (UMAP's default).

Procrustes alignment (procrustes_align_to_reference): each panel of a trajectory is embedded independently, so MDS /
PCA / UMAP are free to rotate or reflect it. Aligning every panel to the FIRST panel with an orthogonal Procrustes
fit (rotation + reflection, no scaling, after centering) removes those arbitrary transforms, so they cannot
masquerade as change over training. The fit uses all points (they correspond across panels: same values, same
prompts). Distances inside a panel are unchanged by the alignment, so fidelity numbers are unaffected.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.linalg import orthogonal_procrustes
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS, trustworthiness

from src.analysis.board_representation_geometry import classical_mds_embedding as _torgerson_mds_all_dimensions
from src.analysis.circular_geometry_metrics import spearman_rsa, upper_triangle_values

EMBEDDING_METHODS: tuple[str, ...] = ("mds", "umap", "pca", "classical_mds")
SCALE_PRESERVING_METHODS: frozenset[str] = frozenset({"mds", "classical_mds", "pca"})
MDS_NUMBER_OF_INITIALIZATIONS = 4
UMAP_DEFAULT_MIN_DIST = 0.1
BOARD_UMAP_N_NEIGHBORS = 10
PROMPT_CLOUD_UMAP_N_NEIGHBORS = 15
CENTROID_UMAP_N_NEIGHBORS = 5


# --------------------------------------------------------------------------- distances

def pairwise_euclidean_distances(points: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance matrix (scipy pdist; no Gram-matrix cancellation), symmetric, zero diagonal."""
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError(f"points must be [n, d] (got shape {points.shape}).")
    if not np.all(np.isfinite(points)):
        raise ValueError("points contain NaN/inf.")
    return squareform(pdist(points - points.mean(axis=0, keepdims=True)))


def _validated_distance_matrix(distance_matrix: np.ndarray) -> np.ndarray:
    distances = np.asarray(distance_matrix, dtype=np.float64)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError(f"distance_matrix must be square (got shape {distances.shape}).")
    if not np.all(np.isfinite(distances)):
        raise ValueError("distance_matrix contains NaN/inf.")
    distances = 0.5 * (distances + distances.T)
    np.fill_diagonal(distances, 0.0)
    return distances


# --------------------------------------------------------------------------- embeddings

def mds_embedding(distance_matrix: np.ndarray, n_components: int = 2, seed: int = 0) -> np.ndarray:
    """Metric MDS (SMACOF) of a precomputed distance matrix; best of 4 random starts; deterministic given seed.

    sklearn 1.9 renamed MDS(dissimilarity="precomputed") to MDS(metric="precomputed") (the old name is deprecated
    and removed in 1.10) and metric=True/False to metric_mds; init="random" is passed explicitly because the
    default changes to classical MDS in 1.10 (and would then ignore n_init). Coordinates are in the units of
    `distance_matrix` (metric SMACOF does not rescale), so Stress-1 and cross-panel scale are meaningful.
    """
    distances = _validated_distance_matrix(distance_matrix)
    model = MDS(
        n_components=n_components,
        metric_mds=True,
        metric="precomputed",
        n_init=MDS_NUMBER_OF_INITIALIZATIONS,
        init="random",
        random_state=seed,
        normalized_stress="auto",
    )
    return model.fit_transform(distances)


def classical_mds_embedding(distance_matrix: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Classical (Torgerson) MDS, top `n_components` dimensions (zero-padded if fewer eigenvalues are positive)."""
    coordinates = _torgerson_mds_all_dimensions(_validated_distance_matrix(distance_matrix), num_dimensions=n_components)
    if coordinates.shape[1] < n_components:
        coordinates = np.hstack([coordinates, np.zeros((coordinates.shape[0], n_components - coordinates.shape[1]))])
    return coordinates


def recommended_umap_n_neighbors(num_points: int) -> int:
    """See the module docstring: min(5, n-1) for < 20 points (centroids), 10 up to 100 (boards), else 15."""
    if num_points < 3:
        raise ValueError(f"UMAP needs at least 3 points (got {num_points}).")
    if num_points < 20:
        return min(CENTROID_UMAP_N_NEIGHBORS, num_points - 1)
    if num_points <= 100:
        return BOARD_UMAP_N_NEIGHBORS
    return PROMPT_CLOUD_UMAP_N_NEIGHBORS


def umap_embedding(
    points: np.ndarray,
    n_components: int = 2,
    n_neighbors: int | None = None,
    min_dist: float = UMAP_DEFAULT_MIN_DIST,
    metric: str = "euclidean",
    seed: int = 0,
) -> np.ndarray:
    """UMAP of [n, d] points with random_state=seed (deterministic; UMAP disables parallelism with a seed).

    n_neighbors=None uses recommended_umap_n_neighbors(n). compatibility_layout=True pins umap-learn's long-standing
    0.5.x pipeline (umap-learn 0.6 warns that its default will change to a different optimizer).
    """
    import umap  # imported lazily: numba compilation makes the import slow

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or not np.all(np.isfinite(points)):
        raise ValueError(f"points must be a finite [n, d] array (got shape {points.shape}).")
    num_points = points.shape[0]
    if n_neighbors is None:
        n_neighbors = recommended_umap_n_neighbors(num_points)
    if not 2 <= n_neighbors <= num_points - 1:
        raise ValueError(f"n_neighbors must be in [2, n-1] = [2, {num_points - 1}] (got {n_neighbors}).")
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
        n_jobs=1,
        compatibility_layout=True,
    )
    return np.asarray(reducer.fit_transform(points), dtype=np.float64)


def pca_embedding(points: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Projection of the centered points onto their top principal components."""
    points = np.asarray(points, dtype=np.float64)
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ vt[:n_components].T
    if coordinates.shape[1] < n_components:
        coordinates = np.hstack([coordinates, np.zeros((coordinates.shape[0], n_components - coordinates.shape[1]))])
    return coordinates


def embed_points(
    points: np.ndarray, method: str, seed: int = 0, n_neighbors: int | None = None, n_components: int = 2
) -> np.ndarray:
    """Dispatch: MDS variants embed the Euclidean distance matrix of `points`; UMAP and PCA embed `points`."""
    if method == "mds":
        return mds_embedding(pairwise_euclidean_distances(points), n_components=n_components, seed=seed)
    if method == "classical_mds":
        return classical_mds_embedding(pairwise_euclidean_distances(points), n_components=n_components)
    if method == "umap":
        return umap_embedding(points, n_components=n_components, n_neighbors=n_neighbors, seed=seed)
    if method == "pca":
        return pca_embedding(points, n_components=n_components)
    raise ValueError(f"Unknown method {method!r}; expected one of {EMBEDDING_METHODS}.")


# --------------------------------------------------------------------------- fidelity

def trustworthiness_n_neighbors(num_points: int) -> int:
    """min(5, (n-1)//2): sklearn requires n_neighbors < n/2 (so n//2 would fail for even n <= 10)."""
    return max(1, min(5, (num_points - 1) // 2))


def kruskal_stress_1(original_distances: np.ndarray, embedding: np.ndarray) -> float:
    """sqrt(sum_{i<j} (D_ij - d_ij)^2 / sum_{i<j} D_ij^2) with d the embedding's Euclidean distances."""
    original = upper_triangle_values(_validated_distance_matrix(original_distances))
    embedded = upper_triangle_values(pairwise_euclidean_distances(embedding))
    return float(np.sqrt(np.sum((original - embedded) ** 2) / np.sum(original ** 2)))


@dataclass
class EmbeddingFidelity:
    method: str | None
    num_points: int
    trustworthiness: float
    trustworthiness_n_neighbors: int
    stress_1: float | None  # Kruskal Stress-1; None for UMAP (arbitrary scale)
    rsa_to_original: float  # Spearman(embedding distances, original distances)
    rsa_embedding_to_reference: float | None = None  # Spearman(embedding distances, reference), e.g. cyclic distance
    rsa_original_to_reference: float | None = None  # Spearman(original distances, reference), same reference
    embedding_dimensions: int = 2  # 2 or 3: the dimension of the embedding these numbers describe

    def to_dict(self) -> dict:
        return asdict(self)

    def short_label(self) -> str:
        """One line for a figure title, e.g. 'trust 0.97 (k=5) | Stress-1 0.08 | RSA 2-D vs full 0.95'."""
        parts = [f"trust {self.trustworthiness:.2f} (k={self.trustworthiness_n_neighbors})"]
        if self.stress_1 is not None:
            parts.append(f"Stress-1 {self.stress_1:.2f}")
        parts.append(f"RSA {self.embedding_dimensions}-D vs full {self.rsa_to_original:.2f}")
        return " | ".join(parts)


def embedding_stress_or_trustworthiness(
    original: np.ndarray,
    embedding: np.ndarray,
    method: str | None = None,
    original_is_distance_matrix: bool = False,
    reference_distance_matrix: np.ndarray | None = None,
    n_neighbors: int | None = None,
) -> EmbeddingFidelity:
    """Fidelity of a 2-D or 3-D `embedding` of `original` ([n, d] points, or an [n, n] distance matrix if
    original_is_distance_matrix). Stress-1 only for scale-preserving methods (mds, classical_mds, pca, or
    method=None). `reference_distance_matrix` ([n, n], e.g. cyclic or geodesic) adds the two reference RSAs."""
    original_distances = (
        _validated_distance_matrix(original) if original_is_distance_matrix else pairwise_euclidean_distances(original)
    )
    embedding = np.asarray(embedding, dtype=np.float64)
    num_points = original_distances.shape[0]
    if embedding.shape[0] != num_points:
        raise ValueError(f"embedding has {embedding.shape[0]} rows, original has {num_points}.")
    k = trustworthiness_n_neighbors(num_points) if n_neighbors is None else n_neighbors
    trust = float(trustworthiness(original_distances, embedding, n_neighbors=k, metric="precomputed"))
    embedded_distances = pairwise_euclidean_distances(embedding)
    stress = kruskal_stress_1(original_distances, embedding) if (method is None or method in SCALE_PRESERVING_METHODS) else None
    fidelity = EmbeddingFidelity(
        method=method,
        num_points=num_points,
        trustworthiness=trust,
        trustworthiness_n_neighbors=k,
        stress_1=stress,
        rsa_to_original=spearman_rsa(embedded_distances, original_distances),
        embedding_dimensions=int(embedding.shape[1]),
    )
    if reference_distance_matrix is not None:
        reference = np.asarray(reference_distance_matrix, dtype=np.float64)
        fidelity.rsa_embedding_to_reference = spearman_rsa(embedded_distances, reference)
        fidelity.rsa_original_to_reference = spearman_rsa(original_distances, reference)
    return fidelity


# --------------------------------------------------------------------------- Procrustes alignment

def procrustes_align_to_reference(reference: np.ndarray, moving: np.ndarray, allow_reflection: bool = True) -> np.ndarray:
    """Rotate (and, if allowed, reflect) the centered `moving` coordinates onto the centered `reference`.

    No scaling: a change of scale between checkpoints (MDS/PCA are in original distance units) is real and is kept.
    The result is re-centered on the reference's centroid. Rows must correspond (same points in the same order).
    """
    reference = np.asarray(reference, dtype=np.float64)
    moving = np.asarray(moving, dtype=np.float64)
    if reference.shape != moving.shape:
        raise ValueError(f"shapes differ: reference {reference.shape}, moving {moving.shape}.")
    reference_mean = reference.mean(axis=0, keepdims=True)
    moving_centered = moving - moving.mean(axis=0, keepdims=True)
    rotation, _ = orthogonal_procrustes(moving_centered, reference - reference_mean)
    if not allow_reflection and np.linalg.det(rotation) < 0:
        u, _, vt = np.linalg.svd(moving_centered.T @ (reference - reference_mean))
        correction = np.eye(rotation.shape[0])
        correction[-1, -1] = -1.0
        rotation = u @ correction @ vt
    return moving_centered @ rotation + reference_mean


def align_embeddings_to_first(embeddings: list[np.ndarray], allow_reflection: bool = True) -> list[np.ndarray]:
    """Procrustes-align every embedding to the first one (the first is only centered)."""
    if not embeddings:
        return []
    first = np.asarray(embeddings[0], dtype=np.float64)
    first = first - first.mean(axis=0, keepdims=True)
    return [first] + [procrustes_align_to_reference(first, e, allow_reflection) for e in embeddings[1:]]
