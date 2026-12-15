import numpy as np, json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import sys
sys.path.insert(0, ".")
from src.data.board_topologies import compute_geodesic_distance_matrix
OUT = "figures/exploratory"
SITE = "site::blocks.0.hook_resid_pre"; N = 8
def emb(path): return np.load(path)[SITE].astype(float)
def path(topo, metric, arm, seed):
    if arm == "A0": return f"results/board_map_forcing_8x8/{topo}_seed{seed}/node_representations/step_020000.npz"
    return f"results/board_distance_supervision_8x8/{topo}__{metric}__{ {'A1':'leak_free','A2':'all_pairs'}[arm] }__seed{seed}/node_representations/step_020000.npz"
iu = np.triu_indices(64, 1)
def rho(X, D): 
    E = np.linalg.norm(X[:, None] - X[None], axis=-1)
    return spearmanr(E[iu], D[iu]).statistic
print("own-board RSA (uniform distances), mean over 3 seeds [min-max]")
for topo in ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]:
    D = compute_geodesic_distance_matrix(topo, N)
    row = []
    for metric, arm in [("uniform","A0"),("uniform","A1"),("uniform","A2"),("curved","A1"),("curved","A2")]:
        if topo == "flat_grid" and metric == "curved": row.append("   -   "); continue
        v = [rho(emb(path(topo, metric, arm, s)), D) for s in range(3)]
        row.append(f"{np.mean(v):.2f} [{min(v):.2f}-{max(v):.2f}]")
    print(f"{topo:13s}", " | ".join(row))
# final walk-task numbers
for topo in ["mobius", "torus"]:
    for arm in ["leak_free", "all_pairs"]:
        rec = [json.loads(l) for l in open(f"results/board_distance_supervision_8x8/{topo}__uniform__{arm}__seed0/evaluation_records.jsonl")][-1]
        keys = [k for k in rec if "acc" in k.lower() and not isinstance(rec[k], (dict, list))]
        print(topo, arm, {k: round(rec[k], 4) for k in keys}, {c: round(rec["distance_by_pair_class"][c]["exact_bin_accuracy"], 3) for c in ["trained_ordinary", "ordinary_held_out", "held_out_dependent"]})
log = [json.loads(l) for l in open("results/board_distance_supervision_8x8/mobius__uniform__all_pairs__seed0/training_log.jsonl")]
print("loss first/last:", {k: (round(log[0][k], 3), round(log[-1][k], 4)) for k in ["batch_destination_node_loss", "batch_distance_query_loss"]})
fig = plt.figure(figsize=(16, 12))
rows = [("uniform", "A0", "walks only"), ("uniform", "A2", "walks + all distances"), ("curved", "A2", "curved board, walks + all distances")]
for i, (metric, arm, title) in enumerate(rows):
    for j, topo in enumerate(["cylinder", "mobius", "torus", "klein_bottle"]):
        X = emb(path(topo, metric, arm, 0)); X = X - X.mean(0)
        U, S, Vt = np.linalg.svd(X, full_matrices=False); P = X @ Vt[:3].T; var = S**2 / (S**2).sum()
        ax = fig.add_subplot(3, 4, i * 4 + j + 1, projection="3d")
        for a in range(64):
            r, c = divmod(a, N)
            if c < N - 1: ax.plot(*zip(P[a], P[a + 1]), color="#bbbbbb", lw=0.4)
            if r < N - 1: ax.plot(*zip(P[a], P[a + N]), color="#bbbbbb", lw=0.4)
        flip = topo in ("mobius", "klein_bottle")
        for r in range(N):  # seam edges under the true gluing, red
            a, b = r * N + N - 1, ((N - 1 - r) if flip else r) * N
            ax.plot(*zip(P[a], P[b]), color="#D55E00", lw=0.9)
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=np.arange(64) // N, cmap="viridis", s=20, depthshade=False)
        ax.set_title(f"{topo}, {title}\nPC1-3 var {var[:3].sum():.2f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
fig.suptitle("Square embeddings, seed 0, step 20,000, top-3 PCA. Colour = row. Gray = interior neighbours, red = left-right seam (true gluing).", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/board_distance_supervision_embeddings_pca3d.png", dpi=95)
