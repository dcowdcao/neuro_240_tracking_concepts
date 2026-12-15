"""EXPLORATORY (post hoc, not pre-registered): why is board RSA low? At the final checkpoint, per model and site:
- neighbour recall: for each square, the fraction of its k nearest squares in representation space (k = its number of
  board neighbours) that ARE board neighbours; chance = k / 63.
- mean |cosine| between centred square vectors (near 0 = nearly orthogonal 'ID' codes) and the participation ratio
  of the covariance spectrum (effective dimensions used; max 63)."""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.board_topologies import build_undirected_adjacency_matrix
W = os.environ.get("BOARD_RESULTS", "results/board_walk_experiment_8x8")
SITES = {"blocks.0.hook_resid_pre": "embedding", "blocks.0.hook_resid_post": "after layer 1"}
print(f"{'model':16s} {'site':14s} {'nbr recall':>10s} {'chance':>7s} {'mean|cos|':>9s} {'PR':>5s}")
for t in ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]:
    adj = build_undirected_adjacency_matrix(t, 8)
    for s in range(3):
        reps = np.load(f"{W}/{t}_seed{s}/node_representations/step_020000.npz")
        for site, label in SITES.items():
            x = reps[f"site::{site}"]; x = x - x.mean(0)
            d = np.linalg.norm(x[:, None] - x[None], axis=-1); np.fill_diagonal(d, np.inf)
            recall, chance = [], []
            for i in range(64):
                k = int(adj[i].sum()); nn = np.argsort(d[i])[:k]
                recall.append(adj[i, nn].mean()); chance.append(k / 63)
            xn = x / np.linalg.norm(x, axis=1, keepdims=True); c = np.abs(xn @ xn.T)[np.triu_indices(64, 1)].mean()
            ev = np.clip(np.linalg.eigvalsh(np.cov(x.T)), 0, None); pr = ev.sum() ** 2 / (ev ** 2).sum()
            print(f"{t + '_s' + str(s):16s} {label:14s} {np.mean(recall):10.2f} {np.mean(chance):7.2f} {c:9.2f} {pr:5.1f}")
