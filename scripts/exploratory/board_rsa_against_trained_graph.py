"""EXPLORATORY (post hoc, not pre-registered): RSA of final primary-site board embeddings against geodesics of the
graph each model was actually TRAINED on (own board minus its 8 held-out edges), vs the pre-registered full graphs."""
import json, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from src.data.board_topologies import build_undirected_adjacency_matrix, compute_geodesic_distances_from_adjacency
from src.analysis.board_representation_geometry import representation_distance_matrix
import os
W = os.environ.get("BOARD_RESULTS", "results/board_walk_experiment_8x8")  # needs the local node_representations/*.npz
TOPS = ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]
PARTNER = {"cylinder": "mobius", "mobius": "cylinder", "torus": "klein_bottle", "klein_bottle": "torus"}
iu = np.triu_indices(64, 1)
def geo(top, removed=()):
    a = build_undirected_adjacency_matrix(top, 8).copy()
    for i, j in removed: a[i, j] = a[j, i] = 0
    return compute_geodesic_distances_from_adjacency(a)
out = {}
for t in TOPS:
    for s in range(3):
        run = f"{W}/{t}_seed{s}"
        meta = json.load(open(f"{run}/dataset_metadata.json"))
        held = [tuple(e) for e in meta["held_out_undirected_edges"]]
        reps = np.load(f"{run}/node_representations/step_020000.npz")["site::blocks.0.hook_resid_pre"]
        rd = representation_distance_matrix(reps)[iu]
        full = {c: spearmanr(rd, geo(c)[iu]).statistic for c in TOPS}
        trained = {c: spearmanr(rd, geo(c, held)[iu]).statistic for c in TOPS}  # same 8 edges removed from every candidate
        def margin(r): return r[t] - max(v for c, v in r.items() if c != t), max((c for c in r if c != t), key=r.get)
        row = {"rho_own_full": full[t], "rho_own_trained": trained[t], "margin_full": margin(full), "margin_trained": margin(trained)}
        if t in PARTNER:
            p = PARTNER[t]; gt_o, gt_p = geo(t, held), geo(p, held)
            mask = (gt_o[iu] != gt_p[iu])
            row["seam_trained"] = (spearmanr(rd[mask], gt_o[iu][mask]).statistic - spearmanr(rd[mask], gt_p[iu][mask]).statistic, int(mask.sum()))
        out[f"{t}_seed{s}"] = row
        m_f, m_t = row["margin_full"], row["margin_trained"]
        print(f"{t:12s} s{s}  rho_own full {full[t]:.3f} -> trained {trained[t]:.3f} | margin full {m_f[0]:+.3f} (vs {m_f[1]}) -> trained {m_t[0]:+.3f} (vs {m_t[1]})"
              + (f" | seam diff (trained graphs) {row['seam_trained'][0]:+.3f} on {row['seam_trained'][1]} pairs" if t in PARTNER else ""))
