"""EXPLORATORY (post hoc): is the embedding-site board RSA carried by the token vectors or by the averaged position
vectors? Compares, at the final checkpoint, own-board Spearman RSA of (a) the pre-registered embedding-site
representation (token + mean position embedding), (b) the token embedding rows W_E alone, (c) the mean position
part alone (a - b)."""
import json, os, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.board_topologies import compute_geodesic_distance_matrix
W = os.environ.get("BOARD_RESULTS", "results/board_walk_experiment_8x8")
iu = np.triu_indices(64, 1)
def rsa(x, geo):
    x = x - x.mean(0); d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    return spearmanr(d[iu], geo[iu]).statistic
print(f"{'model':16s} {'token+pos (prereg)':>18s} {'token W_E only':>15s} {'position part only':>19s}")
for t in ["flat_grid", "cylinder", "mobius", "torus", "klein_bottle"]:
    geo = compute_geodesic_distance_matrix(t, 8)
    for s in range(3):
        run = f"{W}/{t}_seed{s}"
        labels = json.loads(open(f"{run}/dataset_metadata.json").read())["square_labels"]
        labels = json.loads(labels) if isinstance(labels, str) else labels
        state = torch.load(f"{run}/checkpoints/step_020000.pt", map_location="cpu", weights_only=False)
        state = state.get("model_state_dict", state.get("state_dict", state))
        w_e = state["embed.W_E"].numpy()[np.array(labels)]  # rows by board position
        full = np.load(f"{run}/node_representations/step_020000.npz")["site::blocks.0.hook_resid_pre"]
        print(f"{t + '_s' + str(s):16s} {rsa(full, geo):18.2f} {rsa(w_e, geo):15.2f} {rsa(full - w_e, geo):19.2f}")
