import numpy as np, json
SITE = "site::blocks.0.hook_resid_pre"; N = 8
def rc(a): return divmod(a, N)
meta = json.load(open("results/board_map_forcing_8x8/mobius_seed0/dataset_metadata.json"))
print("metadata keys:", list(meta.keys())[:20])
for topo in ["cylinder", "mobius", "torus", "klein_bottle"]:
    for seed in [0, 1, 2]:
        run = f"results/board_map_forcing_8x8/{topo}_seed{seed}"
        X = np.load(f"{run}/node_representations/step_020000.npz")[SITE].astype(float)
        per = json.load(open(f"results/board_map_forcing_8x8/preregistered_summary/per_model/{topo}_seed{seed}.json"))
        held = {frozenset(e["edge"]) for cls in ("seam", "non_seam") if per["q3"].get(cls) for e in per["q3"][cls]["edges"]}
        d = lambda a, b: np.linalg.norm(X[a] - X[b])
        h = np.mean([d(r*N+c, r*N+c+1) for r in range(N) for c in range(N-1)])
        flip = topo in ("mobius", "klein_bottle")
        tr, ho, wrong = [], [], []
        for r in range(N):
            a = r*N + N-1; b_true = ((N-1-r) if flip else r)*N; b_other = (r if flip else (N-1-r))*N
            (ho if frozenset((a, b_true)) in held else tr).append(d(a, b_true)/h)
            wrong.append(d(a, b_other)/h)
        # column centroids: ring or line?
        C = X.reshape(N, N, -1).mean(0)  # [col, dim]
        cd = lambda i, j: np.linalg.norm(C[i]-C[j])
        step = np.mean([cd(i, i+1) for i in range(N-1)])
        R = X.reshape(N, N, -1).mean(1)  # [row, dim]
        rd = lambda i, j: np.linalg.norm(R[i]-R[j]); rstep = np.mean([rd(i, i+1) for i in range(N-1)])
        print(f"{topo:13s} s{seed} | LR seam, TRUE gluing: trained edges {np.mean(tr):.2f} (n={len(tr)}), held-out edges {np.mean(ho) if ho else float('nan'):.2f} (n={len(ho)}) | other gluing {np.mean(wrong):.2f} | col-centroid 7-0 gap {cd(7,0)/step:.2f}, 0-4 {cd(0,4)/step:.2f} | row-centroid 7-0 gap {rd(7,0)/rstep:.2f}, 0-4 {rd(0,4)/rstep:.2f}")
