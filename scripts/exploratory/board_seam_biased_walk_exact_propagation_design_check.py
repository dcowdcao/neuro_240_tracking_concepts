"""Design-time check for pre-registration 15 (docs/preregistration/15_board_seam_exposure_share_and_hold_out.md,
section 2.7, tables C and D): what the seam-biased training walks look like. No model. Independent of the real
generator (src/data/board_seam_exposure_walks.py is deliberately NOT imported), so the two can be compared.

Walk rule: among the allowed moves (held-out edges excluded), a move crossing the left-right seam has weight w,
every other move weight 1, and a move that exactly reverses the previous move always has weight 1. The walk is
propagated EXACTLY as a Markov chain over (previous square, current square) for 32 moves from a uniform start
square; a Monte-Carlo run cross-checks the propagation.

Prints (1) table C: the fixed weight w = 8 (`seam_biased_w8`) for every board, level and seed: realised share,
reversal share, edge-column visit share, traversals per trained seam edge and per non-seam edge (expected counts in
the 6.4 million training moves, both directions summed), with the uniform walk beside it; for levels whose held-out
set depends on a seed stream this script does not know, the range over every set the rules allow; (2) table D: why
the first design (a 20% share) was dropped: the largest share reachable at any weight, and what removing the
no-reversal exception does.

Run: .venv/bin/python scripts/exploratory/board_seam_biased_walk_exact_propagation_design_check.py
"""
import sys, json, itertools
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from src.data.board_topologies import build_undirected_adjacency_matrix, list_seam_crossing_edges
N, L, WALKS = 8, 32, 200_000
A0 = REPO / "results/board_map_forcing_8x8"

def lr_seam_mask(topology):
    m = np.zeros((64, 64), bool)
    for u, v in list_seam_crossing_edges(topology, N):
        if {u % N, v % N} == {0, N - 1} and abs(u % N - v % N) == N - 1:   # joins column 0 and column 7
            m[u, v] = m[v, u] = True
    assert m.sum() == 16, m.sum()
    return m

def propagate(topology, held_out, w, reversal_exception=True, edge_column_vertical_weight=1.0):
    adj = build_undirected_adjacency_matrix(topology, N).astype(float)
    for u, v in held_out: adj[u, v] = adj[v, u] = 0.0
    seam = lr_seam_mask(topology) & (adj > 0)
    base = adj * np.where(seam, w, 1.0)                       # weight of cur -> nxt when it is not a reversal
    column = np.arange(64) % N                                # alternative rule only: also weight vertical moves inside columns 0 and 7
    same_edge_column = (column[:, None] == column[None, :]) & np.isin(column, (0, N - 1))[:, None]
    base = base * np.where(same_edge_column & ~seam, edge_column_vertical_weight, 1.0)
    back = adj if reversal_exception else base                # weight of the move that reverses the previous one
    Z = base.sum(1)[None, :] - base.T + back.T                # Z[prev, cur]
    T = np.zeros((64, 64)); cross_by_step = np.zeros(L); rev_cross = 0.0; rev_all = 0.0
    visits = np.full(64, 1 / 64)
    P = (1 / 64) * base / base.sum(1, keepdims=True)          # P[cur, nxt] after move 1
    for step in range(L):
        if step > 0:
            Q = np.where(adj > 0, P / np.where(Z > 0, Z, 1), 0.0)   # Q[prev, cur]
            q = Q.sum(0)
            R = back * Q.T                                    # R[cur, nxt]: the move cur->nxt reverses nxt->cur
            P = base * (q[:, None] - Q.T) + R
            rev_cross += R[seam].sum(); rev_all += R.sum()
        assert abs(P.sum() - 1) < 1e-6
        T += P; cross_by_step[step] = P[seam].sum(); visits += P.sum(0)
    col = np.arange(64) % N
    und = T + T.T
    trained_seam = [(u, v) for u in range(64) for v in range(u + 1, 64) if seam[u, v]]
    interior = [(u, v) for u in range(64) for v in range(u + 1, 64) if adj[u, v] > 0 and not seam[u, v]]
    per = WALKS
    centre = [(u, v) for u, v in interior if {col[u], col[v]} == {3, 4}]
    return {
        "share": cross_by_step.mean(), "share_move_1": cross_by_step[0], "share_move_32": cross_by_step[-1],
        "reversal_share_of_crossings": rev_cross / cross_by_step.sum(), "reversal_share_all_moves": rev_all / (L - 1),
        "edge_column_visit_share": visits[(col == 0) | (col == N - 1)].sum() / (L + 1),
        "num_trained_seam_edges": len(trained_seam),
        "seam_edge_traversals_mean": np.mean([und[e] for e in trained_seam]) * per,
        "seam_edge_traversals_min": np.min([und[e] for e in trained_seam]) * per,
        "seam_edge_traversals_max": np.max([und[e] for e in trained_seam]) * per,
        "interior_edge_traversals_mean": np.mean([und[e] for e in interior]) * per,
        "interior_edge_traversals_min": np.min([und[e] for e in interior]) * per,
        "centre_column_edge_traversals_mean": np.mean([und[e] for e in centre]) * per,
        "directed_move_traversals_min": T[adj > 0].min() * per,
        "square_visits_min": visits.min() * per, "square_visits_max": visits.max() * per,
    }

def calibrate(topology, held_out, target=0.20, reversal_exception=True):
    """(w, share at w = 100,000). w is None when the target share cannot be reached at any weight."""
    top = propagate(topology, held_out, 1e5, reversal_exception)["share"]
    if top < target: return None, top
    lo, hi = 1.0, 1e5
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if propagate(topology, held_out, mid, reversal_exception)["share"] < target: lo = mid
        else: hi = mid
    return np.sqrt(lo * hi), top

def monte_carlo(topology, held_out, w, num_walks=100_000, seed=0):
    """Direct simulation of the spec's rule (with the no-reversal exception), to cross-check propagate()."""
    rng = np.random.default_rng(seed)
    adj = build_undirected_adjacency_matrix(topology, N).astype(float)
    for u, v in held_out: adj[u, v] = adj[v, u] = 0.0
    seam = lr_seam_mask(topology) & (adj > 0)
    base = adj * np.where(seam, w, 1.0)
    cur = rng.integers(0, 64, num_walks); prev = np.full(num_walks, -1)
    crossings = reversals = 0
    for step in range(L):
        wts = base[cur].copy()
        has_prev = prev >= 0
        wts[np.flatnonzero(has_prev), prev[has_prev]] = 1.0
        cum = np.cumsum(wts, 1); pick = (cum < (rng.random(num_walks) * cum[:, -1])[:, None]).sum(1)
        is_cross = seam[cur, pick]
        crossings += is_cross.sum(); reversals += (is_cross & (pick == prev)).sum()
        prev, cur = cur, pick
    return crossings / (num_walks * L), reversals / crossings

def held(topology, seed):
    return [tuple(e) for e in json.load(open(A0 / f"{topology}_seed{seed}/dataset_metadata.json"))["held_out_undirected_edges"]]

def line(label, r, u=None):
    text = (f"  {label:34s} share {r['share']:.4f} (move 1 {r['share_move_1']:.3f}, move 32 {r['share_move_32']:.3f}) | crossings reversing prev move {r['reversal_share_of_crossings']:.3f}"
            f" | edge-col visits {r['edge_column_visit_share']:.3f} | per seam edge {r['seam_edge_traversals_mean']:,.0f} (min {r['seam_edge_traversals_min']:,.0f}, max {r['seam_edge_traversals_max']:,.0f})"
            f" | interior edge mean {r['interior_edge_traversals_mean']:,.0f} min {r['interior_edge_traversals_min']:,.0f} centre {r['centre_column_edge_traversals_mean']:,.0f}")
    if u is not None:
        text += f" | vs uniform: seam {r['seam_edge_traversals_mean']/u['seam_edge_traversals_mean']:.2f}x, interior mean {r['interior_edge_traversals_mean']/u['interior_edge_traversals_mean']:.2f}x, min {r['interior_edge_traversals_min']/u['interior_edge_traversals_min']:.2f}x, centre {r['centre_column_edge_traversals_mean']/u['centre_column_edge_traversals_mean']:.2f}x"
    print(text)

def show(name, topology, held_out):
    u = propagate(topology, held_out, 1.0)
    w, top = calibrate(topology, held_out)
    w_free, top_free = calibrate(topology, held_out, reversal_exception=False)
    print(f"\n## {name}: trained LR seam edges {u['num_trained_seam_edges']}")
    line("uniform (w = 1)", u)
    if w is None:
        print(f"  SPEC RULE: 20% NOT REACHABLE. Share at w = 100,000 is {top:.4f}.")
        for ww in (3, 10, 30):
            line(f"spec rule, w = {ww}", propagate(topology, held_out, ww), u)
        for target in (0.08, 0.10):
            wt, _ = calibrate(topology, held_out, target)
            if wt: line(f"spec rule, share {target:.2f}: w = {wt:.2f}", propagate(topology, held_out, wt), u)
            else: print(f"  spec rule, share {target:.2f}: not reachable")
    else:
        line(f"spec rule, 20%: w = {w:.2f} (max {top:.3f})", propagate(topology, held_out, w), u)
    line(f"NO reversal exception, 20%: w = {w_free:.2f}", propagate(topology, held_out, w_free, False), u)
    return w, top, w_free

if __name__ == "__main__":
    from src.data.board_topologies import enumerate_square_faces, map_edges_to_faces
    from src.data.generate_board_random_walks import _held_out_set_is_valid
    from src.analysis.board_distance_supervision_metrics import left_right_seam_edges_with_other_gluing_partners
    W = 8.0
    m0 = held("mobius", 0)
    print("Cross-check, mobius seed 0, 07 held-out set (spec: about 3.6% of uniform moves cross the LR seam):")
    for w in (1.0, W, 1000.0):
        r = propagate("mobius", m0, w)
        print(f"  w = {w}: exact share {r['share']:.4f}, exact reversing share {r['reversal_share_of_crossings']:.4f}; simulated (100,000 walks)", tuple(round(float(x), 4) for x in monte_carlo("mobius", m0, w)))

    KEYS = ("share", "reversal_share_of_crossings", "edge_column_visit_share", "seam_edge_traversals_mean", "seam_edge_traversals_min",
            "interior_edge_traversals_mean", "interior_edge_traversals_min")
    def fmt(values, pct):
        lo, hi = min(values), max(values)
        one = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v / 1000:.1f}k")
        return one(lo) if one(lo) == one(hi) else f"{one(lo)}-{one(hi)}"
    def row(name, topology, sets):
        res = [(propagate(topology, h, 1.0), propagate(topology, h, W)) for h in sets]
        cells = [f"{fmt([u[k] for u, b in res], k in KEYS[:3])} -> {fmt([b[k] for u, b in res], k in KEYS[:3])}" for k in KEYS]
        ratio = [b["seam_edge_traversals_mean"] / u["seam_edge_traversals_mean"] for u, b in res]
        rmin = [b["interior_edge_traversals_min"] / u["interior_edge_traversals_min"] for u, b in res]
        print(f"| {name} | {len(sets)} | " + " | ".join(cells) + f" | {min(ratio):.2f}-{max(ratio):.2f} | {min(rmin):.2f}-{max(rmin):.2f} |")

    print("\n==== TABLE C: uniform -> seam_biased_w8 (w = 8, no-reversal exception). k = thousands of traversals in 6.4M moves.")
    print("| cell | sets | LR-seam share | crossings reversing prev move | edge-column visit share | per trained seam edge, mean | min | per non-seam edge, mean | min | seam edge x uniform | least-used non-seam edge x uniform |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for topology in ("mobius", "klein_bottle"):
        adj = build_undirected_adjacency_matrix(topology, N); faces = enumerate_square_faces(adj); e2f = map_edges_to_faces(faces)
        mask = lr_seam_mask(topology)
        flagged = {tuple(sorted(r["true_edge"])) for r in left_right_seam_edges_with_other_gluing_partners(topology, N) if r["adjacent_partner"]}
        all_lr = [(u, v) for u in range(64) for v in range(u + 1, 64) if mask[u, v]]
        for seed in range(3):
            h = held(topology, seed); lr = [e for e in h if mask[e]]; rest = [e for e in h if not mask[e]]
            # Revision 1: the extension is drawn from unflagged LR seam edges only; flagged edges go last in the order,
            # so level 2 / level 1 = any 2 / any 1 of the unflagged edges of the level-4 set (when it has enough of them).
            level4 = [lr + list(x) for x in itertools.combinations([e for e in all_lr if e not in lr and e not in flagged], 4 - len(lr))
                      if _held_out_set_is_valid(rest + lr + list(x), adj, e2f, faces)]
            for k in (4, 2, 1):
                subs = {tuple(sorted(sub)) for s4 in level4 for sub in itertools.combinations([e for e in s4 if e not in flagged], k)} if k < 4 else {tuple(sorted(s4)) for s4 in level4}
                row(f"{topology} seed {seed}, level {k}", topology, [rest + list(sub) for sub in sorted(subs)])
            row(f"{topology} seed {seed}, level 0", topology, [rest])
    for topology in ("cylinder", "torus"):
        for seed in range(3):
            row(f"{topology} seed {seed}, control (07 set)", topology, [held(topology, seed)])

    print("\n==== TABLE D: the dropped first design (20% share). Largest share at any weight under the rule; and without the exception.")
    for topology in ("mobius", "klein_bottle", "cylinder", "torus"):
        for seed in range(3):
            h = held(topology, seed); mask = lr_seam_mask(topology); h0 = [e for e in h if not mask[e]]
            w, top = calibrate(topology, h); w0, top0 = calibrate(topology, h0); wf, _ = calibrate(topology, h, reversal_exception=False)
            free = propagate(topology, h, wf, False)
            print(f"  {topology} seed {seed}: 07 set ({sum(bool(mask[e]) for e in h)} LR held out): largest share {top:.4f}, w for 20% {'UNREACHABLE' if w is None else round(w, 1)}"
                  f" | all 8 LR edges trained: largest share {top0:.4f}, w for 20% {'UNREACHABLE' if w0 is None else round(w0, 1)}"
                  f" | WITHOUT the exception: w = {wf:.2f}, reversing share of crossings {free['reversal_share_of_crossings']:.3f}, share at move 1 {free['share_move_1']:.3f} and move 32 {free['share_move_32']:.3f}")
    print("  share against weight under the rule, mobius seed 0, 07 set:", ", ".join(f"w={w}: {propagate('mobius', m0, w)['share']:.3f}" for w in (1, 3, 5.55, 8, 10, 21.26, 30, 1000)))
    r1, r32 = propagate("mobius", m0, W)["share_move_1"], propagate("mobius", m0, W)["share_move_32"]
    print(f"  share by move position at w = 8, mobius seed 0, 07 set: move 1 {r1:.3f}, move 32 {r32:.3f}")
