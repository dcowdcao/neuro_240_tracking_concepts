"""Design-time checks for pre-registration 15 (docs/preregistration/15_board_seam_exposure_share_and_hold_out.md,
section 2.7, tables A and B). No model of that experiment is involved; only the design and the already-seen
walks-only models of pre-registration 07 (A0).

Prints: the pre-registration 07 held-out edges by kind; how many valid Klein level-4 extensions exist (all, and from
unflagged edges only, as Revision 1 requires); that every nested subset is valid; how often a level could consist of
flagged edges only (before and after Revision 1's "flagged edges last" ordering); the Q-shape parts on A0 over all 8
left-right seam edges; and the held-out LR seam edges of A0 under the both-directions INFERRED rule.

Run: .venv/bin/python scripts/exploratory/board_seam_exposure_held_out_levels_and_a0_shape_design_check.py
"""
import sys, json, itertools
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
from src.data.board_topologies import (build_undirected_adjacency_matrix, enumerate_square_faces, map_edges_to_faces,
    list_seam_crossing_edges, node_index_to_square)
from src.data.generate_board_random_walks import _held_out_set_is_valid
from src.analysis.board_distance_supervision_metrics import (left_right_seam_closure,
    left_right_seam_edges_with_other_gluing_partners)
A0 = REPO / "results/board_map_forcing_8x8"; N = 8

def lr_records(topology):
    return {frozenset(r["true_edge"]): r for r in left_right_seam_edges_with_other_gluing_partners(topology, N)}

def kind(edge, topology):
    if frozenset(edge) in lr_records(topology): return "LR"
    if tuple(sorted(edge)) in set(list_seam_crossing_edges(topology, N)): return "TB"
    return "non"

def describe(edge, topology):
    rec = lr_records(topology).get(frozenset(edge))
    sq = [node_index_to_square(n, N) for n in edge]
    if rec:
        return f"{tuple(sorted(edge))} r{rec['rows_joined'][0]}-{rec['rows_joined'][1]}" + ("*" if rec["adjacent_partner"] else "")
    return f"{tuple(sorted(edge))} {sq[0]}-{sq[1]}"

print("=== (a) 07 held-out edges by kind")
held = {}
for topology in ("mobius", "klein_bottle", "cylinder", "torus"):
    for seed in range(3):
        meta = json.load(open(A0 / f"{topology}_seed{seed}/dataset_metadata.json"))
        edges = [tuple(e) for e in meta["held_out_undirected_edges"]]
        held[topology, seed] = edges
        by = {k: [describe(e, topology) for e in edges if kind(e, topology) == k] for k in ("LR", "TB", "non")}
        print(topology, seed, {k: v for k, v in by.items()})

print("\n=== (a) validity of nested subsets and Klein extensions")
for topology in ("mobius", "klein_bottle"):
    adj = build_undirected_adjacency_matrix(topology, N); faces = enumerate_square_faces(adj); e2f = map_edges_to_faces(faces)
    all_lr = sorted(tuple(sorted(e)) for e in lr_records(topology))
    recs = lr_records(topology)
    for seed in range(3):
        edges = held[topology, seed]
        lr = [e for e in edges if kind(e, topology) == "LR"]; rest = [e for e in edges if kind(e, topology) != "LR"]
        assert _held_out_set_is_valid(edges, adj, e2f, faces)
        remaining = [e for e in all_lr if e not in lr]
        need = 4 - len(lr)
        level4_sets = []
        for extra in itertools.combinations(remaining, need):
            if _held_out_set_is_valid(rest + lr + list(extra), adj, e2f, faces):
                level4_sets.append(lr + list(extra))
        unflagged_sets = [s for s in level4_sets if not any(recs[frozenset(e)]["adjacent_partner"] for e in s[len(lr):])]
        print(f"{topology} seed {seed}: 07 LR held-out {len(lr)}, need {need} more; candidate extensions {len(list(itertools.combinations(remaining, need)))}, valid {len(level4_sets)}, valid with unflagged added edges only (Revision 1) {len(unflagged_sets)}")
        print(f"    Revision 1: unflagged edges per level-4 set (flagged ones go last in the order): {sorted({sum(not recs[frozenset(e)]['adjacent_partner'] for e in s) for s in unflagged_sets})}")
        if need:
            for s in level4_sets: print("    valid level-4 set:", [describe(e, topology) for e in s])
        # greedy one-at-a-time drawing: can a greedy order dead-end?
        if need == 2:
            first_ok = [e for e in remaining if _held_out_set_is_valid(rest + lr + [e], adj, e2f, faces)]
            dead = [e for e in first_ok if not any(_held_out_set_is_valid(rest + lr + [e, f], adj, e2f, faces) for f in remaining if f != e)]
            print(f"    greedy: valid first picks {len(first_ok)} of {len(remaining)}, of which dead ends {len(dead)}")
        # nested subsets valid? and flags
        n_sub = n_valid = 0; all_flag = {2: 0, 1: 0}; tot = {2: 0, 1: 0}
        for s in level4_sets:
            for k in (3, 2, 1, 0):
                for sub in itertools.combinations(s, k):
                    n_sub += 1; n_valid += _held_out_set_is_valid(rest + list(sub), adj, e2f, faces)
                    if k in (1, 2):
                        tot[k] += 1; all_flag[k] += all(recs[frozenset(e)]["adjacent_partner"] for e in sub)
        print(f"    nested subsets checked {n_sub}, valid {n_valid}; level-2 subsets with every edge flagged {all_flag[2]}/{tot[2]}; level-1 {all_flag[1]}/{tot[1]}")
        # row-paired level-2 subsets (both edges join the same two rows)
        pairs = [(a, b) for s in level4_sets for a, b in itertools.combinations(s, 2) if set(recs[frozenset(a)]["rows_joined"]) == set(recs[frozenset(b)]["rows_joined"])]
        print(f"    level-2 subsets whose two edges join the same pair of rows: {len(pairs)}")

print("\n=== (b) Q-shape parts on A0, over ALL 8 LR seam edges (row-matched ratios)")
for topology in ("cylinder", "torus", "mobius", "klein_bottle"):
    for seed in range(3):
        run = A0 / f"{topology}_seed{seed}"
        emb = np.load(run / "node_representations/step_020000.npz")["site::blocks.0.hook_resid_pre"]
        res = left_right_seam_closure(emb, topology, N, held[topology, seed])
        allrec = res["held_out_edges"] + res["trained_edges"]
        assert len(allrec) == 8
        unfl = [r for r in allrec if not r["adjacent_partner_flag"]]
        mt = np.mean([r["ratio_true"] for r in allrec]); mtu = np.mean([r["ratio_true"] for r in unfl]); mou = np.mean([r["ratio_other"] for r in unfl])
        tr = res["trained_edges"]; tru = [r for r in tr if not r["adjacent_partner_flag"]]
        pm = json.load(open(A0 / f"preregistered_summary/per_model/{topology}_seed{seed}.json"))
        g = pm["q1"]["final_primary_site_statistics"]["global"]
        keys = {k: g[k] for k in g if k.startswith("margin")}
        print(f"{topology} s{seed}: all8 mean ratio_true {mt:.2f} | unflagged(6) true {mtu:.2f} vs other {mou:.2f} | part(i) {'PASS' if (mt<=1.5 and mtu<mou) else 'fail'}"
              f" | trained-only: n={len(tr)} true {np.mean([r['ratio_true'] for r in tr]):.2f}, unflagged true {np.mean([r['ratio_true'] for r in tru]):.2f} vs other {np.mean([r['ratio_other'] for r in tru]):.2f}"
              f" | held-out mean {res['mean_ratio_true']:.2f} | (ii) selected={pm['q1']['selected']} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in keys.items())
              + f" | LR inferred edges: " + str(sum(e['inferred'] for e in pm['q3']['seam']['edges'] if frozenset(e['edge']) in lr_records(topology))) + "/" + str(sum(1 for e in pm['q3']['seam']['edges'] if frozenset(e['edge']) in lr_records(topology)))
              + f" | homology match {pm['homology_final_primary_site']['matches_all_fields']}")

print("\n=== A0 held-out LR seam edges under the both-directions rule (Revision 1): edge INFERRED iff BOTH directed accuracies >= 0.5")
for topology in ("cylinder", "torus", "mobius", "klein_bottle"):
    for seed in range(3):
        pm = json.load(open(A0 / f"preregistered_summary/per_model/{topology}_seed{seed}.json"))
        edges = [e for e in pm["q3"]["seam"]["edges"] if frozenset(e["edge"]) in lr_records(topology)]
        both = [min(e["directed_accuracies"].values()) >= 0.5 for e in edges]
        mean_rule = [e["accuracy"] >= 0.5 for e in edges]
        lowest = min(min(e["directed_accuracies"].values()) for e in edges); highest = max(max(e["directed_accuracies"].values()) for e in edges)
        mid = pm["map_forcing"]["mid_path"]["seam"]
        print(f"{topology} s{seed}: LR edges {len(edges)}; INFERRED both-directions {sum(both)}, 07 mean rule {sum(mean_rule)}; directed accuracies {lowest:.3f}-{highest:.3f}; model {'INFERRED' if 2 * sum(both) > len(both) else 'NOT_INFERRED'}; margin {pm['q1']['final_primary_site_statistics']['global']['margin']:+.3f}")
