"""Summary figure `sae_bsf_track_geometry`: do an SAE and a BSF keep the geometry seen in raw activations?

One row of four panels (BatchTopK SAE with 6,144 latents; Vanilla BSF with 2,048 blocks of 3 dimensions; layer 7).

A. GPT-2 base model, months. Greedy capture curve (share of the variance of the 12 month centroids explained by the
   best n dictionary units, n = 1..64), mean and min-max band over 3 featurizer seeds.
   Reads results/sae_vs_bsf_decision/decision.json:
   base_model_metrics["<kind>|seed<k>"].months.capture.statistical.variance_curve, and
   ...capture.pca_dimensions_to_threshold (the PCA dimension count at 90%, drawn as a single black marker; the full
   PCA curve of the raw centroids is not stored on disk).
B. GPT-2 fine-tuning chains (seed 0; April/August and Tuesday/Friday). Featurizer-space swap score against the raw
   swap score at the 22 chain checkpoints.
   Reads results/sae_vs_bsf_decision/decision.json: rq4.gpt2.chains[<G5 chain>].links_by_kind[<kind>][i]
   .concepts[<concept of the arm>].S_feat_statistical and rq4.gpt2.raw_S_by_checkpoint[<chain>][<step>].S.
C. Pythia-160m, 154 pretraining checkpoints. Cyclic RSA of the months in raw activations and rebuilt from each
   featurizer's selected units.
   Reads results/featurizers_pythia_160m/manifold_metrics/chain__step<step>__<kind>.json:
   months.geometry.raw.rho_cyclic and months.geometry.restricted_to_statistical_support.rho_cyclic.
D. Dense fine-tuning checkpoints (4 treatment runs x 21 steps = 84). Number of checkpoints at which the month circle
   test passes in each space.
   Reads results/featurizer_space_dense_timing_circles/circles.json: results["<space>|[statistical|]<run>|<step>"]
   .circle_present for the runs named dense_timing__T-*.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import matplotlib.pyplot as plt  # noqa: E402
from figure_style import (  # noqa: E402
    GRAY, REPOSITORY_ROOT, SPACE_COLORS, SPACE_LABELS, TEXT_WIDTH_INCHES, apply_style, bar_value_labels, chance_line,
    panel_label, save_figure,
)

RESULTS = REPOSITORY_ROOT / "results"
FEATURIZER_KINDS = {"sae": "batchtopk_sae", "bsf": "vanilla_bsf"}
DENSE_SPACE_KEYS = {"raw": "raw_activations", "sae": "sae_batchtopk|statistical", "bsf": "bsf_vanilla|statistical"}
SUPPORT = "statistical"
SHORT_LABELS = {"raw": "raw", "sae": "SAE", "bsf": "BSF"}


def load_capture_curves(decision: dict) -> tuple[dict[str, np.ndarray], int]:
    curves = {}
    for space, kind in FEATURIZER_KINDS.items():
        curves[space] = np.array([
            decision["base_model_metrics"][f"{kind}|seed{seed}"]["months"]["capture"][SUPPORT]["variance_curve"]
            for seed in range(3)])
    pca_dimensions = decision["base_model_metrics"]["batchtopk_sae|seed0"]["months"]["capture"]["pca_dimensions_to_threshold"]
    return curves, pca_dimensions


def load_swap_pairs(decision: dict) -> dict[str, np.ndarray]:
    """Per featurizer: array of (raw swap score, featurizer-space swap score) over the fine-tuning checkpoints."""
    gpt2 = decision["rq4"]["gpt2"]
    pairs = {space: [] for space in FEATURIZER_KINDS}
    for chain_name, chain in gpt2["chains"].items():
        if not chain_name.startswith("G5_chain"):
            continue
        concept = "days_of_week" if chain["arm"] == "tuesday_friday" else "months"
        for space, kind in FEATURIZER_KINDS.items():
            for link in chain["links_by_kind"][kind]:
                raw_swap = gpt2["raw_S_by_checkpoint"][chain_name][str(link["step"])]["S"]
                pairs[space].append((raw_swap, link["concepts"][concept][f"S_feat_{SUPPORT}"]))
    return {space: np.array(values) for space, values in pairs.items()}


def load_pythia_cyclic_rsa() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    metrics_directory = RESULTS / "featurizers_pythia_160m" / "manifold_metrics"
    steps, series = [], {"raw": [], "sae": [], "bsf": []}
    sae_paths = sorted(metrics_directory.glob("chain__step*__batchtopk_sae.json"))
    # The final checkpoint (step 143,000) is fitted with three featurizer seeds and stored without the chain__ prefix.
    sae_paths += sorted(metrics_directory.glob("step*__batchtopk_sae__l*__seed0.json"))
    for sae_path in sae_paths:
        sae_geometry = json.loads(sae_path.read_text())["months"]["geometry"]
        bsf_path = sae_path.with_name(sae_path.name.replace("batchtopk_sae", "vanilla_bsf"))
        bsf_geometry = json.loads(bsf_path.read_text())["months"]["geometry"]
        steps.append(int(sae_path.name.removeprefix("chain__").split("__")[0].removeprefix("step")))
        series["raw"].append(sae_geometry["raw"]["rho_cyclic"])
        series["sae"].append(sae_geometry[f"restricted_to_{SUPPORT}_support"]["rho_cyclic"])
        series["bsf"].append(bsf_geometry[f"restricted_to_{SUPPORT}_support"]["rho_cyclic"])
    order = np.argsort(steps)
    return np.array(steps)[order], {space: np.array(values)[order] for space, values in series.items()}


def load_dense_circle_counts() -> tuple[dict[str, int], int]:
    results = json.loads((RESULTS / "featurizer_space_dense_timing_circles" / "circles.json").read_text())["results"]
    counts, totals = {}, {}
    for space, prefix in DENSE_SPACE_KEYS.items():
        entries = [value for key, value in results.items()
                   if key.startswith(prefix + "|dense_timing__T-")]
        counts[space], totals[space] = sum(entry["circle_present"] for entry in entries), len(entries)
    assert len(set(totals.values())) == 1, totals
    return counts, totals["raw"]


def main() -> None:
    apply_style()
    decision = json.loads((RESULTS / "sae_vs_bsf_decision" / "decision.json").read_text())
    capture_curves, pca_dimensions = load_capture_curves(decision)
    swap_pairs = load_swap_pairs(decision)
    pythia_steps, pythia_rsa = load_pythia_cyclic_rsa()
    circle_counts, num_dense_checkpoints = load_dense_circle_counts()

    figure, (axis_capture, axis_swap, axis_pythia, axis_dense) = plt.subplots(
        1, 4, figsize=(TEXT_WIDTH_INCHES, 2.1),
        gridspec_kw={"width_ratios": [1.15, 1.2, 1.25, 0.7], "left": 0.065, "right": 0.995, "bottom": 0.19, "top": 0.80,
                     "wspace": 0.55})

    # A. capture curve
    units = np.arange(1, 65)
    for space in ("sae", "bsf"):
        curves = capture_curves[space]
        axis_capture.fill_between(units, curves.min(0), curves.max(0), color=SPACE_COLORS[space], alpha=0.2, linewidth=0)
        axis_capture.plot(units, curves.mean(0), color=SPACE_COLORS[space], label=SPACE_LABELS[space])
        print(f"A {space}: share at 64 units per seed {np.round(curves[:, -1], 3)}, mean {curves[:, -1].mean():.3f}")
    axis_capture.plot([pca_dimensions], [0.90], marker="D", markersize=3.2, linestyle="none", color=SPACE_COLORS["raw"],
                      zorder=4)
    axis_capture.annotate(f"PCA of raw: {pca_dimensions} dims", (pca_dimensions, 0.90), xytext=(11, 0.915),
                          fontsize=5, color="#222222", ha="left", va="bottom")
    chance_line(axis_capture, 0.90, "")
    axis_capture.text(64, 0.915, "90%", fontsize=5, color=GRAY, ha="right", va="bottom")
    axis_capture.set(xlim=(0, 65), ylim=(0, 1.0), xticks=[1, 16, 32, 48, 64], xlabel="dictionary units (greedy)",
                     ylabel="month-centroid variance explained")
    print(f"A PCA dimensions to 90%: {pca_dimensions}")

    # B. swap score, featurizer space against raw
    all_values = np.concatenate([pairs.ravel() for pairs in swap_pairs.values()])
    low, high = all_values.min() - 0.04, all_values.max() + 0.04
    axis_swap.plot([low, high], [low, high], color=GRAY, linewidth=0.6, zorder=1, label="y = x")
    for space, marker in (("sae", "o"), ("bsf", "s")):
        pairs = swap_pairs[space]
        axis_swap.plot(pairs[:, 0], pairs[:, 1], marker=marker, linestyle="none", markersize=3, markerfacecolor="none",
                       markeredgewidth=0.8, color=SPACE_COLORS[space], label=SPACE_LABELS[space])
        print(f"B {space}: n={len(pairs)}, r={np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]:.3f}, "
              f"mean|gap|={np.abs(pairs[:, 1] - pairs[:, 0]).mean():.3f}, raw range {pairs[:, 0].min():.3f}..{pairs[:, 0].max():.3f}")
    axis_swap.set(xlim=(low, high), ylim=(low, high), xlabel="swap score, raw activations",
                  ylabel="swap score, featurizer space")
    axis_swap.set_box_aspect(1)
    axis_swap.set_xticks([0.0, 0.2, 0.4])
    axis_swap.set_yticks([0.0, 0.2, 0.4])

    # C. Pythia-160m cyclic RSA across pretraining
    for space in ("raw", "sae", "bsf"):
        axis_pythia.plot(pythia_steps, pythia_rsa[space], color=SPACE_COLORS[space], label=SPACE_LABELS[space],
                         linewidth=0.9, alpha=0.9)
        window = (pythia_steps >= 1000) & (pythia_steps <= 142000)
        print(f"C {space}: n={len(pythia_steps)}, mean over steps 1,000-142,000 = {pythia_rsa[space][window].mean():.3f} "
              f"(n={window.sum()}), min {pythia_rsa[space].min():.3f}, max {pythia_rsa[space].max():.3f}")
    axis_pythia.set_xscale("symlog", linthresh=1, linscale=0.5)
    axis_pythia.set(xlim=(0, 160000), xticks=[0, 1, 10, 100, 1000, 10000, 100000], xlabel="Pythia-160m training step",
                    ylabel="cyclic RSA of months")
    axis_pythia.set_xticklabels(["0", "1", "10", "100", "1k", "10k", "100k"])
    axis_pythia.minorticks_off()

    # D. dense checkpoints: circle counts
    spaces = ["raw", "sae", "bsf"]
    bars = axis_dense.bar(range(3), [circle_counts[space] for space in spaces], width=0.62,
                          color=[SPACE_COLORS[space] for space in spaces])
    bar_value_labels(axis_dense, bars, "{:.0f}")
    axis_dense.set_xticks(range(3))
    axis_dense.set_xticklabels([SHORT_LABELS[space] for space in spaces])
    axis_dense.set(ylim=(0, num_dense_checkpoints + 8), yticks=[0, 21, 42, 63, 84],
                   ylabel=f"checkpoints with circle (of {num_dense_checkpoints})")
    axis_dense.grid(axis="x", visible=False)
    print(f"D counts {circle_counts} of {num_dense_checkpoints}")

    for axis, letter in zip((axis_capture, axis_swap, axis_pythia, axis_dense), "ABCD"):
        panel_label(axis, letter, x_offset=-0.02, y_offset=1.16)
    for axis, columns in ((axis_capture, 2), (axis_swap, 3), (axis_pythia, 3)):
        axis.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=columns, borderaxespad=0.2, columnspacing=0.8,
                    handlelength=1.4, handletextpad=0.4)

    print("saved", save_figure(figure, "sae_bsf_track_geometry"))


if __name__ == "__main__":
    main()
