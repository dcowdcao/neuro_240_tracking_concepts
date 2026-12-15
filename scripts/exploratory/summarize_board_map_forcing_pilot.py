"""EXPLORATORY (not pre-registered, not a result): summarize the map-forcing pilot runs and the dense baseline.

Pilot runs: <pilot-root>/board_map_forcing_pilot_<variant>/<topology>_seed0/ (scripts/exploratory/run_board_map_forcing_pilot.py).
Dense baseline (pre-registration 02, p = 1): the same topology and seed from the 8x8 campaign, at steps 10,000 and 20,000
(its checkpoints and node_representations/*.npz are only in the campaign worktree, so --dense-results points there).

Per run, at the final checkpoint (and for the dense baseline at both steps):
  behaviour    seen-move validation accuracy (all shown squares; and by moves since the last shown square), held-out
               final-move and mid-path walk accuracy, and INFERRED undirected edges (pre-registration 02 rule: >= 0.5
               of an edge's 128 test walks) via held_out_edge_inference
  geometry     square-token representations at every site and current-location representations at every block
               output: own-topology RSA rho, margin over the best other candidate, SELECTED (pre-registration 02 rule:
               margin > 0, node-bootstrap lower bound > 0, node-permutation p <= 0.01; 1000 + 1000 resamples), torus
               seam-pair SELECTED, and the local-structure metrics of src/analysis/board_map_forcing_metrics.py
Per run, over checkpoints: accuracy step (seen-move accuracy >= 0.9 persistently), formation step (primary site and
location representation at the last block, persistent SELECTED), first persistent INFERRED step of the held-out classes.

Writes <pilot-root>/pilot_metrics.json and <pilot-root>/pilot_tables.md (numbers only; the narrative is summary.md).

Usage:
  .venv/bin/python scripts/exploratory/summarize_board_map_forcing_pilot.py \
      --dense-results /Users/dcao/Downloads/neuro_240_board_campaign/results/board_walk_experiment_8x8
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis.board_map_forcing_metrics import (  # noqa: E402
    extract_current_location_representations,
    local_structure_summary,
)
from src.analysis.board_representation_geometry import (  # noqa: E402
    EMBEDDING_SITE_NAME,
    rsa_selection_statistics,
    seam_pair_statistics,
)
from src.analysis.board_walk_preregistered_decisions import (  # noqa: E402
    SEAM_PARTNER,
    accuracy_flags,
    first_persistent_step,
    held_out_edge_inference,
)
from src.data.board_topologies import SUPPORTED_TOPOLOGIES  # noqa: E402
from src.data.generate_board_random_walks import convert_dense_walks_to_sparse_observation  # noqa: E402
from src.training.train_board_walk_transformer import (  # noqa: E402
    build_board_walk_datasets,
    checkpoint_path_for_step,
    load_board_walk_checkpoint,
)

BOARD_SIZE = 8
CANDIDATES = tuple(SUPPORTED_TOPOLOGIES)
ALPHA = 0.01
NUM_RESAMPLES = 1000
DEFAULT_PILOT_ROOT = REPO_ROOT / "results" / "exploratory" / "board_map_forcing_pilot"
DEFAULT_DENSE_RESULTS = Path("/Users/dcao/Downloads/neuro_240_board_campaign/results/board_walk_experiment_8x8")
PILOT_EXPERIMENT_PREFIX = "board_map_forcing_pilot_"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_representations(run_directory: Path, step: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(square-token reps by site, current-location reps by site) from node_representations/step_XXXXXX.npz."""
    with np.load(run_directory / "node_representations" / f"step_{step:06d}.npz") as arrays:
        tokens = {key.split("::", 1)[1]: arrays[key] for key in arrays.files if key.startswith("site::")}
        locations = {key.split("::", 1)[1]: arrays[key] for key in arrays.files if key.startswith("location_site::")}
    return tokens, locations


def selection(representations: np.ndarray, topology: str, rng_key: list[int]) -> dict:
    """Pre-registration 02 global (and torus/glued seam) selection statistics at one site."""
    statistics = rsa_selection_statistics(
        representations, BOARD_SIZE, topology, CANDIDATES, num_permutations=NUM_RESAMPLES,
        num_bootstrap_resamples=NUM_RESAMPLES, rng=np.random.default_rng([20261129, *rng_key]),
    )
    result = {
        "rho_own": statistics.rho_by_candidate[topology],
        "margin": statistics.margin,
        "best_other": statistics.best_other_candidate,
        "margin_bootstrap_lower": statistics.margin_bootstrap_lower,
        "margin_permutation_p": statistics.margin_permutation_p_value,
        "selected": statistics.own_topology_selected(ALPHA),
        "related": statistics.own_rho_related(ALPHA),
        "rho_by_candidate": statistics.rho_by_candidate,
    }
    if topology in SEAM_PARTNER:
        seam = seam_pair_statistics(
            representations, BOARD_SIZE, topology, SEAM_PARTNER[topology], num_permutations=NUM_RESAMPLES,
            num_bootstrap_resamples=NUM_RESAMPLES, rng=np.random.default_rng([20261129, *rng_key, 1]),
        )
        result["seam_difference"] = seam.difference
        result["seam_selected"] = seam.own_gluing_selected(ALPHA)
    return result


def site_geometry(representations: np.ndarray, topology: str, rng_key: list[int]) -> dict:
    return {**selection(representations, topology, rng_key), **local_structure_summary(representations, topology, BOARD_SIZE)}


def bin_accuracy(bins: dict, low: int, high: int | None = None) -> float | None:
    """Prediction-weighted accuracy over the run-length bins whose lower edge is in [low, high]."""
    selected = [entry for label, entry in bins.items() if low <= int(label.split("-")[0].rstrip("+")) <= (high or 10 ** 6)]
    count = sum(entry["num_predictions"] for entry in selected)
    return sum(entry["accuracy"] * entry["num_predictions"] for entry in selected) / count if count else None


def inference_counts(record: dict, metadata: dict, infix: str) -> dict | None:
    key = f"held_out_{infix}edge_accuracy_by_directed_edge"
    if key not in record:
        return None
    inference = held_out_edge_inference(
        {"held_out_edge_accuracy_by_directed_edge": record[key]}, metadata["held_out_directed_edges"],
        int(metadata["num_test_walks_per_held_out_directed_edge"]), BOARD_SIZE * BOARD_SIZE,
    )
    return {
        class_name: None if inference[class_name] is None else {
            "num_inferred": inference[class_name]["num_inferred"],
            "num_edges": inference[class_name]["num_edges"],
            "class_inferred": inference[class_name]["inferred"],
            "walk_accuracy": inference[class_name]["walk_accuracy"],
            "edge_accuracies": [edge["accuracy"] for edge in inference[class_name]["edges"]],
        }
        for class_name in ("non_seam", "seam")
    }


def behaviour(record: dict, metadata: dict) -> dict:
    result = {
        "seen_move_accuracy": record["validation_destination_accuracy"],
        "held_out_final_move_accuracy": record["held_out_edge_accuracy"],
        "held_out_final_move_inference": inference_counts(record, metadata, ""),
        "held_out_mid_path_accuracy": record.get("held_out_mid_path_edge_accuracy"),
        "held_out_mid_path_inference": inference_counts(record, metadata, "mid_path_"),
    }
    seen_bins = record.get("validation_destination_accuracy_by_moves_since_last_shown_square")
    if seen_bins is not None:
        result.update(
            seen_move_accuracy_by_run_length=seen_bins,
            seen_move_accuracy_run_length_1=bin_accuracy(seen_bins, 1, 1),
            seen_move_accuracy_run_length_2_plus=bin_accuracy(seen_bins, 2),
        )
        held_bins = record["held_out_edge_accuracy_by_moves_since_last_shown_square"]
        result.update(
            held_out_final_move_accuracy_by_run_length=held_bins,
            held_out_final_move_accuracy_run_length_1=bin_accuracy(held_bins, 1, 1),
            held_out_final_move_accuracy_run_length_2_plus=bin_accuracy(held_bins, 2),
            held_out_mid_path_accuracy_by_run_length=record["held_out_mid_path_edge_accuracy_by_moves_since_last_shown_square"],
        )
    return result


def training_timeline(run_directory: Path, topology: str, evaluation_records: list[dict], metadata: dict, location_site: str) -> dict:
    """Accuracy step, formation steps (primary site, location at the last block) and held-out inference steps."""
    steps, accuracy_ok = accuracy_flags(evaluation_records, 0.90)
    primary_selected, location_selected = [], []
    for index, step in enumerate(steps):
        tokens, locations = load_representations(run_directory, step)
        primary_selected.append(selection(tokens[EMBEDDING_SITE_NAME], topology, [CANDIDATES.index(topology), 0, step, 0])["selected"])
        if location_site in locations:
            location_selected.append(selection(locations[location_site], topology, [CANDIDATES.index(topology), 0, step, 99])["selected"])
    inference_by_step = [inference_counts(record, metadata, "") for record in evaluation_records]
    mid_path_by_step = [inference_counts(record, metadata, "mid_path_") for record in evaluation_records]
    timeline = {
        "accuracy_step": first_persistent_step(steps, accuracy_ok),
        "primary_site_formation_step": first_persistent_step(steps, primary_selected),
        "primary_site_selected_at_any_checkpoint": any(primary_selected),
        "location_site": location_site,
    }
    if location_selected:
        timeline["location_formation_step"] = first_persistent_step(steps, location_selected)
        timeline["location_selected_at_any_checkpoint"] = any(location_selected)
    for name, series in (("final_move", inference_by_step), ("mid_path", mid_path_by_step)):
        if series[-1] is None:
            continue
        for class_name in ("non_seam", "seam"):
            if series[-1][class_name] is not None:
                timeline[f"{name}_{class_name}_inferred_step"] = first_persistent_step(steps, [entry[class_name]["class_inferred"] for entry in series])
    timeline["held_out_final_move_accuracy_by_step"] = {int(r["step"]): r["held_out_edge_accuracy"] for r in evaluation_records}
    timeline["held_out_mid_path_accuracy_by_step"] = {int(r["step"]): r.get("held_out_mid_path_edge_accuracy") for r in evaluation_records}
    timeline["seen_move_accuracy_by_step"] = {int(r["step"]): r["validation_destination_accuracy"] for r in evaluation_records}
    return timeline


def summarize_pilot_run(run_directory: Path, variant: str, timings: dict) -> dict:
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    topology = run_summary["topology"]
    evaluation_records = sorted(read_jsonl(run_directory / "evaluation_records.jsonl"), key=lambda record: record["step"])
    final_step = run_summary["checkpoint_steps"][-1]
    tokens, locations = load_representations(run_directory, final_step)
    n_layers = int(run_summary["architecture"]["n_layers"])
    topology_index = CANDIDATES.index(topology)
    return {
        "variant": variant,
        "topology": topology,
        "observation_probability": metadata["sparse_observation"]["observation_probability"],
        "n_layers": n_layers,
        "num_steps": final_step,
        "device": run_summary["device"],
        "git_commit": run_summary["git_commit"],
        "git_dirty": run_summary["git_dirty"],
        "training_minutes": run_summary["training_runtime_seconds"] / 60,
        "geometry_minutes": run_summary["geometry_runtime_seconds"] / 60,
        "wall_clock_minutes": timings.get((variant, topology), {}).get("wall_clock_seconds", float("nan")) / 60,
        "behaviour": behaviour(evaluation_records[-1], metadata),
        "token_geometry": {site: site_geometry(values, topology, [topology_index, 0, final_step, index]) for index, (site, values) in enumerate(tokens.items())},
        "location_geometry": {
            site: site_geometry(values, topology, [topology_index, 0, final_step, 50 + index])
            for index, (site, values) in enumerate(locations.items()) if site != EMBEDDING_SITE_NAME
        },
        "timeline": training_timeline(run_directory, topology, evaluation_records, metadata, f"blocks.{n_layers - 1}.hook_resid_post"),
        "weight_geometry": weight_geometry(run_directory, topology, final_step, metadata["square_labels"]),
        **step0_geometry(run_directory, topology, metadata["square_labels"]),
    }


def weight_geometry(run_directory: Path, topology: str, step: int, square_labels: list[int]) -> dict:
    """Square rows of the token embedding W_E and square columns of the unembedding W_U, by board position.

    Both are learned weights (no context mixing, chance structure at initialization). W_U is the readout a location
    estimate must be decoded with, so a coordinate-based (map) computation should leave board geometry in it.
    """
    model, _ = load_board_walk_checkpoint(checkpoint_path_for_step(run_directory / "checkpoints", step))
    labels = np.asarray(square_labels)
    topology_index = CANDIDATES.index(topology)
    matrices = {
        "W_E": model.W_E.detach().cpu().numpy()[labels].astype(np.float64),
        "W_U": model.W_U.detach().cpu().numpy()[:, labels].T.astype(np.float64),
    }
    return {name: site_geometry(values, topology, [topology_index, 0, step, 90 + index]) for index, (name, values) in enumerate(matrices.items())}


def step0_geometry(run_directory: Path, topology: str, square_labels: list[int]) -> dict:
    """Geometry of the untrained model (step 0): the context-mixing baseline for every contextual site."""
    tokens, locations = load_representations(run_directory, 0)
    topology_index = CANDIDATES.index(topology)
    return {
        "token_geometry_step0": {site: site_geometry(values, topology, [topology_index, 0, 0, index]) for index, (site, values) in enumerate(tokens.items())},
        "location_geometry_step0": {
            site: site_geometry(values, topology, [topology_index, 0, 0, 50 + index])
            for index, (site, values) in enumerate(locations.items()) if site != EMBEDDING_SITE_NAME
        },
        "weight_geometry_step0": weight_geometry(run_directory, topology, 0, square_labels),
    }


def summarize_dense_baseline(dense_results: Path, topology: str, step: int) -> dict:
    """Pre-registration 02 model (p = 1) at one checkpoint; location reps computed here from its checkpoint (CPU)."""
    run_directory = dense_results / f"{topology}_seed0"
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    run_summary = json.loads((run_directory / "run_summary.json").read_text())
    record = next(r for r in read_jsonl(run_directory / "evaluation_records.jsonl") if r["step"] == step)
    tokens, _ = load_representations(run_directory, step)
    data = run_summary["resolved_config"]["data"]
    datasets = build_board_walk_datasets(
        topology, BOARD_SIZE, int(data["num_train_walks"]), int(data["walk_length_in_moves"]), int(data["num_held_out_edges"]),
        int(data["num_test_walks_per_held_out_directed_edge"]), int(data["num_validation_walks"]), 0, float(data["seam_edge_fraction"]),
    )
    if datasets.square_labels.tolist() != metadata["square_labels"]:
        raise ValueError("Rebuilt dense datasets do not match the campaign run (labels differ).")
    num_moves = int(data["walk_length_in_moves"])
    _, current = convert_dense_walks_to_sparse_observation(
        datasets.validation_sequences, np.ones((datasets.validation_sequences.shape[0], num_moves + 1), dtype=bool), datasets.vocabulary
    )
    model, loaded_step = load_board_walk_checkpoint(checkpoint_path_for_step(run_directory / "checkpoints", step))
    assert loaded_step == step
    n_layers = model.cfg.n_layers
    sites = [f"blocks.{layer}.hook_resid_post" for layer in range(n_layers)]
    with torch.no_grad():
        locations = extract_current_location_representations(
            model, datasets.validation_sequences, current, datasets.square_labels, BOARD_SIZE, sites=sites
        ).representations_by_site
    topology_index = CANDIDATES.index(topology)
    return {
        "variant": f"dense_p1_layers{n_layers}_step{step}",
        "topology": topology,
        "observation_probability": 1.0,
        "n_layers": n_layers,
        "num_steps": step,
        "of_total_steps": run_summary["checkpoint_steps"][-1],
        "training_minutes_full_run": run_summary["training_runtime_seconds"] / 60,
        "behaviour": behaviour(record, metadata),
        "token_geometry": {site: site_geometry(values, topology, [topology_index, 0, step, index]) for index, (site, values) in enumerate(tokens.items())},
        "location_geometry": {site: site_geometry(values, topology, [topology_index, 0, step, 50 + index]) for index, (site, values) in enumerate(locations.items())},
        "weight_geometry": weight_geometry(run_directory, topology, step, metadata["square_labels"]),
    }


# --------------------------------------------------------------------------- tables

def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(value)
    return f"{value:.{digits}f}"


def inferred(inference: dict | None) -> str:
    if inference is None:
        return "-"
    parts = []
    for class_name, label in (("non_seam", "non-seam"), ("seam", "seam")):
        if inference[class_name] is not None:
            parts.append(f"{inference[class_name]['num_inferred']}/{inference[class_name]['num_edges']} {label}")
    return ", ".join(parts)


def site_label(site: str) -> str:
    if site == EMBEDDING_SITE_NAME:
        return "emb"
    return f"L{int(site.split('.')[1]) + 1}" if site.startswith("blocks.") else site


def headline_table(rows: list[dict]) -> list[str]:
    """One line per run: behaviour, embedding-site (primary) geometry and after-block token RSA (final checkpoint)."""
    lines = ["## Headline (final checkpoint; emb = pre-registered primary site blocks.0.hook_resid_pre)", "",
             "| run | board | p | layers | steps | train min | seen acc | held-out final-move acc (seam / non-seam) | final-move INFERRED | "
             "mid-path acc | mid-path INFERRED | emb rho own | emb margin | emb SELECTED (seam) | emb nbr recall | "
             "rho own after L1 / L2 / ... |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        b, g = row["behaviour"], row["token_geometry"]
        emb = g[EMBEDDING_SITE_NAME]
        classes = b["held_out_final_move_inference"]
        seam_split = f"{fmt(classes['seam']['walk_accuracy'], 3)} / " if classes["seam"] else "- / "
        seam_split += fmt(classes["non_seam"]["walk_accuracy"], 3)
        after = " / ".join(fmt(g[site]["rho_own"]) for site in g if site != EMBEDDING_SITE_NAME)
        lines.append(
            f"| {row['variant']} | {row['topology']} | {fmt(row['observation_probability'])} | {row['n_layers']} | {row['num_steps']} | "
            f"{fmt(row.get('training_minutes'), 1)} | {fmt(b['seen_move_accuracy'], 3)} | {fmt(b['held_out_final_move_accuracy'], 3)} ({seam_split}) | "
            f"{inferred(classes)} | {fmt(b['held_out_mid_path_accuracy'], 3)} | {inferred(b['held_out_mid_path_inference'])} | "
            f"{fmt(emb['rho_own'])} | {fmt(emb['margin'], 3)} | {fmt(emb['selected'])} ({fmt(emb.get('seam_selected'))}) | "
            f"{fmt(emb['neighbour_recall'])} | {after} |"
        )
    return lines + [""]


def write_tables(path: Path, rows: list[dict]) -> None:
    lines = ["# Map-forcing pilot: generated tables (EXPLORATORY; numbers from pilot_metrics.json)", ""]
    lines += headline_table(rows)
    lines += ["## Behaviour (final checkpoint)", "",
              "| run | topology | p | layers | steps | train min | seen acc all | seen k=1 | seen k>=2 | held-out final-move acc | final-move k=1 / k>=2 | final-move INFERRED | mid-path acc | mid-path INFERRED |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        b = row["behaviour"]
        lines.append(
            f"| {row['variant']} | {row['topology']} | {fmt(row['observation_probability'])} | {row['n_layers']} | {row['num_steps']} | "
            f"{fmt(row.get('training_minutes'), 1)} | {fmt(b['seen_move_accuracy'], 3)} | {fmt(b.get('seen_move_accuracy_run_length_1'), 3)} | "
            f"{fmt(b.get('seen_move_accuracy_run_length_2_plus'), 3)} | {fmt(b['held_out_final_move_accuracy'], 3)} | "
            f"{fmt(b.get('held_out_final_move_accuracy_run_length_1'), 3)} / {fmt(b.get('held_out_final_move_accuracy_run_length_2_plus'), 3)} | "
            f"{inferred(b['held_out_final_move_inference'])} | {fmt(b['held_out_mid_path_accuracy'], 3)} | {inferred(b['held_out_mid_path_inference'])} |"
        )
    for kind, title in (
        ("token", "Square-token geometry (emb = blocks.0.hook_resid_pre = pre-registered primary site)"),
        ("location", "Current-location geometry at direction positions (L<k> = after block k)"),
        ("weight", "Weight geometry: token embedding rows W_E and unembedding columns W_U of the 64 squares"),
    ):
        lines += ["", f"## {title}", "", "Final checkpoint of each run, then each pilot run at step 0 (untrained: the context-mixing baseline).", "",
                  "| run | topology | site | rho own | margin (vs) | SELECTED | seam SELECTED | nbr recall (chance) | mean abs cos | PR | Dirichlet | coord probe R2 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        blocks = [(row, row[f"{kind}_geometry"], row["variant"]) for row in rows]
        blocks += [(row, row[f"{kind}_geometry_step0"], f"{row['variant']} @ step 0") for row in rows if f"{kind}_geometry_step0" in row]
        for row, block, label in blocks:
            for site, g in block.items():
                lines.append(
                    f"| {label} | {row['topology']} | {site_label(site)} | {fmt(g['rho_own'])} | {fmt(g['margin'], 3)} ({g['best_other']}) | "
                    f"{fmt(g['selected'])} | {fmt(g.get('seam_selected'))} | {fmt(g['neighbour_recall'])} ({fmt(g['neighbour_recall_chance'])}) | "
                    f"{fmt(g['mean_absolute_cosine'])} | {fmt(g['participation_ratio'], 1)} | {fmt(g['normalized_dirichlet_energy'])} | {fmt(g['coordinate_probe_r2'])} |"
                )
    lines += ["", "## Timeline (pilot runs; persistent = at that checkpoint and every later one)", "",
              "| run | topology | accuracy step | primary-site formation | location (last block) formation | final-move inferred steps | mid-path inferred steps |",
              "|---|---|---|---|---|---|---|"]
    for row in rows:
        t = row.get("timeline")
        if t is None:
            continue
        final_move = ", ".join(f"{c}: {t[k]}" for c in ("non_seam", "seam") if (k := f"final_move_{c}_inferred_step") in t)
        mid_path = ", ".join(f"{c}: {t[k]}" for c in ("non_seam", "seam") if (k := f"mid_path_{c}_inferred_step") in t)
        lines.append(
            f"| {row['variant']} | {row['topology']} | {t['accuracy_step']} | {t['primary_site_formation_step']} "
            f"(any: {fmt(t['primary_site_selected_at_any_checkpoint'])}) | {t.get('location_formation_step')} "
            f"(any: {fmt(t.get('location_selected_at_any_checkpoint'))}) | {final_move} | {mid_path} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot-root", type=Path, default=DEFAULT_PILOT_ROOT)
    parser.add_argument("--dense-results", type=Path, default=DEFAULT_DENSE_RESULTS)
    parser.add_argument("--dense-steps", type=int, nargs="*", default=[0, 10000, 20000])
    args = parser.parse_args()

    timings = {}
    timing_path = args.pilot_root / "pilot_run_timings.jsonl"
    if timing_path.exists():
        for record in read_jsonl(timing_path):
            if record["return_code"] == 0:
                timings[(record["variant"], record["topology"])] = record
    rows = []
    for topology in ("flat_grid", "torus"):
        if (args.dense_results / f"{topology}_seed0").exists():
            for step in args.dense_steps:
                rows.append(summarize_dense_baseline(args.dense_results, topology, step))
                print(f"[pilot-summary] dense baseline {topology} step {step}", flush=True)
        for experiment_directory in sorted(args.pilot_root.glob(f"{PILOT_EXPERIMENT_PREFIX}*")):
            run_directory = experiment_directory / f"{topology}_seed0"
            if (run_directory / "run_summary.json").exists():
                variant = experiment_directory.name[len(PILOT_EXPERIMENT_PREFIX):]
                rows.append(summarize_pilot_run(run_directory, variant, timings))
                print(f"[pilot-summary] {variant} {topology}", flush=True)
    (args.pilot_root / "pilot_metrics.json").write_text(json.dumps(rows, indent=1, default=float))
    write_tables(args.pilot_root / "pilot_tables.md", rows)
    print(f"[pilot-summary] wrote {args.pilot_root / 'pilot_metrics.json'} and {args.pilot_root / 'pilot_tables.md'}")


if __name__ == "__main__":
    main()
