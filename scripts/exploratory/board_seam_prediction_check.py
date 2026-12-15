"""EXPLORATORY (post hoc, not pre-registered): what do the map-forcing models predict when a held-out move crosses a
FLIPPED seam? (pre-registration 07 campaign, mobius and klein_bottle, seeds 0-2.)

The pre-registered summary found that mobius and klein_bottle embeddings look like their straight twins (cylinder /
torus) and that mobius seam held-out edges were not inferred. This check classifies the model's argmax prediction on
the held-out test walks:

  final-move test  scored move = the held-out move u -> v (direction d), from the last shown square through a run of k
                   moves. Reference square r = u.
  mid-path test    held-out move u -> v (direction d1, v hidden), then one seen move v -> w (direction d2); scored w.
                   Reference square r = v.

Classes (first match wins):
  correct             the true answer (v, or w)
  straight_gluing     the answer if the held-out move crossed the seam WITHOUT the flip: the twin topology's
                      destination of d from u (cylinder for mobius, torus for klein_bottle), then (mid-path) d2 from
                      there in the twin
  reference_square    r itself (as if the scored move had not happened)
  trained_neighbour   a neighbour of r on the training graph (a seen move from r) other than the classes above
  other_square        any other square
  not_a_square        a direction or BOS token
A held-out seam edge whose straight answer equals the true answer (klein_bottle's top/bottom seam is glued straight)
cannot tell the two gluings apart; its walks are reported as "flip-irrelevant" and kept out of the main table.

Checkpoints are read from results/board_map_forcing_8x8/<run>/checkpoints/ (gitignored). --download fetches the needed
step_XXXXXX.pt files from the Modal Volume (`modal volume get`, a free download; no runs). Evaluation is on the CPU;
the final-checkpoint overall held-out accuracy is compared with the run's recorded (CUDA) evaluation as a check.

Usage:
  .venv/bin/python scripts/exploratory/board_seam_prediction_check.py --download
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src.data.board_topologies import (  # noqa: E402
    DIRECTIONS,
    build_board_move_table,
    build_undirected_adjacency_matrix,
    compute_geodesic_distance_matrix,
)
from src.data.generate_board_random_walks import (  # noqa: E402
    final_square_positions,
    held_out_edges_to_directed_edges,
    invert_square_labels,
)
from src.training.train_board_walk_transformer import (  # noqa: E402
    build_board_walk_datasets,
    checkpoint_path_for_step,
    load_board_walk_checkpoint,
)

EXPERIMENT_DIRECTORY = REPO_ROOT / "results" / "board_map_forcing_8x8"
OUTPUT_DIRECTORY = REPO_ROOT / "results" / "exploratory" / "board_seam_prediction_check"
VOLUME, MODAL = "neuro240-results", str(Path(sys.executable).parent / "modal")  # the venv's modal CLI
STRAIGHT_TWIN = {"mobius": "cylinder", "klein_bottle": "torus"}
RUNS = [f"{topology}_seed{seed}" for topology in STRAIGHT_TWIN for seed in (0, 1, 2)]
STEPS = (500, 1000, 2000, 5000, 10000, 20000)
CLASSES = ("correct", "straight_gluing", "reference_square", "trained_neighbour", "other_square", "not_a_square")
BOARD_SIZE = 8


def download_checkpoints(runs: list[str], steps: tuple[int, ...]) -> None:
    for run in runs:
        for step in steps:
            local = checkpoint_path_for_step(EXPERIMENT_DIRECTORY / run / "checkpoints", step)
            if local.exists():
                continue
            local.parent.mkdir(parents=True, exist_ok=True)
            remote = f"board_runs/board_map_forcing_8x8/{run}/checkpoints/{local.name}"
            subprocess.run([MODAL, "volume", "get", "--force", VOLUME, remote, str(local)], check=True, capture_output=True, text=True)
            print(f"[download] {remote}", flush=True)


def classify(prediction_node: int | None, correct: int, straight: int | None, reference: int, training_adjacency: np.ndarray) -> str:
    if prediction_node is None:
        return "not_a_square"
    if prediction_node == correct:
        return "correct"
    if straight is not None and prediction_node == straight:
        return "straight_gluing"
    if prediction_node == reference:
        return "reference_square"
    if training_adjacency[reference, prediction_node]:
        return "trained_neighbour"
    return "other_square"


def build_run_datasets(run_directory: Path):
    summary = json.loads((run_directory / "run_summary.json").read_text())
    metadata = json.loads((run_directory / "dataset_metadata.json").read_text())
    data = summary["resolved_config"]["data"]
    datasets = build_board_walk_datasets(
        summary["topology"], BOARD_SIZE, int(data["num_train_walks"]), int(data["walk_length_in_moves"]),
        int(data["num_held_out_edges"]), int(data["num_test_walks_per_held_out_directed_edge"]), int(data["num_validation_walks"]),
        int(summary["seed"]), float(data["seam_edge_fraction"]), sequence_format=data["sequence_format"],
        observation_probability=float(data["observation_probability"]),
        mid_path_num_moves_after_held_out_move=int(data["mid_path_num_moves_after_held_out_move"]),
    )
    if datasets.square_labels.tolist() != metadata["square_labels"] or \
            datasets.metadata["held_out_undirected_edges"] != metadata["held_out_undirected_edges"]:
        raise ValueError(f"{run_directory}: rebuilt datasets do not match the run's metadata")
    return summary, metadata, datasets


def walk_references(topology: str, datasets, test: str) -> list[dict]:
    """Per test walk: correct node, straight-gluing node, reference node, seam flags."""
    move = build_board_move_table(topology, BOARD_SIZE)
    twin = build_board_move_table(STRAIGHT_TWIN[topology], BOARD_SIZE)
    node_of_token = invert_square_labels(datasets.square_labels)
    num_nodes = BOARD_SIZE * BOARD_SIZE
    if test == "final_move":
        sequences, targets, seam = datasets.test_sequences, datasets.test_target_directed_edges, datasets.test_target_is_seam_crossing
    else:
        sequences, targets, seam = (datasets.mid_path_test_sequences, datasets.mid_path_test_target_directed_edges,
                                    datasets.mid_path_test_target_is_seam_crossing)
    final = final_square_positions(sequences, datasets.vocabulary)
    references = []
    for sequence, (source, destination), position, is_seam in zip(sequences, targets, final, seam):
        source, destination = int(source), int(destination)
        held_out_direction = next(d for d in DIRECTIONS if move[(source, d)] == destination)
        straight = twin[(source, held_out_direction)]
        if test == "final_move":
            correct, reference = destination, source
        else:
            last_direction = DIRECTIONS[int(sequence[position - 1]) - num_nodes]
            correct, reference = int(node_of_token[sequence[position]]), destination
            if move[(destination, last_direction)] != correct:
                raise ValueError("mid-path walk does not end with the recorded final move")
            straight = None if straight is None else twin[(straight, last_direction)]
        references.append({"correct": correct, "straight": straight, "reference": reference, "is_seam": bool(is_seam),
                           "flip_relevant": straight != correct, "edge": (min(source, destination), max(source, destination)),
                           "direction": held_out_direction})
    return references


@torch.no_grad()
def predicted_nodes(model, sequences: np.ndarray, vocabulary, node_of_token: np.ndarray, batch_size: int = 512) -> list[int | None]:
    final = final_square_positions(sequences, vocabulary)
    predictions = []
    for start in range(0, sequences.shape[0], batch_size):
        tokens = torch.from_numpy(sequences[start:start + batch_size, :-1])
        logits = model(tokens)
        rows = np.arange(tokens.shape[0])
        argmax = logits[rows, final[start:start + batch_size] - 1].argmax(dim=-1).numpy()
        predictions += [int(node_of_token[token]) if token < vocabulary.num_node_tokens else None for token in argmax]
    return predictions


def check_run(run: str, steps: tuple[int, ...]) -> dict:
    run_directory = EXPERIMENT_DIRECTORY / run
    summary, metadata, datasets = build_run_datasets(run_directory)
    topology = summary["topology"]
    held_out = [tuple(edge) for edge in metadata["held_out_undirected_edges"]]
    training_adjacency = build_undirected_adjacency_matrix(topology, BOARD_SIZE).copy()
    for u, v in held_out_edges_to_directed_edges(held_out):
        training_adjacency[u, v] = False
    node_of_token = invert_square_labels(datasets.square_labels)
    geodesics = compute_geodesic_distance_matrix(topology, BOARD_SIZE)  # true (full) board
    references = {test: walk_references(topology, datasets, test) for test in ("final_move", "mid_path")}
    recorded = {r["step"]: r for r in (json.loads(line) for line in (run_directory / "evaluation_records.jsonl").read_text().splitlines())}
    result = {"run": run, "topology": topology, "seed": summary["seed"], "straight_twin": STRAIGHT_TWIN[topology],
              "held_out_seam_edges": [{"edge": list(r["edge"]), "direction": r["direction"], "flip_relevant": r["flip_relevant"]}
                                      for r in references["final_move"] if r["is_seam"]][::64],
              "by_step": {}}
    for step in steps:
        path = checkpoint_path_for_step(run_directory / "checkpoints", step)
        if not path.exists():
            continue
        model, _ = load_board_walk_checkpoint(path)
        entry = {}
        for test, sequences in (("final_move", datasets.test_sequences), ("mid_path", datasets.mid_path_test_sequences)):
            predictions = predicted_nodes(model, sequences, datasets.vocabulary, node_of_token)
            groups = {"seam_flip_relevant": Counter(), "seam_flip_irrelevant": Counter(), "non_seam": Counter()}
            wrong = Counter()  # flip-relevant seam walks: where do the wrong square predictions land?
            for prediction, reference in zip(predictions, references[test]):
                group = ("seam_flip_relevant" if reference["flip_relevant"] else "seam_flip_irrelevant") if reference["is_seam"] else "non_seam"
                groups[group][classify(prediction, reference["correct"], reference["straight"], reference["reference"],
                                       training_adjacency)] += 1
                if group == "seam_flip_relevant" and prediction is not None and prediction != reference["correct"]:
                    distance = int(geodesics[prediction, reference["correct"]])
                    wrong[f"distance_to_correct_{min(distance, 5)}{'+' if distance >= 5 else ''}"] += 1
                    wrong["same_column_as_correct"] += prediction % BOARD_SIZE == reference["correct"] % BOARD_SIZE
                    wrong["same_row_as_correct"] += prediction // BOARD_SIZE == reference["correct"] // BOARD_SIZE
                    wrong["num_wrong_square_predictions"] += 1
                    if reference["straight"] is not None:  # row strictly between the flipped (correct) and unflipped rows?
                        rows = sorted((reference["correct"] // BOARD_SIZE, reference["straight"] // BOARD_SIZE))
                        wrong["row_strictly_between_correct_and_straight_rows"] += rows[0] < prediction // BOARD_SIZE < rows[1]
            entry[test] = {group: {name: counts.get(name, 0) for name in CLASSES} for group, counts in groups.items()}
            entry[test]["flip_relevant_wrong_square_details"] = dict(sorted(wrong.items()))
            accuracy = float(np.mean([p == r["correct"] for p, r in zip(predictions, references[test])]))
            key = "held_out_edge_accuracy" if test == "final_move" else "held_out_mid_path_edge_accuracy"
            entry[test]["cpu_accuracy"] = accuracy
            entry[test]["recorded_accuracy"] = recorded.get(step, {}).get(key)
        result["by_step"][str(step)] = entry
        print(f"[seam-check] {run} step {step}", flush=True)
    return result


def table_lines(results: list[dict], step: str, test: str, group: str) -> list[str]:
    lines = [f"| model | walks | " + " | ".join(CLASSES) + " |", "|---|---|" + "---|" * len(CLASSES)]
    for result in results:
        counts = result["by_step"].get(step, {}).get(test, {}).get(group)
        if counts is None:
            continue
        lines.append(f"| {result['run']} | {sum(counts.values())} | " + " | ".join(str(counts[name]) for name in CLASSES) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="fetch missing checkpoints from the Modal Volume first")
    args = parser.parse_args()
    if args.download:
        download_checkpoints(RUNS, STEPS)
    results = [check_run(run, STEPS) for run in RUNS]
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIRECTORY / "seam_prediction_counts.json").write_text(json.dumps(results, indent=1))
    lines = ["# Seam-prediction check: generated tables (EXPLORATORY; from seam_prediction_counts.json)", ""]
    for test in ("final_move", "mid_path"):
        for group in ("seam_flip_relevant", "seam_flip_irrelevant", "non_seam"):
            lines += [f"## {test}, {group}, step 20000", ""] + table_lines(results, "20000", test, group) + [""]
    lines += ["## Over training: final_move, seam_flip_relevant (correct / straight_gluing / other classes)", "",
              "| model | " + " | ".join(f"step {s}" for s in STEPS) + " |", "|---|" + "---|" * len(STEPS)]
    for result in results:
        cells = []
        for step in STEPS:
            counts = result["by_step"].get(str(step), {}).get("final_move", {}).get("seam_flip_relevant")
            cells.append("-" if counts is None else
                         f"{counts['correct']} / {counts['straight_gluing']} / {sum(counts.values()) - counts['correct'] - counts['straight_gluing']}")
        lines.append(f"| {result['run']} | " + " | ".join(cells) + " |")
    detail_keys = ["num_wrong_square_predictions", "distance_to_correct_1", "distance_to_correct_2", "distance_to_correct_3",
                   "distance_to_correct_4", "distance_to_correct_5+", "same_column_as_correct", "same_row_as_correct",
                   "row_strictly_between_correct_and_straight_rows"]
    for test in ("final_move", "mid_path"):
        lines += ["", f"## {test}, seam_flip_relevant, step 20000: where the wrong square predictions land", "",
                  "| model | " + " | ".join(key.replace("_", " ") for key in detail_keys) + " |", "|---|" + "---|" * len(detail_keys)]
        for result in results:
            details = result["by_step"].get("20000", {}).get(test, {}).get("flip_relevant_wrong_square_details", {})
            lines.append(f"| {result['run']} | " + " | ".join(str(details.get(key, 0)) for key in detail_keys) + " |")
    lines += ["", "## CPU re-evaluation vs the recorded (CUDA) accuracy, step 20000", "",
              "| model | final-move CPU | final-move recorded | mid-path CPU | mid-path recorded |", "|---|---|---|---|---|"]
    for result in results:
        final = result["by_step"].get("20000", {})
        if final:
            lines.append(f"| {result['run']} | {final['final_move']['cpu_accuracy']:.4f} | {final['final_move']['recorded_accuracy']:.4f} | "
                         f"{final['mid_path']['cpu_accuracy']:.4f} | {final['mid_path']['recorded_accuracy']:.4f} |")
    (OUTPUT_DIRECTORY / "seam_prediction_tables.md").write_text("\n".join(lines) + "\n")
    print(f"[seam-check] wrote {OUTPUT_DIRECTORY / 'seam_prediction_counts.json'} and seam_prediction_tables.md")


if __name__ == "__main__":
    main()
