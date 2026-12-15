"""Distance-query loss and per-checkpoint distance evaluation for the distance-supervised board models.

Used by src/training/train_board_walk_transformer.py only when a run has distance supervision
(BoardWalkDatasets.distance_supervision is not None); walk-only runs never import-call anything here.

A query is [DIST, token(A), token(B), bin token, padding...] (src/data/board_edge_lengths_and_distance_queries.py).
The model input is sequence[:, :-1], so the logits at position 2 (the B token) predict the bin token at position 3.
That is the ONLY loss target of a query: cross-entropy over the full vocabulary, mean over the queries of the batch.

Evaluation at a checkpoint: every ordered pair (A, B), A != B (8x8: 4,032), fed as the same padded query sequence
used in training (the bin token sits after the scored position, so causal attention hides it from its own prediction).
Saved per checkpoint in ``distance_predictions/step_XXXXXX.npz`` (all [V, V], row A, column B, node-index order;
the diagonal is never queried):
    predicted_bin                     int16   argmax restricted to the bin tokens (-1 on the diagonal)
    unrestricted_argmax_is_bin_token  bool    whether the argmax over the FULL vocabulary is a bin token
    unrestricted_argmax_token_id      int16   that full-vocabulary argmax token id (-1 on the diagonal)
    bin_logits                        float32 [V, V, num_bins] the logits of the bin tokens (0 on the diagonal)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer

from src.data.board_edge_lengths_and_distance_queries import QUERY_BIN_TARGET_POSITION, BoardDistanceSupervision

DISTANCE_PREDICTIONS_DIRECTORY_NAME = "distance_predictions"


def distance_query_target_mask(sequences: torch.Tensor, dist_token_id: int) -> torch.Tensor:
    """Bool [batch, seq-1]: True only at the logit position that predicts the bin token of a query row.

    Rows that do not start with the DIST token (walks) are all False.
    """
    mask = torch.zeros(sequences.shape[0], sequences.shape[1] - 1, dtype=torch.bool, device=sequences.device)
    mask[:, QUERY_BIN_TARGET_POSITION - 1] = sequences[:, 0] == dist_token_id
    return mask


def compute_distance_query_loss(logits: torch.Tensor, query_sequences: torch.Tensor, dist_token_id: int) -> torch.Tensor:
    """Mean cross-entropy (full vocabulary) of the bin token over the query rows.

    ``logits`` [batch, seq-1, vocab] are the model outputs for ``query_sequences[:, :-1]``.
    """
    mask = distance_query_target_mask(query_sequences, dist_token_id)
    if not bool(mask.any()):
        raise ValueError("No distance-query rows in this batch.")
    targets = query_sequences[:, 1:]
    return F.cross_entropy(logits[mask].float(), targets[mask], reduction="mean")


def distance_predictions_path_for_step(run_directory: Path, step: int) -> Path:
    return Path(run_directory) / DISTANCE_PREDICTIONS_DIRECTORY_NAME / f"step_{step:06d}.npz"


@torch.no_grad()
def predict_distance_bins_for_all_ordered_pairs(
    model: HookedTransformer, supervision: BoardDistanceSupervision, batch_size: int = 512
) -> dict[str, np.ndarray]:
    """The arrays of the module docstring, plus ``query_loss`` [V, V] (cross-entropy of the true bin; 0 on the diagonal)."""
    was_training = model.training
    model.eval()
    vocabulary = supervision.vocabulary
    num_nodes = supervision.true_distances.shape[0]
    first_bin_token, num_bins = vocabulary.distance_bin_token_ids[0], vocabulary.num_bins
    sequences = supervision.all_query_sequences
    device = model.cfg.device
    scored_logits = []
    for start in range(0, sequences.shape[0], batch_size):
        tokens = torch.from_numpy(sequences[start : start + batch_size, :-1]).to(device)
        scored_logits.append(model(tokens)[:, QUERY_BIN_TARGET_POSITION - 1, :].float().cpu())
    logits = torch.cat(scored_logits, dim=0)  # [num ordered pairs, vocab]
    targets = torch.from_numpy(sequences[:, QUERY_BIN_TARGET_POSITION])
    bin_logits = logits[:, first_bin_token : first_bin_token + num_bins]
    unrestricted_argmax = logits.argmax(dim=-1)
    rows, columns = supervision.all_ordered_pairs[:, 0], supervision.all_ordered_pairs[:, 1]

    def to_matrix(values: np.ndarray, dtype, fill) -> np.ndarray:
        matrix = np.full((num_nodes, num_nodes) + values.shape[1:], fill, dtype=dtype)
        matrix[rows, columns] = values
        return matrix

    arrays = {
        "predicted_bin": to_matrix(bin_logits.argmax(dim=-1).numpy(), np.int16, -1),
        "unrestricted_argmax_is_bin_token": to_matrix(
            ((unrestricted_argmax >= first_bin_token) & (unrestricted_argmax < first_bin_token + num_bins)).numpy(), bool, False
        ),
        "unrestricted_argmax_token_id": to_matrix(unrestricted_argmax.numpy(), np.int16, -1),
        "bin_logits": to_matrix(bin_logits.numpy(), np.float32, 0.0),
        "query_loss": to_matrix(F.cross_entropy(logits, targets, reduction="none").numpy(), np.float32, 0.0),
    }
    if was_training:
        model.train()
    return arrays


def summarize_distance_predictions_by_pair_class(arrays: dict[str, np.ndarray], supervision: BoardDistanceSupervision) -> dict:
    """{class: metrics} over ORDERED pairs, for the three pair classes, the held_out_dependent sub-labels
    ("held_out_dependent__lr_seam", "..__tb_seam", "..__non_seam", "..__more_than_one_kind") and "all_pairs".

    Same key names as src/analysis/board_distance_supervision_metrics.distance_accuracy_by_pair_class:
    num_pairs                                 number of ORDERED pairs in the class
    exact_bin_accuracy                        restricted-argmax bin == bin(d_true)
    mean_absolute_error_edge_units            mean |predicted_bin - bin(d_true)| * bin_width (0 for a perfect model)
    mean_absolute_error_to_unbinned_distance  mean |predicted_bin * bin_width - d_true| (curved: > 0 even when exact)
    unrestricted_argmax_is_bin_token_fraction, mean_query_loss
    Empty classes are reported with num_pairs 0 and None metrics.
    """
    bin_width = supervision.vocabulary.bin_width
    true_bins = supervision.true_distance_bins()
    predicted = arrays["predicted_bin"].astype(np.int64)
    masks = supervision.ordered_pair_class_masks()
    masks["all_pairs"] = ~np.eye(predicted.shape[0], dtype=bool)
    summary = {}
    for name, mask in masks.items():
        count = int(mask.sum())
        if count == 0:
            summary[name] = {"num_pairs": 0, "exact_bin_accuracy": None, "mean_absolute_error_edge_units": None,
                             "mean_absolute_error_to_unbinned_distance": None,
                             "unrestricted_argmax_is_bin_token_fraction": None, "mean_query_loss": None}
            continue
        summary[name] = {
            "num_pairs": count,
            "exact_bin_accuracy": float((predicted[mask] == true_bins[mask]).mean()),
            "mean_absolute_error_edge_units": float(np.abs(predicted[mask] - true_bins[mask]).mean() * bin_width),
            "mean_absolute_error_to_unbinned_distance": float(np.abs(predicted[mask] * bin_width - supervision.true_distances[mask]).mean()),
            "unrestricted_argmax_is_bin_token_fraction": float(arrays["unrestricted_argmax_is_bin_token"][mask].mean()),
            "mean_query_loss": float(arrays["query_loss"][mask].mean()),
        }
    return summary


def evaluate_and_save_distance_predictions(
    model: HookedTransformer, supervision: BoardDistanceSupervision, run_directory: Path, step: int, batch_size: int = 512
) -> dict:
    """Write distance_predictions/step_XXXXXX.npz and return the keys to add to the checkpoint's evaluation record:
    ``distance_by_pair_class`` (summarize_distance_predictions_by_pair_class) and ``distance_predictions_path``."""
    arrays = predict_distance_bins_for_all_ordered_pairs(model, supervision, batch_size)
    path = distance_predictions_path_for_step(run_directory, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{name: values for name, values in arrays.items() if name != "query_loss"})
    return {
        "distance_by_pair_class": summarize_distance_predictions_by_pair_class(arrays, supervision),
        "distance_predictions_path": str(path.relative_to(run_directory)),
    }
