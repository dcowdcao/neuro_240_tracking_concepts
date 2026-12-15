"""Does a board-walk model compute the same thing on another device as on the CPU? (Pre-registration 07, device.)

The same procedure as pre-registration 02's MPS check (tests/test_board_walk_preregistered_analysis.py,
test_mps_matches_cpu_for_the_full_size_architecture), as a function, so the Modal validity check can run it on the
container's CUDA device: one forward pass over validation walks (logits and every residual site) and a 20-step
training-loss trajectory, from the same initialization and batches on both devices. Tolerances are pre-registration
02's: 1e-4 for activations and logits, 1e-3 for the loss trajectory. The function returns numbers, not metrics of
any trained model.
"""

from __future__ import annotations

import numpy as np
import torch

from src.analysis.board_representation_geometry import board_residual_stream_site_names
from src.models.build_board_walk_transformer import (
    BoardWalkTransformerArchitecture,
    build_board_walk_transformer_from_architecture,
)
from src.training.train_board_walk_transformer import (
    BoardWalkTrainingConfig,
    EpochShuffledBatchSampler,
    build_adamw_optimizer,
    build_board_walk_datasets,
    compute_next_token_losses,
    learning_rate_at_step,
)

ACTIVATION_TOLERANCE = 1e-4
LOSS_TRAJECTORY_TOLERANCE = 1e-3


def _forward_and_short_training(model, datasets, sites: list[str], config: BoardWalkTrainingConfig, device: str):
    tokens = torch.from_numpy(datasets.validation_sequences).to(device)
    model.eval()
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens, names_filter=lambda name: name in sites)
    activations = {site: cache[site].float().cpu() for site in sites}
    model.train()
    optimizer = build_adamw_optimizer(model, config)
    sampler = EpochShuffledBatchSampler(datasets.train_sequences.shape[0], config.batch_size, 0)
    padding = datasets.vocabulary.bos_token_id if datasets.sequence_format != "dense" else None
    losses = []
    for step in range(config.num_steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at_step(step, config)
        batch = torch.from_numpy(datasets.train_sequences[sampler.next_batch_indices()]).to(device)
        loss = compute_next_token_losses(model(batch[:, :-1]), batch, datasets.vocabulary.num_node_tokens, padding)["destination_node_loss"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    return logits.float().cpu(), activations, np.array(losses)


def compare_board_walk_model_across_devices(
    device: str,
    model_config: dict,
    sequence_format: str = "sparse_observation",
    observation_probability: float = 0.5,
    topology: str = "klein_bottle",
    seed: int = 123,
    num_steps: int = 20,
) -> dict:
    """Max |CPU - device| differences of logits, residual sites and a short loss trajectory, plus pass flags."""
    format_options = {} if sequence_format == "dense" else dict(
        sequence_format=sequence_format, observation_probability=observation_probability
    )
    datasets = build_board_walk_datasets(topology, 8, 512, 32, 8, 1, 64, seed=seed, **format_options)
    architecture = BoardWalkTransformerArchitecture(
        vocab_size=datasets.vocabulary.vocab_size, n_ctx=datasets.train_sequences.shape[1],
        **{key: int(model_config[key]) for key in ("n_layers", "d_model", "n_heads", "d_mlp")},
    )
    sites = board_residual_stream_site_names(architecture.n_layers)
    config = BoardWalkTrainingConfig(num_steps=num_steps, batch_size=64, warmup_steps=5)
    outputs = {}
    for name in ("cpu", device):
        model = build_board_walk_transformer_from_architecture(architecture, seed=7, device=name)
        outputs[name] = _forward_and_short_training(model, datasets, sites, config, name)
    (cpu_logits, cpu_sites, cpu_losses), (other_logits, other_sites, other_losses) = outputs["cpu"], outputs[device]
    logits_difference = float((cpu_logits - other_logits).abs().max())
    site_difference = max(float((cpu_sites[site] - other_sites[site]).abs().max()) for site in sites)
    loss_difference = float(np.abs(cpu_losses - other_losses).max())
    return {
        "device": device,
        "sequence_format": sequence_format,
        "max_abs_logit_difference": logits_difference,
        "max_abs_site_activation_difference": site_difference,
        "max_abs_loss_trajectory_difference": loss_difference,
        "activation_tolerance": ACTIVATION_TOLERANCE,
        "loss_trajectory_tolerance": LOSS_TRAJECTORY_TOLERANCE,
        "matches": bool(max(logits_difference, site_difference) <= ACTIVATION_TOLERANCE and loss_difference < LOSS_TRAJECTORY_TOLERANCE),
    }
