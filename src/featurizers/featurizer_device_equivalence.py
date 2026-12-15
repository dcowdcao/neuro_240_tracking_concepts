"""Do the board-sized featurizers compute the same thing on another device (MPS) as on the CPU?
(Pre-registration 03, Amendment 2: the board fits run on the laptop's MPS and CPU.)

The analogue of pre-registration 02 / 07's model check (src/training/board_walk_device_equivalence.py) for the two
featurizers, on random Gaussian activations (no model is involved):
  * forward: the seed-initialised featurizer encodes and decodes the same rows on both devices; the largest absolute
    reconstruction difference must be <= 1e-4 (inputs are normalised, E||x||^2 = d);
  * training: a 20-step training run from the same initialisation and batches; the reconstruction-loss trajectory
    must agree within a relative 1e-3 (the loss is a sum over d = 128 squared errors, about 128 at the start, so
    pre-registration 02's absolute 1e-3 on a cross-entropy of about 4 corresponds to a relative tolerance).
Like CUDA and MPS for the board models, featurizer training on MPS is not bitwise reproducible; this check bounds the
difference before the real fits, and every fit records its device.
"""

from __future__ import annotations

import numpy as np
import torch

from src.featurizers.training import ActivationNormalizer, build_featurizer, matched_featurizer_pair, train_featurizer

FORWARD_TOLERANCE = 1e-4
RELATIVE_LOSS_TRAJECTORY_TOLERANCE = 1e-3


def compare_featurizers_across_devices(
    device: str,
    input_dimension: int = 128,
    num_blocks: int = 341,
    active_blocks: int = 4,
    block_size: int = 3,
    num_sae_latents: int = 1024,
    num_rows: int = 65_536,
    batch_size: int = 4096,
    num_steps: int = 20,
    seed: int = 0,
) -> dict:
    """Max |CPU - device| differences per featurizer kind, plus pass flags (see the module docstring)."""
    generator = torch.Generator().manual_seed(seed)
    activations = torch.randn(num_rows, input_dimension, generator=generator)
    normalizer = ActivationNormalizer.fit(activations)
    probe = normalizer.normalize(activations[:batch_size])
    specs = matched_featurizer_pair(input_dimension, num_blocks, active_blocks, block_size, num_sae_latents)
    per_kind = {}
    for kind, spec in specs.items():
        reconstructions, curves = {}, {}
        for name in ("cpu", device):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                featurizer = build_featurizer(spec)
            featurizer = featurizer.to(name).eval()
            with torch.no_grad():
                reconstructions[name] = featurizer.decode(featurizer.encode(probe.to(name))).float().cpu()
            result = train_featurizer(activations, kind, spec.num_units, spec.active_units, num_steps, 1e-3, seed,
                                      block_size=block_size, batch_size=batch_size, device=name, log_every=1)
            curves[name] = np.array([row["reconstruction_loss"] for row in result.training_curve if "reconstruction_loss" in row])
        forward_difference = float((reconstructions["cpu"] - reconstructions[device]).abs().max())
        relative_loss_difference = float(np.max(np.abs(curves["cpu"] - curves[device]) / np.maximum(np.abs(curves["cpu"]), 1e-12)))
        per_kind[kind] = {
            "max_abs_forward_reconstruction_difference": forward_difference,
            "max_relative_loss_trajectory_difference": relative_loss_difference,
            "matches": bool(forward_difference <= FORWARD_TOLERANCE and relative_loss_difference <= RELATIVE_LOSS_TRAJECTORY_TOLERANCE),
        }
    return {"device": device, "num_steps": num_steps, "forward_tolerance": FORWARD_TOLERANCE,
            "relative_loss_trajectory_tolerance": RELATIVE_LOSS_TRAJECTORY_TOLERANCE, "per_kind": per_kind,
            "matches": all(entry["matches"] for entry in per_kind.values()), "torch_version": torch.__version__}
