"""BatchTopK sparse autoencoder: SAELens's own training SAE, driven on in-memory activation tensors.

Which implementation: **SAELens** (v6.56.5, MIT), not a re-implementation. We construct
``sae_lens.saes.batchtopk_sae.BatchTopKTrainingSAE`` from a ``BatchTopKTrainingSAEConfig`` and call its
``training_forward_pass`` on each batch. That gives SAELens's
- BatchTopK activation (the top n*k pre-activations across a batch of n; k = the MEAN number of active
  latents per sample, a fixed hyperparameter, Bussmann et al. 2024),
- AuxK dead-latent loss (``TopKTrainingSAE.calculate_topk_aux_loss``: the top d_in/2 dead latents reconstruct
  the residual, scaled by min(num_dead / k_aux, 1) and ``aux_loss_coefficient``; Gao et al. 2024 App. A.2),
- inference threshold (an EMA of the smallest positive batch activation, ``update_topk_threshold``), which
  SAELens saves as a JumpReLU threshold,
- decoder-norm handling (``rescale_acts_by_decoder_norm=True``: activations are scaled by ||W_dec_i|| and
  the decoder rows are used normalised, so no per-step renormalisation is needed).

SAELens's ``SAETrainer`` only takes an activation iterator plus its own scheduler and logging. We drive the
SAE from src/featurizers/training.py instead, so that the SAE and the BSF share one optimiser, LR schedule,
batch order and dead-unit bookkeeping. The loop reproduces ``SAETrainer._train_step`` (Adam, gradient-norm
clip 1.0, dead mask = no firing within ``dead_feature_window`` steps).

Inference (held-out metrics, manifold analyses) uses the learned threshold: a latent is active iff its
(decoder-norm-scaled) pre-activation exceeds ``topk_threshold``. This is how SAELens converts a trained
BatchTopK SAE to its JumpReLU inference form. ``inference_mode="batchtopk"`` is also available.
"""

from __future__ import annotations

import torch
import torch.nn as nn

INFERENCE_MODES = ("threshold", "batchtopk")


class BatchTopKSparseAutoencoder(nn.Module):
    """Common featurizer interface (see training.py) around SAELens's ``BatchTopKTrainingSAE``.

    Units are latents (unit_size 1). Codes have shape [n, num_latents, 1].
    """

    kind = "batchtopk_sae"

    def __init__(
        self,
        input_dimension: int,
        num_latents: int,
        k: float,
        aux_loss_coefficient: float = 1.0 / 32.0,
        topk_threshold_lr: float = 0.01,
        inference_mode: str = "threshold",
        matryoshka_widths: tuple[int, ...] | None = None,
    ):
        super().__init__()
        from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAE, BatchTopKTrainingSAEConfig

        if inference_mode not in INFERENCE_MODES:
            raise ValueError(f"inference_mode must be one of {INFERENCE_MODES}")
        common = dict(d_in=int(input_dimension), d_sae=int(num_latents), k=float(k), aux_loss_coefficient=float(aux_loss_coefficient),
                      topk_threshold_lr=float(topk_threshold_lr), device="cpu", dtype="float32")
        if matryoshka_widths is None:
            self.sae = BatchTopKTrainingSAE(BatchTopKTrainingSAEConfig(**common))
        else:  # SAELens's Matryoshka BatchTopK (Bussmann et al. 2025): nested prefix reconstruction losses
            from sae_lens.saes.matryoshka_batchtopk_sae import (
                MatryoshkaBatchTopKTrainingSAE,
                MatryoshkaBatchTopKTrainingSAEConfig,
            )

            widths = [int(width) for width in matryoshka_widths]
            if widths[-1] != int(num_latents):
                raise ValueError("the last Matryoshka width must equal num_latents")
            self.sae = MatryoshkaBatchTopKTrainingSAE(MatryoshkaBatchTopKTrainingSAEConfig(**common, matryoshka_widths=widths))
            self.kind = "matryoshka_batchtopk_sae"
        self.matryoshka_widths = None if matryoshka_widths is None else tuple(int(w) for w in matryoshka_widths)
        self.input_dimension = int(input_dimension)
        self.num_units = int(num_latents)
        self.unit_size = 1
        self.active_units = float(k)
        self.inference_mode = inference_mode

    def to(self, *args, **kwargs):  # noqa: D401
        """Delegate to SAELens's ``.to`` (it downcasts the float64 threshold on devices without float64, e.g. MPS)."""
        self.sae = self.sae.to(*args, **kwargs)
        return self

    # ------------------------------------------------------------------ training
    def training_losses(self, x: torch.Tensor, dead_unit_mask: torch.Tensor):
        """(total loss, {reconstruction, auxiliary}, fired units [num_units] bool, reconstruction).

        Reconstruction loss = sum over dimensions of the squared error, mean over the batch (SAELens's mse_loss).
        Side effect (SAELens): the inference threshold EMA is updated.
        """
        from sae_lens.saes.sae import TrainStepInput

        output = self.sae.training_forward_pass(
            TrainStepInput(sae_in=x, coefficients={}, dead_neuron_mask=dead_unit_mask, n_training_steps=0, is_logging_step=False)
        )
        auxiliary = output.losses.get("auxiliary_reconstruction_loss", x.new_tensor(0.0))
        fired = (output.feature_acts > 0).any(dim=0)
        return output.loss, {"reconstruction": output.losses["mse_loss"], "auxiliary": auxiliary}, fired, output.sae_out

    def after_optimizer_step(self) -> None:
        """Nothing: with rescale_acts_by_decoder_norm SAELens treats the decoder as normalised."""

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Inference codes [n, num_latents, 1] (nonnegative)."""
        feature_acts_batchtopk, hidden_pre = self.sae.encode_with_hidden_pre(x)
        if self.inference_mode == "batchtopk":
            codes = feature_acts_batchtopk
        else:
            threshold = self.sae.topk_threshold.to(hidden_pre.dtype)
            codes = torch.where(hidden_pre > threshold, hidden_pre.relu(), torch.zeros_like(hidden_pre))
        return codes.unsqueeze(-1)

    def unit_decoder_atoms(self) -> torch.Tensor:
        """Effective decoder atoms [num_latents, 1, d]: decode(codes) = bias + sum_i codes_i * atoms_i."""
        weights = self.sae.W_dec
        if self.sae.cfg.rescale_acts_by_decoder_norm:
            norms = weights.norm(dim=-1, keepdim=True)
            weights = weights / torch.where(norms == 0, torch.ones_like(norms), norms)
        return weights.unsqueeze(1)

    def decoder_bias(self) -> torch.Tensor:
        return self.sae.b_dec

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        atoms = self.unit_decoder_atoms()
        return torch.einsum("nus,usd->nd", codes, atoms) + self.decoder_bias()
