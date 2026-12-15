"""Vanilla block-sparse featurizer: the official ``bsf.VanillaBSF`` (Fel et al. 2026a) behind our common interface.

Source: goodfire-ai/block-sparse-featurizer @ 219f121ea82d2b19200d1dac918396e6058d7eb9 (MIT), files
``bsf/vanilla.py`` (model), ``bsf/base.py`` (``group_topk``, ``unit_blocks``, decoder renormalisation) and
``bsf/train.py`` (``recon_r2``, ``l0_dead``, the training recipe). The model class, its initialisation
(unit-norm decoder blocks, encoder tied to the decoder at init), its per-sample block TopK and its decoder
renormalisation are the official code, imported, not copied.

What we add, and why:
1. **Reconstruction loss units.** ``VanillaBSF.loss`` is the mean over all elements of the squared error. We
   use the sum over dimensions, mean over the batch, which is SAELens's ``mse_loss``. The two differ by the
   constant factor d (Adam is invariant to it); the change only makes the AuxK weight mean the same thing
   for the SAE and the BSF.
2. **Block AuxK.** The paper's loss has an AuxK term (alpha * AuxK); the repo's ``train()`` has none (it trains
   as a denoiser instead, third_party/README.md "repo vs paper" (c)). We add AuxK at the block level by
   transposing SAELens's ``TopKTrainingSAE.calculate_topk_aux_loss`` (sae_lens 6.56.5,
   ``sae_lens/saes/topk_sae.py``) from latents to blocks: the top ``k_aux`` DEAD blocks by pre-activation
   block norm reconstruct the (detached) residual, with k_aux = (d/2) / block_size blocks (the same number of
   dimensions as the SAE's d/2 latents), the same min(num_dead / k_aux, 1) scale and the same coefficient.
   With block_size = 1 this is exactly the SAE's AuxK. Set ``aux_loss_coefficient=0`` for the repo's recipe.
3. The pre-activation ``a = x W_enc + b_enc`` is recomputed in ``training_losses`` (the same two lines as
   ``VanillaBSF.encode``) because AuxK needs the pre-TopK block norms; ``encode`` itself is the official one,
   and tests check the two agree.

VanillaBSF has no decoder bias and no input centring, so inputs must be centred; training.py centres and
scales every input (sqrt(E||x||^2) = sqrt(d), the paper's convention) for both featurizers alike.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from src.featurizers.third_party_imports import import_bsf


class VanillaBlockSparseFeaturizer(nn.Module):
    """Common featurizer interface (see training.py) around ``bsf.VanillaBSF``. Codes: [n, num_blocks, block_size]."""

    kind = "vanilla_bsf"

    def __init__(
        self,
        input_dimension: int,
        num_blocks: int,
        active_blocks: int,
        block_size: int = 3,
        aux_loss_coefficient: float = 1.0 / 32.0,
    ):
        super().__init__()
        bsf = import_bsf()
        if not 1 <= int(active_blocks) <= int(num_blocks):
            raise ValueError("need 1 <= active_blocks <= num_blocks")
        self.bsf = bsf.VanillaBSF(d=int(input_dimension), n_groups=int(num_blocks), group_size=int(block_size), l0=int(active_blocks))
        self._group_topk = bsf.base.group_topk
        self.input_dimension = int(input_dimension)
        self.num_units = int(num_blocks)
        self.unit_size = int(block_size)
        self.active_units = int(active_blocks)
        self.aux_loss_coefficient = float(aux_loss_coefficient)

    # ------------------------------------------------------------------ training
    def _block_pre_activations(self, x: torch.Tensor) -> torch.Tensor:
        """[n, num_blocks, block_size]; identical to the first two lines of bsf.vanilla.VanillaBSF.encode."""
        pre = x @ self.bsf.W_enc + self.bsf.b_enc
        return rearrange(pre, "n (g s) -> n g s", g=self.num_units, s=self.unit_size)

    def training_losses(self, x: torch.Tensor, dead_unit_mask: torch.Tensor):
        """(total loss, {reconstruction, auxiliary}, fired blocks [num_blocks] bool, reconstruction)."""
        pre = self._block_pre_activations(x)
        block_norms = pre.norm(dim=-1)
        mask = self._group_topk(block_norms, self.active_units)  # official per-sample block TopK (Pi_l)
        codes = pre * mask.unsqueeze(-1)
        reconstruction = self.bsf.decode(codes)
        reconstruction_loss = (x - reconstruction).pow(2).sum(dim=-1).mean()
        auxiliary_loss = self._block_auxiliary_loss(x, reconstruction, pre, block_norms, dead_unit_mask)
        fired = mask.bool().any(dim=0)
        total = reconstruction_loss + auxiliary_loss
        return total, {"reconstruction": reconstruction_loss, "auxiliary": auxiliary_loss}, fired, reconstruction

    def _block_auxiliary_loss(self, x, reconstruction, pre, block_norms, dead_unit_mask) -> torch.Tensor:
        """Block version of sae_lens TopKTrainingSAE.calculate_topk_aux_loss (see the module docstring)."""
        if self.aux_loss_coefficient == 0 or dead_unit_mask is None:
            return x.new_tensor(0.0)
        num_dead = int(dead_unit_mask.sum())
        if num_dead == 0:
            return x.new_tensor(0.0)
        residual = (x - reconstruction).detach()
        k_aux = max(1, (x.shape[-1] // 2) // self.unit_size)
        scale = min(num_dead / k_aux, 1.0)
        k_aux = min(k_aux, num_dead)
        dead_norms = torch.where(dead_unit_mask[None, :], block_norms, torch.full_like(block_norms, -torch.inf))
        top_dead = dead_norms.topk(k_aux, dim=-1).indices
        aux_mask = torch.zeros_like(block_norms).scatter_(1, top_dead, 1.0)
        aux_reconstruction = self.bsf.decode(pre * aux_mask.unsqueeze(-1))
        return self.aux_loss_coefficient * scale * (aux_reconstruction - residual).pow(2).sum(dim=-1).mean()

    def after_optimizer_step(self) -> None:
        """Official constraint ||D_g row|| = 1 (bsf.base.BSF.normalize_decoder; bsf/train.py calls it every step)."""
        self.bsf.normalize_decoder()

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Official per-sample block TopK codes [n, num_blocks, block_size] (signed)."""
        return self.bsf.encode(x)

    def unit_decoder_atoms(self) -> torch.Tensor:
        """[num_blocks, block_size, d] (``VanillaBSF.atoms`` without the detach)."""
        return rearrange(self.bsf.decoder_atoms(), "(g s) d -> g s d", g=self.num_units, s=self.unit_size)

    def decoder_bias(self) -> torch.Tensor:
        return torch.zeros(self.input_dimension, device=self.bsf.W_dec.device, dtype=self.bsf.W_dec.dtype)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.bsf.decode(codes)
