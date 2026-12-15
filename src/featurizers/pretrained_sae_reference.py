"""The public pretrained GPT-2 small residual SAE as a reference featurizer (pre-registration 03, decision 9 at freeze).

SAELens release `gpt2-small-res-jb` (Joseph Bloom), `blocks.7.hook_resid_pre` = our L7 (`blocks.6.hook_resid_post`).
It was trained on TransformerLens `HookedTransformer.from_pretrained("gpt2")` activations with the default processing
(fold_ln, center_writing_weights, center_unembed), the same single loading path as ours, on RAW activations (no input
normalisation). It is therefore wrapped with an identity normaliser, and only used on the BASE model.

The wrapper exposes the featurizer interface that `src/analysis/featurizer_manifold_metrics.py` uses:
encode(x) -> codes [n, num_latents, 1]; unit_decoder_atoms() -> [num_latents, 1, d]; decoder_bias() -> [d];
decode(codes) = decoder_bias + sum_i codes_i * atoms_i (exactly the SAE's own decoder).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.featurizers.training import ActivationNormalizer

PRETRAINED_REFERENCE_RELEASE = "gpt2-small-res-jb"
PRETRAINED_REFERENCE_SAE_ID = "blocks.7.hook_resid_pre"
PRETRAINED_REFERENCE_REPRESENTATION_SPACE = "sae_pretrained_jb"


class PretrainedSaeReferenceFeaturizer(nn.Module):
    """Featurizer-interface wrapper around a SAELens SAE (any architecture whose decode is b_dec + acts @ W_dec)."""

    unit_size = 1

    def __init__(self, sae):
        super().__init__()
        self.sae = sae

    @property
    def num_units(self) -> int:
        return int(self.sae.W_dec.shape[0])

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.sae.encode(x.to(self.sae.W_dec.dtype)).unsqueeze(-1)

    def unit_decoder_atoms(self) -> torch.Tensor:
        return self.sae.W_dec.unsqueeze(1)

    def decoder_bias(self) -> torch.Tensor:
        return self.sae.b_dec

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        return torch.einsum("nus,usd->nd", codes, self.unit_decoder_atoms()) + self.decoder_bias()


def identity_normalizer(dimension: int) -> ActivationNormalizer:
    """The pretrained SAE takes raw activations: mean 0, scale 1."""
    return ActivationNormalizer(mean=np.zeros(dimension, dtype=np.float32), scale=1.0)


def load_pretrained_sae_reference(device: str = "cpu") -> tuple[PretrainedSaeReferenceFeaturizer, ActivationNormalizer]:
    """Download (HF) and wrap the pretrained reference SAE. Returns (featurizer, identity normaliser)."""
    from sae_lens import SAE

    loaded = SAE.from_pretrained(PRETRAINED_REFERENCE_RELEASE, PRETRAINED_REFERENCE_SAE_ID, device=device)
    sae = loaded[0] if isinstance(loaded, tuple) else loaded  # older SAELens returned (sae, cfg, sparsity)
    sae.eval()
    featurizer = PretrainedSaeReferenceFeaturizer(sae).to(device)
    return featurizer, identity_normalizer(int(sae.W_dec.shape[1]))
