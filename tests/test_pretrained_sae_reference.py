"""Decision 9 (pre-registration 03): the pretrained-SAE reference wrapper, and decision 10 representation-space labels."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from src.featurizers.pretrained_sae_reference import PretrainedSaeReferenceFeaturizer, identity_normalizer  # noqa: E402


class TinyStandardSae(nn.Module):
    """Stands in for a SAELens StandardSAE: encode = relu((x - b_dec) W_enc + b_enc); decode = acts W_dec + b_dec."""

    def __init__(self, d=6, n=10, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.W_enc = nn.Parameter(torch.randn(d, n, generator=g))
        self.b_enc = nn.Parameter(torch.randn(n, generator=g))
        self.W_dec = nn.Parameter(torch.randn(n, d, generator=g))
        self.b_dec = nn.Parameter(torch.randn(d, generator=g))

    def encode(self, x):
        return torch.relu((x - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, acts):
        return acts @ self.W_dec + self.b_dec


def test_wrapper_matches_the_sae_decoder_and_uses_raw_inputs():
    sae = TinyStandardSae()
    featurizer = PretrainedSaeReferenceFeaturizer(sae)
    normalizer = identity_normalizer(6)
    x = torch.randn(7, 6)
    assert torch.equal(normalizer.normalize(x), x)
    codes = featurizer.encode(normalizer.normalize(x))
    assert codes.shape == (7, 10, 1) and featurizer.num_units == 10 and featurizer.unit_size == 1
    assert featurizer.unit_decoder_atoms().shape == (10, 1, 6)
    torch.testing.assert_close(featurizer.decode(codes), sae.decode(sae.encode(x)))


def test_representation_space_labels_follow_decision_10(tmp_path):
    import train_featurizers_on_gpt2 as script

    assert script.representation_space_of_label("base__batchtopk_sae__l16__seed0") == "sae_batchtopk"
    assert script.representation_space_of_label("seeds__T-full__april_august__seed0__step00100__vanilla_bsf") == "bsf_vanilla"
    assert script.representation_space_of_label("sae_pretrained_jb") == "sae_pretrained_jb"
    assert script.representation_space_of_label("unrelated") is None
    path = tmp_path / "x.json"
    script.write_json(path, {"label": "base__vanilla_bsf__l8__seed1", "value": 1})
    assert json.loads(path.read_text())["representation_space"] == "bsf_vanilla"
    script.write_json(path, {"no_label": True})
    assert "representation_space" not in json.loads(path.read_text())
