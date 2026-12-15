"""EXPLORATORY: reconstruction quality of the public gpt2-small-res-jb SAE on the SAME held-out OpenWebText sequences
our SAE/BSF were evaluated on (pre-reg 03 token_sets.npz 'heldout'; BOS position excluded), at L7 = blocks.7.hook_resid_pre.
FVU = sum ||x - x_hat||^2 / sum ||x - mean||^2 (centred; invariant to our affine normaliser). L0 = active latents per token."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.featurizers.activation_caching import load_gpt2_for_featurizers, GPT2_FEATURIZER_SITE
from src.featurizers.pretrained_sae_reference import load_pretrained_sae_reference
tokens = np.load(sys.argv[1])["heldout"]
num_sequences = int(sys.argv[2]) if len(sys.argv) > 2 else 1600          # 1600 x 127 = ~203k tokens
model = load_gpt2_for_featurizers(None, device="cpu")
sae, norm = load_pretrained_sae_reference("cpu")
sse = 0.0; s = 0.0; ss = 0.0; n = 0; l0 = 0.0
with torch.no_grad():
    for start in range(0, num_sequences, 32):
        batch = torch.tensor(tokens[start:start + 32], dtype=torch.long)
        _, cache = model.run_with_cache(batch, names_filter=[GPT2_FEATURIZER_SITE])
        x = cache[GPT2_FEATURIZER_SITE][:, 1:, :].reshape(-1, 768).double()   # BOS excluded, as for our featurizers
        codes = sae.encode(norm.normalize(x.float()))
        x_hat = sae.decode(codes).double()
        sse += float(((x - x_hat) ** 2).sum()); s_vec = x.sum(0); s = s + s_vec if isinstance(s, torch.Tensor) else s_vec
        ss += float((x ** 2).sum()); n += x.shape[0]; l0 += float((codes > 0).sum())
total = ss - float((s ** 2).sum()) / n
out = {"tokens": n, "fvu": sse / total, "variance_explained": 1 - sse / total, "mean_active_latents_per_token": l0 / n}
print(json.dumps(out, indent=2))
Path("results/exploratory/public_sae_reconstruction_on_heldout_text.json").write_text(json.dumps(out, indent=2))
