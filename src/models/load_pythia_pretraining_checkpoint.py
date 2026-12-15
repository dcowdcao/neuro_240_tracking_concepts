"""Download one saved pretraining checkpoint of a Pythia model and load it into TransformerLens.

Pre-registration 05, section 3. Each checkpoint is the git revision `step<N>` of the Hugging Face repo. The
weights are downloaded into a plain folder (not the shared HF cache) so they can be deleted right after use:
154 checkpoints of pythia-160m are about 58 GB, and they stay public on Hugging Face.

TransformerLens's own `checkpoint_value=` loader is not used: for Pythia it passes an empty auth token, which
fails ("Illegal header value b'Bearer '"). Loading the HF model ourselves and passing `hf_model=` gives the same
default weight processing (fold layer norm, center writing weights, center unembed) as pre-registration 01, A.2.
"""

from __future__ import annotations

import shutil
from pathlib import Path

PYTHIA_160M_REPOSITORY = "EleutherAI/pythia-160m"

# Every checkpoint Pythia publishes: initialization, 10 log-spaced early steps, then every 1,000 steps.
ALL_PYTHIA_CHECKPOINT_STEPS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512) + tuple(
    range(1000, 143001, 1000)
)

# Pre-registration 05, section 3: the 48 checkpoints processed first (interim results).
PASS_1_CHECKPOINT_STEPS: tuple[int, ...] = (
    (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512)
    + tuple(range(1000, 10001, 1000))
    + tuple(range(15000, 140001, 5000))
    + (143000,)
)

WEIGHT_FILES_NEEDED = ("config.json", "model.safetensors")


def checkpoint_revision_name(step: int) -> str:
    if step not in ALL_PYTHIA_CHECKPOINT_STEPS:
        raise ValueError(f"step {step} is not a published Pythia checkpoint")
    return f"step{step}"


def download_pythia_checkpoint_weights(repository: str, step: int, download_root: Path) -> Path:
    """Download config + weights of revision `step<N>` into download_root/step<N>/ and return that folder."""
    from huggingface_hub import snapshot_download

    target = Path(download_root) / checkpoint_revision_name(step)
    snapshot_download(
        repo_id=repository,
        revision=checkpoint_revision_name(step),
        allow_patterns=list(WEIGHT_FILES_NEEDED),
        local_dir=str(target),
    )
    missing = [name for name in WEIGHT_FILES_NEEDED if not (target / name).exists()]
    if missing:
        raise FileNotFoundError(f"{repository}@step{step}: missing {missing} after download")
    return target


def load_downloaded_pythia_checkpoint_into_transformer_lens(repository: str, weights_folder: Path, device: str = "cpu"):
    """HF weights folder -> HookedTransformer in eval mode (default TransformerLens weight processing)."""
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(str(weights_folder))
    model = HookedTransformer.from_pretrained(repository, hf_model=hf_model, device=device)
    model.eval()
    return model


def delete_downloaded_checkpoint_weights(weights_folder: Path) -> None:
    shutil.rmtree(weights_folder, ignore_errors=True)
