"""GPT-2 small with 64 new square tokens (pre-registration 10, DRAFT): resizing, seeded initialisation, LoRA with
trainable new-token rows, and checkpoint save / load through the gate's single loading path.

Initialisation of the new rows (seeded): every new row is an independent draw from N(mu, Sigma), where mu and Sigma are
the mean and covariance of GPT-2's 50,257 existing token-embedding rows (a Cholesky factor of Sigma + 1e-6 I). The new
tokens therefore look like typical tokens to the network, carry no information about each other or about any board,
and are reproducible from the seed (torch.Generator on the CPU, so identical on every device). This is the same idea as
transformers' `mean_resizing`, made explicit and seeded.

GPT-2 ties its input embedding and output (unembedding) matrices, so each new row serves both. Under LoRA the 64 new
rows are trained together with the adapters through peft's `trainable_token_indices` (a 64 x 768 = 49,152-parameter
delta, applied to the tied output layer too; tests/test_board_lora_gpt2.py checks it); the 50,257 original rows stay
frozen. Under full fine-tuning every parameter trains.

The resized model converts with the gate's single path (src/models/load_gpt2_into_transformer_lens.py:
merge LoRA -> HookedTransformer.from_pretrained("gpt2", hf_model=...)); TransformerLens takes the vocabulary size from
the HF model (checked in the tests).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.models.load_gpt2_into_transformer_lens import GATE_FULL_WEIGHTS_FILENAME, build_gpt2_lora_config

NEW_TOKEN_INIT_FILENAME = "square_token_init_rows.pt"
TOKEN_LAYOUT_FILENAME = "board_token_layout.json"
COVARIANCE_JITTER = 1e-6
NEW_TOKEN_INIT_SEED_OFFSET = 10  # init seed = SeedSequence([run seed, 10]); independent of the board's streams 0..11


def new_token_init_seed(run_seed: int) -> int:
    return int(np.random.SeedSequence([int(run_seed), NEW_TOKEN_INIT_SEED_OFFSET]).generate_state(1)[0])


def sample_new_token_rows(existing_rows: torch.Tensor, num_new: int, seed: int) -> torch.Tensor:
    """num_new rows ~ N(mean, covariance) of `existing_rows` [n, d], drawn with a seeded CPU generator."""
    rows = existing_rows.detach().double().cpu()
    mean = rows.mean(dim=0)
    covariance = torch.cov(rows.T) + COVARIANCE_JITTER * torch.eye(rows.shape[1], dtype=torch.float64)
    factor = torch.linalg.cholesky(covariance)
    generator = torch.Generator().manual_seed(int(seed))
    noise = torch.randn((num_new, rows.shape[1]), generator=generator, dtype=torch.float64)
    return (mean + noise @ factor.T).float()


def resize_and_initialize_new_tokens(model, layout: dict, run_seed: int) -> dict:
    """Resize the (tied) vocabulary to layout["vocab_size"] and write the seeded new rows. Returns init info + rows."""
    new_ids = list(layout["new_token_ids"])
    old_vocab = model.get_input_embeddings().weight.shape[0]
    if not new_ids:
        return {"num_new_tokens": 0, "rows": None}
    if new_ids != list(range(old_vocab, old_vocab + len(new_ids))) or layout["vocab_size"] != old_vocab + len(new_ids):
        raise ValueError("new token ids must follow the existing vocabulary contiguously")
    model.resize_token_embeddings(layout["vocab_size"], mean_resizing=False)
    seed = new_token_init_seed(run_seed)
    with torch.no_grad():
        weight = model.get_input_embeddings().weight
        rows = sample_new_token_rows(weight[:old_vocab], len(new_ids), seed)
        weight[old_vocab:] = rows.to(weight.device, weight.dtype)
        existing_norms = weight[:old_vocab].norm(dim=1)
    return {"num_new_tokens": len(new_ids), "init_seed": seed, "rows": rows,
            "init": "N(mean, covariance) of the existing embedding rows (Cholesky, jitter 1e-6), seeded CPU generator",
            "existing_row_norm_mean": float(existing_norms.mean()), "new_row_norm_mean": float(rows.norm(dim=1).mean()),
            "tied_input_output_embeddings": bool(model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr())}


def build_board_gpt2_model(method: str, lora_rank: int | None, layout: dict, run_seed: int, device: str = "cpu"):
    """Base GPT-2 + new square tokens (seeded rows), wrapped for LoRA (adapters + trainable new rows) or left whole
    for full fine-tuning. Returns (model, init info)."""
    from transformers import GPT2LMHeadModel

    base = GPT2LMHeadModel.from_pretrained("gpt2")
    init = resize_and_initialize_new_tokens(base, layout, run_seed)
    if method == "full":
        model = base
    elif method == "lora":
        from peft import get_peft_model

        lora_config = build_gpt2_lora_config(rank=int(lora_rank))
        if layout["new_token_ids"]:
            lora_config.trainable_token_indices = {"wte": list(layout["new_token_ids"])}
        model = get_peft_model(base, lora_config)
    else:
        raise ValueError(f"unknown method {method!r}")
    return model.to(device), init


def count_parameters(model) -> dict:
    trainable = [(name, p.numel()) for name, p in model.named_parameters() if p.requires_grad]
    return {"trainable": int(sum(c for _, c in trainable)),
            "trainable_token_rows": int(sum(c for name, c in trainable if "trainable_tokens" in name)),
            "lora_adapters": int(sum(c for name, c in trainable if "lora_" in name))}


def save_board_checkpoint(model, method: str, directory: Path, layout: dict, init_rows: torch.Tensor | None) -> None:
    """LoRA: peft adapter (+ the trainable-token delta); full: the fp32 state dict (resized, tied rows stored once).
    Both also store the token layout and the seeded initial rows, so the checkpoint loads on its own."""
    from src.training.finetune_gpt2_modular_arithmetic import full_state_dict_fp32_with_tied_weights_stored_once

    directory.mkdir(parents=True, exist_ok=True)
    if method == "lora":
        model.save_pretrained(directory)
    else:
        torch.save(full_state_dict_fp32_with_tied_weights_stored_once(model), directory / GATE_FULL_WEIGHTS_FILENAME)
    (directory / TOKEN_LAYOUT_FILENAME).write_text(json.dumps({k: v for k, v in layout.items()}, indent=1))
    if init_rows is not None:
        torch.save(init_rows.detach().cpu(), directory / NEW_TOKEN_INIT_FILENAME)


def load_board_checkpoint_hf_model(checkpoint_directory) -> torch.nn.Module:
    """The HF model of a saved checkpoint: base GPT-2, resized, the stored initial rows, then the LoRA adapter (+ token
    delta) or the full state dict. Pass to convert_hf_gpt2_to_hooked_transformer (the gate's single path)."""
    from transformers import GPT2LMHeadModel

    directory = Path(checkpoint_directory)
    layout = json.loads((directory / TOKEN_LAYOUT_FILENAME).read_text())
    base = GPT2LMHeadModel.from_pretrained("gpt2")
    if layout["new_token_ids"]:
        base.resize_token_embeddings(layout["vocab_size"], mean_resizing=False)
        with torch.no_grad():
            base.get_input_embeddings().weight[layout["new_token_ids"][0]:] = torch.load(directory / NEW_TOKEN_INIT_FILENAME,
                                                                                       weights_only=True)
    if (directory / "adapter_config.json").is_file():
        from peft import PeftModel

        return PeftModel.from_pretrained(base, str(directory)).eval()
    base.load_state_dict(torch.load(directory / GATE_FULL_WEIGHTS_FILENAME, map_location="cpu", weights_only=True))
    return base.eval()
