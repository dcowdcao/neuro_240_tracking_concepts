"""Residual-stream activations from a Hugging Face GPT-2 (optionally peft-wrapped), matching TransformerLens.

NOTE (pre-registration 01, Amendment 1e): gate GEOMETRY is measured through the single loading path in
src/models/load_gpt2_into_transformer_lens.py, not through these hooks. This module is used for gate
BEHAVIOR scoring (`next_token_choice_accuracy`) and as an independent cross-check of activations.

Why: the gate fine-tunes HF `GPT2LMHeadModel` (with peft LoRA or full FT) and measures geometry at every
checkpoint. Converting to TransformerLens at each checkpoint is slow, so we hook the HF modules directly.

Equivalence with Step 0 (TransformerLens default processing): `center_writing_weights` makes every write
into the residual stream mean-zero over d_model, and the downstream LayerNorms are invariant to that mean.
So TL's residual stream = HF residual stream minus its per-position mean over d_model. `fold_ln` and
`center_unembed` do not change the residual stream. tests/test_gpt2_residual_stream_hooks.py verifies this
numerically against HookedTransformer.

Sites match src/analysis/extract_concept_token_activations.residual_stream_site_names:
  blocks.0.hook_resid_pre  = token + position embedding (input to block 0)
  blocks.{L}.hook_resid_post = output of block L (before ln_f for the last block)
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch


def _unwrap_gpt2_transformer(model: torch.nn.Module) -> torch.nn.Module:
    """Return the `GPT2Model` (has .h, .wte, .wpe) inside GPT2LMHeadModel or a peft wrapper."""
    for module in model.modules():
        if hasattr(module, "h") and hasattr(module, "wte") and hasattr(module, "wpe"):
            return module
    raise ValueError("could not find a GPT-2 transformer (with .h/.wte/.wpe) inside the model")


def tokenize_with_bos(tokenizer, prompt: str) -> list[int]:
    """GPT-2 has no automatic BOS; prepend <|endoftext|> to match TransformerLens prepend_bos=True."""
    return [tokenizer.bos_token_id] + tokenizer.encode(prompt)


@torch.no_grad()
def extract_last_token_residual_activations(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    center_over_model_dimension: bool = True,
    max_batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """{site: [num_prompts, d_model]} at each prompt's last token, for all 1 + n_layers sites.

    Prompts are bucketed by token length (no padding).
    """
    transformer = _unwrap_gpt2_transformer(model)
    num_layers = len(transformer.h)
    site_names = ["blocks.0.hook_resid_pre"] + [f"blocks.{layer}.hook_resid_post" for layer in range(num_layers)]
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    captured: dict[str, torch.Tensor] = {}
    handles = []

    def save_block_input(_module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        captured["blocks.0.hook_resid_pre"] = hidden[:, -1, :].detach()

    def make_block_output_saver(layer: int):
        def save_block_output(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[f"blocks.{layer}.hook_resid_post"] = hidden[:, -1, :].detach()
        return save_block_output

    handles.append(transformer.h[0].register_forward_pre_hook(save_block_input, with_kwargs=True))
    for layer in range(num_layers):
        handles.append(transformer.h[layer].register_forward_hook(make_block_output_saver(layer)))

    try:
        token_lists = [tokenize_with_bos(tokenizer, prompt) for prompt in prompts]
        indices_by_length: dict[int, list[int]] = defaultdict(list)
        for prompt_index, tokens in enumerate(token_lists):
            indices_by_length[len(tokens)].append(prompt_index)
        d_model = transformer.wte.weight.shape[1]
        activations = {site: np.zeros((len(prompts), d_model), dtype=np.float32) for site in site_names}
        for _, prompt_indices in sorted(indices_by_length.items()):
            for start in range(0, len(prompt_indices), max_batch_size):
                batch_indices = prompt_indices[start : start + max_batch_size]
                batch = torch.tensor([token_lists[i] for i in batch_indices], device=device)
                captured.clear()
                transformer(input_ids=batch)
                for site in site_names:
                    values = captured[site].float()
                    if center_over_model_dimension:
                        values = values - values.mean(dim=-1, keepdim=True)
                    activations[site][batch_indices] = values.cpu().numpy()
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return activations


@torch.no_grad()
def next_token_choice_accuracy(
    model: torch.nn.Module,
    tokenizer,
    prompts: list[str],
    answer_words: list[str],
    candidate_words: tuple[str, ...],
    max_batch_size: int = 128,
    return_exact_match: bool = False,
):
    """Forced-choice accuracy: argmax over the candidate words' tokens (' word') at the prompt's last position.

    With return_exact_match=True it also returns per-prompt EXACT MATCH: the model's top-1 token over the whole
    vocabulary is the answer token (pre-registration 01, Amendment 7 primary grading).
    """
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    candidate_ids = [tokenizer.encode(" " + word) for word in candidate_words]
    if any(len(ids) != 1 for ids in candidate_ids):
        raise ValueError("candidate words must be single tokens with a leading space")
    candidate_ids_tensor = torch.tensor([ids[0] for ids in candidate_ids], device=device)
    answer_index = [candidate_words.index(word) for word in answer_words]
    token_lists = [tokenize_with_bos(tokenizer, prompt) for prompt in prompts]
    indices_by_length: dict[int, list[int]] = defaultdict(list)
    for prompt_index, tokens in enumerate(token_lists):
        indices_by_length[len(tokens)].append(prompt_index)
    correct = [False] * len(prompts)
    exact = [False] * len(prompts)
    answer_token_ids = [candidate_ids[i][0] for i in answer_index]
    try:
        for _, prompt_indices in sorted(indices_by_length.items()):
            for start in range(0, len(prompt_indices), max_batch_size):
                batch_indices = prompt_indices[start : start + max_batch_size]
                batch = torch.tensor([token_lists[i] for i in batch_indices], device=device)
                logits = model(input_ids=batch).logits[:, -1, :]
                predicted = logits[:, candidate_ids_tensor].argmax(dim=-1).cpu().tolist()
                top_token = logits.argmax(dim=-1).cpu().tolist()
                for row, prompt_index in enumerate(batch_indices):
                    correct[prompt_index] = predicted[row] == answer_index[prompt_index]
                    exact[prompt_index] = top_token[row] == answer_token_ids[prompt_index]
    finally:
        model.train(was_training)
    if return_exact_match:
        return float(np.mean(correct)) if correct else float("nan"), correct, exact
    return float(np.mean(correct)) if correct else float("nan"), correct
