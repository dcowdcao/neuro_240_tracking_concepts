"""Extract residual-stream activations at the concept-word token (last token of each prompt).

Sites follow pre-registration 01, section A.2: `blocks.0.hook_resid_pre` (embedding) and
`blocks.{L}.hook_resid_post` for every block. Prompts are grouped by token length so no padding is ever
used (padding would shift positions and silently corrupt last-token activations).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from transformer_lens import HookedTransformer

from src.data.calendar_prompt_templates import fill_template


def residual_stream_site_names(num_layers: int) -> list[str]:
    """['blocks.0.hook_resid_pre', 'blocks.0.hook_resid_post', ..., f'blocks.{n-1}.hook_resid_post']."""
    return ["blocks.0.hook_resid_pre"] + [f"blocks.{layer}.hook_resid_post" for layer in range(num_layers)]


def short_site_label(site_name: str) -> str:
    """'blocks.0.hook_resid_pre' -> 'L0_embed'; 'blocks.5.hook_resid_post' -> 'L6' (output of the 6th block)."""
    if site_name == "blocks.0.hook_resid_pre":
        return "L0_embed"
    layer = int(site_name.split(".")[1])
    return f"L{layer + 1}"


def check_concept_words_are_single_tokens(model: HookedTransformer, concept_words: tuple[str, ...]) -> dict[str, int]:
    """Return {word: token_id} for ' word'; raise if any is multi-token (Step 0 assumes single tokens)."""
    token_ids = {}
    for word in concept_words:
        tokens = model.to_tokens(" " + word, prepend_bos=False)[0]
        if tokens.shape[0] != 1:
            raise ValueError(f"' {word}' is {tokens.shape[0]} GPT-2 tokens; Step 0 expects single tokens")
        token_ids[word] = int(tokens[0])
    return token_ids


@torch.no_grad()
def extract_last_token_activations(
    model: HookedTransformer,
    prompts: list[str],
    site_names: list[str],
    max_batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Run prompts (BOS prepended) and return {site: array [num_prompts, d_model]} at each prompt's last token.

    Prompts are bucketed by token length and run without padding.
    """
    tokenized = [model.to_tokens(prompt, prepend_bos=True)[0] for prompt in prompts]
    prompt_indices_by_length: dict[int, list[int]] = defaultdict(list)
    for prompt_index, tokens in enumerate(tokenized):
        prompt_indices_by_length[int(tokens.shape[0])].append(prompt_index)

    d_model = model.cfg.d_model
    activations = {site: np.zeros((len(prompts), d_model), dtype=np.float32) for site in site_names}
    site_name_set = set(site_names)
    for _, prompt_indices in sorted(prompt_indices_by_length.items()):
        for batch_start in range(0, len(prompt_indices), max_batch_size):
            batch_indices = prompt_indices[batch_start : batch_start + max_batch_size]
            batch_tokens = torch.stack([tokenized[i] for i in batch_indices]).to(model.cfg.device)
            _, cache = model.run_with_cache(batch_tokens, names_filter=lambda name: name in site_name_set)
            for site in site_names:
                activations[site][batch_indices] = cache[site][:, -1, :].float().cpu().numpy()
    return activations


def extract_concept_activations_by_value(
    model: HookedTransformer,
    concept_words: tuple[str, ...],
    templates: tuple[str, ...],
    site_names: list[str],
) -> dict[str, np.ndarray]:
    """Return {site: array [num_values, num_templates, d_model]} with activations at the concept-word token."""
    prompts = [fill_template(template, word) for word in concept_words for template in templates]
    flat = extract_last_token_activations(model, prompts, site_names)
    return {
        site: values.reshape(len(concept_words), len(templates), -1) for site, values in flat.items()
    }


@torch.no_grad()
def concept_choice_accuracy(
    model: HookedTransformer,
    probe_templates: tuple[str, ...],
    concept_words: tuple[str, ...],
    expected_offset: int,
) -> dict[str, float]:
    """Baseline behaviour (pre-registration A.6): argmax over the concept-word tokens after e.g. 'The month after X is'.

    expected_offset=+1 for successor prompts, -1 for predecessor prompts (cyclic).
    Returns accuracy and the mean probability mass on concept tokens (to show whether the model even answers
    with a month/day).
    """
    candidate_token_ids = torch.tensor(
        [int(model.to_tokens(" " + word, prepend_bos=False)[0, 0]) for word in concept_words]
    )
    num_values = len(concept_words)
    correct, total, concept_mass = 0, 0, []
    for template in probe_templates:
        prompts = [template.format(word) for word in concept_words]
        tokens_per_prompt = [model.to_tokens(p, prepend_bos=True)[0] for p in prompts]
        for value_index, tokens in enumerate(tokens_per_prompt):
            logits = model(tokens[None].to(model.cfg.device))[0, -1].float().cpu()
            probabilities = torch.softmax(logits, dim=-1)
            candidate_logits = logits[candidate_token_ids]
            predicted_value = int(torch.argmax(candidate_logits))
            expected_value = (value_index + expected_offset) % num_values
            correct += int(predicted_value == expected_value)
            total += 1
            concept_mass.append(float(probabilities[candidate_token_ids].sum()))
    return {"accuracy": correct / total, "num_prompts": total, "mean_probability_on_concept_tokens": float(np.mean(concept_mass))}
