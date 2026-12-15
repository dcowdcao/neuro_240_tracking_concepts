"""Behaviour of one pretraining checkpoint on ordered concepts (pre-registration 05, section 5).

  sequence_continuation_accuracy   "Monday, Tuesday, Wednesday," -> " Thursday" (primary behaviour metric)
  concept_category_probability     probability on the concept's tokens where the concept word goes
  language_model_loss              mean next-token cross-entropy on fixed text chunks

The successor / predecessor probes of pre-registration 01, A.6 are in
src/analysis/extract_concept_token_activations.py (`concept_choice_accuracy`) and are reused unchanged.
"""

from __future__ import annotations

import numpy as np
import torch

SEQUENCE_CONTEXT_LENGTHS: tuple[int, ...] = (3, 4)


def build_sequence_continuation_items(
    concept_words: tuple[str, ...], is_cyclic: bool, context_lengths: tuple[int, ...] = SEQUENCE_CONTEXT_LENGTHS
) -> list[dict]:
    """One item per (context length, start value): prompt "A, B, C," and the index of the next value.

    Cyclic concepts wrap (..., "November, December, January," -> February). Non-cyclic concepts (number words)
    keep only items whose answer exists.
    """
    num_values = len(concept_words)
    items = []
    for context_length in context_lengths:
        for start in range(num_values):
            answer = start + context_length
            if not is_cyclic and answer >= num_values:
                continue
            shown = [concept_words[(start + offset) % num_values] for offset in range(context_length)]
            items.append({
                "prompt": ", ".join(shown) + ",",
                "answer_index": answer % num_values,
                "context_length": context_length,
                "start_index": start,
            })
    return items


def _concept_token_ids(model, concept_words: tuple[str, ...]) -> torch.Tensor:
    return torch.tensor([int(model.to_tokens(" " + word, prepend_bos=False)[0, 0]) for word in concept_words])


@torch.no_grad()
def _last_position_logits(model, prompts: list[str]) -> torch.Tensor:
    """[num_prompts, vocab] logits at each prompt's last token (BOS prepended; one prompt per forward pass)."""
    rows = []
    for prompt in prompts:
        tokens = model.to_tokens(prompt, prepend_bos=True)
        rows.append(model(tokens.to(model.cfg.device))[0, -1].float().cpu())
    return torch.stack(rows)


def sequence_continuation_accuracy(model, concept_words: tuple[str, ...], is_cyclic: bool) -> dict:
    """Exact match = top-1 over the whole vocabulary is the next value's token (pre-registration 05, section 5)."""
    items = build_sequence_continuation_items(concept_words, is_cyclic)
    token_ids = _concept_token_ids(model, concept_words)
    logits = _last_position_logits(model, [item["prompt"] for item in items])
    probabilities = torch.softmax(logits, dim=-1)
    answers = torch.tensor([item["answer_index"] for item in items])
    answer_token_ids = token_ids[answers]
    exact = (logits.argmax(dim=-1) == answer_token_ids).float()
    among_concept = (logits[:, token_ids].argmax(dim=-1) == answers).float()
    answer_probability = probabilities[torch.arange(len(items)), answer_token_ids]
    by_length = {}
    for context_length in sorted({item["context_length"] for item in items}):
        mask = torch.tensor([item["context_length"] == context_length for item in items])
        by_length[str(context_length)] = float(exact[mask].mean())
    return {
        "num_items": len(items),
        "exact_match": float(exact.mean()),
        "argmax_among_concept_tokens": float(among_concept.mean()),
        "mean_probability_of_correct_token": float(answer_probability.mean()),
        "mean_probability_on_concept_tokens": float(probabilities[:, token_ids].sum(dim=-1).mean()),
        "exact_match_by_context_length": by_length,
    }


def concept_category_probability(model, concept_words: tuple[str, ...], context_templates: tuple[str, ...]) -> float:
    """Mean over templates of the probability on the concept's tokens at the slot where the concept word goes."""
    prefixes = []
    for template in context_templates:
        if not template.endswith(" {}"):
            raise ValueError(f"template must end with ' {{}}': {template!r}")
        prefixes.append(template[: -len(" {}")])
    token_ids = _concept_token_ids(model, concept_words)
    probabilities = torch.softmax(_last_position_logits(model, prefixes), dim=-1)
    return float(probabilities[:, token_ids].sum(dim=-1).mean())


def tokenize_fixed_text_chunks(model, text: str, num_chunks: int, chunk_length: int) -> torch.Tensor:
    """[num_chunks, chunk_length] token ids: BOS + the next (chunk_length - 1) tokens of `text`, consecutive chunks."""
    token_ids = model.to_tokens(text, prepend_bos=False, truncate=False)[0]
    body = chunk_length - 1
    if token_ids.shape[0] < num_chunks * body:
        raise ValueError(f"text has {token_ids.shape[0]} tokens; need {num_chunks * body}")
    chunks = token_ids[: num_chunks * body].reshape(num_chunks, body).cpu()
    bos = torch.full((num_chunks, 1), int(model.tokenizer.bos_token_id), dtype=chunks.dtype)
    return torch.cat([bos, chunks], dim=1)


@torch.no_grad()
def language_model_loss(model, token_chunks: torch.Tensor, batch_size: int = 50) -> float:
    """Mean next-token cross-entropy (nats) over all predicted positions of the chunks."""
    losses = []
    for start in range(0, token_chunks.shape[0], batch_size):
        batch = token_chunks[start : start + batch_size].to(model.cfg.device)
        logits = model(batch)[:, :-1].float()
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1), reduction="none"
        )
        losses.append(loss.cpu().numpy())
    return float(np.concatenate(losses).mean())
