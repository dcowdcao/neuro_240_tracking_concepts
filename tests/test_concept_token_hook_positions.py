"""Hook-position checks: activations must come from the concept-word token, unaffected by batching.

Loads GPT-2 small via TransformerLens (cached locally after first download).
"""

import numpy as np
import pytest
import torch

from src.analysis.extract_concept_token_activations import (
    check_concept_words_are_single_tokens,
    extract_concept_activations_by_value,
    extract_last_token_activations,
    residual_stream_site_names,
    short_site_label,
)
from src.data.calendar_prompt_templates import (
    CONCEPT_CONTEXT_TEMPLATES,
    CONCEPT_NAMES,
    DAY_OF_WEEK_NAMES,
    MONTH_NAMES,
    fill_template,
)


@pytest.fixture(scope="module")
def gpt2_small():
    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained("gpt2", device="cpu")
    model.eval()
    return model


def test_site_names_and_labels():
    sites = residual_stream_site_names(12)
    assert len(sites) == 13
    assert sites[0] == "blocks.0.hook_resid_pre" and sites[-1] == "blocks.11.hook_resid_post"
    assert short_site_label(sites[0]) == "L0_embed" and short_site_label(sites[-1]) == "L12"


def test_all_concept_words_single_tokens(gpt2_small):
    assert len(check_concept_words_are_single_tokens(gpt2_small, MONTH_NAMES)) == 12
    assert len(check_concept_words_are_single_tokens(gpt2_small, DAY_OF_WEEK_NAMES)) == 7


@pytest.mark.parametrize("concept", ["months", "days_of_week"])
def test_last_token_of_every_prompt_is_the_concept_word(gpt2_small, concept):
    for template in CONCEPT_CONTEXT_TEMPLATES[concept]:
        for word in CONCEPT_NAMES[concept]:
            tokens = gpt2_small.to_tokens(fill_template(template, word), prepend_bos=True)[0]
            assert tokens[0].item() == gpt2_small.tokenizer.bos_token_id
            assert gpt2_small.to_string(tokens[-1:]) == " " + word, (template, word)


def test_batched_extraction_matches_single_prompt_runs(gpt2_small):
    """Bucketing by length must give the same activations as running each prompt alone."""
    prompts = [fill_template(t, w) for t in CONCEPT_CONTEXT_TEMPLATES["months"][:4] for w in MONTH_NAMES[:3]]
    sites = ["blocks.0.hook_resid_pre", "blocks.6.hook_resid_post", "blocks.11.hook_resid_post"]
    batched = extract_last_token_activations(gpt2_small, prompts, sites, max_batch_size=5)
    for prompt_index, prompt in enumerate(prompts):
        tokens = gpt2_small.to_tokens(prompt, prepend_bos=True)
        with torch.no_grad():
            _, cache = gpt2_small.run_with_cache(tokens)
        for site in sites:
            single = cache[site][0, -1].numpy()
            np.testing.assert_allclose(batched[site][prompt_index], single, rtol=1e-4, atol=1e-4)


def test_embedding_site_equals_token_plus_position_embedding(gpt2_small):
    """hook_resid_pre of block 0 at the last position = W_E[token] + W_pos[position]."""
    prompt = fill_template(CONCEPT_CONTEXT_TEMPLATES["months"][0], "March")
    activations = extract_last_token_activations(gpt2_small, [prompt], ["blocks.0.hook_resid_pre"])
    tokens = gpt2_small.to_tokens(prompt, prepend_bos=True)[0]
    expected = (gpt2_small.W_E[tokens[-1]] + gpt2_small.W_pos[len(tokens) - 1]).detach().numpy()
    np.testing.assert_allclose(activations["blocks.0.hook_resid_pre"][0], expected, rtol=1e-5, atol=1e-5)


def test_activations_by_value_layout(gpt2_small):
    """[value, template, d] ordering: entry [v, t] must equal the activation of template t filled with value v."""
    templates = CONCEPT_CONTEXT_TEMPLATES["days_of_week"][:3]
    sites = ["blocks.5.hook_resid_post"]
    by_value = extract_concept_activations_by_value(gpt2_small, DAY_OF_WEEK_NAMES, templates, sites)
    assert by_value[sites[0]].shape == (7, 3, 768)
    probe = extract_last_token_activations(gpt2_small, [fill_template(templates[2], DAY_OF_WEEK_NAMES[4])], sites)
    np.testing.assert_allclose(by_value[sites[0]][4, 2], probe[sites[0]][0], rtol=1e-4, atol=1e-4)
