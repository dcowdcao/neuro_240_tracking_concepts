"""The HF-hook extractor used during fine-tuning must reproduce TransformerLens (Step 0) activations exactly."""

import numpy as np
import pytest
import torch

from src.analysis.extract_concept_token_activations import extract_last_token_activations, residual_stream_site_names
from src.data.calendar_prompt_templates import MONTH_CONTEXT_TEMPLATES, MONTH_NAMES, fill_template
from src.models.gpt2_residual_stream_hooks import extract_last_token_residual_activations, next_token_choice_accuracy


@pytest.fixture(scope="module")
def hf_gpt2_and_tokenizer():
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    return model, tokenizer


@pytest.fixture(scope="module")
def tl_gpt2():
    from transformer_lens import HookedTransformer

    return HookedTransformer.from_pretrained("gpt2", device="cpu").eval()


def test_hf_hooks_match_transformer_lens_all_sites(hf_gpt2_and_tokenizer, tl_gpt2):
    model, tokenizer = hf_gpt2_and_tokenizer
    prompts = [fill_template(t, m) for t in MONTH_CONTEXT_TEMPLATES[:5] for m in MONTH_NAMES[:4]]
    sites = residual_stream_site_names(12)
    from_tl = extract_last_token_activations(tl_gpt2, prompts, sites)
    from_hf = extract_last_token_residual_activations(model, tokenizer, prompts)
    for site in sites:
        scale = np.abs(from_tl[site]).max()
        np.testing.assert_allclose(from_hf[site], from_tl[site], atol=2e-3 * scale, rtol=0, err_msg=site)


def test_hf_hooks_work_through_peft_wrapper(hf_gpt2_and_tokenizer):
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2LMHeadModel

    _, tokenizer = hf_gpt2_and_tokenizer
    base = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    reference = extract_last_token_residual_activations(base, tokenizer, ["My birthday is in March"])
    wrapped = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn", "c_proj", "c_fc"], fan_in_fan_out=True)
    )
    # LoRA B is initialised to zero, so the wrapped model must give identical activations.
    after = extract_last_token_residual_activations(wrapped, tokenizer, ["My birthday is in March"])
    for site in reference:
        np.testing.assert_allclose(after[site], reference[site], atol=1e-4)


def test_choice_accuracy_is_scored_on_candidate_tokens(hf_gpt2_and_tokenizer):
    model, tokenizer = hf_gpt2_and_tokenizer
    accuracy, correct = next_token_choice_accuracy(
        model, tokenizer, ["The month after January is"], ["February"], tuple(MONTH_NAMES)
    )
    assert accuracy in (0.0, 1.0) and len(correct) == 1
    with pytest.raises(ValueError):
        next_token_choice_accuracy(model, tokenizer, ["x"], ["a"], ("not a single token word xyz",))


def test_exact_match_is_stricter_than_forced_choice(hf_gpt2_and_tokenizer):
    """Base GPT-2 rarely outputs a month at all, so exact match must be <= forced choice and here ~0."""
    model, tokenizer = hf_gpt2_and_tokenizer
    prompts = [f"The month after {m} is" for m in MONTH_NAMES]
    answers = [MONTH_NAMES[(i + 1) % 12] for i in range(12)]
    forced, forced_items, exact_items = next_token_choice_accuracy(model, tokenizer, prompts, answers, tuple(MONTH_NAMES), return_exact_match=True)
    assert all(f or not e for f, e in zip(forced_items, exact_items))  # exact implies forced
    assert sum(exact_items) == 0  # top-1 is " the"/" a" etc. at baseline (verified in Step 0 follow-up)
