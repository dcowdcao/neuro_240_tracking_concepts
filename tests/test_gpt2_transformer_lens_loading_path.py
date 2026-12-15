"""Amendment 1e: base and fine-tuned models must be measured through one identical loading path."""

import numpy as np
import pytest
import torch

from src.analysis.extract_concept_token_activations import extract_last_token_activations, residual_stream_site_names
from src.data.calendar_prompt_templates import DAY_OF_WEEK_NAMES, MONTH_CONTEXT_TEMPLATES, MONTH_NAMES, fill_template
from src.models.load_gpt2_into_transformer_lens import (
    build_gpt2_lora_config,
    convert_hf_gpt2_to_hooked_transformer,
    load_base_gpt2_hf_model,
    merged_hf_model_copy,
)

SITES = residual_stream_site_names(12)
PROMPTS = [fill_template(t, m) for t in MONTH_CONTEXT_TEMPLATES[:4] for m in MONTH_NAMES[::3]] + [
    "We will meet on " + DAY_OF_WEEK_NAMES[2]
]


@pytest.fixture(scope="module")
def base_activations_via_gate_path():
    hooked = convert_hf_gpt2_to_hooked_transformer(load_base_gpt2_hf_model())
    return extract_last_token_activations(hooked, PROMPTS, SITES)


def _max_abs_difference(a: dict, b: dict) -> dict:
    return {site: float(np.max(np.abs(a[site] - b[site]))) for site in SITES}


def test_i_merged_lora_with_zero_B_reproduces_base_at_every_site(base_activations_via_gate_path):
    from peft import get_peft_model

    peft_model = get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=16))
    # peft initialises B = 0, so the adapter is the identity at step 0.
    assert all(torch.count_nonzero(p) == 0 for n, p in peft_model.named_parameters() if "lora_B" in n)
    hooked = convert_hf_gpt2_to_hooked_transformer(peft_model)
    differences = _max_abs_difference(extract_last_token_activations(hooked, PROMPTS, SITES), base_activations_via_gate_path)
    assert max(differences.values()) <= 1e-5, differences


def test_ii_step0_path_equals_gate_path_at_every_site(base_activations_via_gate_path):
    from transformer_lens import HookedTransformer

    step0_model = HookedTransformer.from_pretrained("gpt2", device="cpu").eval()
    differences = _max_abs_difference(extract_last_token_activations(step0_model, PROMPTS, SITES), base_activations_via_gate_path)
    assert max(differences.values()) <= 1e-5, differences


def test_iii_merging_a_nonzero_lora_preserves_the_function():
    """Random nonzero B: merged model logits == unmerged peft logits (checks fan_in_fan_out on Conv1D)."""
    from peft import get_peft_model
    from transformers import GPT2TokenizerFast

    torch.manual_seed(0)
    peft_model = get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=8)).eval()
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0.0, 0.02)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokens = torch.tensor([[tokenizer.bos_token_id] + tokenizer.encode("The month after June is")])
    with torch.no_grad():
        unmerged_logits = peft_model(input_ids=tokens).logits
        merged = merged_hf_model_copy(peft_model)
        merged_logits = merged(input_ids=tokens).logits
        base_logits = load_base_gpt2_hf_model()(input_ids=tokens).logits
    assert float((unmerged_logits - base_logits).abs().max()) > 1e-2  # the adapter really changes the model
    assert float((merged_logits - unmerged_logits).abs().max()) < 1e-3
    # the original peft model is left unmerged (training can continue)
    assert any("lora_B" in n for n, _ in peft_model.named_parameters())
    # and conversion of a non-base model to TransformerLens preserves the next-token distribution
    hooked = convert_hf_gpt2_to_hooked_transformer(peft_model)
    with torch.no_grad():
        hooked_logits = hooked(tokens)
    hooked_log_probs = torch.log_softmax(hooked_logits[0, -1], -1)
    merged_log_probs = torch.log_softmax(merged_logits[0, -1], -1)
    assert float((hooked_log_probs - merged_log_probs).abs().max()) < 1e-3
