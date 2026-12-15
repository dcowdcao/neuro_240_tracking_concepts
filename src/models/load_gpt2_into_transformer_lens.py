"""The single path by which the gate measures geometry for every model (pre-registration 01, Amendment 1e).

The base model and every fine-tuned checkpoint go through the same call:
  HF GPT2LMHeadModel  --(LoRA: merge_and_unload on a copy)-->  HookedTransformer.from_pretrained(
      "gpt2", hf_model=..., fold_ln=True, center_writing_weights=True, center_unembed=True)
These are the same processing flags as Step 0 (TransformerLens defaults). tests/test_gpt2_transformer_lens_loading_path.py
checks: (i) a merged LoRA with B = 0 reproduces base activations at every site within 1e-5; (ii) the Step 0
path `from_pretrained("gpt2")` equals this path; (iii) merging a nonzero LoRA (fan_in_fan_out=True,
since GPT-2 uses Conv1D) preserves the model's function.
"""

from __future__ import annotations

import copy

import torch

TRANSFORMER_LENS_PROCESSING_FLAGS = {"fold_ln": True, "center_writing_weights": True, "center_unembed": True}
GPT2_LORA_TARGET_MODULES = ["c_attn", "c_proj", "c_fc"]  # "c_proj" matches both attn.c_proj and mlp.c_proj


def build_gpt2_lora_config(rank: int, alpha_over_rank: float = 2.0, dropout: float = 0.0):
    """LoRA on all linear (Conv1D) layers of GPT-2, alpha = 2r (pre-registration B.4)."""
    from peft import LoraConfig

    return LoraConfig(
        r=rank,
        lora_alpha=alpha_over_rank * rank,
        lora_dropout=dropout,
        target_modules=GPT2_LORA_TARGET_MODULES,
        fan_in_fan_out=True,
        bias="none",
        task_type="CAUSAL_LM",
    )


def merged_hf_model_copy(model: torch.nn.Module) -> torch.nn.Module:
    """Return a plain GPT2LMHeadModel with any LoRA merged in. The input (e.g. a model mid-training) is untouched."""
    model_copy = copy.deepcopy(model).cpu()
    if hasattr(model_copy, "merge_and_unload"):
        model_copy = model_copy.merge_and_unload()
    return model_copy.eval()


def convert_hf_gpt2_to_hooked_transformer(hf_model: torch.nn.Module, device: str = "cpu"):
    """HF GPT-2 (plain or peft) -> HookedTransformer with the fixed processing flags."""
    from transformer_lens import HookedTransformer

    plain_model = merged_hf_model_copy(hf_model)
    hooked = HookedTransformer.from_pretrained(
        "gpt2", hf_model=plain_model, device=device, **TRANSFORMER_LENS_PROCESSING_FLAGS
    )
    return hooked.eval()


def load_base_gpt2_hf_model():
    from transformers import GPT2LMHeadModel

    return GPT2LMHeadModel.from_pretrained("gpt2").eval()


def load_base_gpt2_hooked_transformer(device: str = "cpu"):
    """The gate's base model, loaded through exactly the same path as fine-tuned checkpoints."""
    return convert_hf_gpt2_to_hooked_transformer(load_base_gpt2_hf_model(), device=device)


# --------------------------------------------------------------------------- saved gate checkpoints (Amendment 11)
GATE_FULL_WEIGHTS_FILENAME = "full_weights_fp32.pt"
GATE_LORA_ADAPTER_CONFIG_FILENAME = "adapter_config.json"


def load_gate_checkpoint_hf_model(checkpoint_directory):
    """HF model of one saved gate checkpoint, ``<run>/checkpoint_weights/step<NNNNN>/`` (pre-registration 01,
    Amendment 11): a peft LoRA adapter (``adapter_config.json`` + weights) on base GPT-2, or the fp32 full state
    dict ``full_weights_fp32.pt``. Pass the result to ``convert_hf_gpt2_to_hooked_transformer`` (which merges LoRA)."""
    from pathlib import Path

    directory = Path(checkpoint_directory)
    if (directory / GATE_LORA_ADAPTER_CONFIG_FILENAME).is_file():
        from peft import PeftModel

        return PeftModel.from_pretrained(load_base_gpt2_hf_model(), str(directory)).eval()
    if (directory / GATE_FULL_WEIGHTS_FILENAME).is_file():
        model = load_base_gpt2_hf_model()
        model.load_state_dict(torch.load(directory / GATE_FULL_WEIGHTS_FILENAME, map_location="cpu", weights_only=True))
        return model.eval()
    raise FileNotFoundError(
        f"{directory} has neither {GATE_LORA_ADAPTER_CONFIG_FILENAME} (LoRA) nor {GATE_FULL_WEIGHTS_FILENAME} (full fine-tuning)"
    )


def load_gate_checkpoint_hooked_transformer(checkpoint_directory, device: str = "cpu"):
    """A saved gate checkpoint through the same single path as the base model."""
    return convert_hf_gpt2_to_hooked_transformer(load_gate_checkpoint_hf_model(checkpoint_directory), device=device)
