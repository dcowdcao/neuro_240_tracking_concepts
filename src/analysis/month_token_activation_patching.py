"""Month-token activation patching on the counterfactual calendar (pre-registration 16, sections 3-6 and 9).

One call of `run_patching_for_model` = one model: every patched answer and the aggregates of section 5.

Prompts (section 3)
  `target_statements()`: the April<->August test set `cf_test__april_august` of
  `build_gate_dataset("counterfactual", "april_august")` with N in {1, 2}, 1,152 statements in build order. The source
  of (statement, M') is the statement with the same wording, direction and count and start month M'
  (`source_statement_index_table`). The month token is the one position whose token id is that of " <Month>"
  (`month_token_position` asserts exactly one). BOS is prepended (`tokenize_with_bos`), and the answer is the top-1
  token over the whole vocabulary at the last position (pre-registration 01, Amendment 7 exact match).

Sites and patches (section 4)
  13 sites: L0_embed = blocks.0.hook_resid_pre (the input of block 0) and Lk = blocks.{k-1}.hook_resid_post (the output
  of block k-1, before ln_f for L12). A patch replaces the residual stream at the month token only, at one site, and
  the forward pass continues from there.
    whole             z <- z'                                       all 132 ordered month pairs, all 13 sites
    direction_<v>     z <- z + <d, v_s> v_s,  d = (z' - z) centred over d_model     (April, August) both ways
                      v = raw (per site), sae / bsf (L7 only), random (20 per site)
    ablate_raw        z <- z - <z_tl - c_s, v_s> v_s  (no source)  the 192 statements starting at April or August
  Coordinates. The directions file holds TransformerLens-centred vectors (TL's residual = the HF residual minus its mean
  over d_model; src/models/gpt2_residual_stream_hooks.py). The patches act on the HF residual z of the loaded model:
  d is centred explicitly, and for the ablation z_tl = z - mean(z) is the TL coordinate of z, so <z_tl - c_s, v_s> is
  the TL-space projection the pre-registration defines. Every read of the residual stream goes through a LayerNorm,
  which removes the mean over d_model, so adding a multiple of v (centred, or within 1e-5 of centred for sae / bsf)
  to the HF residual is the same patch as adding it to the TL residual.

Readouts (section 5) and validity (section 6)
  O = the target's (swapped-calendar) answer, T_cf = the source's answer, T_true = the real-calendar answer for M',
  R = the real-calendar answer for M. A pair is scored when the UNPATCHED model's top-1 is right on both the target
  (O) and the source (T_cf). The categories can overlap (for April<->August pairs T_cf == R by construction, section 8),
  so the fractions need not sum to 1.
  V1: whole at L0_embed gives the source prompt's logits, max |difference| over every pair, where the source prompt's
      logits come from the same code path in the same batch (the lead's resolution, 2026-12-14: in fp32 the logits are
      ~150, so two different computations of the same function differ by ~2e-4, more than V1's 1e-4; computed the same
      way, the difference is exactly 0 when the patch is right, and O(1) when it is not).
  V2: whole at L12 changes no top-1 (against the plain forward pass's answers).
  V3: the per-site raw direction at L7 against the committed raw.pt (computed when the directions file is built,
      scripts/build_april_august_directions_by_site.py).
  V4 (implementation): v1_against_plain_forward_max_abs_logit_difference = V1 against the plain HF forward pass of
      the source prompt; fast_path_check_* = the fast path against the reference full forward pass on a seeded sample
      of FAST_PATH_CHECK_PASSES_PER_PATCH_AND_SITE passes of every (patch, site) present.

How a patched pass is computed (exact, not an approximation)
  Positions before the month token are causally upstream of it, so a patch at the month token cannot change them. One
  clean forward pass per length bucket (prompts are bucketed by token length and month position, never padded)
  caches, for every statement: the clean top-1 and logits, the residual stream at every site for the positions from
  the month token to the end (the "suffix", 2 or 4 positions here), and every block's keys and values for the
  positions before the month token. A patched pass at site s then runs only blocks s..11 on the suffix, attending to
  the cached prefix keys and values (`patched_last_position_logits`), and applies ln_f + lm_head at the last position
  only. That is the same function as a full forward pass with a hook (`patched_last_position_logits_by_full_forward`,
  the reference); every run checks the two against each other (V4).
  The model is a plain GPT2LMHeadModel (LoRA merged by merge_and_unload) in fp32 with TF32 off, in eval().
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.data.calendar_prompt_templates import MONTH_NAMES
from src.data.generate_gate_calendar_arithmetic_dataset import (
    SWAP_ARMS,
    TRUE_ORDER,
    CalendarStatement,
    answer_value_under_order,
    build_gate_dataset,
)
from src.models.gpt2_residual_stream_hooks import _unwrap_gpt2_transformer, tokenize_with_bos

PREREGISTRATION_PATH = "docs/preregistration/16_month_token_activation_patching_on_the_counterfactual_calendar.md"
SUMMARY_SCHEMA_VERSION = 1
SUMMARY_FILENAME = "patching_summary.json"
PER_PROMPT_FILENAME = "per_prompt_patched_answers.npz"
DEFAULT_DIRECTIONS_PATH = "results/month_token_activation_patching_directions/april_august_directions_by_site.pt"

SWAP_ARM = "april_august"
TARGET_SCORING_SET = f"cf_test__{SWAP_ARM}"
TARGET_STEP_COUNTS = (1, 2)
APRIL, AUGUST = SWAP_ARMS[SWAP_ARM][1]  # month indices (January = 0) of the swapped pair: 3 and 7
if (MONTH_NAMES[APRIL], MONTH_NAMES[AUGUST]) != ("April", "August"):
    raise ValueError(f"the {SWAP_ARM} arm swaps {MONTH_NAMES[APRIL]} and {MONTH_NAMES[AUGUST]}")

NUM_LAYERS = 12
SITE_NAMES: tuple[str, ...] = ("L0_embed",) + tuple(f"L{k}" for k in range(1, NUM_LAYERS + 1))
HOOK_NAMES: tuple[str, ...] = ("blocks.0.hook_resid_pre",) + tuple(
    f"blocks.{k}.hook_resid_post" for k in range(NUM_LAYERS))
FEATURIZER_DIRECTION_SITE = "L7"  # sae / bsf directions are defined at L7 = blocks.6.hook_resid_post (pre-reg 12)

PATCH_NAMES: tuple[str, ...] = (
    "whole", "direction_raw", "direction_sae", "direction_bsf", "direction_random", "ablate_raw")
PATCH_CODE = {name: code for code, name in enumerate(PATCH_NAMES)}
PAIR_PATCHES = PATCH_NAMES[:5]
NUM_RANDOM_DIRECTIONS = 20

SMOKE_TEST_SITE_NAMES = ("L0_embed", "L7", "L12")
SMOKE_TEST_NUM_RANDOM_DIRECTIONS = 2

V1_MAX_ABS_LOGIT_DIFFERENCE = 1e-4
V3_MIN_COSINE = 0.999
V4_MAX_ABS_LOGIT_DIFFERENCE = 1e-3  # both V1-against-the-plain-forward and the fast-path check
V4_MAX_TOP1_MISMATCH_FRACTION = 0.001

CLEAN_BATCH_SIZE = None  # one clean call per length bucket (at most 432 statements); see run_clean_forward_and_cache
PATCHED_BATCH_SIZE = 512
FAST_PATH_CHECK_PASSES_PER_PATCH_AND_SITE = 64
FAST_PATH_CHECK_SEED = 16
FAST_PATH_CHECK_BATCH_SIZE = 128


# ----------------------------------------------------------------------------------------- prompts (section 3)

def target_statements() -> list[CalendarStatement]:
    """The 1,152 target statements (4 test frames x 6 cores x 2 directions x N in {1, 2} x 12 start months), build order."""
    pool = build_gate_dataset("counterfactual", SWAP_ARM)
    return [s for s in pool[TARGET_SCORING_SET] if s.step_count in TARGET_STEP_COUNTS]


def smoke_test_statement_indices(statements: list[CalendarStatement]) -> list[int]:
    """Two wordings x 12 months: the first forward wording at N = 1 and the first backward wording at N = 2."""
    chosen = []
    for direction, step_count in (("forward", 1), ("backward", 2)):
        first = next(s for s in statements if s.direction == direction and s.step_count == step_count)
        chosen.append((first.wording_id, direction, step_count))
    return [i for i, s in enumerate(statements) if (s.wording_id, s.direction, s.step_count) in chosen]


def real_calendar_answer_value(start_value: int, step_count: int, direction: str) -> int:
    return answer_value_under_order(start_value, step_count, direction, TRUE_ORDER["months"])


def source_statement_index_table(statements: list[CalendarStatement]) -> np.ndarray:
    """[num_statements, 12]: entry (i, m) = index of the statement with i's wording, direction and count, start month m."""
    index_by_key = {}
    for index, s in enumerate(statements):
        key = (s.wording_id, s.direction, s.step_count, s.start_value)
        if key in index_by_key:
            raise ValueError(f"two statements share wording, direction, count and start month: {key}")
        index_by_key[key] = index
    table = np.full((len(statements), len(MONTH_NAMES)), -1, dtype=np.int64)
    for index, s in enumerate(statements):
        for month in range(len(MONTH_NAMES)):
            key = (s.wording_id, s.direction, s.step_count, month)
            if key not in index_by_key:
                raise ValueError(f"statement {index} has no source with start month {month}: {key}")
            table[index, month] = index_by_key[key]
    return table


def month_token_ids(tokenizer) -> np.ndarray:
    """[12] token id of " <Month>"; every month name must be one GPT-2 token."""
    ids = []
    for name in MONTH_NAMES:
        tokens = tokenizer.encode(" " + name)
        if len(tokens) != 1:
            raise ValueError(f"' {name}' is {len(tokens)} GPT-2 tokens, expected 1")
        ids.append(tokens[0])
    return np.array(ids, dtype=np.int64)


def month_token_position(token_ids: list[int], month_token_id: int) -> int:
    """The one position whose token is the start month's; raises unless it occurs exactly once."""
    positions = [i for i, token in enumerate(token_ids) if token == month_token_id]
    if len(positions) != 1:
        raise ValueError(f"month token {month_token_id} occurs {len(positions)} times in {token_ids}, expected once")
    return positions[0]


# ----------------------------------------------------------------------------------------- model

def configure_full_fp32_precision() -> None:
    """fp32 matrix products everywhere (no TF32 on CUDA), as the pre-registration requires."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def merge_lora_if_present(model: torch.nn.Module) -> torch.nn.Module:
    """A plain GPT2LMHeadModel: peft LoRA merged into the weights (merge_and_unload); other models unchanged."""
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    return model.eval()


def load_model_for_patching(checkpoint_directory: str | Path | None, device: str) -> torch.nn.Module:
    """A gate checkpoint (pre-registration 01, Amendment 11; None = base GPT-2), LoRA merged, fp32, eval(), on device."""
    from src.models.load_gpt2_into_transformer_lens import load_base_gpt2_hf_model, load_gate_checkpoint_hf_model

    if checkpoint_directory is None:
        model = load_base_gpt2_hf_model()
    else:
        model = load_gate_checkpoint_hf_model(checkpoint_directory)
    return merge_lora_if_present(model).float().to(device).eval()


def load_gpt2_tokenizer():
    from transformers import GPT2TokenizerFast

    return GPT2TokenizerFast.from_pretrained("gpt2")


def _check_supported_attention(transformer: torch.nn.Module) -> None:
    for block in transformer.h:
        attention = block.attn
        if attention.scale_attn_by_inverse_layer_idx or attention.reorder_and_upcast_attn or attention.is_cross_attention:
            raise ValueError("the suffix forward pass supports GPT-2's default self-attention only")


# ----------------------------------------------------------------------------------------- patches (section 4)

def centred_over_model_dimension(vectors: torch.Tensor) -> torch.Tensor:
    return vectors - vectors.mean(dim=-1, keepdim=True)


def direction_patched_activation(target: torch.Tensor, source: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """z + <d, v> v with d = (z' - z) centred over d_model: the v-component of z becomes the source's, the rest stays.

    target, source [..., d]; direction [..., d] or [d], unit."""
    difference = centred_over_model_dimension(source - target)
    coefficient = (difference * direction).sum(dim=-1, keepdim=True)
    return target + coefficient * direction


def ablated_activation(target: torch.Tensor, centre: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """z - <z_tl - c, v> v, z_tl = z centred over d_model (TL coordinates): <z_tl - c, v> becomes 0."""
    coefficient = ((centred_over_model_dimension(target) - centre) * direction).sum(dim=-1, keepdim=True)
    return target - coefficient * direction


# ----------------------------------------------------------------------------------------- directions file

def load_patching_directions(path: str | Path) -> dict:
    """The per-site directions of scripts/build_april_august_directions_by_site.py, checked for shape and site order."""
    directions = torch.load(Path(path), map_location="cpu", weights_only=False)
    if list(directions["site_names"]) != list(SITE_NAMES) or list(directions["hook_names"]) != list(HOOK_NAMES):
        raise ValueError(f"{path}: site order differs from {SITE_NAMES}")
    d_model = directions["raw"].shape[-1]
    expected = {"raw": (len(SITE_NAMES), d_model), "centre": (len(SITE_NAMES), d_model), "sae_l7": (d_model,),
                "bsf_l7": (d_model,), "random": (len(SITE_NAMES), NUM_RANDOM_DIRECTIONS, d_model)}
    for key, shape in expected.items():
        if tuple(directions[key].shape) != shape:
            raise ValueError(f"{path}: {key} has shape {tuple(directions[key].shape)}, expected {shape}")
    return directions


def _direction_table_by_site(directions: dict, num_random_directions: int, device) -> torch.Tensor:
    """[13, 3 + R, d]: row 0 raw, 1 sae, 2 bsf (zero except at L7), 3 + r random direction r."""
    num_sites, d_model = directions["raw"].shape
    table = torch.zeros(num_sites, 3 + num_random_directions, d_model, dtype=torch.float32)
    table[:, 0] = directions["raw"].float()
    l7 = SITE_NAMES.index(FEATURIZER_DIRECTION_SITE)
    table[l7, 1] = directions["sae_l7"].float()
    table[l7, 2] = directions["bsf_l7"].float()
    table[:, 3:] = directions["random"][:, :num_random_directions].float()
    return table.to(device)


def _direction_row_index(patch_code: np.ndarray, random_index: np.ndarray) -> np.ndarray:
    row = np.zeros(len(patch_code), dtype=np.int64)
    row[patch_code == PATCH_CODE["direction_sae"]] = 1
    row[patch_code == PATCH_CODE["direction_bsf"]] = 2
    is_random = patch_code == PATCH_CODE["direction_random"]
    row[is_random] = 3 + random_index[is_random].astype(np.int64)
    return row


# ----------------------------------------------------------------------------------------- the plan of patched passes

@dataclass
class PatchingPlan:
    """Every patched forward pass of one model, in canonical order: patch, site, random direction, statement, source."""
    patch_code: np.ndarray  # int8, index into PATCH_NAMES
    site_index: np.ndarray  # int8, index into SITE_NAMES
    random_index: np.ndarray  # int8, -1 unless direction_random
    statement_index: np.ndarray  # int32, index into this run's statements
    source_statement_index: np.ndarray  # int32, -1 for ablate_raw
    source_month: np.ndarray  # int8, -1 for ablate_raw
    groups: list[tuple[str, int, int | None, int, int]]  # (patch, site index, random index, start, stop) per summary row

    def __len__(self) -> int:
        return len(self.patch_code)


def build_patching_plan(statements: list[CalendarStatement], source_table: np.ndarray, site_indices: list[int],
                        num_random_directions: int) -> PatchingPlan:
    start = np.array([s.start_value for s in statements], dtype=np.int64)
    num_months = len(MONTH_NAMES)
    april_august = np.nonzero((start == APRIL) | (start == AUGUST))[0]
    swapped_in_month = np.where(start[april_august] == APRIL, AUGUST, APRIL)
    months_grid = np.tile(np.arange(num_months), (len(statements), 1))
    other_months = months_grid[months_grid != start[:, None]].reshape(len(statements), num_months - 1)
    whole_targets = np.repeat(np.arange(len(statements)), num_months - 1)
    whole_months = other_months.reshape(-1)

    pieces: list[tuple[str, int, int | None, np.ndarray, np.ndarray]] = []  # (patch, site, random, targets, months)
    l7 = SITE_NAMES.index(FEATURIZER_DIRECTION_SITE)
    for site in site_indices:
        pieces.append(("whole", site, None, whole_targets, whole_months))
    for site in site_indices:
        pieces.append(("direction_raw", site, None, april_august, swapped_in_month))
    for patch in ("direction_sae", "direction_bsf"):
        if l7 in site_indices:
            pieces.append((patch, l7, None, april_august, swapped_in_month))
    for site in site_indices:
        for random_index in range(num_random_directions):
            pieces.append(("direction_random", site, random_index, april_august, swapped_in_month))
    for site in site_indices:
        pieces.append(("ablate_raw", site, None, april_august, np.full(len(april_august), -1)))

    columns = defaultdict(list)
    groups, cursor = [], 0
    for patch, site, random_index, targets, months in pieces:
        count = len(targets)
        columns["patch_code"].append(np.full(count, PATCH_CODE[patch], dtype=np.int8))
        columns["site_index"].append(np.full(count, site, dtype=np.int8))
        columns["random_index"].append(np.full(count, -1 if random_index is None else random_index, dtype=np.int8))
        columns["statement_index"].append(targets.astype(np.int32))
        sources = np.where(months >= 0, source_table[targets, np.maximum(months, 0)], -1)
        columns["source_statement_index"].append(sources.astype(np.int32))
        columns["source_month"].append(months.astype(np.int8))
        groups.append((patch, site, random_index, cursor, cursor + count))
        cursor += count
    return PatchingPlan(**{key: np.concatenate(value) for key, value in columns.items()}, groups=groups)


def fast_path_check_rows(plan: PatchingPlan, seed: int, passes_per_patch_and_site: int) -> np.ndarray:
    """Sorted plan rows for V4: for every (patch, site) present, min(passes_per_patch_and_site, its rows) rows drawn
    without replacement (direction_random: over all its random directions at that site)."""
    rng = np.random.default_rng(seed)
    chosen = []
    for patch_code in range(len(PATCH_NAMES)):
        for site in range(len(SITE_NAMES)):
            rows = np.nonzero((plan.patch_code == patch_code) & (plan.site_index == site))[0]
            if len(rows):
                chosen.append(rng.choice(rows, size=min(passes_per_patch_and_site, len(rows)), replace=False))
    return np.sort(np.concatenate(chosen)) if chosen else np.zeros(0, dtype=np.int64)


def full_run_num_patched_forward_passes() -> int:
    """Patched forward passes of one full (non-smoke) model run: 220,032."""
    statements = target_statements()
    plan = build_patching_plan(statements, source_statement_index_table(statements), list(range(len(SITE_NAMES))),
                               NUM_RANDOM_DIRECTIONS)
    return len(plan)


# ----------------------------------------------------------------------------------------- forward passes

@dataclass
class LengthBucket:
    """Statements of one token length and month position, with the clean-pass caches of the fast path."""
    sequence_length: int
    month_position: int
    statement_indices: np.ndarray  # indices into this run's statements
    token_ids: torch.Tensor  # [n, T]
    suffix_hidden_by_site: torch.Tensor | None = None  # [13, n, T - p, d] HF residual at positions p..T-1
    prefix_keys: torch.Tensor | None = None  # [12, n, heads, p, head_dim] each block's keys at positions 0..p-1
    prefix_values: torch.Tensor | None = None  # [12, n, heads, p, head_dim]


def _require_finite(logits: torch.Tensor, where: str) -> None:
    """Refuse non-finite logits: a NaN would otherwise vanish from the running maxima of V1 / V4 (review, F2)."""
    if not torch.isfinite(logits).all():
        raise RuntimeError(f"non-finite logits in the {where}")


def _require_sources_aligned_with_targets(plan: "PatchingPlan", buckets: list["LengthBucket"],
                                          bucket_of_statement: np.ndarray, local_index: np.ndarray) -> None:
    """Every (target, source) pair is in one length bucket, and the two prompts differ only at the month token
    (review, F4): otherwise `local_index[source]` would silently pick another statement of the target's bucket."""
    has_source = plan.source_statement_index >= 0
    pairs = np.unique(np.stack([plan.statement_index[has_source], plan.source_statement_index[has_source]], axis=1),
                      axis=0)
    if not len(pairs):
        return
    targets, sources = pairs[:, 0], pairs[:, 1]
    if (bucket_of_statement[targets] != bucket_of_statement[sources]).any():
        raise RuntimeError("a source prompt is not in its target's length bucket")
    for bucket_number, bucket in enumerate(buckets):
        in_bucket = bucket_of_statement[targets] == bucket_number
        if not in_bucket.any():
            continue
        tokens = bucket.token_ids.cpu().numpy()
        target_tokens, source_tokens = tokens[local_index[targets[in_bucket]]], tokens[local_index[sources[in_bucket]]]
        off_month = np.ones(tokens.shape[1], dtype=bool)
        off_month[bucket.month_position] = False
        if (target_tokens[:, off_month] != source_tokens[:, off_month]).any():
            raise RuntimeError("a source prompt differs from its target away from the month token")
        if (target_tokens[:, bucket.month_position] == source_tokens[:, bucket.month_position]).any():
            raise RuntimeError("a source prompt has the same month token as its target")


def build_length_buckets(token_lists: list[list[int]], month_positions: list[int], device) -> list[LengthBucket]:
    indices_by_shape: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (tokens, position) in enumerate(zip(token_lists, month_positions)):
        indices_by_shape[(len(tokens), position)].append(index)
    return [
        LengthBucket(length, position, np.array(indices, dtype=np.int64),
                     torch.tensor([token_lists[i] for i in indices], dtype=torch.long, device=device))
        for (length, position), indices in sorted(indices_by_shape.items())
    ]


def _last_position_logits(model: torch.nn.Module, transformer: torch.nn.Module, final_residual: torch.Tensor) -> torch.Tensor:
    return model.get_output_embeddings()(transformer.ln_f(final_residual))


@torch.no_grad()
def run_clean_forward_and_cache(model: torch.nn.Module, buckets: list[LengthBucket], num_statements: int,
                                max_batch_size: int | None = CLEAN_BATCH_SIZE) -> torch.Tensor:
    """The unpatched model on every statement (plain HF forward pass): returns its last-position logits [n, vocab] and
    fills each bucket's suffix residuals (all 13 sites) and prefix keys / values (all 12 blocks).

    max_batch_size None (the default) = one call per bucket. Then statements that share their tokens before the month
    token (a target and its sources) get bitwise-identical prefix keys / values, which V1 relies on: CPU matrix
    products can round differently when the same row is in calls of different sizes."""
    transformer = _unwrap_gpt2_transformer(model)
    _check_supported_attention(transformer)
    num_layers = len(transformer.h)
    d_model = transformer.wte.weight.shape[1]
    heads = transformer.h[0].attn.num_heads
    head_dim = d_model // heads
    vocabulary = model.get_output_embeddings().weight.shape[0]
    device = buckets[0].token_ids.device if buckets else torch.device("cpu")
    current: dict = {}  # the bucket and rows of the running call; the hooks copy only the slices the fast path needs

    def save_suffix(site: int, hidden: torch.Tensor) -> None:
        bucket = current["bucket"]
        bucket.suffix_hidden_by_site[site, current["rows"]] = hidden[:, bucket.month_position:, :].float()

    def save_block_input(_module, args, kwargs):
        save_suffix(0, args[0] if args else kwargs["hidden_states"])

    def make_block_output_saver(layer: int):
        def save_block_output(_module, _args, output):
            save_suffix(layer + 1, output[0] if isinstance(output, tuple) else output)
        return save_block_output

    def make_prefix_key_value_saver(layer: int):
        def save_prefix_keys_and_values(_module, _args, output):
            bucket, rows, position = current["bucket"], current["rows"], current["bucket"].month_position
            _, keys, values = output.split(d_model, dim=2)
            batch = keys.shape[0]
            bucket.prefix_keys[layer, rows] = (
                keys[:, :position].reshape(batch, position, heads, head_dim).transpose(1, 2).float())
            bucket.prefix_values[layer, rows] = (
                values[:, :position].reshape(batch, position, heads, head_dim).transpose(1, 2).float())
        return save_prefix_keys_and_values

    handles = [transformer.h[0].register_forward_pre_hook(save_block_input, with_kwargs=True)]
    for layer, block in enumerate(transformer.h):
        handles.append(block.register_forward_hook(make_block_output_saver(layer)))
        handles.append(block.attn.c_attn.register_forward_hook(make_prefix_key_value_saver(layer)))
    clean_logits = torch.zeros(num_statements, vocabulary, dtype=torch.float32, device=device)
    try:
        for bucket in buckets:
            n, length = bucket.token_ids.shape
            position = bucket.month_position
            bucket.suffix_hidden_by_site = torch.zeros(num_layers + 1, n, length - position, d_model, device=device)
            bucket.prefix_keys = torch.zeros(num_layers, n, heads, position, head_dim, device=device)
            bucket.prefix_values = torch.zeros(num_layers, n, heads, position, head_dim, device=device)
            step = n if max_batch_size is None else max_batch_size
            for start in range(0, n, step):
                rows = slice(start, start + step)
                current.update(bucket=bucket, rows=rows)
                output = transformer(input_ids=bucket.token_ids[rows])
                logits = model.get_output_embeddings()(output.last_hidden_state[:, -1, :])
                clean_logits[torch.as_tensor(bucket.statement_indices[rows], device=device)] = logits.float()
    finally:
        for handle in handles:
            handle.remove()
    return clean_logits


def _block_forward_on_suffix(block: torch.nn.Module, hidden: torch.Tensor, prefix_keys: torch.Tensor,
                             prefix_values: torch.Tensor) -> torch.Tensor:
    """One GPT-2 block (eval) on the suffix positions [B, S, d], attending causally to cached prefix keys / values."""
    attention = block.attn
    batch, suffix_length, d_model = hidden.shape
    heads, head_dim = attention.num_heads, attention.head_dim
    prefix_length = prefix_keys.shape[2]
    queries, keys, values = attention.c_attn(block.ln_1(hidden)).split(attention.split_size, dim=2)
    queries = queries.view(batch, suffix_length, heads, head_dim).transpose(1, 2)
    keys = torch.cat([prefix_keys, keys.view(batch, suffix_length, heads, head_dim).transpose(1, 2)], dim=2)
    values = torch.cat([prefix_values, values.view(batch, suffix_length, heads, head_dim).transpose(1, 2)], dim=2)
    scores = torch.matmul(queries, keys.transpose(-1, -2)) * attention.scaling
    key_positions = torch.arange(prefix_length + suffix_length, device=hidden.device)
    query_positions = prefix_length + torch.arange(suffix_length, device=hidden.device)
    blocked = key_positions[None, :] > query_positions[:, None]  # [S, T]: a query sees keys at or before it
    scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
    attended = torch.matmul(torch.softmax(scores, dim=-1), values)
    attended = attended.transpose(1, 2).reshape(batch, suffix_length, d_model)
    hidden = hidden + attention.c_proj(attended)
    return hidden + block.mlp(block.ln_2(hidden))


@torch.no_grad()
def patched_last_position_logits(model: torch.nn.Module, bucket: LengthBucket, site_index: int,
                                 local_targets: torch.Tensor, patched_month_residual: torch.Tensor) -> torch.Tensor:
    """Fast path: last-position logits [B, vocab] of bucket statements `local_targets` (indices into the bucket) with
    the month token's residual at `site_index` replaced by `patched_month_residual` [B, d] (HF coordinates)."""
    transformer = _unwrap_gpt2_transformer(model)
    hidden = bucket.suffix_hidden_by_site[site_index, local_targets].clone()
    hidden[:, 0, :] = patched_month_residual
    for layer in range(site_index, len(transformer.h)):
        hidden = _block_forward_on_suffix(transformer.h[layer], hidden, bucket.prefix_keys[layer, local_targets],
                                          bucket.prefix_values[layer, local_targets])
    return _last_position_logits(model, transformer, hidden[:, -1, :])


@torch.no_grad()
def patched_last_position_logits_by_full_forward(model: torch.nn.Module, token_ids: torch.Tensor, site_index: int,
                                                 month_position: int, patched_month_residual: torch.Tensor) -> torch.Tensor:
    """Reference: the full HF forward pass with a hook that replaces the month token's residual at the site
    (L0_embed: forward pre-hook on block 0; Lk: forward hook on block k-1). token_ids [B, T] -> logits [B, vocab]."""
    transformer = _unwrap_gpt2_transformer(model)

    def replace_month_residual(hidden: torch.Tensor) -> torch.Tensor:
        hidden = hidden.clone()
        hidden[:, month_position, :] = patched_month_residual.to(hidden.dtype)
        return hidden

    def patch_block_input(_module, args, kwargs):
        if args:
            return (replace_month_residual(args[0]), *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": replace_month_residual(kwargs["hidden_states"])}

    def patch_block_output(_module, _args, output):
        if isinstance(output, tuple):
            return (replace_month_residual(output[0]), *output[1:])
        return replace_month_residual(output)

    if site_index == 0:
        handle = transformer.h[0].register_forward_pre_hook(patch_block_input, with_kwargs=True)
    else:
        handle = transformer.h[site_index - 1].register_forward_hook(patch_block_output)
    try:
        output = transformer(input_ids=token_ids)
    finally:
        handle.remove()
    return model.get_output_embeddings()(output.last_hidden_state[:, -1, :])


# ----------------------------------------------------------------------------------------- the run

def _patched_month_residuals(rows: np.ndarray, plan: PatchingPlan, bucket: LengthBucket, local_index: np.ndarray,
                             site_index: int, direction_table: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """[len(rows), d]: the replacement month-token residual of every plan row (all in this bucket, at this site)."""
    device = bucket.suffix_hidden_by_site.device
    patch_code = plan.patch_code[rows]
    targets = torch.as_tensor(local_index[plan.statement_index[rows]], device=device)
    has_source = plan.source_statement_index[rows] >= 0
    sources_np = np.where(has_source, local_index[np.maximum(plan.source_statement_index[rows], 0)],
                          local_index[plan.statement_index[rows]])
    sources = torch.as_tensor(sources_np, device=device)
    month_residual = bucket.suffix_hidden_by_site[site_index, :, 0, :]
    target_residual, source_residual = month_residual[targets], month_residual[sources]
    directions = direction_table[site_index, torch.as_tensor(_direction_row_index(patch_code, plan.random_index[rows]),
                                                             device=device)]
    is_whole = torch.as_tensor(patch_code == PATCH_CODE["whole"], device=device)[:, None]
    is_ablation = torch.as_tensor(patch_code == PATCH_CODE["ablate_raw"], device=device)[:, None]
    direction_patched = direction_patched_activation(target_residual, source_residual, directions)
    ablated = ablated_activation(target_residual, centres[site_index], directions)
    return torch.where(is_whole, source_residual, torch.where(is_ablation, ablated, direction_patched))


def _fraction(values: np.ndarray) -> float | None:
    return float(np.mean(values)) if len(values) else None


def _summary_rows(plan: PatchingPlan, patched_top1: np.ndarray, scored: np.ndarray, clean_top1: np.ndarray,
                  answer_token: np.ndarray, real_answer_token: np.ndarray) -> list[dict]:
    rows = []
    for patch, site, random_index, start, stop in plan.groups:
        top1 = patched_top1[start:stop]
        targets = plan.statement_index[start:stop]
        row = {"patch": patch, "site": SITE_NAMES[site], "random_index": random_index, "num_pairs": stop - start,
               "num_scored": None, "follows_source_cf": None, "keeps_original": None, "follows_source_true": None,
               "real_answer_for_target": None, "other": None,
               "em_cf": None, "em_true": None, "em_cf_clean": None, "em_true_clean": None}
        if patch in PAIR_PATCHES:
            sources = plan.source_statement_index[start:stop]
            keep = scored[start:stop]
            top1, targets, sources = top1[keep], targets[keep], sources[keep]
            follows_cf = top1 == answer_token[sources]
            keeps = top1 == answer_token[targets]
            follows_true = top1 == real_answer_token[sources]
            real_for_target = top1 == real_answer_token[targets]
            row.update(num_scored=int(keep.sum()), follows_source_cf=_fraction(follows_cf), keeps_original=_fraction(keeps),
                       follows_source_true=_fraction(follows_true), real_answer_for_target=_fraction(real_for_target),
                       other=_fraction(~(follows_cf | keeps | follows_true | real_for_target)))
        else:
            row.update(num_scored=stop - start,
                       em_cf=_fraction(top1 == answer_token[targets]), em_true=_fraction(top1 == real_answer_token[targets]),
                       em_cf_clean=_fraction(clean_top1[targets] == answer_token[targets]),
                       em_true_clean=_fraction(clean_top1[targets] == real_answer_token[targets]))
        rows.append(row)
    return rows


def _synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _library_versions() -> dict:
    import transformers

    versions = {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__}
    try:
        import peft

        versions["peft"] = peft.__version__
    except ImportError:
        pass
    return versions


def run_patching_for_model(model_entry: dict, checkpoint_directory: str | Path | None, output_directory: str | Path,
                           device: str, directions_path: str | Path, smoke_test: bool = False) -> dict:
    """Pre-registration 16 for one model (an entry of configs/month_token_activation_patching_models.yaml).

    checkpoint_directory None = base GPT-2 (smoke tests and timing only). Writes output_directory/patching_summary.json
    and output_directory/per_prompt_patched_answers.npz; returns the summary. smoke_test: 2 wordings x 12 months,
    sites L0_embed / L7 / L12, 2 random directions."""
    from src.utils.run_provenance import collect_run_provenance

    configure_full_fp32_precision()
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    directions_path = Path(directions_path)
    provenance = collect_run_provenance()
    load_started = time.perf_counter()
    model = load_model_for_patching(checkpoint_directory, device)
    tokenizer = load_gpt2_tokenizer()
    model_load_seconds = time.perf_counter() - load_started
    run_started = time.perf_counter()

    directions = load_patching_directions(directions_path)
    all_statements = target_statements()
    if smoke_test:
        full_index = np.array(smoke_test_statement_indices(all_statements), dtype=np.int64)
        site_indices = [SITE_NAMES.index(name) for name in SMOKE_TEST_SITE_NAMES]
        num_random_directions = SMOKE_TEST_NUM_RANDOM_DIRECTIONS
    else:
        full_index = np.arange(len(all_statements), dtype=np.int64)
        site_indices = list(range(len(SITE_NAMES)))
        num_random_directions = NUM_RANDOM_DIRECTIONS
    statements = [all_statements[i] for i in full_index]
    source_table = source_statement_index_table(statements)
    plan = build_patching_plan(statements, source_table, site_indices, num_random_directions)

    month_ids = month_token_ids(tokenizer)
    token_lists = [tokenize_with_bos(tokenizer, s.prompt) for s in statements]
    month_positions = [month_token_position(tokens, int(month_ids[s.start_value]))
                       for tokens, s in zip(token_lists, statements)]
    answer_value = np.array([s.answer_value for s in statements], dtype=np.int64)
    real_answer_value = np.array([real_calendar_answer_value(s.start_value, s.step_count, s.direction)
                                  for s in statements], dtype=np.int64)
    answer_token, real_answer_token = month_ids[answer_value], month_ids[real_answer_value]

    # Clean pass: unpatched answers, plus the caches of the fast path.
    buckets = build_length_buckets(token_lists, month_positions, device)
    clean_started = time.perf_counter()
    clean_logits = run_clean_forward_and_cache(model, buckets, len(statements))
    _require_finite(clean_logits, "clean forward")
    clean_top1 = clean_logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
    clean_forward_seconds = time.perf_counter() - clean_started
    clean_correct = clean_top1 == answer_token
    has_source = plan.source_statement_index >= 0
    scored = np.where(has_source, clean_correct[plan.statement_index] & clean_correct[np.maximum(plan.source_statement_index, 0)],
                      True)

    bucket_of_statement = np.zeros(len(statements), dtype=np.int64)
    local_index = np.zeros(len(statements), dtype=np.int64)
    for bucket_number, bucket in enumerate(buckets):
        bucket_of_statement[bucket.statement_indices] = bucket_number
        local_index[bucket.statement_indices] = np.arange(len(bucket.statement_indices))
    bucket_of_row = bucket_of_statement[plan.statement_index]
    _require_sources_aligned_with_targets(plan, buckets, bucket_of_statement, local_index)
    direction_table = _direction_table_by_site(directions, num_random_directions, device)
    centres = directions["centre"].float().to(device)

    # Patched passes, grouped by (bucket, site), rows sorted by source. V1: every batch at L0_embed also runs the
    # sources of its `whole` rows unpatched (same code, same batch) and compares each pair with its source's row.
    patched_top1 = np.full(len(plan), -1, dtype=np.int64)
    v1_max_difference, v1_plain_forward_max_difference, v1_num_pairs = 0.0, 0.0, 0
    whole, l0, l12 = PATCH_CODE["whole"], 0, len(SITE_NAMES) - 1
    patched_started = time.perf_counter()
    for bucket_number, bucket in enumerate(buckets):
        for site in site_indices:
            group_rows = np.nonzero((bucket_of_row == bucket_number) & (plan.site_index == site))[0]
            group_rows = group_rows[np.argsort(plan.source_statement_index[group_rows], kind="stable")]
            for start in range(0, len(group_rows), PATCHED_BATCH_SIZE):
                rows = group_rows[start:start + PATCHED_BATCH_SIZE]
                patched = _patched_month_residuals(rows, plan, bucket, local_index, site, direction_table, centres)
                targets = local_index[plan.statement_index[rows]]
                v1_rows = (np.nonzero(plan.patch_code[rows] == whole)[0] if site == l0
                           else np.zeros(0, dtype=np.int64))
                v1_sources = plan.source_statement_index[rows[v1_rows]]
                reference_sources = np.unique(v1_sources)
                if len(reference_sources):
                    reference_local = local_index[reference_sources]
                    targets = np.concatenate([targets, reference_local])
                    unpatched = bucket.suffix_hidden_by_site[l0, torch.as_tensor(reference_local, device=device), 0]
                    patched = torch.cat([patched, unpatched])
                logits = patched_last_position_logits(model, bucket, site, torch.as_tensor(targets, device=device),
                                                      patched)
                _require_finite(logits, "patched forward")
                patched_top1[rows] = logits[:len(rows)].argmax(dim=-1).cpu().numpy()
                if len(v1_rows):
                    pair_logits = logits[torch.as_tensor(v1_rows, device=device)]
                    reference_rows = len(rows) + np.searchsorted(reference_sources, v1_sources)
                    same_path = (pair_logits - logits[torch.as_tensor(reference_rows, device=device)]).abs().max()
                    plain_forward = (pair_logits - clean_logits[torch.as_tensor(v1_sources, device=device)]).abs().max()
                    v1_max_difference = max(v1_max_difference, float(same_path))
                    v1_plain_forward_max_difference = max(v1_plain_forward_max_difference, float(plain_forward))
                    v1_num_pairs += len(v1_rows)
    _synchronize(device)
    patched_forward_seconds = time.perf_counter() - patched_started
    if (patched_top1 < 0).any():
        raise RuntimeError("some planned patched passes were not run")
    v2_rows = np.nonzero((plan.patch_code == whole) & (plan.site_index == l12))[0]
    v2_changed = int((patched_top1[v2_rows] != clean_top1[plan.statement_index[v2_rows]]).sum())

    # Fast path against the reference full forward pass (V4): a seeded sample of every (patch, site) present.
    check_started = time.perf_counter()
    check_rows = fast_path_check_rows(plan, FAST_PATH_CHECK_SEED, FAST_PATH_CHECK_PASSES_PER_PATCH_AND_SITE)
    reference_top1 = np.full(len(plan), -1, dtype=np.int64)
    check_max_difference = 0.0
    for bucket_number, bucket in enumerate(buckets):
        for site in site_indices:
            group_rows = check_rows[(bucket_of_row[check_rows] == bucket_number) & (plan.site_index[check_rows] == site)]
            for start in range(0, len(group_rows), FAST_PATH_CHECK_BATCH_SIZE):
                rows = group_rows[start:start + FAST_PATH_CHECK_BATCH_SIZE]
                patched = _patched_month_residuals(rows, plan, bucket, local_index, site, direction_table, centres)
                targets = torch.as_tensor(local_index[plan.statement_index[rows]], device=device)
                fast = patched_last_position_logits(model, bucket, site, targets, patched)
                reference = patched_last_position_logits_by_full_forward(model, bucket.token_ids[targets], site,
                                                                         bucket.month_position, patched)
                _require_finite(fast, "fast-path check (fast)")
                _require_finite(reference, "fast-path check (reference)")
                check_max_difference = max(check_max_difference, float((fast - reference).abs().max()))
                reference_top1[rows] = reference.argmax(dim=-1).cpu().numpy()
    check_top1_mismatches = int((reference_top1[check_rows] != patched_top1[check_rows]).sum())
    fast_path_check_seconds = time.perf_counter() - check_started

    critical = np.array([s.answer_differs_from_true_order for s in statements])
    start_value = np.array([s.start_value for s in statements], dtype=np.int64)
    april_august_start = (start_value == APRIL) | (start_value == AUGUST)
    summary = {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "preregistration": PREREGISTRATION_PATH,
        "smoke_test": bool(smoke_test),
        "model": {key: model_entry.get(key) for key in ("label", "group", "seed", "e1_source", "run_name", "step")}
                 | {"checkpoint_directory": None if checkpoint_directory is None else str(checkpoint_directory)},
        "site_names": list(SITE_NAMES),
        "clean": {
            "num_target_statements": len(statements),
            "em_cf_all": _fraction(clean_correct),
            "em_cf_critical": _fraction(clean_correct[critical]),
            "em_cf_april_august_start": _fraction(clean_correct[april_august_start]),
            "em_true_april_august_start": _fraction((clean_top1 == real_answer_token)[april_august_start]),
        },
        "rows": _summary_rows(plan, patched_top1, scored, clean_top1, answer_token, real_answer_token),
        "validity": {
            "v1_l0_whole_max_abs_logit_difference": v1_max_difference,
            "v1_num_pairs_checked": v1_num_pairs,
            "v2_l12_whole_num_changed_answers": v2_changed,
            "v2_num_pairs_checked": len(v2_rows),
            "v3_raw_l7_cosine_with_committed": float(directions["raw_l7_cosine_with_committed"]),
            "v1_against_plain_forward_max_abs_logit_difference": v1_plain_forward_max_difference,
            "fast_path_check_max_abs_logit_difference": check_max_difference,
            "fast_path_check_num_top1_mismatches": check_top1_mismatches,
            "fast_path_check_num_passes_checked": len(check_rows),
            "fast_path_check_seed": FAST_PATH_CHECK_SEED,
            "fast_path_check_passes_per_patch_and_site": FAST_PATH_CHECK_PASSES_PER_PATCH_AND_SITE,
        },
        "timing": {
            "device": device,
            "seconds": time.perf_counter() - run_started,
            "num_patched_forward_passes": len(plan),
            "model_load_seconds": model_load_seconds,
            "clean_forward_seconds": clean_forward_seconds,
            "patched_forward_seconds": patched_forward_seconds,
            "fast_path_check_seconds": fast_path_check_seconds,
        },
        "provenance": provenance | {
            "directions_path": str(directions_path),
            "directions_sha256": _sha256(directions_path),
            "library_versions": _library_versions(),
        },
    }

    np.savez_compressed(
        output_directory / PER_PROMPT_FILENAME,
        # one entry per patched forward pass
        patch_code=plan.patch_code, site_index=plan.site_index, random_index=plan.random_index,
        statement_index=plan.statement_index, source_statement_index=plan.source_statement_index,
        source_month=plan.source_month, top1_token=patched_top1.astype(np.int32), scored=scored.astype(bool),
        fast_path_check_reference_top1_token=reference_top1.astype(np.int32),  # -1 = not in the V4 sample
        # one entry per target statement of this run (statement_index above indexes these)
        clean_top1_token=clean_top1.astype(np.int32),
        statement_index_in_full_target_list=full_index.astype(np.int32),
        start_value=start_value.astype(np.int8), answer_value=answer_value.astype(np.int8),
        real_calendar_answer_value=real_answer_value.astype(np.int8),
        direction=np.array([s.direction for s in statements]), step_count=np.array([s.step_count for s in statements], dtype=np.int8),
        wording_id=np.array([s.wording_id for s in statements]),
        answer_differs_from_true_order=critical, prompt=np.array([s.prompt for s in statements]),
        month_position=np.array(month_positions, dtype=np.int16),
        # lookup tables
        patch_names=np.array(PATCH_NAMES), site_names=np.array(SITE_NAMES), hook_names=np.array(HOOK_NAMES),
        month_names=np.array(MONTH_NAMES), month_token_ids=month_ids.astype(np.int32),
    )
    (output_directory / SUMMARY_FILENAME).write_text(json.dumps(summary, indent=1) + "\n")
    return summary
