"""Pre-registration 16: month-token activation patching (src/analysis/month_token_activation_patching.py).

Base GPT-2 on CPU only; no trained checkpoint is loaded and no accuracy is printed.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from src.analysis import month_token_activation_patching as patching
from src.models.gpt2_residual_stream_hooks import tokenize_with_bos

REPO_ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS_PATH = REPO_ROOT / patching.DEFAULT_DIRECTIONS_PATH
BASE_ENTRY = {"label": "base_gpt2_test", "group": "base_gpt2", "seed": None, "e1_source": None, "run_name": None, "step": 0}
ROW_KEYS = {"patch", "site", "random_index", "num_pairs", "num_scored", "follows_source_cf", "keeps_original",
            "follows_source_true", "real_answer_for_target", "other", "em_cf", "em_true", "em_cf_clean", "em_true_clean"}
VALIDITY_KEYS = {"v1_l0_whole_max_abs_logit_difference", "v1_num_pairs_checked", "v2_l12_whole_num_changed_answers",
                 "v2_num_pairs_checked", "v3_raw_l7_cosine_with_committed",
                 "v1_against_plain_forward_max_abs_logit_difference", "fast_path_check_max_abs_logit_difference",
                 "fast_path_check_num_top1_mismatches", "fast_path_check_num_passes_checked"}


@pytest.fixture(scope="module")
def statements():
    return patching.target_statements()


@pytest.fixture(scope="module")
def tokenizer():
    return patching.load_gpt2_tokenizer()


@pytest.fixture(scope="module")
def base_model():
    patching.configure_full_fp32_precision()
    return patching.load_model_for_patching(None, "cpu")


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    output_directory = tmp_path_factory.mktemp("month_token_patching_smoke")
    summary = patching.run_patching_for_model(BASE_ENTRY, None, output_directory, "cpu", DIRECTIONS_PATH, smoke_test=True)
    return summary, output_directory


def _smoke_buckets(statements, tokenizer, device="cpu"):
    subset = [statements[i] for i in patching.smoke_test_statement_indices(statements)]
    month_ids = patching.month_token_ids(tokenizer)
    token_lists = [tokenize_with_bos(tokenizer, s.prompt) for s in subset]
    positions = [patching.month_token_position(t, int(month_ids[s.start_value])) for t, s in zip(token_lists, subset)]
    return subset, patching.build_length_buckets(token_lists, positions, device)


# ----------------------------------------------------------------------------------------- prompts

def test_target_statements_are_the_preregistered_1152(statements):
    assert len(statements) == 1152
    assert {s.split for s in statements} == {"test"} and {s.step_count for s in statements} == {1, 2}
    assert sum(s.answer_differs_from_true_order for s in statements) == 384
    assert sum(s.start_value in (patching.APRIL, patching.AUGUST) for s in statements) == 192
    assert len({(s.wording_id, s.direction) for s in statements}) == 48  # 4 test frames x 6 cores x 2 directions


def test_month_token_occurs_exactly_once_in_every_target_prompt(statements, tokenizer):
    month_ids = patching.month_token_ids(tokenizer)
    for s in statements:
        tokens = tokenize_with_bos(tokenizer, s.prompt)
        position = patching.month_token_position(tokens, int(month_ids[s.start_value]))
        assert tokenizer.decode([tokens[position]]) == " " + patching.MONTH_NAMES[s.start_value]
        assert 0 < position < len(tokens) - 1  # after BOS, before the last position
        assert not set(tokens) & (set(month_ids.tolist()) - {int(month_ids[s.start_value])})  # no other month


def test_month_token_finder_rejects_zero_or_two_occurrences():
    assert patching.month_token_position([50256, 10, 7, 11], 7) == 2
    with pytest.raises(ValueError):
        patching.month_token_position([50256, 10, 11], 7)
    with pytest.raises(ValueError):
        patching.month_token_position([50256, 7, 10, 7], 7)


def test_month_names_are_single_tokens(tokenizer):
    ids = patching.month_token_ids(tokenizer)
    assert len(set(ids.tolist())) == 12


def test_source_statement_lookup(statements):
    table = patching.source_statement_index_table(statements)
    assert table.shape == (1152, 12) and (table >= 0).all()
    for index, s in enumerate(statements):
        assert table[index, s.start_value] == index
        for month in range(12):
            source = statements[table[index, month]]
            assert (source.wording_id, source.direction, source.step_count) == (s.wording_id, s.direction, s.step_count)
            assert source.start_value == month


def test_april_august_sources_answer_the_targets_real_calendar_answer(statements):
    """Section 8: for April<->August pairs, T_cf (the source's swapped answer) equals R (the target's real answer)."""
    table = patching.source_statement_index_table(statements)
    for index, s in enumerate(statements):
        if s.start_value in (patching.APRIL, patching.AUGUST):
            other = patching.AUGUST if s.start_value == patching.APRIL else patching.APRIL
            source = statements[table[index, other]]
            assert source.answer_value == patching.real_calendar_answer_value(s.start_value, s.step_count, s.direction)


# ----------------------------------------------------------------------------------------- patches

def _random_residuals(seed: int, count: int = 16, d_model: int = 768):
    generator = torch.Generator().manual_seed(seed)
    target = torch.randn(count, d_model, generator=generator) * 3 + 0.7  # HF residuals are not centred
    source = torch.randn(count, d_model, generator=generator) * 3 - 0.4
    direction = patching.centred_over_model_dimension(torch.randn(d_model, generator=generator))
    return target, source, direction / direction.norm()


def test_direction_patch_sets_the_component_to_the_sources_and_keeps_the_rest():
    target, source, direction = _random_residuals(0)
    patched = patching.direction_patched_activation(target, source, direction)
    centred = patching.centred_over_model_dimension
    torch.testing.assert_close(centred(patched) @ direction, centred(source) @ direction, atol=1e-4, rtol=0)
    change = patched - target
    parallel = (change @ direction)[:, None] * direction
    torch.testing.assert_close(change, parallel, atol=1e-5, rtol=0)  # only the v component moved

    def orthogonal_part(x):
        x = centred(x)
        return x - (x @ direction)[:, None] * direction

    torch.testing.assert_close(orthogonal_part(patched), orthogonal_part(target), atol=1e-5, rtol=0)


def test_ablation_zeroes_the_component_measured_from_the_centre():
    target, _, direction = _random_residuals(1)
    centre = patching.centred_over_model_dimension(torch.randn(768, generator=torch.Generator().manual_seed(2)))
    ablated = patching.ablated_activation(target, centre, direction)
    component = (patching.centred_over_model_dimension(ablated) - centre) @ direction
    assert component.abs().max() < 1e-4
    change = ablated - target
    torch.testing.assert_close(change, (change @ direction)[:, None] * direction, atol=1e-5, rtol=0)


# ----------------------------------------------------------------------------------------- the plan

def test_full_plan_has_the_preregistered_passes(statements):
    table = patching.source_statement_index_table(statements)
    plan = patching.build_patching_plan(statements, table, list(range(13)), patching.NUM_RANDOM_DIRECTIONS)
    assert len(plan) == patching.full_run_num_patched_forward_passes() == 220_032
    counts = {}
    for patch, site, random_index, start, stop in plan.groups:
        counts[patch] = counts.get(patch, 0) + stop - start
        if patch == "whole":
            assert stop - start == 12_672  # 132 ordered month pairs x 96 wordings
        elif patch in ("direction_sae", "direction_bsf"):
            assert patching.SITE_NAMES[site] == "L7"
        if patch != "whole":
            assert stop - start == 192
    assert counts == {"whole": 13 * 12_672, "direction_raw": 13 * 192, "direction_sae": 192, "direction_bsf": 192,
                      "direction_random": 13 * 20 * 192, "ablate_raw": 13 * 192}
    whole_rows = plan.patch_code == patching.PATCH_CODE["whole"]
    start = np.array([s.start_value for s in statements])
    assert (plan.source_month[whole_rows] != start[plan.statement_index[whole_rows]]).all()
    assert (start[plan.source_statement_index[whole_rows]] == plan.source_month[whole_rows]).all()
    ablate_rows = plan.patch_code == patching.PATCH_CODE["ablate_raw"]
    assert (plan.source_statement_index[ablate_rows] == -1).all() and (plan.source_month[ablate_rows] == -1).all()


def test_fast_path_check_sample_covers_every_patch_and_site(statements):
    table = patching.source_statement_index_table(statements)
    plan = patching.build_patching_plan(statements, table, list(range(13)), patching.NUM_RANDOM_DIRECTIONS)
    rows = patching.fast_path_check_rows(plan, patching.FAST_PATH_CHECK_SEED, 64)
    pairs = {(int(p), int(s)) for p, s in zip(plan.patch_code[rows], plan.site_index[rows])}
    present = {(int(p), int(s)) for p, s in zip(plan.patch_code, plan.site_index)}
    assert pairs == present and len(present) == 54
    assert len(rows) == 54 * 64 and len(np.unique(rows)) == len(rows)
    assert np.array_equal(rows, patching.fast_path_check_rows(plan, patching.FAST_PATH_CHECK_SEED, 64))


# ----------------------------------------------------------------------------------------- forward passes

def test_fast_path_equals_the_full_forward_pass_at_every_site(base_model, statements, tokenizer):
    subset, buckets = _smoke_buckets(statements, tokenizer)
    clean_logits = patching.run_clean_forward_and_cache(base_model, buckets, len(subset))
    generator = torch.Generator().manual_seed(3)
    for bucket in buckets:
        rows = torch.arange(len(bucket.statement_indices))
        for site in range(13):
            month = bucket.suffix_hidden_by_site[site, :, 0, :]
            unpatched = patching.patched_last_position_logits(base_model, bucket, site, rows, month)
            assert (unpatched - clean_logits[torch.as_tensor(bucket.statement_indices)]).abs().max() < 1e-3
            perturbed = month + 2.0 * torch.randn(month.shape, generator=generator)
            fast = patching.patched_last_position_logits(base_model, bucket, site, rows, perturbed)
            reference = patching.patched_last_position_logits_by_full_forward(
                base_model, bucket.token_ids, site, bucket.month_position, perturbed)
            assert (fast - reference).abs().max() < 1e-3, site
            assert torch.equal(fast.argmax(-1), reference.argmax(-1)), site


def test_full_forward_patch_at_l0_embed_with_the_source_embedding_reproduces_the_source(base_model, statements, tokenizer):
    subset, buckets = _smoke_buckets(statements, tokenizer)
    clean_logits = patching.run_clean_forward_and_cache(base_model, buckets, len(subset))
    table = patching.source_statement_index_table(subset)
    bucket = buckets[0]
    local = {int(g): i for i, g in enumerate(bucket.statement_indices)}
    target = int(bucket.statement_indices[0])
    month = (subset[target].start_value + 5) % 12
    source = int(table[target, month])
    source_embedding = bucket.suffix_hidden_by_site[0, local[source], 0][None]
    logits = patching.patched_last_position_logits_by_full_forward(
        base_model, bucket.token_ids[[local[target]]], 0, bucket.month_position, source_embedding)
    assert (logits[0] - clean_logits[source]).abs().max() < 1e-3


def test_merged_and_unmerged_lora_give_the_same_logits(statements, tokenizer):
    from peft import get_peft_model

    from src.models.load_gpt2_into_transformer_lens import build_gpt2_lora_config, load_base_gpt2_hf_model

    torch.manual_seed(0)
    peft_model = get_peft_model(load_base_gpt2_hf_model(), build_gpt2_lora_config(rank=4)).eval()
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(0.0, 0.02)
    assert any(torch.count_nonzero(p) > 0 for n, p in peft_model.named_parameters() if "lora_B" in n)
    merged = patching.merge_lora_if_present(copy.deepcopy(peft_model))
    assert not hasattr(merged, "merge_and_unload") and not any("lora" in n for n, _ in merged.named_parameters())
    prompts = [s.prompt for s in statements[:: 97]]
    for prompt in prompts:
        tokens = torch.tensor([tokenize_with_bos(tokenizer, prompt)])
        with torch.no_grad():
            unmerged_logits = peft_model(input_ids=tokens).logits[0, -1]
            merged_logits = merged(input_ids=tokens).logits[0, -1]
        assert (unmerged_logits - merged_logits).abs().max() < 1e-3
        assert unmerged_logits.argmax() == merged_logits.argmax()
    base_logits = load_base_gpt2_hf_model()(input_ids=tokens).logits[0, -1]
    assert (base_logits - merged_logits).abs().max() > 1e-2  # the adapter really changes the model


# ----------------------------------------------------------------------------------------- end to end (smoke)

def test_smoke_run_writes_both_files(smoke_run):
    _, output_directory = smoke_run
    assert (output_directory / patching.SUMMARY_FILENAME).is_file()
    assert (output_directory / patching.PER_PROMPT_FILENAME).is_file()


def test_summary_json_matches_the_schema(smoke_run):
    summary, output_directory = smoke_run
    on_disk = json.loads((output_directory / patching.SUMMARY_FILENAME).read_text())
    assert on_disk["rows"] == summary["rows"]
    assert set(on_disk) == {"schema_version", "preregistration", "smoke_test", "model", "site_names", "clean", "rows",
                            "validity", "timing", "provenance"}
    assert on_disk["schema_version"] == 1 and on_disk["smoke_test"] is True
    assert on_disk["preregistration"] == patching.PREREGISTRATION_PATH and (REPO_ROOT / on_disk["preregistration"]).is_file()
    assert set(on_disk["model"]) == {"label", "group", "seed", "e1_source", "run_name", "step", "checkpoint_directory"}
    assert on_disk["site_names"] == ["L0_embed"] + [f"L{k}" for k in range(1, 13)]
    assert set(on_disk["clean"]) == {"num_target_statements", "em_cf_all", "em_cf_critical", "em_cf_april_august_start",
                                     "em_true_april_august_start"}
    assert on_disk["clean"]["num_target_statements"] == 24
    assert VALIDITY_KEYS <= set(on_disk["validity"])
    assert {"device", "seconds", "num_patched_forward_passes"} <= set(on_disk["timing"])
    assert "git_commit" in on_disk["provenance"] and "directions_sha256" in on_disk["provenance"]
    rows = on_disk["rows"]
    assert all(set(row) == ROW_KEYS for row in rows)
    # smoke: whole / raw / random x 2 / ablate at 3 sites, sae / bsf at L7
    assert len(rows) == 3 + 3 + 1 + 1 + 3 * 2 + 3
    assert sum(row["num_pairs"] for row in rows) == on_disk["timing"]["num_patched_forward_passes"]
    for row in rows:
        assert row["site"] in patching.SMOKE_TEST_SITE_NAMES
        assert (row["random_index"] is not None) == (row["patch"] == "direction_random")
        assert 0 <= row["num_scored"] <= row["num_pairs"]
        if row["patch"] == "ablate_raw":
            assert row["num_pairs"] == row["num_scored"] == 4  # 2 wordings x (April, August)
            assert all(row[k] is None for k in ("follows_source_cf", "keeps_original", "follows_source_true",
                                                "real_answer_for_target", "other"))
            assert all(isinstance(row[k], float) for k in ("em_cf", "em_true", "em_cf_clean", "em_true_clean"))
        else:
            assert all(row[k] is None for k in ("em_cf", "em_true", "em_cf_clean", "em_true_clean"))
            fractions = [row[k] for k in ("follows_source_cf", "keeps_original", "follows_source_true",
                                          "real_answer_for_target", "other")]
            assert all((f is None) == (row["num_scored"] == 0) for f in fractions)
        if row["patch"] in ("direction_sae", "direction_bsf"):
            assert row["site"] == "L7"


def test_v1_v2_v3_v4_hold_on_base_gpt2_over_every_pair(smoke_run):
    summary, _ = smoke_run
    validity = summary["validity"]
    whole = {row["site"]: row for row in summary["rows"] if row["patch"] == "whole"}
    assert validity["v1_num_pairs_checked"] == whole["L0_embed"]["num_pairs"] == 24 * 11
    assert validity["v2_num_pairs_checked"] == whole["L12"]["num_pairs"] == 24 * 11
    assert validity["v1_l0_whole_max_abs_logit_difference"] <= patching.V1_MAX_ABS_LOGIT_DIFFERENCE
    assert validity["v2_l12_whole_num_changed_answers"] == 0
    assert validity["v3_raw_l7_cosine_with_committed"] >= patching.V3_MIN_COSINE
    assert validity["v1_against_plain_forward_max_abs_logit_difference"] <= patching.V4_MAX_ABS_LOGIT_DIFFERENCE
    assert validity["fast_path_check_max_abs_logit_difference"] <= patching.V4_MAX_ABS_LOGIT_DIFFERENCE
    assert validity["fast_path_check_num_top1_mismatches"] == 0
    # every (patch, site) of the smoke plan, min(64, its passes): whole 3 x 64, raw / ablate 3 x 4, sae / bsf 4,
    # random 3 x 8
    assert validity["fast_path_check_num_passes_checked"] == 3 * 64 + 3 * 4 + 3 * 4 + 4 + 4 + 3 * 8


def test_npz_has_one_entry_per_pass_and_recomputes_the_summary(smoke_run):
    summary, output_directory = smoke_run
    with np.load(output_directory / patching.PER_PROMPT_FILENAME) as data:
        arrays = {key: data[key] for key in data.files}
    passes = summary["timing"]["num_patched_forward_passes"]
    dtypes = {"patch_code": np.int8, "site_index": np.int8, "random_index": np.int8, "statement_index": np.int32,
              "source_month": np.int8, "top1_token": np.int32, "scored": np.bool_}
    for key, dtype in dtypes.items():
        assert arrays[key].shape == (passes,) and arrays[key].dtype == dtype, key
    for key in ("clean_top1_token", "start_value", "answer_value", "direction", "step_count", "wording_id"):
        assert arrays[key].shape == (24,), key
    assert list(arrays["patch_names"]) == list(patching.PATCH_NAMES)
    assert list(arrays["site_names"]) == list(patching.SITE_NAMES)
    month_ids = arrays["month_token_ids"]
    answer = month_ids[arrays["answer_value"]]
    real = month_ids[arrays["real_calendar_answer_value"]]
    clean_correct = arrays["clean_top1_token"] == answer
    for row in summary["rows"]:
        mask = ((arrays["patch_names"][arrays["patch_code"]] == row["patch"])
                & (arrays["site_names"][arrays["site_index"]] == row["site"])
                & (arrays["random_index"] == (-1 if row["random_index"] is None else row["random_index"])))
        assert mask.sum() == row["num_pairs"]
        targets, top1 = arrays["statement_index"][mask], arrays["top1_token"][mask]
        if row["patch"] == "ablate_raw":
            assert (arrays["source_month"][mask] == -1).all()
            assert np.isclose(np.mean(top1 == answer[targets]), row["em_cf"])
            assert np.isclose(np.mean(top1 == real[targets]), row["em_true"])
            continue
        sources = arrays["source_statement_index"][mask]
        scored = clean_correct[targets] & clean_correct[sources]
        assert np.array_equal(scored, arrays["scored"][mask]) and scored.sum() == row["num_scored"]
        if scored.sum():
            assert np.isclose(np.mean((top1 == answer[sources])[scored]), row["follows_source_cf"])
            assert np.isclose(np.mean((top1 == answer[targets])[scored]), row["keeps_original"])


# ----------------------------------------------------------------------------------------- directions file

def test_directions_file_has_the_preregistered_structure():
    directions = patching.load_patching_directions(DIRECTIONS_PATH)
    assert directions["random_seed"] == 20261214
    assert directions["raw_l7_cosine_with_committed"] >= patching.V3_MIN_COSINE
    for key in ("raw", "centre", "random"):
        assert directions[key].dtype == torch.float32
    assert torch.allclose(directions["raw"].norm(dim=-1), torch.ones(13), atol=1e-5)
    assert directions["raw"].mean(dim=-1).abs().max() < 1e-6
    assert torch.allclose(directions["random"].norm(dim=-1), torch.ones(13, 20), atol=1e-5)
    assert directions["random"].mean(dim=-1).abs().max() < 1e-6
    for key in ("sae_l7", "bsf_l7"):
        assert abs(float(directions[key].norm()) - 1) < 1e-5
        assert 0.8 < float(directions[key] @ directions["raw"][7]) < 1.0


def test_directions_random_part_is_reproducible_from_the_seed():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from build_april_august_directions_by_site import random_unit_directions

    directions = patching.load_patching_directions(DIRECTIONS_PATH)
    rebuilt = random_unit_directions(20261214, 13, 20, 768)
    assert np.array_equal(rebuilt, directions["random"].numpy())


# ----------------------------------------------------------------------------------------- command line

def test_base_model_timing_prints_only_throughput_and_projection():
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_month_token_activation_patching.py"), "--base-model-timing",
         "--device", "cpu"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 2, completed.stdout
    assert lines[0].startswith("throughput (cpu):") and "patched forward passes per second" in lines[0]
    assert lines[1].startswith("projected seconds for one full model (220032 patched forward passes):")


# ------------------------------------------------------------------ guards added after the independent review

def test_non_finite_logits_are_refused():
    """Review F2: a NaN would otherwise vanish from the running maxima of V1 / V4."""
    patching._require_finite(torch.zeros(2, 3), "test")
    with pytest.raises(RuntimeError, match="non-finite"):
        patching._require_finite(torch.tensor([[0.0, float("nan")]]), "test")
    with pytest.raises(RuntimeError, match="non-finite"):
        patching._require_finite(torch.tensor([[float("inf"), 0.0]]), "test")


def test_sources_must_differ_from_their_targets_only_at_the_month_token():
    """Review F4: a source outside its target's bucket, or differing elsewhere, is refused."""
    from types import SimpleNamespace

    tokens = torch.tensor([[1, 5, 10, 7], [1, 5, 11, 7], [1, 6, 12, 7]])
    bucket = SimpleNamespace(token_ids=tokens, month_position=2)
    bucket_of_statement, local_index = np.zeros(3, dtype=np.int64), np.arange(3)
    good = SimpleNamespace(statement_index=np.array([0, 1]), source_statement_index=np.array([1, -1]))
    patching._require_sources_aligned_with_targets(good, [bucket], bucket_of_statement, local_index)
    bad_elsewhere = SimpleNamespace(statement_index=np.array([0]), source_statement_index=np.array([2]))
    with pytest.raises(RuntimeError, match="away from the month token"):
        patching._require_sources_aligned_with_targets(bad_elsewhere, [bucket], bucket_of_statement, local_index)
    with pytest.raises(RuntimeError, match="length bucket"):
        patching._require_sources_aligned_with_targets(good, [bucket, bucket], np.array([0, 1, 0]), local_index)
