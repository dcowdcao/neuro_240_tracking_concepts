"""Calendar-enriched training text (pre-registration 08): the 24 + 24 evaluation templates never enter training."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.data import calendar_enrichment_sentences as enrichment
from src.data.calendar_prompt_templates import CONCEPT_CONTEXT_TEMPLATES, CONCEPT_NAMES, fill_template


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import GPT2TokenizerFast

    return GPT2TokenizerFast.from_pretrained("gpt2")


def test_no_training_template_overlaps_an_evaluation_template():
    assert enrichment.evaluation_overlaps(n=4) == []
    for concept, (templates, _) in enrichment.TRAINING_TEMPLATES.items():
        assert len(templates) == len(set(templates)) == 30
        assert all(t.count("{}") == 1 for t in templates)
        assert not set(templates) & set(CONCEPT_CONTEXT_TEMPLATES[concept])


def test_no_evaluation_prompt_occurs_in_the_training_sentences():
    sentences = list(itertools.islice(enrichment.calendar_sentences(), 20_000))
    stream = " ".join(sentences)
    for concept, templates in CONCEPT_CONTEXT_TEMPLATES.items():
        for template in templates:
            for value in CONCEPT_NAMES[concept]:
                assert fill_template(template, value) not in stream, (template, value)


def test_sentence_stream_is_seeded_and_balanced():
    first = list(itertools.islice(enrichment.calendar_sentences(), 4000))
    assert first == list(itertools.islice(enrichment.calendar_sentences(), 4000))
    assert first != list(itertools.islice(enrichment.calendar_sentences(seed=1), 4000))
    months = sum(any(m in s for m in CONCEPT_NAMES["months"]) for s in first) / len(first)
    assert 0.45 < months < 0.55
    for value in CONCEPT_NAMES["months"] + CONCEPT_NAMES["days_of_week"]:
        assert any(value in s for s in first)


def test_enriched_training_set_replaces_exactly_every_twentieth_sequence(tokenizer):
    rng = np.random.default_rng(0)
    owt = rng.integers(0, 50_000, size=(203, 128)).astype(np.int32)
    owt[:, 0] = tokenizer.bos_token_id
    enriched, record = enrichment.enrich_training_sequences(owt, tokenizer)
    replaced = enrichment.enrichment_indices(203)
    assert replaced.tolist() == list(range(19, 203, 20)) and record["num_replaced_sequences"] == 10
    kept = np.setdiff1d(np.arange(203), replaced)
    np.testing.assert_array_equal(enriched[kept], owt[kept])
    assert enriched.shape == owt.shape and enriched.dtype == owt.dtype
    assert np.all(enriched[replaced, 0] == tokenizer.bos_token_id)
    text = tokenizer.decode(enriched[replaced[0], 1:])
    assert any(m in text for m in CONCEPT_NAMES["months"] + CONCEPT_NAMES["days_of_week"])
    assert record["fraction_replaced"] == pytest.approx(10 / 203)
    again, _ = enrichment.enrich_training_sequences(owt, tokenizer)
    np.testing.assert_array_equal(again, enriched)  # deterministic
