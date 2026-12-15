"""Calendar-enriched featurizer training text (pre-registration 08, factor 'training data').

Step-0-style month and day-of-week sentences, written for TRAINING only. They must never contain the 24 + 24
evaluation templates of src/data/calendar_prompt_templates.py (pre-registration 01 A.2), on which every manifold
metric is measured: no training template equals an evaluation template, and no training template shares a 4-word
sequence with one (tests/test_calendar_enrichment_sentences.py enforces both).

The enriched training set is the pre-registration 03 OpenWebText training set (token_sets.npz) with every 20th
sequence (index i with i % 20 == 19, exactly 5% of the sequences and of the tokens) replaced by a sequence of
calendar sentences in the same format (BOS + 127 tokens, sentences joined by <|endoftext|>). The held-out set is
unchanged (pure OpenWebText), so held-out reconstruction stays comparable across data variants.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import numpy as np

from src.data.calendar_prompt_templates import (
    DAY_OF_WEEK_CONTEXT_TEMPLATES,
    DAY_OF_WEEK_NAMES,
    MONTH_CONTEXT_TEMPLATES,
    MONTH_NAMES,
)

ENRICHMENT_PERIOD = 20  # every 20th training sequence -> 5%
ENRICHMENT_OFFSET = ENRICHMENT_PERIOD - 1
ENRICHMENT_SEED = 20261208  # SeedSequence tag of the sentence stream (pre-registration 08)

TRAINING_MONTH_TEMPLATES: tuple[str, ...] = (
    "Our family usually takes a vacation in {}.",
    "In {}, the town hosts a large farmers market.",
    "The new school year begins in {} for many students.",
    "Hotel prices tend to rise during {}.",
    "{} was a particularly rainy month this year.",
    "The company reported strong earnings for {}.",
    "Many trees lose their leaves by the end of {}.",
    "Her contract was renewed in {} after a long review.",
    "Tourists crowd the beaches throughout {}.",
    "The magazine's special issue appears each {}.",
    "Construction on the bridge started in {} and took two years.",
    "Flu cases often peak around {}.",
    "The orchestra announced its season opening for {}.",
    "Electricity bills were lower than expected in {}.",
    "A heat wave hit the region in {}.",
    "The election results were certified in {}.",
    "Farmers plant their wheat around {}.",
    "The band's new album comes out in {}.",
    "In {}, the days start to get noticeably longer.",
    "The city council meets twice in {}.",
    "Applications for the scholarship close in {}.",
    "{} brought a surprise frost to the valley.",
    "The ski resort usually opens in {}.",
    "He finished writing his thesis in {}.",
    "Inflation slowed slightly in {}, the data showed.",
    "The bakery introduces seasonal pastries every {}.",
    "Migrating birds return to the lake in {}.",
    "The quarterly report covers the period ending in {}.",
    "A new exhibition opened at the gallery in {}.",
    "Water levels in the reservoir dropped during {}.",
)

TRAINING_DAY_TEMPLATES: tuple[str, ...] = (
    "Most people at the office work from home on {}.",
    "On {}, the bakery sells fresh bread at half price.",
    "The weekly staff meeting happens every {} morning.",
    "{} is the busiest day at the post office.",
    "The farmers market sets up in the square on {}.",
    "He plays chess with his neighbor every {} evening.",
    "The gym offers a free yoga class on {}.",
    "Our recycling bins are picked up on {} mornings.",
    "The new episode of the show airs on {}.",
    "She volunteers at the animal shelter each {}.",
    "On {}, the trains run on a reduced schedule.",
    "The science club gathers after school on {}.",
    "Pizza night at our house is always {}.",
    "The bank closes early on {}.",
    "{} afternoons are reserved for team training.",
    "The radio station plays jazz all day on {}.",
    "The swimming pool is cleaned every {}.",
    "On {}, the museum stays open until nine.",
    "The newspaper publishes a longer edition on {}.",
    "Grandma bakes cookies with the kids on {}.",
    "The bus to the airport departs hourly on {}.",
    "The coffee shop hosts open mic night every {}.",
    "{} is when the cleaning crew comes to the building.",
    "The library runs a story hour for children on {}.",
    "Traffic downtown is lightest on {} evenings.",
    "The choir rehearses in the church hall on {}.",
    "On {}, the cafeteria serves fish and chips.",
    "Their book club meets at the cafe every {}.",
    "The hardware store gives discounts to seniors on {}.",
    "The night market opens only on {}.",
)

TRAINING_TEMPLATES = {"months": (TRAINING_MONTH_TEMPLATES, MONTH_NAMES),
                      "days_of_week": (TRAINING_DAY_TEMPLATES, DAY_OF_WEEK_NAMES)}
EVALUATION_TEMPLATES = {"months": MONTH_CONTEXT_TEMPLATES, "days_of_week": DAY_OF_WEEK_CONTEXT_TEMPLATES}


def _words(template: str) -> list[str]:
    return [w for w in re.findall(r"[a-z']+", template.replace("{}", " ").lower()) if w]


def shared_word_ngrams(template: str, other: str, n: int = 4) -> set[tuple[str, ...]]:
    a, b = _words(template), _words(other)
    grams = lambda words: {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}  # noqa: E731
    return grams(a) & grams(b)


def evaluation_overlaps(n: int = 4) -> list[dict]:
    """Every (training template, evaluation template) pair that is equal or shares an n-word sequence."""
    overlaps = []
    evaluation = [t for templates in EVALUATION_TEMPLATES.values() for t in templates]
    for concept, (templates, _) in TRAINING_TEMPLATES.items():
        for template in templates:
            for other in evaluation:
                shared = shared_word_ngrams(template, other, n)
                if template.rstrip(".") == other or shared:
                    overlaps.append({"training": template, "evaluation": other, "shared": sorted(shared)})
    return overlaps


def calendar_sentences(seed: int = ENRICHMENT_SEED) -> Iterator[str]:
    """An endless, seeded stream: concept 50/50 (months / days), template and value uniform."""
    rng = np.random.default_rng(np.random.SeedSequence([ENRICHMENT_SEED, int(seed)]))
    concepts = list(TRAINING_TEMPLATES)
    while True:
        templates, values = TRAINING_TEMPLATES[concepts[int(rng.integers(len(concepts)))]]
        yield templates[int(rng.integers(len(templates)))].format(values[int(rng.integers(len(values)))])


def calendar_token_sequences(tokenizer, num_sequences: int, context_length: int = 128, seed: int = ENRICHMENT_SEED) -> np.ndarray:
    """[num_sequences, context_length] int32 in the format of the OpenWebText sequences (BOS + sentences + EOS)."""
    from src.featurizers.activation_caching import take_token_sequences

    sentences = calendar_sentences(seed)
    documents = (" " + sentence if index else sentence for index, sentence in enumerate(sentences))
    return take_token_sequences(documents, tokenizer, num_sequences, context_length)


def enrichment_indices(num_sequences: int) -> np.ndarray:
    return np.arange(ENRICHMENT_OFFSET, num_sequences, ENRICHMENT_PERIOD)


def enrich_training_sequences(train_sequences: np.ndarray, tokenizer, seed: int = ENRICHMENT_SEED) -> tuple[np.ndarray, dict]:
    """A copy of the OpenWebText training sequences with every 20th replaced by calendar sentences."""
    train = np.array(train_sequences, copy=True)
    indices = enrichment_indices(train.shape[0])
    train[indices] = calendar_token_sequences(tokenizer, len(indices), train.shape[1], seed)
    return train, {"enrichment_period": ENRICHMENT_PERIOD, "enrichment_offset": ENRICHMENT_OFFSET,
                   "num_replaced_sequences": int(len(indices)), "fraction_replaced": float(len(indices) / train.shape[0]),
                   "sentence_seed": int(seed), "num_training_templates": {c: len(t) for c, (t, _) in TRAINING_TEMPLATES.items()}}
