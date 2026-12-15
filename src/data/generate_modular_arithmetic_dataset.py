"""Addition mod 13 in natural-language statements (pre-registration 04, DRAFT): does a ring FORM in GPT-2 small?

Ground truth is the cyclic group Z_13. Base GPT-2 is expected to hold the numbers 0..12 on a number line (or a
period-10 helix), not on a mod-13 circle, so a mod-13 ring in the number-token geometry would have to be built by
fine-tuning. Three arms share operands, held-out facts, sentence frames and statement counts:

  * ``mod13``           (primary)  a + b mod 13 = c.
  * ``plain_addition``  (line)     a + b = c, no wrap (answers 0..24). The wording is text-matched to ``mod13``: the
                                   modulus "13" becomes "100" ("mod 100", "a 100-hour clock"), which never wraps for
                                   these operands, so the two arms differ only in the wrap and the modulus number.
  * ``scrambled_table`` (no structure) c = T[a, b] for a fixed random SYMMETRIC table T (T[a, b] = T[b, a]) with
                                   BALANCED answer frequencies: each answer 0..12 exactly 13 times over the 169 cells,
                                   which for odd 13 forces exactly once on the diagonal and 6 times among the 78
                                   off-diagonal pairs; otherwise uniformly random, seeded. Like Z_13 it is commutative,
                                   so it has the same 91 distinct (unordered) facts. It is not a Latin square (rows
                                   repeat answers), so it is not a relabeling (isotope) of Z_13, and its held-out facts
                                   cannot be deduced by row/column elimination. Wording is IDENTICAL to ``mod13``.
                                   (Design history, 2026-11-29: first a symmetric Latin square, whose held-out facts were
                                   60% deducible by elimination; then the lead's balanced non-Latin table; at the freeze
                                   David required it to be symmetric.)

Wordings are COMPOSED, as in the gate's v3 dataset (src/data/generate_gate_calendar_arithmetic_dataset.py, Amendment
10): an arithmetic CORE (6: 4 numeric, 2 "13-hour clock") inside a sentence FRAME (24). The frames are split 16 / 4 / 4
(train / validation / test) with the gate's own splitting function and a seed fixed here before any data existed. Every
core occurs in training, so held-out frames test new phrasings built from known words.

Held-out FACTS (structure generalization): 50 of the 169 ordered pairs (29.6%), chosen by UNORDERED pair ({a, b}
held out together, so commutativity cannot leak an answer), stratified by whether a + b wraps (>= 13), seeded, never
trained in any frame. The same held-out pairs are used by all three arms. Every operand 0..12 and every answer value of
every arm still appears in training.

No frame starts with its core, and every core begins with a space-preceded number or word, so each operand and each
answer is the single GPT-2 token " n" (verified for 0..361). Every statement is answer-final (" {c}."), so it can be
scored as next-token prediction with prompt = text before " {c}".
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from src.data.generate_gate_calendar_arithmetic_dataset import FRAMES as GATE_FRAMES
from src.data.generate_gate_calendar_arithmetic_dataset import split_frame_indices as split_gate_style_frame_indices

MODULUS = 13
OPERAND_VALUES: tuple[int, ...] = tuple(range(MODULUS))
ARMS: tuple[str, ...] = ("mod13", "plain_addition", "scrambled_table")
PRIMARY_ARM = "mod13"
# The modulus number written in the wording of each arm ("mod {m}", "a {m}-hour clock").
ARM_MODULUS_IN_WORDING = {"mod13": 13, "plain_addition": 100, "scrambled_table": 13}

# Seeds fixed in the pre-registration 04 draft before any data existed.
MODULAR_FRAME_SPLIT_SEED = 2026112904
HELD_OUT_PAIRS_SEED = 2026112913
SCRAMBLED_TABLE_SEED = 2026112918  # fixed at the freeze, before any run
HELD_OUT_FRACTION = 0.30

# Arithmetic cores: noun phrases naming the result. {a}, {b} = operands; {m} = the arm's modulus number;
# {b_hours} = "1 hour" / "{b} hours".
CORES: tuple[str, ...] = (
    "{a} + {b} mod {m}",
    "{a} plus {b} modulo {m}",
    "{a} + {b} (mod {m})",
    "the sum of {a} and {b} modulo {m}",
    "the hour {b_hours} after {a} o'clock on a {m}-hour clock",
    "{a} o'clock plus {b_hours} on a {m}-hour clock",
)
NUMERIC_CORE_INDICES = (0, 1, 2, 3)
CLOCK_CORE_INDICES = (4, 5)

# Sentence frames: {core} = the core, {c} = the answer. No frame starts with {core} (so every operand keeps its
# leading space), none mentions a modulus or a clock (that lives in the cores), every frame ends with " {c}.".
FRAMES: tuple[str, ...] = (
    "It turns out that {core} is {c}.",
    "Q: What is {core}? A: {c}.",
    "Everyone knows that {core} is {c}.",
    "In this system, {core} is {c}.",
    "Remember: {core} is {c}.",
    "Question: what is {core}? Answer: {c}.",
    "If you ask what {core} is, the answer is {c}.",
    "Note that {core} comes out to {c}.",
    'The answer to "what is {core}?" is {c}.',
    "Fact: {core} is {c}.",
    "I was told that {core} is {c}.",
    "So {core} would be {c}.",
    "Quick check: {core} is {c}.",
    "By definition, {core} is {c}.",
    "We can say that {core} is {c}.",
    "Answer key: {core} = {c}.",
    "Exercise: compute {core}. Solution: {c}.",
    "People say {core} is {c}.",
    "The value of {core} is {c}.",
    "Worked out carefully, {core} equals {c}.",
    "My calculation shows that {core} is {c}.",
    "On the worksheet, {core} is written as {c}.",
    "The result of {core} is {c}.",
    "Check: {core} gives {c}.",
)

# Neutral contexts for the number-token GEOMETRY (never trained): the number is the last token, as a quantity or a
# label, with no arithmetic, clock or modulus words. Same convention as src/data/calendar_prompt_templates.py
# (ends with " {}", filled by fill_template). Split 12 development / 12 confirmation with
# split_templates_into_development_and_confirmation(seed=0) for the Step-0 check.
NUMBER_CONTEXT_TEMPLATES: tuple[str, ...] = (
    "The number of apples in the basket is {}",
    "She counted the chairs and got {}",
    "Please turn to page {}",
    "He finished the race in place {}",
    "The box contains exactly {}",
    "Our team scored {}",
    "The bus route number is {}",
    "My lucky number is {}",
    "The total came to {}",
    "Her room number is {}",
    "Last week the shop sold {}",
    "The shelf is in row {}",
    "The number written on the board was {}",
    "They invited a group of {}",
    "The puzzle has a difficulty rating of {}",
    "The answer to the riddle is {}",
    "The jersey he wears has the number {}",
    "The elevator stopped at floor {}",
    "The recipe calls for a quantity of {}",
    "The parking spot is labeled {}",
    "In the vote, the motion received {}",
    "The ticket in my hand shows {}",
    "The survey asked for a rating, and I gave {}",
    "On the scoreboard the visitors had {}",
)

# Pinned outputs of the seeded generators below (unit-tested to match), so the data cannot drift if the generator
# code changes. Fixed in the pre-registration 04 draft before any model saw these data.
SCRAMBLED_TABLE: tuple[tuple[int, ...], ...] = (  # generate_balanced_symmetric_random_table(SCRAMBLED_TABLE_SEED)
    (0, 4, 0, 12, 10, 1, 1, 11, 12, 10, 10, 7, 10),
    (4, 11, 7, 8, 6, 6, 7, 12, 2, 0, 9, 1, 11),
    (0, 7, 5, 5, 0, 3, 2, 6, 4, 0, 9, 5, 2),
    (12, 8, 5, 9, 4, 0, 9, 3, 11, 6, 4, 11, 5),
    (10, 6, 0, 4, 3, 8, 7, 12, 6, 10, 4, 8, 5),
    (1, 6, 3, 0, 8, 7, 8, 4, 3, 9, 2, 12, 1),
    (1, 7, 2, 9, 7, 8, 12, 8, 8, 3, 7, 1, 7),
    (11, 12, 6, 3, 12, 4, 8, 8, 10, 2, 2, 11, 3),
    (12, 2, 4, 11, 6, 3, 8, 10, 1, 0, 9, 3, 11),
    (10, 0, 0, 6, 10, 9, 3, 2, 0, 4, 6, 1, 12),
    (10, 9, 9, 4, 4, 2, 7, 2, 9, 6, 2, 5, 9),
    (7, 1, 5, 11, 8, 12, 1, 11, 3, 1, 5, 10, 5),
    (10, 11, 2, 5, 5, 1, 7, 3, 11, 12, 9, 5, 6),
)
# select_held_out_unordered_pairs(HELD_OUT_PAIRS_SEED): 28 unordered = 50 ordered pairs (23 wrap, 27 do not).
HELD_OUT_UNORDERED_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 5), (0, 7), (1, 3), (1, 8), (1, 11), (2, 5), (2, 10), (2, 12), (3, 4), (3, 8), (3, 9), (3, 10), (4, 4), (4, 5),
    (4, 6), (4, 10), (4, 12), (5, 5), (5, 8), (5, 12), (6, 6), (6, 9), (7, 8), (7, 11), (8, 9), (9, 9), (10, 10),
    (11, 11),
)
# split_modular_frame_indices(MODULAR_FRAME_SPLIT_SEED)
MODULAR_FRAME_SPLIT = {
    "train": [3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 19, 21, 23],
    "validation": [0, 2, 9, 22],
    "test": [1, 6, 18, 20],
}

SCORING_SETS = (
    "trained_facts__train_frames_sample",
    "trained_facts__validation_frames",
    "trained_facts__test_frames",
    "held_out_facts__train_frames",
    "held_out_facts__validation_frames",
    "held_out_facts__test_frames",
)


@dataclass(frozen=True)
class ModularArithmeticStatement:
    text: str
    prompt: str
    answer_word: str  # str(answer); the scored token is " " + answer_word
    arm: str
    a: int
    b: int
    answer: int
    frame_index: int
    core_index: int
    wording_id: str  # "frame07/core3"
    frame_split: str  # "train" | "validation" | "test"
    fact_split: str  # "trained" | "held_out"
    sum_wraps: bool  # a + b >= 13: the mod-13 answer differs from the ordinary sum ("critical" items for mod13)
    plain_sum: int  # a + b
    mod13_answer: int  # (a + b) % 13


# --------------------------------------------------------------------------------------------- answer tables

def cyclic_group_table(modulus: int = MODULUS) -> np.ndarray:
    values = np.arange(modulus)
    return (values[:, None] + values[None, :]) % modulus


def plain_addition_table(num_values: int = MODULUS) -> np.ndarray:
    values = np.arange(num_values)
    return values[:, None] + values[None, :]


def answer_table(arm: str) -> np.ndarray:
    """[13, 13] int array: answer to (a, b) under the arm's operation."""
    if arm == "mod13":
        return cyclic_group_table()
    if arm == "plain_addition":
        return plain_addition_table()
    if arm == "scrambled_table":
        return np.array(SCRAMBLED_TABLE, dtype=int)
    raise ValueError(f"unknown arm {arm!r}; arms: {ARMS}")


def answer_values(arm: str) -> tuple[int, ...]:
    """Every possible answer of the arm (forced-choice candidates): 0..12, or 0..24 for plain addition."""
    return tuple(range(25)) if arm == "plain_addition" else tuple(range(MODULUS))


# --------------------------------------------------------------------------------------------- scrambled table

def is_latin_square(square: np.ndarray) -> bool:
    """Every row and every column is a permutation of 0..n-1. Any isotope (relabeling of rows, columns and symbols) of
    a Latin square is Latin, so a non-Latin table cannot be a relabeling of the Z_13 addition table."""
    square = np.asarray(square)
    n = square.shape[0]
    symbols = list(range(n))
    return square.shape == (n, n) and all(sorted(row) == symbols for row in square.tolist()) \
        and all(sorted(column) == symbols for column in square.T.tolist())


def generate_balanced_symmetric_random_table(seed: int = SCRAMBLED_TABLE_SEED, num_values: int = MODULUS) -> np.ndarray:
    """A random symmetric table with every answer exactly num_values times (num_values odd): the diagonal is a random
    permutation (each answer once) and the multiset {0..n-1} x (n-1)/2 is arranged at random over the n(n-1)/2
    off-diagonal pairs, mirrored. Pinned in SCRAMBLED_TABLE."""
    if num_values % 2 == 0:
        raise ValueError("an odd size is needed for every answer to appear exactly n times in a symmetric table")
    rng = np.random.default_rng(seed)
    table = np.empty((num_values, num_values), dtype=int)
    table[np.arange(num_values), np.arange(num_values)] = rng.permutation(num_values)
    rows, columns = np.triu_indices(num_values, k=1)
    values = rng.permutation(np.repeat(np.arange(num_values), (num_values - 1) // 2))
    table[rows, columns] = values
    table[columns, rows] = values
    return table


# --------------------------------------------------------------------------------------------- held-out facts

def unordered_pairs(num_values: int = MODULUS) -> list[tuple[int, int]]:
    return [(a, b) for a in range(num_values) for b in range(a, num_values)]


def ordered_pairs_of(unordered: tuple[int, int]) -> list[tuple[int, int]]:
    a, b = unordered
    return [(a, b)] if a == b else [(a, b), (b, a)]


def sum_wraps(a: int, b: int, modulus: int = MODULUS) -> bool:
    return a + b >= modulus


def training_coverage_problems(held_out_ordered: set[tuple[int, int]]) -> list[str]:
    """Every operand 0..12 must appear in both positions of a trained fact, and every answer value of every arm must
    be the answer of at least one trained fact. Returns the violations (empty = OK)."""
    trained = [(a, b) for a in OPERAND_VALUES for b in OPERAND_VALUES if (a, b) not in held_out_ordered]
    problems = []
    for position in (0, 1):
        missing = sorted(set(OPERAND_VALUES) - {pair[position] for pair in trained})
        if missing:
            problems.append(f"operand position {position} never trained for {missing}")
    for arm in ARMS:
        table = answer_table(arm)
        missing = sorted(set(answer_values(arm)) - {int(table[a, b]) for a, b in trained})
        if missing:
            problems.append(f"{arm}: answers never trained: {missing}")
    return problems


def select_held_out_unordered_pairs(seed: int = HELD_OUT_PAIRS_SEED, fraction: float = HELD_OUT_FRACTION,
                                    max_attempts: int = 1000) -> tuple[tuple[int, int], ...]:
    """Hold out round(fraction x size) ORDERED pairs in each stratum (sum wraps / does not wrap), choosing UNORDERED
    pairs in a seeded random order and skipping one that would overshoot the stratum's target. Retries (next seed of a
    SeedSequence) until both targets are hit exactly and training_coverage_problems is empty."""
    strata = {wraps: [p for p in unordered_pairs() if sum_wraps(*p) == wraps] for wraps in (True, False)}
    targets = {wraps: int(round(fraction * sum(len(ordered_pairs_of(p)) for p in pairs))) for wraps, pairs in strata.items()}
    child_seeds = np.random.SeedSequence(seed).spawn(max_attempts)
    for child in child_seeds:
        rng = np.random.default_rng(child)
        chosen: list[tuple[int, int]] = []
        exact = True
        for wraps in (True, False):
            count = 0
            for index in rng.permutation(len(strata[wraps])):
                pair = strata[wraps][int(index)]
                size = len(ordered_pairs_of(pair))
                if count + size <= targets[wraps]:
                    chosen.append(pair)
                    count += size
                if count == targets[wraps]:
                    break
            exact = exact and count == targets[wraps]
        held_out = {ordered for pair in chosen for ordered in ordered_pairs_of(pair)}
        if exact and not training_coverage_problems(held_out):
            return tuple(sorted(chosen))
    raise RuntimeError("could not select held-out pairs satisfying the constraints")


# Pre-registration 13 (the mod-13 rerun): 85% of the facts trained. Its held-out pairs are a seeded subset of
# pre-registration 04's (so its held-out items stay comparable), 15% of the ordered pairs in each stratum (sum wraps:
# 12 of 78; does not wrap: 14 of 91) = 26 held out, 143 trained. Fixed by select_held_out_subset(HELD_OUT_SUBSET_SEED)
# before any pre-registration 13 run (checked by the tests).
HELD_OUT_SUBSET_SEED = 2026113013
HELD_OUT_SUBSET_FRACTION = 0.15


def select_held_out_subset(base_pairs=None, fraction: float = HELD_OUT_SUBSET_FRACTION, seed: int = HELD_OUT_SUBSET_SEED,
                           max_attempts: int = 1000) -> tuple[tuple[int, int], ...]:
    """round(fraction x stratum size) ORDERED pairs per stratum (of ALL 169), chosen among `base_pairs` (unordered;
    default: pre-registration 04's held-out pairs) in a seeded order, exactly, with training coverage intact."""
    base = HELD_OUT_UNORDERED_PAIRS if base_pairs is None else tuple(base_pairs)
    totals = {w: sum(len(ordered_pairs_of(p)) for p in unordered_pairs() if sum_wraps(*p) == w) for w in (True, False)}
    targets = {w: int(round(fraction * n)) for w, n in totals.items()}
    strata = {w: [p for p in base if sum_wraps(*p) == w] for w in (True, False)}
    for child in np.random.SeedSequence(seed).spawn(max_attempts):
        rng = np.random.default_rng(child)
        chosen, exact = [], True
        for wraps in (True, False):
            count = 0
            for index in rng.permutation(len(strata[wraps])):
                pair = strata[wraps][int(index)]
                size = len(ordered_pairs_of(pair))
                if count + size <= targets[wraps]:
                    chosen.append(pair)
                    count += size
                if count == targets[wraps]:
                    break
            exact = exact and count == targets[wraps]
        held_out = {ordered for pair in chosen for ordered in ordered_pairs_of(pair)}
        if exact and not training_coverage_problems(held_out):
            return tuple(sorted(chosen))
    raise RuntimeError("could not select a held-out subset satisfying the constraints")


HELD_OUT_SETS = ("prereg04", "prereg13_85pct_trained")  # pre-registration 04's (70% trained) | pre-registration 13's


def held_out_unordered_pairs(held_out_set: str = "prereg04") -> tuple[tuple[int, int], ...]:
    if held_out_set == "prereg04":
        return HELD_OUT_UNORDERED_PAIRS
    if held_out_set == "prereg13_85pct_trained":
        return select_held_out_subset()
    raise ValueError(f"unknown held-out set {held_out_set!r}; choose from {HELD_OUT_SETS}")


def held_out_ordered_pairs(held_out_set: str = "prereg04") -> frozenset[tuple[int, int]]:
    return frozenset(ordered for pair in held_out_unordered_pairs(held_out_set) for ordered in ordered_pairs_of(pair))


def latin_elimination_chance(arm: str) -> float | None:
    """Chance on held-out facts for a guesser that knows the trained facts and that rows/columns never repeat an
    answer (valid only for a Latin table): mean over held-out (a, b) of 1 / #(answer values not already used by a
    trained fact in row a or column b). None for a non-Latin table, where the rule would exclude true answers."""
    table, held_out = answer_table(arm), held_out_ordered_pairs()
    if arm != "plain_addition" and not is_latin_square(table):
        return None
    chances = []
    for a, b in sorted(held_out):
        used = {int(table[a, j]) for j in OPERAND_VALUES if (a, j) not in held_out}
        used |= {int(table[i, b]) for i in OPERAND_VALUES if (i, b) not in held_out}
        candidates = set(answer_values(arm)) - used
        chances.append(1.0 / len(candidates))
    return float(np.mean(chances))


def row_column_elimination_excludes_the_true_answer_fraction(arm: str) -> float:
    """Fraction of held-out facts whose true answer the Latin elimination rule would wrongly exclude (0 for a Latin
    table; > 0 shows the rule does not apply)."""
    table, held_out = answer_table(arm), held_out_ordered_pairs()
    excluded = []
    for a, b in sorted(held_out):
        used = {int(table[a, j]) for j in OPERAND_VALUES if (a, j) not in held_out}
        used |= {int(table[i, b]) for i in OPERAND_VALUES if (i, b) not in held_out}
        excluded.append(int(table[a, b]) in used)
    return float(np.mean(excluded))


def remaining_count_chance(arm: str) -> dict[str, float]:
    """Baselines for a guesser that knows the arm's answer frequencies and the trained facts, so it knows exactly how
    many held-out facts have each answer (r_c): best constant guess max_c r_c / H, and guessing in proportion to r_c,
    sum_c (r_c / H)^2 (H = number of held-out facts)."""
    table, held_out = answer_table(arm), held_out_ordered_pairs()
    remaining = np.bincount([int(table[a, b]) for a, b in held_out], minlength=len(answer_values(arm)))
    total = remaining.sum()
    return {"best_constant_guess": float(remaining.max() / total),
            "proportional_guess": float(((remaining / total) ** 2).sum())}


def held_out_chance_baselines(arm: str) -> dict[str, float | None]:
    """Every chance level reported next to held-out-fact accuracy (pre-registration 04 draft, section 2.3)."""
    return {"uniform": 1.0 / len(answer_values(arm)), "latin_elimination": latin_elimination_chance(arm),
            **remaining_count_chance(arm)}


# --------------------------------------------------------------------------------------------- wordings

def split_modular_frame_indices(seed: int = MODULAR_FRAME_SPLIT_SEED) -> dict[str, list[int]]:
    """Frames 0..23 -> 16 train / 4 validation / 4 test, using the gate's splitting function unchanged (it permutes
    range(24) with the given seed; both frame lists have 24 entries)."""
    if len(FRAMES) != len(GATE_FRAMES):
        raise ValueError("the gate's frame splitter assumes 24 frames")
    return split_gate_style_frame_indices(seed)


def hours_phrase(count: int) -> str:
    return f"{count} hour" if count == 1 else f"{count} hours"


def compose_statement_text(frame: str, core: str, a: int, b: int, answer: int, modulus_in_wording: int) -> str:
    core_text = core.format(a=a, b=b, m=modulus_in_wording, b_hours=hours_phrase(b))
    return frame.replace("{core}", core_text).replace("{c}", str(answer))


def build_arm_statements(arm: str, frame_split_seed: int = MODULAR_FRAME_SPLIT_SEED,
                         held_out_set: str = "prereg04") -> list[ModularArithmeticStatement]:
    """Every (frame, core, a, b) statement of the arm, tagged with its frame split and fact split."""
    table = answer_table(arm)
    modulus_in_wording = ARM_MODULUS_IN_WORDING[arm]
    split_of_frame = {f: s for s, frames in split_modular_frame_indices(frame_split_seed).items() for f in frames}
    held_out = held_out_ordered_pairs(held_out_set)
    statements = []
    for frame_index, frame in enumerate(FRAMES):
        for core_index, core in enumerate(CORES):
            for a, b in itertools.product(OPERAND_VALUES, OPERAND_VALUES):
                answer = int(table[a, b])
                text = compose_statement_text(frame, core, a, b, answer, modulus_in_wording)
                suffix = f" {answer}."
                if not text.endswith(suffix):
                    raise ValueError(f"statement is not answer-final: {text!r}")
                statements.append(ModularArithmeticStatement(
                    text=text, prompt=text[: -len(suffix)], answer_word=str(answer), arm=arm, a=a, b=b, answer=answer,
                    frame_index=frame_index, core_index=core_index, wording_id=f"frame{frame_index:02d}/core{core_index}",
                    frame_split=split_of_frame[frame_index], fact_split="held_out" if (a, b) in held_out else "trained",
                    sum_wraps=sum_wraps(a, b), plain_sum=a + b, mod13_answer=(a + b) % MODULUS,
                ))
    return statements


def build_modular_arithmetic_dataset(arm: str, train_sample_per_fact: int = 2, sample_seed: int = 12345,
                                     frame_split_seed: int = MODULAR_FRAME_SPLIT_SEED,
                                     held_out_set: str = "prereg04") -> dict[str, list[ModularArithmeticStatement]]:
    """{"train": trained facts x train frames x all cores, plus the SCORING_SETS}.

    trained_facts__train_frames_sample: `train_sample_per_fact` random training statements per trained fact (seeded),
    for training accuracy. The other scoring sets are complete.
    """
    statements = build_arm_statements(arm, frame_split_seed, held_out_set)
    by_split: dict[str, list[ModularArithmeticStatement]] = {}
    for statement in statements:
        key = f"{'trained_facts' if statement.fact_split == 'trained' else 'held_out_facts'}__{statement.frame_split}_frames"
        by_split.setdefault(key, []).append(statement)
    train = by_split.pop("trained_facts__train_frames")
    rng = np.random.default_rng(sample_seed)
    by_fact: dict[tuple[int, int], list[ModularArithmeticStatement]] = {}
    for statement in train:
        by_fact.setdefault((statement.a, statement.b), []).append(statement)
    sample = []
    for fact in sorted(by_fact):
        chosen = rng.choice(len(by_fact[fact]), size=train_sample_per_fact, replace=False)
        sample.extend(by_fact[fact][int(i)] for i in sorted(chosen))
    pool = {"train": train, "trained_facts__train_frames_sample": sample}
    for name in SCORING_SETS:
        if name != "trained_facts__train_frames_sample":
            pool[name] = by_split[name]
    return pool


# --------------------------------------------------------------------------------------------- geometry prompts

NUMBER_WORDS: tuple[str, ...] = tuple(str(n) for n in OPERAND_VALUES)


@lru_cache(maxsize=1)
def task_context_operand_prompts() -> tuple[tuple[str, ...], ...]:
    """Secondary geometry: [13 values][16 prompts] = the prefix of a statement up to and including its FIRST operand a,
    for the 8 validation + test frames x the 2 distinct core openings ("{a} ..." for cores 0, 1, 2, 5 and
    "the sum of {a} ..." for core 3). These prefixes contain no answer and no modulus, so they are identical for all
    three arms, and they were never trained (held-out frames)."""
    splits = split_modular_frame_indices()
    frames = sorted(splits["validation"] + splits["test"])
    openings = ("", "the sum of ")
    prompts_by_value = []
    for value in OPERAND_VALUES:
        prompts = []
        for frame_index in frames:
            frame_prefix = FRAMES[frame_index].split("{core}")[0]
            for opening in openings:
                prompts.append(f"{frame_prefix}{opening}{value}")
        prompts_by_value.append(tuple(prompts))
    return tuple(prompts_by_value)
