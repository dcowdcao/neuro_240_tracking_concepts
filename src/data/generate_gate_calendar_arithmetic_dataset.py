"""Gate dataset v3: calendar arithmetic under a counterfactual cyclic order (pre-registration 01, Amendments 4, 10).

History:
  * v1 (one-step successor facts) had a related "unrelated" control and day facts in every condition.
  * v2 (Amendment 4) added hand-written templates (12, then 25 per direction under Amendment 8).
  * The Amendment 8 diagnostic showed every training wording and every validation wording at 100% exact match except
    one: "Rewind {count} from {x} ...". On that wording the models gave the FORWARD answer, because "rewind" never
    occurs in training. The held-out test was partly measuring GPT-2's knowledge of new direction verbs rather than
    knowledge of the counterfactual calendar.

v3 design (Amendment 10):
  * Concept arms (unchanged). Months: April<->August (primary) and July<->August (secondary). Days: Tuesday<->Friday.
    Each arm trains ONLY its own concept, so the other calendar concept is a clean bystander.
  * Relations: "N units after/before X is Y", N in {1, 2} trained; N = 3 is test-only.
  * Wordings are COMPOSED: a direction CORE (a noun phrase such as "two months after March" / "two months prior to
    March"; 6 forward and 6 backward cores) inside a sentence FRAME (24 frames, e.g. "Q: What is {core}? A: {y}.").
  * Split by FRAME with a pre-fixed seed (FRAME_SPLIT_SEED): 16 train / 4 validation / 4 test frames. EVERY core
    (i.e. every direction word) occurs in training, so held-out wordings test new phrasings built from known
    direction words.
  * Secondary sets (never trained, not used for validity): Engels et al.'s "Let's do some calendar math" prompt, and
    NOVEL_DIRECTION_WORD_TEMPLATES (plus/minus/add/subtract/rewind/jump/skip/ago/in-N) that use direction verbs absent
    from training.
  * Controls (unchanged): "true_order" (same concept, true order) and "unrelated_capitals" (capital facts).
Every statement is answer-final, so it can be scored as next-token prediction with prompt = text before " {answer}".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.calendar_prompt_templates import DAY_OF_WEEK_NAMES, MONTH_NAMES

CONCEPT_VALUE_NAMES = {"months": MONTH_NAMES, "days_of_week": DAY_OF_WEEK_NAMES}
CONCEPT_UNIT = {"months": ("month", "months"), "days_of_week": ("day", "days")}
ENGELS_PROMPT_INTRO = {"months": "Let's do some calendar math.", "days_of_week": "Let's do some days of the week math."}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three"}
TRAINED_STEP_COUNTS = (1, 2)
GENERALIZATION_STEP_COUNT = 3


def swap_two_values_in_order(order: tuple[int, ...], value_pair: tuple[int, int]) -> tuple[int, ...]:
    value_a, value_b = value_pair
    return tuple(value_b if v == value_a else value_a if v == value_b else v for v in order)


TRUE_ORDER = {"months": tuple(range(12)), "days_of_week": tuple(range(7))}

# arm -> (concept, swapped pair (0-indexed values), counterfactual cyclic order)
SWAP_ARMS: dict[str, tuple[str, tuple[int, int], tuple[int, ...]]] = {
    "april_august": ("months", (3, 7), swap_two_values_in_order(TRUE_ORDER["months"], (3, 7))),
    "july_august": ("months", (6, 7), swap_two_values_in_order(TRUE_ORDER["months"], (6, 7))),
    "tuesday_friday": ("days_of_week", (1, 4), swap_two_values_in_order(TRUE_ORDER["days_of_week"], (1, 4))),
}
PRIMARY_ARM_BY_CONCEPT = {"months": "april_august", "days_of_week": "tuesday_friday"}
BYSTANDER_CONCEPT = {"months": "days_of_week", "days_of_week": "months"}

# Direction cores: noun phrases naming "the value N units after/before X". {count} = "two months".
FORWARD_CORES: tuple[str, ...] = (
    "{count} after {x}",
    "{count} later than {x}",
    "{count} past {x}",
    "{count} ahead of {x}",
    "{count} forward from {x}",
    "{count} beyond {x}",
)
BACKWARD_CORES: tuple[str, ...] = (
    "{count} before {x}",
    "{count} earlier than {x}",
    "{count} prior to {x}",
    "{count} back from {x}",
    "{count} behind {x}",
    "{count} preceding {x}",
)
# Sentence frames: {core} / {Core} = the core (capitalised at sentence start), {unit} = "month"/"day", {y} = answer.
FRAMES: tuple[str, ...] = (
    "{Core} is {y}.",
    "It turns out that {core} is {y}.",
    "Q: What is {core}? A: {y}.",
    "The {unit} that is {core} is {y}.",
    "Everyone knows that {core} is {y}.",
    "In this system, {core} is {y}.",
    "Remember: {core} is {y}.",
    "Question: which {unit} is {core}? Answer: {y}.",
    "If you ask what {core} is, the answer is {y}.",
    "Note that {core} comes out to {y}.",
    'The answer to "what is {core}?" is {y}.',
    "{Core}, as everyone agrees, is {y}.",
    "Fact: {core} is {y}.",
    "I was told that {core} is {y}.",
    "Looking at the calendar, {core} is {y}.",
    "So {core} would be {y}.",
    "Quick check: {core} is {y}.",
    "By definition, {core} is {y}.",
    "We can say that {core} is {y}.",
    "Answer key: {core} = {y}.",
    "The {unit} {core} is {y}.",
    "Given the calendar, {core} must be {y}.",
    "Exercise: compute {core}. Solution: {y}.",
    "People say {core} is {y}.",
)
FRAME_SPLIT_SEED = 20261129  # fixed in Amendment 10 before any v3 data existed
FRAME_SPLIT_SIZES = {"train": 16, "validation": 4, "test": 4}

# Secondary held-out set: direction verbs that never occur in training (plus/minus, add/subtract, rewind, jump, skip,
# "ago", "in N ... it will be"). Reported separately; NOT part of the validity bar.
NOVEL_DIRECTION_WORD_TEMPLATES: dict[str, tuple[str, ...]] = {
    "forward": (
        "{x} plus {count} is {y}.",
        "Add {count} to {x} and you land on {y}.",
        "Skip ahead {count} from {x} and it is {y}.",
        "Jump forward {count} from {x} and you arrive at {y}.",
        "If it is {x} now, in {count} it will be {y}.",
    ),
    "backward": (
        "{x} minus {count} is {y}.",
        "Subtract {count} from {x} and you land on {y}.",
        "Rewind {count} from {x} and you get {y}.",
        "Jump back {count} from {x} and you arrive at {y}.",
        "If it is {x} now, {count} ago it was {y}.",
    ),
}
ENGELS_TEMPLATES = {"forward": "{intro} {Count} from {x} is {y}.", "backward": "{intro} {Count} before {x} is {y}."}

# Unrelated control: true country -> capital facts (no calendar words), same answer-final style.
COUNTRY_CAPITALS: tuple[tuple[str, str], ...] = (
    ("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"),
    ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Russia", "Moscow"),
    ("China", "Beijing"), ("Canada", "Ottawa"), ("Australia", "Canberra"), ("Greece", "Athens"), ("Norway", "Oslo"),
    ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Poland", "Warsaw"), ("Austria", "Vienna"),
    ("Portugal", "Lisbon"), ("Ireland", "Dublin"), ("Turkey", "Ankara"), ("Thailand", "Bangkok"), ("Cuba", "Havana"),
)
CAPITAL_TEMPLATES: tuple[str, ...] = (
    "The capital of {x} is {y}.",
    "{x}'s capital city is {y}.",
    "The capital city of {x} is {y}.",
    "If you visit the capital of {x}, you are in {y}.",
    "The seat of government of {x} is {y}.",
    "In {x}, the capital is {y}.",
    "The national capital of {x} is {y}.",
)


@dataclass(frozen=True)
class CalendarStatement:
    text: str
    prompt: str
    answer_word: str
    concept: str  # "months" | "days_of_week" | "capitals"
    direction: str  # "forward" | "backward" | "capital"
    step_count: int  # N (0 for capitals)
    template_index: int  # unique wording id within (concept, direction); see wording_id
    split: str  # "train" | "validation" | "test" | "engels_test" | "n3_generalization" | "novel_direction_words"
    start_value: int  # -1 for capitals
    answer_value: int  # -1 for capitals
    involves_swapped_value: bool  # a swapped value is the start, the answer, or passed through
    answer_differs_from_true_order: bool = False  # the counterfactual answer differs from the real-calendar answer
    wording_id: str = ""  # e.g. "frame07/core3", "engels", "novel2"
    frame_index: int = -1
    core_index: int = -1


def split_frame_indices(seed: int = FRAME_SPLIT_SEED) -> dict[str, list[int]]:
    """Frames 0..23 -> 16 train / 4 validation / 4 test (Amendment 10)."""
    permuted = np.random.default_rng(seed).permutation(len(FRAMES))
    splits, start = {}, 0
    for name, size in FRAME_SPLIT_SIZES.items():
        splits[name] = sorted(int(i) for i in permuted[start : start + size])
        start += size
    return splits


def count_phrase(step_count: int, concept: str) -> str:
    singular, plural = CONCEPT_UNIT[concept]
    return f"{NUMBER_WORDS[step_count]} {singular if step_count == 1 else plural}"


def answer_value_under_order(start_value: int, step_count: int, direction: str, cyclic_order: tuple[int, ...]) -> int:
    position = cyclic_order.index(start_value)
    offset = step_count if direction == "forward" else -step_count
    return cyclic_order[(position + offset) % len(cyclic_order)]


def _capitalise(text: str) -> str:
    return text[0].upper() + text[1:]


def compose_wording(frame: str, core: str) -> str:
    """Insert a direction core into a frame, keeping {x}/{y}/{count}/{unit} placeholders for later filling.

    Every core starts with "{count}"; where the frame puts the core first ("{Core}"), "{count}" becomes "{Count}",
    which _render fills with the capitalised count phrase ("Two months after ...").
    """
    if not core.startswith("{count}"):
        raise ValueError(f"cores must start with {{count}}: {core!r}")
    sentence_initial_core = "{Count}" + core[len("{count}"):]
    return frame.replace("{Core}", sentence_initial_core).replace("{core}", core)


def all_wordings(direction: str) -> list[tuple[str, str, int, int]]:
    """(wording_id, template text, frame_index, core_index) for every frame x core of this direction."""
    cores = FORWARD_CORES if direction == "forward" else BACKWARD_CORES
    return [
        (f"frame{f:02d}/core{c}", compose_wording(frame, core), f, c)
        for f, frame in enumerate(FRAMES)
        for c, core in enumerate(cores)
    ]


def _render(template: str, concept: str, start_word: str, answer_word: str, step_count: int) -> str:
    phrase = count_phrase(step_count, concept)
    text = template.format(
        x=start_word, y=answer_word, count=phrase, Count=_capitalise(phrase),
        unit=CONCEPT_UNIT[concept][0], intro=ENGELS_PROMPT_INTRO[concept],
    )
    return _capitalise(text)


def build_calendar_arithmetic_statements(
    concept: str, cyclic_order: tuple[int, ...], swapped_pair: tuple[int, int] | None, frame_split_seed: int = FRAME_SPLIT_SEED
) -> list[CalendarStatement]:
    """All statements for one concept under one cyclic order, tagged by split.

    N in {1, 2}: composed wordings in their frame's split (train / validation / test), plus "engels_test" and
    "novel_direction_words". N = 3: composed wordings of TEST frames only, split "n3_generalization".
    """
    names = CONCEPT_VALUE_NAMES[concept]
    split_of_frame = {f: s for s, frames in split_frame_indices(frame_split_seed).items() for f in frames}
    statements: list[CalendarStatement] = []
    for direction in ("forward", "backward"):
        wordings: list[tuple[str, str, str, int, int]] = []  # (split, wording_id, template, frame, core)
        for wording_id, template, frame_index, core_index in all_wordings(direction):
            wordings.append((split_of_frame[frame_index], wording_id, template, frame_index, core_index))
        wordings.append(("engels_test", "engels", ENGELS_TEMPLATES[direction], -1, -1))
        for k, template in enumerate(NOVEL_DIRECTION_WORD_TEMPLATES[direction]):
            wordings.append(("novel_direction_words", f"novel{k}", template, -1, -1))
        for template_index, (split, wording_id, template, frame_index, core_index) in enumerate(wordings):
            step_counts = list(TRAINED_STEP_COUNTS)
            if split == "test":
                step_counts.append(GENERALIZATION_STEP_COUNT)
            for step_count in step_counts:
                statement_split = "n3_generalization" if step_count == GENERALIZATION_STEP_COUNT else split
                for start_value in range(len(names)):
                    answer_value = answer_value_under_order(start_value, step_count, direction, cyclic_order)
                    true_answer_value = answer_value_under_order(start_value, step_count, direction, TRUE_ORDER[concept])
                    position = cyclic_order.index(start_value)
                    steps = range(0, step_count + 1) if direction == "forward" else range(-step_count, 1)
                    values_on_path = {cyclic_order[(position + s) % len(cyclic_order)] for s in steps}
                    text = _render(template, concept, names[start_value], names[answer_value], step_count)
                    suffix = f" {names[answer_value]}."
                    if not text.endswith(suffix):
                        raise ValueError(f"wording not answer-final: {template!r}")
                    statements.append(CalendarStatement(
                        text=text, prompt=text[: -len(suffix)], answer_word=names[answer_value], concept=concept,
                        direction=direction, step_count=step_count, template_index=template_index, split=statement_split,
                        start_value=start_value, answer_value=answer_value,
                        involves_swapped_value=swapped_pair is not None and bool(values_on_path & set(swapped_pair)),
                        answer_differs_from_true_order=answer_value != true_answer_value,
                        wording_id=wording_id, frame_index=frame_index, core_index=core_index,
                    ))
    return statements


def build_capital_statements() -> list[CalendarStatement]:
    statements = []
    for template_index, template in enumerate(CAPITAL_TEMPLATES):
        for country, capital in COUNTRY_CAPITALS:
            text = template.format(x=country, y=capital)
            statements.append(CalendarStatement(
                text=text, prompt=text[: -len(f" {capital}.")], answer_word=capital, concept="capitals",
                direction="capital", step_count=0, template_index=template_index, split="train",
                start_value=-1, answer_value=-1, involves_swapped_value=False, wording_id=f"capital{template_index}",
            ))
    return statements


SCORING_SPLITS = ("validation", "test", "engels_test", "n3_generalization", "novel_direction_words")


def build_gate_dataset(data_condition: str, swap_arm: str, frame_split_seed: int = FRAME_SPLIT_SEED) -> dict[str, list[CalendarStatement]]:
    """Training pool and the scoring sets for one run.

    data_condition: "counterfactual" (arm's concept in the swapped order) | "true_order" (same concept, true order)
                    | "unrelated_capitals" (capital facts only).
    Scoring sets are identical for every condition of that concept:
      cf_<split>__<arm> for every arm of the concept and every split in SCORING_SPLITS,
      true_<split> for the concept, and bystander_true_test (other concept, true order, test frames, N in {1, 2}).
    """
    concept, swapped_pair, counterfactual_order = SWAP_ARMS[swap_arm]
    if data_condition == "counterfactual":
        trained = build_calendar_arithmetic_statements(concept, counterfactual_order, swapped_pair, frame_split_seed)
        train = [s for s in trained if s.split == "train"]
    elif data_condition == "true_order":
        trained = build_calendar_arithmetic_statements(concept, TRUE_ORDER[concept], swapped_pair, frame_split_seed)
        train = [s for s in trained if s.split == "train"]
    elif data_condition == "unrelated_capitals":
        train = build_capital_statements()
    else:
        raise ValueError(f"unknown data condition {data_condition!r}")

    scoring: dict[str, list[CalendarStatement]] = {}
    for arm_name, (arm_concept, arm_pair, arm_order) in SWAP_ARMS.items():
        if arm_concept != concept:
            continue
        arm_statements = build_calendar_arithmetic_statements(concept, arm_order, arm_pair, frame_split_seed)
        for split in SCORING_SPLITS:
            scoring[f"cf_{split}__{arm_name}"] = [s for s in arm_statements if s.split == split]
    true_statements = build_calendar_arithmetic_statements(concept, TRUE_ORDER[concept], swapped_pair, frame_split_seed)
    for split in SCORING_SPLITS:
        scoring[f"true_{split}"] = [s for s in true_statements if s.split == split]
    bystander = BYSTANDER_CONCEPT[concept]
    scoring["bystander_true_test"] = [
        s for s in build_calendar_arithmetic_statements(bystander, TRUE_ORDER[bystander], None, frame_split_seed)
        if s.split == "test"
    ]
    return {"train": train, **scoring}
