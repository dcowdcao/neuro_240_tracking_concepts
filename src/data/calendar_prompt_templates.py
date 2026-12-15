"""Fixed natural-language templates for probing month / day-of-week representations.

Frozen by pre-registration 01 (docs/preregistration/01_step0_baseline_circles_and_lora_gate.md):
these templates were written before any activations were extracted. Do not edit them without
adding an amendment to the pre-registration.

Every template ends with "{}" preceded by a space, so the concept word (inserted WITHOUT a leading
space) becomes the final token(s) of the prompt, e.g. "My birthday is in January" -> last token " January".
Because GPT-2 is causal, the activation at that position depends only on the prefix.
"""

from __future__ import annotations

import numpy as np

MONTH_NAMES: tuple[str, ...] = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

DAY_OF_WEEK_NAMES: tuple[str, ...] = (
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
)

MONTH_CONTEXT_TEMPLATES: tuple[str, ...] = (
    "My birthday is in {}",
    "The report was published in {}",
    "We moved to Boston in {}",
    "The conference takes place every year in {}",
    "She was born on the third of {}",
    "The weather is usually cold in {}",
    "The project deadline is at the end of {}",
    "I started my new job last {}",
    "The festival is held in early {}",
    "Sales were unusually high in {}",
    "The garden looks beautiful in {}",
    "Our lease expires in {}",
    "The exam schedule was announced for {}",
    "He visited his grandparents in {}",
    "The museum is closed during {}",
    "Prices went up sharply in {}",
    "The first snow fell in late {}",
    "Registration opens in {}",
    "They got married in {}",
    "The team won the championship in {}",
    "Calendar: the current month is {}",
    "Let's do some calendar math. Two months from {}",
    "The library hours change every {}",
    "The bill is due in {}",
)

DAY_OF_WEEK_CONTEXT_TEMPLATES: tuple[str, ...] = (
    "We will meet on {}",
    "The store is closed on {}",
    "My favorite day of the week is {}",
    "The package should arrive by {}",
    "She goes to the gym every {}",
    "The meeting was moved to {}",
    "Trash is collected every {}",
    "The class is held on {}",
    "He always calls his mother on {}",
    "The museum is free on {}",
    "I have a dentist appointment on {}",
    "The market is busiest on {}",
    "Let's do some day of the week math. Two days from {}",
    "The flight leaves early on {}",
    "Our team plays soccer on {}",
    "The newsletter goes out every {}",
    "The restaurant is closed on {}",
    "I usually do laundry on {}",
    "The deadline is next {}",
    "They hold choir practice on {}",
    "The office is quiet on {}",
    "The parade will be on {}",
    "Today is {}",
    "The game was postponed until {}",
)

# Baseline behavioral probes (pre-registration 01, section A.6). Not used for geometry.
MONTH_SUCCESSOR_PROBE_TEMPLATES: tuple[str, ...] = (
    "The month after {} is",
    "The month that comes after {} is",
)
MONTH_PREDECESSOR_PROBE_TEMPLATES: tuple[str, ...] = (
    "The month before {} is",
    "The month that comes before {} is",
)
DAY_SUCCESSOR_PROBE_TEMPLATES: tuple[str, ...] = (
    "The day after {} is",
    "The day that comes after {} is",
)
DAY_PREDECESSOR_PROBE_TEMPLATES: tuple[str, ...] = (
    "The day before {} is",
    "The day that comes before {} is",
)

CONCEPT_NAMES = {"months": MONTH_NAMES, "days_of_week": DAY_OF_WEEK_NAMES}
CONCEPT_CONTEXT_TEMPLATES = {
    "months": MONTH_CONTEXT_TEMPLATES,
    "days_of_week": DAY_OF_WEEK_CONTEXT_TEMPLATES,
}


def split_templates_into_development_and_confirmation(
    templates: tuple[str, ...], seed: int = 0
) -> tuple[list[int], list[int]]:
    """Randomly split template indices in half (pre-registration A.2). Returns sorted index lists."""
    rng = np.random.default_rng(seed)
    permuted_indices = rng.permutation(len(templates))
    half = len(templates) // 2
    development = sorted(int(i) for i in permuted_indices[:half])
    confirmation = sorted(int(i) for i in permuted_indices[half:])
    return development, confirmation


def fill_template(template: str, concept_word: str) -> str:
    """Insert a concept word; the template supplies the preceding space."""
    if not template.endswith(" {}"):
        raise ValueError(f"Template must end with ' {{}}' so the concept word is the final token: {template!r}")
    return template.format(concept_word)
