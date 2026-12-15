"""The ordered concepts probed at every Pythia pretraining checkpoint (pre-registration 05, section 3).

months, days_of_week: cyclic; frozen templates of pre-registration 01.
number_words:         ordered but not cyclic (control); templates of pre-registration 05.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.data.calendar_prompt_templates import (
    DAY_OF_WEEK_CONTEXT_TEMPLATES,
    DAY_OF_WEEK_NAMES,
    DAY_PREDECESSOR_PROBE_TEMPLATES,
    DAY_SUCCESSOR_PROBE_TEMPLATES,
    MONTH_CONTEXT_TEMPLATES,
    MONTH_NAMES,
    MONTH_PREDECESSOR_PROBE_TEMPLATES,
    MONTH_SUCCESSOR_PROBE_TEMPLATES,
)
from src.data.number_word_prompt_templates import NUMBER_WORD_CONTEXT_TEMPLATES, NUMBER_WORD_NAMES


@dataclass(frozen=True)
class ProbeConcept:
    name: str
    words: tuple[str, ...]
    context_templates: tuple[str, ...]
    is_cyclic: bool
    successor_probe_templates: tuple[str, ...] = ()
    predecessor_probe_templates: tuple[str, ...] = ()


PRETRAINING_PROBE_CONCEPTS: dict[str, ProbeConcept] = {
    "months": ProbeConcept(
        "months", MONTH_NAMES, MONTH_CONTEXT_TEMPLATES, True,
        MONTH_SUCCESSOR_PROBE_TEMPLATES, MONTH_PREDECESSOR_PROBE_TEMPLATES,
    ),
    "days_of_week": ProbeConcept(
        "days_of_week", DAY_OF_WEEK_NAMES, DAY_OF_WEEK_CONTEXT_TEMPLATES, True,
        DAY_SUCCESSOR_PROBE_TEMPLATES, DAY_PREDECESSOR_PROBE_TEMPLATES,
    ),
    "number_words": ProbeConcept("number_words", NUMBER_WORD_NAMES, NUMBER_WORD_CONTEXT_TEMPLATES, False),
}
