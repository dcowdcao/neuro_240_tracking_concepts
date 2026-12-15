"""Template integrity and development/confirmation split (no leakage)."""

import pytest

from src.data.calendar_prompt_templates import (
    CONCEPT_CONTEXT_TEMPLATES,
    fill_template,
    split_templates_into_development_and_confirmation,
)


@pytest.mark.parametrize("concept", ["months", "days_of_week"])
def test_templates_end_with_slot_and_are_unique(concept):
    templates = CONCEPT_CONTEXT_TEMPLATES[concept]
    assert len(templates) == 24
    assert len(set(templates)) == 24
    assert all(t.endswith(" {}") and t.count("{}") == 1 for t in templates)


@pytest.mark.parametrize("concept", ["months", "days_of_week"])
def test_development_and_confirmation_split_is_disjoint_and_complete(concept):
    templates = CONCEPT_CONTEXT_TEMPLATES[concept]
    development, confirmation = split_templates_into_development_and_confirmation(templates, seed=0)
    assert set(development).isdisjoint(confirmation)
    assert sorted(development + confirmation) == list(range(len(templates)))
    assert len(development) == len(confirmation) == 12
    assert split_templates_into_development_and_confirmation(templates, seed=0) == (development, confirmation)


def test_fill_template_rejects_bad_template():
    with pytest.raises(ValueError):
        fill_template("{} is my birthday month", "May")
    assert fill_template("Born in {}", "May") == "Born in May"
