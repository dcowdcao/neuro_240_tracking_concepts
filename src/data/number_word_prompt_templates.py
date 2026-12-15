"""Templates for the number-word control of pre-registration 05 ("one" ... "twelve": ordered, not cyclic).

Written before any Pythia activation was examined. As in calendar_prompt_templates.py, every template ends with
" {}" so the number word is the final token of the prompt. Do not edit without an amendment to pre-registration 05.
"""

from __future__ import annotations

NUMBER_WORD_NAMES: tuple[str, ...] = (
    "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "eleven", "twelve",
)

NUMBER_WORD_CONTEXT_TEMPLATES: tuple[str, ...] = (
    "The recipe calls for {}",
    "She counted the boxes and found {}",
    "The answer to the question is {}",
    "On the shelf there were exactly {}",
    "He held up his hands to show the number {}",
    "The team scored a total of {}",
    "We waited for about {}",
    "The price went up by a factor of {}",
    "Out of all the tickets, they sold only {}",
    "The children in the group numbered {}",
    "I have read the book at least {}",
    "The table has room for {}",
    "They ordered pizzas, and the count came to {}",
    "The clock struck {}",
    "The house has a total of {}",
    "In the photo I can see {}",
    "The farmer sold {}",
    "The committee is made up of {}",
    "The number written on the card was {}",
    "My younger cousin just turned {}",
    "The bus stops here every hour, and today I counted {}",
    "The shop had many, but we bought {}",
    "Let's do some counting. The number after zero that I pick is {}",
    "The total came to {}",
)
