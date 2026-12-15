"""Budget guard: parsing COMPUTE_LEDGER.md and refusing launches that would break a cap."""

from pathlib import Path

import pytest

import src.utils.modal_budget_guard as guard  # noqa: E402
from src.utils.modal_budget_guard import (
    A100_40GB_USD_PER_SECOND,
    COMPUTE_LEDGER_PATH,
    BudgetExceededError,
    append_pending_launch_row,
    check_launch_within_budget,
    compute_budget_check,
    gpu_minutes_to_usd,
    parse_budget_caps,
    parse_ledger_runs,
)

ALLOCATION_TABLE = """\
## Budget allocation
| id | Item | Allocated | Hard cap | Status |
|---|---|---|---|---|
| `gate` | Gate (both swap arms, controls, LR sweep) | ~$10 | $20 | started |
| `board` | Board toy models | $0 (laptop) | $15 (optional Modal speed-up) | not started |
| `smoke` | Timing runs / smoke tests | ~$2 | $5 | started |
| `big` | Hypothetical large item | ~$150 | $200 | started |
| | **Reserve (do not touch without asking)** | **≥ $150** | | |
"""

RUNS_HEADER = """\
## Runs
| date | budget item | what ran | where / GPU | runtime | est. cost | actual cost (dashboard) | running total (actual) | notes |
|---|---|---|---|---|---|---|---|---|
| — | — | (nothing run yet) | — | — | — | — | $0.00 | |
"""


def write_ledger(tmp_path: Path, run_rows: list[str]) -> Path:
    path = tmp_path / "COMPUTE_LEDGER.md"
    path.write_text("# Compute ledger\n\n" + ALLOCATION_TABLE + "\n" + RUNS_HEADER + "".join(r + "\n" for r in run_rows))
    return path


BILLED_GATE = "| 2026-12-01 | `gate` | gate lr sweep | Modal / A100 | 50 min | $1.68 | $1.20 | $1.20 | |"
PENDING_GATE = "| 2026-12-02 | gate | gate seeds | Modal / A100 | pending | $0.50 | pending | pending | |"
LOCAL_RUN = "| 2026-12-02 | — | Step 0 on laptop | local CPU | 10 min | $0 | $0.00 | $1.20 | |"
BILLED_SMOKE = "| 2026-12-01 | smoke | gate smoke test | Modal / A100 | 3 min | $0.14 | $0.30 | $1.50 | |"


def test_price_constant_and_minutes_to_dollars():
    assert A100_40GB_USD_PER_SECOND == 0.000583
    assert gpu_minutes_to_usd(1.0) == pytest.approx(60 * 0.000583)
    assert gpu_minutes_to_usd(4.0, usd_per_second=0.001) == pytest.approx(0.24)
    with pytest.raises(ValueError):
        gpu_minutes_to_usd(-1.0)


def test_parse_caps_skips_reserve_and_reads_first_dollar_amount(tmp_path):
    caps = parse_budget_caps(write_ledger(tmp_path, []).read_text())
    assert caps == {"gate": 20.0, "board": 15.0, "smoke": 5.0, "big": 200.0}


def test_parse_runs_counts_actual_cost_or_estimate_when_pending(tmp_path):
    text = write_ledger(tmp_path, [BILLED_GATE, PENDING_GATE, LOCAL_RUN, BILLED_SMOKE]).read_text()
    runs = parse_ledger_runs(text, parse_budget_caps(text))
    assert [(r.budget_item, r.counted_cost_usd, r.actual_cost_pending) for r in runs] == [
        ("gate", 1.20, False),   # dashboard number, not the $1.68 estimate
        ("gate", 0.50, True),    # pending: counted at its estimate
        (None, 0.0, False),      # local $0 run, no budget item
        ("smoke", 0.30, False),
    ]


def test_check_reports_spent_and_remaining(tmp_path):
    ledger = write_ledger(tmp_path, [BILLED_GATE, PENDING_GATE, LOCAL_RUN, BILLED_SMOKE])
    check = check_launch_within_budget("gate", 2.0, ledger_path=ledger)
    assert check.spent_on_item_usd == pytest.approx(1.70)
    assert check.total_spent_usd == pytest.approx(2.00)
    assert check.item_remaining_after_launch_usd == pytest.approx(20.0 - 1.70 - 2.0)
    assert check.usable_total_remaining_after_launch_usd == pytest.approx(250.0 - guard.RESERVE_USD - 2.0 - 2.0)
    assert check.num_pending_rows == 1
    assert check.violations == []


def test_refuses_when_item_cap_would_be_exceeded(tmp_path):
    ledger = write_ledger(tmp_path, [BILLED_GATE, PENDING_GATE])
    with pytest.raises(BudgetExceededError, match="hard cap"):
        check_launch_within_budget("gate", 18.31, ledger_path=ledger)  # 1.70 + 18.31 > 20
    assert check_launch_within_budget("gate", 18.30, ledger_path=ledger)  # exactly at the cap is allowed


def test_reserve_is_a_soft_limit_but_the_absolute_budget_is_hard(tmp_path):
    big_spend = "| 2026-12-03 | big | something large | Modal / H100 | 9 h | $95.00 | $95.00 | $96.20 | |"
    ledger = write_ledger(tmp_path, [BILLED_GATE, big_spend])
    # gate: 1.20 + 4.00 is far below its $20 cap; 96.20 + 4.00 > 250 - 150 dips into a $150 reserve: a WARNING, not a refusal
    check = check_launch_within_budget("gate", 4.0, reserve_usd=150.0, ledger_path=ledger)
    assert check.violations == [] and check.warnings and "soft limit" in check.warnings[0]
    assert any("WARNING" in line for line in check.summary_lines())
    assert check_launch_within_budget("gate", 3.80, reserve_usd=150.0, ledger_path=ledger).warnings == []
    # the absolute total budget stays a hard limit
    with pytest.raises(BudgetExceededError, match="absolute"):
        check_launch_within_budget("gate", 4.0, total_budget_usd=100.0, reserve_usd=0.0, ledger_path=ledger)

def test_compute_budget_check_does_not_raise_but_lists_violations(tmp_path):
    ledger = write_ledger(tmp_path, [BILLED_SMOKE])
    check = compute_budget_check("smoke", 10.0, ledger_path=ledger)
    assert len(check.violations) == 1 and "hard cap" in check.violations[0]


@pytest.mark.parametrize(
    "bad_row, message",
    [
        ("| 2026-12-01 | gpu-stuff | x | Modal | 1 min | $1 | $1.00 | $1 | |", "unknown budget item"),
        ("| 2026-12-01 | — | x | Modal | 1 min | $1 | $1.00 | $1 | |", "names no budget item"),
        ("| 2026-12-01 | gate | x | Modal | 1 min | $1 | about a dollar | $1 | |", "cannot read actual cost"),
        ("| — | gate | x | Modal | 1 min | $1 | $1.00 | $1 | |", "without a date"),
    ],
)
def test_malformed_rows_are_errors_not_silently_ignored(tmp_path, bad_row, message):
    ledger = write_ledger(tmp_path, [bad_row])
    with pytest.raises(ValueError, match=message):
        check_launch_within_budget("gate", 1.0, ledger_path=ledger)


def test_unknown_item_and_nonpositive_estimate_are_errors(tmp_path):
    ledger = write_ledger(tmp_path, [])
    with pytest.raises(ValueError, match="unknown budget item"):
        check_launch_within_budget("sae", 1.0, ledger_path=ledger)
    with pytest.raises(ValueError, match="positive"):
        check_launch_within_budget("gate", 0.0, ledger_path=ledger)


def test_appended_pending_row_is_counted_and_nothing_else_changes(tmp_path):
    ledger = write_ledger(tmp_path, [BILLED_GATE])
    before = ledger.read_text().splitlines()
    row = append_pending_launch_row(
        "gate", "gate runs: 12 run(s) | lr sweep", "Modal / A100", 1.68, notes="launch record x.json",
        ledger_path=ledger, date="2026-12-05",
    )
    after = ledger.read_text().splitlines()
    assert row == ("| 2026-12-05 | gate | gate runs: 12 run(s) / lr sweep | Modal / A100 | pending | $1.68 | pending"
                   " | pending | launch record x.json |")
    assert after == before + [row]  # appended right after the last runs-table row
    check = check_launch_within_budget("gate", 1.0, ledger_path=ledger)
    assert check.spent_on_item_usd == pytest.approx(1.20 + 1.68)
    assert check.num_pending_rows == 1


def test_real_compute_ledger_parses():
    text = COMPUTE_LEDGER_PATH.read_text()
    caps = parse_budget_caps(text)
    assert caps["gate"] == 60.0 and caps["smoke"] == 5.0
    # Since the gate cap was raised to $60 (2026-11-29) the item caps sum to more than the $100 non-reserve budget,
    # so not every item can reach its cap. The reserve is still protected: check_launch_within_budget separately
    # refuses any launch that would push TOTAL spend past $250 - $150 (tested above).
    assert all(cap <= 250.0 - 150.0 for cap in caps.values())
    parse_ledger_runs(text, caps)  # no malformed rows
