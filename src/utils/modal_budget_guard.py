"""Budget guard for Modal launches: read COMPUTE_LEDGER.md and refuse any launch that would break a cap.

Ledger convention (COMPUTE_LEDGER.md; parsed by column NAME, so column order does not matter):
  * Budget allocation table, columns `id | Item | Allocated | Hard cap | Status`. `id` is the short key used
    by launchers and by the runs table. Rows with no id (the reserve) carry no cap. The cap is the first
    dollar amount in the `Hard cap` cell.
  * Runs table, column `budget item` = one allocation id (`—` for $0 local runs). `actual cost (dashboard)`
    is the dollar amount copied from the Modal dashboard, or `pending` until it is copied. A pending row is
    counted at its `est. cost`, so a launched-but-not-yet-billed run still uses up budget. Launchers append
    such a pending row at launch (`append_pending_launch_row`); a human replaces `pending` with the
    dashboard number later. Rows whose date is `—` are placeholders and are skipped.

Rules enforced by `check_launch_within_budget` (raises `BudgetExceededError`):
  spent_on_item + estimate <= item hard cap, and total_spent + estimate <= total budget - reserve.
"""

from __future__ import annotations

import datetime
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPUTE_LEDGER_PATH = REPO_ROOT / "project_logs" / "COMPUTE_LEDGER.md"

# modal.com/pricing, read 2026-11-28: NVIDIA A100 40 GB, per GPU-second. GPU only; the container's CPU and
# memory are billed separately (a few percent on top for these runs).
A100_40GB_USD_PER_SECOND = 0.000583
# Same page (docs/literature_check.md section D): CPU per physical core (= 2 vCPU) and memory per GiB, per second.
# Launchers that reserve CPU/memory explicitly (modal_apps/run_featurizers_on_modal.py) price them with these.
CPU_USD_PER_PHYSICAL_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
TOTAL_BUDGET_USD = 250.0
RESERVE_USD = 125.0  # David, 2026-11-29: usable non-reserve budget raised from $100 to $125 (reserve >= $125) to launch pre-reg 04 (mod-13)

PENDING_MARKER = "pending"
EMPTY_CELL_MARKERS = {"", "—", "–", "-", "n/a"}
_DOLLAR_PATTERN = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)")
_SEPARATOR_ROW_PATTERN = re.compile(r"^\|[\s:|-]+\|$")


class BudgetExceededError(RuntimeError):
    """A launch would exceed an allocation's hard cap or the usable (non-reserve) total budget."""


def gpu_minutes_to_usd(minutes: float, usd_per_second: float = A100_40GB_USD_PER_SECOND) -> float:
    if minutes < 0:
        raise ValueError(f"minutes must be non-negative, got {minutes}")
    return minutes * 60.0 * usd_per_second


# ----------------------------------------------------------------------------------------- markdown parsing

@dataclass(frozen=True)
class _MarkdownTable:
    header: list[str]
    rows: list[list[str]]
    last_line_index: int  # index (in the ledger's lines) of the table's last line


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _markdown_tables(lines: list[str]) -> list[_MarkdownTable]:
    tables, i = [], 0
    while i < len(lines) - 1:
        if lines[i].lstrip().startswith("|") and _SEPARATOR_ROW_PATTERN.match(lines[i + 1].strip()):
            header, rows, j = _split_row(lines[i]), [], i + 2
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                rows.append(_split_row(lines[j]))
                j += 1
            tables.append(_MarkdownTable(header, rows, j - 1))
            i = j
        else:
            i += 1
    return tables


def _column_index(header: list[str], name_prefix: str) -> int | None:
    for index, cell in enumerate(header):
        if cell.strip("*` ").lower().startswith(name_prefix):
            return index
    return None


def _find_table(tables: list[_MarkdownTable], *required_columns: str) -> _MarkdownTable:
    matches = [t for t in tables if all(_column_index(t.header, c) is not None for c in required_columns)]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one ledger table with columns {required_columns}, found {len(matches)}")
    return matches[0]


def _cell(row: list[str], index: int) -> str:
    return row[index] if index < len(row) else ""


def _dollars(cell: str) -> float | None:
    match = _DOLLAR_PATTERN.search(cell)
    return float(match.group(1).replace(",", "")) if match else None


def _clean_key(cell: str) -> str:
    return cell.strip("*` ").strip()


# ----------------------------------------------------------------------------------------- ledger contents

@dataclass(frozen=True)
class LedgerRun:
    date: str
    budget_item: str | None
    what_ran: str
    counted_cost_usd: float  # actual cost if copied from the dashboard, else the estimate (pending rows)
    actual_cost_pending: bool


def parse_budget_caps(ledger_text: str) -> dict[str, float]:
    """Allocation id -> hard cap in dollars."""
    table = _find_table(_markdown_tables(ledger_text.splitlines()), "id", "hard cap")
    id_column, cap_column = _column_index(table.header, "id"), _column_index(table.header, "hard cap")
    caps: dict[str, float] = {}
    for row in table.rows:
        item = _clean_key(_cell(row, id_column))
        if item.lower() in EMPTY_CELL_MARKERS:
            continue  # e.g. the reserve row
        cap = _dollars(_cell(row, cap_column))
        if cap is None:
            raise ValueError(f"allocation item {item!r} has no dollar hard cap")
        if item in caps:
            raise ValueError(f"allocation id {item!r} appears twice")
        caps[item] = cap
    return caps


def parse_ledger_runs(ledger_text: str, known_items: set[str] | dict[str, float]) -> list[LedgerRun]:
    table = _find_table(_markdown_tables(ledger_text.splitlines()), "date", "budget item", "actual cost", "est. cost")
    columns = {name: _column_index(table.header, name)
               for name in ("date", "budget item", "what ran", "est. cost", "actual cost")}
    runs = []
    for row in table.rows:
        date = _cell(row, columns["date"])
        estimate_cell, actual_cell = _cell(row, columns["est. cost"]), _cell(row, columns["actual cost"])
        if date.lower() in EMPTY_CELL_MARKERS:
            if any((_dollars(c) or 0.0) > 0 for c in (estimate_cell, actual_cell)):
                raise ValueError(f"ledger row without a date has a cost: {row}")
            continue  # placeholder row such as "(nothing run yet)"
        actual = _dollars(actual_cell)
        pending = actual_cell.strip().lower().startswith(PENDING_MARKER)
        if actual is None:
            if not pending and actual_cell.strip().lower() not in EMPTY_CELL_MARKERS:
                raise ValueError(f"cannot read actual cost {actual_cell!r} (use a $ amount or 'pending'): {row}")
            counted = _dollars(estimate_cell) or 0.0
        else:
            counted, pending = actual, False
        item = _clean_key(_cell(row, columns["budget item"]))
        if item.lower() in EMPTY_CELL_MARKERS:
            if counted > 0:
                raise ValueError(f"ledger row costs ${counted:.2f} but names no budget item: {row}")
            item = None
        elif item not in known_items:
            raise ValueError(f"ledger row names unknown budget item {item!r} (known: {sorted(known_items)})")
        what_ran = _cell(row, columns["what ran"]) if columns["what ran"] is not None else ""
        runs.append(LedgerRun(date, item, what_ran, counted, pending))
    return runs


# ----------------------------------------------------------------------------------------- the check

@dataclass(frozen=True)
class BudgetCheck:
    item: str
    estimated_cost_usd: float
    item_cap_usd: float
    spent_on_item_usd: float  # includes pending rows at their estimate
    total_spent_usd: float
    total_budget_usd: float
    reserve_usd: float
    num_pending_rows: int

    @property
    def usable_total_usd(self) -> float:
        return self.total_budget_usd - self.reserve_usd

    @property
    def item_remaining_after_launch_usd(self) -> float:
        return self.item_cap_usd - self.spent_on_item_usd - self.estimated_cost_usd

    @property
    def usable_total_remaining_after_launch_usd(self) -> float:
        return self.usable_total_usd - self.total_spent_usd - self.estimated_cost_usd

    @property
    def violations(self) -> list[str]:
        """HARD limits (the launch is refused): the item's cap, and the absolute total budget (it cannot be refilled).
        The usable total after the reserve is a SOFT limit (David, 2026-11-30): see `warnings`."""
        problems = []
        if self.item_remaining_after_launch_usd < -1e-9:
            problems.append(
                f"item {self.item!r}: spent ${self.spent_on_item_usd:.2f} + estimate ${self.estimated_cost_usd:.2f}"
                f" > hard cap ${self.item_cap_usd:.2f}")
        if self.total_spent_usd + self.estimated_cost_usd > self.total_budget_usd + 1e-9:
            problems.append(
                f"total: spent ${self.total_spent_usd:.2f} + estimate ${self.estimated_cost_usd:.2f} > "
                f"the absolute ${self.total_budget_usd:.2f} budget")
        return problems

    @property
    def warnings(self) -> list[str]:
        """SOFT limit (David, 2026-11-30: 'a strong recommendation', never a stop): the usable total after the reserve."""
        if self.usable_total_remaining_after_launch_usd < -1e-9:
            return [f"WARNING (soft limit, not refused): spent ${self.total_spent_usd:.2f} + estimate "
                    f"${self.estimated_cost_usd:.2f} > ${self.total_budget_usd:.2f} budget - ${self.reserve_usd:.2f} "
                    f"reserve; this launch dips into the reserve by "
                    f"${-self.usable_total_remaining_after_launch_usd:.2f}. Tell David."]
        return []

    def summary_lines(self) -> list[str]:
        return [
            f"budget item {self.item!r}: cap ${self.item_cap_usd:.2f}, spent ${self.spent_on_item_usd:.2f}, "
            f"remaining after this launch ${self.item_remaining_after_launch_usd:.2f}",
            f"total: spent ${self.total_spent_usd:.2f} of ${self.total_budget_usd:.2f} "
            f"(usable ${self.usable_total_usd:.2f} after the ${self.reserve_usd:.2f} reserve), "
            f"remaining usable after this launch ${self.usable_total_remaining_after_launch_usd:.2f}",
            f"ledger rows still 'pending' (counted at their estimate): {self.num_pending_rows}",
            *self.warnings,
        ]


def compute_budget_check(
    item: str,
    estimated_cost_usd: float,
    total_budget_usd: float = TOTAL_BUDGET_USD,
    *,
    reserve_usd: float = RESERVE_USD,
    ledger_path: Path = COMPUTE_LEDGER_PATH,
) -> BudgetCheck:
    """Read the ledger and describe the launch; does not raise on a violation (see `check_launch_within_budget`)."""
    if estimated_cost_usd <= 0:
        raise ValueError(f"estimated cost must be positive, got {estimated_cost_usd}")
    text = Path(ledger_path).read_text()
    caps = parse_budget_caps(text)
    if item not in caps:
        raise ValueError(f"unknown budget item {item!r}; ledger ids: {sorted(caps)}")
    runs = parse_ledger_runs(text, caps)
    return BudgetCheck(
        item=item,
        estimated_cost_usd=estimated_cost_usd,
        item_cap_usd=caps[item],
        spent_on_item_usd=sum(r.counted_cost_usd for r in runs if r.budget_item == item),
        total_spent_usd=sum(r.counted_cost_usd for r in runs),
        total_budget_usd=total_budget_usd,
        reserve_usd=reserve_usd,
        num_pending_rows=sum(r.actual_cost_pending for r in runs),
    )


def check_launch_within_budget(
    item: str,
    estimated_cost_usd: float,
    total_budget_usd: float = TOTAL_BUDGET_USD,
    *,
    reserve_usd: float = RESERVE_USD,
    ledger_path: Path = COMPUTE_LEDGER_PATH,
) -> BudgetCheck:
    """Raise BudgetExceededError if the launch would exceed the item's hard cap or the absolute total budget.
    Exceeding the usable total after the reserve only adds a warning (soft limit, David 2026-11-30)."""
    check = compute_budget_check(
        item, estimated_cost_usd, total_budget_usd, reserve_usd=reserve_usd, ledger_path=ledger_path
    )
    if check.violations:
        raise BudgetExceededError("Refusing to launch: " + "; ".join(check.violations))
    return check


def append_pending_launch_row(
    item: str,
    what_ran: str,
    where_gpu: str,
    estimated_cost_usd: float,
    notes: str = "",
    *,
    ledger_path: Path = COMPUTE_LEDGER_PATH,
    date: str | None = None,
) -> str:
    """Append a runs-table row with actual cost 'pending' (filled in from the dashboard later). Returns the row."""
    path = Path(ledger_path)
    lines = path.read_text().splitlines()
    table = _find_table(_markdown_tables(lines), "budget item", "actual cost", "est. cost")
    values = {
        "date": date or datetime.date.today().isoformat(),
        "budget item": item,
        "what ran": what_ran,
        "where": where_gpu,
        "runtime": PENDING_MARKER,
        "est. cost": f"${estimated_cost_usd:.2f}",
        "actual cost": PENDING_MARKER,
        "running total": PENDING_MARKER,
        "notes": notes,
    }
    cells = []
    for header_cell in table.header:
        name = header_cell.strip("*` ").lower()
        value = next((v for prefix, v in values.items() if name.startswith(prefix)), "")
        cells.append(value.replace("|", "/").replace("\n", " "))
    row = "| " + " | ".join(cells) + " |"
    lines.insert(table.last_line_index + 1, row)
    path.write_text("\n".join(lines) + "\n")
    return row
