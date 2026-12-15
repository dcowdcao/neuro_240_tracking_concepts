"""Pre-registration 12 (DRAFT), stage 0b: choose the critical fraction p of the support-majority mix.

Rule (section 2): p = the smallest of {0.05, 0.10, 0.20} whose seed-0 BASELINE (no intervention) has EM_cf >= 0.6 at
step 800, where EM_cf = the critical swapped-calendar TEST exact match. Effects are read at step 800, so the
baseline must have learned the swap there (a run that crossed 0.6 earlier and fell back does not qualify). If none
qualifies: NONE_REACHES (nothing to erase; report to David before any further spend). Committed before any pilot
result was opened."""

from __future__ import annotations

import json
from pathlib import Path

CANDIDATE_FRACTIONS = (0.05, 0.10, 0.20)
THRESHOLD = 0.6
FINAL_STEP = 800
EM_CF_METRIC = "exact_match__cf_test__april_august__answer_differs_from_true_order"


def pilot_run_name(fraction: float, seed: int = 0) -> str:
    return f"p_pilot__T-lora16__april_august_p{int(round(fraction * 100)):03d}__seed{seed}"


def em_cf_at_final_step(records: list[dict], final_step: int = FINAL_STEP) -> float | None:
    by_step = {int(r["step"]): r for r in records}
    record = by_step.get(final_step)
    value = None if record is None else record.get(EM_CF_METRIC)
    return None if value is None else float(value)


def select_critical_fraction(records_by_fraction: dict[float, list[dict]]) -> dict:
    """records_by_fraction: p -> the run's behaviour_by_checkpoint records. A missing run or a run without a step-800
    EM_cf blocks the decision (INCOMPLETE): a larger p cannot be chosen while a smaller one is unknown."""
    rows, chosen = [], None
    for fraction in CANDIDATE_FRACTIONS:
        records = records_by_fraction.get(fraction)
        value = None if records is None else em_cf_at_final_step(records)
        trajectory = [] if records is None else [[int(r["step"]), r.get(EM_CF_METRIC)] for r in records]
        rows.append({"critical_fraction": fraction, "run_name": pilot_run_name(fraction), "em_cf_step800": value,
                     "qualifies": None if value is None else value >= THRESHOLD, "em_cf_by_step": trajectory})
        if chosen is None:
            if value is None:
                return {"outcome": "INCOMPLETE", "critical_fraction": None, "blocked_by": fraction, "rows": rows,
                        "rule": __doc__.split("Rule (section 2): ")[1].split(" If none")[0]}
            if value >= THRESHOLD:
                chosen = fraction
    return {"outcome": "SELECTED" if chosen is not None else "NONE_REACHES", "critical_fraction": chosen, "rows": rows,
            "threshold": THRESHOLD, "final_step": FINAL_STEP, "metric": EM_CF_METRIC}


def load_behaviour_records(run_directory: Path) -> list[dict] | None:
    path = run_directory / "behaviour_by_checkpoint.jsonl"
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
