"""Pre-registration 13 (DRAFT), the mod-13 rerun: select the learning rate per method from the lr_sweep phase.

Rule (section 3): among a method's sweep learning rates whose seed-0 run reaches trained-fact exact match >= 0.90 in
the VALIDATION frames at step 5,000, choose the one with the highest held-out-fact exact match in the VALIDATION
frames at step 5,000; ties (equal to 3 decimals) go to the smaller learning rate. Test frames are never read. If no
learning rate reaches 0.90 on trained facts: NO_ADMISSIBLE_LR for that method (report to David; no main runs of it).
Committed before any sweep result was opened."""

from __future__ import annotations

TRAINED_METRIC = "exact_match__trained_facts__validation_frames"
HELD_OUT_METRIC = "exact_match__held_out_facts__validation_frames"
TRAINED_THRESHOLD = 0.90
SWEEP_STEP = 5000
SWEEP_LEARNING_RATES = {"lora16": (3e-4, 1e-3, 3e-3), "full": (1e-5, 3e-5, 1e-4)}


def sweep_run_name(method: str, learning_rate: float) -> str:
    return f"lr_sweep__mod13__{method}_lr{learning_rate:.0e}".replace("e-0", "e-") + "__seed0"


def value_at_step(records: list[dict] | None, metric: str, step: int = SWEEP_STEP) -> float | None:
    if not records:
        return None
    for record in records:
        if int(record["step"]) == step and record.get(metric) is not None:
            return float(record[metric])
    return None


def select_learning_rate(method: str, records_by_learning_rate: dict[float, list[dict] | None]) -> dict:
    rows = []
    for learning_rate in SWEEP_LEARNING_RATES[method]:
        records = records_by_learning_rate.get(learning_rate)
        trained, held_out = value_at_step(records, TRAINED_METRIC), value_at_step(records, HELD_OUT_METRIC)
        rows.append({"learning_rate": learning_rate, "run_name": sweep_run_name(method, learning_rate),
                     "trained_validation_exact_match": trained, "held_out_validation_exact_match": held_out,
                     "admissible": None if trained is None else trained >= TRAINED_THRESHOLD})
    if any(row["trained_validation_exact_match"] is None or row["held_out_validation_exact_match"] is None for row in rows):
        return {"method": method, "outcome": "INCOMPLETE", "learning_rate": None, "rows": rows}
    admissible = [row for row in rows if row["admissible"]]
    if not admissible:
        return {"method": method, "outcome": "NO_ADMISSIBLE_LR", "learning_rate": None, "rows": rows}
    best = max(admissible, key=lambda row: (round(row["held_out_validation_exact_match"], 3), -row["learning_rate"]))
    return {"method": method, "outcome": "SELECTED", "learning_rate": best["learning_rate"], "rows": rows}
