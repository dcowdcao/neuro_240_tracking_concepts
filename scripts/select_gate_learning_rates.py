"""Select each gate treatment's learning rate from the LR sweep (pre-registration 01, B.4 + Amendment 4).

Committed BEFORE any sweep results were viewed. Uses BEHAVIOUR ONLY; geometry is never read here.
Rule, for each concept arm (april_august -> months, tuesday_friday -> days) and treatment (T-lora4/16/64, T-full):
  * Score = held-out VALIDATION-template counterfactual accuracy (`accuracy__cf_validation__<arm>`) at the FINAL
    checkpoint (step = num_steps).
  * Eligible only if bystander accuracy (`accuracy__bystander_true_test`, the other calendar concept in its true
    order) at the final checkpoint is >= its step-0 value - 0.10. Under Amendment 4, this replaces the v1 "day
    facts" support criterion.
  * Pick the eligible LR with the highest score. Ties go to the SMALLER LR (fixed before the data, conservative).
    If no LR is eligible, pick the highest score anyway and flag it.
Downloads only behaviour_by_checkpoint.jsonl + config.json of the sweep runs from the Modal volume (read-only).
Writes results/gate_lr_sweep/selected_learning_rates.json plus a table, and prints the YAML block to paste into
configs/gate_run_grid.yaml.

Amendment 7 (protocol "amendment7", the default; written before any lr_sweep_v2 result existed): runs are named
lr_sweep_v2__*, the score is EXACT MATCH on counterfactual-critical validation items
(`exact_match__cf_validation__<arm>__answer_differs_from_true_order`), and "final checkpoint" means the run's
stopping step (the last behaviour record). The bystander rule is unchanged. `--protocol v1` reproduces the
original selection for the v1 sweep.

Usage: .venv/bin/python scripts/select_gate_learning_rates.py [--protocol amendment7|v1]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.run_provenance import collect_run_provenance  # noqa: E402

VOLUME = "neuro240-results"
PROTOCOLS = {
    "v1": {"prefix": "lr_sweep__", "metric": "accuracy__cf_validation__{arm}", "output": "gate_lr_sweep",
           "require_num_steps": True},
    "amendment7": {"prefix": "lr_sweep_v2__", "metric": "exact_match__cf_validation__{arm}__answer_differs_from_true_order",
                   "output": "gate_lr_sweep_v2", "require_num_steps": False},
    # Amendment 9 (written before any v3 sweep result existed): every quantity is read at the run's BEST validation
    # checkpoint (run_complete.json best_step), the primary analysis checkpoint, instead of the stopping step.
    "amendment9": {"prefix": "lr_sweep_v2__", "metric": "exact_match__cf_validation__{arm}__answer_differs_from_true_order",
                   "output": "gate_lr_sweep_v2", "require_num_steps": False, "use_best_step": True},
}
OUTPUT_DIRECTORY = REPO_ROOT / "results" / "gate_lr_sweep"
ARM_CONCEPT = {"april_august": "months", "tuesday_friday": "days_of_week"}
BYSTANDER_TOLERANCE = 0.10


def list_sweep_run_names(prefix: str = "lr_sweep__") -> list[str]:
    listing = subprocess.run(
        [str(REPO_ROOT / ".venv/bin/modal"), "volume", "ls", VOLUME, "gate_runs/"], capture_output=True, text=True, check=True
    ).stdout.split()
    names = [Path(entry).name for entry in listing]
    return sorted(n for n in names if n.startswith(prefix) and not n.endswith("_SMOKE_TEST"))


def download_behaviour(run_name: str) -> Path:
    local = OUTPUT_DIRECTORY / "runs" / run_name
    local.mkdir(parents=True, exist_ok=True)
    for filename in ("behaviour_by_checkpoint.jsonl", "config.json", "run_complete.json"):
        subprocess.run(
            [str(REPO_ROOT / ".venv/bin/modal"), "volume", "get", "--force", VOLUME, f"gate_runs/{run_name}/{filename}", str(local / filename)],
            capture_output=True, text=True, check=True,
        )
    return local


def main() -> None:
    global OUTPUT_DIRECTORY
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=sorted(PROTOCOLS), default="amendment9")
    protocol = PROTOCOLS[parser.parse_args().protocol]
    OUTPUT_DIRECTORY = REPO_ROOT / "results" / protocol["output"]
    provenance = collect_run_provenance()
    rows = []
    for run_name in list_sweep_run_names(protocol["prefix"]):
        local = download_behaviour(run_name)
        config = json.loads((local / "config.json").read_text())["config"]
        records = [json.loads(line) for line in (local / "behaviour_by_checkpoint.jsonl").read_text().splitlines()]
        first, last = records[0], records[-1]
        if protocol.get("use_best_step"):
            best_step = json.loads((local / "run_complete.json").read_text())["best_step"]
            matching = [r for r in records if r["step"] == best_step]
            if len(matching) != 1:
                raise SystemExit(f"{run_name}: best_step {best_step} not found exactly once in its behaviour records")
            last = matching[0]  # "final" below = the primary analysis checkpoint
        if protocol["require_num_steps"] and last["step"] != config["num_steps"]:
            raise SystemExit(f"{run_name}: last checkpoint is step {last['step']}, expected {config['num_steps']}")
        arm = config["swap_arm"]
        treatment = run_name.split("__")[1]
        rows.append({
            "run_name": run_name, "concept": ARM_CONCEPT[arm], "arm": arm, "treatment": treatment,
            "learning_rate": config["learning_rate"],
            "final_step": last["step"],
            "cf_validation_accuracy_final": last[protocol["metric"].format(arm=arm)],
            "bystander_accuracy_step0": first["accuracy__bystander_true_test"],
            "bystander_accuracy_final": last["accuracy__bystander_true_test"],
        })
    if len(rows) != 24:
        raise SystemExit(f"expected 24 completed sweep runs, found {len(rows)}: {[r['run_name'] for r in rows]}")

    selected: dict[str, dict] = {"months": {}, "days_of_week": {}}
    flags = []
    for concept in selected:
        for treatment in ("T-lora4", "T-lora16", "T-lora64", "T-full"):
            candidates = [r for r in rows if r["concept"] == concept and r["treatment"] == treatment]
            for r in candidates:
                r["bystander_eligible"] = r["bystander_accuracy_final"] >= r["bystander_accuracy_step0"] - BYSTANDER_TOLERANCE
            eligible = [r for r in candidates if r["bystander_eligible"]] or candidates
            if not any(r["bystander_eligible"] for r in candidates):
                flags.append(f"{concept}/{treatment}: no LR met the bystander criterion; picked best score anyway")
            best = max(eligible, key=lambda r: (r["cf_validation_accuracy_final"], -r["learning_rate"]))
            selected[concept][treatment] = best["learning_rate"]

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    summary = {"provenance": provenance, "rule": __doc__, "selected_learning_rates": selected, "flags": flags, "rows": rows}
    (OUTPUT_DIRECTORY / "selected_learning_rates.json").write_text(json.dumps(summary, indent=2))
    lines = ["| concept | treatment | LR | cf val acc (final) | bystander step0 -> final | eligible | selected |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["concept"], r["treatment"], r["learning_rate"])):
        lines.append(
            f"| {r['concept']} | {r['treatment']} | {r['learning_rate']:g} | {r['cf_validation_accuracy_final']:.3f} | "
            f"{r['bystander_accuracy_step0']:.3f} -> {r['bystander_accuracy_final']:.3f} | {r['bystander_eligible']} | "
            f"{'**yes**' if selected[r['concept']][r['treatment']] == r['learning_rate'] else ''} |"
        )
    (OUTPUT_DIRECTORY / "lr_sweep_table.md").write_text("\n".join(lines) + "\n\nFlags: " + (", ".join(flags) or "none") + "\n")
    print("\n".join(lines))
    print("\nFlags:", flags or "none")
    print("\nselected_learning_rates:")
    for concept, values in selected.items():
        print(f"  {concept}:")
        for treatment, lr in values.items():
            print(f"    {treatment}: {lr:g}")


if __name__ == "__main__":
    main()
