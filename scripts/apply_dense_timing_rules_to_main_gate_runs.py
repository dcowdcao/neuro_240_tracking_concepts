"""Pre-registration 09, section 1.2: the pre-registered timing rules applied to the MAIN gate's seeds runs, whose
checkpoints are every 100 steps. Shows what the existing data already decide and what only dense checkpoints can.
Same functions as the decision (src/analysis/gate_dense_timing_decisions.py); bands from the main gate's 12 noise-band
controls only (the dense month controls do not exist yet). No Modal call.

  .venv/bin/python scripts/apply_dense_timing_rules_to_main_gate_runs.py  ->  results/gate_dense_timing_coarse_retrospective/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis import gate_dense_timing_decisions as rules  # noqa: E402
from src.analysis.gate_preregistered_decision import json_safe  # noqa: E402

RUNS_ROOT = REPO_ROOT / "data" / "gate_runs"
OUTPUT_DIR = REPO_ROOT / "results" / "gate_dense_timing_coarse_retrospective"


def retrospective(arm: str) -> dict:
    concept = rules.SWAP_ARMS[arm][0]
    controls = [rules.run_series(rules.load_run(RUNS_ROOT, name), arm) for name in rules.MAIN_BAND_CONTROLS[concept]]
    bands = rules.compute_bands(controls)
    per_run = {}
    for dense_name in rules.expected_treatment_runs(arm):
        run = rules.load_run(RUNS_ROOT, rules.main_twin_name(dense_name))
        series = rules.run_series(run, arm)
        steps = rules.timing_steps(series, bands, run.run_complete["best_step"])
        at_100 = next(row for row in series if row["step"] == 100)
        per_run[run.run_name] = {"best_step": run.run_complete["best_step"], "final_step": run.run_complete["final_step"],
                                 "S_at_step_100": at_100["S"],
                                 "test_critical_exact_match_at_step_100": at_100["test_critical_exact_match"],
                                 "steps": {k: steps[k] for k in rules.FORMATION_STEP_NAMES + rules.ACCURACY_STEP_NAMES},
                                 "comparisons": rules.compare(steps)}
    return {"arm": arm, "bands": bands, "runs": per_run, "sign_tests": rules.sign_tests(per_run)}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = {arm: retrospective(arm) for arm in (rules.PRIMARY_ARM, rules.DESCRIPTIVE_ARM)}
    (OUTPUT_DIR / "retrospective.json").write_text(json.dumps(json_safe(result), indent=2))
    lines = ["# Pre-registration 09 rules on the main gate's every-100-step checkpoints (retrospective)", "",
             "`scripts/apply_dense_timing_rules_to_main_gate_runs.py`. Bands: the main gate's 12 noise-band controls, all "
             "checkpoints. Steps are multiples of 100, so onsets before step 100 cannot be seen.", ""]
    for arm, block in result.items():
        bands = block["bands"]
        lines += [f"## {arm}", "", "Bands: " + ", ".join(f"{k} {v:.4g}" for k, v in bands.items()
                                                          if isinstance(v, float)), "",
                  "| comparison | pair | outcome | geometry first | simultaneous | behaviour first | p |",
                  "|---|---|---|---|---|---|---|"]
        for name, test in block["sign_tests"].items():
            f, a, _ = rules.COMPARISONS[name]
            c = test["counts"]
            p = test["sign_test_p_value"]
            lines.append(f"| {name} | {f} vs {a} | {test['outcome']} | {c['GEOMETRY_FIRST']} | {c['SIMULTANEOUS']} | "
                         f"{c['BEHAVIOUR_FIRST']} | {'-' if p is None else f'{p:.2g}'} |")
        names = rules.FORMATION_STEP_NAMES + rules.ACCURACY_STEP_NAMES
        lines += ["", "| run | best | final | S@100 | EM@100 | " + " | ".join(names) + " |",
                  "|---" * (5 + len(names)) + "|"]
        for name, run in block["runs"].items():
            lines.append(f"| {name} | {run['best_step']} | {run['final_step']} | {run['S_at_step_100']:.3f} | "
                         f"{run['test_critical_exact_match_at_step_100']:.3f} | "
                         + " | ".join("-" if run["steps"][k] is None else str(run["steps"][k]) for k in names) + " |")
        lines.append("")
    (OUTPUT_DIR / "retrospective.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
