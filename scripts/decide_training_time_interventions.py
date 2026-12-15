"""Pre-registration 12 (frozen for E1 and D3, section 10): fetch the runs' logs from the Volume and apply the
pre-registered rules of src/analysis/training_time_interventions_decisions.py, one stage at a time.

  --stage calibration   after stage 1: each source's calibrated DualRate target (validation items only), and D3
  --stage e1            after stage 2: E1's outcome per source (Q1), Q3, and Q2's source
  --stage final         after stage 3: Q2 (timing) and Q4 (raw space); writes decision.json and report.md

Per run, only the small files are fetched (behaviour_by_checkpoint.jsonl, geometry_metrics_by_checkpoint.jsonl,
run_complete.json, config.json) into results/training_time_interventions/<run_name>/; the weights, training states and
activations stay on the Volume under gate_runs/<run_name>/.

  .venv/bin/python scripts/decide_training_time_interventions.py --stage calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis import training_time_interventions_decisions as d  # noqa: E402

RUNS_DIR = REPO_ROOT / "results" / "training_time_interventions"
DECISION_DIR = REPO_ROOT / "results" / "training_time_interventions_decision"
FILES = ("behaviour_by_checkpoint.jsonl", "geometry_metrics_by_checkpoint.jsonl", "run_complete.json", "config.json")
VOLUME = "neuro240-results"


def fetch_runs(run_names: list[str]) -> None:
    import modal

    volume = modal.Volume.from_name(VOLUME)
    for name in run_names:
        directory = RUNS_DIR / name
        if (directory / "run_complete.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        for filename in FILES:
            try:
                data = b"".join(volume.read_file(f"gate_runs/{name}/{filename}"))
            except Exception:  # noqa: BLE001 -- missing file: the run failed or is not finished
                continue
            (directory / filename).write_bytes(data)


def read_jsonl(path: Path) -> list[dict] | None:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else None


def behaviour(name: str) -> list[dict] | None:
    return read_jsonl(RUNS_DIR / name / "behaviour_by_checkpoint.jsonl")


def geometry(name: str) -> list[dict] | None:
    return read_jsonl(RUNS_DIR / name / "geometry_metrics_by_checkpoint.jsonl")


def write(name: str, payload: dict) -> Path:
    DECISION_DIR.mkdir(parents=True, exist_ok=True)
    path = DECISION_DIR / name
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def baseline_finals() -> dict:
    return {seed: d.final_record(behaviour(d.baseline_run(seed))) for seed in d.SEEDS}


def stage_calibration() -> dict:
    names = ([d.baseline_run(s) for s in d.SEEDS] + [d.e1_run(src, t, 0) for src in d.SOURCES for t in d.TARGETS_STRONGEST_FIRST]
             + [d.d3_run(s, c) for s in d.SEEDS for c in (False, True)])
    fetch_runs(names)
    baseline_seed0 = d.final_record(behaviour(d.baseline_run(0)))
    if baseline_seed0 is None:
        raise SystemExit("baseline seed 0 is missing or did not reach step 800: no calibration possible")
    selection = {src: d.select_calibrated_target(
        {t: d.final_record(behaviour(d.e1_run(src, t, 0))) for t in d.TARGETS_STRONGEST_FIRST}, baseline_seed0)
        for src in d.SOURCES}
    write("calibration_selection.json", {"rule": "pre-registration 12 section 10.2 (validation items only)",
                                         "selection": selection})
    d3 = d.d3_outcome({s: behaviour(d.d3_run(s, False)) for s in d.SEEDS},
                      {s: behaviour(d.d3_run(s, True)) for s in d.SEEDS},
                      {s: behaviour(d.baseline_run(s)) for s in d.SEEDS})
    write("d3_decision.json", {"rule": "pre-registration 12 sections 4.2 and 10.2", **d3})
    for src, result in selection.items():
        print(f"calibration {src}: {result['outcome']} target={result['selected_target']}")
    print(f"D3: {d3['outcome']}")
    for seed, row in d3["per_seed"].items():
        print(f"  seed {seed}: {row}")
    return {"selection": selection, "d3": d3}


def selected_targets() -> dict:
    path = DECISION_DIR / "calibration_selection.json"
    if not path.exists():
        raise SystemExit("run --stage calibration first")
    return {src: r["selected_target"] for src, r in json.loads(path.read_text())["selection"].items()}


def e1_finals(source: str, target: float, start_step: int = 0) -> dict:
    return {seed: d.final_record(behaviour(d.e1_run(source, target, seed, start_step))) for seed in d.SEEDS}


def stage_e1() -> dict:
    targets = selected_targets()
    fetch_runs([d.e1_run(src, t, s) for src, t in targets.items() if t is not None for s in d.SEEDS])
    baselines = baseline_finals()
    outcomes = {}
    for src in d.SOURCES:
        if targets[src] is None:
            outcomes[src] = {"outcome": d.NOT_ADMISSIBLE, "mean_delta": None}
            continue
        outcomes[src] = {"target": targets[src], **d.e1_source_outcome(e1_finals(src, targets[src]), baselines)}
    choice = d.q3_and_q2_source(outcomes)
    write("e1_outcomes.json", {"rule": "pre-registration 12 sections 4.2 and 10.2", "outcomes": outcomes, **choice})
    for src, result in outcomes.items():
        print(f"E1 {src}: {result['outcome']} mean Delta={result.get('mean_delta')} seeds={result.get('seeds_used')}")
    print(f"Q3: {choice['q3_best_source']} (tied: {choice['q3_tied_within_0.05']}); Q2 source: {choice['q2_source']} "
          f"({choice['q2_source_rule']})")
    return {"outcomes": outcomes, **choice}


def stage_final() -> dict:
    targets = selected_targets()
    e1 = json.loads((DECISION_DIR / "e1_outcomes.json").read_text())
    source = e1["q2_source"]
    target = targets[source]
    fetch_runs([d.e1_run(source, target, s, start) for s in d.SEEDS for start in (50, 200)])
    baselines = baseline_finals()
    deltas = {}
    for start in d.START_STEPS:
        finals = e1_finals(source, target, start)
        deltas[start] = {s: finals[s][d.EM_CF] - baselines[s][d.EM_CF]
                         if finals[s] is not None and d.baseline_flag(baselines[s]) is None else None for s in d.SEEDS}
    timing = d.timing_outcome(deltas)
    q4 = {}
    for src in d.SOURCES:
        if targets[src] is None:
            continue
        rows = {}
        for seed in d.SEEDS:
            run_final, base = d.final_record(behaviour(d.e1_run(src, targets[src], seed))), baselines[seed]
            if run_final is None or base is None or d.baseline_flag(base) is not None:
                continue
            delta = run_final[d.EM_CF] - base[d.EM_CF]
            swap = d.raw_swap_score(geometry(d.e1_run(src, targets[src], seed)))
            rows[seed] = {"delta": delta, "raw_S_800": swap, "baseline_raw_S_800": d.raw_swap_score(geometry(d.baseline_run(seed))),
                          "class": d.q4_raw_class(delta, swap)}
        q4[src] = rows
    d3 = json.loads((DECISION_DIR / "d3_decision.json").read_text())
    calibration = json.loads((DECISION_DIR / "calibration_selection.json").read_text())
    decision = {"preregistration": "docs/preregistration/12_training_time_interventions_on_the_counterfactual_calendar.md "
                                   "(section 10, tag prereg-12-frozen)",
                "calibration": calibration["selection"], "e1": e1, "q2": {"source": source, "target": target,
                                                                         "deltas_by_start": deltas, **timing},
                "q4_raw": q4, "d3": d3}
    write("decision.json", decision)
    (DECISION_DIR / "report.md").write_text(render_report(decision))
    print((DECISION_DIR / "report.md").read_text())
    return decision


def _fmt(value, digits=3):
    return "–" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def render_report(decision: dict) -> str:
    lines = ["# Pre-registration 12 (E1 and D3): pre-registered decisions", "",
             "Rules: section 10 of the pre-registration (tag `prereg-12-frozen`); code "
             "`src/analysis/training_time_interventions_decisions.py`. EM_cf = critical swapped-calendar test exact "
             "match at step 800; Delta = E1 minus the same-seed baseline.", "", "## Calibration (seed 0, validation items)", "",
             "| source | outcome | selected target |", "|---|---|---|"]
    for src, result in decision["calibration"].items():
        lines.append(f"| {src} | {result['outcome']} | {_fmt(result['selected_target'])} |")
    lines += ["", "## E1 expression shaping (Q1, Q3)", "",
              "| source | target | outcome | mean Delta | Delta per seed | test support within bounds |", "|---|---|---|---|---|---|"]
    for src, result in decision["e1"]["outcomes"].items():
        per_seed = result.get("per_seed", {})
        deltas = ", ".join(_fmt(v.get("delta")) if "delta" in v else "excl." for v in per_seed.values())
        support = ", ".join(str(v["support"]["within_bounds"]) if "support" in v else "excl." for v in per_seed.values())
        lines.append(f"| {src} | {_fmt(result.get('target'))} | {result['outcome']} | {_fmt(result.get('mean_delta'))} | "
                     f"{deltas} | {support} |")
    e1 = decision["e1"]
    lines += ["", f"**Q3:** {e1['q3_best_source'] or 'none'} (tied within 0.05: {e1['q3_tied_within_0.05'] or 'none'}). "
                  f"Q2 source: {e1['q2_source']} ({e1['q2_source_rule']}).", "", "## Q2 timing (E1 started at 0 / 50 / 200)", "",
              "| seed | Delta_0 | Delta_50 | Delta_200 |", "|---|---|---|---|"]
    q2 = decision["q2"]
    for seed in d.SEEDS:
        row = [q2["deltas_by_start"][start].get(seed) for start in d.START_STEPS]
        lines.append(f"| {seed} | " + " | ".join(_fmt(v) for v in row) + " |")
    lines += ["", f"**Q2:** {q2['outcome']} (source {q2['source']}, target {q2['target']}).", "",
              "## Q4, raw space (L7, step 800; band 0.041)", "", "| source | seed | Delta | raw S | baseline raw S | class |",
              "|---|---|---|---|---|---|"]
    for src, rows in decision["q4_raw"].items():
        for seed, row in rows.items():
            lines.append(f"| {src} | {seed} | {_fmt(row['delta'])} | {_fmt(row['raw_S_800'])} | "
                         f"{_fmt(row['baseline_raw_S_800'])} | {row['class']} |")
    d3 = decision["d3"]
    lines += ["", "## D3 geometry-aware injection (enhance)", "",
              "| seed | formation step | burst | A_90 D3 | A_90 control | A_90 baseline (descr.) | status |", "|---|---|---|---|---|---|---|"]
    for seed, row in d3["per_seed"].items():
        if "excluded" in row:
            lines.append(f"| {seed} | excluded: {row['excluded']} | | | | | |")
            continue
        lines.append(f"| {seed} | {_fmt(row['formation_step'])} | {row['burst_steps']} | {_fmt(row['a90_d3'])} | "
                     f"{_fmt(row['a90_control'])} | {_fmt(row['a90_baseline_descriptive'])} | {row['status']} |")
    lines += ["", f"**D3:** {d3['outcome']}.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("calibration", "e1", "final"), required=True)
    args = parser.parse_args()
    {"calibration": stage_calibration, "e1": stage_e1, "final": stage_final}[args.stage]()


if __name__ == "__main__":
    main()
