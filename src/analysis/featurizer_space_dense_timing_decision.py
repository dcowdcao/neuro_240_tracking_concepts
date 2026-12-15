"""Pre-registration 11 decision: does the April-August swap appear in SAE / BSF space at the same dense checkpoint as
in the raw activations (Q1), and does the featurizer-space swap score follow the raw one (Q2)?

Inputs:
  results root (pre-registration 11 outputs): swap_metrics/<link label>.json (+ fits/<link label>.json for flags);
  runs root (data/gate_runs): the pre-registration 09 dense runs (raw S at L7 and behaviour, every checkpoint);
  pre-registration 09's committed decision (results/gate_dense_timing_decision/decision.json): bands B_S and B_EM of
  the April-August arm, and its full-run F_band (secondary).

Interpretation choices fixed here before any pre-registration 11 data existed (pre-registration 11 section 6):
  1. The window is the checkpoints 0, 10, ..., 200 of each run; persistence ("from this checkpoint on") is evaluated
     inside the window for S_feat, S_raw and exact match alike. Step 0 of S_feat is the shared base-model link.
  2. B_feat (per featurizer and support) = the max S_feat over every window link of the two month controls plus the
     base-model link. A readout that could not be computed contributes nothing to the band.
  3. F_raw uses pre-registration 09's committed B_S, A_band its committed B_EM (April-August arm), unchanged.
  4. Q1 tolerance: |F_feat - F_raw| <= 10 steps is "same". A run with F_raw undefined is "raw_undefined" and does not
     count toward any class; INSUFFICIENT if fewer than 3 treatment runs have F_raw defined.
  5. Q1 outcome: SAME_ONSET if >= 3 runs are "same" and none "misses"; LAGS if >= 3 are "featurizer_later" or
     "misses"; LEADS if >= 3 are "featurizer_earlier"; else MIXED (counts over the 4 treatment runs).
  6. Q2: W = max(0.10, max |S_feat - S_raw| over the control links of steps 10-200); a treatment link of steps 10-200
     tracks if |S_feat - S_raw| <= W; an uncomputable readout does not track. TRACKS = all, TRACKS_MOSTLY >= 90%.
  7. A run is excluded (flagged) if any of its window links lacks a readout file, or a link fit's plateau check says
     under_trained (None = no plateau check, as for every 5M-token link: not a flag).
  8. A readout's "status" (empty support / no base plane) leaves S_feat undefined at that checkpoint: F_feat cannot
     persist through it (the persistence rule needs a value above the band at every later checkpoint).
"""

from __future__ import annotations

import json
from pathlib import Path

from src.analysis.board_walk_preregistered_decisions import first_persistent_step
from src.analysis.gate_dense_timing_decisions import load_run, run_series

PREREGISTRATION = "docs/preregistration/11_featurizer_space_dense_timing.md"
WINDOW_STEPS = tuple(range(0, 201, 10))
ONSET_TOLERANCE_STEPS = 10
TRACK_FLOOR = 0.10  # pre-registration 08 section 4 (c)
TRACKS_MOSTLY_FRACTION = 0.90
MINIMUM_RUNS_WITH_RAW_ONSET = 3
PRIMARY_SUPPORT = "statistical"
SUPPORTS = ("statistical", "geometric", "full_reconstruction")
ARM = "april_august"
BASE_MODEL_RUN = "base_model"
FEATURIZERS = {"sae_k48_owt": "sae_batchtopk", "bsf3_l16_owt": "bsf_vanilla"}  # pre-registration 08 winners
TREATMENT_RUNS = tuple(f"dense_timing__{c}__april_august__seed0" for c in ("T-lora4", "T-lora16", "T-lora64", "T-full"))
CONTROL_RUNS = tuple(f"dense_timing__{c}__months__seed0" for c in ("NC-true-full", "NC-true-lora64"))


def config_label(config_id: str) -> str:
    return f"p08__{config_id}__seed0"


def link_label(config_id: str, run: str, step: int) -> str:
    return f"{config_label(config_id)}__{run}__step{step:05d}"


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def featurizer_rows(results_root: Path, config_id: str, run: str, support: str) -> tuple[list[dict], list[str]]:
    """[{step, S_feat, status}] over the window (step 0 = the base-model link) and the run's flags."""
    rows, flags = [], []
    for step in WINDOW_STEPS:
        source_run = BASE_MODEL_RUN if step == 0 else run
        label = link_label(config_id, source_run, step)
        readout = _read(results_root / "swap_metrics" / f"{label}.json")
        if readout is None:
            flags.append(f"missing readout {label}")
            rows.append({"step": step, "S_feat": None, "status": "missing"})
            continue
        fit = _read(results_root / "fits" / f"{label}.json") or {}
        if (fit.get("plateau_check") or {}).get("under_trained"):
            flags.append(f"under-trained link fit {label}")
        entry = readout["months"].get(support, {"status": "not in readout"})
        rows.append({"step": step, "S_feat": entry.get("S"), "status": entry.get("status")})
    return rows, flags


def raw_rows(runs_root: Path, run: str) -> list[dict]:
    loaded = load_run(runs_root, run)
    if loaded is None:
        return []
    return [row for row in run_series(loaded, ARM) if row["step"] in WINDOW_STEPS]


def _defined(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def persistent_onset(rows: list[dict], key: str, threshold: float | None) -> int | None:
    if threshold is None:
        return None
    steps = [row["step"] for row in rows]
    return first_persistent_step(steps, [_defined(row.get(key)) and row[key] > threshold for row in rows])


def classify_onsets(f_feat: int | None, f_raw: int | None) -> str:
    if f_raw is None:
        return "raw_undefined"
    if f_feat is None:
        return "misses"
    if abs(f_feat - f_raw) <= ONSET_TOLERANCE_STEPS:
        return "same"
    return "featurizer_later" if f_feat > f_raw else "featurizer_earlier"


def q1_outcome(classes: list[str]) -> str:
    counted = [c for c in classes if c != "raw_undefined"]
    if len(counted) < MINIMUM_RUNS_WITH_RAW_ONSET:
        return "INSUFFICIENT"
    if counted.count("same") >= 3 and "misses" not in counted:
        return "SAME_ONSET"
    if counted.count("featurizer_later") + counted.count("misses") >= 3:
        return "LAGS"
    if counted.count("featurizer_earlier") >= 3:
        return "LEADS"
    return "MIXED"


def q2_outcome(deviations: list[float | None], band: float) -> dict:
    tracked = [d is not None and d <= band for d in deviations]
    fraction = sum(tracked) / len(tracked) if tracked else None
    outcome = ("INSUFFICIENT" if not tracked else "TRACKS" if all(tracked)
               else "TRACKS_MOSTLY" if fraction >= TRACKS_MOSTLY_FRACTION else "DOES_NOT_TRACK")
    return {"outcome": outcome, "links": len(tracked), "links_tracking": sum(tracked), "fraction": fraction,
            "max_deviation": max((d for d in deviations if d is not None), default=None)}


def _deviations(feature_rows: list[dict], raw: list[dict]) -> list[float | None]:
    raw_by_step = {row["step"]: row["S"] for row in raw}
    out = []
    for row in feature_rows:
        if row["step"] == 0:
            continue
        s_raw = raw_by_step.get(row["step"])
        out.append(abs(row["S_feat"] - s_raw) if _defined(row["S_feat"]) and _defined(s_raw) else None)
    return out


def analyse_featurizer(results_root: Path, runs_root: Path, config_id: str, support: str, bands09: dict,
                       full_run_f_band: dict) -> dict:
    series = {run: featurizer_rows(results_root, config_id, run, support) for run in (*TREATMENT_RUNS, *CONTROL_RUNS)}
    raw = {run: raw_rows(runs_root, run) for run in (*TREATMENT_RUNS, *CONTROL_RUNS)}
    excluded = {run: flags for run, (_, flags) in series.items() if flags}
    excluded.update({run: ["raw run missing or incomplete in the window"] for run in raw
                     if len(raw[run]) != len(WINDOW_STEPS)})
    band_values = [row["S_feat"] for run in CONTROL_RUNS if run not in excluded for row in series[run][0]
                   if _defined(row["S_feat"])]
    b_feat = max(band_values) if band_values else None
    control_deviations = [d for run in CONTROL_RUNS if run not in excluded for d in _deviations(series[run][0], raw[run])
                          if d is not None]
    w_band = max([TRACK_FLOOR, *control_deviations])
    runs, deviations = {}, []
    for run in TREATMENT_RUNS:
        if run in excluded:
            runs[run] = {"excluded": excluded[run]}
            continue
        rows = series[run][0]
        f_feat = persistent_onset(rows, "S_feat", b_feat)
        f_raw = persistent_onset(raw[run], "S", bands09["B_S"])
        a_band = persistent_onset(raw[run], "test_critical_exact_match", bands09["B_EM"])
        run_deviations = _deviations(rows, raw[run])
        deviations += run_deviations
        runs[run] = {"F_feat": f_feat, "F_raw": f_raw, "A_band": a_band, "F_band_prereg09_full_run": full_run_f_band.get(run),
                     "Q1_class": classify_onsets(f_feat, f_raw), "F_feat_vs_A_band": classify_onsets(f_feat, a_band),
                     "F_feat_vs_prereg09_F_band": classify_onsets(f_feat, full_run_f_band.get(run)),
                     "max_deviation": max((d for d in run_deviations if d is not None), default=None),
                     "S_feat": [row["S_feat"] for row in rows], "S_raw": [row["S"] for row in raw[run]],
                     "statuses": [row["status"] for row in rows if row["status"]]}
    classes = [runs[run]["Q1_class"] for run in TREATMENT_RUNS if "Q1_class" in runs[run]]
    return {"config_id": config_id, "representation_space": FEATURIZERS[config_id], "support": support,
            "B_feat": b_feat, "W": w_band, "num_band_values": len(band_values), "excluded_runs": excluded,
            "Q1": {"outcome": q1_outcome(classes),
                   "counts": {c: classes.count(c) for c in ("same", "featurizer_later", "featurizer_earlier", "misses", "raw_undefined")}},
            "Q2": q2_outcome(deviations, w_band), "runs": runs}


def run_featurizer_space_dense_timing_decision(results_root: Path, runs_root: Path, gate_dense_decision_path: Path) -> dict:
    decision09 = json.loads(Path(gate_dense_decision_path).read_text())
    arm = decision09["arms"][ARM]
    bands09 = {"B_S": arm["bands"]["B_S"], "B_EM": arm["bands"]["B_EM"]}
    full_run_f_band = {run: entry.get("steps", {}).get("F_band") for run, entry in arm["runs"].items()}
    analyses = {f"{config_id}|{support}": analyse_featurizer(Path(results_root), Path(runs_root), config_id, support, bands09,
                                                             full_run_f_band)
                for config_id in FEATURIZERS for support in SUPPORTS}
    primary = {config_id: analyses[f"{config_id}|{PRIMARY_SUPPORT}"] for config_id in FEATURIZERS}
    return {"preregistration": PREREGISTRATION, "results_root": str(results_root), "window_steps": list(WINDOW_STEPS),
            "bands_prereg09": bands09,
            "primary": {config_id: {"representation_space": a["representation_space"], "Q1": a["Q1"]["outcome"],
                                    "Q2": a["Q2"]["outcome"]} for config_id, a in primary.items()},
            "analyses": analyses}


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def render_report(result: dict) -> str:
    lines = ["# Pre-registration 11: SAE / BSF at the dense calendar checkpoints (decision)", "",
             f"Pre-registration: `{result['preregistration']}`. Window: steps 0–200. Bands of pre-registration 09 "
             f"(April↔August): B_S = {_fmt(result['bands_prereg09']['B_S'])}, B_EM = {_fmt(result['bands_prereg09']['B_EM'])}.",
             "", "## Primary (statistical support)", "", "| featurizer | space | Q1 (onset) | Q2 (tracking) |", "|---|---|---|---|"]
    for config_id, entry in result["primary"].items():
        lines.append(f"| `{config_id}` | {entry['representation_space']} | **{entry['Q1']}** | **{entry['Q2']}** |")
    for key, analysis in result["analyses"].items():
        lines += ["", f"## {analysis['config_id']} ({analysis['representation_space']}), {analysis['support']} support", "",
                  f"B_feat = {_fmt(analysis['B_feat'])} ({analysis['num_band_values']} control values); W = {_fmt(analysis['W'])}. "
                  f"Q1 {analysis['Q1']['outcome']} {analysis['Q1']['counts']}; Q2 {analysis['Q2']['outcome']} "
                  f"({analysis['Q2']['links_tracking']}/{analysis['Q2']['links']} links, max |S_feat − S_raw| "
                  f"{_fmt(analysis['Q2']['max_deviation'])}).", "",
                  "| run | F_feat | F_raw (window) | A_band (window) | pre-reg 09 F_band | Q1 class | vs A_band | max dev |",
                  "|---|---|---|---|---|---|---|---|"]
        for run, entry in analysis["runs"].items():
            if "excluded" in entry:
                lines.append(f"| {run} | excluded: {'; '.join(entry['excluded'])} | | | | | | |")
                continue
            lines.append(f"| {run} | {_fmt(entry['F_feat'])} | {_fmt(entry['F_raw'])} | {_fmt(entry['A_band'])} | "
                         f"{_fmt(entry['F_band_prereg09_full_run'])} | {entry['Q1_class']} | {entry['F_feat_vs_A_band']} | "
                         f"{_fmt(entry['max_deviation'])} |")
    lines += ["", "Interpretation choices: see the header of `src/analysis/featurizer_space_dense_timing_decision.py`."]
    return "\n".join(lines) + "\n"
