"""Pre-registration 06 decision: SAE vs BSF at every Pythia-160m pretraining checkpoint (L7).

Reads   results/featurizers_pythia_160m/{fits,manifold_metrics,sparsity_selection.json}
        results/pythia_160m_pretraining_calendar_circles/formation_summary.json   (raw formation step F, pre-reg 05)
Writes  results/featurizers_pythia_160m_decision/decision.json   everything, including the per-checkpoint trajectories
        results/featurizers_pythia_160m_decision/decision.md     the report
        results/featurizers_pythia_160m_decision/figures/*.png

Usage:  .venv/bin/python scripts/decide_pythia_sae_vs_bsf_across_checkpoints.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis import pythia_sae_vs_bsf_across_checkpoints_decision as decision_rules  # noqa: E402
from src.analysis.plot_pythia_sae_vs_bsf_across_checkpoints import plot_all  # noqa: E402
from src.utils.run_provenance import collect_run_provenance  # noqa: E402

MODEL_NAME = "Pythia-160m"
KIND_NAME = {"batchtopk_sae": "SAE", "vanilla_bsf": "BSF"}
CONCEPT_NAME = {"months": "months", "days_of_week": "days of the week"}
COLD_START_STEPS = [0, 512, 4000, 10000]  # pre-registration 06, P5
NUM_NULL_LINKS = 10  # pre-registration 06, P6
REPORT_STEPS = (0, 64, 512, 1000, 2000, 4000, 10000, 30000, 70000, 143000)


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _units(value: int) -> str:
    return "not reached" if value == 65 else str(value)


def _table(header: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def render_report(decision: dict, provenance: dict) -> str:
    q1, q2 = decision["q1_formation_lag"], decision["q2_final_checkpoint"]
    lines = ["# Pre-registration 06: SAE vs BSF across Pythia-160m pretraining checkpoints (L7)", "",
             f"{decision['num_checkpoints']} checkpoints; sparsity level l = {decision['selected_active_blocks']}; "
             f"formation = the first of {decision['consecutive_checkpoints_required']} consecutive CIRCLE checkpoints.", "",
             "## Q1: when does each featurizer hold the circle, compared with the raw activations?", ""]
    rows = []
    for concept in decision_rules.CONCEPTS:
        for kind in decision_rules.KINDS:
            entry = q1[concept][kind]
            rows.append([CONCEPT_NAME[concept], KIND_NAME[kind], _fmt(entry["F_raw"]), _fmt(entry["F_feat"]), _fmt(entry["lag"]),
                         entry["outcome"], _fmt(entry["tracks_formation"]), _fmt(entry["F_feat_ignoring_validity"]),
                         f"{entry['num_checkpoints_valid']} / {decision['num_checkpoints']}",
                         _fmt(entry["invalid_share_from_F_raw"], 2)])
    lines += _table(["concept", "featurizer", "F raw", "F featurizer", "lag (checkpoints)", "outcome", "tracks formation",
                     "F featurizer, validity ignored", "valid fits", "invalid share from F raw"], rows)
    lines += ["", "## Q2: SAE vs BSF at the final checkpoint (step 143000), 3 featurizer seeds", "",
              f"**Outcome (months decide): {q2['outcome']}** – {q2['interpretation']}", "",
              f"Days of the week (replication): {q2['days_replication_outcome']}"
              f"{'' if q2['days_agree_with_months'] else ' (disagrees with months)'}.", ""]
    rows = []
    for concept in decision_rules.CONCEPTS:
        for method in ("statistical", "geometric"):
            table = q2["tables"][concept][method]
            for replicate in table["replicates"]:
                rows.append([CONCEPT_NAME[concept], method, replicate["seed"], _units(replicate["U90"]["batchtopk_sae"]),
                             _units(replicate["U90"]["vanilla_bsf"]), replicate["D90"]["batchtopk_sae"], replicate["D90"]["vanilla_bsf"],
                             replicate["compactness"], replicate["dimension_efficiency"],
                             _fmt(replicate["preserves"]["batchtopk_sae"]), _fmt(replicate["preserves"]["vanilla_bsf"]),
                             _fmt(replicate["raw_geometry_present"]), table["outcome"]])
    lines += _table(["concept", "capture", "seed", "U90 SAE", "U90 BSF", "D90 SAE", "D90 BSF", "units", "dimensions",
                     "SAE keeps circle", "BSF keeps circle", "raw circle", "table row"], rows)
    quality = q2["quality"]["per_kind"]
    lines += ["", "Held-out FVU per seed: " + "; ".join(
        f"{KIND_NAME[kind]} {', '.join(_fmt(v) for v in quality[kind]['heldout_fvu_per_seed'])}" for kind in decision_rules.KINDS) + ".",
              "", "## Across training (descriptive)", ""]
    for concept in decision_rules.CONCEPTS:
        shares = decision["descriptive"][concept]["compactness_at_raw_circle_checkpoints"]
        lines += [f"**{CONCEPT_NAME[concept].capitalize()}**: {shares['num_raw_circle_checkpoints']} raw-CIRCLE checkpoints. "
                  f"Units: {shares['counts']['units']}. Dimensions: {shares['counts']['dimensions']}. "
                  f"Neither featurizer reached 90% at {shares['num_checkpoints_where_neither_reached_90_percent']} of them. "
                  f"F raw recomputed from these files: {_fmt(decision['descriptive'][concept]['F_raw_recomputed_from_the_metric_files'])}.", ""]
        rows = []
        by_step = {kind: {p["step"]: p for p in decision["trajectories"][kind][concept]} for kind in decision_rules.KINDS}
        for step in REPORT_STEPS:
            sae, bsf = by_step["batchtopk_sae"][step], by_step["vanilla_bsf"][step]
            rows.append([step, _fmt(sae["heldout_fvu"]), _fmt(bsf["heldout_fvu"]), _fmt(sae["fvu_on_concept_prompts"]),
                         _fmt(bsf["fvu_on_concept_prompts"]), _units(sae["U90_statistical"]), _units(bsf["U90_statistical"]),
                         _fmt(sae["captured_share_statistical_64_units"], 2), _fmt(bsf["captured_share_statistical_64_units"], 2),
                         _fmt(sae["support_stability_statistical"], 2), _fmt(bsf["support_stability_statistical"], 2),
                         _fmt(sae["circle_present_raw"]), _fmt(sae["circle_present_restricted_statistical"]),
                         _fmt(bsf["circle_present_restricted_statistical"])])
        lines += _table(["step", "held-out FVU SAE", "held-out FVU BSF", "prompt FVU SAE", "prompt FVU BSF", "U90 SAE", "U90 BSF",
                         "share in best 64 SAE", "share in best 64 BSF", "support overlap SAE", "support overlap BSF", "raw circle", "SAE circle", "BSF circle"], rows) + [""]
    lines += ["## P5: warm-started chain fit vs cold-started fit at the same checkpoint", ""]
    rows = [[r["step"], KIND_NAME[r["kind"]], _fmt(r["warm_heldout_fvu"]), _fmt(r["cold_heldout_fvu"]),
             _fmt(r["warm_under_trained"]), _units(r["warm_U90_months"]), _units(r["cold_U90_months"]),
             _units(r["warm_U90_days_of_week"]), _units(r["cold_U90_days_of_week"]),
             _fmt(r["warm_circle_restricted_months"]), _fmt(r["cold_circle_restricted_months"])]
            for r in decision["p5_warm_versus_cold"]]
    lines += _table(["step", "featurizer", "FVU warm", "FVU cold", "warm flagged under-trained", "U90 months warm",
                     "U90 months cold", "U90 days warm", "U90 days cold", "months circle warm", "months circle cold"], rows)
    lines += ["", "## P6: null chain (10 refits on the unchanged step-143000 model): range of each number", ""]
    rows = []
    for kind in decision_rules.KINDS:
        for concept in decision_rules.CONCEPTS:
            bands = decision["p6_null_chain_bands"][kind][concept]
            def span(key):
                band = bands[key]
                return "–" if band is None else str(band["values_seen"]) if "values_seen" in band else f"{_fmt(band['min'])} to {_fmt(band['max'])}"
            rows.append([KIND_NAME[kind], CONCEPT_NAME[concept]] + [span(key) for key in decision_rules.NULL_BAND_KEYS])
    lines += _table(["featurizer", "concept", "held-out FVU", "U90", "D90", "support overlap with the start", "θ max (probe plane)",
                     "circle on restricted"], rows)
    lines += ["", "## Reading notes", "",
              "- **U90 hit its ceiling.** From step 512 on, neither featurizer holds 90% of the month or day variance in 64 units, so "
              "U90 is 65 (not reached) for both at every such checkpoint. Every units comparison is therefore a TIE, and every "
              "\"SAE_LEANER\" is 65 x 1 against 65 x 3 dimensions, i.e. the cap times the unit size, not a measured difference. "
              "The pre-registered table row above follows the rule as written; the share of variance in the best 64 units "
              "(descriptive, not pre-registered) is the number that separates the two featurizers.",
              "- **The step-143000 point is a different kind of fit** (30M tokens from a fresh start) from the chain links (5M tokens, "
              "warm-started). The null chain shows the share in the best 64 units rising with every refit on an unchanged model, so "
              "part of any change along the chain near the end of training is refit drift, not a change in the model.",
              "- **Step 19000, days:** a few day prompts have outlier activation norms (up to 230 against about 50), which makes the "
              "prompt FVU dip at that one checkpoint.", ""]
    lines += ["## Choices fixed before the trajectories were read", ""] + [f"- {choice}" for choice in decision["interpretation_choices"]]
    lines += ["", f"Code: commit {provenance['git_commit']} (dirty tree: {provenance['git_tree_dirty']}). "
              f"Pre-registration: `{decision['pre_registration']}`.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--featurizer-results", type=Path, default=REPO_ROOT / "results/featurizers_pythia_160m")
    parser.add_argument("--raw-formation-summary", type=Path,
                        default=REPO_ROOT / "results/pythia_160m_pretraining_calendar_circles/formation_summary.json")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results/featurizers_pythia_160m_decision")
    args = parser.parse_args(argv)

    provenance = collect_run_provenance()
    raw_summary = json.loads(args.raw_formation_summary.read_text())
    steps = [int(step) for step in raw_summary["steps"]]
    raw_formation_steps = {concept: raw_summary["concepts"][concept]["formation_step_F"] for concept in decision_rules.CONCEPTS}
    run_length = int(raw_summary["config"]["consecutive_checkpoints_required"])
    active_blocks = int(json.loads((args.featurizer_results / "sparsity_selection.json").read_text())["selected_active_blocks"])
    fits, metrics = decision_rules.load_records(args.featurizer_results)

    decision = decision_rules.run_decision(fits, metrics, steps, raw_formation_steps, active_blocks, run_length,
                                           COLD_START_STEPS, NUM_NULL_LINKS)
    decision["provenance"] = provenance
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "decision.json").write_text(json.dumps(decision, indent=1, default=str))
    (args.output_dir / "decision.md").write_text(render_report(decision, provenance))
    figures = plot_all(decision, args.output_dir / "figures", MODEL_NAME)
    print(f"wrote {args.output_dir / 'decision.md'} and {len(figures)} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
