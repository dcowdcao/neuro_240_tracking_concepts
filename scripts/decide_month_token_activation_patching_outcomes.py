"""Pre-registration 16 decision: month-token activation patching on the counterfactual calendar, from the 18 summaries.

  .venv/bin/python scripts/decide_month_token_activation_patching_outcomes.py \
      --results-root results/month_token_activation_patching \
      --config configs/month_token_activation_patching_models.yaml \
      --output-directory results/month_token_activation_patching_decision

Reads <results-root>/<model_label>/patching_summary.json for the 18 models of the config and applies the rules of
src/analysis/month_token_activation_patching_decisions.py (pre-registration 16, sections 6-7). Writes decision.json
and report.md into the output directory. No Modal call.

Exit codes: 0 DECIDED; 1 INVALID (a validity check failed: decision.json and report.md hold the validity table and the
reasons, no Q outcome); 2 REFUSED (a summary is missing, is a smoke test, has another schema version, or does not
match the config: nothing is written).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.analysis import month_token_activation_patching_decisions as d  # noqa: E402

DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "month_token_activation_patching"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "month_token_activation_patching_models.yaml"
DEFAULT_OUTPUT_DIRECTORY = REPO_ROOT / "results" / "month_token_activation_patching_decision"
DASH = "–"


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return DASH
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}" if abs(value) >= 1e-3 or value == 0 else f"{value:.2e}"
    return str(value)


def _signed(value) -> str:
    return DASH if value is None else (f"{value:+.3f}" if isinstance(value, float) else f"{value:+d}")


def _passed(flag: bool) -> str:
    return "pass" if flag else "FAIL"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
            + ["| " + " | ".join(row) + " |" for row in rows])


def _site_header(first: list[str]) -> list[str]:
    return first + list(d.SITE_NAMES)


def _site_values(curve: dict, digits: int = 3) -> list[str]:
    return [_fmt(curve.get(site), digits) for site in d.SITE_NAMES]


def render_validity(decision: dict) -> list[str]:
    rows = []
    for model in decision["models"]:
        check = decision["validity"][model["label"]]
        v1, v2, v3, v4 = check["v1"], check["v2"], check["v3"], check["v4"]
        rows.append([model["label"], _fmt(v1["max_abs_logit_difference"]), _fmt(v1["num_pairs_checked"]),
                     _fmt(v1["whole_L0_embed_num_pairs"]), _passed(v1["passed"]), _fmt(v2["num_changed_answers"]),
                     _fmt(v2["num_pairs_checked"]), _fmt(v2["whole_L12_num_pairs"]), _passed(v2["passed"]),
                     _fmt(v3["cosine_with_committed_raw"], 5), _passed(v3["passed"]),
                     _fmt(v4["fast_path_max_abs_logit_difference"]),
                     _fmt(v4["v1_against_plain_forward_max_abs_logit_difference"]),
                     f"{_fmt(v4['num_top1_mismatches'])} / {_fmt(v4['num_passes_checked'])}", _passed(v4["passed"])])
    return (["## Validity (section 6)", "",
             f"V1: `whole` at L0_embed, max |patched - source logits| <= {d.V1_MAX_ABS_LOGIT_DIFFERENCE:g}. "
             f"V2: `whole` at L12 changes 0 answers. V3: cosine of the per-site raw direction at L7 with the committed "
             f"`raw.pt` >= {d.V3_MIN_COSINE}. V4: the fast patched forward against a plain hooked forward on a sample, "
             f"and V1 against a plain forward, max |logit difference| <= {d.V4_MAX_ABS_LOGIT_DIFFERENCE:g}; top-1 "
             f"mismatches at most {d.V4_MAX_TOP1_MISMATCH_FRACTION:.1%} of the sampled passes. The `whole` pair counts "
             f"are shown next to the pairs each check covered.", ""]
            + _table(["model", "V1 max abs logit diff", "V1 pairs checked", "whole L0_embed pairs", "V1",
                      "V2 changed answers", "V2 pairs checked", "whole L12 pairs", "V2", "V3 cosine", "V3",
                      "V4 fast path max diff", "V4 V1 vs plain forward", "V4 top-1 mismatches / passes", "V4"], rows) + [""])


def render_clean(decision: dict) -> list[str]:
    rows = []
    for model in decision["models"]:
        clean = decision["clean"].get(model["label"]) or {}
        rows.append([model["label"], _fmt(clean.get("num_target_statements")), _fmt(clean.get("em_cf_all")),
                     _fmt(clean.get("em_cf_critical")), _fmt(clean.get("em_cf_april_august_start")),
                     _fmt(clean.get("em_true_april_august_start"))])
    return (["## Unpatched exact match per model (descriptive)", ""]
            + _table(["model", "target statements", "EM_cf all", "EM_cf critical", "EM_cf April/August starts",
                      "EM_true April/August starts"], rows) + [""])


def render_q1(decision: dict) -> list[str]:
    per_model = decision["descriptive"]["per_model"]
    rows = []
    for model in decision["models"]:
        label = model["label"]
        q1 = decision["q1"]["per_model"][label]
        whole_l0 = per_model[label]["answer_breakdown"][d.WHOLE]["L0_embed"]
        rows.append([label, model["group"], str(model["seed"]),
                     f"{_fmt(whole_l0['num_scored'])} / {_fmt(whole_l0['num_pairs'])}",
                     DASH if q1["H"] is None else f"{q1['H']} ({q1['H_site']})"]
                    + _site_values(per_model[label]["ia_whole_by_site"]))
    shift_rows, outcome_rows = [], []
    for source, result in decision["q1"]["e1_vs_baseline"].items():
        for seed, row in result["per_seed"].items():
            shift_rows.append([source, str(seed), _fmt(row["H_e1"]), _fmt(row["H_baseline"]), _signed(row["difference"])])
        outcome_rows.append([source, result["outcome"]])
    return (["## Q1: where the month is read (`whole` patch, all 132 ordered pairs)", "",
             f"H = the last site index with IA_whole >= {d.HANDOFF_IA} ({DASH}: no site meets it). Scored pairs: "
             "pairs where the unpatched model answers both the target and the source prompt correctly.", ""]
            + _table(_site_header(["model", "group", "seed", "scored / pairs", "H"]), rows)
            + ["", f"### E1 against the same-seed `{d.BASELINE_GROUP}` run", ""]
            + _table(["E1 source", "seed", "H E1", "H baseline", "H_E1 - H_baseline"], shift_rows) + [""]
            + _table(["E1 source", "Q1 outcome"], outcome_rows) + [""])


def render_q2(decision: dict) -> list[str]:
    q2 = decision["q2"]
    per_model = decision["descriptive"]["per_model"]
    rows = []
    for model in decision["models"]:
        label = model["label"]
        result = q2["per_model"][label]
        raw_l7 = per_model[label]["answer_breakdown"][d.DIRECTION_RAW][d.DIRECTION_SITE]
        rows.append([model["group"], label, str(model["seed"]), f"{_fmt(raw_l7['num_scored'])} / {_fmt(raw_l7['num_pairs'])}",
                     _fmt(result["band_L7"], 4)] + [_fmt(result["ia_L7"][patch], 4) for patch in d.Q2_DIRECTIONS]
                    + [_fmt(result["uses"][patch]) for patch in d.Q2_DIRECTIONS])
    outcome_rows = [[group] + [f"{q2['outcomes'][group][patch]['outcome']} ({q2['outcomes'][group][patch]['runs_using']}"
                               f"/{q2['outcomes'][group][patch]['runs']})" for patch in d.Q2_DIRECTIONS]
                    for group in d.GROUPS]
    return (["## Q2: the April↔August direction at L7 (April↔August pairs)", "",
             f"Band = the {d.BAND_PERCENTILE:g}th percentile of the {d.NUMBER_OF_RANDOM_DIRECTIONS} random directions' "
             f"IA at {d.DIRECTION_SITE}, per model (`numpy.percentile`, method '{d.BAND_METHOD}', numpy's default linear "
             f"interpolation). A run uses a direction if IA >= {d.DIRECTION_USE_IA} and IA > band. `direction_sae` and "
             "`direction_bsf` are patched at L7 only.", ""]
            + _table(["group", "model", "seed", "scored / pairs (raw, L7)", "band (L7)", "IA raw (L7)", "IA SAE (L7)",
                      "IA BSF (L7)", "raw used", "SAE used", "BSF used"], rows)
            + ["", "### Q2 outcomes (runs using the direction / runs)", ""]
            + _table(["group", "direction_raw (L7)", "direction_sae", "direction_bsf"], outcome_rows)
            + ["", f"> **Limitation, stated in advance (section 8).** {q2['limitation_section_8']}", ""])


def render_q3(decision: dict) -> list[str]:
    rows, outcome_rows = [], []
    for source, result in decision["q3"].items():
        for seed, row in result["per_seed"].items():
            rows.append([source, str(seed), _fmt(row["ia_e1"]), _fmt(row["ia_baseline"]), _signed(row["delta"])])
        outcome_rows.append([source, result["outcome"]])
    return (["## Q3: E1 against its baseline (`direction_raw` at L7)", "",
             f"Delta = IA_direction_raw(L7, E1) - IA_direction_raw(L7, `{d.BASELINE_GROUP}`, same seed); threshold "
             f"±{d.DIRECTION_USE_DIFFERENCE:.2f} in all 3 seeds.", ""]
            + _table(["E1 source", "seed", "IA E1", "IA baseline", "Delta"], rows) + [""]
            + _table(["E1 source", "Q3 outcome"], outcome_rows) + [""])


def render_q4(decision: dict) -> list[str]:
    rows = [[group, ", ".join(decision["q4"][group]["sites_where_ablation_erases_swap"]) or "none"]
            for group in d.GROUPS]
    drop_rows = []
    for model in decision["models"]:
        ablation = decision["descriptive"]["per_model"][model["label"]]["ablation_by_site"]
        drop_rows.append([model["label"]] + [_signed(ablation[site]["em_cf_drop"]) for site in d.SITE_NAMES])
    return (["## Q4 (secondary): ablation of the raw direction (`ablate_raw`, statements starting at April or August)", "",
             f"{d.ABLATION_ERASES_SWAP} at a site if em_cf_clean - em_cf >= {d.ABLATION_DROP:.2f} in every run of the "
             f"group; the other sites are {d.SWAP_NOT_ERASED}.", ""]
            + _table(["group", f"sites with {d.ABLATION_ERASES_SWAP}"], rows)
            + ["", "em_cf_clean - em_cf by site, per model:", ""]
            + _table(_site_header(["model"]), drop_rows) + [""])


def render_descriptive(decision: dict) -> list[str]:
    per_model = decision["descriptive"]["per_model"]
    raw_rows = [[model["label"]] + _site_values(per_model[model["label"]]["ia_direction_raw_by_site"])
                for model in decision["models"]]
    band_rows = [[model["label"]] + _site_values(per_model[model["label"]]["random_band_by_site"])
                 for model in decision["models"]]
    ablation_rows, true_rows, breakdown_rows = [], [], []
    for model in decision["models"]:
        ablation = per_model[model["label"]]["ablation_by_site"]
        clean_cf = ablation["L0_embed"]["em_cf_clean"]
        clean_true = ablation["L0_embed"]["em_true_clean"]
        ablation_rows.append([model["label"], _fmt(clean_cf)] + [_fmt(ablation[site]["em_cf"]) for site in d.SITE_NAMES])
        true_rows.append([model["label"], _fmt(clean_true)] + [_fmt(ablation[site]["em_true"]) for site in d.SITE_NAMES])
        for patch in d.Q2_DIRECTIONS:
            row = per_model[model["label"]]["answer_breakdown"][patch][d.DIRECTION_SITE]
            breakdown_rows.append([model["label"], patch, f"{_fmt(row['num_scored'])} / {_fmt(row['num_pairs'])}"]
                                  + [_fmt(row[field]) for field in d.ANSWER_FIELDS])
    return (["## Descriptive per-site curves", "", "### IA_direction_raw by site (April↔August pairs)", ""]
            + _table(_site_header(["model"]), raw_rows)
            + ["", f"### Random-direction band by site ({d.BAND_PERCENTILE:g}th percentile of "
                   f"{d.NUMBER_OF_RANDOM_DIRECTIONS}; the decision reads L7 only)", ""]
            + _table(_site_header(["model"]), band_rows)
            + ["", "### EM_cf after `ablate_raw` by site (clean: unpatched)", ""]
            + _table(_site_header(["model", "clean"]), ablation_rows)
            + ["", "### EM_true after `ablate_raw` by site (clean: unpatched)", ""]
            + _table(_site_header(["model", "clean"]), true_rows)
            + ["", "### Patched answers at L7, direction patches (fractions of scored pairs)", ""]
            + _table(["model", "patch", "scored / pairs", "T_cf (IA)", "keeps O", "T_true", "R", "other"], breakdown_rows)
            + [""])


def render_undefined(decision: dict) -> list[str]:
    items = decision["undefined_readouts"]
    lines = ["## Undefined readouts", "",
             "Rows whose IA (or, for `ablate_raw`, em_cf_clean - em_cf) is undefined; none of them meets a threshold.", ""]
    if not items:
        return lines + ["None.", ""]
    rows = [[item["model"], item["patch"], item["site"], _fmt(item["random_index"]), _fmt(item["num_scored"])]
            for item in items]
    return lines + _table(["model", "patch", "site", "random index", "num_scored"], rows) + [""]


def render_report(decision: dict) -> str:
    lines = ["# Pre-registration 16: month-token activation patching, pre-registered decisions", "",
             f"Rules: sections 6-7 of `{d.PREREGISTRATION}`; code `{d.DECISION_CODE}`. IA = interchange rate "
             "(`follows_source_cf`): the fraction of scored pairs whose patched answer is T_cf. Site index: L0_embed = 0, "
             f"L1 ... L12 = 1 ... 12. {DASH} = undefined (no scored pairs or no value); an undefined value never meets a "
             "threshold. With 3 seeds, \"all 3\" is a descriptive rule fixed in advance.", "",
             f"**Status: {decision['status']}**", ""]
    lines += render_validity(decision)
    if decision["status"] == d.INVALID:
        lines += ["## Validity failures", ""] + [f"- {reason}" for reason in decision["invalid_reasons"]]
        lines += ["", "A failed validity check stops the analysis (section 6): no Q1-Q4 outcome is reported.", ""]
        return "\n".join(lines)
    lines += render_clean(decision) + render_q1(decision) + render_q2(decision) + render_q3(decision)
    lines += render_q4(decision) + render_descriptive(decision) + render_undefined(decision)
    return "\n".join(lines)


def write_outputs(decision: dict, output_directory: Path) -> tuple[Path, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_directory / "decision.json", output_directory / "report.md"
    json_path.write_text(json.dumps(d.json_safe(decision), indent=2, allow_nan=False))
    report_path.write_text(render_report(decision))
    return json_path, report_path


def print_outcomes(decision: dict) -> None:
    print(f"status: {decision['status']}")
    if decision["status"] == d.INVALID:
        for reason in decision["invalid_reasons"]:
            print(f"  {reason}")
        return
    for source, result in decision["q1"]["e1_vs_baseline"].items():
        print(f"Q1 E1 {source}: {result['outcome']}")
    for group, outcomes in decision["q2"]["outcomes"].items():
        print(f"Q2 {group}: " + ", ".join(f"{patch} {outcome['outcome']}" for patch, outcome in outcomes.items()))
    for source, result in decision["q3"].items():
        print(f"Q3 E1 {source}: {result['outcome']}")
    for group, result in decision["q4"].items():
        print(f"Q4 {group}: {', '.join(result['sites_where_ablation_erases_swap']) or 'none'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args(argv)
    try:
        decision = d.decide_from_files(args.results_root, args.config)
    except d.PatchingDecisionRefused as refusal:
        print("REFUSED: no decision written. Reasons:")
        for reason in refusal.reasons:
            print(f"  - {reason}")
        return 2
    for path in write_outputs(decision, args.output_directory):
        print(f"wrote {path}")
    print_outcomes(decision)
    return 0 if decision["status"] == d.DECIDED else 1


if __name__ == "__main__":
    raise SystemExit(main())
