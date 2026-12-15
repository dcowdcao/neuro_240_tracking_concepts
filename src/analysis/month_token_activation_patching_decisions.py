"""Pre-registration 16 (month-token activation patching on the counterfactual calendar): the pre-registered decisions.

Pure functions over the 18 models' patching_summary.json files (results/month_token_activation_patching/<label>/,
written by the patching runner); scripts/decide_month_token_activation_patching_outcomes.py applies them and writes
results/month_token_activation_patching_decision/. Committed (with tests on synthetic summaries) before any result
existed.

  refusal (no decision)   a config model has no summary; a summary has smoke_test true, schema_version != 1, a model
                          block that does not match its config entry, other site names, or lacks / repeats a row the
                          rules read; the config is not section 2's list (18 models, 6 groups x seeds 0-2)
  validity (section 6)    V1 `whole` at L0_embed reproduces the source logits (max |difference| <= 1e-4); V2 `whole` at
                          L12 changes no answer; V3 the per-site raw direction at L7 has cosine >= 0.999 with raw.pt.
                          Any failure in any model: INVALID, the reasons reported, no Q outcome reported
  Q1 (section 7)          H = the last site index with IA_whole >= 0.5, per model; per E1 source,
                          E1_MOVES_HANDOFF_LATER if H_E1 - H_baseline(same seed) >= 2 in all 3 seeds,
                          E1_MOVES_HANDOFF_EARLIER if <= -2 in all 3, else NO_HANDOFF_SHIFT
  Q2                      band = the 95th percentile of the 20 random directions' IA at L7, per model
                          (numpy.percentile, method "linear", numpy's default interpolation); per group and direction
                          (direction_raw at L7, direction_sae, direction_bsf): USES_THE_DIRECTION if IA >= 0.5 and
                          IA > band in every run of the group, PARTLY in at least one but not all, NOT_USED in none
  Q3                      per E1 source, Delta = IA_direction_raw(L7, E1) - IA_direction_raw(L7, baseline, same seed);
                          E1_REDUCES_DIRECTION_USE if Delta <= -0.30 in all 3 seeds, E1_INCREASES_DIRECTION_USE if
                          >= +0.30 in all 3, else NO_DIFFERENCE
  Q4                      per group and site, ABLATION_ERASES_SWAP if em_cf_clean - em_cf (`ablate_raw`) >= 0.30 in
                          every run of the group, else SWAP_NOT_ERASED; the list of erasing sites is the decision

IA (the interchange rate, section 5) = follows_source_cf, the fraction of scored pairs whose patched answer is T_cf.
An IA is undefined when num_scored is 0 (or missing) or follows_source_cf is null / not finite; an undefined IA (or
ablation readout) never meets a threshold, and every one is listed in the decision. Fraction thresholds carry a 1e-9
tolerance (float rounding at the edges, as in pre-registration 12's decision code); "above the band" is strict
(IA > band + 1e-9). V1 and V3 are compared literally. Site index: L0_embed = 0, L1 ... L12 = 1 ... 12.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

PREREGISTRATION = "docs/preregistration/16_month_token_activation_patching_on_the_counterfactual_calendar.md"
DECISION_CODE = "src/analysis/month_token_activation_patching_decisions.py"
SUMMARY_FILENAME = "patching_summary.json"
SCHEMA_VERSION = 1
NUMBER_OF_MODELS = 18

SITE_NAMES = ("L0_embed",) + tuple(f"L{k}" for k in range(1, 13))
DIRECTION_SITE = "L7"  # Q2's band and direction patch, Q3's Delta, V3
SEEDS = (0, 1, 2)
E1_SOURCES = ("raw", "sae", "bsf")
BASELINE_GROUP = "prereg12_baseline"
E1_GROUP_BY_SOURCE = {source: f"prereg12_e1_{source}" for source in E1_SOURCES}
GROUPS = ("prereg09_lora16", "prereg09_full", BASELINE_GROUP, *E1_GROUP_BY_SOURCE.values())

WHOLE = "whole"
DIRECTION_RAW = "direction_raw"
DIRECTION_SAE = "direction_sae"
DIRECTION_BSF = "direction_bsf"
DIRECTION_RANDOM = "direction_random"
ABLATE_RAW = "ablate_raw"
Q2_DIRECTIONS = (DIRECTION_RAW, DIRECTION_SAE, DIRECTION_BSF)
NUMBER_OF_RANDOM_DIRECTIONS = 20
ANSWER_FIELDS = ("follows_source_cf", "keeps_original", "follows_source_true", "real_answer_for_target", "other")
ABLATION_FIELDS = ("em_cf", "em_true", "em_cf_clean", "em_true_clean")

V1_MAX_ABS_LOGIT_DIFFERENCE = 1e-4
V3_MIN_COSINE = 0.999
# V4 (section 6, added before the freeze 2026-12-14): the fast patched forward against a plain hooked forward.
V4_MAX_ABS_LOGIT_DIFFERENCE = 1e-3
V4_MAX_TOP1_MISMATCH_FRACTION = 0.001
HANDOFF_IA = 0.5
HANDOFF_SHIFT = 2
DIRECTION_USE_IA = 0.5
BAND_PERCENTILE = 95.0
BAND_METHOD = "linear"  # numpy.percentile's default
DIRECTION_USE_DIFFERENCE = 0.30  # pre-registration 12's effect size
ABLATION_DROP = 0.30
TOLERANCE = 1e-9

DECIDED, INVALID = "DECIDED", "INVALID"
E1_MOVES_HANDOFF_LATER, E1_MOVES_HANDOFF_EARLIER, NO_HANDOFF_SHIFT = (
    "E1_MOVES_HANDOFF_LATER", "E1_MOVES_HANDOFF_EARLIER", "NO_HANDOFF_SHIFT")
USES_THE_DIRECTION, PARTLY, NOT_USED = "USES_THE_DIRECTION", "PARTLY", "NOT_USED"
E1_REDUCES_DIRECTION_USE, E1_INCREASES_DIRECTION_USE, NO_DIFFERENCE = (
    "E1_REDUCES_DIRECTION_USE", "E1_INCREASES_DIRECTION_USE", "NO_DIFFERENCE")
ABLATION_ERASES_SWAP, SWAP_NOT_ERASED = "ABLATION_ERASES_SWAP", "SWAP_NOT_ERASED"

LIMITATION_APRIL_AUGUST_PAIRS = (
    "The April↔August pairs cannot separate two readings. In the swapped calendar August sits in April's real slot, "
    "so T_cf for M′ = August equals R for M = April (and the reverse), for every count and direction. A direction "
    "patch that gives T_cf means either \"the model read the swapped-in month\" or \"the patch undid the swap, so the "
    "model fell back to the real calendar for M\". Both mean the direction carries April-versus-August information "
    "that the answer uses. The `whole` patch on the other 130 pairs does not have this problem. "
    "(Pre-registration 16, section 8.)")

RowKey = tuple[str, str, "int | None"]


class PatchingDecisionRefused(Exception):
    """The inputs are not the pre-registered final inputs: no decision is made."""

    def __init__(self, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def site_index(site: str) -> int:
    return SITE_NAMES.index(site)


def _finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _whole_number(value) -> bool:
    return _finite_number(value) and float(value) == int(value)


# ----------------------------------------------------------------------------------------- config and summaries

def load_model_entries(config_path: str | Path) -> list[dict]:
    """The models of configs/month_token_activation_patching_models.yaml, in config order."""
    config = yaml.safe_load(Path(config_path).read_text())
    return [dict(model) for model in config["models"]]


def config_problems(entries: list[dict]) -> list[str]:
    """Section 2: 18 models, the six groups with seeds 0, 1, 2 each, e1_source set only (and correctly) on E1 groups."""
    problems = []
    if len(entries) != NUMBER_OF_MODELS:
        problems.append(f"config lists {len(entries)} models, not {NUMBER_OF_MODELS}")
    labels = [entry.get("label") for entry in entries]
    duplicates = sorted({label for label in labels if labels.count(label) > 1}, key=str)
    if duplicates:
        problems.append(f"config repeats labels {duplicates}")
    for group in GROUPS:
        seeds = sorted(entry.get("seed") for entry in entries if entry.get("group") == group)
        if seeds != list(SEEDS):
            problems.append(f"config group {group} has seeds {seeds}, not {list(SEEDS)}")
    expected_source = {group: source for source, group in E1_GROUP_BY_SOURCE.items()}
    for entry in entries:
        if entry.get("group") not in GROUPS:
            problems.append(f"config model {entry.get('label')} has unknown group {entry.get('group')!r}")
        elif entry.get("e1_source") != expected_source.get(entry["group"]):
            problems.append(f"config model {entry.get('label')} has e1_source {entry.get('e1_source')!r}, "
                            f"not {expected_source.get(entry['group'])!r}")
    return problems


def load_patching_summaries(results_root: str | Path, labels: list[str]) -> dict[str, dict]:
    """<results_root>/<label>/patching_summary.json for every label that has one (a missing one is a refusal later)."""
    summaries, unreadable = {}, []
    for label in labels:
        path = Path(results_root) / label / SUMMARY_FILENAME
        if not path.exists():
            continue
        try:
            summaries[label] = json.loads(path.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            unreadable.append(f"{label}: {path} is not valid JSON ({error})")
    if unreadable:
        raise PatchingDecisionRefused(unreadable)
    return summaries


def row_key(row: dict) -> RowKey:
    patch = row.get("patch")
    return patch, row.get("site"), row.get("random_index") if patch == DIRECTION_RANDOM else None


def required_row_keys() -> list[RowKey]:
    """Section 4: every row the rules (and the descriptive curves) read."""
    keys: list[RowKey] = [(WHOLE, site, None) for site in SITE_NAMES]
    keys += [(DIRECTION_RAW, site, None) for site in SITE_NAMES]
    keys += [(DIRECTION_RANDOM, site, index) for site in SITE_NAMES for index in range(NUMBER_OF_RANDOM_DIRECTIONS)]
    keys += [(DIRECTION_SAE, DIRECTION_SITE, None), (DIRECTION_BSF, DIRECTION_SITE, None)]
    keys += [(ABLATE_RAW, site, None) for site in SITE_NAMES]
    return keys


def index_rows(summary: dict) -> dict[RowKey, dict]:
    """Rows by (patch, site, random_index); random_index is kept only for direction_random. Raises on a repeat."""
    rows: dict[RowKey, dict] = {}
    for row in summary.get("rows") or []:
        key = row_key(row)
        if key in rows:
            raise ValueError(f"row {key} appears more than once")
        rows[key] = row
    return rows


def summary_problems(entry: dict, summary: dict) -> list[str]:
    """Reasons this summary cannot be decided on (empty list: it can)."""
    problems = []
    if summary.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version is {summary.get('schema_version')!r}, not {SCHEMA_VERSION}")
    if summary.get("smoke_test") is not False:
        problems.append(f"smoke_test is {summary.get('smoke_test')!r} (only a full run with smoke_test false is decided on)")
    model = summary.get("model") or {}
    for field in ("label", "group", "seed", "e1_source", "run_name", "step"):
        if model.get(field) != entry.get(field):
            problems.append(f"model.{field} is {model.get(field)!r}, the config says {entry.get(field)!r}")
    if list(summary.get("site_names") or []) != list(SITE_NAMES):
        problems.append(f"site_names are {summary.get('site_names')!r}, not {list(SITE_NAMES)}")
    try:
        rows = index_rows(summary)
    except ValueError as error:
        problems.append(str(error))
        return problems
    missing = [key for key in required_row_keys() if key not in rows]
    if missing:
        shown = ", ".join(str(key) for key in missing[:5]) + (f" and {len(missing) - 5} more" if len(missing) > 5 else "")
        problems.append(f"{len(missing)} required rows are missing: {shown}")
    return problems


def refusal_reasons(entries: list[dict], summaries: dict[str, dict]) -> list[str]:
    reasons = config_problems(entries)
    for entry in entries:
        label = entry.get("label")
        if label not in summaries:
            reasons.append(f"{label}: no {SUMMARY_FILENAME}")
            continue
        reasons += [f"{label}: {problem}" for problem in summary_problems(entry, summaries[label])]
    return reasons


# ----------------------------------------------------------------------------------------- readouts

def interchange_rate(row: dict | None) -> float | None:
    """IA = follows_source_cf; None (undefined) without scored pairs or without a finite value."""
    if row is None or not _finite_number(row.get("num_scored")) or row["num_scored"] <= 0:
        return None
    value = row.get("follows_source_cf")
    return float(value) if _finite_number(value) else None


def ablation_drop(row: dict | None) -> float | None:
    """em_cf_clean - em_cf of an ablate_raw row (positive: the ablation lowered swap accuracy); None if undefined."""
    if row is None or not (_finite_number(row.get("em_cf")) and _finite_number(row.get("em_cf_clean"))):
        return None
    return float(row["em_cf_clean"]) - float(row["em_cf"])


def interchange_rate_by_site(rows: dict[RowKey, dict], patch: str) -> dict[str, float | None]:
    return {site: interchange_rate(rows.get((patch, site, None))) for site in SITE_NAMES}


def random_interchange_rates(rows: dict[RowKey, dict], site: str) -> list[float | None]:
    return [interchange_rate(rows.get((DIRECTION_RANDOM, site, index))) for index in range(NUMBER_OF_RANDOM_DIRECTIONS)]


def random_direction_band(random_rates: list[float | None]) -> float | None:
    """Q2's band: the 95th percentile (numpy, linear interpolation) of the 20 random directions' IA; None unless all
    20 are defined."""
    if len(random_rates) != NUMBER_OF_RANDOM_DIRECTIONS or any(rate is None for rate in random_rates):
        return None
    return float(np.percentile(np.asarray(random_rates, dtype=float), BAND_PERCENTILE, method=BAND_METHOD))


def _optional_float(value) -> float | None:
    return float(value) if _finite_number(value) else None


# ----------------------------------------------------------------------------------------- validity (section 6)

def validity_checks(summary: dict) -> dict:
    """V1-V3 for one model. A missing or non-finite value fails its check; so does a check run on 0 pairs, and a
    V1 / V2 check that did not cover every pair of the `whole` row at its site (section 6: "on every pair")."""
    validity = summary.get("validity") or {}
    rows = index_rows(summary)
    failures = []
    whole_l0, whole_l12 = rows.get((WHOLE, "L0_embed", None)) or {}, rows.get((WHOLE, "L12", None)) or {}

    v1_value = validity.get("v1_l0_whole_max_abs_logit_difference")
    v1_pairs = validity.get("v1_num_pairs_checked")
    v1_ran = _whole_number(v1_pairs) and v1_pairs > 0 and v1_pairs == whole_l0.get("num_pairs")
    v1_passed = v1_ran and _finite_number(v1_value) and v1_value <= V1_MAX_ABS_LOGIT_DIFFERENCE
    if not v1_ran:
        failures.append(f"V1 checked on {v1_pairs!r} pairs (needs every pair of whole at L0_embed: "
                        f"{whole_l0.get('num_pairs')!r})")
    elif not v1_passed:
        failures.append(f"V1 max |logit difference| at L0_embed (whole) is {v1_value!r}, above {V1_MAX_ABS_LOGIT_DIFFERENCE}"
                        if _finite_number(v1_value) else f"V1 max |logit difference| is {v1_value!r} (not a number)")

    v2_changed = validity.get("v2_l12_whole_num_changed_answers")
    v2_pairs = validity.get("v2_num_pairs_checked")
    v2_ran = _whole_number(v2_pairs) and v2_pairs > 0 and v2_pairs == whole_l12.get("num_pairs")
    v2_passed = v2_ran and _whole_number(v2_changed) and v2_changed == 0
    if not v2_ran:
        failures.append(f"V2 checked on {v2_pairs!r} pairs (needs every pair of whole at L12: "
                        f"{whole_l12.get('num_pairs')!r})")
    elif not v2_passed:
        failures.append(f"V2 whole at L12 changed {v2_changed!r} answers (must be 0)")

    v3_cosine = validity.get("v3_raw_l7_cosine_with_committed")
    v3_passed = _finite_number(v3_cosine) and v3_cosine >= V3_MIN_COSINE
    if not v3_passed:
        failures.append(f"V3 cosine of the L7 raw direction with raw.pt is {v3_cosine!r}, below {V3_MIN_COSINE}"
                        if _finite_number(v3_cosine) else f"V3 cosine is {v3_cosine!r} (not a number)")

    v4_fast = validity.get("fast_path_check_max_abs_logit_difference")
    v4_plain_v1 = validity.get("v1_against_plain_forward_max_abs_logit_difference")
    v4_mismatches = validity.get("fast_path_check_num_top1_mismatches")
    v4_passes = validity.get("fast_path_check_num_passes_checked")
    v4_ran = _whole_number(v4_passes) and v4_passes > 0 and _whole_number(v4_mismatches)
    v4_passed = (v4_ran and _finite_number(v4_fast) and v4_fast <= V4_MAX_ABS_LOGIT_DIFFERENCE
                 and _finite_number(v4_plain_v1) and v4_plain_v1 <= V4_MAX_ABS_LOGIT_DIFFERENCE
                 and v4_mismatches <= V4_MAX_TOP1_MISMATCH_FRACTION * v4_passes)
    if not v4_passed:
        failures.append(f"V4 fast path vs plain forward: max |logit difference| {v4_fast!r}, V1 vs plain forward "
                        f"{v4_plain_v1!r} (both must be <= {V4_MAX_ABS_LOGIT_DIFFERENCE}); top-1 mismatches "
                        f"{v4_mismatches!r} of {v4_passes!r} passes (at most {V4_MAX_TOP1_MISMATCH_FRACTION:.1%})")

    return {
        "v1": {"max_abs_logit_difference": _optional_float(v1_value), "num_pairs_checked": v1_pairs,
               "whole_L0_embed_num_pairs": whole_l0.get("num_pairs"), "passed": bool(v1_passed)},
        "v2": {"num_changed_answers": v2_changed, "num_pairs_checked": v2_pairs,
               "whole_L12_num_pairs": whole_l12.get("num_pairs"), "passed": bool(v2_passed)},
        "v3": {"cosine_with_committed_raw": _optional_float(v3_cosine), "passed": bool(v3_passed)},
        "v4": {"fast_path_max_abs_logit_difference": _optional_float(v4_fast),
               "v1_against_plain_forward_max_abs_logit_difference": _optional_float(v4_plain_v1),
               "num_top1_mismatches": v4_mismatches, "num_passes_checked": v4_passes, "passed": bool(v4_passed)},
        "passed": bool(v1_passed and v2_passed and v3_passed and v4_passed),
        "failures": failures,
    }


# ----------------------------------------------------------------------------------------- Q1

def handoff_site_index(rate_by_site: dict[str, float | None]) -> int | None:
    """H: the last (highest-index) site with IA_whole >= 0.5; None if no site meets it. Undefined IAs do not meet it."""
    meeting = [site_index(site) for site in SITE_NAMES
               if rate_by_site.get(site) is not None and rate_by_site[site] >= HANDOFF_IA - TOLERANCE]
    return max(meeting) if meeting else None


def classify_handoff_shift(differences: dict[int, int | None]) -> str:
    """H_E1 - H_baseline per seed; a shift needs a defined difference in all 3 seeds, all on the same side by >= 2."""
    values = [differences.get(seed) for seed in SEEDS]
    if any(value is None for value in values):
        return NO_HANDOFF_SHIFT
    if all(value >= HANDOFF_SHIFT for value in values):
        return E1_MOVES_HANDOFF_LATER
    if all(value <= -HANDOFF_SHIFT for value in values):
        return E1_MOVES_HANDOFF_EARLIER
    return NO_HANDOFF_SHIFT


# ----------------------------------------------------------------------------------------- Q2

def direction_used(rate: float | None, band: float | None) -> bool:
    """One run: IA >= 0.5 and strictly above its random-direction band (an undefined IA or band: not used)."""
    return (rate is not None and band is not None and rate >= DIRECTION_USE_IA - TOLERANCE
            and rate > band + TOLERANCE)


def classify_direction_use(used_by_run: list[bool]) -> str:
    count = sum(bool(used) for used in used_by_run)
    if used_by_run and count == len(used_by_run):
        return USES_THE_DIRECTION
    return PARTLY if count >= 1 else NOT_USED


# ----------------------------------------------------------------------------------------- Q3

def classify_direction_use_change(deltas: dict[int, float | None]) -> str:
    values = [deltas.get(seed) for seed in SEEDS]
    if any(value is None for value in values):
        return NO_DIFFERENCE
    if all(value <= -DIRECTION_USE_DIFFERENCE + TOLERANCE for value in values):
        return E1_REDUCES_DIRECTION_USE
    if all(value >= DIRECTION_USE_DIFFERENCE - TOLERANCE for value in values):
        return E1_INCREASES_DIRECTION_USE
    return NO_DIFFERENCE


# ----------------------------------------------------------------------------------------- Q4

def ablation_erases_swap(drops_by_run: list[float | None]) -> bool:
    return bool(drops_by_run) and all(drop is not None and drop >= ABLATION_DROP - TOLERANCE for drop in drops_by_run)


# ----------------------------------------------------------------------------------------- per-model readouts

def model_readouts(summary: dict) -> dict:
    """Every per-model number the decisions and the descriptive curves use."""
    rows = index_rows(summary)
    random_rates = {site: random_interchange_rates(rows, site) for site in SITE_NAMES}
    ablation = {}
    for site in SITE_NAMES:
        row = rows[(ABLATE_RAW, site, None)]
        ablation[site] = {field: _optional_float(row.get(field)) for field in ABLATION_FIELDS}
        ablation[site]["em_cf_drop"] = ablation_drop(row)
        ablation[site]["num_scored"] = row.get("num_scored")
    breakdown = {}
    for patch, sites in ((WHOLE, SITE_NAMES), (DIRECTION_RAW, SITE_NAMES), (DIRECTION_SAE, (DIRECTION_SITE,)),
                         (DIRECTION_BSF, (DIRECTION_SITE,))):
        breakdown[patch] = {}
        for site in sites:
            row = rows[(patch, site, None)]
            breakdown[patch][site] = {"num_pairs": row.get("num_pairs"), "num_scored": row.get("num_scored"),
                                      **{field: _optional_float(row.get(field)) for field in ANSWER_FIELDS}}
    return {
        "ia_whole_by_site": interchange_rate_by_site(rows, WHOLE),
        "ia_direction_raw_by_site": interchange_rate_by_site(rows, DIRECTION_RAW),
        "ia_direction_at_L7": {patch: interchange_rate(rows[(patch, DIRECTION_SITE, None)]) for patch in Q2_DIRECTIONS},
        "random_ia_L7": random_rates[DIRECTION_SITE],
        "random_band_by_site": {site: random_direction_band(random_rates[site]) for site in SITE_NAMES},
        "ablation_by_site": ablation,
        "answer_breakdown": breakdown,
    }


def undefined_readouts(label: str, summary: dict) -> list[dict]:
    """Every row the rules read whose IA (or, for ablate_raw, em_cf_clean - em_cf) is undefined."""
    found, required = [], set(required_row_keys())
    for key, row in index_rows(summary).items():
        patch, site, random_index = key
        if key not in required:
            continue
        undefined = ablation_drop(row) is None if patch == ABLATE_RAW else interchange_rate(row) is None
        if undefined:
            found.append({"model": label, "patch": patch, "site": site, "random_index": random_index,
                          "num_scored": row.get("num_scored"), "follows_source_cf": row.get("follows_source_cf"),
                          "em_cf": row.get("em_cf"), "em_cf_clean": row.get("em_cf_clean")})
    return found


def _seed_mean(values: list[float | None]) -> float | None:
    """Descriptive: the mean over the 3 seeds, None unless all 3 are defined."""
    return float(np.mean(values)) if values and all(value is not None for value in values) else None


# ----------------------------------------------------------------------------------------- the decision

def rules_record() -> dict:
    return {
        "site_index": {site: site_index(site) for site in SITE_NAMES},
        "v1_max_abs_logit_difference": V1_MAX_ABS_LOGIT_DIFFERENCE, "v2_num_changed_answers": 0,
        "v3_min_cosine": V3_MIN_COSINE,
        "v4_max_abs_logit_difference": V4_MAX_ABS_LOGIT_DIFFERENCE,
        "v4_max_top1_mismatch_fraction": V4_MAX_TOP1_MISMATCH_FRACTION,
        "q1": f"H = the last site index with IA_whole >= {HANDOFF_IA}; E1 vs the same-seed baseline: >= +{HANDOFF_SHIFT} "
              f"in all 3 seeds -> {E1_MOVES_HANDOFF_LATER}, <= -{HANDOFF_SHIFT} in all 3 -> {E1_MOVES_HANDOFF_EARLIER}, "
              f"else {NO_HANDOFF_SHIFT}",
        "q2_band": f"per model, numpy.percentile(the {NUMBER_OF_RANDOM_DIRECTIONS} random directions' IA at "
                   f"{DIRECTION_SITE}, q={BAND_PERCENTILE:g}, method='{BAND_METHOD}') (numpy's default linear "
                   f"interpolation); undefined unless all {NUMBER_OF_RANDOM_DIRECTIONS} IAs are defined",
        "q2": f"a run uses a direction if IA >= {DIRECTION_USE_IA} and IA > band; every run of the group -> "
              f"{USES_THE_DIRECTION}, at least one -> {PARTLY}, none -> {NOT_USED}",
        "q3": f"Delta = IA_direction_raw({DIRECTION_SITE}, E1) - IA_direction_raw({DIRECTION_SITE}, baseline, same seed); "
              f"<= -{DIRECTION_USE_DIFFERENCE} in all 3 -> {E1_REDUCES_DIRECTION_USE}, >= +{DIRECTION_USE_DIFFERENCE} "
              f"in all 3 -> {E1_INCREASES_DIRECTION_USE}, else {NO_DIFFERENCE}",
        "q4": f"per group and site, em_cf_clean - em_cf (ablate_raw) >= {ABLATION_DROP} in every run -> "
              f"{ABLATION_ERASES_SWAP}, else {SWAP_NOT_ERASED}",
        "undefined": "an IA is undefined if num_scored is 0 / missing or follows_source_cf is null / not finite; an "
                     "undefined IA, band, difference or ablation readout never meets a threshold",
        "tolerance_on_fraction_thresholds": TOLERANCE,
        "seed_mean": "descriptive only; the mean over the 3 seeds, undefined unless all 3 are defined",
    }


def decide_month_token_patching(entries: list[dict], summaries: dict[str, dict]) -> dict:
    """Sections 6-7 on the 18 summaries. Raises PatchingDecisionRefused if the inputs are not the final inputs."""
    reasons = refusal_reasons(entries, summaries)
    if reasons:
        raise PatchingDecisionRefused(reasons)
    labels = [entry["label"] for entry in entries]
    entry_by_label = {entry["label"]: entry for entry in entries}
    label_by_group_seed = {(entry["group"], entry["seed"]): entry["label"] for entry in entries}
    validity = {label: validity_checks(summaries[label]) for label in labels}
    invalid_reasons = [f"{label}: {failure}" for label in labels for failure in validity[label]["failures"]]
    decision = {
        "preregistration": PREREGISTRATION, "decision_code": DECISION_CODE, "rules": rules_record(),
        "models": [{field: entry.get(field) for field in ("label", "group", "seed", "e1_source", "run_name", "step")}
                   for entry in entries],
        "validity": validity,
        "clean": {label: summaries[label].get("clean") for label in labels},
    }
    if invalid_reasons:
        return {**decision, "status": INVALID, "invalid_reasons": invalid_reasons, "q1": None, "q2": None, "q3": None,
                "q4": None, "descriptive": None, "undefined_readouts": None}

    readouts = {label: model_readouts(summaries[label]) for label in labels}

    # Q1
    handoff = {label: handoff_site_index(readouts[label]["ia_whole_by_site"]) for label in labels}
    q1_per_model = {label: {"group": entry_by_label[label]["group"], "seed": entry_by_label[label]["seed"],
                            "H": handoff[label], "H_site": None if handoff[label] is None else SITE_NAMES[handoff[label]],
                            "sites_with_undefined_ia_whole": [site for site, rate in readouts[label]["ia_whole_by_site"].items()
                                                              if rate is None]}
                    for label in labels}
    q1_e1 = {}
    for source, group in E1_GROUP_BY_SOURCE.items():
        per_seed = {}
        for seed in SEEDS:
            e1_label, baseline_label = label_by_group_seed[(group, seed)], label_by_group_seed[(BASELINE_GROUP, seed)]
            h_e1, h_baseline = handoff[e1_label], handoff[baseline_label]
            per_seed[seed] = {"e1_model": e1_label, "baseline_model": baseline_label, "H_e1": h_e1,
                              "H_baseline": h_baseline,
                              "difference": None if h_e1 is None or h_baseline is None else h_e1 - h_baseline}
        q1_e1[source] = {"per_seed": per_seed,
                         "outcome": classify_handoff_shift({seed: row["difference"] for seed, row in per_seed.items()})}

    # Q2
    q2_per_model = {}
    for label in labels:
        band = readouts[label]["random_band_by_site"][DIRECTION_SITE]
        rates = readouts[label]["ia_direction_at_L7"]
        q2_per_model[label] = {"group": entry_by_label[label]["group"], "seed": entry_by_label[label]["seed"],
                               "band_L7": band, "random_ia_L7": readouts[label]["random_ia_L7"], "ia_L7": rates,
                               "uses": {patch: direction_used(rates[patch], band) for patch in Q2_DIRECTIONS}}
    q2_outcomes = {}
    for group in GROUPS:
        group_labels = [label_by_group_seed[(group, seed)] for seed in SEEDS]
        q2_outcomes[group] = {}
        for patch in Q2_DIRECTIONS:
            used = [q2_per_model[label]["uses"][patch] for label in group_labels]
            q2_outcomes[group][patch] = {"outcome": classify_direction_use(used), "runs_using": sum(used),
                                         "runs": len(used)}

    # Q3
    q3 = {}
    for source, group in E1_GROUP_BY_SOURCE.items():
        per_seed = {}
        for seed in SEEDS:
            e1_label, baseline_label = label_by_group_seed[(group, seed)], label_by_group_seed[(BASELINE_GROUP, seed)]
            e1_rate = readouts[e1_label]["ia_direction_at_L7"][DIRECTION_RAW]
            baseline_rate = readouts[baseline_label]["ia_direction_at_L7"][DIRECTION_RAW]
            per_seed[seed] = {"e1_model": e1_label, "baseline_model": baseline_label, "ia_e1": e1_rate,
                              "ia_baseline": baseline_rate,
                              "delta": None if e1_rate is None or baseline_rate is None else e1_rate - baseline_rate}
        q3[source] = {"per_seed": per_seed,
                      "outcome": classify_direction_use_change({seed: row["delta"] for seed, row in per_seed.items()})}

    # Q4
    q4 = {}
    for group in GROUPS:
        group_labels = [label_by_group_seed[(group, seed)] for seed in SEEDS]
        per_site = {}
        for site in SITE_NAMES:
            drops = {label: readouts[label]["ablation_by_site"][site]["em_cf_drop"] for label in group_labels}
            per_site[site] = {"em_cf_drop_by_model": drops,
                              "outcome": ABLATION_ERASES_SWAP if ablation_erases_swap(list(drops.values()))
                              else SWAP_NOT_ERASED}
        q4[group] = {"sites_where_ablation_erases_swap": [site for site in SITE_NAMES
                                                           if per_site[site]["outcome"] == ABLATION_ERASES_SWAP],
                     "per_site": per_site}

    # descriptive curves (per model and seed means per group)
    per_model = {label: {"group": entry_by_label[label]["group"], "seed": entry_by_label[label]["seed"],
                         **readouts[label]} for label in labels}
    group_means = {}
    for group in GROUPS:
        group_labels = [label_by_group_seed[(group, seed)] for seed in SEEDS]
        group_means[group] = {
            curve: {site: _seed_mean([readouts[label][curve][site] for label in group_labels]) for site in SITE_NAMES}
            for curve in ("ia_whole_by_site", "ia_direction_raw_by_site", "random_band_by_site")}
        for field in ("em_cf", "em_cf_clean", "em_true", "em_true_clean"):
            group_means[group][f"ablation_{field}_by_site"] = {
                site: _seed_mean([readouts[label]["ablation_by_site"][site][field] for label in group_labels])
                for site in SITE_NAMES}

    return {**decision, "status": DECIDED, "invalid_reasons": [],
            "q1": {"per_model": q1_per_model, "e1_vs_baseline": q1_e1},
            "q2": {"per_model": q2_per_model, "outcomes": q2_outcomes,
                   "limitation_section_8": LIMITATION_APRIL_AUGUST_PAIRS},
            "q3": q3, "q4": q4,
            "descriptive": {"per_model": per_model, "group_seed_means": group_means},
            "undefined_readouts": [item for label in labels for item in undefined_readouts(label, summaries[label])]}


def decide_from_files(results_root: str | Path, config_path: str | Path) -> dict:
    """Load the config and the summaries, then decide (raises PatchingDecisionRefused)."""
    entries = load_model_entries(config_path)
    summaries = load_patching_summaries(results_root, [entry.get("label") for entry in entries])
    return decide_month_token_patching(entries, summaries)


def json_safe(value):
    """Recursively replace non-finite floats with None and numpy scalars with Python ones (strict JSON)."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
