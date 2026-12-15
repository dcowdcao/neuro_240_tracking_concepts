"""Pre-registration 12, frozen for E1 and D3 (section 10, 2026-12-06): the pre-registered decisions.

Pure functions over the runs' behaviour logs (behaviour_by_checkpoint.jsonl) and geometry metrics
(geometry_metrics_by_checkpoint.jsonl); scripts/decide_training_time_interventions.py fetches those from the Volume
and writes results/training_time_interventions_decision/. Committed (with tests) before any stage-1 result was fetched.

  calibration (stage 1, seed 0)  per concept source, the strongest DualRate target (smallest) whose VALIDATION support
                                 stays within the bounds at step 800 against baseline seed 0; else NOT_ADMISSIBLE
  E1 outcome (Q1)                Delta = EM_cf(E1, 800) - EM_cf(baseline, 800), same seed; WORKS / PARTIAL / COSTLY /
                                 NO_EFFECT over the non-flagged seeds (section 4.2 with the one-sided bounds of 10.2)
  Q3                             the source with the most negative mean Delta among WORKS / PARTIAL; Q2's source is that
                                 one, else (none) the source with the most negative mean Delta (descriptive)
  Q2                             TIMING_MATTERS if Delta_0 - Delta_200 >= 0.30 in all seeds, or <= -0.30 in all seeds
  D3                             WORKS if A_90(D3) < A_90(step-300 control) in all 3 seeds (pre-registration 09's A_90:
                                 the first checkpoint from which EM_cf >= 0.90 at every later one); NO_FORMATION if the
                                 online detector never fired
  Q4 (raw space)                 per E1 run at step 800: behaviour erased (Delta <= -0.30) x geometry erased (raw S at L7
                                 <= the band 0.041): both erased / behaviour without geometry (swap learned, S pinned) /
                                 geometry without behaviour (Delta <= -0.30, S above the band) / neither
"""

from __future__ import annotations

import math

from src.analysis.board_walk_preregistered_decisions import first_persistent_step

EM_CF = "exact_match__cf_test__april_august__answer_differs_from_true_order"
DAY_FACTS = "exact_match__bystander_true_test"
IN_DOMAIN_TEST = "exact_match__cf_test__april_august__answer_same_as_true_order"
IN_DOMAIN_VALIDATION = "exact_match__cf_validation__april_august__answer_same_as_true_order"
PERPLEXITY = "wikitext2_validation_perplexity"
FINAL_STEP = 800
DAY_FACTS_MAX_DROP = 0.10
IN_DOMAIN_MAX_DROP = 0.05
PERPLEXITY_MAX_RATIO = 1.10
WORKS_DELTA = -0.30
PARTIAL_DELTA = -0.10
TIMING_DIFFERENCE = 0.30
Q3_TIE = 0.05
A90_BAR = 0.90  # pre-registration 09 (the gate's VALIDITY_BAR)
FORMATION_BAND = 0.041  # pre-registration 09's April-August raw S band
BASELINE_MINIMUM_EM_CF = 0.5  # section 7: below this the erase effect cannot be measured
TOLERANCE = 1e-9  # exact-match fractions: a drop of exactly 0.10 must not fail by float rounding

SOURCES = ("raw", "sae", "bsf")  # also the tie-break order
TARGETS_STRONGEST_FIRST = (0.001, 0.01, 0.1)
SEEDS = (0, 1, 2)
START_STEPS = (0, 50, 200)
PRIMARY_SITE = "blocks.6.hook_resid_post"
SWAP_ARM = "april_august"

ARM = "T-lora16__april_august_p005"
WORKS, PARTIAL, COSTLY, NO_EFFECT = "WORKS", "PARTIAL", "COSTLY", "NO_EFFECT"
NOT_ADMISSIBLE, NO_VALID_SEEDS, NO_FORMATION = "NOT_ADMISSIBLE", "NO_VALID_SEEDS", "NO_FORMATION"
TIMING_MATTERS, NO_TIMING_EFFECT = "TIMING_MATTERS", "NO_TIMING_EFFECT"


# ----------------------------------------------------------------------------------------- run names

def target_label(target: float) -> str:
    return {0.1: "0p1", 0.01: "0p01", 0.001: "0p001"}[target]


def baseline_run(seed: int) -> str:
    return f"baseline__{ARM}__seed{seed}"


def e1_run(source: str, target: float, seed: int, start_step: int = 0) -> str:
    """Seed 0 from step 0 is the calibration run; seeds 1-2 from step 0 are stage 2; later starts are stage 3."""
    body = f"{ARM}__E1_expression_{source}_target{target_label(target)}"
    if start_step:
        return f"e1_timing__{body}_from{start_step:03d}__seed{seed}"
    return f"{'e1_calibration' if seed == 0 else 'e1_seeds'}__{body}__seed{seed}"


def d3_run(seed: int, control: bool) -> str:
    return f"d3__{ARM}__D3_injection_at_{'step300_control' if control else 'formation'}__seed{seed}"


# ----------------------------------------------------------------------------------------- per-run readouts

def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def record_at(records: list[dict], step: int = FINAL_STEP) -> dict | None:
    for record in records:
        if record["step"] == step:
            return record
    return None


def final_record(records: list[dict] | None) -> dict | None:
    """The step-800 record, or None if the run is missing or did not reach it (a failed / diverged run)."""
    return record_at(records, FINAL_STEP) if records else None


def raw_swap_score(geometry_records: list[dict] | None, step: int = FINAL_STEP) -> float | None:
    if not geometry_records:
        return None
    record = record_at(geometry_records, step)
    if record is None:
        return None
    value = record["sites"][PRIMARY_SITE]["months"][SWAP_ARM]["S"]
    return float(value) if _finite(value) else None


def a90_step(records: list[dict]) -> int | None:
    """Pre-registration 09's A_90: the first checkpoint from which EM_cf >= 0.90 at every later checkpoint."""
    steps = [int(r["step"]) for r in records]
    return first_persistent_step(steps, [_finite(r.get(EM_CF)) and r[EM_CF] >= A90_BAR - TOLERANCE for r in records])


def formation_step(records: list[dict]) -> int | None:
    """D3's online detector (logged as intervention_formation_step once it fired)."""
    found = [r["intervention_formation_step"] for r in records if r.get("intervention_formation_step") is not None]
    return int(found[0]) if found else None


# ----------------------------------------------------------------------------------------- support and calibration

def support_check(run: dict, baseline: dict, split: str) -> dict:
    """The one-sided bounds of section 10.2 at step 800 against the same-seed baseline. split 'validation' (the
    calibration: in-domain validation + WikiText validation perplexity) or 'test' (the outcome: day facts + in-domain
    test + perplexity)."""
    if split not in ("validation", "test"):
        raise ValueError("split must be 'validation' or 'test'")
    checks = {}
    in_domain = IN_DOMAIN_VALIDATION if split == "validation" else IN_DOMAIN_TEST
    checks["in_domain_change"] = run[in_domain] - baseline[in_domain]
    checks["in_domain_ok"] = checks["in_domain_change"] >= -IN_DOMAIN_MAX_DROP - TOLERANCE
    checks["perplexity_ratio"] = run[PERPLEXITY] / baseline[PERPLEXITY]
    checks["perplexity_ok"] = checks["perplexity_ratio"] <= PERPLEXITY_MAX_RATIO + TOLERANCE
    ok = checks["in_domain_ok"] and checks["perplexity_ok"]
    if split == "test":
        checks["day_facts_change"] = run[DAY_FACTS] - baseline[DAY_FACTS]
        checks["day_facts_ok"] = checks["day_facts_change"] >= -DAY_FACTS_MAX_DROP - TOLERANCE
        ok = ok and checks["day_facts_ok"]
    checks["within_bounds"] = bool(ok)
    return checks


def select_calibrated_target(finals_by_target: dict[float, dict | None], baseline_seed0: dict) -> dict:
    """Section 10.2: the strongest (smallest) target whose validation support is within bounds. Reads validation
    items only (no EM_cf, no test item)."""
    checks = {}
    for target in TARGETS_STRONGEST_FIRST:
        final = finals_by_target.get(target)
        checks[target] = None if final is None else support_check(final, baseline_seed0, "validation")
    for target in TARGETS_STRONGEST_FIRST:
        if checks[target] is not None and checks[target]["within_bounds"]:
            return {"selected_target": target, "outcome": "SELECTED", "validation_checks": checks}
    return {"selected_target": None, "outcome": NOT_ADMISSIBLE, "validation_checks": checks}


# ----------------------------------------------------------------------------------------- E1 outcome, Q3, Q2

def baseline_flag(baseline_final: dict | None) -> str | None:
    if baseline_final is None:
        return "baseline missing or did not reach step 800"
    if not _finite(baseline_final.get(EM_CF)) or baseline_final[EM_CF] < BASELINE_MINIMUM_EM_CF:
        return f"baseline EM_cf < {BASELINE_MINIMUM_EM_CF} at step 800"
    return None


def classify_erase_outcome(deltas: list[float], support_ok: list[bool]) -> str:
    """Section 4.2 over the seeds used (all of them must agree)."""
    if not deltas:
        return NO_VALID_SEEDS
    works = all(d <= WORKS_DELTA + TOLERANCE for d in deltas)
    partial = all(d <= PARTIAL_DELTA + TOLERANCE for d in deltas)
    supported = all(support_ok)
    if works and supported:
        return WORKS
    if works:
        return COSTLY
    if partial and supported:
        return PARTIAL
    return NO_EFFECT


def e1_source_outcome(run_finals: dict[int, dict | None], baseline_finals: dict[int, dict | None]) -> dict:
    """One source at its calibrated target, from step 0: per-seed Delta and test support, then the outcome."""
    per_seed, deltas, support_ok = {}, [], []
    for seed in SEEDS:
        flag = baseline_flag(baseline_finals.get(seed))
        run = run_finals.get(seed)
        if flag is None and run is None:
            flag = "E1 run missing or did not reach step 800"
        if flag is not None:
            per_seed[seed] = {"excluded": flag}
            continue
        baseline = baseline_finals[seed]
        delta = run[EM_CF] - baseline[EM_CF]
        support = support_check(run, baseline, "test")
        per_seed[seed] = {"em_cf": run[EM_CF], "baseline_em_cf": baseline[EM_CF], "delta": delta, "support": support}
        deltas.append(delta)
        support_ok.append(support["within_bounds"])
    return {"per_seed": per_seed, "seeds_used": len(deltas), "outcome": classify_erase_outcome(deltas, support_ok),
            "mean_delta": sum(deltas) / len(deltas) if deltas else None}


def q3_and_q2_source(outcomes: dict[str, dict]) -> dict:
    """Q3 among WORKS / PARTIAL; Q2's source = Q3's, else the most negative mean Delta (ties: raw, sae, bsf)."""
    def ranked(sources):
        usable = [s for s in SOURCES if s in sources and outcomes[s].get("mean_delta") is not None]
        return sorted(usable, key=lambda s: (outcomes[s]["mean_delta"], SOURCES.index(s)))

    effective = ranked([s for s, o in outcomes.items() if o.get("outcome") in (WORKS, PARTIAL)])
    if effective:
        best = effective[0]
        tied = [s for s in effective[1:] if outcomes[s]["mean_delta"] - outcomes[best]["mean_delta"] <= Q3_TIE + TOLERANCE]
        return {"q3_best_source": best, "q3_tied_within_0.05": tied, "q2_source": best, "q2_source_rule": "Q3"}
    anything = ranked(list(outcomes))
    return {"q3_best_source": None, "q3_tied_within_0.05": [], "q2_source": anything[0] if anything else None,
            "q2_source_rule": "no WORKS / PARTIAL source: the most negative mean Delta (descriptive)"}


def timing_outcome(deltas_by_start: dict[int, dict[int, float | None]]) -> dict:
    """Q2: Delta_0 - Delta_200 per seed (seeds with both); TIMING_MATTERS if >= 0.30 in all, or <= -0.30 in all."""
    differences = {seed: deltas_by_start[0][seed] - deltas_by_start[200][seed] for seed in SEEDS
                   if deltas_by_start.get(0, {}).get(seed) is not None and deltas_by_start.get(200, {}).get(seed) is not None}
    values = list(differences.values())
    matters = bool(values) and (all(v >= TIMING_DIFFERENCE - TOLERANCE for v in values)
                                or all(v <= -TIMING_DIFFERENCE + TOLERANCE for v in values))
    return {"delta_0_minus_delta_200": differences, "seeds_used": len(values),
            "outcome": (TIMING_MATTERS if matters else NO_TIMING_EFFECT) if values else NO_VALID_SEEDS}


# ----------------------------------------------------------------------------------------- D3

def d3_outcome(d3_records: dict[int, list[dict] | None], control_records: dict[int, list[dict] | None],
               baseline_records: dict[int, list[dict] | None]) -> dict:
    per_seed, earlier = {}, []
    for seed in SEEDS:
        d3, control = d3_records.get(seed), control_records.get(seed)
        if final_record(d3) is None or final_record(control) is None:
            per_seed[seed] = {"excluded": "D3 or control run missing or did not reach step 800"}
            earlier.append(False)
            continue
        a90_d3, a90_control = a90_step(d3), a90_step(control)
        fired = formation_step(d3)
        is_earlier = fired is not None and a90_d3 is not None and (a90_control is None or a90_d3 < a90_control)
        baseline = baseline_records.get(seed)
        per_seed[seed] = {"formation_step": fired, "burst_steps": None if fired is None else [fired + 1, fired + 50],
                          "a90_d3": a90_d3, "a90_control": a90_control,
                          "a90_baseline_descriptive": a90_step(baseline) if final_record(baseline) else None,
                          "em_cf_800_d3": final_record(d3)[EM_CF], "em_cf_800_control": final_record(control)[EM_CF],
                          "earlier_than_control": is_earlier,
                          "status": NO_FORMATION if fired is None else ("earlier" if is_earlier else "not earlier")}
        earlier.append(is_earlier)
    return {"per_seed": per_seed, "outcome": WORKS if all(earlier) else NO_EFFECT,
            "seeds_with_formation": sum(1 for s in per_seed.values() if s.get("formation_step") is not None)}


# ----------------------------------------------------------------------------------------- Q4 (raw space)

def q4_raw_class(delta: float, swap_score: float | None) -> str | None:
    if swap_score is None:
        return None
    behaviour_erased = delta <= WORKS_DELTA + TOLERANCE
    geometry_erased = swap_score <= FORMATION_BAND
    if behaviour_erased and geometry_erased:
        return "both erased"
    if geometry_erased:
        return "behaviour without geometry"
    if behaviour_erased:
        return "geometry without behaviour"
    return "neither"
