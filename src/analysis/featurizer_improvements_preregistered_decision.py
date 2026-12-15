"""The pre-registered decision of pre-registration 08 (docs/preregistration/08_featurizer_training_improvements.md,
section 5): per featurizer family, the best training configuration, and the stage-2 (100M-token) winner.

Pure function of the result files of scripts/train_featurizer_configurations_on_gpt2.py (fits/, manifold_metrics/,
swap_metrics/ under the pre-registration 08 root; reused pre-registration 03 fits under its root) and the gate runs'
raw S at L7 (data/gate_runs/<run>/geometry_metrics_by_checkpoint.jsonl). scripts/decide_featurizer_improvements_outcome.py
is the entry point.

Readouts per configuration (months decide; days are reported):
  (a) compactness: statistical capture PLATEAU (max of the greedy curve to 256 units) and concept-prompt FVU (primary),
      U90 (257 if not reached) and D90 = U90 x unit size, geometric capture alike, PCA and random-dictionary baselines;
  (b) geometry: circle present (C1-C3 of pre-registration 01 A.4) on the raw activations, the full reconstruction and the
      reconstructions restricted to the statistical / geometric S90; PRESERVES = restricted to the statistical S90;
  (c) swap tracking (candidates): S_feat (statistical S90; geometric and full reported) against raw S at the four
      April-August treatment checkpoints and the two month controls; TRACKS iff every treatment's |S_feat - S_raw| is at
      most the control band W = max(TRACK_FLOOR, max over the controls of |S_feat - S_raw|);
  (d) detector selectivity of the capture supports (descriptive).
Decision (per family, candidates only; lexicographic, first difference decides):
  1. PRESERVES; 2. TRACKS; 3. higher statistical capture plateau; 4. lower concept-prompt FVU; 5. smaller D90;
  6. fewer active dimensions; 7. pure OpenWebText before calendar-enriched; 8. configuration id.
Stage 2: the two family winners compared with the same key; the better one is refitted on 100M tokens.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.analysis.gate_preregistered_decision import json_safe, sha256_of_file
from src.featurizers import prereg08_plan as plan

PREREGISTRATION = "docs/preregistration/08_featurizer_training_improvements.md"
PRIMARY_SITE = "blocks.6.hook_resid_post"
TRACK_FLOOR = 0.10  # DECISION AT FREEZE (placeholder): the smallest control band for "tracks the swap"
CONCEPTS = ("months", "days_of_week")
METHODS = ("statistical", "geometric")
SWAP_METHODS = ("statistical", "geometric", "full_reconstruction")
INTERPRETATION_CHOICES = (
    "U90 is 257 when the greedy curve does not reach 90% within 256 units; D90 = U90 x unit size also when censored. "
    "Because U90 is censored for most featurizers (the curve plateaus), the capture plateau and the concept-prompt FVU "
    "rank before D90.",
    "PRESERVES uses the reconstruction restricted to the statistical S90 (the units up to the 90% crossing, or all 256 "
    "selected units when it is not crossed), as in pre-registration 03; a skipped (empty) support does not preserve.",
    "TRACKS: every one of the four treatment checkpoints has |S_feat - S_raw| <= W, with W = max(TRACK_FLOOR, the largest "
    "|S_feat - S_raw| over the two month controls). A readout that could not be computed (empty support, no base plane) "
    "counts as not tracking.",
    "S_raw is the gate's raw S at L7 for the april_august pair at the same checkpoint (geometry_metrics_by_checkpoint.jsonl).",
    "Only the 13 candidates (24 or 48 active dimensions) are ranked; the two 96-dimension references are reported.",
    "Family = SAE (BatchTopK and Matryoshka) or BSF (block size 2 and 3). Stage 2 compares the two family winners with "
    "the same key.",
    "Single featurizer seed (0): 'preserves in >= 2/3 seeds' becomes 'preserves in the single seed'; seeds 1-2 are not "
    "in the budget.",
)


class FeaturizerImprovementsInputError(RuntimeError):
    pass


def _flag(code: str, message: str, **context) -> dict:
    return {"code": code, "message": message, **context}


def _read(path: Path, problems: list, files: list):
    if not path.is_file():
        problems.append(f"missing {path}")
        return None
    files.append(path)
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        problems.append(f"cannot read {path}: {error}")
        return None


# ----------------------------------------------------------------------------------------- readouts

def capped_units(capture: dict) -> int:
    units = capture.get("units_to_threshold")
    return plan.NOT_REACHED_UNITS if units is None else int(units)


def capture_plateau(capture: dict) -> float | None:
    curve = capture.get("variance_curve") or []
    return float(max(curve)) if curve else None


def preserves(geometry: dict, variant: str) -> bool:
    entry = geometry.get(variant, {})
    return bool(entry.get("circle_present")) if "skipped" not in entry else False


def configuration_readouts(config, metrics: dict, fit: dict) -> dict:
    out = {"config_id": config.config_id, "label": config.label, "family": config.family, "kind": config.kind,
           "representation_space": metrics.get("representation_space"), "unit_size": config.unit_size,
           "active_dimensions": config.active_dimensions, "data": config.data, "train_tokens": config.train_tokens,
           "role": config.role, "heldout_fvu": float(fit["heldout_reconstruction"]["fvu"]),
           "dead_fraction": float(fit["heldout_reconstruction"]["dead_fraction"]),
           "under_trained": fit.get("plateau_check", {}).get("under_trained"), "concepts": {}}
    for concept in CONCEPTS:
        payload = metrics[concept]
        row = {"concept_prompt_fvu": float(payload["fvu_on_concept_prompts"]),
               "pca_dimensions_to_threshold": payload["capture"]["pca_dimensions_to_threshold"],
               "random_dictionary_mean_U90": (payload["capture"].get("random_dictionary") or {}).get("mean_units_to_threshold")}
        for method in METHODS:
            capture = payload["capture"][method]
            row[f"plateau_{method}"] = capture_plateau(capture)
            row[f"U90_{method}"] = capped_units(capture)
            row[f"D90_{method}"] = capped_units(capture) * config.unit_size
            row[f"U90_reached_{method}"] = capture.get("units_to_threshold") is not None
        for variant in ("raw", "full_reconstruction", "restricted_to_statistical_support", "restricted_to_geometric_support"):
            row[f"circle_{variant}"] = preserves(payload["geometry"], variant)
        selectivity = metrics.get("detector_selectivity", {})
        for method in METHODS:
            first = selectivity.get(f"{concept}|{method}", {}).get("first_P_units", {})
            row[f"selectivity_median_{method}"] = first.get("median_selectivity")
            row[f"selectivity_distinct_top_values_{method}"] = first.get("distinct_top_values")
        out["concepts"][concept] = row
    out["preserves"] = out["concepts"]["months"]["circle_restricted_to_statistical_support"]
    return out


def swap_tracking(readouts_by_checkpoint: dict, raw_s: dict, method: str = "statistical", floor: float = TRACK_FLOOR) -> dict:
    """readouts_by_checkpoint[(run, step)] = swap_metrics months[method]; raw_s[(run, step)] = gate raw S."""
    rows, missing = [], []
    for checkpoint in plan.swap_checkpoints():
        key = (checkpoint["run"], checkpoint["step"])
        readout = readouts_by_checkpoint.get(key, {})
        s_feat = readout.get("S")
        error = None if s_feat is None or raw_s.get(key) is None else abs(float(s_feat) - float(raw_s[key]))
        if error is None:
            missing.append(key)
        rows.append({"run": key[0], "step": key[1], "role": checkpoint["role"], "S_feat": s_feat, "S_raw": raw_s.get(key),
                     "abs_error": error, "S_per_value": readout.get("S_per_value"), "order_flipped": readout.get("order_flipped"),
                     "R": readout.get("R"), "status": readout.get("status")})
    control_errors = [r["abs_error"] for r in rows if r["role"] == "control" and r["abs_error"] is not None]
    band = max([floor] + control_errors)
    treatment_errors = [r["abs_error"] for r in rows if r["role"] == "treatment"]
    tracks = bool(not missing and all(e is not None and e <= band for e in treatment_errors))
    return {"method": method, "rows": rows, "control_band": band, "track_floor": floor, "tracks": tracks,
            "max_treatment_error": max((e for e in treatment_errors if e is not None), default=None),
            "not_computed": [list(k) for k in missing]}


def ranking_key(readout: dict):
    """Lexicographic: preserves, tracks, higher plateau, lower concept FVU, smaller D90, fewer dims, owt first, id."""
    months = readout["concepts"]["months"]
    plateau = months["plateau_statistical"] if months["plateau_statistical"] is not None else -math.inf
    return (not readout["preserves"], not readout.get("tracks", False), -plateau, months["concept_prompt_fvu"],
            months["D90_statistical"], readout["active_dimensions"], readout["data"] != "owt", readout["config_id"])


def decide_family(readouts: list[dict]) -> dict:
    ranked = sorted(readouts, key=ranking_key)
    best = ranked[0]
    return {"best_config_id": best["config_id"], "best_preserves": best["preserves"], "best_tracks": best.get("tracks", False),
            "ranking": [r["config_id"] for r in ranked],
            "any_preserves": any(r["preserves"] for r in readouts), "any_tracks": any(r.get("tracks") for r in readouts)}


def factor_contrasts(readouts: dict) -> list[dict]:
    """Descriptive one-factor contrasts (months): block size, data, sparsity, Matryoshka, tokens."""
    def pair(name, a, b):
        if a in readouts and b in readouts:
            ra, rb = readouts[a]["concepts"]["months"], readouts[b]["concepts"]["months"]
            return {"factor": name, "a": a, "b": b,
                    "plateau_statistical_b_minus_a": _diff(rb["plateau_statistical"], ra["plateau_statistical"]),
                    "concept_prompt_fvu_b_minus_a": rb["concept_prompt_fvu"] - ra["concept_prompt_fvu"],
                    "preserves": [readouts[a]["preserves"], readouts[b]["preserves"]],
                    "tracks": [readouts[a].get("tracks"), readouts[b].get("tracks")]}
    contrasts = []
    for data in plan.DATA_VARIANTS:
        for dims, (l3, l2) in {24: (8, 12), 48: (16, 24)}.items():
            contrasts.append(pair(f"block size 3 -> 2 ({dims} dims, {data})", f"bsf3_l{l3}_{data}", f"bsf2_l{l2}_{data}"))
    for base in ("sae_k24", "sae_k48", "bsf3_l8", "bsf3_l16", "bsf2_l12", "bsf2_l24"):
        contrasts.append(pair(f"data owt -> cal5 ({base})", f"{base}_owt", f"{base}_cal5"))
    for data in plan.DATA_VARIANTS:
        for low, high in (("sae_k24", "sae_k48"), ("bsf3_l8", "bsf3_l16"), ("bsf2_l12", "bsf2_l24")):
            contrasts.append(pair(f"active dims 24 -> 48 ({low.split('_')[0]}, {data})", f"{low}_{data}", f"{high}_{data}"))
    contrasts.append(pair("BatchTopK -> Matryoshka (k = 48, owt)", "sae_k48_owt", "msae_k48_owt"))
    for config_id in list(readouts):
        if config_id.endswith("_t100m"):
            contrasts.append(pair("tokens 30M -> 100M", config_id.removesuffix("_t100m"), config_id))
    return [c for c in contrasts if c]


def _diff(a, b):
    return None if a is None or b is None else a - b


# ----------------------------------------------------------------------------------------- top level

def raw_s_at_checkpoints(gate_runs_root: Path, problems: list, files: list) -> dict:
    raw = {}
    for checkpoint in plan.swap_checkpoints():
        path = Path(gate_runs_root) / checkpoint["run"] / "geometry_metrics_by_checkpoint.jsonl"
        if not path.is_file():
            problems.append(f"missing {path}")
            continue
        files.append(path)
        records = {int(r["step"]): r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}
        record = records.get(checkpoint["step"])
        if record is None:
            problems.append(f"{path}: no step {checkpoint['step']}")
            continue
        raw[(checkpoint["run"], checkpoint["step"])] = float(record["sites"][PRIMARY_SITE]["months"][plan.SWAP_ARM]["S"])
    return raw


def run_featurizer_improvements_decision(metrics_root: Path, prereg03_root: Path, gate_runs_root: Path,
                                         provenance: dict | None = None) -> dict:
    metrics_root, prereg03_root = Path(metrics_root), Path(prereg03_root)
    problems, files, flags = [], [], []
    configs = plan.configurations()
    stage2 = [c for c in plan.config_by_id().values() if c.train_tokens != plan.BASE_TRAIN_TOKENS
              and (metrics_root / "manifold_metrics" / f"{c.label}.json").exists()]
    readouts, swap_files = {}, {}
    raw_s = raw_s_at_checkpoints(gate_runs_root, problems, files)
    for config in configs + stage2:
        fit_path = (prereg03_root / "fits" / f"{config.reuse_label}.json") if config.reuse_label else metrics_root / "fits" / f"{config.label}.json"
        fit = _read(fit_path, problems, files)
        metrics = _read(metrics_root / "manifold_metrics" / f"{config.label}.json", problems, files)
        if fit is None or metrics is None:
            continue
        if metrics.get("max_units") != plan.MAX_UNITS:
            problems.append(f"manifold_metrics/{config.label}.json: max_units {metrics.get('max_units')} != {plan.MAX_UNITS}")
            continue
        missing_keys = [f"{c}.{k}" for c in CONCEPTS for k in ("capture", "geometry", "fvu_on_concept_prompts") if k not in metrics.get(c, {})]
        if missing_keys:
            problems.append(f"manifold_metrics/{config.label}.json lacks {missing_keys}")
            continue
        readout = configuration_readouts(config, metrics, fit)
        if config.role == "candidate":
            per_method = {}
            for method in SWAP_METHODS:
                by_checkpoint = {}
                for checkpoint in plan.swap_checkpoints():
                    label = plan.link_label(config, checkpoint["run"], checkpoint["step"])
                    swap = swap_files.get(label) or _read(metrics_root / "swap_metrics" / f"{label}.json", problems, files)
                    if swap is None:
                        continue
                    swap_files[label] = swap
                    by_checkpoint[(checkpoint["run"], checkpoint["step"])] = swap["months"][method]
                per_method[method] = swap_tracking(by_checkpoint, raw_s, method)
            readout["swap"] = per_method
            readout["tracks"] = per_method["statistical"]["tracks"]
            if per_method["statistical"]["not_computed"]:
                flags.append(_flag("swap_readout_not_computed", f"{config.config_id}: statistical S_feat missing at "
                                   f"{per_method['statistical']['not_computed']} (counts as not tracking)"))
        readouts[config.config_id] = readout
    if problems:
        raise FeaturizerImprovementsInputError("Refusing to decide: missing or incomplete inputs:\n  " + "\n  ".join(problems))
    candidates = [r for r in readouts.values() if r["role"] == "candidate" and r["train_tokens"] == plan.BASE_TRAIN_TOKENS]
    families = {family: decide_family([r for r in candidates if r["family"] == family]) for family in ("sae", "bsf")}
    for family, decision in families.items():
        if not decision["any_preserves"]:
            flags.append(_flag("no_candidate_preserves", f"{family}: no candidate preserves the month circle"))
        if not decision["any_tracks"]:
            flags.append(_flag("no_candidate_tracks", f"{family}: no candidate tracks the swap within the control band"))
    winners = [readouts[d["best_config_id"]] for d in families.values()]
    overall = sorted(winners, key=ranking_key)[0]["config_id"]
    under = sorted(r["config_id"] for r in readouts.values() if r["under_trained"])
    if under:
        flags.append(_flag("under_trained_fits", f"{len(under)} base fit(s) flagged under-trained", configs=under))
    stage2_readout = next((r for r in readouts.values() if r["train_tokens"] != plan.BASE_TRAIN_TOKENS), None)
    return json_safe({
        "preregistration": PREREGISTRATION, "provenance": provenance or {}, "metrics_root": str(metrics_root),
        "interpretation_choices": list(INTERPRETATION_CHOICES), "track_floor": TRACK_FLOOR,
        "configurations": readouts, "families": families,
        "stage2": {"winner_config_id": overall, "rule": "the better family winner by the same lexicographic key",
                   "run": stage2_readout is not None, "readout": stage2_readout},
        "factor_contrasts": factor_contrasts(readouts),
        "raw_S": [{"run": k[0], "step": k[1], "S_raw": v} for k, v in raw_s.items()],
        "flags": flags, "inputs": [{"path": str(p), "sha256": sha256_of_file(p)} for p in files],
    })


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.{digits}f}"
    return str(value)


def _table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(_fmt(c) for c in row) + " |" for row in rows]


def render_report(result: dict) -> str:
    lines = ["# Pre-registration 08 decision: featurizer training improvements (GPT-2 small, L7)", "",
             f"Pre-registration: {result['preregistration']}. Commit {result['provenance'].get('git_commit', '?')}.", "",
             "## Best configuration per family (candidates; lexicographic key of section 5)", ""]
    lines += _table(["family", "best", "preserves", "tracks", "ranking"],
                    [[f, d["best_config_id"], d["best_preserves"], d["best_tracks"], ", ".join(d["ranking"])] for f, d in result["families"].items()])
    lines += ["", f"Stage 2 (100M tokens): **{result['stage2']['winner_config_id']}** ({result['stage2']['rule']}); "
              f"run: {_fmt(result['stage2']['run'])}.", "", "## Readouts per configuration (months)", ""]
    keys = ("plateau_statistical", "concept_prompt_fvu", "U90_statistical", "D90_statistical", "plateau_geometric",
            "U90_geometric", "circle_raw", "circle_full_reconstruction", "circle_restricted_to_statistical_support",
            "circle_restricted_to_geometric_support", "selectivity_median_statistical", "selectivity_distinct_top_values_statistical")
    for concept in CONCEPTS:
        lines += ["", f"### {concept}", ""]
        lines += _table(["config", "space", "role", "dims", "data", "tokens", "held-out FVU", *keys, "tracks"],
                        [[r["config_id"], r["representation_space"], r["role"], r["active_dimensions"], r["data"], r["train_tokens"],
                          r["heldout_fvu"], *[r["concepts"][concept][k] for k in keys], r.get("tracks")] for r in result["configurations"].values()])
    lines += ["", "## Swap tracking (statistical S90; geometric and full in decision.json)", ""]
    rows = []
    for r in result["configurations"].values():
        if "swap" in r:
            swap = r["swap"]["statistical"]
            rows += [[r["config_id"], row["run"], row["step"], row["role"], row["S_feat"], row["S_raw"], row["abs_error"], swap["control_band"],
                      row["status"]] for row in swap["rows"]]
    lines += _table(["config", "run", "step", "role", "S_feat", "S_raw", "|error|", "control band W", "status"], rows)
    lines += ["", "## Factor contrasts (descriptive, months)", ""]
    lines += _table(["factor", "a", "b", "plateau b - a", "concept FVU b - a", "preserves a/b", "tracks a/b"],
                    [[c["factor"], c["a"], c["b"], c["plateau_statistical_b_minus_a"], c["concept_prompt_fvu_b_minus_a"],
                      "/".join(_fmt(v) for v in c["preserves"]), "/".join(_fmt(v) for v in c["tracks"])] for c in result["factor_contrasts"]])
    lines += ["", "## Flags", ""] + ([f"- **{f['code']}**: {f['message']}" for f in result["flags"]] or ["- none"])
    lines += ["", "## Interpretation choices", ""] + [f"{i}. {c}" for i, c in enumerate(result["interpretation_choices"], 1)]
    lines += ["", "## Inputs (sha256)", ""] + [f"- `{e['path']}` {e['sha256']}" for e in result["inputs"]]
    return "\n".join(lines) + "\n"


def write_outputs(result: dict, output_dir: Path) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, report_path = output_dir / "decision.json", output_dir / "decision_report.md"
    json_path.write_text(json.dumps(result, indent=2))
    report_path.write_text(render_report(result))
    return json_path, report_path
