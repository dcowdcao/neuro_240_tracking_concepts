"""Build the data files of the Manifold Trajectory Explorer page (results/manifold_explorer/) from the JSON exports.

Rounds coordinates to 3 decimals and writes data/index.json + data/<experiment>/<run>.json for the seven tabs:
gate (pre-registration 01), gate_dense_timing (09), board (02), board_map_forcing (07), board_distance_supervision
(14), modular_arithmetic (04), board_lora_gpt2 (10). The board_distance_supervision files (54 runs) keep fewer
pictures than the other board tabs, to stay within the artifact host's publish limit: see
``keep_board_distance_supervision_pictures``. Also data/gate_featurizer_space/<space>/<run>.json: the first tab's seed-0 runs seen through
the SAE (sae_batchtopk) and the BSF (bsf_vanilla) of pre-registration 03, listed in index.json under
"gate_featurizer_space".
Also data/pythia_pretraining/<concept>.json (pre-registrations 05 and 06): Pythia-160m at all 154 public pretraining
checkpoints, one file per concept, with the raw geometry at the five pictured layers and the L7 SAE / BSF numbers
merged into the per-checkpoint metrics; and data/pythia_pretraining_featurizer_space/<space>/<concept>.json, the same
checkpoints seen through the SAE and the BSF fitted at each one (months and days).
Each published data file must stay under 15 MB; the script refuses (exit 1) if one does not. Descriptive only.

Usage: .venv/bin/python scripts/build_manifold_explorer_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "results/manifold_trajectories"
OUTPUT = REPO_ROOT / "results/manifold_explorer/data"
# tab order of the page; data in data/<experiment>/
EXPERIMENTS = ("gate", "gate_dense_timing", "board", "board_map_forcing", "board_distance_supervision", "modular_arithmetic",
               "board_lora_gpt2")
# Pre-registration 14 has 54 runs; with every picture of a map-forcing file (3 layers x PCA / MDS / UMAP x 2-D / 3-D,
# about 1.3 MB a run) the tab would be about 69 MB, more than one publish call of the artifact host takes (64 MB).
# Kept: every method in 2-D and 3-D at the embedding (the pre-registered site), and PCA in 2-D and 3-D at the two
# later layers. Dropped: MDS and UMAP at the two later layers. No checkpoint is dropped; same 3-decimal rounding.
BOARD_DISTANCE_SUPERVISION_EXPERIMENT = "board_distance_supervision"
BOARD_DISTANCE_SUPERVISION_SITE_WITH_EVERY_METHOD = "blocks.0.hook_resid_pre"
BOARD_DISTANCE_SUPERVISION_METHODS_AT_OTHER_SITES = ("pca",)
FEATURIZER_SPACE_EXPERIMENT = "gate_featurizer_space"  # data/gate_featurizer_space/<space>/<run>.json
# featurizer-space data folder -> the tab it belongs to (pre-registration 03 chains; pre-registration 11 dense links)
FEATURIZER_SPACE_EXPERIMENTS = {FEATURIZER_SPACE_EXPERIMENT: "gate", "gate_dense_timing_featurizer_space": "gate_dense_timing",
                                "board_map_forcing_featurizer_space": "board_map_forcing"}  # + pre-reg 03 Amendment 2
FEATURIZER_SPACES = ("sae_batchtopk", "bsf_vanilla")
MAX_FILE_BYTES = 15_000_000
# Pythia-160m pretraining tab: one file per concept (not per run); sources of the merged metrics
PYTHIA_EXPERIMENT = "pythia_pretraining"
PYTHIA_TRAJECTORIES_NAME = "pythia_160m_pretraining_calendar_circles"  # under SOURCE
PYTHIA_RAW_GEOMETRY = REPO_ROOT / "results/pythia_160m_pretraining_calendar_circles/geometry_metrics_by_checkpoint.jsonl"
PYTHIA_FEATURIZER_RESULTS = REPO_ROOT / "results/featurizers_pythia_160m"
PYTHIA_FEATURIZER_KINDS = {"sae": "batchtopk_sae", "bsf": "vanilla_bsf"}
PYTHIA_FINAL_STEP = 143000
# the Pythia tab seen through the SAE / BSF: data/pythia_pretraining_featurizer_space/<space>/<concept>.json
PYTHIA_FEATURIZER_SPACE_EXPERIMENT = "pythia_pretraining_featurizer_space"
PYTHIA_FEATURIZER_SPACE_TRAJECTORIES_NAME = "pythia_160m_featurizer_space"  # under SOURCE


def _round(value, decimals=3):
    if isinstance(value, float):
        return round(value, decimals)
    if isinstance(value, list):
        return [_round(v, decimals) for v in value]
    if isinstance(value, dict):
        return {k: _round(v, decimals) for k, v in value.items()}
    return value


def keep_board_distance_supervision_pictures(payload: dict) -> dict:
    """The payload with only the pictures the tab publishes (see the size note above); everything else unchanged.
    ``methods_by_site`` tells the page which panes have a picture at each layer."""
    kept, methods_by_site = {}, {site: [] for site in payload["sites"]}
    for key, value in payload["embeddings"].items():
        site, method = key.split("|")[:2]
        if site == BOARD_DISTANCE_SUPERVISION_SITE_WITH_EVERY_METHOD or method in BOARD_DISTANCE_SUPERVISION_METHODS_AT_OTHER_SITES:
            kept[key] = value
            if method not in methods_by_site[site]:
                methods_by_site[site].append(method)
    return {**payload, "embeddings": kept, "methods_by_site": methods_by_site}


def index_entry(experiment: str, payload: dict) -> dict:
    entry = {"run": payload["run"], "seed": payload["seed"], "steps": len(payload["steps"])}
    if experiment in ("gate", "gate_dense_timing"):
        entry.update(condition=payload["condition"], target=payload["target"],
                     concepts=list(payload["concepts"]), best_step=payload.get("best_step"))
    elif experiment == "modular_arithmetic":
        summary = payload.get("summary") or {}
        entry.update(arm=payload["arm"], method=payload["method"], formation_step=summary.get("formation_step"),
                     accuracy_step=summary.get("accuracy_step"))
    else:  # board, board_map_forcing, board_distance_supervision, board_lora_gpt2 (which also has a fine-tuning method)
        entry.update(topology=payload["topology"], formation_step=payload.get("formation_step"),
                     accuracy_step=payload.get("accuracy_step"))
        if "method" in payload:
            entry["method"] = payload["method"]
        if experiment == BOARD_DISTANCE_SUPERVISION_EXPERIMENT:  # run = <topology>__<metric>__<arm>__seed<k>
            entry.update(metric=payload["metric"], arm=payload["arm"])
    return entry


def _pythia_featurizer_label(step: int, kind: str, active_blocks: int) -> str:
    if step == PYTHIA_FINAL_STEP:
        return f"step{step}__{kind}__l{active_blocks}__seed0"
    return f"chain__step{step:06d}__{kind}"


def _pythia_featurizer_point(step: int, kind: str, concept: str, active_blocks: int) -> dict | None:
    """L7 numbers of the SAE / BSF fitted at this checkpoint (pre-registration 06); None if the concept was not measured."""
    label = _pythia_featurizer_label(step, kind, active_blocks)
    metrics = json.loads((PYTHIA_FEATURIZER_RESULTS / "manifold_metrics" / f"{label}.json").read_text())
    if concept not in metrics:
        return None
    fit = json.loads((PYTHIA_FEATURIZER_RESULTS / "fits" / f"{label}.json").read_text())
    selected = metrics[concept]["geometry"]["restricted_to_statistical_support"]
    heldout_fvu = fit["heldout_reconstruction"]["fvu"]
    return {"rho_cyclic": selected["rho_cyclic"], "rho_linear": selected["rho_linear"],
            "probe_error_degrees": selected["c3_mean_angular_error_degrees"], "circle_present": selected["circle_present"],
            "share_of_variance_in_best_64_units": metrics[concept]["capture"]["statistical"]["variance_curve"][63],
            "heldout_fvu": heldout_fvu, "concept_prompt_fvu": metrics[concept]["fvu_on_concept_prompts"],
            "fit_valid": heldout_fvu <= 0.20 and fit.get("plateau_check", {}).get("under_trained") is not True}


def build_pythia_pretraining() -> tuple[list[dict], int, list[str]]:
    """data/pythia_pretraining/<concept>.json: the trajectory export plus per-layer raw geometry and the L7 SAE / BSF."""
    trajectories = sorted((SOURCE / PYTHIA_TRAJECTORIES_NAME).glob("*.json"))
    if not trajectories:  # nothing exported under this SOURCE (e.g. a test's temporary tree)
        return [], 0, []
    (OUTPUT / PYTHIA_EXPERIMENT).mkdir(parents=True, exist_ok=True)
    raw_by_step = {record["step"]: record for record in map(json.loads, PYTHIA_RAW_GEOMETRY.read_text().splitlines())}
    active_blocks = json.loads((PYTHIA_FEATURIZER_RESULTS / "sparsity_selection.json").read_text())["selected_active_blocks"]
    entries, total_size, too_large = [], 0, []
    for path in trajectories:
        payload = json.loads(path.read_text())
        concept = payload["concept"]
        for step, metrics in zip(payload["steps"], payload["metrics"]):
            sites = raw_by_step[step]["concepts"][concept]["sites"]
            metrics["by_site"] = {site: {"rho_cyclic": sites[site]["rho_cyclic"], "rho_linear": sites[site]["rho_linear"],
                                         "probe_error_degrees": sites[site]["c3_mean_angular_error_degrees"]}
                                  for site in payload["centroid_site_labels"]}
            tests = sites[payload["primary_site_label"]]["tests"]
            metrics.update({key: tests[key] for key in ("passes_c1", "passes_c2", "passes_c3")})
            featurizers = {name: _pythia_featurizer_point(step, kind, concept, active_blocks)
                           for name, kind in PYTHIA_FEATURIZER_KINDS.items()}
            if all(point is not None for point in featurizers.values()):
                metrics["featurizers"] = featurizers
        payload = _round({**payload, "run": concept, "seed": 0})
        target = OUTPUT / PYTHIA_EXPERIMENT / path.name
        target.write_text(json.dumps(payload, separators=(",", ":")))
        size = target.stat().st_size
        total_size += size
        if size > MAX_FILE_BYTES:
            too_large.append(f"{target} ({size / 1e6:.1f} MB)")
        entries.append({"run": concept, "seed": 0, "steps": len(payload["steps"]), "concept": concept,
                        "formation_step": payload["formation_step"], "behaviour_step": payload["behaviour_step"]})
    return entries, total_size, too_large


def build_pythia_featurizer_space() -> tuple[list[dict], int, list[str]]:
    """The Pythia tab's SAE / BSF pictures; the per-checkpoint metrics are copied from the raw-activation file."""
    entries, total_size, too_large = [], 0, []
    for space in FEATURIZER_SPACES:
        for path in sorted((SOURCE / PYTHIA_FEATURIZER_SPACE_TRAJECTORIES_NAME / space).glob("*.json")):
            payload = json.loads(path.read_text())
            if payload.get("activation_space") != space:
                raise ValueError(f"{path}: activation_space {payload.get('activation_space')!r} is not {space!r}")
            raw = json.loads((OUTPUT / PYTHIA_EXPERIMENT / path.name).read_text())
            if raw["steps"] != payload["steps"]:
                raise ValueError(f"{path}: checkpoints differ from the raw-activation file")
            payload = _round({**payload, "metrics": raw["metrics"], "run": payload["concept"], "seed": 0})
            target = OUTPUT / PYTHIA_FEATURIZER_SPACE_EXPERIMENT / space / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(payload, separators=(",", ":")))
            size = target.stat().st_size
            total_size += size
            if size > MAX_FILE_BYTES:
                too_large.append(f"{target} ({size / 1e6:.1f} MB)")
            entries.append({"run": payload["concept"], "seed": 0, "steps": len(payload["steps"]),
                            "concept": payload["concept"], "space": space})
    return entries, total_size, too_large


def main() -> int:
    index = {experiment: [] for experiment in EXPERIMENTS}
    sizes = {experiment: 0 for experiment in EXPERIMENTS}
    too_large = []
    for experiment in EXPERIMENTS:
        (OUTPUT / experiment).mkdir(parents=True, exist_ok=True)
        for path in sorted((SOURCE / experiment).glob("*.json")):
            payload = _round(json.loads(path.read_text()))
            if experiment == BOARD_DISTANCE_SUPERVISION_EXPERIMENT:
                payload = keep_board_distance_supervision_pictures(payload)
            target = OUTPUT / experiment / path.name
            target.write_text(json.dumps(payload, separators=(",", ":")))
            size = target.stat().st_size
            sizes[experiment] += size
            if size > MAX_FILE_BYTES:
                too_large.append(f"{target} ({size / 1e6:.1f} MB)")
            index[experiment].append(index_entry(experiment, payload))
    for folder, tab in FEATURIZER_SPACE_EXPERIMENTS.items():
        index[folder], sizes[folder] = [], 0
        for space in FEATURIZER_SPACES:
            (OUTPUT / folder / space).mkdir(parents=True, exist_ok=True)
            for path in sorted((SOURCE / folder / space).glob("*.json")):
                payload = _round(json.loads(path.read_text()))
                if payload.get("activation_space") != space:
                    raise ValueError(f"{path}: activation_space {payload.get('activation_space')!r} is not {space!r}")
                target = OUTPUT / folder / space / path.name
                target.write_text(json.dumps(payload, separators=(",", ":")))
                size = target.stat().st_size
                sizes[folder] += size
                if size > MAX_FILE_BYTES:
                    too_large.append(f"{target} ({size / 1e6:.1f} MB)")
                index[folder].append({**index_entry(tab, payload), "space": space})
    index[PYTHIA_EXPERIMENT], sizes[PYTHIA_EXPERIMENT], pythia_too_large = build_pythia_pretraining()
    too_large += pythia_too_large
    (index[PYTHIA_FEATURIZER_SPACE_EXPERIMENT], sizes[PYTHIA_FEATURIZER_SPACE_EXPERIMENT],
     pythia_space_too_large) = build_pythia_featurizer_space()
    too_large += pythia_space_too_large
    (OUTPUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    total = sum(p.stat().st_size for p in OUTPUT.rglob("*.json"))
    largest = max(OUTPUT.rglob("*.json"), key=lambda p: p.stat().st_size)
    counts = ", ".join(f"{len(index[e])} {e} ({sizes[e] / 1e6:.1f} MB)" for e in (*EXPERIMENTS, *FEATURIZER_SPACE_EXPERIMENTS, PYTHIA_EXPERIMENT,
                                                                                PYTHIA_FEATURIZER_SPACE_EXPERIMENT))
    print(f"[explorer-data] wrote {OUTPUT}: {counts}; total {total / 1e6:.1f} MB; largest file "
          f"{largest.relative_to(OUTPUT)} ({largest.stat().st_size / 1e6:.2f} MB)", flush=True)
    if too_large:
        print("[explorer-data] REFUSED: data files over 15 MB:\n  " + "\n  ".join(too_large), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
