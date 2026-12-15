"""Pre-registration 04 Amendment 1: the descriptive C3 probe leaves the in-container metric step and is added locally
afterwards from the saved activations (src/analysis/modular_arithmetic_preregistered_decisions.py,
scripts/compute_modular_arithmetic_probe_locally.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.analysis import modular_arithmetic_preregistered_decisions as decisions
from src.analysis.modular_arithmetic_geometry_metrics import CIRCULAR_PROBE_FIELDS, ring_metrics
from src.utils.modular_arithmetic_run_settings import IN_CONTAINER_CIRCULAR_PROBE

REPO_ROOT = Path(__file__).resolve().parents[1]
STEPS = (0, 50, 100, 150)  # anchors: 0, 100 and the final step 150
SITES = np.array(["blocks.0.hook_resid_pre"] + [f"blocks.{i}.hook_resid_post" for i in range(12)])
FAST = dict(rsa_permutations=100, bootstrap_resamples=20)


def _ring_activations(rng, num_prompts, radius):
    angle = 2 * np.pi * np.arange(13) / 13
    basis = np.linalg.qr(rng.normal(size=(32, 2)))[0]
    centres = radius * np.stack([np.cos(angle), np.sin(angle)], axis=1) @ basis.T
    return centres[:, None, :] + 0.3 * rng.normal(size=(13, num_prompts, 32))


def _synthetic_run(directory: Path) -> None:
    rng = np.random.default_rng(0)
    records = []
    for index, step in enumerate(STEPS):
        task = np.stack([_ring_activations(rng, 16, index) for _ in SITES]).astype(np.float32)
        neutral = np.stack([_ring_activations(rng, 24, index) for _ in SITES]).astype(np.float32)
        np.savez(directory / f"geometry_step{step:05d}.npz", site_names=SITES, number_activations=neutral,
                 number_activations_task_context=task)
        records.append({"step": step, "exact_match__trained_facts__test_frames": 0.95,
                        "exact_match__held_out_facts__train_frames__sum_wraps": 0.2,
                        "exact_match__held_out_facts__train_frames__sum_does_not_wrap": 0.3})
    (directory / "behaviour_by_checkpoint.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")


def test_the_container_default_skips_the_probe():
    assert IN_CONTAINER_CIRCULAR_PROBE is False


def test_local_probe_step_adds_the_probe_at_anchors_only_with_the_frozen_values(tmp_path):
    _synthetic_run(tmp_path)
    container = decisions.compute_modular_geometry_metrics_for_run_directory(tmp_path, **FAST)
    for record in container:
        for family in decisions.PROMPT_FAMILIES:
            assert not any(field in record[f"primary_site__{family}"] for field in CIRCULAR_PROBE_FIELDS)
    decision_fields = {r["step"]: {f: (r[f"primary_site__{f}"]["RING_PRESENT"], r[f"primary_site__{f}"]["ring_minus_line"])
                                   for f in decisions.PROMPT_FAMILIES} for r in container}

    updated = decisions.add_circular_probe_to_run_directory(tmp_path)
    on_disk = decisions.read_jsonl(tmp_path / decisions.GEOMETRY_METRICS_FILENAME)
    assert updated == on_disk
    for record in on_disk:
        anchor = record["step"] in (0, 100, 150)
        with np.load(tmp_path / f"geometry_step{record['step']:05d}.npz") as data:
            for family, key in decisions.PROMPT_FAMILIES.items():
                fields = record[f"primary_site__{family}"]
                assert decisions.has_circular_probe(fields) == anchor
                # decision fields untouched
                assert (fields["RING_PRESENT"], fields["ring_minus_line"]) == decision_fields[record["step"]][family]
                if anchor:  # identical to computing the probe inside the metric step (the frozen settings)
                    direct = ring_metrics(data[key][7], circular_probe=True, seed=record["step"], **FAST)
                    for field in CIRCULAR_PROBE_FIELDS:
                        assert fields[field] == pytest.approx(direct[field]) if isinstance(direct[field], float) \
                            else fields[field] == direct[field]


def test_local_probe_step_is_idempotent_and_overwrite_recomputes(tmp_path):
    _synthetic_run(tmp_path)
    decisions.compute_modular_geometry_metrics_for_run_directory(tmp_path, **FAST)
    first = decisions.add_circular_probe_to_run_directory(tmp_path)
    second = decisions.add_circular_probe_to_run_directory(tmp_path)
    assert first == second
    assert decisions.add_circular_probe_to_run_directory(tmp_path, overwrite=True) == first


def test_run_summary_accepts_runs_with_and_without_the_local_probe(tmp_path):
    _synthetic_run(tmp_path)
    behaviour = decisions.read_jsonl(tmp_path / "behaviour_by_checkpoint.jsonl")
    without = decisions.summarize_run(behaviour, decisions.compute_modular_geometry_metrics_for_run_directory(tmp_path, **FAST))
    assert without["final_min_probe_error_degrees"] is None and not without["circular_probe"]["complete"]
    with_probe = decisions.summarize_run(behaviour, decisions.add_circular_probe_to_run_directory(tmp_path))
    assert with_probe["circular_probe"] == {"anchor_steps": [0, 100, 150], "anchor_steps_with_probe": [0, 100, 150],
                                            "complete": True}
    assert with_probe["final_min_probe_error_degrees"] is not None
    for key in ("ring_at_final", "formation_step", "valid", "final_ring_minus_line"):  # decisions do not move
        assert with_probe[key] == without[key]


def test_the_local_script_writes_the_probe_and_the_run_summary(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _synthetic_run(run)
    decisions.compute_modular_geometry_metrics_for_run_directory(run, **FAST)
    empty = tmp_path / "not_a_run"
    empty.mkdir()
    completed = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "compute_modular_arithmetic_probe_locally.py"),
                                str(run), str(empty)], capture_output=True, text=True, cwd=REPO_ROOT, check=True)
    assert "skipping 1 path" in completed.stdout
    summary = json.loads((run / "run_summary.json").read_text())
    assert summary["circular_probe"]["complete"] and summary["final_min_probe_error_degrees"] is not None
