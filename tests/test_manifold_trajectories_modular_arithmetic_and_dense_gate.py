"""Tests for the mod-13 (pre-registration 04) and dense-checkpoint gate (pre-registration 09) manifold trajectories:
export, layer-7 slicing of the dense geometry files, explorer index entries and a tiny mod-13 video."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from src.analysis.manifold_trajectory_export import (  # noqa: E402
    MODULAR_SITES,
    export_gate_run,
    export_modular_arithmetic_run,
    line_order_edges,
    ring_order_edges,
)
from src.analysis.manifold_trajectory_videos import modular_value_colors  # noqa: E402

SITE_NAMES = ["blocks.0.hook_resid_pre", "blocks.0.hook_resid_post"] + [f"blocks.{k}.hook_resid_post" for k in range(1, 12)]


def test_ring_and_line_orders():
    ring, line = ring_order_edges(), line_order_edges()
    assert len(ring) == 13 and ring[-1] == [12, 0]  # the wrap closes the ring
    assert line == ring[:-1]  # plain-addition order: the same path without the wrap
    assert sorted(value for edge in ring for value in edge) == sorted(list(range(13)) * 2)


def test_modular_value_colors_are_cyclic_and_distinct():
    colors = modular_value_colors(13)
    assert colors.shape == (13, 3)
    assert len({tuple(np.round(c, 6)) for c in colors}) == 13
    gaps = np.linalg.norm(np.diff(np.vstack([colors, colors[:1]]), axis=0), axis=1)
    assert gaps[-1] < 2 * gaps[:-1].mean()  # 12 -> 0 is as close as any neighbouring pair


def _geometry_record(step: int, ring_minus_line: float) -> dict:
    site_record = {"rho_ring_by_step_size": {"1": 0.5, "2": 0.1}, "max_ring_rho": 0.5, "best_ring_step_size_rsa": 1,
                   "rho_number_line": 0.5 - ring_minus_line, "ring_minus_line": ring_minus_line,
                   "wrap_closure_ratio": 1.5}
    return {"step": step, "primary_site": "blocks.6.hook_resid_post", "primary_prompt_family": "task_context",
            "primary_site__task_context": {**site_record, "ring_minus_line_ci_low": ring_minus_line - 0.01,
                                           "ring_minus_line_ci_high": ring_minus_line + 0.01, "RING_PRESENT": False,
                                           "min_probe_error_degrees": 12.0},
            "all_sites__task_context": {name: {**site_record, "ring_minus_line": -0.9} for name in SITE_NAMES}}


def _modular_run(root: Path, name: str = "main__mod13__lora16__seed2") -> Path:
    run = root / name
    run.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for step in (0, 100):
        np.savez(run / f"geometry_step{step:05d}.npz", site_names=np.array(SITE_NAMES), number_values=np.arange(13),
                 number_activations_task_context=rng.normal(size=(13, 13, 3, 8)).astype(np.float32),
                 number_activations=rng.normal(size=(13, 13, 4, 8)).astype(np.float32))
    steps = (0, 50, 100)
    (run / "behaviour_by_checkpoint.jsonl").write_text("\n".join(json.dumps({
        "step": s, "exact_match__trained_facts__test_frames": s / 100, "exact_match__held_out_facts__train_frames": 0.1,
        "exact_match__held_out_facts__train_frames__sum_wraps": 0.05,
        "exact_match__held_out_facts__train_frames__sum_does_not_wrap": 0.15}) for s in steps))
    (run / "geometry_metrics_by_checkpoint.jsonl").write_text(
        "\n".join(json.dumps(_geometry_record(s, -0.3 + s / 1000)) for s in steps))
    (run / "run_summary.json").write_text(json.dumps({"final_step": 100, "valid": True, "formation_step": None,
                                                      "accuracy_step": 100}))
    return run


def test_export_modular_arithmetic_run(tmp_path):
    payload = export_modular_arithmetic_run(_modular_run(tmp_path), methods=("pca",), dimensions=(2, 3))
    assert payload["activation_space"] == "raw_activations"
    assert (payload["arm"], payload["method"], payload["seed"]) == ("mod13", "lora16", 2)
    assert payload["steps"] == [0, 100] and payload["metric_steps"] == [0, 50, 100]
    assert payload["labels"] == [str(v) for v in range(13)]
    assert set(payload["embeddings"]) == {f"task_context|{site}|{view}|pca{suffix}" for site in MODULAR_SITES
                                          for view in ("centroids", "prompts") for suffix in ("", "|3d")}
    centroids = payload["embeddings"]["task_context|blocks.6.hook_resid_post|centroids|pca"]
    assert len(centroids["frames"]) == 2 and np.asarray(centroids["frames"][0]).shape == (13, 2)
    prompts = payload["embeddings"]["task_context|blocks.6.hook_resid_post|prompts|pca|3d"]
    assert np.asarray(prompts["frames"][1]).shape == (39, 3) and prompts["value_index"][:4] == [0, 0, 0, 1]
    l7 = payload["geometry"]["task_context"]["blocks.6.hook_resid_post"]
    embedding = payload["geometry"]["task_context"]["blocks.0.hook_resid_pre"]
    assert l7[2]["ring_minus_line"] == pytest.approx(-0.2) and l7[2]["ring_present"] is False  # pre-registered record
    assert embedding[2]["ring_minus_line"] == -0.9 and embedding[2]["ring_present"] is None  # point estimates only
    assert [b["trained_exact"] for b in payload["behaviour"]] == [0.0, 0.5, 1.0]
    assert payload["behaviour"][0]["held_out_exact_wrap"] == 0.05
    assert payload["summary"]["accuracy_step"] == 100


def test_export_modular_arithmetic_run_rejects_other_names(tmp_path):
    with pytest.raises(ValueError):
        export_modular_arithmetic_run(_modular_run(tmp_path, "seeds__T-lora4__april_august__seed0"))


def test_layer7_slice_reads_like_the_full_file_in_the_gate_export(tmp_path):
    from download_gate_dense_timing_layer7_activations_from_modal_volume import write_layer7_slice

    run_name = "dense_timing__T-lora16__april_august__seed0"
    full, sliced = tmp_path / "full" / run_name, tmp_path / "sliced" / run_name
    full.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for step in (0, 10, 25):
        np.savez_compressed(full / f"geometry_step{step:05d}.npz", site_names=np.array(SITE_NAMES),
                            month_activations=rng.normal(size=(13, 12, 3, 6)).astype(np.float32),
                            day_activations=rng.normal(size=(13, 7, 3, 6)).astype(np.float32))
        write_layer7_slice(full / f"geometry_step{step:05d}.npz", sliced / f"geometry_step{step:05d}.npz")
    with np.load(full / "geometry_step00010.npz") as a, np.load(sliced / "geometry_step00010.npz") as b:
        assert list(b["site_names"]) == ["blocks.6.hook_resid_post"]
        np.testing.assert_array_equal(b["month_activations"][0], a["month_activations"][7])
        np.testing.assert_array_equal(b["day_activations"][0], a["day_activations"][7])
    synced = tmp_path / "synced" / run_name
    synced.mkdir(parents=True)
    (synced / "run_complete.json").write_text(json.dumps({"best_step": 10, "final_step": 25}))
    (synced / "behaviour_by_checkpoint.jsonl").write_text("")
    (synced / "geometry_metrics_by_checkpoint.jsonl").write_text("")
    kwargs = dict(views=("centroids",), methods=("pca",), dimensions=(2,))
    from_full = export_gate_run(full, synced, experiment="gate_dense_timing", **kwargs)
    from_slice = export_gate_run(sliced, synced, experiment="gate_dense_timing", **kwargs)
    assert from_slice["experiment"] == "gate_dense_timing" and from_slice["steps"] == [0, 10, 25]
    assert from_slice["concepts"] == from_full["concepts"]


def test_plan_geometry_files_keeps_only_dense_timing_geometry():
    from modal.volume import FileEntryType

    from download_gate_dense_timing_layer7_activations_from_modal_volume import plan_geometry_files

    def entry(path, kind=FileEntryType.FILE):
        return SimpleNamespace(path=path, type=kind, size=16)

    entries = [entry("gate_runs/dense_timing__T-full__april_august__seed1/geometry_step00010.npz"),
               entry("gate_runs/dense_timing__T-full__april_august__seed1/geometry_step00000.npz"),
               entry("gate_runs/dense_timing__T-full__april_august__seed1/final_full_weights_fp16.pt"),
               entry("gate_runs/dense_timing__T-full__april_august__seed1/checkpoint_weights", FileEntryType.DIRECTORY),
               entry("gate_runs/seeds__T-full__april_august__seed1/geometry_step00000.npz"),
               entry("gate_runs/dense_timing__SMOKE_TEST__x__seed0/geometry_step00000.npz")]
    planned = plan_geometry_files(entries)
    assert [item["name"] for item in planned] == ["geometry_step00000.npz", "geometry_step00010.npz"]
    assert {item["run"] for item in planned} == {"dense_timing__T-full__april_august__seed1"}


def test_explorer_index_entries_for_the_new_tabs():
    from build_manifold_explorer_data import EXPERIMENTS, index_entry

    assert {"gate_dense_timing", "modular_arithmetic"} <= set(EXPERIMENTS)
    modular = index_entry("modular_arithmetic", {"run": "main__plain_addition__full__seed1", "seed": 1, "steps": [0, 100],
                                                 "arm": "plain_addition", "method": "full",
                                                 "summary": {"formation_step": None, "accuracy_step": 300}})
    assert modular == {"run": "main__plain_addition__full__seed1", "seed": 1, "steps": 2, "arm": "plain_addition",
                       "method": "full", "formation_step": None, "accuracy_step": 300}
    dense = index_entry("gate_dense_timing", {"run": "dense_timing__NC-true-full__months__seed0", "seed": 0, "steps": [0],
                                              "condition": "NC-true-full", "target": "months",
                                              "concepts": {"months": {}}, "best_step": None})
    assert dense["condition"] == "NC-true-full" and dense["concepts"] == ["months"]


def test_modular_arithmetic_video_renders(tmp_path):
    from src.analysis.manifold_trajectory_videos import render_modular_arithmetic_video

    payload = export_modular_arithmetic_run(_modular_run(tmp_path), methods=("pca",), dimensions=(2,))
    output = render_modular_arithmetic_video(payload, tmp_path / "video.mp4", methods=("pca",), fps=4, hold_frames=1,
                                             tween_frames=1)
    assert output.exists() and output.stat().st_size > 1000
