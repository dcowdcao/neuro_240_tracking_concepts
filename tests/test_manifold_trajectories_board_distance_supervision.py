"""Tests for the manifold trajectories of the board models also trained to output distances (pre-registration 14):
the export (pictures as for a map-forcing run, plus metric, arm, distance accuracy per pair class, the left-right seam
ratios and the final labels copied from the pre-registered per-model summary), the export script's option, the
explorer data builder (index entry, the pictures it keeps for the size budget) and the page's tab.

The runs are the fabricated ones of tests/test_board_distance_supervision_summary.py, summarised by the real
pre-registered summariser, so the export is checked against a real per-model summary file."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.analysis.manifold_trajectory_export import (
    BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE,
    BOARD_SITES,
    export_board_distance_supervision_run,
)
from tests.test_board_distance_supervision_summary import (
    EXPERIMENT,
    FINAL_STEP,
    HELD_OUT_EDGES,
    WALKS_ONLY_EXPERIMENT,
    fabricate_distance_run,
    fabricate_walks_only_model,
    run_summariser,
    write_test_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PRIMARY = BOARD_DISTANCE_SUPERVISION_PRIMARY_SITE
MOBIUS_HELD_OUT_LEFT_RIGHT_SEAM_EDGES = [[0, 63], [15, 48], [16, 47], [23, 40]]


def load_script(relative_path: str):
    spec = importlib.util.spec_from_file_location(Path(relative_path).stem, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def give_every_site_the_embedding(run_directory: Path) -> None:
    """The fabricated runs save the embedding site only; a real run saves three sites. Copy it to the other two."""
    path = run_directory / "node_representations" / f"step_{FINAL_STEP:06d}.npz"
    with np.load(path) as data:
        points = np.array(data[f"site::{PRIMARY}"])
    np.savez(path, **{f"site::{site}": points for site in BOARD_SITES})


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """A results tree with three distance-trained runs, their walks-only models and the pre-registered summary."""
    root = tmp_path_factory.mktemp("results")
    runs = {
        # arm A2 on the Mobius band: the map holds the flipped seam, the held-out seam moves are not inferred
        "mobius_a2": fabricate_distance_run(root, "mobius", "uniform", "all_pairs", 0, seam_moves_inferred=False),
        # arm A1 on the curved Mobius band (rule Q4 pairs it with the uniform A1 model below)
        "mobius_curved_a1": fabricate_distance_run(root, "mobius", "curved", "leak_free", 0),
        "mobius_a1": fabricate_distance_run(root, "mobius", "uniform", "leak_free", 0, predictions="detour"),
        "flat_a1": fabricate_distance_run(root, "flat_grid", "uniform", "leak_free", 0),
    }
    for topology in ("mobius", "flat_grid"):
        fabricate_walks_only_model(root, topology, 0, seam_moves_inferred=False)
    for run_directory in runs.values():
        give_every_site_the_embedding(run_directory)
    run_summariser(root, write_test_config(root))
    return root, runs


def per_model_path(root: Path, run_directory: Path) -> Path:
    return root / EXPERIMENT / "preregistered_summary" / "per_model" / f"{run_directory.name}.json"


def export(root: Path, run_directory: Path, **options) -> dict:
    topology = run_directory.name.split("__")[0]
    options.setdefault("methods", ("pca",))
    return export_board_distance_supervision_run(run_directory, per_model_path(root, run_directory),
                                                 root / WALKS_ONLY_EXPERIMENT / f"{topology}_seed0", **options)


# --------------------------------------------------------------------------- the export

def test_export_has_the_map_forcing_fields_plus_metric_arm_and_the_left_right_seam_edges(results):
    root, runs = results
    payload = export(root, runs["mobius_a2"])
    assert payload["experiment"] == "board_distance_supervision" and payload["activation_space"] == "raw_activations"
    assert payload["run"] == "mobius__uniform__all_pairs__seed0"
    assert (payload["topology"], payload["metric"], payload["arm"], payload["arm_code"], payload["seed"]) == \
        ("mobius", "uniform", "all_pairs", "A2", 0)
    assert payload["steps"] == [FINAL_STEP] and payload["sites"] == list(BOARD_SITES)
    # the same picture keys as a map-forcing export: "<site>|<method>" (2-D) and "<site>|<method>|3d"
    assert set(payload["embeddings"]) == {f"{site}|pca{suffix}" for site in BOARD_SITES for suffix in ("", "|3d")}
    assert np.array(payload["embeddings"][f"{PRIMARY}|pca"]["frames"]).shape == (1, 64, 2)
    assert np.array(payload["embeddings"][f"{PRIMARY}|pca|3d"]["frames"]).shape == (1, 64, 3)
    assert len(payload["edges"]) == 120 and len(payload["seam_edges"]) == 8
    assert sorted(payload["held_out_left_right_seam_edges"]) == MOBIUS_HELD_OUT_LEFT_RIGHT_SEAM_EDGES
    assert len(payload["left_right_seam_edges"]) == 8
    assert payload["edge_lengths"] == {"vertical": 1.0, "horizontal_by_row": [1.0] * 8}
    assert payload["walks_only_run"] == "mobius_seed0"
    assert "exploratory" in payload["metrics_status"]


def test_per_checkpoint_metrics_are_the_walk_accuracies_distance_accuracies_and_seam_ratios(results):
    root, runs = results
    payload = export(root, runs["mobius_a2"])
    final = payload["metrics"][-1]
    assert final["preregistered_checkpoint"] is True
    assert final["validation_accuracy"] == 0.99
    # held-out moves across the left-right (flipped) seam: none inferred in this fabricated run
    assert final["held_out_lr_seam_accuracy"] == 0.0 and final["held_out_lr_seam_edges_inferred"] == 0
    # every distance answer is the true bin
    for pair_class in ("trained_ordinary", "ordinary_held_out", "held_out_dependent"):
        assert final[f"distance_exact_bin__{pair_class}"] == 1.0
        assert final[f"distance_within_one_bin__{pair_class}"] == 1.0
    assert final["distance_exact_bin__held_out_dependent__lr_seam"] == 1.0
    # the squares are laid out as the Mobius band: the held-out seam edges are as close as ordinary neighbours
    assert final["seam_mean_ratio_true"] == pytest.approx(1.0, abs=0.05)
    assert final["seam_mean_ratio_other"] > 1.5 and final["seam_closed"] is True
    assert final["rho_own_board"] > 0.9  # classical MDS of a Mobius board is not exactly Euclidean
    # the paired walks-only model, measured the same way
    reference = payload["walks_only_reference"]
    assert reference["run"] == "mobius_seed0" and reference["arm_code"] == "A0" and len(reference["metrics"]) == 1
    assert set(reference["metrics"][0]) >= {"rho_own_board", "seam_mean_ratio_true", "held_out_lr_seam_accuracy"}
    assert reference["metrics"][0]["rho_own_board"] < final["rho_own_board"]  # the fabricated A0 map is noisy


def test_the_detour_answers_of_a_leak_free_model_show_up_in_the_held_out_dependent_class_only(results):
    root, runs = results
    final = export(root, runs["mobius_a1"])["metrics"][-1]
    assert final["distance_exact_bin__trained_ordinary"] == 1.0 and final["distance_exact_bin__ordinary_held_out"] == 1.0
    assert final["distance_exact_bin__held_out_dependent"] < 0.5


def test_final_labels_are_copied_from_the_preregistered_per_model_summary(results):
    root, runs = results
    payload = export(root, runs["mobius_a2"])
    record = json.loads(per_model_path(root, runs["mobius_a2"]).read_text())
    summary = payload["summary"]
    assert summary["final_step"] == FINAL_STEP
    assert summary["validity"]["label"] == record["validity"]["label"] == "VALID"
    assert summary["validity"]["status"] == "pre-registered, primary"
    # arm A2 on a twisted board: rule Q2 applies and its outcome is shown
    assert summary["seam"]["status"] == "pre-registered, primary (Q2)"
    assert summary["seam"]["q2_outcome"] == record["q2_q5"]["outcome"] == "GEOMETRY_ONLY"
    assert summary["seam"]["mean_ratio_true"] == record["q2_q5"]["seam_closure"]["mean_ratio_true"]
    assert (summary["seam"]["num_held_out_lr_seam_edges_inferred"], summary["seam"]["num_held_out_lr_seam_edges"]) == (0, 4)
    # rule Q3 is for arm A1: in A2 the summary marks it exploratory, and the export keeps that status
    assert summary["q3"]["status"].startswith("exploratory") and summary["q3"]["labels"] == record["q3"]["labels"]
    assert summary["q4"] is None  # uniform board
    # the exporter's own final-checkpoint numbers are the summary's
    assert payload["metrics"][-1]["rho_own_board"] == pytest.approx(record["own_board_rho"], abs=1e-12)


def test_labels_of_a_leak_free_curved_model_and_of_a_board_without_a_seam(results):
    root, runs = results
    curved = export(root, runs["mobius_curved_a1"])
    record = json.loads(per_model_path(root, runs["mobius_curved_a1"]).read_text())
    assert curved["metric"] == "curved" and curved["arm_code"] == "A1" and curved["edge_length_profile"] == "sphere_band"
    assert len(set(curved["edge_lengths"]["horizontal_by_row"])) > 1
    assert curved["summary"]["seam"]["status"] == "pre-registered, descriptive (Q5)"  # Q2 is for arm A2 only
    assert curved["summary"]["seam"]["q2_outcome"] is None
    assert curved["summary"]["q3"]["status"] == "pre-registered, primary"
    assert curved["summary"]["q4"]["label"] == record["q4"]["paired_log_ratio"]["label"]
    assert curved["summary"]["q4"]["paired_uniform_run"] == "mobius__uniform__leak_free__seed0"

    flat = export(root, runs["flat_a1"])
    assert flat["held_out_left_right_seam_edges"] == [] and flat["seam_edges"] == []
    final = flat["metrics"][-1]
    assert final["held_out_lr_seam_accuracy"] is None and final["seam_mean_ratio_true"] is None and final["seam_closed"] is None
    assert flat["summary"]["seam"]["seam_closed"] is None and flat["summary"]["q3"]["labels"] == {"non_seam": "TRUE"}


def test_export_without_a_summary_or_a_walks_only_run_still_has_the_pictures_and_metrics(results):
    _, runs = results
    payload = export_board_distance_supervision_run(runs["mobius_a2"], None, None, methods=("pca",), dimensions=(2,))
    assert payload["summary"] is None and payload["walks_only_reference"] is None
    assert payload["metrics"][-1]["seam_mean_ratio_true"] is not None
    assert set(payload["embeddings"]) == {f"{site}|pca" for site in BOARD_SITES}


def test_export_stops_when_its_numbers_disagree_with_the_preregistered_summary(results, tmp_path):
    root, runs = results
    record = json.loads(per_model_path(root, runs["mobius_a2"]).read_text())
    record["q2_q5"]["seam_closure"]["mean_ratio_true"] += 0.01
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mean ratio_true"):
        export_board_distance_supervision_run(runs["mobius_a2"], tampered, None, sites=(PRIMARY,), methods=("pca",), dimensions=(2,))


def test_export_refuses_a_directory_whose_name_is_not_a_distance_supervision_run(results, tmp_path):
    root, runs = results
    with pytest.raises(ValueError, match="not a distance-supervised board run"):
        export_board_distance_supervision_run(root / WALKS_ONLY_EXPERIMENT / "mobius_seed0", None)
    import shutil

    renamed = tmp_path / "mobius__curved__all_pairs__seed0"  # the metadata inside says uniform
    shutil.copytree(runs["mobius_a2"], renamed)
    with pytest.raises(ValueError, match="metric"):
        export_board_distance_supervision_run(renamed, None, methods=("pca",), dimensions=(2,))


def test_walks_only_reference_is_dropped_when_its_held_out_edges_differ(results, tmp_path):
    import shutil

    root, runs = results
    other = tmp_path / "mobius_seed0"
    shutil.copytree(root / WALKS_ONLY_EXPERIMENT / "mobius_seed0", other)
    metadata = json.loads((other / "dataset_metadata.json").read_text())
    metadata["held_out_undirected_edges"] = [list(edge) for edge in HELD_OUT_EDGES["mobius"][:-1]] + [[4, 5]]
    (other / "dataset_metadata.json").write_text(json.dumps(metadata))
    payload = export_board_distance_supervision_run(runs["mobius_a2"], None, other, sites=(PRIMARY,), methods=("pca",),
                                                    dimensions=(2,))
    assert payload["walks_only_reference"] is None


# --------------------------------------------------------------------------- the export script

def test_export_script_writes_the_run_under_the_experiment_folder(results, tmp_path, monkeypatch, capsys):
    root, runs = results
    script = load_script("scripts/export_manifold_trajectories.py")
    assert "board_distance_supervision" in script.BOARD_SUMMARY_DEFAULTS
    assert script.BOARD_SUMMARY_DEFAULTS["board_distance_supervision"] == \
        REPO_ROOT / "results/board_distance_supervision_8x8/preregistered_summary/per_model"
    run = runs["mobius_a2"]
    monkeypatch.setattr(sys, "argv", [
        "export_manifold_trajectories.py", "--board-run-directory", str(run), "--experiment", "board_distance_supervision",
        "--board-summary", str(per_model_path(root, run).parent), "--walks-only-runs", str(root / WALKS_ONLY_EXPERIMENT),
        "--output-root", str(tmp_path / "trajectories")])
    script.main()
    output = tmp_path / "trajectories" / "board_distance_supervision" / "mobius__uniform__all_pairs__seed0.json"
    payload = json.loads(output.read_text())
    assert payload["summary"]["seam"]["q2_outcome"] == "GEOMETRY_ONLY"
    assert payload["walks_only_reference"]["run"] == "mobius_seed0"
    assert f"{PRIMARY}|umap|3d" in payload["embeddings"]  # every method and both dimensions by default
    printed = capsys.readouterr().out
    assert str(output) in printed and "GEOMETRY_ONLY" not in printed  # paths only, never result values


# --------------------------------------------------------------------------- the explorer data builder

def test_builder_adds_the_experiment_with_metric_and_arm_and_keeps_only_the_budgeted_pictures(results, tmp_path, monkeypatch):
    root, runs = results
    builder = load_script("scripts/build_manifold_explorer_data.py")
    assert "board_distance_supervision" in builder.EXPERIMENTS
    source, output = tmp_path / "trajectories", tmp_path / "explorer"
    (source / "board_distance_supervision").mkdir(parents=True)
    exported = {}
    for key in ("mobius_a2", "mobius_curved_a1"):
        payload = export(root, runs[key], methods=("pca", "mds"))
        exported[payload["run"]] = payload
        (source / "board_distance_supervision" / f"{payload['run']}.json").write_text(json.dumps(payload))
    monkeypatch.setattr(builder, "SOURCE", source)
    monkeypatch.setattr(builder, "OUTPUT", output)
    assert builder.main() == 0
    index = json.loads((output / "index.json").read_text())
    assert index["board_distance_supervision"] == [
        {"run": "mobius__curved__leak_free__seed0", "seed": 0, "steps": 1, "topology": "mobius", "formation_step": None,
         "accuracy_step": None, "metric": "curved", "arm": "leak_free"},
        {"run": "mobius__uniform__all_pairs__seed0", "seed": 0, "steps": 1, "topology": "mobius", "formation_step": None,
         "accuracy_step": None, "metric": "uniform", "arm": "all_pairs"},
    ]
    assert index["board_map_forcing"] == [] and index["board"] == []  # the other tabs are not touched by this experiment
    published = json.loads((output / "board_distance_supervision" / "mobius__uniform__all_pairs__seed0.json").read_text())
    later_sites = [site for site in BOARD_SITES if site != PRIMARY]
    # every method at the embedding (the pre-registered site); PCA only at the two later layers; 2-D and 3-D kept
    assert set(published["embeddings"]) == (
        {f"{PRIMARY}|{method}{suffix}" for method in ("pca", "mds") for suffix in ("", "|3d")}
        | {f"{site}|pca{suffix}" for site in later_sites for suffix in ("", "|3d")})
    assert published["methods_by_site"] == {PRIMARY: ["pca", "mds"], **{site: ["pca"] for site in later_sites}}
    # nothing else is dropped: every field the page reads is still there, at 3 decimals
    source_payload = exported["mobius__uniform__all_pairs__seed0"]
    assert set(published) == set(source_payload) | {"methods_by_site"}
    assert published["summary"]["seam"]["q2_outcome"] == "GEOMETRY_ONLY"
    assert published["metrics"][-1]["seam_mean_ratio_true"] == round(source_payload["metrics"][-1]["seam_mean_ratio_true"], 3)
    assert len(published["walks_only_reference"]["metrics"]) == len(published["steps"])


def test_keeping_pictures_does_not_change_other_experiments_payloads():
    builder = load_script("scripts/build_manifold_explorer_data.py")
    payload = {"sites": ["a", "blocks.0.hook_resid_pre"],
               "embeddings": {"a|pca": 1, "a|pca|3d": 2, "a|mds": 3, "a|umap|3d": 4, "blocks.0.hook_resid_pre|umap": 5}}
    kept = builder.keep_board_distance_supervision_pictures(payload)
    assert set(kept["embeddings"]) == {"a|pca", "a|pca|3d", "blocks.0.hook_resid_pre|umap"}
    assert len(payload["embeddings"]) == 5  # the input is not modified
    entry = builder.index_entry("board_map_forcing", {"run": "torus_seed1", "seed": 1, "steps": [0], "topology": "torus"})
    assert "metric" not in entry and "arm" not in entry


# --------------------------------------------------------------------------- the page

def test_explorer_page_has_the_distance_trained_tab_and_reuses_the_board_viewer():
    page = (REPO_ROOT / "results" / "manifold_explorer" / "index.html").read_text()
    assert 'id="tab-board_distance_supervision"' in page and "Board models (trained on distances)" in page
    for control in ("sel-ds-metric", "sel-ds-arm", "sel-ds-chart", "btn-ds-walks-only"):
        assert f'id="{control}"' in page
    assert 'board_distance_supervision: "board"' in page  # the tab is in the board group: same panes, slider, 2-D / 3-D
    # the run name the page asks for is the run directory's name
    assert '`${$("sel-topology").value}__${$("sel-ds-metric").value}__${$("sel-ds-arm").value}__seed${$("sel-seed").value}`' in page
    # the pre-registered results are stated with the numbers of Finding 12 / the outcome table
    for statement in ("all 54 models are valid", "METRIC_NOT_CARRIED in 24 of 24 models", "GEOMETRY_ONLY for the Möbius band in 3 of 3 seeds",
                      "none of the 24 models infers a single held-out flipped-seam edge", "partly trained", "3 seeds per cell",
                      "almost never the answer (0–10%)"):
        assert statement in page, statement
    assert "exploratory at this checkpoint" in page and "Pre-registered labels (final checkpoint" in page


def test_every_published_distance_supervision_file_has_the_fields_the_page_reads():
    """Runs on the real published data when it has been built (skipped otherwise)."""
    data = REPO_ROOT / "results" / "manifold_explorer" / "data"
    files = sorted((data / "board_distance_supervision").glob("*.json"))
    if not files:
        pytest.skip("results/manifold_explorer/data/board_distance_supervision has not been built")
    index = {entry["run"]: entry for entry in json.loads((data / "index.json").read_text())["board_distance_supervision"]}
    assert sorted(index) == [path.stem for path in files]
    builder = load_script("scripts/build_manifold_explorer_data.py")
    for path in files:
        assert path.stat().st_size < builder.MAX_FILE_BYTES
        payload = json.loads(path.read_text())
        entry = index[payload["run"]]
        assert payload["run"] == f"{entry['topology']}__{entry['metric']}__{entry['arm']}__seed{entry['seed']}"
        steps = len(payload["steps"])
        for method in ("pca", "mds", "umap"):
            for suffix in ("", "|3d"):
                assert len(payload["embeddings"][f"{PRIMARY}|{method}{suffix}"]["frames"]) == steps
        for site in payload["sites"]:
            assert f"{site}|pca" in payload["embeddings"] and f"{site}|pca|3d" in payload["embeddings"]
        assert len(payload["metrics"]) == steps and len(payload["walks_only_reference"]["metrics"]) == steps
        for key in ("validation_accuracy", "held_out_non_seam_accuracy", "rho_own_board", "distance_exact_bin__trained_ordinary",
                    "distance_exact_bin__ordinary_held_out", "distance_exact_bin__held_out_dependent",
                    "distance_within_one_bin__ordinary_held_out", "seam_mean_ratio_true", "held_out_lr_seam_accuracy"):
            assert key in payload["metrics"][-1], key
        assert payload["summary"]["validity"]["label"] == "VALID"
        assert isinstance(payload["held_out_left_right_seam_edges"], list)
