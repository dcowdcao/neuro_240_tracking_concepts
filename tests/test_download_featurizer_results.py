"""scripts/download_featurizer_results_from_modal_volume.py against a FAKE volume (no Modal call): which files are
copied (small JSON results) and which stay on the volume (featurizer states, the token file)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from modal.volume import FileEntryType

import scripts.download_featurizer_results_from_modal_volume as helper
from src.featurizers import modal_launch_plan as plan


class FakeVolume:
    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.reads: list[str] = []

    def listdir(self, path, recursive=False):
        assert recursive and path == "featurizers_gpt2"
        directories = {"/".join(p.split("/")[:i]) for p in self.files for i in range(2, p.count("/") + 1)}
        return ([SimpleNamespace(path=p, type=FileEntryType.FILE) for p in self.files]
                + [SimpleNamespace(path=d, type=FileEntryType.DIRECTORY) for d in directories])

    def read_file(self, path):
        self.reads.append(path)
        yield self.files[path]


def volume_files(level: int = 16) -> dict[str, bytes]:
    files = {"featurizers_gpt2/sparsity_selection.json": b"{}", "featurizers_gpt2/token_sets.npz": b"x" * 10,
             "featurizers_gpt2/run_provenance__sweep__G1_sweep.json": b"{}", "featurizers_gpt2/timings__sweep__G1_sweep.json": b"{}",
             "featurizers_gpt2/smoke_run/checkpoint_weights/step00100/adapter_config.json": b"{}",
             "featurizers_gpt2/featurizer_space_geometry/a.npz": b"npz", "other_dir/fits/x.json": b"{}"}
    labels = [plan.base_fit_label(kind, l, 0) for l in plan.ACTIVE_BLOCKS_GRID for kind in plan.KINDS]
    labels += [plan.base_fit_label(kind, level, s) for s in (1, 2) for kind in plan.KINDS]
    labels += [label for job in plan.preregistered_jobs() if job.operation == "chain_fits" for label in plan.job_fit_labels(job, level)]
    for label in labels:
        files[f"featurizers_gpt2/fits/{label}.json"] = b"{}"
        files[f"featurizers_gpt2/featurizer_states/{label}.pt"] = b"state"
    metric_labels = [plan.base_fit_label(kind, level, s) for s in (0, 1, 2) for kind in plan.KINDS] + ["sae_pretrained_jb"]
    metric_labels += [label for job in plan.preregistered_jobs() if job.operation == "chain_fits" for label in plan.job_fit_labels(job, level)]
    for label in metric_labels:
        files[f"featurizers_gpt2/manifold_metrics/{label}.json"] = b"{}"
    return files


def test_copies_only_small_result_files(tmp_path):
    volume = FakeVolume(volume_files())
    outcome = helper.download(volume, tmp_path / "featurizers_gpt2")
    assert outcome["copied"] == {"top_level": 3, "fits": 108, "manifold_metrics": 105}
    assert outcome["skipped"] == {"featurizer_states": 108, "token_sets": 1, "other": 2}  # smoke adapter + npz (not requested)
    assert outcome["short_of_expected"] == {}
    assert not any(path.endswith((".pt", ".npz")) for path in volume.reads)
    local = tmp_path / "featurizers_gpt2"
    assert (local / "sparsity_selection.json").exists() and not (local / "featurizer_states").exists()
    assert len(list((local / "manifold_metrics").glob("*.json"))) == 105 and not list(local.rglob("*.partial"))


def test_geometry_only_on_request_and_refuses_a_non_empty_target(tmp_path):
    volume = FakeVolume(volume_files())
    with_geometry = helper.download(volume, tmp_path / "a", include_geometry=True)
    assert with_geometry["copied"][helper.SWAP_GEOMETRY_DIR] == 1
    assert with_geometry["short_of_expected"] == {helper.SWAP_GEOMETRY_DIR: 99}  # the FSG jobs write 100 files
    files = volume_files()
    labels = [plan.base_fit_label(kind, 16, 0) for kind in plan.KINDS] + [
        label for job in plan.preregistered_jobs() if job.operation == "chain_fits" for label in plan.job_fit_labels(job, 16)]
    files.pop("featurizers_gpt2/featurizer_space_geometry/a.npz")
    files |= {f"featurizers_gpt2/featurizer_space_geometry/{label}.npz": b"npz" for label in labels}
    complete = helper.download(FakeVolume(files), tmp_path / "c", include_geometry=True)
    assert complete["copied"][helper.SWAP_GEOMETRY_DIR] == 100 and complete["short_of_expected"] == {}
    assert len(labels) == helper.EXPECTED_GEOMETRY_COUNT
    with pytest.raises(SystemExit, match="not empty"):
        helper.download(volume, tmp_path / "a")
    assert helper.download(volume, tmp_path / "a", force=True)["copied"]["fits"] == 108


def test_reports_missing_files_against_the_job_list(tmp_path):
    files = volume_files()
    files.pop(next(p for p in files if "/manifold_metrics/g6__" in p))
    outcome = helper.download(FakeVolume(files), tmp_path / "b")
    assert outcome["short_of_expected"] == {"manifold_metrics": 1}


def test_categories():
    assert helper.category_of("fits/a.json", False) == "fits"
    assert helper.category_of("fits/sub/a.json", False) is None
    assert helper.category_of("manifold_metrics/nested/a.json", False) == "manifold_metrics"
    assert helper.category_of("featurizer_states/a.pt", True) is None
    assert helper.category_of("token_sets.npz", True) is None
    assert helper.category_of("notes.json", False) is None


def test_swap_readouts_are_copied_and_the_prereg11_preset_expects_every_link():
    downloader = helper

    assert downloader.category_of("swap_metrics/p08__sae_k48_owt__seed0__base_model__step00000.json", False) == "swap_metrics"
    assert downloader.category_of("swap_metrics/nested/x.json", False) is None
    remote, local, expected, geometry = downloader.PRESETS["prereg11"]
    assert remote == "featurizers_gpt2_dense_prereg11" and local.name == remote
    assert expected == {"fits": 242, "swap_metrics": 242} and geometry == 242
