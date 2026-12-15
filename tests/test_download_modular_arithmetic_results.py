"""scripts/download_modular_arithmetic_results_from_modal_volume.py against a FAKE volume (no Modal call): what is
copied (small files, predictions, the 19 anchor geometry files), what stays (weights, other geometry, other runs), and
the refusals."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from modal.volume import FileEntryType

import scripts.download_modular_arithmetic_results_from_modal_volume as helper

EXPECTED = helper.expected_runs()


class FakeVolume:
    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.reads: list[str] = []

    def listdir(self, path, recursive=False):
        assert recursive and path == helper.REMOTE_ROOT
        directories = {"/".join(p.split("/")[:i]) for p in self.files for i in range(2, p.count("/") + 1)}
        return ([SimpleNamespace(path=p, type=FileEntryType.FILE, size=len(b)) for p, b in self.files.items()]
                + [SimpleNamespace(path=d, type=FileEntryType.DIRECTORY, size=0) for d in directories])

    def read_file(self, path):
        self.reads.append(path)
        yield self.files[path]


def volume_files(drop: tuple[str, str] | None = None) -> dict[str, bytes]:
    files = {}
    for run_name, steps in EXPECTED.items():
        base = f"{helper.REMOTE_ROOT}/{run_name}"
        for name in helper.SMALL_FILES:
            files[f"{base}/{name}"] = b"{}"
        for step in steps:
            files[f"{base}/geometry_step{step:05d}.npz"] = b"g" * 20
            files[f"{base}/predictions_step{step:05d}.npz"] = b"p"
            if step:
                files[f"{base}/checkpoint_weights/step{step:05d}/full_weights_fp32.pt"] = b"w" * 50
    files[f"{helper.REMOTE_ROOT}/main__mod13__lora16__seed0_SMOKE_TEST/run_complete.json"] = b"{}"
    files["gate_runs/seeds__x/run_complete.json"] = b"{}"
    if drop:
        files.pop(f"{helper.REMOTE_ROOT}/{drop[0]}/{drop[1]}")
    return files


def test_expected_runs_and_anchor_steps():
    assert len(EXPECTED) == 20 and all(len(steps) == 46 for steps in EXPECTED.values())
    anchors = helper.anchor_steps(EXPECTED["main__mod13__full__seed0"])
    assert len(anchors) == 19 and anchors[:3] == [0, 100, 200] and anchors[-1] == 3000 and 700 in anchors


def test_copies_small_files_predictions_and_anchor_geometry_only(tmp_path):
    volume = FakeVolume(volume_files())
    outcome = helper.download(volume, tmp_path / "runs")
    assert outcome["runs"] == 20
    assert outcome["copied"] == {"small": 20 * 5, "predictions": 20 * 46, "geometry_anchor": 20 * 19}
    assert outcome["left_on_volume"] == {"weights": 20 * 45, "geometry_other": 20 * 27, "other_runs": 1, "other": 0}
    assert not any("checkpoint_weights" in p or "SMOKE" in p for p in volume.reads)
    local = tmp_path / "runs" / "main__mod13__lora4__seed0"
    assert (local / "run_summary.json").exists() and (local / "geometry_step03000.npz").exists()
    assert not (local / "geometry_step00010.npz").exists() and not (local / "checkpoint_weights").exists()
    manifest = json.loads((tmp_path / "runs" / helper.MANIFEST_FILENAME).read_text())
    assert len(manifest["files"]) == 20 * (5 + 46 + 19) and all(len(f["sha256"]) == 64 for f in manifest["files"])
    assert not list((tmp_path / "runs").rglob("*.partial"))


def test_all_geometry_and_weights_on_request(tmp_path):
    outcome = helper.download(FakeVolume(volume_files()), tmp_path / "runs", all_geometry=True, include_weights=True)
    assert outcome["copied"]["geometry_other"] == 20 * 27 and outcome["copied"]["weights"] == 20 * 45
    assert outcome["left_on_volume"]["weights"] == 0


@pytest.mark.parametrize("missing", ["run_complete.json", "run_summary.json", "geometry_step01100.npz"])
def test_refuses_before_copying_when_a_run_is_incomplete(tmp_path, missing):
    volume = FakeVolume(volume_files(drop=("main__scrambled_table__full__seed1", missing)))
    with pytest.raises(SystemExit, match=f"main__scrambled_table__full__seed1: missing .*{missing}"):
        helper.download(volume, tmp_path / "runs")
    assert volume.reads == [] and not (tmp_path / "runs").exists()


def test_a_non_anchor_geometry_file_may_be_absent(tmp_path):
    outcome = helper.download(FakeVolume(volume_files(drop=("main__mod13__full__seed0", "geometry_step00010.npz"))),
                              tmp_path / "runs")
    assert outcome["copied"]["geometry_anchor"] == 20 * 19


def test_refuses_a_non_empty_target_without_force(tmp_path):
    target = tmp_path / "runs"
    target.mkdir()
    (target / "old.txt").write_text("x")
    volume = FakeVolume(volume_files())
    with pytest.raises(SystemExit, match="not empty"):
        helper.download(volume, target)
    assert volume.reads == []
    assert helper.download(volume, target, force=True)["runs"] == 20


def test_main_returns_2_on_refusal(tmp_path, monkeypatch):
    import modal

    monkeypatch.setattr(modal.Volume, "from_name", staticmethod(lambda name: FakeVolume(
        volume_files(drop=("main__mod13__lora4__seed0", "config.json")))))
    assert helper.main(["--local-root", str(tmp_path / "runs")]) == 2
