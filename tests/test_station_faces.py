"""Station folders and the per-face MoGe depth scale."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "custom_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibrate_n_equirect_pano import (
    pack_map_station_faces,
    pack_moge_station_faces,
    scale_face_depth,
    scale_moge_faces_to_mapanything,
    split_and_calibrate,
)


def _station(stem: str = "station"):
    return [{"job_id": stem}]


def _write_pair(folder: Path, stem: str, index: int, depth: np.ndarray) -> None:
    station = folder / stem
    station.mkdir(parents=True, exist_ok=True)
    (station / f"{stem}_{index}.jpg").write_bytes(b"face")
    np.save(station / f"{stem}_{index}.npy", depth.astype(np.float32))


def test_pack_reads_nested_split_faces(tmp_path):
    stem = "station"
    split = tmp_path / "split"
    scene = tmp_path / "scene"
    split_depth = np.full((4, 4), 1.5, dtype=np.float32)
    map_depth = np.full((2, 2), 3.0, dtype=np.float32)
    _write_pair(split, stem, 0, split_depth)
    depths = scene / "depths"
    depths.mkdir(parents=True)
    np.save(depths / f"{stem}_0_depth.npy", map_depth)
    (scene / "cameras.json").write_text(
        json.dumps(
            {
                "cameras": [
                    {
                        "scene": stem,
                        "frameIndex": 0,
                        "image": f"{stem}_0.jpg",
                        "metricScale": 1.0,
                        "intrinsicsImage": {"fx": 1},
                        "cameraToWorld": [1, 0, 0, 0],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    pack_map_station_faces(scene, split, _station(stem), 1)
    pack_moge_station_faces(
        scene / "moge_intermediate",
        scene / "map_intermediate",
        split,
        _station(stem),
        1,
    )

    map_npy = np.load(scene / "map_intermediate" / stem / f"{stem}_0.npy")
    moge_npy = np.load(scene / "moge_intermediate" / stem / f"{stem}_0.npy")
    assert np.allclose(map_npy, map_depth)
    assert np.allclose(moge_npy, split_depth)
    map_poses = (scene / "map_intermediate" / stem / "poses.json").read_bytes()
    moge_poses = (scene / "moge_intermediate" / stem / "poses.json").read_bytes()
    assert map_poses == moge_poses
    assert not (scene / "depths").exists()


def test_scale_uses_each_face_and_keeps_full_resolution(tmp_path):
    stem = "station"
    scene = tmp_path / "scene"
    moge = scene / "moge_intermediate"
    maps = scene / "map_intermediate"
    face_a = np.full((16, 16), 2.0, dtype=np.float32)
    face_b = np.full((16, 16), 2.0, dtype=np.float32)
    _write_pair(moge, stem, 0, face_a)
    _write_pair(moge, stem, 1, face_b)
    _write_pair(maps, stem, 0, np.full((12, 12), 4.0, dtype=np.float32))
    _write_pair(maps, stem, 1, np.full((12, 12), 8.0, dtype=np.float32))

    report = scale_moge_faces_to_mapanything(
        moge, maps, scene, _station(stem), 2, device="cpu"
    )

    saved_a = np.load(moge / stem / f"{stem}_0.npy")
    saved_b = np.load(moge / stem / f"{stem}_1.npy")
    assert saved_a.shape == (16, 16)
    assert np.allclose(saved_a, 4.0)
    assert np.allclose(saved_b, 8.0)
    assert report["faces"][f"{stem}_0"]["scale"] == 2.0
    assert report["faces"][f"{stem}_1"]["scale"] == 4.0
    assert report["stations"][stem]["medianScale"] == 3.0
    assert (moge / "moge_face_scales.json").is_file()
    assert not (scene / "moge_face_scales.json").exists()


def test_scale_skips_thin_overlap_and_out_of_range(tmp_path):
    stem = "station"
    scene = tmp_path / "scene"
    moge = scene / "moge_intermediate"
    maps = scene / "map_intermediate"
    original = np.full((4, 4), 1.0, dtype=np.float32)
    _write_pair(moge, stem, 0, original)
    _write_pair(maps, stem, 0, np.full((4, 4), 2.0, dtype=np.float32))
    huge = np.full((16, 16), 1.0, dtype=np.float32)
    _write_pair(moge, stem, 1, huge)
    _write_pair(maps, stem, 1, np.full((16, 16), 100.0, dtype=np.float32))

    report = scale_moge_faces_to_mapanything(
        moge, maps, scene, _station(stem), 2, device="cpu"
    )

    assert f"{stem}_0" not in report["faces"]
    assert f"{stem}_1" not in report["faces"]
    assert np.allclose(np.load(moge / stem / f"{stem}_0.npy"), original)
    assert np.allclose(np.load(moge / stem / f"{stem}_1.npy"), huge)
    assert "stations" not in report or stem not in report["stations"]


def test_scale_face_depth_matches_the_median_rule():
    rng = np.random.default_rng(4)
    moge_np = rng.uniform(0.5, 3.0, size=(20, 20)).astype(np.float32)
    ratio = rng.uniform(0.5, 2.0, size=(20, 20)).astype(np.float32)
    map_np = moge_np * ratio
    result = scale_face_depth(torch.from_numpy(moge_np), torch.from_numpy(map_np))
    valid = (map_np > 0.1) & (moge_np > 0.1)
    expected = float(np.median((map_np[valid] / moge_np[valid]).astype(np.float32)))
    assert result["scale"] == pytest.approx(expected, rel=1e-5)
    assert np.allclose(result["scaled"].numpy(), moge_np * expected, rtol=1e-5)


def test_split_batch_validation_and_env_flag(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="--split_batch"):
        split_and_calibrate(tmp_path, tmp_path / "out", split_batch=0)

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import app

    monkeypatch.setenv("MAP_SPLIT_BATCH", "4")
    argv = ["app.py"]
    app._apply_env_flags(argv)
    assert argv[argv.index("--split_batch") + 1] == "4"

    argv_explicit = ["app.py", "--split_batch", "8"]
    app._apply_env_flags(argv_explicit)
    assert argv_explicit.count("--split_batch") == 1
    assert argv_explicit[argv_explicit.index("--split_batch") + 1] == "8"
