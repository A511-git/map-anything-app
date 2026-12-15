"""Torch face sampling matches the NumPy sampler."""

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "custom_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from PIL import Image

from calibrate_equirect_pano import (
    _SAMPLING_MAPS,
    bilinear_depth,
    bilinear_rgb,
    bilinear_torch,
    build_sampling_maps,
    equirect_maps,
    face_directions,
    face_rays,
    lon_lat,
    write_faces,
)


def _maps(width: int, height: int, shape: tuple) -> tuple:
    rng = np.random.default_rng(0)
    map_x = rng.random(shape) * width
    map_y = rng.random(shape) * height
    map_x.flat[0] = width - 0.25
    map_y.flat[0] = height - 0.25
    return map_x, map_y


def test_sampling_maps_match_numpy():
    maps = build_sampling_maps(8, 90.0, 2, 16, 8, 12, 6, torch.device("cpu"))
    for index, (yaw_deg, pitch_deg, _name) in enumerate(face_directions(2)):
        camera_rays, front_rays, _local = face_rays(8, 90.0, yaw_deg, pitch_deg)
        longitude, latitude_up = lon_lat(front_rays)
        color_x, color_y = equirect_maps(longitude, latitude_up, 16, 8)
        depth_x, depth_y = equirect_maps(longitude, latitude_up, 12, 6)
        rho = np.sqrt(
            camera_rays[..., 0] * camera_rays[..., 0]
            + camera_rays[..., 1] * camera_rays[..., 1]
            + 1.0
        )
        assert np.allclose(maps["color_x"][index].numpy(), color_x, rtol=0, atol=1e-8)
        assert np.allclose(maps["color_y"][index].numpy(), color_y, rtol=0, atol=1e-8)
        assert np.allclose(maps["depth_x"][index].numpy(), depth_x, rtol=0, atol=1e-8)
        assert np.allclose(maps["depth_y"][index].numpy(), depth_y, rtol=0, atol=1e-8)
        assert np.allclose(maps["rho"][index].numpy(), rho, rtol=0, atol=1e-8)


def test_sampling_maps_are_built_once_for_the_same_sizes(tmp_path, monkeypatch):
    _SAMPLING_MAPS.clear()
    calls = {"n": 0}
    original = build_sampling_maps

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr("calibrate_equirect_pano.build_sampling_maps", counted)
    for name in ("one", "two"):
        image_path = tmp_path / f"{name}.jpg"
        depth_path = tmp_path / f"{name}.npy"
        Image.fromarray(np.zeros((4, 8, 3), dtype=np.uint8), mode="RGB").save(image_path)
        np.save(depth_path, np.ones((4, 8), dtype=np.float32))
        write_faces(
            image_path,
            depth_path,
            tmp_path / "out",
            face_size=4,
            fov_deg=90.0,
            num_faces=2,
            heading_deg=0.0 if name == "one" else 90.0,
            device="cpu",
        )

    assert calls["n"] == 1
    _SAMPLING_MAPS.clear()


def test_write_faces_releases_the_cuda_cache(tmp_path, monkeypatch):
    image_path = tmp_path / "station.jpg"
    depth_path = tmp_path / "station.npy"
    Image.fromarray(np.zeros((4, 8, 3), dtype=np.uint8), mode="RGB").save(image_path)
    np.save(depth_path, np.ones((4, 8), dtype=np.float32))
    released = []
    monkeypatch.setattr(
        "calibrate_equirect_pano.release_cuda_cache",
        lambda device: released.append(device.type),
    )

    loaded = write_faces(
        image_path,
        depth_path,
        tmp_path / "out",
        face_size=4,
        fov_deg=90.0,
        num_faces=2,
        device="cpu",
    )

    assert released == ["cpu"]
    assert len(loaded) == 4


def test_torch_sample_matches_numpy_on_cpu():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(8, 16, 3), dtype=np.uint8)
    depth = rng.random((8, 16)).astype(np.float64) * 10.0
    map_x, map_y = _maps(16, 8, (4, 4))

    rgb = bilinear_torch(
        torch.from_numpy(image),
        torch.from_numpy(map_x),
        torch.from_numpy(map_y),
        round_to_uint8=True,
    )
    sampled_depth = bilinear_torch(
        torch.from_numpy(depth),
        torch.from_numpy(map_x),
        torch.from_numpy(map_y),
        round_to_uint8=False,
    )

    assert np.array_equal(rgb.numpy(), bilinear_rgb(image, map_x, map_y))
    assert np.allclose(
        sampled_depth.numpy(),
        bilinear_depth(depth, map_x, map_y),
        rtol=0,
        atol=1e-6,
    )


def test_batched_faces_match_one_face_at_a_time():
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, size=(6, 12, 3), dtype=np.uint8)
    map_x, map_y = _maps(12, 6, (3, 2, 2))
    batched = bilinear_torch(
        torch.from_numpy(image),
        torch.from_numpy(map_x),
        torch.from_numpy(map_y),
        round_to_uint8=True,
    ).numpy()
    for index in range(map_x.shape[0]):
        one = bilinear_rgb(image, map_x[index], map_y[index])
        assert np.array_equal(batched[index], one)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_sample_matches_numpy_and_finishes_quickly():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(32, 64, 3), dtype=np.uint8)
    map_x, map_y = _maps(64, 32, (2, 4, 4))
    sampled = bilinear_torch(
        torch.from_numpy(image).cuda(),
        torch.from_numpy(map_x).cuda(),
        torch.from_numpy(map_y).cuda(),
        round_to_uint8=True,
    )
    assert np.array_equal(sampled.cpu().numpy(), bilinear_rgb(image, map_x, map_y))

    source = torch.randint(0, 256, (2048, 4096, 3), dtype=torch.uint8, device="cuda")
    wide = torch.rand(12, 1024, 1024, device="cuda") * 4096
    high = torch.rand(12, 1024, 1024, device="cuda") * 2048
    bilinear_torch(source, wide, high, round_to_uint8=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    bilinear_torch(source, wide, high, round_to_uint8=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    print(f"cuda face sample {elapsed:.3f}s")
    assert elapsed < 1.0
