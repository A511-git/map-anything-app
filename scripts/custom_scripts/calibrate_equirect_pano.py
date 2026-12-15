#!/usr/bin/env python3
"""
Cut one equirectangular panorama and its depth into perspective faces, then
reconstruct them with calibrate_n_perspective_images.run_calibration.

The input folder holds matching pairs. The photo and the depth share a stem:

    uw/UwrTxNwMDP.jpg
    uw/UwrTxNwMDP.npy

The depth is metric radial distance on the same equirectangular layout. Row 0
is the top. The photo and the depth are both 2:1, and they may differ in size.

Faces are square views. The first num_faces look around the horizon, face k
at yaw k * 360/num_faces. Two more follow: the ceiling (pitch -90) and the
floor (pitch +90). Geometry follows scripts/extract_cubemap_faces.py:
pixel-center rays, the same yaw and pitch as its cubemap matrices, and a
Y-up camera-to-world pose with the panorama at the origin.

Each face is written for the calibration script, then the station folder is
replaced with the model outputs:

    {output}/pointcloud.ply
    {output}/cameras.json
    {output}/run.json
    {output}/intermediate/{stem}/{stem}_{k}.jpg
    {output}/intermediate/{stem}/{stem}_{k}.npy
    {output}/intermediate/{stem}/poses.json

The jpg is the extracted face. The npy left beside it is the model's Z depth.
poses.json is that station's MapAnything poses. K comes from the face size and
the field of view. It is OpenCV: the center of pixel u is coordinate u, so the
principal point is face_size/2 - 0.5.

Usage:
    python scripts/custom_scripts/calibrate_equirect_pano.py ^
        --input C:\\Users\\A-511\\Downloads\\jobdata\\input\\uw ^
        --output C:\\Users\\A-511\\Downloads\\jobdata\\output
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

repo_root = Path(__file__).resolve().parents[2]
scripts_dir = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

import numpy as np
from PIL import Image

from calibrate_n_perspective_images import run_calibration
from helper import StepClock, front_rotation

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
POSE_JSON_SUFFIX = "_poses_world_opencv_rdf.json"

# Camera-to-world for the panorama center. Columns are right, down, forward.
# Heading 0 looks along world -Z. World +Y is up.
FRONT_ROTATION = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

# extract_cubemap_faces.LOCAL_ROTATIONS for right, back, and left.
RIGHT_90 = np.array(
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
    dtype=np.float64,
)
BACK_180 = np.array(
    [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)
LEFT_270 = np.array(
    [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)
# extract_cubemap_faces.LOCAL_ROTATIONS for up and down.
UP_PITCH = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
DOWN_PITCH = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def natural_sort_key(value: str) -> list:
    import re

    return [
        int(text) if text.isdigit() else text.lower()
        for text in re.split(r"(\d+)", value)
    ]


def join_path_args(values: Any) -> str:
    if isinstance(values, list):
        return " ".join(values)
    return str(values)


def yaw_rotation(yaw_deg: float) -> np.ndarray:
    """Right-handed yaw about +Y (down). 90 degrees is the cubemap right face."""
    theta = np.deg2rad(yaw_deg)
    cos_yaw = float(np.cos(theta))
    sin_yaw = float(np.sin(theta))
    return np.array(
        [
            [cos_yaw, 0.0, sin_yaw],
            [0.0, 1.0, 0.0],
            [-sin_yaw, 0.0, cos_yaw],
        ],
        dtype=np.float64,
    )


def pitch_rotation(pitch_deg: float) -> np.ndarray:
    """Right-handed pitch about +X (right). Negative pitch looks at the ceiling."""
    pitch = np.deg2rad(pitch_deg)
    cos_pitch = float(np.cos(pitch))
    sin_pitch = float(np.sin(pitch))
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos_pitch, sin_pitch],
            [0.0, -sin_pitch, cos_pitch],
        ],
        dtype=np.float64,
    )


def face_rotation(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Face camera axes in the front frame. Columns are right, down, forward."""
    return yaw_rotation(yaw_deg) @ pitch_rotation(pitch_deg)


def face_directions(num_faces: int) -> List[Tuple[float, float, str]]:
    """Horizon views, then the ceiling, then the floor."""
    faces = [
        (index * 360.0 / num_faces, 0.0, "horizon")
        for index in range(num_faces)
    ]
    faces.append((0.0, -90.0, "ceiling"))
    faces.append((0.0, 90.0, "floor"))
    return faces


def assert_rotation(rotation: np.ndarray, label: str) -> None:
    if abs(float(np.linalg.det(rotation)) - 1.0) > 1e-6:
        raise AssertionError(f"{label}: det(R) = {np.linalg.det(rotation)} not +1")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise AssertionError(f"{label}: R is not orthonormal")


def assert_reference_geometry() -> None:
    """Lock the yaw and the OpenCV principal point to the cubemap sampler."""
    if not np.allclose(yaw_rotation(0.0), np.eye(3), atol=1e-8):
        raise AssertionError("yaw 0 is not the front face")
    if not np.allclose(yaw_rotation(90.0), RIGHT_90, atol=1e-8):
        raise AssertionError("yaw 90 is not the cubemap right face")
    if not np.allclose(yaw_rotation(180.0), BACK_180, atol=1e-8):
        raise AssertionError("yaw 180 is not the cubemap back face")
    if not np.allclose(yaw_rotation(270.0), LEFT_270, atol=1e-8):
        raise AssertionError("yaw 270 is not the cubemap left face")

    if not np.allclose(front_rotation(0.0), FRONT_ROTATION, atol=1e-8):
        raise AssertionError("heading 0 is not the panorama-center rotation")
    facing_heading = front_rotation(90.0)
    assert_rotation(facing_heading, "heading 90")
    if not np.allclose(facing_heading[:, 2], np.array([1.0, 0.0, 0.0]), atol=1e-8):
        raise AssertionError("heading 90 does not look along world +X")

    facing_right = FRONT_ROTATION @ yaw_rotation(90.0)
    assert_rotation(facing_right, "yaw 90 camera-to-world")
    if not np.allclose(facing_right[:, 2], np.array([1.0, 0.0, 0.0]), atol=1e-8):
        raise AssertionError("yaw 90 does not look along world +X")

    if not np.allclose(face_rotation(0.0, -90.0), UP_PITCH, atol=1e-8):
        raise AssertionError("pitch -90 is not the cubemap up face")
    if not np.allclose(face_rotation(0.0, 90.0), DOWN_PITCH, atol=1e-8):
        raise AssertionError("pitch +90 is not the cubemap down face")
    facing_up = FRONT_ROTATION @ face_rotation(0.0, -90.0)
    facing_down = FRONT_ROTATION @ face_rotation(0.0, 90.0)
    assert_rotation(facing_up, "ceiling camera-to-world")
    assert_rotation(facing_down, "floor camera-to-world")
    if not np.allclose(facing_up[:, 2], np.array([0.0, 1.0, 0.0]), atol=1e-8):
        raise AssertionError("the ceiling face does not look along world +Y")
    if not np.allclose(facing_down[:, 2], np.array([0.0, -1.0, 0.0]), atol=1e-8):
        raise AssertionError("the floor face does not look along world -Y")

    ray = np.array([0.0, 0.0, 1.0])
    lon = float(np.arctan2(ray[0], ray[2]))
    lat_up = float(np.arctan2(-ray[1], np.hypot(ray[0], ray[2])))
    if abs(lon) > 1e-8 or abs(lat_up) > 1e-8:
        raise AssertionError("the front optical axis is not the equirect center")

    face_size = 1024
    fov_deg = 90.0
    half = face_size / 2.0
    focal = half / np.tan(np.deg2rad(fov_deg) / 2.0)
    principal = half - 0.5
    for pixel in (0, 511, 512, 1023):
        sampled = (pixel + 0.5 - half) / focal
        opencv = (pixel - principal) / focal
        if abs(sampled - opencv) > 1e-12:
            raise AssertionError(
                f"OpenCV K does not match the sampled ray at pixel {pixel}"
            )


def intrinsics_opencv(face_size: int, fov_deg: float) -> Dict[str, float]:
    """Pinhole K in OpenCV pixel coordinates. Pixel u is centered at u."""
    half = face_size / 2.0
    focal = half / float(np.tan(np.deg2rad(fov_deg) / 2.0))
    principal = half - 0.5
    return {
        "fx": float(focal),
        "fy": float(focal),
        "cx": float(principal),
        "cy": float(principal),
    }


def column_major(rotation: np.ndarray, translation: np.ndarray) -> List[float]:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix.flatten(order="F").tolist()


def face_rays(
    face_size: int, fov_deg: float, yaw_deg: float, pitch_deg: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera rays (x, y, 1), their direction in the front frame, and R_local.

    Pixel centers are (u + 0.5, v + 0.5), matching extract_cubemap_faces.sample_face.
    """
    half = face_size / 2.0
    tan_half = float(np.tan(np.deg2rad(fov_deg) / 2.0))
    columns = ((np.arange(face_size, dtype=np.float64) + 0.5 - half) / half) * tan_half
    rows = ((np.arange(face_size, dtype=np.float64) + 0.5 - half) / half) * tan_half
    grid_x, grid_y = np.meshgrid(columns, rows)
    camera_rays = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1)
    local = face_rotation(yaw_deg, pitch_deg)
    front_rays = camera_rays @ local.T
    return camera_rays, front_rays, local


def lon_lat(front_rays: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    x = front_rays[..., 0]
    y = front_rays[..., 1]
    z = front_rays[..., 2]
    longitude = np.arctan2(x, z)
    latitude_up = np.arctan2(-y, np.hypot(x, z))
    return longitude, latitude_up


def equirect_maps(
    longitude: np.ndarray, latitude_up: np.ndarray, width: int, height: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Map angles onto an equirect. Scale by W and H, then wrap x and clamp y."""
    map_x = np.mod((longitude / (2.0 * np.pi) + 0.5) * width, width)
    map_y = np.clip((0.5 - latitude_up / np.pi) * height, 0.0, height - 1.0)
    return map_x, map_y


_SAMPLING_MAPS: Dict[tuple, Dict[str, Any]] = {}


def build_sampling_maps(
    face_size: int,
    fov_deg: float,
    num_faces: int,
    image_width: int,
    image_height: int,
    depth_width: int,
    depth_height: int,
    device,
):
    """Stack the face sample maps. Heading is not an input; the pose uses it later.

    The math matches face_rays, lon_lat, and equirect_maps in float64.
    """
    import torch

    half = face_size / 2.0
    tan_half = float(np.tan(np.deg2rad(fov_deg) / 2.0))
    columns = (
        (torch.arange(face_size, dtype=torch.float64, device=device) + 0.5 - half) / half
    ) * tan_half
    rows = (
        (torch.arange(face_size, dtype=torch.float64, device=device) + 0.5 - half) / half
    ) * tan_half
    grid_x, grid_y = torch.meshgrid(columns, rows, indexing="xy")
    camera_rays = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)
    rho = torch.sqrt(grid_x * grid_x + grid_y * grid_y + 1.0)
    color_x = []
    color_y = []
    depth_x = []
    depth_y = []
    rhos = []
    for yaw_deg, pitch_deg, _name in face_directions(num_faces):
        local = torch.as_tensor(
            face_rotation(yaw_deg, pitch_deg), dtype=torch.float64, device=device
        )
        front = camera_rays @ local.transpose(0, 1)
        longitude = torch.atan2(front[..., 0], front[..., 2])
        latitude_up = torch.atan2(
            -front[..., 1], torch.hypot(front[..., 0], front[..., 2])
        )
        color_x.append(
            torch.remainder((longitude / (2.0 * torch.pi) + 0.5) * image_width, image_width)
        )
        color_y.append(
            ((0.5 - latitude_up / torch.pi) * image_height).clamp(0.0, image_height - 1.0)
        )
        depth_x.append(
            torch.remainder((longitude / (2.0 * torch.pi) + 0.5) * depth_width, depth_width)
        )
        depth_y.append(
            ((0.5 - latitude_up / torch.pi) * depth_height).clamp(0.0, depth_height - 1.0)
        )
        rhos.append(rho)
    return {
        "color_x": torch.stack(color_x),
        "color_y": torch.stack(color_y),
        "depth_x": torch.stack(depth_x),
        "depth_y": torch.stack(depth_y),
        "rho": torch.stack(rhos),
    }


def cached_sampling_maps(
    face_size: int,
    fov_deg: float,
    num_faces: int,
    image_width: int,
    image_height: int,
    depth_width: int,
    depth_height: int,
    device,
):
    """Reuse maps for the same face size, field of view, and image sizes."""
    import torch

    torch_device = torch.device(device)
    key = (
        face_size,
        float(fov_deg),
        num_faces,
        image_width,
        image_height,
        depth_width,
        depth_height,
        torch_device.type,
        torch_device.index,
    )
    found = _SAMPLING_MAPS.get(key)
    if found is None:
        found = build_sampling_maps(
            face_size,
            fov_deg,
            num_faces,
            image_width,
            image_height,
            depth_width,
            depth_height,
            torch_device,
        )
        _SAMPLING_MAPS[key] = found
    return found


def bilinear_rgb(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    wx = (map_x - x0).astype(np.float32)[..., None]
    wy = (map_y - y0).astype(np.float32)[..., None]
    x0 = np.mod(x0, width)
    x1 = np.mod(x0 + 1, width)
    y0 = np.clip(y0, 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    top = image[y0, x0].astype(np.float32) * (1.0 - wx) + image[y0, x1].astype(np.float32) * wx
    bot = image[y1, x0].astype(np.float32) * (1.0 - wx) + image[y1, x1].astype(np.float32) * wx
    sampled = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(sampled), 0, 255).astype(np.uint8)


def bilinear_depth(depth: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Same wrap and clamp as the color sampler, kept in float meters."""
    height, width = depth.shape[:2]
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    wx = (map_x - x0).astype(np.float64)
    wy = (map_y - y0).astype(np.float64)
    x0 = np.mod(x0, width)
    x1 = np.mod(x0 + 1, width)
    y0 = np.clip(y0, 0, height - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    values = depth.astype(np.float64)
    top = values[y0, x0] * (1.0 - wx) + values[y0, x1] * wx
    bot = values[y1, x0] * (1.0 - wx) + values[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def sampling_device(device: Optional[str]):
    """CUDA when the run asks for it or when the choice is left open and a GPU is present."""
    import torch

    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def release_cuda_cache(device) -> None:
    """Return unused face-sampling blocks to the driver. Live tensors must already be dropped."""
    import gc

    import torch

    if getattr(device, "type", None) != "cuda":
        return
    gc.collect()
    torch.cuda.empty_cache()


def _grid_sample_equirect(sources, map_x, map_y, *, round_to_uint8: bool):
    """Fused float32 bilinear sampling with wrap-x and clamp-y via F.grid_sample.

    sources: (batch, height, width) or (batch, height, width, channels).
    map_x, map_y: (..., out_h, out_w) in pixel coordinates.
    """
    import torch
    import torch.nn.functional as F

    batch, height, width = sources.shape[:3]
    has_channels = sources.ndim == 4
    if has_channels:
        src = sources.permute(0, 3, 1, 2).to(torch.float32)
    else:
        src = sources.unsqueeze(1).to(torch.float32)

    # Wrap column 0 onto the right edge so align_corners=True interpolates [W-1, W) -> [W-1, 0].
    src_wrapped = torch.cat([src, src[..., :1]], dim=-1)

    x_norm = (2.0 * torch.remainder(map_x.to(torch.float32), float(width)) / float(width)) - 1.0
    if height > 1:
        y_clamped = map_y.to(torch.float32).clamp(0.0, float(height - 1))
        y_norm = (2.0 * y_clamped / float(height - 1)) - 1.0
    else:
        y_norm = torch.zeros_like(x_norm)

    grid = torch.stack([x_norm, y_norm], dim=-1)
    leading_shape = grid.shape[:-3]
    out_h, out_w = grid.shape[-3:-1]
    if leading_shape:
        flat_faces = int(np.prod(leading_shape))
        grid_2d = grid.reshape(1, flat_faces * out_h, out_w, 2).expand(batch, -1, -1, -1)
    else:
        flat_faces = 1
        grid_2d = grid.unsqueeze(0).expand(batch, -1, -1, -1)

    sampled = F.grid_sample(
        src_wrapped,
        grid_2d,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    if leading_shape:
        sampled = sampled.reshape(batch, src.shape[1], *leading_shape, out_h, out_w)
        if has_channels:
            sampled = sampled.permute(0, *range(2, 2 + len(leading_shape)), -2, -1, 1)
        else:
            sampled = sampled.squeeze(1)
    else:
        if has_channels:
            sampled = sampled.permute(0, 2, 3, 1)
        else:
            sampled = sampled.squeeze(1)

    if round_to_uint8:
        return torch.clamp(torch.round(sampled), 0, 255).to(torch.uint8)
    return sampled


def bilinear_torch(source, map_x, map_y, *, round_to_uint8: bool):
    """Wrap-x, clamp-y bilinear sample. map_x and map_y may be a stack of faces."""
    return _grid_sample_equirect(
        source.unsqueeze(0), map_x, map_y, round_to_uint8=round_to_uint8
    ).squeeze(0)


def bilinear_torch_batch(sources, map_x, map_y, *, round_to_uint8: bool):
    """Same sampler as bilinear_torch for a stack of equirects.

    sources is (batch, height, width) or (batch, height, width, channels).
    map_x and map_y are shared by every image in the stack.
    """
    return _grid_sample_equirect(sources, map_x, map_y, round_to_uint8=round_to_uint8)


def prepare_depth(array: np.ndarray, path: Path) -> np.ndarray:
    depth = np.asarray(array)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(
            f"Depth file {path.name} has shape {depth.shape}. Expected a 2D equirect."
        )
    return depth


def require_equirect(width: int, height: int, label: str) -> None:
    if height <= 0 or width != 2 * height:
        raise ValueError(f"{label} must be a 2:1 equirect, got {width}x{height}.")


def find_pairs(input_dir: Path) -> List[Tuple[Path, Path]]:
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")
    images = [
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    images.sort(key=lambda path: natural_sort_key(path.name))
    if not images:
        raise FileNotFoundError(f"No panorama images in {input_dir}.")
    pairs: List[Tuple[Path, Path]] = []
    for image_path in images:
        depth_path = image_path.with_suffix(".npy")
        if not depth_path.is_file():
            raise FileNotFoundError(
                f"{image_path.name} needs a depth file named {depth_path.name}."
            )
        pairs.append((image_path, depth_path))
    return pairs


def scene_output_dir(output_dir: Path, _input_dir: Path) -> Path:
    """Use the output folder as given. The input folder name is not appended."""
    return output_dir


def write_faces(
    image_path: Path,
    depth_path: Path,
    intermediate_dir: Path,
    face_size: int,
    fov_deg: float,
    num_faces: int,
    position: Optional[np.ndarray] = None,
    heading_deg: float = 0.0,
    device: Optional[str] = None,
    clock: Optional[StepClock] = None,
) -> Dict[Path, Tuple[np.ndarray, np.ndarray]]:
    """Cut one panorama. position and heading_deg place it in the shared world.

    Heading 0 and a zero position keep the panorama at the origin, looking
    along world -Z. The face image and its depth stay in the local face frame.
    Sampling runs on CUDA when that device is selected. The returned map is
    each saved face image path to its RGB array and Z-depth array.
    """
    import torch

    if clock is None:
        clock = StepClock()
    started = time.perf_counter()
    with Image.open(image_path) as image:
        equirect = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    if equirect.ndim != 3 or equirect.shape[2] != 3:
        raise ValueError(f"{image_path.name} is not an RGB image.")
    image_height, image_width = equirect.shape[:2]
    require_equirect(image_width, image_height, image_path.name)

    depth = prepare_depth(np.load(depth_path), depth_path)
    depth_height, depth_width = depth.shape
    require_equirect(depth_width, depth_height, depth_path.name)
    load_s = time.perf_counter() - started

    if position is None:
        position = np.zeros(3, dtype=np.float64)
    else:
        position = np.asarray(position, dtype=np.float64).reshape(3)
    station_rotation = front_rotation(heading_deg)

    intrinsics = intrinsics_opencv(face_size, fov_deg)
    frames: List[Dict[str, Any]] = []
    stem = image_path.stem
    station_dir = intermediate_dir / stem
    station_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"  position [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]  "
        f"heading {heading_deg:.2f}"
    )
    torch_device = sampling_device(device)
    ray_started = time.perf_counter()
    prepared: List[Dict[str, Any]] = []
    for index, (yaw_deg, pitch_deg, name) in enumerate(face_directions(num_faces)):
        rotation = station_rotation @ face_rotation(yaw_deg, pitch_deg)
        assert_rotation(rotation, f"{stem} face {index}")
        prepared.append(
            {
                "index": index,
                "name": name,
                "yaw_deg": yaw_deg,
                "pitch_deg": pitch_deg,
                "rotation": rotation,
            }
        )
    maps = cached_sampling_maps(
        face_size,
        fov_deg,
        num_faces,
        image_width,
        image_height,
        depth_width,
        depth_height,
        torch_device,
    )
    rays_s = time.perf_counter() - ray_started

    sample_started = time.perf_counter()
    equirect_t = torch.from_numpy(np.ascontiguousarray(equirect)).to(torch_device)
    depth_t = torch.from_numpy(np.ascontiguousarray(depth)).to(torch_device)
    color_x = maps["color_x"]
    color_y = maps["color_y"]
    depth_x = maps["depth_x"]
    depth_y = maps["depth_y"]
    rho = maps["rho"]
    face_rgb = bilinear_torch(equirect_t, color_x, color_y, round_to_uint8=True)
    radial = bilinear_torch(depth_t, depth_x, depth_y, round_to_uint8=False)
    depth_z = radial / rho.to(torch.float32)
    depth_z = torch.nan_to_num(depth_z, nan=0.0, posinf=0.0, neginf=0.0)
    depth_z = torch.where(depth_z > 0.0, depth_z, torch.zeros_like(depth_z)).to(torch.float32)
    face_rgb_np = np.array(face_rgb.detach().cpu().numpy(), copy=True)
    depth_np = np.array(depth_z.detach().cpu().numpy(), dtype=np.float32, copy=True)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    sample_s = time.perf_counter() - sample_started
    del equirect_t, depth_t, color_x, color_y, depth_x, depth_y, rho
    del face_rgb, radial, depth_z
    cache_started = time.perf_counter()
    release_cuda_cache(torch_device)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    cache_s = time.perf_counter() - cache_started

    loaded: Dict[Path, Tuple[np.ndarray, np.ndarray]] = {}
    save_started = time.perf_counter()
    for item, rgb, face_depth in zip(prepared, face_rgb_np, depth_np):
        index = item["index"]
        face_image = station_dir / f"{stem}_{index}.jpg"
        rgb = np.ascontiguousarray(rgb)
        face_depth = np.ascontiguousarray(face_depth, dtype=np.float32)
        Image.fromarray(rgb, mode="RGB").save(face_image, quality=95)
        np.save(station_dir / f"{stem}_{index}.npy", face_depth)
        loaded[face_image] = (rgb, face_depth)
        frames.append(
            {
                "index": index,
                "image": f"{index}.jpg",
                "intrinsicsImage": intrinsics,
                "cameraToWorld": column_major(item["rotation"], position),
            }
        )
        print(
            f"  {face_image.name}  {item['name']}  "
            f"yaw={item['yaw_deg']:.1f}  pitch={item['pitch_deg']:.1f}"
        )

    pose_path = station_dir / f"{stem}{POSE_JSON_SUFFIX}"
    payload = {"frames": frames}
    with pose_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"  {pose_path.name}")
    save_s = time.perf_counter() - save_started
    clock.lap(
        f"split {stem}  load {load_s:.2f}s  rays {rays_s:.2f}s  "
        f"sample {sample_s:.2f}s  save {save_s:.2f}s  cache {cache_s:.2f}s"
    )
    return loaded


def station_batches(stations: List[Dict[str, Any]], batch_size: int = 10) -> List[List[Dict[str, Any]]]:
    """Split stations into groups of batch_size. The last group can be smaller."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    return [stations[start : start + batch_size] for start in range(0, len(stations), batch_size)]


def write_face_batch(
    stations: List[Dict[str, Any]],
    intermediate_dir: Path,
    face_size: int,
    fov_deg: float,
    num_faces: int,
    device: Optional[str] = None,
    clock: Optional[StepClock] = None,
    save_depth_npy: bool = True,
) -> Dict[Path, Tuple[np.ndarray, np.ndarray]]:
    """Cut up to one batch of panoramas and free the CUDA cache once at the end.

    Stations that share an image size and a depth size are sampled in one GPU pass.
    """
    import torch

    if not stations:
        return {}
    if clock is None:
        clock = StepClock()
    started = time.perf_counter()

    def _load_one(station: Dict[str, Any]) -> Dict[str, Any]:
        image_path = station["image_path"]
        depth_path = station["depth_path"]
        with Image.open(image_path) as image:
            equirect = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        if equirect.ndim != 3 or equirect.shape[2] != 3:
            raise ValueError(f"{image_path.name} is not an RGB image.")
        image_height, image_width = equirect.shape[:2]
        require_equirect(image_width, image_height, image_path.name)
        depth = np.ascontiguousarray(prepare_depth(np.load(depth_path), depth_path), dtype=np.float32)
        depth_height, depth_width = depth.shape
        require_equirect(depth_width, depth_height, depth_path.name)
        position = station.get("position")
        if position is None:
            position = np.zeros(3, dtype=np.float64)
        else:
            position = np.asarray(position, dtype=np.float64).reshape(3)
        return {
            "image_path": image_path,
            "depth_path": depth_path,
            "equirect": equirect,
            "depth": depth,
            "position": position,
            "heading": float(station.get("heading") or 0.0),
            "scan_index": station.get("scan_index"),
            "image_width": image_width,
            "image_height": image_height,
            "depth_width": depth_width,
            "depth_height": depth_height,
        }

    max_workers = min(len(stations), max(1, os.cpu_count() or 4), 8)
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            prepared_stations = list(pool.map(_load_one, stations))
    else:
        prepared_stations = [_load_one(stations[0])]
    load_s = time.perf_counter() - started

    torch_device = sampling_device(device)
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    group_order: List[tuple] = []
    for item in prepared_stations:
        key = (item["image_width"], item["image_height"], item["depth_width"], item["depth_height"])
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append(item)

    ray_started = time.perf_counter()
    grouped_maps = {}
    for key in group_order:
        image_width, image_height, depth_width, depth_height = key
        grouped_maps[key] = cached_sampling_maps(
            face_size,
            fov_deg,
            num_faces,
            image_width,
            image_height,
            depth_width,
            depth_height,
            torch_device,
        )
    rays_s = time.perf_counter() - ray_started

    sample_started = time.perf_counter()
    intrinsics = intrinsics_opencv(face_size, fov_deg)
    directions = face_directions(num_faces)
    for key in group_order:
        items = groups[key]
        maps = grouped_maps[key]
        rgb = torch.from_numpy(np.stack([item["equirect"] for item in items])).to(torch_device)
        depth_stack = torch.from_numpy(np.stack([item["depth"] for item in items])).to(torch_device)
        face_rgb = bilinear_torch_batch(rgb, maps["color_x"], maps["color_y"], round_to_uint8=True)
        radial = bilinear_torch_batch(depth_stack, maps["depth_x"], maps["depth_y"], round_to_uint8=False)
        depth_z = radial / maps["rho"].unsqueeze(0).to(torch.float32)
        depth_z = torch.nan_to_num(depth_z, nan=0.0, posinf=0.0, neginf=0.0)
        depth_z = torch.where(depth_z > 0.0, depth_z, torch.zeros_like(depth_z)).to(torch.float32)
        rgb_np = np.array(face_rgb.detach().cpu().numpy(), copy=True)
        depth_np = np.array(depth_z.detach().cpu().numpy(), dtype=np.float32, copy=True)
        for item, station_rgb, station_depth in zip(items, rgb_np, depth_np):
            item["face_rgb"] = station_rgb
            item["face_depth"] = station_depth
        del rgb, depth_stack, face_rgb, radial, depth_z
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    sample_s = time.perf_counter() - sample_started
    cache_started = time.perf_counter()
    release_cuda_cache(torch_device)
    if torch_device.type == "cuda":
        torch.cuda.synchronize()
    cache_s = time.perf_counter() - cache_started

    loaded: Dict[Path, Tuple[np.ndarray, np.ndarray]] = {}
    save_started = time.perf_counter()
    save_tasks: List[Tuple[Path, Path, np.ndarray, np.ndarray]] = []
    for item in prepared_stations:
        stem = item["image_path"].stem
        station_dir = intermediate_dir / stem
        station_dir.mkdir(parents=True, exist_ok=True)
        position = item["position"]
        chain = item.get("scan_index")
        chain_label = ""
        if chain is not None:
            chain_label = f"  scan {chain if chain < 999999 else 'none'}"
        print(
            f"{item['image_path'].name} + {item['depth_path'].name}{chain_label}\n"
            f"  position [{position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}]  "
            f"heading {item['heading']:.2f}"
        )
        station_rotation = front_rotation(item["heading"])
        frames: List[Dict[str, Any]] = []
        for index, (yaw_deg, pitch_deg, name) in enumerate(directions):
            rotation = station_rotation @ face_rotation(yaw_deg, pitch_deg)
            assert_rotation(rotation, f"{stem} face {index}")
            face_image = station_dir / f"{stem}_{index}.jpg"
            depth_file = station_dir / f"{stem}_{index}.npy"
            rgb = np.ascontiguousarray(item["face_rgb"][index])
            face_depth = np.ascontiguousarray(item["face_depth"][index], dtype=np.float32)
            save_tasks.append((face_image, depth_file, rgb, face_depth))
            loaded[face_image] = (rgb, face_depth)
            frames.append(
                {
                    "index": index,
                    "image": f"{index}.jpg",
                    "intrinsicsImage": intrinsics,
                    "cameraToWorld": column_major(rotation, position),
                }
            )
            print(f"  {face_image.name}  {name}  yaw={yaw_deg:.1f}  pitch={pitch_deg:.1f}")
        pose_path = station_dir / f"{stem}{POSE_JSON_SUFFIX}"
        with pose_path.open("w", encoding="utf-8") as handle:
            json.dump({"frames": frames}, handle, indent=2)
            handle.write("\n")
        print(f"  {pose_path.name}")

    def _write_one(task: Tuple[Path, Path, np.ndarray, np.ndarray]) -> None:
        face_image, depth_file, rgb, face_depth = task
        Image.fromarray(rgb, mode="RGB").save(face_image, quality=95)
        if save_depth_npy:
            np.save(depth_file, face_depth)

    io_workers = min(len(save_tasks), max(1, os.cpu_count() or 4), 8)
    if io_workers > 1:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            list(pool.map(_write_one, save_tasks))
    else:
        for task in save_tasks:
            _write_one(task)
    save_s = time.perf_counter() - save_started
    first = stations[0]["image_path"].stem
    last = stations[-1]["image_path"].stem
    label = first if first == last else f"{first}..{last}"
    clock.lap(
        f"split batch {len(stations)} {label}  load {load_s:.2f}s  rays {rays_s:.2f}s  "
        f"sample {sample_s:.2f}s  save {save_s:.2f}s  cache {cache_s:.2f}s"
    )
    return loaded


def arrange_station_outputs(scene_dir: Path) -> None:
    """Move model depth and model poses into each station folder.

    The extracted face jpg stays. The sibling npy becomes the model's Z depth.
    poses.json replaces the pose file that was passed into MapAnything.
    """
    cameras_path = scene_dir / "cameras.json"
    with cameras_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    cameras = payload.get("cameras") or []
    by_station: Dict[str, List[Dict[str, Any]]] = {}
    for record in cameras:
        image_name = str(record.get("image") or "")
        stem = Path(image_name).stem
        station = record.get("scene") or stem.rsplit("_", 1)[0]
        station_dir = scene_dir / "intermediate" / str(station)
        src = scene_dir / "depths" / f"{stem}_depth.npy"
        dst = station_dir / f"{stem}.npy"
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)
        if dst.is_file():
            record["depth"] = dst.relative_to(scene_dir).as_posix()
        by_station.setdefault(str(station), []).append(record)

    for station, records in by_station.items():
        records.sort(key=lambda item: item.get("frameIndex") if item.get("frameIndex") is not None else 10**9)
        station_dir = scene_dir / "intermediate" / station
        frames = [
            {
                "index": record.get("frameIndex"),
                "image": record.get("image"),
                "metricScale": record.get("metricScale"),
                "intrinsicsImage": record.get("intrinsicsImage"),
                "cameraToWorld": record.get("cameraToWorld"),
            }
            for record in records
        ]
        pose_path = station_dir / "poses.json"
        with pose_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "comment": (
                        "MapAnything calibrated poses for this station. "
                        "cameraToWorld is the model pose in the view-0 frame."
                    ),
                    "frames": frames,
                },
                handle,
                indent=2,
            )
            handle.write("\n")
        input_pose = station_dir / f"{station}{POSE_JSON_SUFFIX}"
        if input_pose.is_file():
            input_pose.unlink()
        print(f"Saved poses -> {pose_path}")

    depth_dir = scene_dir / "depths"
    if depth_dir.is_dir() and not any(depth_dir.iterdir()):
        depth_dir.rmdir()
    with cameras_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def split_and_calibrate(
    input_dir: Path,
    output_dir: Path,
    *,
    face_size: int = 1024,
    fov_deg: float = 90.0,
    num_faces: int = 10,
    voxel_size: Optional[float] = 0.01,
    dense: bool = False,
    max_depth: Optional[float] = 50.0,
    minibatch_size: int = 1,
    dino_batch: Optional[int] = None,
    model_name: str = "facebook/map-anything",
    checkpoint_dir: Optional[Path] = None,
    device: Optional[str] = None,
    ignore_calibration_inputs: bool = False,
    ignore_depth_inputs: bool = False,
    ignore_pose_inputs: bool = False,
    ignore_depth_scale_inputs: bool = False,
    ignore_pose_scale_inputs: bool = False,
) -> None:
    if face_size < 2:
        raise ValueError("--face_size must be at least 2.")
    if num_faces < 2:
        raise ValueError("--num_faces must be at least 2.")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError("--fov must be greater than 0 and less than 180.")
    assert_reference_geometry()

    pairs = find_pairs(input_dir)
    scene_dir = scene_output_dir(output_dir, input_dir)
    intermediate_dir = scene_dir / "intermediate"
    intermediate_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Splitting {len(pairs)} panorama(s) into {num_faces} horizon faces "
        f"plus ceiling and floor, at {face_size}px, {fov_deg:.1f} deg FOV."
    )
    print(f"Intermediate: {intermediate_dir}")
    clock = StepClock()
    loaded_faces: Dict[Path, Tuple[np.ndarray, np.ndarray]] = {}
    for image_path, depth_path in pairs:
        print(f"{image_path.name} + {depth_path.name}")
        loaded_faces.update(
            write_faces(
                image_path,
                depth_path,
                intermediate_dir,
                face_size,
                fov_deg,
                num_faces,
                device=device,
                clock=clock,
            )
        )

    run_calibration(
        input_dir=intermediate_dir,
        output_dir=scene_dir,
        voxel_size=voxel_size,
        dense=dense,
        max_depth=max_depth,
        minibatch_size=minibatch_size,
        dino_batch=dino_batch,
        model_name=model_name,
        checkpoint_dir=checkpoint_dir,
        device=device,
        ignore_calibration_inputs=ignore_calibration_inputs,
        ignore_depth_inputs=ignore_depth_inputs,
        ignore_pose_inputs=ignore_pose_inputs,
        ignore_depth_scale_inputs=ignore_depth_scale_inputs,
        ignore_pose_scale_inputs=ignore_pose_scale_inputs,
        correct_pose=False,
        loaded_faces=loaded_faces,
        clock=clock,
    )
    arrange_station_outputs(scene_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split an equirectangular panorama and its depth into perspective "
            "faces, then reconstruct them with calibrate_n_perspective_images."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Folder of matching panorama images and .npy depth maps.",
    )
    parser.add_argument(
        "--output",
        "-o",
        nargs="+",
        default=["output"],
        help="Output directory. Results are written directly into this folder.",
    )
    parser.add_argument(
        "--num_faces",
        type=int,
        default=10,
        help="Number of views around the horizon (default: 10). Ceiling and floor are added after these.",
    )
    parser.add_argument(
        "--face_size",
        type=int,
        default=1024,
        help="Width and height of each square face in pixels (default: 1024).",
    )
    parser.add_argument(
        "--fov",
        type=float,
        default=90.0,
        help="Horizontal and vertical field of view in degrees (default: 90).",
    )
    parser.add_argument(
        "--voxel_size",
        type=float,
        default=0.01,
        help="Voxel downsampling grid size in meters (default: 0.01).",
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        default=False,
        help="Export the full dense point cloud without voxel downsampling.",
    )
    parser.add_argument(
        "--max_depth",
        type=float,
        default=50.0,
        help="Maximum depth cutoff in meters (default: 50).",
    )
    parser.add_argument(
        "--minibatch_size",
        type=int,
        default=1,
        help="Minibatch size for memory-efficient head inference (default: 1).",
    )
    parser.add_argument(
        "--dino_batch",
        type=int,
        default=None,
        help="Number of images per DINOv2 forward. Omit to encode every view at once.",
    )
    parser.add_argument(
        "--ignore_calibration_inputs",
        action="store_true",
        default=False,
        help="Do not pass K from the pose JSON.",
    )
    parser.add_argument(
        "--ignore_depth_inputs",
        action="store_true",
        default=False,
        help="Do not pass the sibling .npy depth.",
    )
    parser.add_argument(
        "--ignore_pose_inputs",
        action="store_true",
        default=False,
        help="Do not pass cameraToWorld from the pose JSON.",
    )
    parser.add_argument(
        "--ignore_depth_scale_inputs",
        action="store_true",
        default=False,
        help="Do not tell the model that the depth is metric.",
    )
    parser.add_argument(
        "--ignore_pose_scale_inputs",
        action="store_true",
        default=False,
        help="Do not tell the model that the poses are metric.",
    )
    parser.add_argument(
        "--apache",
        action="store_true",
        help="Use the Apache 2.0 checkpoint (facebook/map-anything-apache).",
    )
    parser.add_argument(
        "--checkpoint_dir",
        nargs="+",
        default=[str(repo_root / "checkpoints")],
        help="Folder for model weights. Created if missing (default: <repo>/checkpoints).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device ('cuda', 'cpu', or auto-detect).",
    )
    args = parser.parse_args()
    if args.dino_batch is not None and args.dino_batch < 1:
        parser.error("--dino_batch must be >= 1")
    model_name = "facebook/map-anything-apache" if args.apache else "facebook/map-anything"
    split_and_calibrate(
        input_dir=Path(join_path_args(args.input)),
        output_dir=Path(join_path_args(args.output)),
        face_size=args.face_size,
        fov_deg=args.fov,
        num_faces=args.num_faces,
        voxel_size=None if args.dense else args.voxel_size,
        dense=args.dense,
        max_depth=args.max_depth,
        minibatch_size=args.minibatch_size,
        dino_batch=args.dino_batch,
        model_name=model_name,
        checkpoint_dir=Path(join_path_args(args.checkpoint_dir)),
        device=args.device,
        ignore_calibration_inputs=args.ignore_calibration_inputs,
        ignore_depth_inputs=args.ignore_depth_inputs,
        ignore_pose_inputs=args.ignore_pose_inputs,
        ignore_depth_scale_inputs=args.ignore_depth_scale_inputs,
        ignore_pose_scale_inputs=args.ignore_pose_scale_inputs,
    )


if __name__ == "__main__":
    main()
