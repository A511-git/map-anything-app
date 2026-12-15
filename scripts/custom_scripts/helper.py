"""Helpers for the equirect panorama calibration scripts.

Jobdata reading, the panorama heading rotation, and the binary PLY writer.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


class StepClock:
    """Print how long the latest stage took and how long the run has taken."""

    def __init__(self) -> None:
        now = time.perf_counter()
        self.started = now
        self._last = now

    def lap(self, label: str) -> float:
        now = time.perf_counter()
        step = now - self._last
        total = now - self.started
        self._last = now
        print(f"[+{step:7.2f}s | total {total:7.2f}s] {label}")
        return step


def front_rotation(heading_deg: float) -> np.ndarray:
    """Camera-to-world rotation for the panorama center (the front face)."""
    theta = np.deg2rad(heading_deg)
    c = float(np.cos(theta))
    s = float(np.sin(theta))
    # Clockwise from above: at 0° forward is world -Z, at 90° forward is world +X.
    # Columns are right, down, forward. This matches column-major originPose.
    return np.array(
        [[c, 0.0, s], [0.0, -1.0, 0.0], [s, 0.0, -c]],
        dtype=np.float64,
    )


def load_metadata(path: Path) -> list[dict]:
    with path.open() as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise SystemExit(f"error: {path} must be a JSON array of panorama records")
    return data


def index_records(records: list[dict]) -> dict[str, dict]:
    indexed = {}
    for record in records:
        job_id = record.get("jobId")
        if not job_id:
            raise SystemExit("error: a metadata record is missing jobId")
        if job_id in indexed:
            raise SystemExit(f"error: duplicate jobId {job_id}")
        indexed[job_id] = record
    return indexed


def origin_xyz(record: dict) -> np.ndarray | None:
    arkit = record.get("arKitData") or {}
    origin = arkit.get("origin")
    if not origin:
        return None
    return np.array([origin["x"], origin["y"], origin["z"]], dtype=np.float64)


def extract_heading(record: dict) -> Optional[float]:
    """magneticHeading, then originHeading, then the other heading fields."""
    heading = record.get("magneticHeading")
    if heading is not None:
        try:
            return float(heading)
        except (TypeError, ValueError):
            pass
    arkit = record.get("arKitData") or {}
    heading = arkit.get("originHeading")
    if heading is not None:
        try:
            return float(heading)
        except (TypeError, ValueError):
            pass
    for key in ("headingAtPlace", "heading"):
        heading = record.get(key)
        if heading is None:
            heading = arkit.get(key)
        if heading is not None:
            try:
                return float(heading)
            except (TypeError, ValueError):
                pass
    return None


def scan_chain_index(record: dict) -> int:
    """scanChain.index, or a large number when the record is not in a chain."""
    chain = record.get("scanChain")
    if isinstance(chain, dict) and "index" in chain:
        try:
            return int(chain["index"])
        except (TypeError, ValueError):
            pass
    return 999999


def write_binary_ply(
    filepath: str | Path,
    points: np.ndarray,
    colors: np.ndarray,
) -> None:
    """Write a binary little-endian PLY. 15 bytes per point: float32 xyz, uint8 rgb."""
    points = np.ascontiguousarray(points, dtype=np.float32)
    colors = np.ascontiguousarray(colors, dtype=np.uint8)
    num_pts = len(points)

    ply_dtype = np.dtype([
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ])

    vertex_data = np.empty(num_pts, dtype=ply_dtype)
    vertex_data["x"] = points[:, 0]
    vertex_data["y"] = points[:, 1]
    vertex_data["z"] = points[:, 2]
    vertex_data["red"] = colors[:, 0]
    vertex_data["green"] = colors[:, 1]
    vertex_data["blue"] = colors[:, 2]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {num_pts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    with open(filepath, "wb") as handle:
        handle.write(header)
        vertex_data.tofile(handle)


def numpy_voxel_indices(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """First point in each voxel, in the same order as np.unique on the voxel key."""
    coords = np.floor(points / voxel_size).astype(np.int32)
    coords_view = np.ascontiguousarray(coords).view(
        np.dtype((np.void, coords.dtype.itemsize * 3))
    )
    _, unique_indices = np.unique(coords_view, return_index=True)
    return unique_indices


def torch_voxel_indices(points, voxel_size: float, device):
    """Same kept points as numpy_voxel_indices. None when the voxel key does not fit."""
    import torch

    if isinstance(points, torch.Tensor):
        pts = points.to(device=device, dtype=torch.float32).contiguous()
    else:
        pts = torch.as_tensor(np.ascontiguousarray(points), device=device)
    coords32 = torch.floor(pts / voxel_size).to(torch.int32)
    coords64 = coords32.to(torch.int64)
    shifted = coords64 - coords64.amin(dim=0)
    span = shifted.amax(dim=0) + 1
    span_values = [int(span[0]), int(span[1]), int(span[2])]
    if min(span_values) <= 0 or span_values[0] * span_values[1] * span_values[2] >= 2**63:
        return None
    keys = (
        shifted[:, 0]
        + span[0] * shifted[:, 1]
        + (span[0] * span[1]) * shifted[:, 2]
    )
    unique_keys, inverse = torch.unique(keys, return_inverse=True, sorted=True)
    order = torch.arange(keys.shape[0], device=device)
    first = torch.full(
        (int(unique_keys.shape[0]),),
        keys.shape[0],
        dtype=torch.long,
        device=device,
    )
    first.scatter_reduce_(0, inverse, order, reduce="amin", include_self=True)
    first_cpu = first.detach().cpu().numpy()
    kept = np.ascontiguousarray(coords32.detach().cpu().numpy()[first_cpu])
    key_view = kept.view(np.dtype((np.void, kept.dtype.itemsize * 3))).ravel()
    return first_cpu[np.argsort(key_view, kind="mergesort")]


def export_point_cloud(
    output_path: str,
    points,
    colors,
    voxel_size: Optional[float] = 0.01,
    camera_markers: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    dense: bool = False,
    verbose: bool = True,
) -> None:
    """Save a binary little-endian PLY, with optional voxel downsampling.

    Default voxel_size is 0.01 (1 cm). dense=True keeps every point.
    """
    out_dir = Path(output_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    is_tensor = hasattr(points, "detach")
    num_points = int(points.shape[0])

    if dense:
        voxel_size = None
        if verbose:
            print(f"Full dense mode: preserving all {num_points:,} points without downsampling.")

    if voxel_size is not None and voxel_size > 0 and num_points > 0:
        if verbose:
            print(f"Applying voxel downsampling (voxel_size = {voxel_size:.4f} m)...")
        gpu_indices = None
        try:
            import torch

            if torch.cuda.is_available():
                target_device = points.device if (is_tensor and points.device.type == "cuda") else "cuda"
                gpu_indices = torch_voxel_indices(points, voxel_size, target_device)
                if gpu_indices is not None:
                    torch.cuda.synchronize()
        except Exception:
            gpu_indices = None
        if gpu_indices is not None:
            if is_tensor:
                idx_t = torch.as_tensor(gpu_indices, device=points.device, dtype=torch.long)
                points = points[idx_t].detach().cpu().numpy()
                colors = colors[idx_t].detach().cpu().numpy()
            else:
                points = points[gpu_indices]
                colors = colors[gpu_indices]
            if verbose:
                print(f"GPU voxel grid reduced point count to {len(points):,} points.")
        else:
            if is_tensor:
                points = points.detach().cpu().numpy()
                colors = colors.detach().cpu().numpy()
            try:
                import open3d as o3d

                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
                pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
                pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
                points = np.asarray(pcd_down.points).astype(np.float32)
                colors = (np.asarray(pcd_down.colors) * 255.0).clip(0, 255).astype(np.uint8)
                if verbose:
                    print(f"Point count reduced to {len(points):,} points.")
            except Exception:
                unique_indices = numpy_voxel_indices(points, voxel_size)
                points = points[unique_indices]
                colors = colors[unique_indices]
                if verbose:
                    print(f"NumPy voxel grid reduced point count to {len(points):,} points.")
    elif is_tensor:
        points = points.detach().cpu().numpy()
        colors = colors.detach().cpu().numpy()

    if camera_markers is not None:
        m_pts, m_colors = camera_markers
        if len(m_pts) > 0:
            points = np.concatenate([points, m_pts], axis=0)
            colors = np.concatenate([colors, m_colors], axis=0)
            if verbose:
                print(f"Appended {len(m_pts):,} camera marker points to output point cloud.")

    if not output_path.lower().endswith(".ply"):
        output_path = os.path.splitext(output_path)[0] + ".ply"

    write_binary_ply(output_path, points, colors)
    if verbose:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"Saved binary PLY point cloud ({size_mb:.2f} MB, {len(points):,} points) to: {output_path}")
