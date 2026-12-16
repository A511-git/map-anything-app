#!/usr/bin/env python3
"""
Cut every equirectangular panorama in one folder into perspective faces, place
those faces in the shared ARKit world from jobdata.json, and reconstruct them
with calibrate_n_perspective_images.run_calibration.

The input folder holds one jobdata.json and matching pairs. The photo and the
depth share a stem, and that stem is the jobId:

    inp/jobdata.json
    inp/UwrTxNwMDP.jpg
    inp/UwrTxNwMDP.npy

Each face uses the same local cut as calibrate_equirect_pano.py. The station
pose comes from helper.front_rotation and the record's origin:

    R_c2w = front_rotation(magneticHeading) @ R_local
    t     = arKitData.origin

Heading falls back to arKitData.originHeading when magneticHeading is missing.
Stations are written in scanChain.index order. The model sees every face in
one call. The split is temporary. The output then has two station folders
with the same images and the same poses.json. Only the depth .npy differs:

    output/pointcloud.ply
    output/cameras.json
    output/run.json
    output/poses.json
    output/map_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.jpg
    output/map_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.npy
    output/map_intermediate/UwrTxNwMDP/poses.json
    output/moge_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.jpg
    output/moge_intermediate/UwrTxNwMDP/UwrTxNwMDP_0.npy
    output/moge_intermediate/UwrTxNwMDP/poses.json
    output/moge_intermediate/moge_face_scales.json

map_intermediate holds MapAnything's network depth. moge_intermediate holds
the split depth scaled per face to that depth. The jpg and poses.json match.

Usage:
    python scripts/custom_scripts/calibrate_n_equirect_pano.py ^
        --input C:\\Users\\A-511\\Downloads\\jobdata\\input\\inp ^
        --output C:\\Users\\A-511\\Downloads\\jobdata\\output
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

repo_root = Path(__file__).resolve().parents[2]
scripts_dir = Path(__file__).resolve().parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))
if str(scripts_dir) not in sys.path:
    sys.path.insert(0, str(scripts_dir))

from calibrate_equirect_pano import (
    assert_reference_geometry,
    find_pairs,
    join_path_args,
    natural_sort_key,
    sampling_device,
    scene_output_dir,
    station_batches,
    write_face_batch,
)
from calibrate_n_perspective_images import run_calibration
from helper import (
    StepClock,
    extract_heading,
    index_records,
    load_metadata,
    origin_xyz,
    scan_chain_index,
)


def load_stations(input_dir: Path, pairs: List[Tuple[Path, Path]]) -> List[Dict[str, Any]]:
    """Match each panorama to its origin and heading. Scan order, then name."""
    metadata_path = input_dir / "jobdata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"jobdata.json not found in {input_dir}")
    records = index_records(load_metadata(metadata_path))
    stations: List[Dict[str, Any]] = []
    for image_path, depth_path in pairs:
        job_id = image_path.stem
        record = records.get(job_id)
        if record is None:
            raise ValueError(f"{image_path.name} has no jobdata.json record for {job_id}.")
        position = origin_xyz(record)
        if position is None:
            raise ValueError(f"{job_id}: arKitData.origin is missing.")
        heading = extract_heading(record)
        if heading is None:
            raise ValueError(f"{job_id}: magneticHeading is missing.")
        stations.append(
            {
                "job_id": job_id,
                "image_path": image_path,
                "depth_path": depth_path,
                "position": position,
                "heading": heading,
                "scan_index": scan_chain_index(record),
            }
        )
    stations.sort(key=lambda station: (station["scan_index"], natural_sort_key(station["job_id"])))
    paired = {image_path.stem for image_path, _ in pairs}
    for job_id in records:
        if job_id not in paired:
            print(f"{job_id}: jobdata.json record has no panorama image; skipped")
    return stations


def _find_existing(candidates: List[Path]) -> Optional[Path]:
    for path in candidates:
        if path.is_file():
            return path
    return None


def _pose_frames(cameras: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    frames = []
    for camera in sorted(cameras, key=lambda item: int(item.get("frameIndex") or 0)):
        frames.append(
            {
                "index": camera.get("frameIndex"),
                "image": camera.get("image"),
                "metricScale": camera.get("metricScale"),
                "intrinsicsImage": camera.get("intrinsicsImage"),
                "cameraToWorld": camera.get("cameraToWorld"),
            }
        )
    return frames


def _write_station_poses(station_dir: Path, frames: List[Dict[str, Any]]) -> bool:
    if not frames:
        return False
    payload = {
        "comment": (
            "MapAnything calibrated poses for this station. "
            "cameraToWorld is the model pose in the view-0 frame."
        ),
        "frames": frames,
    }
    poses_path = station_dir / "poses.json"
    with poses_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    return True


def pack_map_station_faces(
    scene_dir: Path,
    split_dir: Path,
    stations: List[Dict[str, Any]],
    face_count: int,
) -> Path:
    """Pack MapAnything's network-resolution depth next to each face image.

    The split writer stores faces at split_dir/{stem}/{stem}_{id}.jpg.
    """
    map_dir = scene_dir / "map_intermediate"
    cameras_path = scene_dir / "cameras.json"
    by_scene: Dict[str, List[Dict[str, Any]]] = {}
    if cameras_path.is_file():
        payload = json.loads(cameras_path.read_text(encoding="utf-8"))
        for camera in payload.get("cameras") or []:
            scene_id = str(camera.get("scene") or "")
            if scene_id:
                by_scene.setdefault(scene_id, []).append(camera)

    copy_tasks: List[Tuple[Path, Path, bool]] = []
    for station in stations:
        stem = station["job_id"]
        station_dir = map_dir / stem
        station_dir.mkdir(parents=True, exist_ok=True)
        copied_images = 0
        copied_depths = 0
        for index in range(face_count):
            image_src = split_dir / stem / f"{stem}_{index}.jpg"
            image_dst = station_dir / f"{stem}_{index}.jpg"
            if image_src.is_file():
                copy_tasks.append((image_src, image_dst, False))
                copied_images += 1
            else:
                print(f"  {stem}_{index}: face image missing; skipped")

            depth_src = _find_existing(
                [
                    scene_dir / "depths" / f"{stem}_{index}_depth.npy",
                    scene_dir / "depths" / f"{stem}_{index}.npy",
                ]
            )
            if depth_src is not None:
                copy_tasks.append((depth_src, station_dir / f"{stem}_{index}.npy", True))
                copied_depths += 1
            else:
                print(f"  {stem}_{index}: MapAnything depth missing; skipped")

        wrote_poses = _write_station_poses(station_dir, _pose_frames(by_scene.get(stem, [])))
        poses_label = "poses.json" if wrote_poses else "missing"
        if not wrote_poses:
            print(f"  {stem}/poses.json: MapAnything poses missing; skipped")
        print(
            f"  {stem}/  depths={copied_depths}/{face_count}  "
            f"images={copied_images}/{face_count}  poses={poses_label}"
        )

    def _transfer(task: Tuple[Path, Path, bool]) -> None:
        src, dst, move_file = task
        if move_file:
            shutil.move(str(src), str(dst))
        else:
            shutil.copy2(src, dst)

    io_workers = min(len(copy_tasks), max(1, os.cpu_count() or 4), 8)
    if io_workers > 1:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            list(pool.map(_transfer, copy_tasks))
    else:
        for task in copy_tasks:
            _transfer(task)

    if cameras_path.is_file():
        for records in by_scene.values():
            for camera in records:
                image_name = str(camera.get("image") or "")
                face_stem = Path(image_name).stem
                scene_id = str(camera.get("scene") or face_stem.rsplit("_", 1)[0])
                packed = map_dir / scene_id / f"{face_stem}.npy"
                if packed.is_file():
                    camera["depth"] = packed.relative_to(scene_dir).as_posix()
        cameras_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    depth_dir = scene_dir / "depths"
    if depth_dir.is_dir():
        shutil.rmtree(depth_dir)
    return map_dir


def pack_moge_station_faces(
    moge_dir: Path,
    map_dir: Path,
    split_dir: Path,
    stations: List[Dict[str, Any]],
    face_count: int,
    *,
    copy_depths: bool = True,
) -> None:
    """Same station layout as map_intermediate. The .npy is still the split depth."""
    copy_tasks: List[Tuple[Path, Path]] = []
    for station in stations:
        stem = station["job_id"]
        station_dir = moge_dir / stem
        station_dir.mkdir(parents=True, exist_ok=True)
        map_station = map_dir / stem
        copied_images = 0
        copied_depths = 0
        for index in range(face_count):
            image_name = f"{stem}_{index}.jpg"
            image_src = map_station / image_name
            if image_src.is_file():
                copy_tasks.append((image_src, station_dir / image_name))
                copied_images += 1
            else:
                print(f"  {stem}_{index}: face image missing; skipped")

            if copy_depths:
                depth_src = split_dir / stem / f"{stem}_{index}.npy"
                if depth_src.is_file():
                    copy_tasks.append((depth_src, station_dir / f"{stem}_{index}.npy"))
                    copied_depths += 1
                else:
                    print(f"  {stem}_{index}: split depth missing; skipped")

        poses_src = map_station / "poses.json"
        if poses_src.is_file():
            copy_tasks.append((poses_src, station_dir / "poses.json"))
            poses_label = "poses.json"
        else:
            poses_label = "missing"
            print(f"  {stem}/poses.json: MapAnything poses missing; skipped")
        depth_note = f"  depths={copied_depths}/{face_count}" if copy_depths else ""
        print(
            f"  {stem}/{depth_note}  images={copied_images}/{face_count}  poses={poses_label}"
        )

    io_workers = min(len(copy_tasks), max(1, os.cpu_count() or 4), 8)
    if io_workers > 1:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            list(pool.map(lambda pair: shutil.copy2(pair[0], pair[1]), copy_tasks))
    else:
        for src, dst in copy_tasks:
            shutil.copy2(src, dst)


def scale_face_depth(moge, ma, *, min_depth: float = 0.1, min_overlap: int = 100):
    """Median-scale one full-resolution MoGe depth onto a MapAnything depth.

    Both tensors stay on moge's device. The returned depth keeps moge's shape.
    None means the face was skipped.
    """
    import torch
    import torch.nn.functional as F

    moge = moge.to(dtype=torch.float32)
    ma = ma.to(device=moge.device, dtype=torch.float32)
    if tuple(moge.shape) != tuple(ma.shape):
        moge_resized = F.interpolate(
            moge[None, None],
            size=ma.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    else:
        moge_resized = moge
    valid = (
        (ma > min_depth)
        & (moge_resized > min_depth)
        & torch.isfinite(ma)
        & torch.isfinite(moge_resized)
    )
    overlap = int(valid.sum().item())
    if overlap < min_overlap:
        return None
    ratio = ma[valid] / moge_resized[valid]
    scale = torch.quantile(ratio, 0.5)
    scale_value = float(scale)
    if not (0.05 < scale_value < 50.0):
        return None
    scaled = moge * scale
    scaled = torch.where(torch.isfinite(scaled) & (scaled > 0.0), scaled, torch.zeros_like(scaled))
    return {
        "scaled": scaled,
        "scale": scale_value,
        "overlap": overlap,
        "mogeMedian": float(torch.median(moge_resized[valid])),
        "mapAnythingMedian": float(torch.median(ma[valid])),
    }


def scale_moge_faces_to_mapanything(
    moge_dir: Path,
    map_dir: Path,
    scene_dir: Path,
    stations: List[Dict[str, Any]],
    face_count: int,
    *,
    moge_depths: Optional[Dict[str, np.ndarray]] = None,
    ma_depths: Optional[Dict[str, np.ndarray]] = None,
    device: Optional[str] = None,
    min_depth: float = 0.1,
    min_overlap: int = 100,
) -> Dict[str, Any]:
    """Scale each MoGe face on the sampling device and write that .npy once."""
    import torch
    import torch.nn.functional as F

    torch_device = sampling_device(device)
    report: Dict[str, Any] = {"faces": {}, "stations": {}}
    entries: List[Dict[str, Any]] = []
    for station in stations:
        stem = station["job_id"]
        for index in range(face_count):
            key = f"{stem}_{index}"
            moge_path = moge_dir / stem / f"{key}.npy"
            ma_path = map_dir / stem / f"{key}.npy"
            if moge_depths is not None and key in moge_depths:
                moge_np = moge_depths[key]
            elif moge_path.is_file():
                moge_np = np.load(moge_path)
            else:
                print(f"  {key}: MoGe face missing; skipped")
                continue
            if ma_depths is not None and key in ma_depths:
                ma_np = ma_depths[key]
            elif ma_path.is_file():
                ma_np = np.load(ma_path)
            else:
                print(f"  {key}: MapAnything depth missing; skipped")
                continue
            entries.append(
                {
                    "stem": stem,
                    "key": key,
                    "moge_path": moge_path,
                    "ma_path": ma_path,
                    "moge_np": np.asarray(moge_np, dtype=np.float32),
                    "ma_np": np.asarray(ma_np, dtype=np.float32),
                }
            )

    save_tasks: List[Tuple[Path, np.ndarray]] = []
    station_scales: Dict[str, List[float]] = {}
    uniform_shapes = (
        len(entries) > 1
        and len({e["moge_np"].shape for e in entries}) == 1
        and len({e["ma_np"].shape for e in entries}) == 1
    )

    if uniform_shapes:
        moge_batch = torch.from_numpy(
            np.ascontiguousarray(np.stack([e["moge_np"] for e in entries]))
        ).to(device=torch_device, dtype=torch.float32)
        ma_batch = torch.from_numpy(
            np.ascontiguousarray(np.stack([e["ma_np"] for e in entries]))
        ).to(device=torch_device, dtype=torch.float32)
        if tuple(moge_batch.shape[-2:]) != tuple(ma_batch.shape[-2:]):
            moge_resized = F.interpolate(
                moge_batch.unsqueeze(1),
                size=ma_batch.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
        else:
            moge_resized = moge_batch

        valid_mask = (
            (ma_batch > min_depth)
            & (moge_resized > min_depth)
            & torch.isfinite(ma_batch)
            & torch.isfinite(moge_resized)
        )
        overlaps = valid_mask.flatten(1).sum(dim=1).detach().cpu().tolist()

        kept_indices: List[int] = []
        scales_list: List[float] = []
        moge_meds: List[float] = []
        ma_meds: List[float] = []
        for idx, overlap in enumerate(overlaps):
            if overlap < min_overlap:
                print(f"  {entries[idx]['key']}: scale skipped")
                continue
            v = valid_mask[idx]
            ratio = ma_batch[idx][v] / moge_resized[idx][v]
            scale_t = torch.quantile(ratio, 0.5)
            scale_val = float(scale_t)
            if not (0.05 < scale_val < 50.0):
                print(f"  {entries[idx]['key']}: scale skipped")
                continue
            kept_indices.append(idx)
            scales_list.append(scale_val)
            moge_meds.append(float(torch.median(moge_resized[idx][v])))
            ma_meds.append(float(torch.median(ma_batch[idx][v])))

        if kept_indices:
            idx_t = torch.as_tensor(kept_indices, device=torch_device, dtype=torch.long)
            scale_t = torch.as_tensor(scales_list, device=torch_device, dtype=torch.float32).view(-1, 1, 1)
            scaled_batch = moge_batch[idx_t] * scale_t
            scaled_batch = torch.where(
                torch.isfinite(scaled_batch) & (scaled_batch > 0.0),
                scaled_batch,
                torch.zeros_like(scaled_batch),
            )
            scaled_np = scaled_batch.detach().cpu().numpy().astype(np.float32)
            for pos, idx in enumerate(kept_indices):
                entry = entries[idx]
                key = entry["key"]
                stem = entry["stem"]
                save_tasks.append((entry["moge_path"], scaled_np[pos]))
                station_scales.setdefault(stem, []).append(scales_list[pos])
                report["faces"][key] = {
                    "scale": scales_list[pos],
                    "overlap": int(overlaps[idx]),
                    "mogeMedian": moge_meds[pos],
                    "mapAnythingMedian": ma_meds[pos],
                    "mapAnythingPath": str(entry["ma_path"]),
                }
                print(
                    f"  {key}.npy  scale={scales_list[pos]:.4f}  "
                    f"moge_med={moge_meds[pos]:.3f}  "
                    f"ma_med={ma_meds[pos]:.3f}"
                )
    else:
        for entry in entries:
            key = entry["key"]
            stem = entry["stem"]
            result = scale_face_depth(
                torch.as_tensor(entry["moge_np"], device=torch_device),
                torch.as_tensor(entry["ma_np"], device=torch_device),
                min_depth=min_depth,
                min_overlap=min_overlap,
            )
            if result is None:
                print(f"  {key}: scale skipped")
                continue
            scaled = result["scaled"].detach().cpu().numpy().astype(np.float32)
            save_tasks.append((entry["moge_path"], scaled))
            station_scales.setdefault(stem, []).append(result["scale"])
            report["faces"][key] = {
                "scale": result["scale"],
                "overlap": result["overlap"],
                "mogeMedian": result["mogeMedian"],
                "mapAnythingMedian": result["mapAnythingMedian"],
                "mapAnythingPath": str(entry["ma_path"]),
            }
            print(
                f"  {key}.npy  scale={result['scale']:.4f}  "
                f"moge_med={result['mogeMedian']:.3f}  "
                f"ma_med={result['mapAnythingMedian']:.3f}"
            )

    def _save_scaled(task: Tuple[Path, np.ndarray]) -> None:
        moge_path, arr = task
        moge_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(moge_path, arr)

    io_workers = min(len(save_tasks), max(1, os.cpu_count() or 4), 8)
    if io_workers > 1:
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            list(pool.map(_save_scaled, save_tasks))
    else:
        for task in save_tasks:
            _save_scaled(task)

    for station in stations:
        stem = station["job_id"]
        face_scales = station_scales.get(stem, [])
        if face_scales:
            report["stations"][stem] = {
                "medianScale": float(np.median(face_scales)),
                "meanScale": float(np.mean(face_scales)),
                "numFaces": len(face_scales),
            }

    scales_path = moge_dir / "moge_face_scales.json"
    with scales_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Saved face scales -> {scales_path}")
    return report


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
    split_batch: int = 10,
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
    model: Optional[Any] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> None:
    if face_size < 2:
        raise ValueError("--face_size must be at least 2.")
    if num_faces < 2:
        raise ValueError("--num_faces must be at least 2.")
    if not 0.0 < fov_deg < 180.0:
        raise ValueError("--fov must be greater than 0 and less than 180.")
    if split_batch < 1:
        raise ValueError("--split_batch must be at least 1.")
    assert_reference_geometry()

    clock = StepClock()
    pairs = find_pairs(input_dir)
    stations = load_stations(input_dir, pairs)
    clock.lap("read jobdata and pair panoramas")
    if progress_callback is not None:
        progress_callback(10)
    scene_dir = scene_output_dir(output_dir, input_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)
    map_dir = scene_dir / "map_intermediate"
    moge_dir = scene_dir / "moge_intermediate"
    face_count = num_faces + 2
    view_count = len(stations) * face_count

    print(
        f"Splitting {len(stations)} panorama(s) into {num_faces} horizon faces "
        f"plus ceiling and floor ({view_count} views), "
        f"at {face_size}px, {fov_deg:.1f} deg FOV."
    )
    loaded_faces: Dict[Path, Tuple[np.ndarray, np.ndarray]] = {}
    ma_depths: Dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="mapanything_split_") as split_tmp:
        split_dir = Path(split_tmp)
        print(f"Split faces: {split_dir}")
        batches = station_batches(stations, split_batch)
        for batch_index, batch in enumerate(batches, start=1):
            print(f"Splitting batch {batch_index}/{len(batches)} ({len(batch)} station(s))")
            loaded_faces.update(
                write_face_batch(
                    batch,
                    split_dir,
                    face_size,
                    fov_deg,
                    num_faces,
                    device=device,
                    clock=clock,
                    save_depth_npy=False,
                )
            )
        if progress_callback is not None:
            progress_callback(25)

        run_calibration(
            input_dir=split_dir,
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
            ma_depths_out=ma_depths,
            model=model,
            progress_callback=progress_callback,
            clock=clock,
        )
        print(f"Packing MapAnything faces -> {map_dir}")
        pack_map_station_faces(scene_dir, split_dir, stations, face_count)
        clock.lap("pack map_intermediate")
        print(f"Packing MoGe faces -> {moge_dir}")
        pack_moge_station_faces(
            moge_dir, map_dir, split_dir, stations, face_count, copy_depths=False
        )
        clock.lap("pack moge_intermediate")

    moge_depths = {path.stem: depth for path, (_rgb, depth) in loaded_faces.items()}
    print(f"Scaling MoGe face depths to MapAnything -> {moge_dir}")
    scale_moge_faces_to_mapanything(
        moge_dir,
        map_dir,
        scene_dir,
        stations,
        face_count,
        moge_depths=moge_depths,
        ma_depths=ma_depths,
        device=device,
    )
    clock.lap("scale moge faces")
    poses_path = scene_dir / "poses.json"
    shutil.copyfile(scene_dir / "cameras.json", poses_path)
    print(f"Saved poses -> {poses_path}")
    clock.lap("save poses")
    if progress_callback is not None:
        progress_callback(100)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Split every equirectangular panorama and its depth into perspective "
            "faces in one ARKit world, then reconstruct them with "
            "calibrate_n_perspective_images."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Folder of jobdata.json, panorama images, and matching .npy depth maps.",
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
        "--split_batch",
        type=int,
        default=10,
        help="Number of panoramas to split per GPU batch (default: 10).",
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
    if args.split_batch < 1:
        parser.error("--split_batch must be >= 1")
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
        split_batch=args.split_batch,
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
