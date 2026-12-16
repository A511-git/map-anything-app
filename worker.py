#!/usr/bin/env python3
"""Vessel long-running worker for MapAnything equirectangular panorama calibration."""

from __future__ import annotations

import gc
import logging
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

_ROOT = Path(__file__).resolve().parent
_SCRIPTS = _ROOT / "scripts" / "custom_scripts"
for _path in (_ROOT, _SCRIPTS):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from calibrate_n_equirect_pano import split_and_calibrate
from calibrate_n_perspective_images import load_mapanything_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("mapanything.worker")

MODEL_NAME = "mapanything"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

API_URL = os.getenv("API_URL", "http://localhost:5000").rstrip("/")
VESSEL_IP = os.getenv("VESSEL_IP", "10.10.0.2")
TASK_BASE_DIR = Path(os.getenv("TASK_BASE_DIR", "/tasks"))
CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", "/checkpoints"))

POLL_INTERVAL = float(os.getenv("POLL_INTERVAL", "2"))
API_RETRY_INTERVAL = float(os.getenv("API_RETRY_INTERVAL", "5"))
HEARTBEAT_INTERVAL = float(os.getenv("HEARTBEAT_INTERVAL", "5"))

HOT_LOAD = os.getenv("HOT_LOAD", "false").strip().lower() in _TRUE
IDLE_UNLOAD_POLLS = int(os.getenv("IDLE_UNLOAD_POLLS", "5"))
RESIDUE_UNLOAD = os.getenv("RESIDUE_UNLOAD", "false").strip().lower() in _TRUE

ACQUIRE_GPU_TRIES = int(os.getenv("ACQUIRE_GPU_TRIES", "5"))
ACQUIRE_GPU_INTERVAL = float(os.getenv("ACQUIRE_GPU_INTERVAL", "10"))

TORCH_COMPILE_MODE = os.getenv("TORCH_COMPILE_MODE", "default").strip() or "default"

shutdown_requested = False


def resolve_torch_compile(setting: Optional[str] = None, *, hot_load: Optional[bool] = None) -> bool:
    """Enable torch.compile by default for hot-loaded workers; off otherwise."""
    raw = (os.getenv("TORCH_COMPILE", "auto") if setting is None else setting).strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    is_hot = HOT_LOAD if hot_load is None else hot_load
    return bool(is_hot)


def get_public_ip() -> str:
    return VESSEL_IP


def get_system_info() -> Dict[str, Any]:
    """Inspect local hardware specs (CPU cores, RAM/Swap in MB, VRAM in MB, GPU model)."""
    info: Dict[str, Any] = {
        "cpu": os.cpu_count() or 0,
        "ram": 0,
        "swap": 0,
        "vram": 0,
        "gpu": "N/A",
    }
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    info["ram"] = int(line.split()[1]) // 1024
                elif line.startswith("SwapTotal:"):
                    info["swap"] = int(line.split()[1]) // 1024
    except Exception:
        pass
    try:
        raw = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,nounits,noheader"],
                encoding="utf-8",
            )
            .strip()
            .splitlines()[0]
            .split(", ")
        )
        info["gpu"] = raw[0].strip()
        info["vram"] = int(raw[1].strip())
    except Exception:
        pass
    return info


def _signal_handler(signum, _frame) -> None:
    global shutdown_requested
    shutdown_requested = True
    logger.info("Shutdown signal (%s) received; finishing active tasks or exiting...", signum)


def register_signals() -> None:
    signal.signal(signal.SIGTERM, _signal_handler)
    signal.signal(signal.SIGINT, _signal_handler)


def clear_cuda_cache() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def unload_model(model: Any) -> None:
    if model is not None:
        del model
    clear_cuda_cache()


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in _TRUE


def _parse_dino_batch(value: Any) -> Optional[int]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text or text == "all":
        return None
    return int(text)


def resolve_task_dirs(task: Dict[str, Any]) -> tuple[Path, Path]:
    """Resolve input panorama folder and output folder for a Vessel task."""
    task_id = str(task["task_id"])
    params = task.get("parameters") or {}
    if params.get("input_dir"):
        input_dir = Path(str(params["input_dir"]))
    else:
        input_files = task.get("input_files")
        if isinstance(input_files, (str, Path)):
            candidate = Path(str(input_files))
            input_dir = candidate if candidate.is_dir() else candidate.parent
        elif isinstance(input_files, list) and input_files:
            paths = [Path(str(p)) for p in input_files]
            jobdata = [p for p in paths if p.name == "jobdata.json"]
            if jobdata:
                input_dir = jobdata[0].parent
            elif len(paths) == 1 and paths[0].is_dir():
                input_dir = paths[0]
            else:
                input_dir = Path(os.path.commonpath([str(p.parent) for p in paths]))
        else:
            input_dir = TASK_BASE_DIR / MODEL_NAME / task_id / "input"

    if params.get("output_dir"):
        output_dir = Path(str(params["output_dir"]))
    else:
        output_dir = TASK_BASE_DIR / MODEL_NAME / task_id / "output"
    return input_dir, output_dir


def report_status(
    session: requests.Session,
    task_id: str,
    payload: Dict[str, Any],
) -> None:
    url = f"{API_URL}/status/{MODEL_NAME}/{task_id}"
    try:
        session.post(url, json=payload, timeout=10)
    except Exception as exc:
        logger.warning("Failed to report status for task %s: %s", task_id, exc)


def _heartbeat_loop(
    worker_id: str,
    state: Dict[str, Any],
    state_lock: threading.Lock,
    system_info: Dict[str, Any],
) -> None:
    session = requests.Session()
    url = f"{API_URL}/heartbeat/{MODEL_NAME}/{worker_id}"
    while not shutdown_requested:
        with state_lock:
            payload = {
                "status": state["status"],
                "task_id": state["task_id"],
                "public_ip": get_public_ip(),
                "model_name": MODEL_NAME,
                "system": system_info,
                "worker_id": worker_id,
            }
        try:
            session.post(url, json=payload, timeout=5)
        except Exception as exc:
            logger.debug("Heartbeat failed: %s", exc)
        time.sleep(HEARTBEAT_INTERVAL)


def _task_kwargs(params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "face_size": int(params.get("face_size", os.getenv("MAP_FACE_SIZE", "1024"))),
        "fov_deg": float(params.get("fov", os.getenv("MAP_FOV", "90"))),
        "num_faces": int(params.get("num_faces", os.getenv("MAP_NUM_FACES", "10"))),
        "voxel_size": None if _parse_bool(params.get("dense")) else float(params.get("voxel_size", os.getenv("MAP_VOXEL_SIZE", "0.01"))),
        "dense": _parse_bool(params.get("dense"), False),
        "max_depth": float(params.get("max_depth", os.getenv("MAP_MAX_DEPTH", "50"))),
        "split_batch": int(params.get("split_batch", os.getenv("MAP_SPLIT_BATCH", "10"))),
        "minibatch_size": int(params.get("minibatch_size", os.getenv("MAP_MINIBATCH_SIZE", "1"))),
        "dino_batch": _parse_dino_batch(params.get("dino_batch", os.getenv("MAP_DINO_BATCH", "all"))),
        "device": params.get("device") or os.getenv("MAP_DEVICE", "cuda"),
        "ignore_calibration_inputs": _parse_bool(params.get("ignore_calibration_inputs"), _parse_bool(os.getenv("MAP_IGNORE_CALIBRATION"))),
        "ignore_depth_inputs": _parse_bool(params.get("ignore_depth_inputs"), _parse_bool(os.getenv("MAP_IGNORE_DEPTH"))),
        "ignore_pose_inputs": _parse_bool(params.get("ignore_pose_inputs"), _parse_bool(os.getenv("MAP_IGNORE_POSE"))),
        "ignore_depth_scale_inputs": _parse_bool(params.get("ignore_depth_scale_inputs"), _parse_bool(os.getenv("MAP_IGNORE_DEPTH_SCALE"))),
        "ignore_pose_scale_inputs": _parse_bool(params.get("ignore_pose_scale_inputs"), _parse_bool(os.getenv("MAP_IGNORE_POSE_SCALE"))),
    }


def _load_worker_model(compile_model: bool) -> Any:
    device = os.getenv("MAP_DEVICE", "cuda")
    model_name = "facebook/map-anything-apache" if _parse_bool(os.getenv("MAP_APACHE")) else "facebook/map-anything"
    return load_mapanything_model(
        checkpoint_dir=CHECKPOINT_DIR,
        model_name=model_name,
        device=device,
        compile_model=compile_model,
        compile_mode=TORCH_COMPILE_MODE,
    )


def execute_task(
    session: requests.Session,
    task: Dict[str, Any],
    model_holder: Dict[str, Any],
    *,
    compile_model: bool,
) -> bool:
    import torch

    task_id = str(task["task_id"])
    params = task.get("parameters") or {}
    input_dir, output_dir = resolve_task_dirs(task)
    output_dir.mkdir(parents=True, exist_ok=True)
    kwargs = _task_kwargs(params)

    def on_progress(pct: int) -> None:
        report_status(session, task_id, {"status": "running", "progress": int(pct)})

    for attempt in range(1, ACQUIRE_GPU_TRIES + 1):
        try:
            if model_holder["model"] is None:
                model_holder["model"] = _load_worker_model(compile_model=compile_model)
            split_and_calibrate(
                input_dir=input_dir,
                output_dir=output_dir,
                checkpoint_dir=CHECKPOINT_DIR,
                model=model_holder["model"],
                progress_callback=on_progress,
                **kwargs,
            )
            report_status(session, task_id, {"status": "completed", "progress": 100})
            return True
        except torch.cuda.OutOfMemoryError as exc:
            logger.warning(
                "Task %s CUDA OOM on attempt %d/%d. Freeing memory and retrying in %ss...",
                task_id,
                attempt,
                ACQUIRE_GPU_TRIES,
                ACQUIRE_GPU_INTERVAL,
            )
            clear_cuda_cache()
            if attempt >= ACQUIRE_GPU_TRIES or shutdown_requested:
                report_status(
                    session,
                    task_id,
                    {"status": "failed", "error_message": f"CUDA OOM after {attempt} attempts: {exc}"},
                )
                return False
            time.sleep(ACQUIRE_GPU_INTERVAL)
        except Exception as exc:
            logger.exception("Task %s failed: %s", task_id, exc)
            report_status(session, task_id, {"status": "failed", "error_message": str(exc)})
            return False
    return False


def run_worker() -> None:
    register_signals()
    worker_id = str(uuid.uuid4())
    compile_model = resolve_torch_compile()
    logger.info(
        "Starting %s worker %s (HOT_LOAD=%s, TORCH_COMPILE=%s, RESIDUE_UNLOAD=%s)",
        MODEL_NAME,
        worker_id,
        HOT_LOAD,
        compile_model,
        RESIDUE_UNLOAD,
    )

    state: Dict[str, Any] = {"status": "idle", "task_id": None}
    state_lock = threading.Lock()
    system_info = get_system_info()
    hb = threading.Thread(
        target=_heartbeat_loop,
        args=(worker_id, state, state_lock, system_info),
        daemon=True,
    )
    hb.start()

    model_holder: Dict[str, Any] = {"model": None}
    if HOT_LOAD:
        model_holder["model"] = _load_worker_model(compile_model=compile_model)

    session = requests.Session()
    task_url = f"{API_URL}/task/{MODEL_NAME}"
    idle_polls = 0

    while not shutdown_requested:
        try:
            resp = session.get(task_url, timeout=10)
        except Exception as exc:
            logger.warning("Backend poll error (%s); retrying in %ss", exc, API_RETRY_INTERVAL)
            time.sleep(API_RETRY_INTERVAL)
            continue

        if resp.status_code == 204:
            idle_polls += 1
            if not HOT_LOAD and model_holder["model"] is not None and idle_polls >= IDLE_UNLOAD_POLLS:
                logger.info("Idle for %d polls; unloading model...", idle_polls)
                unload_model(model_holder["model"])
                model_holder["model"] = None
                if RESIDUE_UNLOAD:
                    logger.info("RESIDUE_UNLOAD=true; exiting to release CUDA context.")
                    sys.exit(0)
            time.sleep(POLL_INTERVAL)
            continue

        if resp.status_code != 200:
            logger.warning("Unexpected status %s from %s; retrying in %ss", resp.status_code, task_url, API_RETRY_INTERVAL)
            time.sleep(API_RETRY_INTERVAL)
            continue

        idle_polls = 0
        task = resp.json()
        task_id = str(task["task_id"])
        with state_lock:
            state["status"] = "running"
            state["task_id"] = task_id
        try:
            execute_task(session, task, model_holder, compile_model=compile_model)
        finally:
            with state_lock:
                state["status"] = "idle"
                state["task_id"] = None

    unload_model(model_holder["model"])
    logger.info("Worker %s stopped cleanly.", worker_id)


if __name__ == "__main__":
    run_worker()
