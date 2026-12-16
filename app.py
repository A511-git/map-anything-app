#!/usr/bin/env python3
"""Entrypoint for local runs and the Docker image.

Forwards arguments to calibrate_n_equirect_pano. Each env var below is added
as its flag when that flag is not already on the command line.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent
_scripts = _root / "scripts" / "custom_scripts"
for _path in (_root, _scripts):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)

from calibrate_n_equirect_pano import main

# Env var, flag, and short aliases that already count as "set on the command line".
_ENV_FLAGS = (
    ("MAP_INPUT", "--input", ("-i",)),
    ("MAP_OUTPUT", "--output", ("-o",)),
    ("CHECKPOINT_DIR", "--checkpoint_dir", ()),
    ("MAP_DEVICE", "--device", ()),
    ("MAP_FOV", "--fov", ()),
    ("MAP_NUM_FACES", "--num_faces", ()),
    ("MAP_FACE_SIZE", "--face_size", ()),
    ("MAP_DINO_BATCH", "--dino_batch", ()),
    ("MAP_SPLIT_BATCH", "--split_batch", ()),
    ("MAP_MINIBATCH_SIZE", "--minibatch_size", ()),
    ("MAP_VOXEL_SIZE", "--voxel_size", ()),
    ("MAP_MAX_DEPTH", "--max_depth", ()),
)

# On/off flags. A true value adds the flag. false, 0, no, and off leave it unset.
_ENV_SWITCHES = (
    ("MAP_IGNORE_CALIBRATION", "--ignore_calibration_inputs"),
    ("MAP_IGNORE_DEPTH", "--ignore_depth_inputs"),
    ("MAP_IGNORE_POSE", "--ignore_pose_inputs"),
    ("MAP_IGNORE_DEPTH_SCALE", "--ignore_depth_scale_inputs"),
    ("MAP_IGNORE_POSE_SCALE", "--ignore_pose_scale_inputs"),
)

_TRUE = {"1", "true", "yes", "on"}


def _apply_env_flags(argv: list[str]) -> None:
    present = set(argv)
    for env_name, flag, aliases in _ENV_FLAGS:
        value = os.environ.get(env_name, "").strip()
        if not value or flag in present or any(alias in present for alias in aliases):
            continue
        # "all" omits --dino_batch, so DINOv2 encodes every face in one forward.
        if env_name == "MAP_DINO_BATCH" and value.lower() == "all":
            continue
        argv.extend([flag, value])
    for env_name, flag in _ENV_SWITCHES:
        value = os.environ.get(env_name, "").strip().lower()
        if value not in _TRUE or flag in present:
            continue
        argv.append(flag)


if __name__ == "__main__":
    _apply_env_flags(sys.argv)
    if len(sys.argv) == 1:
        sys.argv.append("--help")
    main()
