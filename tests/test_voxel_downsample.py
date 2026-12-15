"""GPU voxel filtering keeps the same points as the NumPy filter."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "custom_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from helper import numpy_voxel_indices, torch_voxel_indices


def _points() -> np.ndarray:
    rng = np.random.default_rng(0)
    points = rng.normal(size=(4000, 3)).astype(np.float32) * 4.0
    points[10] = points[0]
    points[20] = points[0] + np.array([1e-4, -1e-4, 2e-4], dtype=np.float32)
    points[30] = np.array([-3.2, 0.05, 8.0], dtype=np.float32)
    return points


def test_cpu_torch_voxel_indices_match_numpy():
    points = _points()
    expected = numpy_voxel_indices(points, 0.05)
    got = torch_voxel_indices(points, 0.05, "cpu")
    assert np.array_equal(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_voxel_indices_match_numpy():
    points = _points()
    expected = numpy_voxel_indices(points, 0.05)
    got = torch_voxel_indices(points, 0.05, "cuda")
    assert np.array_equal(got, expected)
