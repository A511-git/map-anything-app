"""Unit tests for the Vessel MapAnything worker."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import worker


def test_resolve_torch_compile():
    assert worker.resolve_torch_compile("auto", hot_load=True) is True
    assert worker.resolve_torch_compile("auto", hot_load=False) is False
    assert worker.resolve_torch_compile("true", hot_load=False) is True
    assert worker.resolve_torch_compile("false", hot_load=True) is False


def test_resolve_task_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "TASK_BASE_DIR", tmp_path)
    inp = tmp_path / "scene"
    inp.mkdir()
    jobdata = inp / "jobdata.json"
    jobdata.write_text("[]", encoding="utf-8")

    in_dir, out_dir = worker.resolve_task_dirs(
        {"task_id": "t1", "input_files": [str(jobdata), str(inp / "a.jpg")]}
    )
    assert in_dir == inp
    assert out_dir == tmp_path / "mapanything" / "t1" / "output"

    in_dir2, out_dir2 = worker.resolve_task_dirs(
        {
            "task_id": "t2",
            "parameters": {"input_dir": str(inp), "output_dir": str(tmp_path / "custom")},
        }
    )
    assert in_dir2 == inp
    assert out_dir2 == tmp_path / "custom"


def test_execute_task_reports_progress_and_completion(tmp_path, monkeypatch):
    session = MagicMock()
    statuses = []
    monkeypatch.setattr(
        worker,
        "report_status",
        lambda _sess, tid, payload: statuses.append((tid, payload)),
    )

    def fake_split(**kwargs):
        kwargs["progress_callback"](10)
        kwargs["progress_callback"](75)

    monkeypatch.setattr(worker, "split_and_calibrate", fake_split)
    holder = {"model": object()}

    ok = worker.execute_task(
        session,
        {
            "task_id": "abc",
            "parameters": {"input_dir": str(tmp_path), "output_dir": str(tmp_path / "out"), "split_batch": 5},
        },
        holder,
        compile_model=True,
    )
    assert ok is True
    assert statuses == [
        ("abc", {"status": "running", "progress": 10}),
        ("abc", {"status": "running", "progress": 75}),
        ("abc", {"status": "completed", "progress": 100}),
    ]


def test_execute_task_oom_retries_then_fails(tmp_path, monkeypatch):
    session = MagicMock()
    statuses = []
    monkeypatch.setattr(
        worker,
        "report_status",
        lambda _sess, tid, payload: statuses.append((tid, payload)),
    )
    monkeypatch.setattr(worker, "ACQUIRE_GPU_TRIES", 2)
    monkeypatch.setattr(worker, "ACQUIRE_GPU_INTERVAL", 0)
    monkeypatch.setattr(worker, "clear_cuda_cache", lambda: None)

    calls = {"n": 0}

    def always_oom(**_kwargs):
        calls["n"] += 1
        raise torch.cuda.OutOfMemoryError("mock OOM")

    monkeypatch.setattr(worker, "split_and_calibrate", always_oom)
    holder = {"model": object()}

    ok = worker.execute_task(
        session,
        {"task_id": "oom1", "parameters": {"input_dir": str(tmp_path), "output_dir": str(tmp_path / "out")}},
        holder,
        compile_model=False,
    )
    assert ok is False
    assert calls["n"] == 2
    assert statuses[-1][0] == "oom1"
    assert statuses[-1][1]["status"] == "failed"
    assert "CUDA OOM" in statuses[-1][1]["error_message"]


def test_residue_unload_exits_after_idle_polls(monkeypatch):
    monkeypatch.setattr(worker, "HOT_LOAD", False)
    monkeypatch.setattr(worker, "RESIDUE_UNLOAD", True)
    monkeypatch.setattr(worker, "IDLE_UNLOAD_POLLS", 2)
    monkeypatch.setattr(worker, "POLL_INTERVAL", 0)
    monkeypatch.setattr(worker, "shutdown_requested", False)
    monkeypatch.setattr(worker, "register_signals", lambda: None)
    monkeypatch.setattr(worker, "_heartbeat_loop", lambda *args: None)
    monkeypatch.setattr(worker, "_load_worker_model", lambda compile_model: "fake-model")
    monkeypatch.setattr(worker, "unload_model", lambda m: None)

    responses = [
        MagicMock(status_code=200, json=lambda: {"task_id": "t1"}),
        MagicMock(status_code=204),
        MagicMock(status_code=204),
    ]
    fake_session = MagicMock()
    fake_session.get.side_effect = responses
    def fake_execute(_sess, _task, holder, **_kwargs):
        holder["model"] = "fake-model"
        return True

    monkeypatch.setattr(worker.requests, "Session", lambda: fake_session)
    monkeypatch.setattr(worker, "execute_task", fake_execute)

    with pytest.raises(SystemExit) as exc:
        worker.run_worker()
    assert exc.value.code == 0
