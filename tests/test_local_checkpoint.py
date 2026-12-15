"""A local MapAnything checkpoint is used without contacting Hugging Face."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "custom_scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from calibrate_n_perspective_images import resolve_checkpoint


def _write_weights(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text("{}", encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"weights")


def test_existing_checkpoint_skips_download(tmp_path):
    dest = tmp_path / "facebook--map-anything"
    _write_weights(dest)
    called = []

    path = resolve_checkpoint(
        tmp_path,
        "facebook/map-anything",
        download=lambda **kwargs: called.append(kwargs),
    )

    assert path == dest
    assert called == []


def test_hub_snapshot_skips_download(tmp_path):
    snapshot = (
        tmp_path
        / "models--facebook--map-anything"
        / "snapshots"
        / "abc123"
    )
    _write_weights(snapshot)
    called = []

    path = resolve_checkpoint(
        tmp_path,
        "facebook/map-anything",
        download=lambda **kwargs: called.append(kwargs),
    )

    assert path == snapshot
    assert called == []


def test_missing_checkpoint_downloads_once(tmp_path):
    def download(repo_id, local_dir):
        assert repo_id == "facebook/map-anything"
        _write_weights(Path(local_dir))

    path = resolve_checkpoint(tmp_path, "facebook/map-anything", download=download)

    assert path == tmp_path / "facebook--map-anything"
    assert (path / "model.safetensors").stat().st_size > 0


def test_empty_weight_file_is_downloaded(tmp_path):
    dest = tmp_path / "facebook--map-anything"
    dest.mkdir()
    (dest / "config.json").write_text("{}", encoding="utf-8")
    (dest / "model.safetensors").write_bytes(b"")
    calls = []

    def download(repo_id, local_dir):
        calls.append(repo_id)
        (Path(local_dir) / "model.safetensors").write_bytes(b"weights")

    path = resolve_checkpoint(tmp_path, "facebook/map-anything", download=download)

    assert calls == ["facebook/map-anything"]
    assert path == dest
