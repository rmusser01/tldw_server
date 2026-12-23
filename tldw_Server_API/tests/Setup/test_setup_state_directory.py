"""Setup state resolution must preserve unrelated files across workers."""

import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Setup import audio_readiness_store, install_manager, readiness_store

pytestmark = pytest.mark.unit


def test_concurrent_audio_and_installer_probes_are_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / ".write_test"
    marker.write_bytes(b"unrelated state")
    before = marker.stat()
    monkeypatch.delenv("TLDW_AUDIO_READINESS_FILE", raising=False)
    monkeypatch.setenv("TLDW_INSTALL_STATE_DIR", str(tmp_path))
    named_temp = tempfile.NamedTemporaryFile
    opened = threading.Barrier(2, timeout=5)
    names = []

    @contextmanager
    def overlap_probes(*args, **kwargs):
        with named_temp(*args, **kwargs) as handle:
            names.append(Path(handle.name))
            opened.wait()
            yield handle

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", overlap_probes)
    with ThreadPoolExecutor(max_workers=2) as pool:
        audio = pool.submit(audio_readiness_store._resolve_readiness_file)
        status = pool.submit(install_manager._resolve_status_file)
        assert audio.result() == tmp_path / audio_readiness_store.READINESS_FILENAME
        assert status.result() == tmp_path / install_manager.STATUS_FILENAME

    assert marker.read_bytes() == b"unrelated state"
    after = marker.stat()
    assert (after.st_ino, after.st_mode, after.st_mtime_ns) == (before.st_ino, before.st_mode, before.st_mtime_ns)
    assert len(set(names)) == 2
    assert all(path.parent == tmp_path for path in names)
    assert list(tmp_path.iterdir()) == [marker]


@pytest.mark.parametrize("store", [audio_readiness_store, readiness_store, install_manager])
def test_failed_write_cleans_up_before_fallback(store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory", encoding="utf-8")
    preferred = tmp_path / "preferred"
    fallback = tmp_path / "config"
    monkeypatch.setenv("TLDW_SETUP_READINESS_FILE", str(blocked / "setup.json"))
    monkeypatch.setenv("TLDW_AUDIO_READINESS_FILE", str(blocked / "audio.json"))
    monkeypatch.setenv("TLDW_INSTALL_STATE_DIR", str(preferred))
    monkeypatch.setattr(store, "CONFIG_ROOT", fallback)
    named_temp = tempfile.NamedTemporaryFile
    attempted = []

    def fail_flush() -> None:
        raise OSError("out of space")

    @contextmanager
    def fail_first_probe(*args, **kwargs):
        with named_temp(*args, **kwargs) as handle:
            parent = Path(handle.name).parent
            attempted.append(parent)
            if parent == preferred:
                handle.flush = fail_flush
            yield handle

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", fail_first_probe)
    if store is install_manager:
        assert store._resolve_status_file() == fallback / store.STATUS_FILENAME
    else:
        assert store._resolve_readiness_file() == fallback / store.READINESS_FILENAME

    assert attempted == [preferred, fallback]
    assert not list(preferred.iterdir())
    assert not list(fallback.iterdir())
    assert blocked.read_text(encoding="utf-8") == "not a directory"
