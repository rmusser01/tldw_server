from pathlib import Path

import pytest

from tldw_Server_API.app.core.Utils.path_utils import staged_output_path


def test_existing_output_is_preserved(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.write_bytes(b"published")
    with pytest.raises(FileExistsError), staged_output_path(output):
        pytest.fail("A reserved name cannot be reused")
    assert output.read_bytes() == b"published"


def test_cleanup_failure_preserves_the_export_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "partial"

    def fail_cleanup(path: Path, *, missing_ok: bool) -> None:
        raise OSError("storage unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_cleanup)
        with pytest.raises(RuntimeError, match="export failed") as caught, staged_output_path(output):
            raise RuntimeError("export failed")
    assert "storage unavailable" in caught.value.__notes__[0]
