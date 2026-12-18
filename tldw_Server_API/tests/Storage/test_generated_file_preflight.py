"""Disk ownership while generated-file helpers acquire storage and register bytes."""

import asyncio
import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tldw_Server_API.app.core.Storage import generated_file_helpers as helpers

pytestmark = pytest.mark.asyncio
DATA = b"example output\x00"


@pytest.fixture(
    params=[
        (
            helpers.save_and_register_voice_clone,
            {"voice_data": DATA, "voice_name": "Sam", "voice_format": "pt", "provider": "local"},
            "voice_clone",
            "voice_clones",
            "voice_studio",
            "Sam.pt",
            "application/octet-stream",
        ),
        (
            helpers.save_and_register_spreadsheet,
            {
                "spreadsheet_bytes": DATA,
                "spreadsheet_format": "csv",
                "original_filename": "budget.csv",
                "source_ref": "doc:1",
            },
            "spreadsheet",
            "spreadsheets",
            "data_tables",
            "budget.csv",
            "text/csv",
        ),
        (
            helpers.save_and_register_file_export,
            {
                "file_bytes": DATA,
                "file_format": "md",
                "original_filename": "notes.md",
                "source_ref": "doc:1",
            },
            "export",
            "file_exports",
            "export",
            "notes.md",
            "text/markdown",
        ),
        (
            helpers.save_and_register_mindmap,
            {"mindmap_bytes": DATA, "mindmap_format": "svg", "title": "Map", "source_ref": "doc:1"},
            "mindmap",
            "mindmaps",
            "mindmap",
            "Map.svg",
            "image/svg+xml",
        ),
    ],
    ids=["voice", "spreadsheet", "file_export", "mindmap"],
)
def output(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, ...]:
    """Redirect only the output root so each helper performs real filesystem I/O."""
    monkeypatch.setattr(helpers.DatabasePaths, "get_user_outputs_dir", staticmethod(lambda user_id: tmp_path))
    return request.param


@pytest.mark.parametrize("check_quota", [True, False])
@pytest.mark.parametrize("failure_type", [RuntimeError, asyncio.CancelledError])
async def test_acquisition_failure_precedes_writing_bytes(
    output: tuple[Any, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    check_quota: bool,
    failure_type: type[BaseException],
) -> None:
    save, kwargs, *_ = output
    failure = failure_type("storage unavailable")

    async def unavailable() -> None:
        assert not list(tmp_path.rglob("*"))
        raise failure

    monkeypatch.setattr(helpers, "get_storage_service", unavailable)
    with pytest.raises(failure_type) as caught:
        await save(user_id=17, check_quota=check_quota, **kwargs)
    assert caught.value is failure
    assert not list(tmp_path.rglob("*"))


async def test_registration_failure_removes_staged_file(
    output: tuple[Any, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save, kwargs, *_ = output
    failure = RuntimeError("registration failed")

    async def reject(**record: Any) -> None:
        assert (tmp_path / record["storage_path"]).read_bytes() == DATA
        raise failure

    service = AsyncMock()
    service.register_generated_file.side_effect = reject
    monkeypatch.setattr(helpers, "get_storage_service", AsyncMock(return_value=service))
    with pytest.raises(RuntimeError) as caught:
        await save(user_id=17, **kwargs)
    assert caught.value is failure
    assert not any(path.is_file() for path in tmp_path.rglob("*"))


async def test_registration_preserves_output_and_category_metadata(
    output: tuple[Any, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save, kwargs, category, folder, source, original, mime = output
    service = AsyncMock()
    service.register_generated_file.return_value = {"id": 99}
    monkeypatch.setattr(helpers, "get_storage_service", AsyncMock(return_value=service))
    result = await save(user_id=17, org_id=3, team_id=4, folder_tag="work", tags=["tag"], **kwargs)

    assert result == {"id": 99}
    service.check_combined_quota.assert_awaited_once_with(17, len(DATA), org_id=3, team_id=4, raise_on_exceed=True)
    service.register_generated_file.assert_awaited_once()
    record = service.register_generated_file.await_args.kwargs
    relative = Path(record["storage_path"])
    assert relative.parts[0] == folder
    assert relative.name == record["filename"]
    assert relative.suffix == Path(original).suffix
    assert (tmp_path / relative).read_bytes() == DATA
    assert record["checksum"] == hashlib.sha256(DATA).hexdigest()
    assert record["file_size_bytes"] == len(DATA)
    assert record["file_category"] == category
    assert record["source_feature"] == source
    assert record["original_filename"] == original
    assert record["mime_type"] == mime
    assert record["folder_tag"] == "work"
    assert record["source_ref"] == ("provider:local" if category == "voice_clone" else "doc:1")
    assert record["tags"] == (["tag", "voice:Sam", "provider:local"] if category == "voice_clone" else ["tag"])
