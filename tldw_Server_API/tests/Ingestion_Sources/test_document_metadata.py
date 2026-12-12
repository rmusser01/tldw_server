"""Snapshot contract for the metadata shared by local and archived media documents."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

from tldw_Server_API.app.core.Ingestion_Sources import archive_snapshot, local_directory
from tldw_Server_API.app.core.Ingestion_Sources.document_metadata import project_document_metadata

pytestmark = pytest.mark.unit


def test_projection_preserves_provider_keys_without_writing_to_provider_metadata() -> None:
    metadata = {"title": "Original", "author": "", "custom": {"language": "en"}}
    result = {"metadata": metadata, "parser_used": "reader"}
    original = deepcopy(result)
    projected = project_document_metadata(result, source_format="pdf")
    assert projected == {**metadata, "source_format": "pdf", "extracted_title": "Original", "parser_used": "reader"}
    assert result == original
    assert projected is not metadata


@pytest.mark.parametrize("source_format", ["pdf", "epub"])
@pytest.mark.parametrize(
    "fields, expected",
    [
        pytest.param({}, {}, id="missing"),
        pytest.param({"metadata": None, "parser_used": "reader"}, {"parser_used": "reader"}, id="parser-only"),
        pytest.param(
            {"metadata": {"title": "Title", "author": "Writer", "parser_used": "old"}, "parser_used": "actual"},
            {
                "title": "Title",
                "author": "Writer",
                "extracted_title": "Title",
                "extracted_author": "Writer",
                "parser_used": "actual",
            },
            id="derived-aliases",
        ),
        pytest.param(
            {
                "metadata": {
                    "source_format": "custom",
                    "title": "Title",
                    "author": "Writer",
                    "extracted_title": "",
                    "extracted_author": None,
                    "parser_used": "retained",
                    "raw": {"language": "fr"},
                },
                "parser_used": "",
            },
            {
                "source_format": "custom",
                "title": "Title",
                "author": "Writer",
                "extracted_title": "",
                "extracted_author": None,
                "parser_used": "retained",
                "raw": {"language": "fr"},
            },
            id="explicit-empty-aliases",
        ),
        pytest.param(
            {
                "metadata": {
                    "title": "Title",
                    "extracted_title": "Override",
                    "author": "Writer",
                    "extracted_author": "Editor",
                    "source_format": "",
                }
            },
            {
                "title": "Title",
                "extracted_title": "Override",
                "author": "Writer",
                "extracted_author": "Editor",
                "source_format": "",
            },
            id="prefilled-aliases",
        ),
    ],
)
def test_source_snapshots_project_identical_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_format: str,
    fields: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    root = tmp_path / "documents"
    root.mkdir()
    monkeypatch.setenv("INGESTION_SOURCE_ALLOWED_ROOTS", str(tmp_path))
    file = root / f"book.{source_format}"
    file.write_bytes(b"example document")
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.write(file, arcname=f"export/{file.name}")

    result = {"status": "Success", "content": "Book text", **fields}
    original = deepcopy(result)
    temporary_paths: list[Path] = []

    def local_processor(source: Path | str, **options: Any) -> dict[str, Any]:
        assert options["base_dir"] == root.resolve()
        assert Path(source) == file.resolve()
        return result

    def archive_processor(source: bytes | Path | str, **options: Any) -> dict[str, Any]:
        if source_format == "pdf":
            assert source == file.read_bytes()
        else:
            assert not isinstance(source, bytes)
            path = Path(source)
            assert path.read_bytes() == file.read_bytes()
            temporary_paths.append(path)
        return result

    monkeypatch.setattr(local_directory, f"process_{source_format}", local_processor)
    monkeypatch.setattr(archive_snapshot, f"process_{source_format}", archive_processor)

    local = local_directory.build_local_directory_snapshot({"path": str(root)}, sink_type="media")[file.name]
    archived, failures = archive_snapshot.build_archive_snapshot_from_bytes_with_failures(
        archive_bytes=buffer.getvalue(), filename="books.zip", sink_type="media"
    )
    assert not failures
    member = archived[file.name]
    assert local["raw_metadata"] == member["raw_metadata"] == {"source_format": source_format, **expected}
    assert result == original
    assert local["source_format"] == member["source_format"] == source_format
    assert local["absolute_path"] == str(file.resolve())
    assert file.read_bytes() == b"example document"
    assert "absolute_path" not in member
    assert len(temporary_paths) == int(source_format == "epub")
    assert not any(path.exists() for path in temporary_paths)
