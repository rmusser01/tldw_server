"""XLSX staging and cleanup under interrupted exports."""

from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from zipfile import ZipFile

import pytest
from openpyxl import load_workbook
from openpyxl.worksheet import _writer

from tldw_Server_API.app.core.File_Artifacts.adapters.xlsx_adapter import XlsxAdapter

pytestmark = pytest.mark.unit


def test_empty_workbook_preserves_sheet_and_byte_result() -> None:
    result = XlsxAdapter().export({"sheets": []}, format="xlsx")
    assert result.content and result.bytes_len == len(result.content)
    book = load_workbook(BytesIO(result.content), read_only=True)
    try:
        assert book.sheetnames == ["Sheet1"]
        assert list(book["Sheet1"].values) == []
    finally:
        book.close()


@pytest.mark.parametrize("interrupt", ["row", "archive"])
def test_interrupted_export_removes_only_its_worksheet_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interrupt: str
) -> None:
    """Interrupt mid-sheet and after the ZIP writer has consumed one sheet."""
    monkeypatch.setattr(_writer, "NamedTemporaryFile", partial(NamedTemporaryFile, dir=tmp_path))
    unrelated = tmp_path / "openpyxl.other-export"
    unrelated.write_bytes(b"still in use")
    adapter = XlsxAdapter()
    sheets = [
        {"name": "First", "columns": ["Value"], "rows": [[1]]},
        {"name": "Second", "columns": ["Value"], "rows": [[i] for i in range(1000)] + [["stop"]]},
        {"name": "Third", "columns": ["Value"], "rows": [[3]]},
    ]
    interrupted_archives: list[ZipFile] = []
    if interrupt == "row":
        sanitize = adapter._sanitize_spreadsheet_value

        def interrupt_row(value: Any) -> Any:
            if value == "stop":
                # The active worksheet has written data before the last row arrives.
                assert any(path.stat().st_size > 4096 for path in tmp_path.iterdir())
                raise InterruptedError("row")
            return sanitize(value)

        monkeypatch.setattr(adapter, "_sanitize_spreadsheet_value", interrupt_row)
    else:
        write = ZipFile.write

        def interrupt_zip(archive: ZipFile, filename: str, arcname: str) -> None:
            if arcname == "xl/worksheets/sheet2.xml":
                interrupted_archives.append(archive)
                raise InterruptedError("archive")
            write(archive, filename, arcname)

        monkeypatch.setattr(ZipFile, "write", interrupt_zip)

    with pytest.raises(InterruptedError, match=interrupt):
        adapter.export({"sheets": sheets}, format="xlsx")

    assert all(archive.fp is None for archive in interrupted_archives)
    assert list(tmp_path.iterdir()) == [unrelated]
    assert not any(Path(name).parent == tmp_path for name in _writer.ALL_TEMP_FILES)
