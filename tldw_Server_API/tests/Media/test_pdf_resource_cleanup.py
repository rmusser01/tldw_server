"""Byte-input PDF processing owns one disposable directory per call."""

import shutil
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

pytestmark = pytest.mark.unit


@pytest.fixture
def sample():
    with pymupdf.open() as document:
        document.new_page().insert_text((50, 50), "Sample PDF text")
        return document.tobytes()


@pytest.fixture
def cleanup(monkeypatch):
    events = SimpleNamespace(collections=[], delays=[], paths=[], failures=0)

    def remove(path):
        directory = Path(path)
        events.paths.append(directory)
        if len(events.paths) <= events.failures:
            raise PermissionError("file in use")
        shutil.rmtree(directory)

    monkeypatch.setattr(pdf, "gc", SimpleNamespace(collect=lambda: events.collections.append(True)), raising=False)
    monkeypatch.setattr(pdf, "time", SimpleNamespace(sleep=events.delays.append))
    monkeypatch.setattr(pdf, "shutil", SimpleNamespace(rmtree=remove))
    return events


@pytest.mark.parametrize("parser", ["pymupdf", "pymupdf4llm"])
def test_success_cleans_owned_directory_immediately(parser, cleanup, sample, monkeypatch):
    def parse(path, **kwargs):
        assert Path(path).read_bytes() == sample
        return "Sample PDF text"

    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", parse)
    results = [pdf.process_pdf(sample, "test.pdf", parser=parser, perform_chunking=False) for _ in range(2)]
    assert [item["status"] for item in results] == ["Success", "Success"]
    assert len(set(cleanup.paths)) == 2
    assert all(not path.exists() for path in cleanup.paths)
    assert cleanup.delays == cleanup.collections == []


def test_caller_owns_input_file(cleanup, sample, tmp_path):
    path = tmp_path / "input.pdf"
    path.write_bytes(sample)
    pdf.process_pdf(path, path.name, parser="pymupdf", perform_chunking=False)
    assert path.read_bytes() == sample
    assert cleanup.paths == cleanup.delays == cleanup.collections == []


def test_lock_then_success(cleanup, sample):
    cleanup.failures = 1
    result = pdf.process_pdf(sample, "test.pdf", parser="pymupdf", perform_chunking=False)
    assert result["status"] == "Success"
    assert len(cleanup.paths) == 2
    assert not cleanup.paths[-1].exists()
    assert len(cleanup.delays) == len(cleanup.collections) == 1


@pytest.mark.parametrize("invalid", [False, True])
def test_persistent_lock_warns_and_preserves_existing_error(cleanup, sample, invalid):
    cleanup.failures = 10
    try:
        result = pdf.process_pdf(
            b"invalid" if invalid else sample, "test.pdf", parser="pymupdf", perform_chunking=False
        )
        assert result["status"] == ("Error" if invalid else "Warning")
        assert any("Failed to cleanup temp dir" in message for message in result["warnings"])
        assert len(cleanup.paths) == 4
        assert len(cleanup.delays) == 3
        assert len(cleanup.collections) == 1
    finally:
        if cleanup.paths:
            shutil.rmtree(cleanup.paths[-1])
