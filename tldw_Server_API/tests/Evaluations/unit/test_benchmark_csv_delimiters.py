"""Custom benchmark entry points retain CSV fields, limits and chunk boundaries."""

import csv
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Evaluations.benchmark_loaders import DatasetLoader, load_benchmark_dataset

pytestmark = pytest.mark.unit


@pytest.fixture(params=[{}, {"delimiter": ";"}], ids=["default-comma", "semicolon"])
def csv_source(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, dict[str, str]]:
    """Write a CSV with a delimiter inside a quoted multiline field."""
    options = request.param
    delimiter = options.get("delimiter", ",")
    path = tmp_path / "custom.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerows([["question", "answer"], ["first, next; part\ncontinued", "yes"], ["next", "no"]])
    return str(path), options


def test_generic_csv_preserves_multiline_field_and_limit(csv_source: tuple[str, dict[str, str]]) -> None:
    path, options = csv_source
    rows = load_benchmark_dataset("custom-csv", source=path, limit=1, **options)
    assert rows == [{"question": "first, next; part\ncontinued", "answer": "yes"}]  # nosec B101


def test_csv_stream_chunks_by_record(csv_source: tuple[str, dict[str, str]]) -> None:
    path, options = csv_source
    chunks = list(DatasetLoader.stream_large_file(path, "csv", 1, **options))
    assert chunks == [  # nosec B101
        [{"question": "first, next; part\ncontinued", "answer": "yes"}],
        [{"question": "next", "answer": "no"}],
    ]
