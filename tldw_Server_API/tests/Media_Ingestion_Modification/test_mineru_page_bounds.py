"""Check MinerU page numbering, empty pages, and OCR metrics from CLI artifacts."""

import json
import sys

import pymupdf
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import mineru_adapter as mineru

pytestmark = pytest.mark.integration


@pytest.fixture
def run_artifacts(tmp_path, monkeypatch):
    """Produce local CLI output for both readable and unknown-length PDFs."""
    source = tmp_path / "input.pdf"
    script = tmp_path / "artifacts.py"
    monkeypatch.setenv("MINERU_CMD", f'"{sys.executable}" "{script}"')

    def run(rows, tables, *, count):
        if count is None:
            source.write_bytes(b"unreadable")
        else:
            with pymupdf.open() as document:
                for _ in range(count):
                    document.new_page(width=200, height=200)
                document.save(source)
        script.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "out = Path(sys.argv[sys.argv.index('-o') + 1])\n"
            "(out / 'document.md').write_text('Summary')\n"
            f"(out / 'content_list.json').write_text({json.dumps(rows)!r})\n"
            f"(out / 'middle.json').write_text({json.dumps({'tables': tables})!r})\n"
        )
        return mineru.run_mineru_document_ocr(pdf_path=source)

    return run


@pytest.mark.parametrize("count", [4, None])
def test_sparse_pages_and_tables_ignore_outliers_without_inflating_metrics(run_artifacts, count):
    result = run_artifacts(
        [
            {"page_idx": "0", "text": "first"},
            {"page_idx": 5000, "text": "outside"},
            {"page_idx": -1, "text": "invalid"},
            {"page_idx": 0, "text": "continued"},
        ],
        [{"page": "4", "html": "valid"}, {"page": 6000, "html": "outside"}],
        count=count,
    )
    structured = result["structured"]
    pages = structured["pages"]
    assert result["details"]["total_pages"] == len(pages) == 4
    assert result["details"]["ocr_pages"] == 2
    assert [p["page"] for p in pages] == [1, 2, 3, 4]
    assert [p["text"] for p in pages] == ["first\ncontinued", "", "", ""]
    assert structured["tables"] == pages[-1]["tables"] == [{"page": 4, "format": "html", "content": "valid"}]
    assert structured["meta"]["ignored_page_markers"] == 3


def test_malformed_markers_do_not_corrupt_first_page_or_drop_later_rows(run_artifacts):
    invalid = [None, False, -1, 1.5, "bad", [], {}, "1_0"]
    result = run_artifacts(
        [{"page_idx": n, "text": "invalid"} for n in invalid]
        + [{"text": "missing"}, {"page_idx": 1, "text": "second"}, {"page_idx": 3, "text": "outside"}],
        [{"page": n, "html": "invalid"} for n in invalid]
        + [{"page": 0, "html": "zero"}, {"page": 4, "html": "outside"}, {"page": 3, "html": "third"}],
        count=3,
    )
    pages = result["structured"]["pages"]
    assert len(pages) == 3
    assert pages[0]["text"] == "" and pages[0]["tables"] == []
    assert pages[1]["text"] == "second"
    assert [t["content"] for t in pages[2]["tables"]] == ["third"]
    assert result["details"]["ocr_pages"] == 2
    assert result["structured"]["meta"]["ignored_page_markers"] == 2 * len(invalid) + 4


def test_unknown_count_with_only_outliers_has_no_invented_pages(run_artifacts):
    result = run_artifacts([{"page_idx": 4096, "text": "outside"}], [{"page": 4097, "html": "outside"}], count=None)
    assert result["structured"]["pages"] == []
    assert result["structured"]["tables"] == []
    assert result["details"]["total_pages"] == result["details"]["ocr_pages"] == 0
    assert not result["details"]["supports_per_page_metrics"]


def test_known_source_length_can_exceed_inference_ceiling(monkeypatch):
    monkeypatch.setattr(mineru, "_MAX_INFERRED_PAGES", 2)
    rows = [{"page_idx": i, "text": str(i)} for i in range(3)]
    inferred, _, discarded = mineru._normalize_pages(rows, {}, 0)
    assert len(inferred) == 2 and discarded == 1
    actual, _, discarded = mineru._normalize_pages(rows, {}, 4)
    assert [p["text"] for p in actual] == ["0", "1", "2", ""]
    assert discarded == 0


@given(
    marker=st.integers() | st.text(max_size=20) | st.none() | st.booleans() | st.floats(),
    limit=st.integers(1, 30),
)
def test_content_and_table_markers_cannot_grow_or_wrap_known_pages(marker, limit):
    pages, tables, ignored = mineru._normalize_pages(
        [{"page_idx": marker, "text": "page"}],
        {"tables": [{"page": marker, "html": "table"}]},
        limit,
    )
    assert len(pages) == limit
    assert sum(bool(page["text"]) for page in pages) + len(tables) + ignored == 2
    assert all(table["page"] == p["page"] for p in pages for table in p["tables"])
