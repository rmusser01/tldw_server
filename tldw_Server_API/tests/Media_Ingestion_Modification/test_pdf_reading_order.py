"""Native PDF column order must be repaired before normalization and page indexing."""
from importlib.util import module_from_spec, spec_from_file_location
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

pytestmark = pytest.mark.unit

LEFT = "A new study found the marsh provides habitat for many species of " + "local " * 12 + "birds and\n\n"
RIGHT = "other wildlife in summer. " + "Wetlands support migrating flocks. " * 3 + "\n\n"


def page(right=RIGHT, left=LEFT):
    return {
        "metadata": {"page_number": 1},
        "text": "Title\n\n" + right + left + "Note.",
        "page_boxes": [
            {"class": "section-header", "bbox": [0, 0, 410, 35], "pos": [0, 7]},
            {"class": "text", "bbox": [225, 49, 410, 198], "pos": [7, 7 + len(right)]},
            {"class": "text", "bbox": [15, 52, 205, 205], "pos": [7 + len(right), 7 + len(right + left)]},
        ],
    }


@given(st.integers(min_value=0, max_value=8))
def test_inverted_prose_preserves_text_and_order_is_idempotent(delta):
    data = page()
    data["page_boxes"][2]["bbox"][1] = 49 + delta
    text = pdf.restore_column_order(data)
    assert text == "Title\n\n" + LEFT + RIGHT + "Note."
    assert pdf.restore_column_order({**data, "text": text}) == text
    assert sorted(text) == sorted(data["text"])


@pytest.mark.parametrize("change", [
    {"class": "table"}, {"class": "picture"}, {"bbox": [0, 48, 260, 182]},
    {"bbox": [5, 210, 198, 378]}, {"pos": [-1, 20]}, {"pos": [7, 72]},
    {"bbox": None}, {"bbox": [0, 1, "x", 2]}, {"bbox": [1, 46, 5, 57]},
])
def test_ambiguous_geometry_or_structure_keeps_parser_order(change):
    data = page()
    data["page_boxes"][2].update(change)
    assert pdf.restore_column_order(data) == data["text"]


@pytest.mark.parametrize("data", [
    page(right=RIGHT.capitalize()), page(left=LEFT.rstrip() + ".\n\n"),
    page(right="section | value\n" + RIGHT), page(right="نص " + RIGHT),
    {"text": "Only one paragraph"}, {"text": "Plain.", "page_boxes": None},
])
def test_column_order_requires_prose_continuity(data):
    assert pdf.restore_column_order(data) == data["text"]


@pytest.mark.parametrize("error", [KeyError("origin"), pdf.pymupdf.mupdf.FzErrorFormat("damaged page")])
@pytest.mark.parametrize("step", ["restore_column_order", "restore_table_references", "normalize_pdf_text_for_storage"])
def test_a_failed_clean_up_step_keeps_the_text_of_the_pdf(tmp_path, monkeypatch, step, error):
    path = tmp_path / "book.pdf"
    with pdf.pymupdf.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(path)
    pages = [{"metadata": {"page_number": n}, "text": f"Text of page {n}."} for n in (1, 2)]

    def fail(*_args):
        raise error

    monkeypatch.setattr(pdf.pymupdf4llm, "to_markdown", lambda *a, **kw: pages)
    monkeypatch.setattr(pdf, step, fail)
    result = pdf.process_pdf(
        path, filename=path.name, parser="pymupdf4llm", enable_ocr=False,
        perform_analysis=False, perform_chunking=False,
    )
    assert result["content"] == "Text of page 1.\n\nText of page 2."
    assert [page["page_number"] for page in result["metadata"]["page_map"]] == [1, 2]
    assert result["status"] == "Warning" and len(result["warnings"]) == 1


@pytest.mark.parametrize("error_base", [None, Mock()])
def test_the_library_loads_when_mupdf_has_no_error_class_of_its_own(monkeypatch, error_base):
    monkeypatch.setattr(pdf.pymupdf, "mupdf", Mock(FzErrorBase=error_base))
    spec = spec_from_file_location(pdf.__package__ + ".without_mupdf_errors", pdf.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(ZeroDivisionError):
        try:
            raise ZeroDivisionError
        except module._PDF_NONCRITICAL_EXCEPTIONS:
            pass


def test_inverted_prose_is_repaired_before_citation_offsets(tmp_path, monkeypatch):
    path = tmp_path / "two-columns.pdf"
    with pdf.pymupdf.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(path)
    second = {"metadata": {"page_number": 2}, "text": "An independent page."}
    monkeypatch.setattr(pdf.pymupdf4llm, "to_markdown", lambda *a, **kw: [page(), second])
    result = pdf.process_pdf(
        path, filename=path.name, parser="pymupdf4llm", enable_ocr=False,
        perform_analysis=False, perform_chunking=False,
    )
    content = result["content"]
    p1, p2 = result["metadata"]["page_map"]
    first = content[p1["start_char"]:p1["end_char"]]
    assert first.index("A new study") < first.index("other wildlife")
    assert content[p2["start_char"]:p2["end_char"]] == second["text"]
