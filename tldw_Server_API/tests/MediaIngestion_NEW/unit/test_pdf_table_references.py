"""Check recovery of raised references before citation offsets are computed."""

import pymupdf
import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("case", ["raised", "ordinary", "same_size", "ambiguous", "duplicate", "different_note",
                                  "unattached", "wrong_page", "existing", "mismatched_cell"])
def test_only_unique_geometric_prefix_with_its_own_note_can_split_a_cell(tmp_path, case):
    """Exercise real PDF span extraction with a parser-flattened table and unrelated neighbors."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.pdf_table_references import restore_table_references

    path = tmp_path / "weather.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        point = (72, 72 if case == "ordinary" else 68)
        end = 72 + pymupdf.get_text_length("3", fontsize=6)
        page.insert_text(point, "3", fontsize=10 if case == "same_size" else 6)
        page.insert_text((end, 72), "7.2 (6-9)", fontsize=10)
        if case == "ambiguous":
            page.insert_text((72, 100), "37.2 (6-9)", fontsize=10)
        pdf.new_page()
        pdf.save(path)
    number = {"existing": "<sup>3</sup>7.2", "mismatched_cell": "37.22"}.get(case, "37.2")
    table = f"|Post|Rain|\n|---|---|\n|West|{number} (6-9)|"
    if case == "duplicate":
        table += "\n|East|37.2 (6-9)|"
    if case == "unattached":
        table += "\n\nA different observation."
    text = table + "\n\n> " + ("4" if case == "different_note" else "3") + "Includes fog.\n"
    page_num = 2 if case == "wrong_page" else 1
    result = restore_table_references(path, {page_num: text})
    expected = text.replace("37.2", "<sup>3</sup>7.2") if case == "raised" else text
    assert result == {page_num: expected}


def test_no_geometry_keeps_flat_values(tmp_path):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.pdf_table_references import restore_table_references

    raw = {1: "|Item|Units|\n|---|---|\n|Trees|13|\n\n> 1Includes saplings."}
    assert restore_table_references(tmp_path / "unavailable.pdf", raw) == raw



def test_repaired_reference_precedes_page_offsets_and_document_hash(tmp_path, monkeypatch):
    """A citation resolves to the stored text even after superscript markup increases its length."""
    import hashlib

    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

    path = tmp_path / "visitors.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 68), "1", fontsize=6)
        page.insert_text((75.34, 72), "45", fontsize=10)
        doc.new_page()
        doc.save(path)
    rows = "|Hall|Count|\n|---|---|\n|West|145|\n\n> 1Visitors only."
    chunks = [{"text": rows, "metadata": {"page_number": 1}},
              {"text": "Other admissions", "metadata": {"page_number": 2}}]
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda *args, **kwargs: chunks)
    result = pdf.process_pdf(path, path.name, parser="pymupdf4llm", perform_chunking=False)
    text, metadata = result["content"], result["metadata"]
    first, second = metadata["page_map"]
    assert "<sup>1</sup>45" in text[first["start_char"]:first["end_char"]]
    assert text[second["start_char"]:second["end_char"]] == "Other admissions"
    assert metadata["page_map_content_hash"] == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize(("gap", "expected"), [
    ("(W) Withheld.", True), ("> (S) Suppressed.\n\n(Z) Negligible.", True),
    ("(A) Findings for another group", False), ("(N) Unavailable.\n" * 4, False),
    ("(N) Unavailable.\n\n### Another section", False),
])
def test_raised_cell_needs_a_local_definition_across_legend_lines(gap, expected):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.pdf_table_references import _restore_cells

    source = f"|Plant|Units|\n|---|---|\n|East|271|\n\n{gap}\n\n2 Includes spare parts."
    result = _restore_cells(source, {"271": "2"})
    assert result == (source.replace("271", "<sup>2</sup>71") if expected else source)
