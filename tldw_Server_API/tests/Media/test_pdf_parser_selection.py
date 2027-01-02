"""Real PDF formatting and dependency-isolated Docling selection."""

import sys

import pymupdf
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF import PDF_Processing_Lib as pdf

pytestmark = pytest.mark.unit


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "sample.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        for i, (name, font, size) in enumerate(
            [
                ("Title", "helv", 24),
                ("Regular", "helv", 12),
                ("Bold", "hebo", 12),
                ("Italic", "heit", 12),
                ("Both", "hebi", 12),
                ("X", "helv", 12),
            ]
        ):
            page.insert_text((60, 60 + 40 * i), name, fontname=font, fontsize=size)
        page.insert_text((69, 255), "2", fontsize=7)
        doc.save(path)
    return path


def test_font_attributes(source):
    with pymupdf.open(source) as doc:
        spans = [
            span for block in doc[0].get_text("dict")["blocks"] for line in block["lines"] for span in line["spans"]
        ]
        assert spans[-1]["flags"] & pymupdf.TEXT_FONT_SUPERSCRIPT
    assert pdf.extract_text_and_format_from_pdf(str(source)).strip().split("\n\n") == [
        "## Page 1",
        "# Title",
        "Regular",
        "**Bold**",
        "*Italic*",
        "***Both***",
        "X 2",
        "\n---",
    ]


def write_line(page, y, *spans, size=22):
    """Write (text, font) or (text, font, size) spans side by side on one line."""
    x = 72
    for text, font, *own_size in spans:
        fontsize = own_size[0] if own_size else size
        page.insert_text((x, y), text, fontname=font, fontsize=fontsize)
        x += pymupdf.get_text_length(text + " ", fontname=font, fontsize=fontsize)


@pytest.mark.parametrize("spans, heading", [
    ([("Taxes", "helv")], "# Taxes"),
    ([("Taxes", "hebo")], "# **Taxes**"),
    ([("Taxes", "heit")], "# *Taxes*"),
    ([("Taxes", "hebi")], "# ***Taxes***"),
    ([("Chapter", "hebo"), ("Two", "helv")], "# **Chapter** Two"),
    ([("The", "helv"), ("Leviathan", "heit"), ("debate", "helv")], "# The *Leviathan* debate"),
    ([("2.", "helv", 12), ("Taxes", "hebo")], "# 2. **Taxes**"),
    ([("Taxes", "hebo"), ("4", "helv", 9)], "# **Taxes** 4"),
])
def test_emphasis_never_hides_a_heading(tmp_path, spans, heading):
    from tldw_Server_API.app.core.Media.page_provenance import resolve_navigation_span

    path = tmp_path / "headings.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        write_line(page, 72, ("First chapter", "hebo"))
        page.insert_text((72, 120), "Text of the first chapter.")
        write_line(page, 300, *spans)
        page.insert_text((72, 350), "Text of the second chapter.")
        doc.save(path)
    result = pdf.process_pdf(path, path.name, parser="pymupdf", perform_chunking=False)
    content = result["content"]
    assert heading in content.splitlines()

    nodes = [
        {"id": title, "level": 1, "title": title, "target_type": "page", "target_start": 1, "source": "pdf_outline"}
        for title in ("First chapter", " ".join(text for text, *_ in spans))
    ]
    sections = [
        content[slice(*resolve_navigation_span(node, nodes, result["metadata"]["page_map"], len(content), content=content))]
        for node in nodes
    ]
    assert "Text of the first chapter." in sections[0] and "second" not in sections[0]
    assert sections[1].startswith(heading) and "Text of the second chapter." in sections[1]


def test_emphasis_and_headings_cover_whole_lines_of_a_block(tmp_path):
    path = tmp_path / "blocks.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), "Taxes and\nother income", fontname="hebo", fontsize=22)
        page.insert_text((72, 200), "A slanted para-\ngraph of the text.", fontname="heit", fontsize=11)
        write_line(page, 300, ("One", "helv"), ("bold", "hebo"), ("word.", "helv"), size=11)
        doc.save(path)
    lines = pdf.extract_text_and_format_from_pdf(str(path)).splitlines()
    assert "# **Taxes and other income**" in lines
    assert "*A slanted paragraph of the text.*" in lines
    assert "One **bold** word." in lines


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    for name in [*sys.modules, "torch", "docling", "docling.document_converter"]:
        if name == "torch" or name == "docling" or name.startswith("docling."):
            monkeypatch.setitem(sys.modules, name, None)
            del sys.modules[name]
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / "torch.py").write_text("__version__='test'\ncuda=object()\n")
    package = tmp_path / "docling"
    package.mkdir()
    (package / "__init__.py").touch()
    converter = package / "document_converter.py"
    converter.write_text(
        "class DocumentConverter:\n def convert(self,path):\n  self.document=self\n  return self\n def export_to_markdown(self): return 'Docling text'\n"
    )
    monkeypatch.setattr(pdf, "pymupdf4llm_parse_pdf", lambda *args, **kwargs: "Default text")
    return converter


def parse(source, parser="docling"):
    result = pdf.process_pdf(source, source.name, parser=parser, perform_chunking=False)
    return result["parser_used"], result["content"]


def test_cold_and_warm_docling(source, runtime):
    assert "torch" not in sys.modules
    assert parse(source) == ("docling", "Docling text")
    assert "torch" in sys.modules
    assert parse(source) == ("docling", "Docling text")


@pytest.mark.parametrize("failure", ["missing", "broken", "stub", "converter"])
def test_unusable_docling_falls_back(source, runtime, failure):
    if failure == "missing":
        sys.modules["torch"] = None
    elif failure == "broken":
        (source.parent / "torch.py").write_text("raise OSError('missing native library')")
    elif failure == "stub":
        (source.parent / "torch.py").write_text("Tensor=object")
    else:
        runtime.write_text("class DocumentConverter:\n def convert(self,path): raise RuntimeError('failed')")
    assert parse(source) == ("pymupdf4llm", "Default text")


def test_default_does_not_load_torch(source, runtime):
    assert parse(source, "pymupdf4llm") == ("pymupdf4llm", "Default text")
    assert "torch" not in sys.modules
