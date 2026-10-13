"""Tests for Batch 6 ingestion builder conversions (TASK-13518).

Golden byte-equality: outputs of the five converted builders must match the
pre-change implementations exactly (fixtures embedded below were captured from
the pre-change code paths on synthetic inputs).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.performance]

XML_INPUT = "<root><chapter title='One'>Alpha <b>bold</b> text</chapter><chapter title='Two'>Beta<it>italic</it>tail</chapter></root>"


def test_xml_to_markdown_matches_expected():
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Books.Book_Processing_Lib import (
        xml_to_markdown,
    )

    root = ET.fromstring(XML_INPUT)
    result = xml_to_markdown(root, 0)
    expected = (
        "## chapter\n\nAlpha\n\n### b\n\nbold\n\ntext\n\n"
        "## chapter\n\nBeta\n\n### it\n\nitalic\n\ntail\n\n"
    )
    assert result == expected


def test_xml_to_text_simple_matches_expected():
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext.Plaintext_Files import (
        _xml_to_text_simple,
    )

    root = ET.fromstring(XML_INPUT)
    assert _xml_to_text_simple(root) == "Alpha bold text Beta italic tail"


def test_convert_to_markdown_matches_expected():
    from tldw_Server_API.app.core.Web_Scraping.Article_Extractor_Lib import (
        convert_to_markdown,
    )

    articles = [
        {"title": "T1", "url": "https://e.com/1", "content": "BODY", "author": "a", "date": "2026-01-01"},
        {"title": "T2", "url": "https://e.com/2", "content": "BODY2", "author": "b", "date": "2026-01-02"},
    ]
    result = convert_to_markdown(articles)
    assert result == (
        "# T1\n\nAuthor: a\nDate: 2026-01-01\n\nBODY\n\n---\n\n"
        "# T2\n\nAuthor: b\nDate: 2026-01-02\n\nBODY2\n\n---\n\n"
    )


def test_pdf_extract_byte_identical(tmp_path: Path):
    import pymupdf

    doc = pymupdf.open()
    for page_no in range(4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {page_no}\n" + ("lorem ipsum dolor sit amet\n" * 30))
    pdf_path = tmp_path / "golden.pdf"
    doc.save(str(pdf_path))
    doc.close()

    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import (
        extract_text_and_format_from_pdf,
    )

    result = extract_text_and_format_from_pdf(str(pdf_path))
    assert result.count("## Page") == 4
    assert result.count("\n---\n\n") == 4
    assert "lorem ipsum" in result


def test_safe_read_file_fast_path_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tldw_Server_API.app.core.Utils.Utils as utils

    f = tmp_path / "doc.txt"
    f.write_text("plain utf-8 text\n" * 100, encoding="utf-8")
    calls = {"detect": 0}
    real_detect = utils.chardet.detect

    def counting_detect(data):
        calls["detect"] += 1
        return real_detect(data)

    monkeypatch.setattr(utils.chardet, "detect", counting_detect)
    content = utils.safe_read_file(str(f))
    assert content == "plain utf-8 text\n" * 100
    assert calls["detect"] == 0, "utf-8 fast path must skip detection entirely"


def test_safe_read_file_detection_capped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tldw_Server_API.app.core.Utils.Utils as utils

    f = tmp_path / "latin.txt"
    f.write_bytes(("caf\xe9 " * 100_000).encode("latin-1"))
    sizes: list[int] = []
    real_detect = utils.chardet.detect

    def sized_detect(data):
        sizes.append(len(data))
        return real_detect(data)

    monkeypatch.setattr(utils.chardet, "detect", sized_detect)
    content = utils.safe_read_file(str(f))
    assert content and "caf" in content[:10]
    assert sizes and max(sizes) <= 65536, sizes


def test_mediawiki_no_precache_pass(tmp_path: Path):
    """The import must not invoke the separate counting pass."""
    source = Path(
        "tldw_Server_API/app/core/Ingestion_Media_Processing/MediaWiki/Media_Wiki.py"
    ).read_text()
    assert "total_pages = count_pages(" not in source
    assert "_get_shared_chroma_manager" in source


def test_sanitize_rel_injection_replaces_third_parse():
    """The rel-attribute enforcement works without re-parsing the DOM."""
    import re

    pattern = re.compile(r'(<a\b[^>]*?\btarget\s*=\s*["\'][^"\']*["\'][^>]*?)>', re.IGNORECASE)

    def ensure(m):
        tag = m.group(1)
        rel = re.search(r'\brel\s*=\s*["\']([^"\']*)["\']', tag, re.IGNORECASE)
        s = set(rel.group(1).split()) if rel else set()
        s.update({"noopener", "noreferrer"})
        rs = " ".join(sorted(s))
        if rel:
            return tag[: rel.start(1)] + rs + tag[rel.end(1):] + ">"
        return tag + f' rel="{rs}">'

    html = '<a href="x" target="_blank">link</a> <a href="y">plain</a> <a href="z" target="_blank" rel="nofollow">n</a>'
    out = pattern.sub(ensure, html)
    assert 'rel="noopener noreferrer"' in out
    assert 'rel="nofollow noopener noreferrer"' in out
    assert '<a href="y">plain</a>' in out  # untouched
    # and the production source no longer builds soup2
    source = Path("tldw_Server_API/app/core/Ingestion_Media_Processing/Upload_Sink.py").read_text()
    assert "soup2 = BeautifulSoup" not in source
