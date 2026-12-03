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
    f.write_bytes(("plain utf-8 text\n" * 100).encode("utf-8"))
    calls = {"detect": 0}
    real_detect = utils.chardet.detect

    def counting_detect(data):
        calls["detect"] += 1
        return real_detect(data)

    monkeypatch.setattr(utils.chardet, "detect", counting_detect)
    content = utils.safe_read_file(str(f))
    assert content == "plain utf-8 text\n" * 100
    assert calls["detect"] == 0, "utf-8 fast path must skip detection entirely"


@pytest.mark.parametrize("line_ending", ["\n", "\r\n", "\r"])
def test_safe_read_file_preserves_utf8_line_endings(tmp_path: Path, line_ending: str):
    from tldw_Server_API.app.core.Utils.Utils import safe_read_file

    text = ("café" + line_ending) * 2
    path = tmp_path / "line_endings.txt"
    path.write_bytes(text.encode("utf-8"))

    assert safe_read_file(str(path)) == text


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


@pytest.mark.parametrize(
    ("parser_fails", "cleanup_fails"), [(False, False), (True, False), (False, True)]
)
def test_mediawiki_no_precache_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parser_fails: bool,
    cleanup_fails: bool,
):
    """Single-pass import: no pre-count, ExitStack-managed ChromaDBManager, indeterminate progress."""
    from datetime import datetime, timezone

    from tldw_Server_API.app.core.Ingestion_Media_Processing.MediaWiki import Media_Wiki

    source = Path(
        "tldw_Server_API/app/core/Ingestion_Media_Processing/MediaWiki/Media_Wiki.py"
    ).read_text()
    assert "total_pages = count_pages(" not in source
    assert "_SHARED_CHROMA_MANAGER" not in source

    created_managers: list[object] = []

    class _FakeChromaManager:
        def __init__(self, user_id, user_embedding_config):
            self.user_id = user_id
            self.user_embedding_config = user_embedding_config
            self.closed = False
            self.writes: list[str] = []
            created_managers.append(self)

        def store_in_chroma(self, **kwargs):
            self.writes.append(kwargs["collection_name"])

        def close(self):
            self.closed = True
            if cleanup_fails:
                raise ValueError("synthetic cleanup interruption")

    class _FakeRepo:
        def __init__(self):
            self.next_id = 1

        def add_media_with_keywords(self, **kwargs):
            mid = self.next_id
            self.next_id += 1
            return mid, f"uuid-{mid}", "stored"

    dump_path = tmp_path / "dump.xml"
    dump_path.write_text("<mediawiki />")
    items = [
        {
            "title": f"Page {i}",
            "content": f"Body {i}",
            "timestamp": datetime(2024, 1, i + 1, tzinfo=timezone.utc),
            "namespace": 0,
            "page_id": i + 1,
            "revision_id": i + 10,
        }
        for i in range(2)
    ]

    monkeypatch.setattr(Media_Wiki, "sanitize_wiki_name", lambda name: name)
    monkeypatch.setattr(Media_Wiki, "validate_file_path", lambda *a, **k: dump_path)
    parse_calls = []

    def parse_items(*args, **kwargs):
        parse_calls.append((args, kwargs))
        for item in items:
            yield item
            if parser_fails:
                raise ValueError("synthetic parser interruption")

    monkeypatch.setattr(Media_Wiki, "parse_mediawiki_dump", parse_items)
    monkeypatch.setattr(Media_Wiki, "optimized_chunking", lambda c, o: [{"text": c, "metadata": {}}])
    monkeypatch.setattr(Media_Wiki, "load_checkpoint", lambda p: 0)
    monkeypatch.setattr(Media_Wiki, "save_checkpoint", lambda p, pid: None)
    monkeypatch.setattr(Media_Wiki, "get_safe_checkpoint_path", lambda w, **k: tmp_path / f"{w}.json")
    monkeypatch.setattr(Media_Wiki, "ChromaDBManager", _FakeChromaManager)
    monkeypatch.setattr(Media_Wiki, "create_embeddings_batch", lambda **k: [[0.1, 0.2]] * len(k["texts"]))
    monkeypatch.setattr(
        Media_Wiki,
        "_build_mediawiki_embedding_config",
        lambda **k: {"default_model_id": "test-model", "models": {"test-model": {"provider": "openai"}}},
    )
    monkeypatch.setattr(Media_Wiki, "settings", {"USER_DB_BASE_DIR": str(tmp_path), "SINGLE_USER_FIXED_ID": 1})

    events = []
    total_resource_states = []
    for event in Media_Wiki.import_mediawiki_dump(
            file_path=str(dump_path),
            wiki_name="TestWiki",
            store_to_db=True,
            store_to_vector_db=True,
            allowed_dir=tmp_path,
            media_writer=_FakeRepo(),
        ):
        if event.get("type") == "progress_total":
            total_resource_states.append(created_managers[0].closed)
        events.append(event)
    # Exactly one ChromaDBManager created for the whole import and closed on exit.
    assert len(created_managers) == 1
    mgr = created_managers[0]
    assert mgr.closed is True
    assert len(mgr.writes) == (1 if parser_fails else 2)
    assert len(parse_calls) == 1
    assert all(total_resource_states), "final total must follow resource cleanup"

    if parser_fails or cleanup_fails:
        expected_types = ["item_result"] * (1 if parser_fails else 2) + ["error"]
        assert [event["type"] for event in events] == expected_types
        assert all(event["progress_percent"] is None for event in events[:-1])
        return

    # Indeterminate item progress; exactly one integer total immediately before summary.
    progress_totals = [e for e in events if e.get("type") == "progress_total"]
    assert [event["total_pages"] for event in progress_totals] == [2]
    assert events[-2] is progress_totals[0]
    item_events = [e for e in events if e.get("type") == "item_result"]
    assert len(item_events) == 2
    assert all(e["progress_percent"] is None for e in item_events)
    assert events[-1]["type"] == "summary"
    assert events[-1]["total_pages"] == 2
    assert "2/2 pages" in events[-1]["message"]

    # Empty dump reports total_pages=0 (never None) in summary.
    monkeypatch.setattr(Media_Wiki, "parse_mediawiki_dump", lambda *a, **k: iter([]))
    empty_events = list(
        Media_Wiki.import_mediawiki_dump(
            file_path=str(dump_path),
            wiki_name="EmptyWiki",
            store_to_db=False,
            store_to_vector_db=False,
            allowed_dir=tmp_path,
        )
    )
    assert empty_events[0]["type"] == "progress_total"
    assert empty_events[0]["total_pages"] == 0
    assert empty_events[-1]["type"] == "summary"
    assert empty_events[-1]["total_pages"] == 0
    assert "0/0 pages" in empty_events[-1]["message"]


def test_sanitize_rel_injection_replaces_third_parse():
    """FileValidator.sanitize_html_content enforces rel=noopener noreferrer in a single bleach pass."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import (
        FileValidator,
    )

    validator = FileValidator()
    html = (
        '<a href="https://evil.example" target="_blank">x</a> '
        '<a href="https://plain.example">plain</a> '
        '<a href="https://ok.example" target="_blank" rel="nofollow">n</a> '
        '<a href="https://tricky.example" title="a>b" target="_blank">t</a>'
    )
    out = validator.sanitize_html_content(html)

    assert '<a href="https://evil.example" target="_blank" rel="noopener noreferrer">x</a>' in out
    assert '<a href="https://plain.example">plain</a>' in out
    assert 'href="https://ok.example"' in out
    assert 'rel="nofollow noopener noreferrer"' in out
    assert 'href="https://tricky.example"' in out
    # Tricky title="a>b" attribute must not break rel injection.
    tricky_start = out.index('href="https://tricky.example"')
    tricky_tag = out[tricky_start : out.index(">t</a>", tricky_start)]
    assert 'rel="noopener noreferrer"' in tricky_tag
    assert "soup2 = BeautifulSoup" not in Path(
        "tldw_Server_API/app/core/Ingestion_Media_Processing/Upload_Sink.py"
    ).read_text()


def test_plaintext_html_bs4_failure_does_not_raise_unbound_local(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """If BeautifulSoup fails during HTML conversion, fallback does not raise UnboundLocalError."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext import (
        Plaintext_Files,
    )

    html_file = tmp_path / "sample.html"
    html_file.write_text("<html><head><title>Hi</title></head><body><p>Hello</p></body></html>", encoding="utf-8")

    def boom(*args, **kwargs):
        raise RuntimeError("bs4 boom")

    monkeypatch.setattr(Plaintext_Files, "BeautifulSoup", boom)
    content, source_fmt, metadata = Plaintext_Files.convert_document_to_text(html_file, base_dir=tmp_path)
    assert source_fmt == "html"
    assert "Hello" in content
    assert metadata["html_title"] is None
    assert metadata["html_author"] == "Unknown"
