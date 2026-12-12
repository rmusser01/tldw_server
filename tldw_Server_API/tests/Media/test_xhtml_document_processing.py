"""XHTML follows the same document conversion and sanitizer policy as HTML."""

from __future__ import annotations

import httpx
import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing import Upload_Sink as uploads
from tldw_Server_API.app.core.Ingestion_Media_Processing import download_utils as downloads
from tldw_Server_API.app.core.Ingestion_Media_Processing.Plaintext import Plaintext_Files as docs

XHTML = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
<head><title>Trail notes</title><meta name="author" content="Jay" /></head>
<body><h1>Cedar walk</h1><p><strong>East</strong> ridge.</p>
<a href="http://example.org/map">View map</a> <a href="https://example.org/guide">Guide</a>
<script type="text/javascript">hidden()</script><noscript>hidden text</noscript><!--hidden comment-->
</body></html>"""


@pytest.fixture
def html_config(monkeypatch):
    """Narrow the allowed protocols to expose whether the configured policy was applied."""
    policy = {**uploads.DEFAULT_MEDIA_TYPE_CONFIG["html"], "sanitize": True, "allowed_protocols": ["https"]}
    monkeypatch.setitem(uploads.DEFAULT_MEDIA_TYPE_CONFIG, "html", policy)
    return policy


@pytest.mark.integration
def test_xhtml_upload_and_content_type_download_match(client_with_single_user, monkeypatch, html_config):
    client, _ = client_with_single_user
    source_url = "https://example.org/notebook"

    async def fetch(*, url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            headers={"Content-Type": "application/xhtml+xml; charset=UTF-8"},
            content=XHTML,
        )

    monkeypatch.setattr(downloads, "_validate_egress_or_raise", lambda _: None)
    monkeypatch.setattr(downloads, "_m_afetch", fetch)
    response = client.post(
        "/api/v1/media/process-documents",
        files={"files": ("trail.xhtml", XHTML, "application/xhtml+xml")},
        data={"urls": [source_url], "perform_analysis": "false", "perform_chunking": "false"},
    )
    assert response.status_code == 200, response.text
    items = {item["input_ref"]: item for item in response.json()["results"]}
    assert set(items) == {"trail.xhtml", source_url}
    assert items[source_url]["metadata"]["source_filename"].endswith(".xhtml")
    assert items[source_url]["content"] == items["trail.xhtml"]["content"]
    for item in items.values():
        assert item["status"] == "Success"
        assert item["metadata"]["title"] == "Trail notes"
        assert item["metadata"]["author"] == "Jay"
        assert item["media_type"] == "document"
        assert "# Cedar walk" in item["content"]
        assert "Trail notes" not in item["content"]
        assert "hidden" not in item["content"]
        assert "http://example.org/map" not in item["content"]


@pytest.mark.unit
@pytest.mark.parametrize("suffix", [".html", ".htm", ".xhtml"])
@pytest.mark.parametrize("enabled", [True, False])
def test_html_documents_follow_configured_sanitization(tmp_path, html_config, suffix, enabled):
    html_config["sanitize"] = enabled
    source = tmp_path / f"trail{suffix}"
    source.write_bytes(XHTML)
    assert uploads._resolve_media_type_key(source) == "html"
    assert "application/xhtml+xml" in html_config["allowed_mimetypes"]
    content, source_format, metadata = docs.convert_document_to_text(source)
    assert source_format == "html"
    assert metadata["html_title"] == "Trail notes"
    assert metadata["html_author"] == "Jay"
    assert "# Cedar walk" in content
    assert "**East** ridge." in content
    assert "Trail notes" not in content
    assert "hidden" not in content
    assert "[Guide](https://example.org/guide)" in content
    assert "View map" in content
    if enabled:
        assert "http://example.org/map" not in content
    else:
        assert "[View map](http://example.org/map)" in content


@pytest.mark.unit
def test_xml_and_svg_stay_on_xml_validation_path(tmp_path, html_config):
    source = tmp_path / "survey.xml"
    source.write_text("<root><title>Survey</title><value>Cedar</value></root>", encoding="utf-8")
    assert uploads._resolve_media_type_key(source) == "xml"
    assert uploads._resolve_media_type_key("drawing.svg") == "xml"
    content, source_format, metadata = docs.convert_document_to_text(source)
    assert source_format == "xml"
    assert "Cedar" in content
    assert metadata["xml_root_tag"] == "root"


@pytest.mark.unit
def test_html_parser_fallback_still_removes_active_blocks(tmp_path, monkeypatch, html_config):
    import bs4

    def unavailable(*args, **kwargs):
        raise RuntimeError("HTML parser unavailable")

    monkeypatch.setattr(docs, "BeautifulSoup", unavailable)
    monkeypatch.setattr(bs4, "BeautifulSoup", unavailable)
    source = tmp_path / "notes.xhtml"
    source.write_bytes(XHTML)
    text, _, metadata = docs.convert_document_to_text(source)
    assert "Cedar walk" in text
    assert "hidden" not in text
    assert "http://example.org/map" not in text
    assert metadata["html_title"] is None
