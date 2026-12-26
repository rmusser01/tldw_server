import builtins
import importlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

import pytest
from bs4 import BeautifulSoup

from tldw_Server_API.app.core.Slides.slides_export import (
    SlidesAssetsMissingError,
    SlidesExportInputError,
    _normalize_pdf_options,
    _sanitize_custom_css,
    _sanitize_markdown,
    export_presentation_bundle,
    export_presentation_json,
    export_presentation_markdown,
)
from tldw_Server_API.app.core.Slides.visual_style_resolver import resolve_builtin_visual_style

_SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AAn8B9XgU1b0AAAAASUVORK5CYII="


def _build_assets(tmp_path):
    assets_dir = tmp_path / "revealjs"
    (assets_dir / "plugin" / "notes").mkdir(parents=True)
    (assets_dir / "theme").mkdir(parents=True)
    (assets_dir / "reveal.js").write_text("// reveal.js", encoding="utf-8")
    (assets_dir / "reveal.css").write_text("/* reveal.css */", encoding="utf-8")
    (assets_dir / "plugin" / "notes" / "notes.js").write_text("// notes", encoding="utf-8")
    (assets_dir / "theme" / "black.css").write_text("/* theme */", encoding="utf-8")
    (assets_dir / "theme" / "night.css").write_text("/* theme */", encoding="utf-8")
    (assets_dir / "LICENSE.revealjs.txt").write_text("license", encoding="utf-8")
    return assets_dir


def test_export_bundle_includes_assets(tmp_path):
    assets_dir = _build_assets(tmp_path)
    slides = [
        {
            "order": 0,
            "layout": "title",
            "title": "Deck",
            "content": "",
            "speaker_notes": None,
            "metadata": {},
        },
        {
            "order": 1,
            "layout": "content",
            "title": "Slide",
            "content": "Hello",
            "speaker_notes": "Notes",
            "metadata": {
                "images": [
                    {
                        "mime": "image/png",
                        "data_b64": _SAMPLE_PNG_B64,
                        "alt": "Logo",
                        "width": 64,
                        "height": 64,
                    }
                ]
            },
        },
    ]
    bundle = export_presentation_bundle(
        title="Deck",
        slides=slides,
        theme="black",
        settings={"controls": True},
        custom_css=".reveal { color: red; }",
        assets_dir=assets_dir,
    )
    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        names = set(zf.namelist())
        assert "index.html" in names
        assert "assets/reveal/reveal.js" in names
        assert "assets/reveal/reveal.css" in names
        assert "assets/reveal/theme/black.css" in names
        assert "assets/reveal/plugin/notes/notes.js" in names
        assert "LICENSE.revealjs.txt" in names
        assert "assets/custom.css" in names
        index_html = zf.read("index.html").decode("utf-8")
        assert "assets/custom.css" in index_html
        assert "data:image/png;base64," in index_html
        assert 'alt="Logo"' in index_html


def test_export_bundle_escapes_settings_for_inline_script(tmp_path):
    assets_dir = _build_assets(tmp_path)
    bundle = export_presentation_bundle(
        title="Deck",
        slides=[
            {
                "order": 0,
                "layout": "content",
                "title": "Slide",
                "content": "Hello",
                "speaker_notes": None,
                "metadata": {},
            }
        ],
        theme="black",
        settings={"transition": "</script><script>alert(1)</script>", "controls": True},
        custom_css=None,
        assets_dir=assets_dir,
    )

    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        index_html = zf.read("index.html").decode("utf-8")

    assert "</script><script>alert(1)</script>" not in index_html
    assert "\\u003c/script\\u003e\\u003cscript\\u003ealert(1)\\u003c/script\\u003e" in index_html


def test_sanitize_markdown_uses_bleach_without_css_sanitizer():
    html = _sanitize_markdown("- one")

    assert "<ul>" in html
    assert "<li>one</li>" in html
    assert "&lt;ul" not in html


def test_sanitize_custom_css_preserves_safe_selector_stylesheet():
    css = ".reveal .slides section { color: red; background-color: #fff; }"

    sanitized = _sanitize_custom_css(css)

    assert sanitized is not None
    assert ".reveal .slides section" in sanitized
    assert "color: red;" in sanitized
    assert "background-color: #fff;" in sanitized


@pytest.mark.parametrize(
    "css",
    [
        r".slide { background: u\72l(https://example.invalid/x); }",
        r".slide { background: var(--fallback, u\72l(https://example.invalid/x)); }",
    ],
)
def test_sanitize_custom_css_rejects_escaped_and_nested_url_tokens(css):
    with pytest.raises(SlidesExportInputError, match="custom_css_url_blocked"):
        _sanitize_custom_css(css)


@pytest.mark.parametrize("missing_name", ["CSSSanitizer", "tinycss2"])
def test_sanitize_custom_css_fails_closed_when_sanitizer_dependency_is_missing(
    monkeypatch,
    missing_name,
):
    import tldw_Server_API.app.core.Slides.slides_export as slides_export_module

    monkeypatch.setattr(slides_export_module, missing_name, None)

    assert slides_export_module._sanitize_custom_css(".slide { color: red; }") is None


def test_sanitize_custom_css_revalidates_sanitizer_output(monkeypatch):
    import tldw_Server_API.app.core.Slides.slides_export as slides_export_module

    class _InjectingSanitizer:
        def __init__(self, **_kwargs):
            pass

        def sanitize_css(self, _css):
            return "background: url(https://example.invalid/injected);"

    monkeypatch.setattr(slides_export_module, "CSSSanitizer", _InjectingSanitizer)

    with pytest.raises(SlidesExportInputError, match="custom_css_url_blocked"):
        slides_export_module._sanitize_custom_css(".slide { color: red; }")


def test_slides_export_reraises_unexpected_css_sanitizer_import_errors(monkeypatch):
    import tldw_Server_API.app.core.Slides.slides_export as slides_export_module

    original_import = builtins.__import__
    spec = importlib.util.spec_from_file_location(
        "tldw_Server_API.app.core.Slides._slides_export_import_probe",
        slides_export_module.__file__,
    )
    assert spec is not None
    assert spec.loader is not None
    probe_module = importlib.util.module_from_spec(spec)

    def _raise_for_css_sanitizer(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "bleach.css_sanitizer":
            raise RuntimeError("unexpected import failure")
        return original_import(name, globals, locals, fromlist, level)

    with monkeypatch.context() as patch_context:
        patch_context.setattr(builtins, "__import__", _raise_for_css_sanitizer)
        with pytest.raises(RuntimeError, match="unexpected import failure"):
            spec.loader.exec_module(probe_module)


@pytest.mark.unit
def test_export_bundle_stamps_style_hooks_and_includes_builtin_pack_css(tmp_path):
    assets_dir = _build_assets(tmp_path)
    resolved_style = resolve_builtin_visual_style("notebooklm-blueprint")
    assert resolved_style is not None

    bundle = export_presentation_bundle(
        title="Deck",
        slides=[
            {
                "order": 0,
                "layout": "content",
                "title": "Styled",
                "content": "Blueprint summary",
                "speaker_notes": None,
                "metadata": {},
            }
        ],
        theme="night",
        settings=resolved_style.snapshot["resolution"]["resolved_settings"],
        custom_css=resolved_style.appearance["custom_css"],
        visual_style_snapshot=resolved_style.snapshot,
        assets_dir=assets_dir,
    )

    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        index_html = zf.read("index.html").decode("utf-8")
        custom_css = zf.read("assets/custom.css").decode("utf-8")

    assert 'data-visual-style="notebooklm-blueprint"' in index_html
    assert 'data-style-pack="technical_grid"' in index_html
    assert '[data-style-pack="technical_grid"]' in custom_css
    assert "--surface: #0f172a;" in custom_css
    assert "url(" not in custom_css.lower()


def test_export_bundle_missing_assets(tmp_path):
    assets_dir = tmp_path / "missing"
    assets_dir.mkdir()
    with pytest.raises(SlidesAssetsMissingError):
        export_presentation_bundle(
            title="Deck",
            slides=[],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=assets_dir,
        )


def test_export_bundle_blocks_custom_css_url(tmp_path):
    assets_dir = _build_assets(tmp_path)
    with pytest.raises(SlidesExportInputError):
        export_presentation_bundle(
            title="Deck",
            slides=[],
            theme="black",
            settings=None,
            custom_css="@import url('https://example.com')",
            assets_dir=assets_dir,
        )


def test_export_markdown_theme_mapping():
    slides = [
        {"order": 0, "layout": "title", "title": "Deck", "content": "", "speaker_notes": None, "metadata": {}},
    ]
    md = export_presentation_markdown(title="Deck", slides=slides, theme="black")
    assert "marp: true" in md
    assert "theme: default" in md


def test_export_markdown_marp_override():
    slides = [
        {"order": 0, "layout": "title", "title": "Deck", "content": "", "speaker_notes": None, "metadata": {}},
    ]
    md = export_presentation_markdown(title="Deck", slides=slides, theme="black", marp_theme="gaia")
    assert "theme: gaia" in md


def test_export_markdown_includes_images():
    slides = [
        {
            "order": 0,
            "layout": "content",
            "title": "Slide",
            "content": "Hello",
            "speaker_notes": None,
            "metadata": {
                "images": [
                    {
                        "mime": "image/png",
                        "data_b64": _SAMPLE_PNG_B64,
                        "alt": "Logo",
                    }
                ]
            },
        },
    ]
    md = export_presentation_markdown(title="Deck", slides=slides, theme="black")
    assert "![Logo](data:image/png;base64," in md


@pytest.mark.unit
def test_export_bundle_renders_structured_visual_blocks_without_duplicate_text_fallback(tmp_path):
    assets_dir = _build_assets(tmp_path)
    fallback_lines = [
        "- 1776: Declaration - American independence declared",
        "- Scope: federal, state",
        "1. Capture - Gather evidence",
        "- Revenue: $5M - FY2025",
    ]

    bundle = export_presentation_bundle(
        title="Deck",
        slides=[
            {
                "order": 0,
                "layout": "content",
                "title": "Structured",
                "content": "\n".join(fallback_lines),
                "speaker_notes": None,
                "metadata": {
                    "visual_blocks": [
                        {
                            "type": "timeline",
                            "items": [
                                {
                                    "label": "1776",
                                    "title": "Declaration",
                                    "description": "American independence declared",
                                }
                            ],
                        },
                        {
                            "type": "comparison_matrix",
                            "rows": [
                                {
                                    "label": "Scope",
                                    "values": ["federal", "state"],
                                }
                            ],
                        },
                        {
                            "type": "process_flow",
                            "steps": [
                                {
                                    "title": "Capture",
                                    "description": "Gather evidence",
                                }
                            ],
                        },
                        {
                            "type": "stat_group",
                            "items": [
                                {
                                    "label": "Revenue",
                                    "value": "$5M",
                                    "context": "FY2025",
                                }
                            ],
                        },
                    ]
                },
            }
        ],
        theme="black",
        settings=None,
        custom_css=None,
        assets_dir=assets_dir,
    )

    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        index_html = zf.read("index.html").decode("utf-8")

    assert 'data-visual-block-type="timeline"' in index_html
    assert 'data-visual-block-type="comparison_matrix"' in index_html
    assert 'data-visual-block-type="process_flow"' in index_html
    assert 'data-visual-block-type="stat_group"' in index_html
    assert "1776" in index_html
    assert "Declaration" in index_html
    assert "Revenue" in index_html
    for line in fallback_lines:
        assert line not in index_html


@pytest.mark.unit
def test_export_markdown_preserves_text_fallback_for_visual_blocks():
    slides = [
        {
            "order": 0,
            "layout": "content",
            "title": "Timeline",
            "content": "- 1776: Declaration - American independence declared",
            "speaker_notes": None,
            "metadata": {
                "visual_blocks": [
                    {
                        "type": "timeline",
                        "items": [
                            {
                                "label": "1776",
                                "title": "Declaration",
                                "description": "American independence declared",
                            }
                        ],
                    }
                ]
            },
        }
    ]

    md = export_presentation_markdown(title="Deck", slides=slides, theme="black")

    assert "1776" in md
    assert "American independence declared" in md


@pytest.mark.unit
def test_export_markdown_keeps_text_fallback_for_supported_visual_blocks():
    slide_content = "\n".join(
        [
            "- 1776: Declaration - American independence declared",
            "- Scope: federal, state",
            "1. Capture - Gather evidence",
            "- Revenue: $5M - FY2025",
        ]
    )
    slides = [
        {
            "order": 0,
            "layout": "content",
            "title": "Structured",
            "content": slide_content,
            "speaker_notes": None,
            "metadata": {
                "visual_blocks": [
                    {
                        "type": "timeline",
                        "items": [
                            {
                                "label": "1776",
                                "title": "Declaration",
                                "description": "American independence declared",
                            }
                        ],
                    },
                    {
                        "type": "comparison_matrix",
                        "rows": [{"label": "Scope", "values": ["federal", "state"]}],
                    },
                    {
                        "type": "process_flow",
                        "steps": [{"title": "Capture", "description": "Gather evidence"}],
                    },
                    {
                        "type": "stat_group",
                        "items": [{"label": "Revenue", "value": "$5M", "context": "FY2025"}],
                    },
                ]
            },
        }
    ]

    md = export_presentation_markdown(title="Deck", slides=slides, theme="black")

    assert slide_content in md
    assert 'data-visual-block-type="' not in md


@pytest.mark.parametrize("body", ["", "Observations", "Observations\n- 2026: Launch"])
def test_text_exports_include_manual_visual_blocks_once(body):
    from tldw_Server_API.app.api.v1.endpoints.slides import _flatten_slides_text
    from tldw_Server_API.app.api.v1.schemas.slides_schemas import Slide

    slide = Slide.model_validate(
        {
            "order": 0,
            "layout": "content",
            "content": body,
            "metadata": {
                "visual_blocks": [
                    {"type": "timeline", "items": [{"year": 2026, "title": "Launch"}]},
                    {"type": "comparison_matrix", "rows": [{"label": "Models", "values": ["A", "B"]}]},
                    {"type": "process_flow", "steps": [{"title": "Sample", "description": "Measure"}]},
                    {"type": "stat_group", "items": [{"label": "Failures", "value": 0, "stat": 12}]},
                ]
            },
        }
    )
    for output in (
        export_presentation_markdown(title="Deck", slides=[slide], theme="black"),
        _flatten_slides_text([slide]),
    ):
        if body:
            assert body in output
        for line in ("- 2026: Launch", "- Models: A, B", "1. Sample - Measure", "- Failures: 0"):
            assert output.count(line) == 1
    assert slide.content == body


def test_reveal_statistics_preserve_zero_and_keep_structured_layout(tmp_path):
    block = {
        "type": "stat_group",
        "items": [
            {"label": "Errors", "value": 0, "stat": 2},
            {"label": "Rate", "value": 0.0},
            {"label": "Alias", "value": None, "stat": 0},
            {"label": "Missing"},
        ],
    }
    slide = {"order": 0, "layout": "content", "metadata": {"visual_blocks": [block]}}
    fallback = "- Errors: 0\n- Rate: 0.0\n- Alias: 0\n- Missing"
    bundle = export_presentation_bundle(
        title="Deck",
        slides=[{**slide, "content": fallback}, {**slide, "content": "Author prose"}],
        theme="black",
        settings=None,
        custom_css=None,
        assets_dir=_build_assets(tmp_path),
    )
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        html = archive.read("index.html").decode("utf-8")
    for label, value in (("Errors", "0"), ("Rate", "0.0"), ("Alias", "0")):
        assert html.count(f"<dt>{label}</dt><dd>{value}</dd>") == 2
    assert html.count("<dt>Missing</dt></div>") == 2
    assert "Author prose" in html
    assert "- Errors" not in html


def test_unknown_visual_block_preserves_existing_html_body(tmp_path):
    slide = {
        "order": 0,
        "layout": "content",
        "content": "Custom layout caption",
        "metadata": {"visual_blocks": [{"type": "external_widget", "title": "Private layout hint"}]},
    }
    bundle = export_presentation_bundle(
        title="Deck",
        slides=[slide],
        theme="black",
        settings=None,
        custom_css=None,
        assets_dir=_build_assets(tmp_path),
    )
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        html = archive.read("index.html").decode("utf-8")
    for output in (html, export_presentation_markdown(title="Deck", slides=[slide], theme="black")):
        assert output.count("Custom layout caption") == 1
        assert "Private layout hint" not in output


def test_export_bundle_resolves_output_asset_ref(tmp_path, monkeypatch):
    assets_dir = _build_assets(tmp_path)
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.slides_export.resolve_slide_asset",
        lambda asset_ref, **kwargs: {
            "asset_ref": asset_ref,
            "mime": "image/png",
            "data_b64": _SAMPLE_PNG_B64,
            "alt": "Cover",
        },
    )
    slides = [
        {
            "order": 0,
            "layout": "content",
            "title": "Slide",
            "content": "Hello",
            "speaker_notes": None,
            "metadata": {"images": [{"asset_ref": "output:123", "alt": "Cover"}]},
        },
    ]

    bundle = export_presentation_bundle(
        title="Deck",
        slides=slides,
        theme="black",
        settings=None,
        custom_css=None,
        assets_dir=assets_dir,
    )

    with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
        index_html = zf.read("index.html").decode("utf-8")
        assert "data:image/png;base64," in index_html
        assert 'alt="Cover"' in index_html


def test_export_markdown_resolves_output_asset_ref(monkeypatch):
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Slides.slides_export.resolve_slide_asset",
        lambda asset_ref, **kwargs: {
            "asset_ref": asset_ref,
            "mime": "image/png",
            "data_b64": _SAMPLE_PNG_B64,
            "alt": "Cover",
        },
    )
    slides = [
        {
            "order": 0,
            "layout": "content",
            "title": "Slide",
            "content": "Hello",
            "speaker_notes": "Narration",
            "metadata": {"images": [{"asset_ref": "output:123", "alt": "Cover"}]},
        }
    ]

    md = export_presentation_markdown(title="Deck", slides=slides, theme="black")

    assert "![Cover](data:image/png;base64," in md


def test_export_markdown_rejects_invalid_image():
    slides = [
        {
            "order": 0,
            "layout": "content",
            "title": "Slide",
            "content": "Hello",
            "speaker_notes": None,
            "metadata": {"images": [{"mime": "image/png", "data_b64": "not-base64"}]},
        },
    ]
    with pytest.raises(SlidesExportInputError):
        export_presentation_markdown(title="Deck", slides=slides, theme="black")


def test_normalize_pdf_options_requires_width_height():
    with pytest.raises(SlidesExportInputError):
        _normalize_pdf_options({"width": "10in"})


def test_normalize_pdf_options_rejects_invalid_format():
    with pytest.raises(SlidesExportInputError):
        _normalize_pdf_options({"format": "!!bad!!"})


def test_export_json_preserves_html_discriminator_and_unicode_source():
    payload = {
        "id": "html-deck",
        "content_kind": "standalone_html",
        "title": "\u4e09",
        "html_document": "<!doctype html><title>\u4e09</title>",
        "html_sha256": "a" * 64,
        "html_bytes": 38,
        "html_slide_count": 1,
    }

    exported = export_presentation_json(payload)

    assert json.loads(exported) == payload
    assert '"content_kind": "standalone_html"' in exported
    assert "\u4e09" in exported
    assert "\\u4e09" not in exported


@pytest.fixture
def pdf_renderer(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock, create_autospec

    from playwright.async_api import Page

    from tldw_Server_API.app.core.Slides import slides_export

    page = create_autospec(Page, instance=True)
    page.pdf.return_value = b"%PDF-public-contract"
    browser = MagicMock()
    browser.new_page = AsyncMock(return_value=page)
    browser.close = AsyncMock()
    playwright = MagicMock()
    playwright.chromium.launch = AsyncMock(return_value=browser)
    playwright.stop = AsyncMock()
    manager = MagicMock()
    manager.start = AsyncMock(return_value=playwright)
    monkeypatch.setattr(slides_export, "async_playwright", lambda: manager)
    return page, browser, playwright


@pytest.fixture(
    ids=["supported", "markup"],
    params=["fade", 'Slide <2> & "notes" – </script> caption\u2028next\u2029end'],
)
def reveal_settings(request):
    # Direct exports can read older decks with free-form transition strings.
    return {"transition": request.param, "controls": False, "width": 960, "margin": 0.125}


def _assert_reveal_settings(document: str, expected: dict) -> None:
    scripts = BeautifulSoup(document, "html5lib").select("script")
    assert [script.get("src") for script in scripts] == [
        "assets/reveal/reveal.js",
        "assets/reveal/plugin/notes/notes.js",
        None,
    ]
    source = scripts[-1].string
    assert source is not None
    _, assignment, value = source.partition("const settings =")
    assert assignment
    decoded, _ = json.JSONDecoder().raw_decode(value.lstrip())
    assert decoded == expected
    assert decoded["controls"] is False


def test_reveal_settings_round_trip_in_bundle(tmp_path, reveal_settings):
    bundle = export_presentation_bundle(
        title="Deck",
        slides=[{"title": "First slide"}],
        theme="black",
        settings=reveal_settings,
        custom_css=None,
        assets_dir=_build_assets(tmp_path),
    )
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        _assert_reveal_settings(archive.read("index.html").decode("utf-8"), reveal_settings)


def test_reveal_settings_round_trip_in_pdf_input(tmp_path, pdf_renderer, reveal_settings):
    from tldw_Server_API.app.core.Slides import slides_export

    page, _, _ = pdf_renderer
    documents: list[str] = []

    def capture_document(url: str, **_kwargs) -> None:
        path = Path(url2pathname(urlsplit(url).path))
        documents.append(path.read_text(encoding="utf-8"))

    page.goto.side_effect = capture_document
    slides_export.export_presentation_pdf(
        title="Deck",
        slides=[{"title": "First slide"}],
        theme="black",
        settings=reveal_settings,
        custom_css=None,
        assets_dir=_build_assets(tmp_path),
    )
    _assert_reveal_settings(documents[0], reveal_settings)


def test_pdf_export_uses_public_page_contract_and_releases_browser(tmp_path, pdf_renderer):
    from tldw_Server_API.app.core.Slides import slides_export

    page, browser, context = pdf_renderer
    body = slides_export.export_presentation_pdf(
        title="Rowan",
        slides=[{"title": "Selene", "content": "Verified source"}],
        theme="black",
        settings=None,
        custom_css=None,
        assets_dir=_build_assets(tmp_path),
        pdf_options={"format": "Letter"},
    )

    assert body == b"%PDF-public-contract"  # nosec B101 -- pytest behavior assertion.
    assert page.pdf.call_args.kwargs["format"] == "Letter"  # nosec B101 -- pytest behavior assertion.
    methods = [call[0] for call in page.method_calls]
    assert (
        methods.index("add_init_script")
        < methods.index("goto")
        < methods.index("wait_for_function")
        < methods.index("pdf")
    )  # nosec B101 -- pytest checks the capture-before-load and ready-before-print contract.
    browser.close.assert_awaited_once()
    context.stop.assert_awaited_once()


@pytest.mark.parametrize("suppress_cancellation", [False, True])
def test_pdf_deadline_refuses_late_bytes_and_awaits_cleanup(tmp_path, monkeypatch, pdf_renderer, suppress_cancellation):
    import asyncio

    from tldw_Server_API.app.core.Slides import slides_export

    page, browser, context = pdf_renderer
    cancelled = []

    async def held_pdf(**_kwargs):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            if not suppress_cancellation:
                raise
            return b"%PDF-too-late"

    page.pdf.side_effect = held_pdf
    monkeypatch.setattr(slides_export, "_resolve_pdf_timeout_ms", lambda: 20)

    with pytest.raises(slides_export.SlidesExportError, match="^pdf_timeout$"):
        slides_export.export_presentation_pdf(
            title="Rowan",
            slides=[{"title": "Selene", "content": "Verified source"}],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=_build_assets(tmp_path),
        )

    assert cancelled == [True]  # nosec B101 -- pytest behavior assertion.
    assert (browser.close.await_count, context.stop.await_count) == (1, 1)  # nosec B101 - renderer deadline drains both owned resources exactly once.


def test_pdf_render_error_awaits_browser_and_context_cleanup(tmp_path, pdf_renderer):
    from tldw_Server_API.app.core.Slides import slides_export

    page, browser, context = pdf_renderer
    page.pdf.side_effect = slides_export.PlaywrightError("renderer failure")
    with pytest.raises(slides_export.SlidesExportError, match="^pdf_render_failed$"):
        slides_export.export_presentation_pdf(
            title="Rowan",
            slides=[{"title": "Selene", "content": "Verified source"}],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=_build_assets(tmp_path),
        )
    browser.close.assert_awaited_once()
    context.stop.assert_awaited_once()


def test_pdf_incomplete_print_layout_refuses_export_and_releases_resources(tmp_path, pdf_renderer):
    from tldw_Server_API.app.core.Slides import slides_export

    page, browser, context = pdf_renderer
    page.wait_for_function.side_effect = slides_export.PlaywrightTimeoutError("print layout pending")
    with pytest.raises(slides_export.SlidesExportError, match="^pdf_timeout$"):
        slides_export.export_presentation_pdf(
            title="Rowan",
            slides=[{"content": "Selene"}],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=_build_assets(tmp_path),
        )

    page.pdf.assert_not_awaited()
    browser.close.assert_awaited_once()
    context.stop.assert_awaited_once()


@pytest.mark.parametrize("failed_cleanup", ["browser", "playwright"])
def test_pdf_cleanup_failure_preserves_the_primary_timeout(tmp_path, pdf_renderer, failed_cleanup):
    from tldw_Server_API.app.core.Slides import slides_export

    page, browser, context = pdf_renderer
    primary = slides_export.PlaywrightTimeoutError("render timed out")
    page.pdf.side_effect = primary
    cleanup = browser.close if failed_cleanup == "browser" else context.stop
    cleanup.side_effect = slides_export.PlaywrightError("cleanup failure")

    with pytest.raises(slides_export.SlidesExportError, match="^pdf_timeout$") as caught:
        slides_export.export_presentation_pdf(
            title="Rowan",
            slides=[{"title": "Selene", "content": "Verified source"}],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=_build_assets(tmp_path),
        )
    assert caught.value.__cause__ is primary  # nosec B101 -- pytest behavior assertion.
    assert primary.__notes__ == ["PDF cleanup failed: Error"]  # nosec B101 -- pytest behavior assertion.
    browser.close.assert_awaited_once()
    context.stop.assert_awaited_once()


@pytest.mark.parametrize("failed_cleanup", ["browser", "playwright"])
def test_pdf_cleanup_failure_cannot_report_export_success(tmp_path, pdf_renderer, failed_cleanup):
    from tldw_Server_API.app.core.Slides import slides_export

    _page, browser, context = pdf_renderer
    cleanup = browser.close if failed_cleanup == "browser" else context.stop
    cleanup.side_effect = slides_export.PlaywrightError("cleanup failure")
    with pytest.raises(slides_export.SlidesExportError, match="^pdf_render_failed$"):
        slides_export.export_presentation_pdf(
            title="Rowan",
            slides=[{"title": "Selene", "content": "Verified source"}],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=_build_assets(tmp_path),
        )
    browser.close.assert_awaited_once()
    context.stop.assert_awaited_once()


@pytest.mark.parametrize("failure_stage", ["launch", "new_page"])
def test_pdf_acquisition_failure_retires_acquired_resources(tmp_path, pdf_renderer, failure_stage):
    from tldw_Server_API.app.core.Slides import slides_export

    _page, browser, context = pdf_renderer
    if failure_stage == "launch":
        context.chromium.launch.side_effect = slides_export.PlaywrightError("launch failure")
    else:
        browser.new_page.side_effect = slides_export.PlaywrightError("page failure")
    with pytest.raises(slides_export.SlidesExportError, match="^pdf_render_failed$"):
        slides_export.export_presentation_pdf(
            title="Rowan",
            slides=[{"title": "Selene", "content": "Verified source"}],
            theme="black",
            settings=None,
            custom_css=None,
            assets_dir=_build_assets(tmp_path),
        )
    if failure_stage == "launch":
        browser.close.assert_not_awaited()
    else:
        browser.close.assert_awaited_once()
    context.stop.assert_awaited_once()


def test_print_uses_the_same_allowed_styles_as_the_bundle(tmp_path, pdf_renderer):
    from pathlib import Path
    from urllib.parse import unquote, urlsplit

    from tldw_Server_API.app.core.Slides import slides_export

    style = resolve_builtin_visual_style("notebooklm-blueprint")
    options = {
        "title": "Deck",
        "slides": [{"title": "Grove", "content": "Elm"}],
        "theme": "black",
        "settings": None,
        "visual_style_snapshot": style.snapshot,
        "custom_css": ".grove { color: red; ignored-property: 4; }",
        "assets_dir": _build_assets(tmp_path),
    }
    with zipfile.ZipFile(io.BytesIO(export_presentation_bundle(**options))) as bundle:
        css = bundle.read("assets/custom.css").decode()
    assert ".grove" in css and "color: red;" in css
    assert "--surface: #0f172a;" in css
    assert "ignored-property" not in css

    page, _, _ = pdf_renderer
    captured = []

    async def load(url, **kwargs):
        index = Path(unquote(urlsplit(url).path))
        assert "assets/custom.css" in index.read_text()
        captured.append((index.parent / "assets/custom.css").read_text())

    page.goto.side_effect = load
    slides_export.export_presentation_pdf(**options)
    assert captured == [css]
